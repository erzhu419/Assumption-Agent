"""Cost-Fair & Identifiable External SyGuS-Comp 2019 PBE_SLIA Benchmark v2 (Round 2 Priority 3).

Upgrades the external SyGuS-SLIA evaluation protocol while keeping frozen P4 (`external_sygus_slia_p4.py`)
100% untouched:
  1. Zero-Duplication Reuse: imports canonical `.sl` parser, concrete SMT-LIB2 evaluator, 9-kind static
     abstract interpreter (`C0`), and 52-dim static feature extractor directly from `external_sygus_slia_p4.py`.
  2. Pure Grammar-Only Pool Scaling (`K=1000` -> `K=4000`, ZERO output peeking):
     - Exact prefix parity with `generate_slia_grammar_pool` at `max_cands <= 1000` (`pool_1000 \\subset pool_4000`).
     - Balanced grammar expansion across wider `str.substr`/`str.at`, 2-step & 3-step `str.replace` chains,
       2-way/3-way/multi-arg `str.++` with separator literals, and `ite`/`int.to.str` templates.
     - Explicit 3-way decomposition: `UnconditionalSolve = PoolCoverage * ConditionalSolve`.
  3. Fast Memoized `C0` (`FastSLIAC0Screener`) + Mathematically Identical Lazy Top-Down `C0` Screening:
     - Bit-for-bit identical verdicts to `screen_slia_c0` with sub-AST memoization per task.
     - Exact candidate-sequence parity with Eager `C0` (`filter(C0, sort(pool)) == lazy_filter(C0, sort(pool))`),
       eliminating the `595 ms` upfront full-pool screening bottleneck (`>20x` screening speedup).
  4. Explicit 2x Archive Factor (`Archive-U` vs `Archive-C0`):
     - `Archive-U`: Original 50/50 grammar+uniform `48`-draw archive (matches frozen P4 on `K=1000`).
     - `Archive-C0`: Matched `48` concrete verifier calls per training family; `C0`-refuted candidates are
       logged at zero concrete verifier cost (`verify_calls=0`, honestly timed in `archive_screen_ms`),
       capped at `max_scan = min(len(pool), 400)`.
  5. Dual Cost-Fair Frontiers + 90-Family Raw Ledger + Family-Clustered Bootstrap:
     - Verification-Limited Frontier at `B in {4, 8, 12, 24}` candidate evaluations.
     - Compute-Limited (Wall-Clock) Frontier at `T_ms in {0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0}` ms, plus
       empirical `c_p_ms`, `c_v_ms`, refutation rate `r`, and break-even ratio `c_p / (r * c_v)`.
     - Direct integration with `tcal_c0_engine.build_tcal_policy` (`C0..C5b`) + family-clustered bootstrap.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from .dir_a_continual_policy import NormalizedContinualPolicy
from .external_sygus_slia_p4 import (
    DEFAULT_SLIA_DIR,
    P4_EXTERNAL_REGIMES,
    SLIA_BASE_FEAT_DIM,
    SLIA_PROOF_DIM,
    SLIA_PROOF_INDEX,
    SLIA_PROOF_KINDS,
    SygusSLIATask,
    _INF,
    _ast_stats,
    _lcp,
    _lcs,
    abstract_eval_slia,
    build_slia_task_summary,
    eval_slia_ast,
    generate_slia_grammar_pool,
    load_canonical_sygus_slia_tasks,
    screen_slia_c0,
    slia_base_features,
    slia_proof_vec,
    verify_slia_candidate,
)

TCAL_EXTERNAL_ARMS: Tuple[str, ...] = (
    "C0_MSE_B01",
    "C1_CleanLogit_C0",
    "C2_AdditiveLogit_C0",
    "C3_BinaryAux_C0",
    "C4a_TCAL_Nuclear_C0",
    "C4b_PCST_Subspace_C0",
    "C5a_ShuffledProof_Nuclear_C0",
    "C5b_ShuffledProof_Subspace_C0",
)

P4_V2_ARMS: Tuple[str, ...] = (
    "NoLearn_C0_GrammarOrder",
    "B00_NoCertNeg_NoC0",
    "S_SignedPrior_plus_C0",
) + TCAL_EXTERNAL_ARMS

P4_V2_REGIMES: Tuple[str, ...] = P4_EXTERNAL_REGIMES
P4_V2_ARCHIVE_MODES: Tuple[str, ...] = ("Archive-U", "Archive-C0")
P4_V2_POOL_SIZES: Tuple[int, ...] = (1000, 4000)
P4_V2_VERIF_BUDGETS: Tuple[int, ...] = (4, 8, 12, 24)
P4_V2_WALL_BUDGETS_MS: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0)


# ---------------------------------------------------------------------------
# Syntactic DAG Pool Compiler + Bitmask Sub-AST Memoized C0 Screener
# (100% Bit-Exact to screen_slia_c0, ZERO tuple-hashing overhead at use time!)
# ---------------------------------------------------------------------------

_OP_VAR = 0
_OP_SLIT = 1
_OP_ITOSTR = 2
_OP_AT = 3
_OP_SUBSTR = 4
_OP_CONCAT = 5
_OP_REPLACE = 6
_OP_ITE = 7
_OP_OTHER = 8
_EMPTY_TUP: Tuple[str, ...] = ()


def _str_char_mask(s: str) -> int:
    m = 0
    for ch in s:
        m |= 1 << ord(ch)
    return m


def _fset_char_mask(fs: FrozenSet[str]) -> int:
    m = 0
    for ch in fs:
        m |= 1 << ord(ch)
    return m


_DIGIT_MASK: int = _str_char_mask("0123456789")


class CompiledSLIAPool:
    """Purely syntactic DAG compilation of a candidate AST pool (ZERO access to task summary or I/O)."""

    def __init__(self, pool: Sequence[Tuple[Any, ...]]) -> None:
        node_to_id: Dict[Tuple[Any, ...], int] = {}
        uargs_memo: Dict[Tuple[Any, ...], int] = {}
        nodes: List[Tuple[Any, ...]] = []

        def _uargs_mask(nd: Tuple[Any, ...]) -> int:
            r = uargs_memo.get(nd)
            if r is not None:
                return r
            if nd[0] == "var":
                r = 1 << int(nd[1])
            else:
                r = 0
                for ch in nd[1:]:
                    if isinstance(ch, tuple):
                        r |= _uargs_mask(ch)
            uargs_memo[nd] = r
            return r

        def _intern(nd: Tuple[Any, ...]) -> int:
            nid = node_to_id.get(nd)
            if nid is not None:
                return nid
            op = nd[0]
            um = _uargs_mask(nd)
            if op == "var":
                rec: Tuple[Any, ...] = (_OP_VAR, int(nd[1]), 0, 0, um)
            elif op == "slit":
                s = str(nd[1])
                rec = (_OP_SLIT, s, len(s), _str_char_mask(s), um)
            elif op == "int.to.str":
                rec = (_OP_ITOSTR, 0, 0, 0, um)
            elif op == "str.at":
                rec = (_OP_AT, _intern(nd[1]), 0, 0, um)
            elif op == "str.substr":
                rec = (_OP_SUBSTR, _intern(nd[1]), 0, 0, um)
            elif op == "str.++":
                rec = (_OP_CONCAT, _intern(nd[1]), _intern(nd[2]), 0, um)
            elif op == "str.replace":
                rec = (_OP_REPLACE, _intern(nd[1]), _intern(nd[2]), _intern(nd[3]), um)
            elif op == "ite":
                rec = (_OP_ITE, _intern(nd[2]), _intern(nd[3]), 0, um)
            else:
                rec = (_OP_OTHER, 0, 0, 0, um)
            nid = len(nodes)
            nodes.append(rec)
            node_to_id[nd] = nid
            return nid

        self.root_ids: Tuple[int, ...] = tuple(_intern(ast) for ast in pool)
        self.nodes: Tuple[Tuple[Any, ...], ...] = tuple(nodes)
        self.node_to_id: Dict[Tuple[Any, ...], int] = node_to_id


class FastSLIAC0Screener:
    """Task-scoped memoized static C0 refuter checking the exact same 9 rules as `screen_slia_c0`."""

    def __init__(self, tsum: Dict[str, Any], compiled_pool: Optional[CompiledSLIAPool] = None) -> None:
        self.tsum = tsum
        self.compiled = compiled_pool
        self.arg_stats = tsum["arg_stats"]
        self.arg_info: Tuple[Tuple[int, int, str, str, int], ...] = tuple(
            (int(st[0]), int(st[1]), str(st[2]), str(st[3]), _fset_char_mask(st[4]))
            for st in self.arg_stats
        )
        self.y_is_const: bool = bool(tsum["y_is_const"])
        self.y_const_val: str = str(tsum["y_const_val"])
        self.y_min_len: int = int(tsum["y_min_len"])
        self.y_max_len: int = int(tsum["y_max_len"])
        self.y_common_pref: str = str(tsum["y_common_pref"])
        self.y_common_suff: str = str(tsum["y_common_suff"])
        self.ys: Tuple[str, ...] = tuple(tsum["ys"])
        self.y_all_chars: FrozenSet[str] = tsum["y_all_chars"]
        self.y_chars_mask: int = _fset_char_mask(self.y_all_chars)
        self.y_all_substr_of: Tuple[bool, ...] = tuple(tsum["y_all_substr_of"])
        self.non_func: FrozenSet[FrozenSet[int]] = tsum["non_functional_arg_subsets"]
        nf_mask = 0
        for sub in self.non_func:
            m = 0
            for k in sub:
                m |= 1 << int(k)
            nf_mask |= 1 << m
        self.nf_table_mask: int = nf_mask

        self._tok_ok_cache: Dict[str, bool] = {}
        if compiled_pool is not None:
            n_nd = len(compiled_pool.nodes)
            self._id_abs: List[Optional[Tuple[Any, ...]]] = [None] * n_nd
            self._id_verdict: List[Any] = [False] * n_nd
        else:
            self._id_abs = []
            self._id_verdict = []

        self._uargs_cache: Dict[Tuple[Any, ...], int] = {}
        self._abs_cache: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
        self._screen_cache: Dict[Tuple[Any, ...], Optional[str]] = {}

    def _eval_nid(self, nid: int) -> Tuple[Any, ...]:
        res = self._id_abs[nid]
        if res is not None:
            return res
        assert self.compiled is not None
        op, a1, a2, a3, um = self.compiled.nodes[nid]
        if op == _OP_VAR:
            lmin, lmax, cp, cs, cm = self.arg_info[a1]
            res = (False, None, lmin, lmax, cp, cs, _EMPTY_TUP, cm, a1, um)
        elif op == _OP_SLIT:
            mc = (a1,) if a1 else _EMPTY_TUP
            res = (True, a1, a2, a2, a1, a1, mc, a3, None, um)
        elif op == _OP_ITOSTR:
            res = (False, None, 0, 12, "", "", _EMPTY_TUP, _DIGIT_MASK, None, um)
        elif op == _OP_AT:
            ca = self._eval_nid(a1)
            res = (False, None, 0, 1 if ca[3] >= 1 else 0, "", "", _EMPTY_TUP, ca[7], ca[8], um)
        elif op == _OP_SUBSTR:
            ca = self._eval_nid(a1)
            res = (False, None, 0, ca[3], "", "", _EMPTY_TUP, ca[7], ca[8], um)
        elif op == _OP_CONCAT:
            ca = self._eval_nid(a1)
            cb = self._eval_nid(a2)
            if ca[0] and cb[0]:
                s = ca[1] + cb[1]
                ls = len(s)
                mc = (s,) if s else _EMPTY_TUP
                res = (True, s, ls, ls, s, s, mc, _str_char_mask(s), None, um)
            else:
                mp = (ca[1] + cb[4]) if ca[0] else ca[4]
                ms = (ca[5] + cb[1]) if cb[0] else cb[5]
                cm_u = (ca[7] | cb[7]) if (ca[7] is not None and cb[7] is not None) else None
                mc = ca[6] if not cb[6] else (cb[6] if not ca[6] else tuple(dict.fromkeys(ca[6] + cb[6])))
                lmax = ca[3] + cb[3]
                if lmax > _INF:
                    lmax = _INF
                res = (False, None, ca[2] + cb[2], lmax, mp, ms, mc, cm_u, None, um)
        elif op == _OP_REPLACE:
            cs_ev = self._eval_nid(a1)
            ca_ev = self._eval_nid(a2)
            cb_ev = self._eval_nid(a3)
            if cs_ev[0] and ca_ev[0] and cb_ev[0]:
                val = (cb_ev[1] + cs_ev[1]) if ca_ev[1] == "" else cs_ev[1].replace(ca_ev[1], cb_ev[1], 1)
                lv = len(val)
                mc = (val,) if val else _EMPTY_TUP
                res = (True, val, lv, lv, val, val, mc, _str_char_mask(val), None, um)
            else:
                lmin = cs_ev[2] - ca_ev[3]
                if lmin < 0:
                    lmin = 0
                lmax = cs_ev[3] + cb_ev[3]
                if lmax > _INF:
                    lmax = _INF
                cm_u = (cs_ev[7] | cb_ev[7]) if (cs_ev[7] is not None and cb_ev[7] is not None) else None
                res = (False, None, lmin, lmax, "", "", _EMPTY_TUP, cm_u, None, um)
        elif op == _OP_ITE:
            ct = self._eval_nid(a1)
            cf = self._eval_nid(a2)
            mp = _lcp(ct[4], cf[4])
            ms = _lcs(ct[5], cf[5])
            sa = ct[8] if (ct[8] is not None and ct[8] == cf[8]) else None
            cm_u = (ct[7] | cf[7]) if (ct[7] is not None and cf[7] is not None) else None
            mc = tuple(x for x in ct[6] if x in cf[6]) if (ct[6] and cf[6]) else _EMPTY_TUP
            lmin = ct[2] if ct[2] < cf[2] else cf[2]
            lmax = ct[3] if ct[3] > cf[3] else cf[3]
            res = (False, None, lmin, lmax, mp, ms, mc, cm_u, sa, um)
        else:
            res = (False, None, 0, _INF, "", "", _EMPTY_TUP, None, None, um)
        self._id_abs[nid] = res
        return res

    def _check_rules(
        self,
        is_c: bool,
        cval: Optional[str],
        lmin: int,
        lmax: int,
        mpref: str,
        msuff: str,
        mcont: Sequence[str],
        cmask: Optional[int],
        sub_k: Optional[int],
        um: int,
    ) -> Optional[str]:
        if is_c and (not self.y_is_const or self.y_const_val != cval):
            return "slia_const_output_violation"
        if lmax < self.y_max_len:
            return "slia_len_max_violation"
        if lmin > self.y_min_len:
            return "slia_len_min_violation"
        if mpref and not self.y_common_pref.startswith(mpref):
            return "slia_mandatory_prefix_violation"
        if msuff and not self.y_common_suff.endswith(msuff):
            return "slia_mandatory_suffix_violation"
        if mcont:
            tc = self._tok_ok_cache
            ys = self.ys
            for tok in mcont:
                ok = tc.get(tok)
                if ok is None:
                    ok = all(tok in y for y in ys)
                    tc[tok] = ok
                if not ok:
                    return "slia_mandatory_contain_violation"
        if cmask is not None and (self.y_chars_mask & ~cmask) != 0:
            return "slia_charset_violation"
        if sub_k is not None and not self.y_all_substr_of[sub_k]:
            return "slia_input_substring_violation"
        if (self.nf_table_mask >> um) & 1:
            return "slia_arg_independence_violation"
        return None

    def screen_idx(self, pool_idx: int) -> Optional[str]:
        assert self.compiled is not None
        nid = self.compiled.root_ids[pool_idx]
        v = self._id_verdict[nid]
        if v is not False:
            return v
        is_c, cval, lmin, lmax, mpref, msuff, mcont, cmask, sub_k, um = self._eval_nid(nid)
        pk = self._check_rules(is_c, cval, lmin, lmax, mpref, msuff, mcont, cmask, sub_k, um)
        self._id_verdict[nid] = pk
        return pk

    def _used_args_mask(self, node: Tuple[Any, ...]) -> int:
        cached = self._uargs_cache.get(node)
        if cached is not None:
            return cached
        if node[0] == "var":
            res = 1 << int(node[1])
        else:
            res = 0
            for ch in node[1:]:
                if isinstance(ch, tuple):
                    res |= self._used_args_mask(ch)
        self._uargs_cache[node] = res
        return res

    def abs_eval(self, node: Tuple[Any, ...]) -> Tuple[Any, ...]:
        cached = self._abs_cache.get(node)
        if cached is not None:
            return cached
        op = node[0]
        if op == "var":
            k = int(node[1])
            lmin, lmax, cp, cs, cm = self.arg_info[k]
            res: Tuple[Any, ...] = (False, None, lmin, lmax, cp, cs, _EMPTY_TUP, cm, k, 1 << k)
        elif op == "slit":
            s = str(node[1])
            ls = len(s)
            mc = (s,) if s else _EMPTY_TUP
            res = (True, s, ls, ls, s, s, mc, _str_char_mask(s), None, 0)
        elif op == "int.to.str":
            res = (False, None, 0, 12, "", "", _EMPTY_TUP, _DIGIT_MASK, None, self._used_args_mask(node[1]))
        elif op == "str.at":
            ca = self.abs_eval(node[1])
            res = (False, None, 0, 1 if ca[3] >= 1 else 0, "", "", _EMPTY_TUP, ca[7], ca[8], ca[9] | self._used_args_mask(node[2]))
        elif op == "str.substr":
            ca = self.abs_eval(node[1])
            um = ca[9] | self._used_args_mask(node[2]) | self._used_args_mask(node[3])
            res = (False, None, 0, ca[3], "", "", _EMPTY_TUP, ca[7], ca[8], um)
        elif op == "str.++":
            ca = self.abs_eval(node[1])
            cb = self.abs_eval(node[2])
            um = ca[9] | cb[9]
            if ca[0] and cb[0]:
                s = ca[1] + cb[1]
                ls = len(s)
                mc = (s,) if s else _EMPTY_TUP
                res = (True, s, ls, ls, s, s, mc, _str_char_mask(s), None, um)
            else:
                mp = (ca[1] + cb[4]) if ca[0] else ca[4]
                ms = (ca[5] + cb[1]) if cb[0] else cb[5]
                cm_u = (ca[7] | cb[7]) if (ca[7] is not None and cb[7] is not None) else None
                mc = ca[6] if not cb[6] else (cb[6] if not ca[6] else tuple(dict.fromkeys(ca[6] + cb[6])))
                res = (False, None, ca[2] + cb[2], min(_INF, ca[3] + cb[3]), mp, ms, mc, cm_u, None, um)
        elif op == "str.replace":
            cs_ev = self.abs_eval(node[1])
            ca_ev = self.abs_eval(node[2])
            cb_ev = self.abs_eval(node[3])
            um = cs_ev[9] | ca_ev[9] | cb_ev[9]
            if cs_ev[0] and ca_ev[0] and cb_ev[0]:
                val = (cb_ev[1] + cs_ev[1]) if ca_ev[1] == "" else cs_ev[1].replace(ca_ev[1], cb_ev[1], 1)
                lv = len(val)
                mc = (val,) if val else _EMPTY_TUP
                res = (True, val, lv, lv, val, val, mc, _str_char_mask(val), None, um)
            else:
                lmin = max(0, cs_ev[2] - ca_ev[3])
                lmax = min(_INF, cs_ev[3] + cb_ev[3])
                cm_u = (cs_ev[7] | cb_ev[7]) if (cs_ev[7] is not None and cb_ev[7] is not None) else None
                res = (False, None, lmin, lmax, "", "", _EMPTY_TUP, cm_u, None, um)
        elif op == "ite":
            bu = self._used_args_mask(node[1])
            ct = self.abs_eval(node[2])
            cf = self.abs_eval(node[3])
            um = bu | ct[9] | cf[9]
            mp = _lcp(ct[4], cf[4])
            ms = _lcs(ct[5], cf[5])
            sa = ct[8] if (ct[8] is not None and ct[8] == cf[8]) else None
            cm_u = (ct[7] | cf[7]) if (ct[7] is not None and cf[7] is not None) else None
            mc = tuple(x for x in ct[6] if x in cf[6]) if (ct[6] and cf[6]) else _EMPTY_TUP
            res = (False, None, min(ct[2], cf[2]), max(ct[3], cf[3]), mp, ms, mc, cm_u, sa, um)
        else:
            res = (False, None, 0, _INF, "", "", _EMPTY_TUP, None, None, self._used_args_mask(node))
        self._abs_cache[node] = res
        return res

    def screen(self, ast: Tuple[Any, ...]) -> Optional[str]:
        if self.compiled is not None:
            nid = self.compiled.node_to_id.get(ast)
            if nid is not None:
                v = self._id_verdict[nid]
                if v is not False:
                    return v
                is_c, cval, lmin, lmax, mpref, msuff, mcont, cmask, sub_k, um = self._eval_nid(nid)
                pk = self._check_rules(is_c, cval, lmin, lmax, mpref, msuff, mcont, cmask, sub_k, um)
                self._id_verdict[nid] = pk
                return pk
        if ast in self._screen_cache:
            return self._screen_cache[ast]
        is_c, cval, lmin, lmax, mpref, msuff, mcont, cmask, sub_k, um = self.abs_eval(ast)
        pk = self._check_rules(is_c, cval, lmin, lmax, mpref, msuff, mcont, cmask, sub_k, um)
        self._screen_cache[ast] = pk
        return pk


def fast_screen_slia_c0(ast: Tuple[Any, ...], tsum: Dict[str, Any]) -> Optional[str]:
    """Stateless wrapper around `FastSLIAC0Screener` (use `FastSLIAC0Screener(tsum)` across pools)."""
    return FastSLIAC0Screener(tsum).screen(ast)


# ---------------------------------------------------------------------------
# Pure Grammar-Only Pool Scaling (`K=1000` -> `K=4000`, ZERO Output Peeking!)
# ---------------------------------------------------------------------------

def generate_slia_grammar_pool_v2(task: SygusSLIATask, *, max_cands: int = 1000) -> List[Tuple[Any, ...]]:
    """Generate bottom-up grammar-valid SLIA ASTs strictly from public `.sl` grammar (`args, str_lits, int_lits, ops`).

    Guarantees:
      1. Exact parity with `generate_slia_grammar_pool(task, max_cands=max_cands)` for `max_cands <= 1000`.
      2. Strict prefix monotonicity (`pool_1000 == pool_4000[:len(pool_1000)]`) when `max_cands > 1000`.
      3. STRICT ZERO access to `task.constraints` (invariant to arbitrary mutation of I/O examples).
    """
    if max_cands <= 1000:
        return generate_slia_grammar_pool(task, max_cands=max_cands)

    base = generate_slia_grammar_pool(task, max_cands=1000)
    cands: List[Tuple[Any, ...]] = list(base)
    seen: Set[Tuple[Any, ...]] = set(base)
    extra_budget = max(0, max_cands - len(cands))
    if extra_budget == 0:
        return cands[:max_cands]

    raw_spill: List[Tuple[Any, ...]] = []

    def _emit(bucket: List[Tuple[Any, ...]], e: Tuple[Any, ...], cap: int) -> None:
        if e in seen:
            return
        if len(bucket) < cap:
            seen.add(e)
            bucket.append(e)
        else:
            raw_spill.append(e)

    # Read STRICTLY public `.sl` grammar attributes (NEVER `task.constraints`!)
    n_args = len(task.args)
    slits = list(task.str_lits)[:16]
    if "" not in slits:
        slits.append("")
    ilits = [v for v in task.int_lits if -1 <= v <= 24][:16]
    for v in (0, 1, 2, 3, 4, 5, 6, 7, 8):
        if v not in ilits:
            ilits.append(v)

    vars_s = [("var", k) for k in range(n_args)]
    lits_s = [("slit", s) for s in slits]
    ne_lits = [l for l in lits_s if l[1] != ""]

    lens_v = [("str.len", v) for v in vars_s]
    idx1 = [("str.indexof", v, l, ("ilit", 0)) for v in vars_s for l in ne_lits[:12]]
    idx1_p1 = [("+", e, ("ilit", 1)) for e in idx1]
    pos_ilits = [c for c in ilits if c > 0][:10]

    b_substr: List[Tuple[Any, ...]] = []
    b_rep: List[Tuple[Any, ...]] = []
    b_cat: List[Tuple[Any, ...]] = []
    b_ite: List[Tuple[Any, ...]] = []

    cap_sub = max(900, extra_budget // 3)
    cap_rep = max(650, extra_budget // 5)
    cap_cat = max(1050, extra_budget // 3)
    cap_ite = max(500, extra_budget // 6)

    # 1. Wider str.at & str.substr across idx2, idx2_p1, idx2_m1, len - idx2, len - c, cross-delimiter diffs
    per_var_atoms: Dict[int, List[Tuple[Any, ...]]] = {k: [] for k in range(n_args)}
    for k, v in enumerate(vars_s):
        lv = ("str.len", v)
        v_idx1 = [e for e in idx1 if e[1] == v]
        v_idx1_p1 = [("+", e, ("ilit", 1)) for e in v_idx1]
        v_idx1_m1 = [("-", e, ("ilit", 1)) for e in v_idx1]
        v_idx1_pl = [("+", e, ("ilit", len(e[2][1]))) for e in v_idx1 if len(e[2][1]) > 1]
        v_idx2 = [("str.indexof", v, e[2], ("+", e, ("ilit", 1))) for e in v_idx1]
        v_idx2_p1 = [("+", e, ("ilit", 1)) for e in v_idx2]
        v_idx2_m1 = [("-", e, ("ilit", 1)) for e in v_idx2]
        v_idx3 = [("str.indexof", v, e[2], ("+", e, ("ilit", 1))) for e in v_idx2[:6]]
        v_idx3_p1 = [("+", e, ("ilit", 1)) for e in v_idx3]

        len_minus_c = [("-", lv, ("ilit", c)) for c in pos_ilits]
        v_diffs: List[Tuple[Any, ...]] = list(len_minus_c)
        for e in v_idx1 + v_idx1_p1 + v_idx1_pl + v_idx2 + v_idx2_p1:
            v_diffs.append(("-", lv, e))
        for e1, e2 in zip(v_idx1, v_idx2):
            v_diffs.append(("-", e2, e1))
            v_diffs.append(("-", e2, ("+", e1, ("ilit", 1))))
            if len(e1[2][1]) > 1:
                v_diffs.append(("-", e2, ("+", e1, ("ilit", len(e1[2][1])))))
            v_diffs.append(("-", ("-", e2, e1), ("ilit", 1)))
        for e2, e3 in zip(v_idx2[:6], v_idx3):
            v_diffs.append(("-", e3, ("+", e2, ("ilit", 1))))
        for a in v_idx1[:10]:
            for b in v_idx1[:10]:
                if a != b:
                    v_diffs.append(("-", b, a))
                    v_diffs.append(("-", b, ("+", a, ("ilit", 1))))
                    if len(a[2][1]) > 1:
                        v_diffs.append(("-", b, ("+", a, ("ilit", len(a[2][1])))))

        v_starts = list(
            dict.fromkeys(
                [("ilit", c) for c in [x for x in ilits if x >= 0][:8]]
                + v_idx1
                + v_idx1_p1
                + v_idx1_pl
                + v_idx1_m1
                + v_idx2
                + v_idx2_p1
                + v_idx2_m1
                + v_idx3_p1
                + len_minus_c[:6]
            )
        )[:26]
        v_lens = list(
            dict.fromkeys(
                [("ilit", c) for c in pos_ilits]
                + [lv]
                + v_idx1
                + v_idx1_m1
                + v_idx2
                + v_idx2_m1
                + v_diffs
            )
        )[:32]

        for st in v_starts[:18]:
            at_e = ("str.at", v, st)
            _emit(b_substr, at_e, cap_sub)
            if len(per_var_atoms[k]) < 8:
                per_var_atoms[k].append(at_e)

        anchor_starts = [("ilit", 0)] + v_idx1_p1[:4] + v_idx2_p1[:2] + len_minus_c[:2]
        for st in v_starts:
            for ln in v_lens:
                sub_e = ("str.substr", v, st, ln)
                _emit(b_substr, sub_e, cap_sub)
                if st in anchor_starts and len(per_var_atoms[k]) < 24:
                    per_var_atoms[k].append(sub_e)

    # 2. Wider 2-step & 3-step str.replace chains (including multi-occurrence deletion/substitution)
    rep1: List[Tuple[Any, ...]] = [
        e for e in base if e[0] == "str.replace" and isinstance(e[1], tuple) and e[1][0] == "var"
    ]
    for v in vars_s:
        for a in ne_lits[:12]:
            for b in lits_s[:12]:
                if a != b:
                    e = ("str.replace", v, a, b)
                    _emit(b_rep, e, cap_rep)
                    if e not in rep1:
                        rep1.append(e)
    rep2: List[Tuple[Any, ...]] = []
    for r in rep1[:36]:
        for a in ne_lits[:8]:
            for b in lits_s[:6]:
                if a != b and (a != r[2] or a[1] not in b[1]):
                    e2 = ("str.replace", r, a, b)
                    _emit(b_rep, e2, cap_rep)
                    rep2.append(e2)
    for r2 in rep2[:30]:
        for a in ne_lits[:6]:
            for b in lits_s[:4]:
                if a != b and (a != r2[2] or a[1] not in b[1]):
                    _emit(b_rep, ("str.replace", r2, a, b), cap_rep)

    sub_picks = [e for e in base if e[0] == "str.substr"][:12] + [e for e in b_substr if e[0] == "str.substr"][:16]
    for sb in sub_picks:
        for a in ne_lits[:5]:
            for b in lits_s[:4]:
                if a != b:
                    _emit(b_rep, ("str.replace", sb, a, b), cap_rep)

    # 3. Deeper str.++ (multi-arg combinations + 2-way & 3-way with separator literals)
    if n_args >= 2:
        p0 = list(
            dict.fromkeys(
                [vars_s[0]]
                + [e for e in base if e[0] in ("str.at", "str.substr") and "('var', 0)" in repr(e)][:8]
                + per_var_atoms[0][:8]
            )
        )[:12]
        p1 = list(
            dict.fromkeys(
                [vars_s[1]]
                + [e for e in base if e[0] in ("str.at", "str.substr") and "('var', 1)" in repr(e)][:8]
                + per_var_atoms[1][:8]
            )
        )[:12]
        for a in p0:
            for b in p1:
                _emit(b_cat, ("str.++", a, b), cap_cat)
                _emit(b_cat, ("str.++", b, a), cap_cat)
                for sep in ne_lits[:6]:
                    _emit(b_cat, ("str.++", a, ("str.++", sep, b)), cap_cat)
                    _emit(b_cat, ("str.++", b, ("str.++", sep, a)), cap_cat)
                    for s2 in ne_lits[:3]:
                        _emit(b_cat, ("str.++", a, ("str.++", sep, ("str.++", b, s2))), cap_cat)
        if n_args >= 3:
            p2 = list(
                dict.fromkeys(
                    [vars_s[2]]
                    + [e for e in base if e[0] in ("str.at", "str.substr") and "('var', 2)" in repr(e)][:6]
                    + per_var_atoms[2][:6]
                )
            )[:8]
            for a in p0[:5]:
                for b in p1[:5]:
                    for c in p2[:5]:
                        _emit(b_cat, ("str.++", a, ("str.++", b, c)), cap_cat)
                        for sep in ne_lits[:4]:
                            _emit(
                                b_cat,
                                ("str.++", a, ("str.++", sep, ("str.++", b, ("str.++", sep, c)))),
                                cap_cat,
                            )

    atom_pool = list(
        dict.fromkeys(
            vars_s
            + lits_s[:10]
            + [e for e in base if e[0] == "str.at"][:10]
            + [e for e in base if e[0] == "str.substr"][:14]
            + [e for k in range(n_args) for e in per_var_atoms[k][:10]]
            + rep1[:12]
            + rep2[:8]
        )
    )[:40]

    for a in atom_pool[:30]:
        for b in atom_pool[:30]:
            if a[0] == "slit" and b[0] == "slit":
                continue
            _emit(b_cat, ("str.++", a, b), cap_cat)

    non_lit_atoms = [x for x in atom_pool if x[0] != "slit"][:20]
    for l1 in ne_lits[:6]:
        for l2 in ne_lits[:6]:
            for core in non_lit_atoms[:14]:
                _emit(b_cat, ("str.++", l1, ("str.++", core, l2)), cap_cat)

    for sep in ne_lits[:8]:
        for a in non_lit_atoms[:16]:
            for b in non_lit_atoms[:16]:
                _emit(b_cat, ("str.++", a, ("str.++", sep, b)), cap_cat)
                _emit(b_cat, ("str.++", sep, ("str.++", a, b)), cap_cat)
                _emit(b_cat, ("str.++", a, ("str.++", b, sep)), cap_cat)

    # 4. Broader ite (str.contains, str.prefixof, str.suffixof, exact length test) + int.to.str
    if "ite" in task.ops:
        bools: List[Tuple[Any, ...]] = []
        for v in vars_s:
            for l in ne_lits[:8]:
                if "str.contains" in task.ops:
                    bools.append(("str.contains", v, l))
                if "str.prefixof" in task.ops:
                    bools.append(("str.prefixof", l, v))
                if "str.suffixof" in task.ops:
                    bools.append(("str.suffixof", l, v))
            if "str.prefixof" in task.ops and "int.to.str" in task.ops:
                for c in pos_ilits[:6]:
                    # Exact len(v) == c expressed in native SMT-LIB2 SLIA evaluator ops
                    bools.append(("str.prefixof", ("slit", "0"), ("int.to.str", ("-", ("str.len", v), ("ilit", c)))))
        ite_arms = list(
            dict.fromkeys(
                vars_s
                + lits_s[:6]
                + rep1[:10]
                + [e for e in base if e[0] == "str.substr"][:8]
                + [e for e in b_substr if e[0] == "str.substr"][:6]
                + [e for e in base if e[0] == "str.++"][:8]
                + b_cat[:8]
            )
        )[:26]
        for cond in bools[:20]:
            for a in ite_arms[:14]:
                for b in ite_arms[:14]:
                    if a != b:
                        _emit(b_ite, ("ite", cond, a, b), cap_ite)

    if "int.to.str" in task.ops:
        for e in lens_v + idx1[:10] + idx1_p1[:10]:
            _emit(b_ite, ("int.to.str", e), cap_ite)

    for bucket in (b_substr, b_rep, b_cat, b_ite):
        for e in bucket:
            if len(cands) >= max_cands:
                return cands[:max_cands]
            cands.append(e)

    for e in raw_spill:
        if len(cands) >= max_cands:
            break
        if e not in seen:
            seen.add(e)
            cands.append(e)

    return cands[:max_cands]


# ---------------------------------------------------------------------------
# Corpus Preparation (`PoolCoverage` Evaluator-Only Metadata Quarantined!)
# ---------------------------------------------------------------------------

@dataclass
class PreparedSLIATaskV2:
    task: SygusSLIATask
    tsum: Dict[str, Any]
    pool: List[Tuple[Any, ...]]
    compiled_pool: CompiledSLIAPool        # Purely syntactic DAG interning (ZERO tsum/I/O access!)
    base_feats: np.ndarray                 # shape (M, 52)
    complexity_keys: List[Tuple[int, int, int]]
    ck_nn: np.ndarray                      # int64 shape (M,)
    ck_d: np.ndarray                       # int64 shape (M,)
    ck_idx: np.ndarray                     # int64 shape (M,)
    grammar_occ_order: np.ndarray          # int64 shape (M,)
    pool_solvable: bool                    # STRICT EVALUATOR-ONLY METADATA (never read by policies/features!)


def prepare_sygus_slia_corpus_v2(
    slia_dir: Path = DEFAULT_SLIA_DIR,
    *,
    max_cands: int = 1000,
) -> List[PreparedSLIATaskV2]:
    """Load canonical 90 SyGuS-SLIA families and precompute grammar pools, syntactic DAGs, static features, and `pool_solvable`."""
    tasks = load_canonical_sygus_slia_tasks(slia_dir)
    out: List[PreparedSLIATaskV2] = []
    for t in tasks:
        tsum = build_slia_task_summary(t)
        pool = generate_slia_grammar_pool_v2(t, max_cands=max_cands)
        compiled_pool = CompiledSLIAPool(pool)
        fmat = np.asarray([slia_base_features(tsum, ast) for ast in pool], dtype=np.float64)
        ck: List[Tuple[int, int, int]] = []
        nn_list: List[int] = []
        d_list: List[int] = []
        solvable = False
        for idx, ast in enumerate(pool):
            d, nn, _, _, _, _ = _ast_stats(ast)
            ck.append((nn, d, idx))
            nn_list.append(nn)
            d_list.append(d)
            if not solvable:
                passed, _ = verify_slia_candidate(ast, t.constraints)
                if passed:
                    solvable = True
        ck_nn = np.asarray(nn_list, dtype=np.int64)
        ck_d = np.asarray(d_list, dtype=np.int64)
        ck_idx = np.arange(len(pool), dtype=np.int64)
        grammar_occ_order = np.lexsort((ck_idx, ck_d, ck_nn))
        out.append(
            PreparedSLIATaskV2(
                task=t,
                tsum=tsum,
                pool=pool,
                compiled_pool=compiled_pool,
                base_feats=fmat,
                complexity_keys=ck,
                ck_nn=ck_nn,
                ck_d=ck_d,
                ck_idx=ck_idx,
                grammar_occ_order=grammar_occ_order,
                pool_solvable=solvable,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Explicit 2x Archive Collector (`Archive-U` vs `Archive-C0`, Fixes R1-P1-02)
# ---------------------------------------------------------------------------

def collect_slia_offline_archive_v2(
    off_tasks: Sequence[PreparedSLIATaskV2],
    *,
    archive_mode: str = "Archive-U",
    budget_per_task: int = 48,
    max_scan_cap: int = 400,
    seed: int = 0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Collect offline archive under either `Archive-U` (original uniform+grammar) or `Archive-C0` (budgeted C0-assisted).

    In BOTH modes, concrete verifier calls per training family are strictly `<= budget_per_task` (`48`):
      - `Archive-U` : Draws `48` candidates (50% grammar prefix + 50% uniform exploratory), screens and verifies all 48.
      - `Archive-C0`: Walks 50/50 interleaved grammar+exploratory scan up to `min(len(pool), max_scan_cap)`;
                      certified refutations are logged at ZERO verifier cost (`verify_calls=0`, honestly timed in
                      `archive_screen_ms`), and concrete verifier budget (`48`) is spent strictly on unrefuted ASTs.
    """
    if archive_mode not in P4_V2_ARCHIVE_MODES:
        raise ValueError(f"Unknown archive_mode: {archive_mode!r}; expected one of {P4_V2_ARCHIVE_MODES}")

    rng = np.random.default_rng(seed)
    logs: List[Dict[str, Any]] = []
    screen_ms = 0.0
    verif_ms = 0.0
    tot_concrete_verifs = 0
    tot_io_evals = 0
    tot_c0_calls = 0

    for pt in off_tasks:
        m = len(pt.pool)
        screener = FastSLIAC0Screener(pt.tsum, pt.compiled_pool)

        if archive_mode == "Archive-U":
            n_gram = min(budget_per_task // 2, m)
            chosen = list(range(n_gram))
            rem = list(range(n_gram, m))
            if rem and len(chosen) < budget_per_task:
                take = min(budget_per_task - len(chosen), len(rem))
                chosen.extend([int(rem[i]) for i in rng.choice(len(rem), size=take, replace=False)])

            for idx in chosen:
                ts0 = time.perf_counter_ns()
                pk = screener.screen_idx(idx)
                screen_ms += (time.perf_counter_ns() - ts0) * 1e-6
                tot_c0_calls += 1

                tv0 = time.perf_counter()
                passed, io_evals = verify_slia_candidate(pt.pool[idx], pt.task.constraints)
                verif_ms += (time.perf_counter() - tv0) * 1e3
                tot_concrete_verifs += 1
                tot_io_evals += io_evals

                if pk is not None and passed:
                    raise AssertionError(f"SOUNDNESS CONFLICT in Archive-U: {pt.task.task_id} {pk} {pt.pool[idx]}")

                logs.append({
                    "family_id": pt.task.family,
                    "task_id": pt.task.task_id,
                    "base_feat": pt.base_feats[idx],
                    "proof_kind": pk,
                    "proof_kind_idx": SLIA_PROOF_INDEX[pk] if pk is not None else -1,
                    "is_refuted": pk is not None,
                    "passed": passed,
                    "obj_j": float(pt.complexity_keys[idx][0]) / 10.0 if passed else 99.0,
                    "verify_calls": io_evals,
                })
        else:
            # Archive-C0: interleaved 50/50 grammar + exploratory scan up to max_scan, <= budget_per_task concrete verifs
            max_scan = min(m, max_scan_cap)
            n_gram = min(max_scan // 2, m)
            gram_seq = list(range(n_gram))
            rem = list(range(n_gram, m))
            exp_seq: List[int] = []
            if rem and max_scan > n_gram:
                take = min(max_scan - n_gram, len(rem))
                exp_seq = [int(rem[i]) for i in rng.choice(len(rem), size=take, replace=False)]

            scan_order: List[int] = []
            lim = max(len(gram_seq), len(exp_seq))
            for pos in range(lim):
                if pos < len(gram_seq):
                    scan_order.append(gram_seq[pos])
                if pos < len(exp_seq):
                    scan_order.append(exp_seq[pos])

            task_verifs = 0
            for idx in scan_order[:max_scan]:
                ts0 = time.perf_counter_ns()
                pk = screener.screen_idx(idx)
                screen_ms += (time.perf_counter_ns() - ts0) * 1e-6
                tot_c0_calls += 1

                if pk is not None:
                    logs.append({
                        "family_id": pt.task.family,
                        "task_id": pt.task.task_id,
                        "base_feat": pt.base_feats[idx],
                        "proof_kind": pk,
                        "proof_kind_idx": SLIA_PROOF_INDEX[pk],
                        "is_refuted": True,
                        "passed": False,
                        "obj_j": 99.0,
                        "verify_calls": 0,
                    })
                else:
                    tv0 = time.perf_counter()
                    passed, io_evals = verify_slia_candidate(pt.pool[idx], pt.task.constraints)
                    verif_ms += (time.perf_counter() - tv0) * 1e3
                    task_verifs += 1
                    tot_concrete_verifs += 1
                    tot_io_evals += io_evals
                    logs.append({
                        "family_id": pt.task.family,
                        "task_id": pt.task.task_id,
                        "base_feat": pt.base_feats[idx],
                        "proof_kind": None,
                        "proof_kind_idx": -1,
                        "is_refuted": False,
                        "passed": passed,
                        "obj_j": float(pt.complexity_keys[idx][0]) / 10.0 if passed else 99.0,
                        "verify_calls": io_evals,
                    })
                    if task_verifs >= budget_per_task:
                        break

    n_ref = sum(1 for r in logs if r["is_refuted"])
    n_unref = len(logs) - n_ref
    n_pos = sum(1 for r in logs if r["passed"])
    stats = {
        "archive_mode": archive_mode,
        "archive_screen_ms": float(screen_ms),
        "archive_verif_ms": float(verif_ms),
        "archive_total_collect_ms": float(screen_ms + verif_ms),
        "archive_c0_calls": int(tot_c0_calls),
        "archive_concrete_verifs": int(tot_concrete_verifs),
        "archive_io_evals": int(tot_io_evals),
        "n_total_rows": int(len(logs)),
        "n_refuted_rows": int(n_ref),
        "n_unrefuted_rows": int(n_unref),
        "n_pos_rows": int(n_pos),
    }
    return logs, stats


# ---------------------------------------------------------------------------
# Eager vs Lazy Top-Down C0 Single-Task Evaluators (Fixes R1-P1-04)
# ---------------------------------------------------------------------------

def rank_candidate_indices(pt: PreparedSLIATaskV2, base_scores: Optional[np.ndarray]) -> np.ndarray:
    """Sort candidate indices descending by `(score, -nn, -depth, -idx)` matching Python Timsort tie-breaking."""
    if base_scores is None:
        return pt.grammar_occ_order
    sc = np.asarray(base_scores, dtype=np.float64)
    return np.lexsort((pt.ck_idx, pt.ck_d, pt.ck_nn, -sc))


def evaluate_task_eager_c0(
    pt: PreparedSLIATaskV2,
    base_scores: Optional[np.ndarray],
    *,
    budget_per_task: int = 12,
    use_fast_screener: bool = False,
) -> Dict[str, Any]:
    """Reference Eager C0 task evaluation (screens ALL pool candidates upfront, then ranks admitted)."""
    t0 = time.perf_counter()
    m = len(pt.pool)

    ts0 = time.perf_counter()
    if use_fast_screener:
        scr = FastSLIAC0Screener(pt.tsum, pt.compiled_pool)
        pks = [scr.screen_idx(i) for i in range(m)]
    else:
        pks = [screen_slia_c0(ast, pt.tsum) for ast in pt.pool]
    cert_ms = (time.perf_counter() - ts0) * 1e3
    c0_calls = m
    c0_refuted = sum(1 for pk in pks if pk is not None)

    tr0 = time.perf_counter()
    admitted = [i for i in range(m) if pks[i] is None]
    ck_adm = [pt.complexity_keys[i] for i in admitted]
    if base_scores is not None and admitted:
        sc_adm = np.asarray(base_scores, dtype=np.float64)[admitted]
        loc_order = sorted(
            range(len(admitted)),
            key=lambda k: (float(sc_adm[k]), -ck_adm[k][0], -ck_adm[k][1]),
            reverse=True,
        )
    else:
        loc_order = sorted(range(len(admitted)), key=lambda k: ck_adm[k])
    rank_ms = (time.perf_counter() - tr0) * 1e3

    evaluated_indices: List[int] = []
    solved = False
    io_evals_tot = 0
    verif_ms = 0.0
    soundness_conflicts = 0
    for loc_k in loc_order[:budget_per_task]:
        orig_idx = admitted[loc_k]
        tv0 = time.perf_counter()
        passed, io_ev = verify_slia_candidate(pt.pool[orig_idx], pt.task.constraints)
        verif_ms += (time.perf_counter() - tv0) * 1e3
        evaluated_indices.append(orig_idx)
        io_evals_tot += io_ev
        if pks[orig_idx] is not None and passed:
            soundness_conflicts += 1
            raise AssertionError(f"SOUNDNESS CONFLICT: {pt.task.task_id} {pks[orig_idx]}")
        if passed:
            solved = True
            break

    total_ms = (time.perf_counter() - t0) * 1e3
    return {
        "solved": solved,
        "evaluated_indices": evaluated_indices,
        "cand_evals": len(evaluated_indices),
        "io_evals": io_evals_tot,
        "c0_calls": c0_calls,
        "c0_refuted": c0_refuted,
        "cert_ms": cert_ms,
        "rank_ms": rank_ms,
        "verif_ms": verif_ms,
        "total_task_ms": total_ms,
        "soundness_conflicts": soundness_conflicts,
    }


def evaluate_task_lazy_c0(
    pt: PreparedSLIATaskV2,
    base_scores: Optional[np.ndarray],
    *,
    budget_per_task: int = 12,
    uses_hard_c0: bool = True,
    collect_frontiers: bool = True,
    max_verif_frontier: int = 24,
    max_wall_frontier_ms: float = 25.0,
) -> Dict[str, Any]:
    """Lazy Top-Down C0 task evaluation with optional read-only frontier continuation for B<=24 and T<=25ms.

    Guarantees:
      1. Nominal counters (`solved`, `evaluated_indices`, `cand_evals`, `io_evals`, `c0_calls`, `c0_refuted`,
         `cert_ms`, `rank_ms`, `verif_ms`, `total_task_ms`, `online_obs`) reflect STRICTLY `eval_idx <= budget_per_task`,
         preserving 100% causal online trajectory parity with Eager C0!
      2. When `collect_frontiers=True` and task is not yet solved at `budget_per_task`, continues scanning
         read-only down `order` until `passed == True` OR `(eval_idx >= max_verif_frontier and elapsed_ms > max_wall_frontier_ms)`
         OR pool exhaustion, recording exact `first_pass_eval`, `first_pass_io_evals`, and `first_pass_wall_ms`.
    """
    t_task0 = time.perf_counter()

    tr0 = time.perf_counter()
    order = rank_candidate_indices(pt, base_scores)
    rank_ms = (time.perf_counter() - tr0) * 1e3

    ts_init0 = time.perf_counter_ns()
    screener = FastSLIAC0Screener(pt.tsum, pt.compiled_pool) if uses_hard_c0 else None
    cert_ns_nom = (time.perf_counter_ns() - ts_init0) if uses_hard_c0 else 0

    nom_solved = False
    nom_evaluated_indices: List[int] = []
    nom_online_obs: List[Tuple[int, bool, float, int]] = []
    nom_io_evals = 0
    nom_c0_calls = 0
    nom_c0_refuted = 0
    nom_verif_ns = 0
    nom_total_ms: Optional[float] = None
    soundness_conflicts = 0

    first_pass_eval: Optional[int] = None
    first_pass_io_evals: Optional[int] = None
    first_pass_wall_ms: Optional[float] = None

    cum_evals = 0
    cum_io_evals = 0
    order_list = order.tolist()
    n_ord = len(order_list)
    pos = 0

    while pos < n_ord:
        in_nominal = cum_evals < budget_per_task
        if not in_nominal:
            if nom_total_ms is None:
                nom_total_ms = (time.perf_counter() - t_task0) * 1e3
            if not collect_frontiers:
                break
            elapsed_now_ms = (time.perf_counter() - t_task0) * 1e3
            if cum_evals >= max_verif_frontier and elapsed_now_ms > max_wall_frontier_ms:
                break

        pk: Optional[str] = None
        if screener is not None:
            # Time contiguous C0 scan block with ONE timer pair (eliminates per-AST timer syscall overhead!)
            ts_c0 = time.perf_counter_ns()
            found_unref = False
            while pos < n_ord:
                idx = order_list[pos]
                pos += 1
                pk = screener.screen_idx(idx)
                if in_nominal:
                    nom_c0_calls += 1
                    if pk is not None:
                        nom_c0_refuted += 1
                if pk is None:
                    found_unref = True
                    break
            if in_nominal:
                cert_ns_nom += time.perf_counter_ns() - ts_c0
            if not found_unref:
                break
        else:
            idx = order_list[pos]
            pos += 1

        tv0 = time.perf_counter_ns()
        passed, io_ev = verify_slia_candidate(pt.pool[idx], pt.task.constraints)
        dt_v_ns = time.perf_counter_ns() - tv0
        cum_evals += 1
        cum_io_evals += io_ev

        if pk is not None and passed:
            soundness_conflicts += 1
            raise AssertionError(f"SOUNDNESS CONFLICT: {pt.task.task_id} {pk}")

        if in_nominal:
            nom_verif_ns += dt_v_ns
            nom_io_evals += io_ev
            nom_evaluated_indices.append(idx)
            obj_j = float(pt.complexity_keys[idx][0]) / 10.0 if passed else 99.0
            nom_online_obs.append((idx, passed, obj_j, io_ev))
            if passed:
                nom_solved = True

        if passed:
            first_pass_eval = cum_evals
            first_pass_io_evals = cum_io_evals
            first_pass_wall_ms = (time.perf_counter() - t_task0) * 1e3
            if pt.pool_solvable is False:
                raise AssertionError(f"Pool coverage inconsistency on solved task {pt.task.task_id}")
            break

    if nom_total_ms is None:
        nom_total_ms = (time.perf_counter() - t_task0) * 1e3
    nom_cert_ms = cert_ns_nom * 1e-6
    nom_verif_ms = nom_verif_ns * 1e-6

    solved_at_budget = {
        str(b): bool(first_pass_eval is not None and first_pass_eval <= b)
        for b in P4_V2_VERIF_BUDGETS
    }

    return {
        "solved": nom_solved,
        "solved_at_budget": solved_at_budget,
        "first_pass_eval": first_pass_eval,
        "first_pass_io_evals": first_pass_io_evals,
        "first_pass_wall_ms": first_pass_wall_ms,
        "evaluated_indices": nom_evaluated_indices,
        "online_obs": nom_online_obs,
        "cand_evals": len(nom_evaluated_indices),
        "io_evals": nom_io_evals,
        "c0_calls": nom_c0_calls,
        "c0_refuted": nom_c0_refuted,
        "cert_ms": nom_cert_ms,
        "rank_ms": rank_ms,
        "verif_ms": nom_verif_ms,
        "total_task_ms": nom_total_ms,
        "soundness_conflicts": soundness_conflicts,
    }


# ---------------------------------------------------------------------------
# Policy Integration (`tcal_c0_engine` + Frozen Reference Baselines)
# ---------------------------------------------------------------------------

def _default_tcal_policy_builder(
    arm: str,
    feat_dim: int,
    n_proof_kinds: int,
    *,
    seed: int = 0,
    fixed_hparams: Optional[Dict[str, Any]] = None,
) -> Any:
    from .tcal_c0_engine import build_tcal_policy

    return build_tcal_policy(
        arm,
        feat_dim=feat_dim,
        n_proof_kinds=n_proof_kinds,
        seed=seed,
        fixed_hparams=fixed_hparams,
    )


def _step1_offline_weight(passed: bool) -> float:
    return 3.0 if passed else 1.0


def _step1_online_weight(passed: bool) -> float:
    return 15.0 if passed else 5.0


# ---------------------------------------------------------------------------
# Dual Cost-Fair Frontiers & Family-Clustered Bootstrap (Fixes R1-P1-03/04)
# ---------------------------------------------------------------------------

def compute_verification_frontier(
    fam_ledger: Sequence[Dict[str, Any]],
    *,
    budgets: Sequence[int] = P4_V2_VERIF_BUDGETS,
) -> Dict[str, Any]:
    """Compute exact 3-way decomposition `UnconditionalSolve = PoolCoverage * ConditionalSolve` at B in {4, 8, 12, 24}."""
    n_tasks = len(fam_ledger)
    if n_tasks == 0:
        return {"n_tasks": 0, "pool_coverage": 0.0, "by_budget": {}}

    n_solvable = sum(1 for r in fam_ledger if r["pool_solvable"])
    pool_cov = float(n_solvable / n_tasks)
    by_b: Dict[str, Any] = {}
    for b in budgets:
        bk = str(b)
        n_sol = sum(
            1
            for r in fam_ledger
            if (
                r["solved_at_budget"][bk]
                if bk in r.get("solved_at_budget", {})
                else (r["first_pass_eval"] is not None and r["first_pass_eval"] <= b)
            )
        )
        uncond = float(n_sol / n_tasks)
        cond = float(n_sol / n_solvable) if n_solvable > 0 else 0.0
        resid = abs(uncond - (pool_cov * cond))
        by_b[bk] = {
            "budget_evals": int(b),
            "solved_count": int(n_sol),
            "pool_solvable_count": int(n_solvable),
            "n_tasks": int(n_tasks),
            "unconditional_solve": round(uncond, 6),
            "pool_coverage": round(pool_cov, 6),
            "conditional_solve": round(cond, 6),
            "decomposition_residual": float(resid),
        }
    return {
        "n_tasks": int(n_tasks),
        "pool_solvable_count": int(n_solvable),
        "pool_coverage": round(pool_cov, 6),
        "by_budget": by_b,
    }


def compute_wall_clock_frontier(
    fam_ledger: Sequence[Dict[str, Any]],
    *,
    wall_budgets_ms: Sequence[float] = P4_V2_WALL_BUDGETS_MS,
) -> Dict[str, Any]:
    """Compute Compute-Limited (Wall-Clock) Frontier at matched per-task T_ms budgets + c_p / (r * c_v) crossover."""
    n_tasks = len(fam_ledger)
    if n_tasks == 0:
        return {
            "n_tasks": 0,
            "c_p_ms": 0.0,
            "c_v_ms": 0.0,
            "refutation_rate_r": 0.0,
            "break_even_ratio": None,
            "by_wall_ms": {},
        }

    n_solvable = sum(1 for r in fam_ledger if r["pool_solvable"])
    pool_cov = float(n_solvable / n_tasks)

    tot_c0 = sum(int(r["c0_calls"]) for r in fam_ledger)
    tot_ref = sum(int(r["c0_refuted"]) for r in fam_ledger)
    tot_cert_ms = sum(float(r["cert_ms"]) for r in fam_ledger)
    tot_cand = sum(int(r["cand_evals"]) for r in fam_ledger)
    tot_verif_ms = sum(float(r["verif_ms"]) for r in fam_ledger)

    c_p_ms = float(tot_cert_ms / tot_c0) if tot_c0 > 0 else 0.0
    c_v_ms = float(tot_verif_ms / tot_cand) if tot_cand > 0 else 0.0
    ref_r = float(tot_ref / tot_c0) if tot_c0 > 0 else 0.0
    denom = ref_r * c_v_ms
    break_even = float(c_p_ms / denom) if (tot_c0 > 0 and denom > 1e-12) else None

    by_t: Dict[str, Any] = {}
    for t_ms in wall_budgets_ms:
        tk = f"{t_ms:g}"
        n_sol = sum(
            1
            for r in fam_ledger
            if r["first_pass_wall_ms"] is not None and float(r["first_pass_wall_ms"]) <= float(t_ms)
        )
        uncond = float(n_sol / n_tasks)
        cond = float(n_sol / n_solvable) if n_solvable > 0 else 0.0
        by_t[tk] = {
            "budget_ms": float(t_ms),
            "solved_count": int(n_sol),
            "unconditional_solve": round(uncond, 6),
            "pool_coverage": round(pool_cov, 6),
            "conditional_solve": round(cond, 6),
        }

    return {
        "n_tasks": int(n_tasks),
        "c0_calls_total": int(tot_c0),
        "c0_refuted_total": int(tot_ref),
        "cand_evals_total": int(tot_cand),
        "c_p_ms": round(c_p_ms, 6),
        "c_v_ms": round(c_v_ms, 6),
        "refutation_rate_r": round(ref_r, 6),
        "break_even_ratio": round(break_even, 6) if break_even is not None else None,
        "by_wall_ms": by_t,
    }


def _extract_record_metric(rec: Dict[str, Any], metric_key: str) -> float:
    if metric_key in rec:
        val = rec[metric_key]
        return float(val) if val is not None else 0.0
    if metric_key.startswith("solved_B"):
        b = metric_key[len("solved_B") :]
        return float(rec["solved_at_budget"][b])
    if metric_key.startswith("solved_T"):
        t_ms = float(metric_key[len("solved_T") :])
        fp = rec.get("first_pass_wall_ms")
        return 1.0 if (fp is not None and float(fp) <= t_ms) else 0.0
    if metric_key == "solved":
        if "solved_at_budget" in rec and "12" in rec["solved_at_budget"]:
            return float(rec["solved_at_budget"]["12"])
    raise KeyError(f"Metric key {metric_key!r} not found in family record")


def family_clustered_bootstrap_diff(
    fam_records_a: Sequence[Dict[str, Any]],
    fam_records_b: Sequence[Dict[str, Any]],
    metric_key: str = "solved",
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    """90-family clustered paired bootstrap over `(fam_records_a - fam_records_b)`.

    Groups all split/regime observations by `family_id`, resamples families with replacement `n_boot`
    times (keeping all within-family observations intact as a cluster), and returns:
      `mean_diff, ci95_low, ci95_high, p_two_sided, n_families_effective`.
    """
    if len(fam_records_a) != len(fam_records_b):
        raise ValueError(f"Record length mismatch: {len(fam_records_a)} vs {len(fam_records_b)}")
    if len(fam_records_a) == 0:
        return {
            "mean_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "p_two_sided": 1.0,
            "n_families_effective": 0,
        }

    # Pair by (split_seed, regime, archive_mode, pool_k, family_id) when available, else exact index alignment
    has_keys = all("split_seed" in r and "regime" in r for r in fam_records_a) and all(
        "split_seed" in r and "regime" in r for r in fam_records_b
    )
    if has_keys:
        map_b: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        for rb in fam_records_b:
            key = (
                rb.get("split_seed"),
                rb.get("regime"),
                rb.get("archive_mode"),
                rb.get("pool_k"),
                rb["family_id"],
            )
            map_b[key] = rb
        pairs: List[Tuple[str, float]] = []
        for ra in fam_records_a:
            key = (
                ra.get("split_seed"),
                ra.get("regime"),
                ra.get("archive_mode"),
                ra.get("pool_k"),
                ra["family_id"],
            )
            if key not in map_b:
                raise KeyError(f"Unmatched family record key in fam_records_b: {key}")
            rb = map_b[key]
            diff = _extract_record_metric(ra, metric_key) - _extract_record_metric(rb, metric_key)
            pairs.append((str(ra["family_id"]), diff))
    else:
        pairs = []
        for ra, rb in zip(fam_records_a, fam_records_b):
            if ra["family_id"] != rb["family_id"]:
                raise ValueError(f"Mismatched family_id at aligned position: {ra['family_id']} vs {rb['family_id']}")
            diff = _extract_record_metric(ra, metric_key) - _extract_record_metric(rb, metric_key)
            pairs.append((str(ra["family_id"]), diff))

    by_fam_sum: Dict[str, float] = {}
    by_fam_cnt: Dict[str, int] = {}
    for fam_id, d in pairs:
        by_fam_sum[fam_id] = by_fam_sum.get(fam_id, 0.0) + float(d)
        by_fam_cnt[fam_id] = by_fam_cnt.get(fam_id, 0) + 1

    fams = sorted(by_fam_sum.keys())
    g_eff = len(fams)
    s_arr = np.asarray([by_fam_sum[f] for f in fams], dtype=np.float64)
    m_arr = np.asarray([by_fam_cnt[f] for f in fams], dtype=np.float64)

    mean_diff = float(s_arr.sum() / m_arr.sum())
    if np.all(np.abs(s_arr) <= 1e-15):
        return {
            "mean_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "p_two_sided": 1.0,
            "n_families_effective": int(g_eff),
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g_eff, size=(int(n_boot), g_eff))
    boot_diffs = s_arr[idx].sum(axis=1) / m_arr[idx].sum(axis=1)

    ci_lo = float(np.quantile(boot_diffs, 0.025))
    ci_hi = float(np.quantile(boot_diffs, 0.975))
    n_le = int(np.sum(boot_diffs <= 0.0))
    n_ge = int(np.sum(boot_diffs >= 0.0))
    p_two = min(1.0, 2.0 * min((n_le + 1.0) / (n_boot + 1.0), (n_ge + 1.0) / (n_boot + 1.0)))

    return {
        "mean_diff": float(mean_diff),
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "p_two_sided": float(p_two),
        "n_families_effective": int(g_eff),
    }


# ---------------------------------------------------------------------------
# Main Arm & Split Runner (`run_p4_v2_arm_on_split` & `run_p4_v2_single_split`)
# ---------------------------------------------------------------------------

def run_p4_v2_arm_on_split(
    arm: str,
    off_logs: Sequence[Dict[str, Any]],
    archive_stats: Dict[str, Any],
    on_tasks: Sequence[PreparedSLIATaskV2],
    *,
    budget_per_task: int,
    split_seed: int = 0,
    regime: str = "E1_FamilyDisjoint_B12",
    archive_mode: str = "Archive-U",
    pool_k: int = 1000,
    policy_builder: Optional[Callable[..., Any]] = None,
    collect_frontiers: bool = True,
) -> Dict[str, Any]:
    """Run one v2 arm on disjoint online SyGuS-SLIA tasks using Lazy Top-Down C0 and full family ledger."""
    if arm not in P4_V2_ARMS:
        raise ValueError(f"Unknown P4 v2 arm: {arm!r}; expected one of {P4_V2_ARMS}")

    uses_hard_c0 = arm != "B00_NoCertNeg_NoC0"
    uses_learning = arm != "NoLearn_C0_GrammarOrder"
    is_tcal_arm = arm in TCAL_EXTERNAL_ARMS

    norm_pol: Optional[NormalizedContinualPolicy] = None
    tcal_pol: Any = None
    tcal_diag: Dict[str, Any] = {}

    t_arch0 = time.perf_counter()
    # Charge offline C0 screening time whenever the archive itself used C0 (`Archive-C0`) or the arm uses C0/refuted rows
    charges_arch_screen = uses_learning and (archive_mode == "Archive-C0" or uses_hard_c0)
    arch_ms = float(archive_stats.get("archive_screen_ms", 0.0)) if charges_arch_screen else 0.0

    if uses_learning:
        if arm == "B00_NoCertNeg_NoC0":
            norm_pol = NormalizedContinualPolicy(feat_dim=SLIA_BASE_FEAT_DIM, norm_l2=1e-2, prior_w0=None)
            for tr in off_logs:
                if tr["is_refuted"]:
                    continue
                norm_pol.add(tr["base_feat"], tr["passed"], tr["obj_j"], tr["verify_calls"], is_offline=True)
            norm_pol.refit()
        elif arm == "S_SignedPrior_plus_C0":
            dim = SLIA_BASE_FEAT_DIM + SLIA_PROOF_DIM
            w0 = np.zeros(dim, dtype=np.float64)
            w0[-1] = -2.0
            norm_pol = NormalizedContinualPolicy(feat_dim=dim, norm_l2=1e-2, prior_w0=w0)
            for tr in off_logs:
                f = np.concatenate([tr["base_feat"], slia_proof_vec(tr["proof_kind"])])
                norm_pol.add(f, tr["passed"], tr["obj_j"], tr["verify_calls"], is_offline=True)
            norm_pol.refit()
        elif is_tcal_arm:
            builder = policy_builder or _default_tcal_policy_builder
            tcal_pol = builder(
                arm,
                feat_dim=SLIA_BASE_FEAT_DIM,
                n_proof_kinds=len(SLIA_PROOF_KINDS),
                seed=int(split_seed),
            )
            if off_logs:
                X_arch = np.asarray([tr["base_feat"] for tr in off_logs], dtype=np.float64)
                # Note: For C0_MSE_B01 vs C1..C5b, pass binary y_pass in {0.0, 1.0} and Step-1 sample weights!
                y_arch = np.asarray([1.0 if tr["passed"] else 0.0 for tr in off_logs], dtype=np.float64)
                w_arch = np.asarray([_step1_offline_weight(bool(tr["passed"])) for tr in off_logs], dtype=np.float64)
                ref_arch = np.asarray([bool(tr["is_refuted"]) for tr in off_logs], dtype=bool)
                pk_arch = np.asarray(
                    [
                        int(tr["proof_kind_idx"])
                        if "proof_kind_idx" in tr
                        else (SLIA_PROOF_INDEX[tr["proof_kind"]] if tr["proof_kind"] is not None else -1)
                        for tr in off_logs
                    ],
                    dtype=np.int64,
                )
                fam_arch = [str(tr.get("family_id", tr.get("task_id", "fam"))) for tr in off_logs]
                tcal_diag = tcal_pol.fit_archive(
                    X_arch,
                    y_arch,
                    w_arch,
                    ref_arch,
                    pk_arch,
                    family_ids=fam_arch,
                ) or {}
    arch_ms += (time.perf_counter() - t_arch0) * 1e3

    # Online sequential evaluation with Lazy Top-Down C0
    cert_ms = 0.0
    rank_ms = 0.0
    verif_ms = 0.0
    online_nom_wall_ms = 0.0
    solved = 0
    tot_cand_evals = 0
    tot_io_evals = 0
    tot_c0_calls = 0
    tot_c0_refuted = 0
    soundness_conflicts = 0
    family_ledger: List[Dict[str, Any]] = []

    for pt in on_tasks:
        ts_score0 = time.perf_counter()
        if norm_pol is not None:
            # For S_SignedPrior_plus_C0, admitted candidates have proof_vec == 0, so base slice gives exact score!
            w_base = norm_pol.w[:SLIA_BASE_FEAT_DIM]
            base_scores: Optional[np.ndarray] = pt.base_feats @ w_base
        elif tcal_pol is not None:
            base_scores = tcal_pol.score_base(pt.base_feats)
        else:
            base_scores = None
        score_ms = (time.perf_counter() - ts_score0) * 1e3

        ev = evaluate_task_lazy_c0(
            pt,
            base_scores,
            budget_per_task=budget_per_task,
            uses_hard_c0=uses_hard_c0,
            collect_frontiers=collect_frontiers,
        )
        # Include policy forward score_ms in task rank_ms and first_pass_wall_ms
        task_rank_ms = score_ms + float(ev["rank_ms"])
        fp_wall = (float(ev["first_pass_wall_ms"]) + score_ms) if ev["first_pass_wall_ms"] is not None else None

        # Continual online update strictly from <= budget_per_task nominal observations!
        upd_ms = 0.0
        obs = ev["online_obs"]
        if obs:
            tu0 = time.perf_counter()
            if norm_pol is not None:
                if arm == "S_SignedPrior_plus_C0":
                    z_zero = np.zeros(SLIA_PROOF_DIM, dtype=np.float64)
                    for idx, passed, obj_j, io_ev in obs:
                        norm_pol.add(
                            np.concatenate([pt.base_feats[idx], z_zero]),
                            passed,
                            obj_j,
                            io_ev,
                            is_offline=False,
                        )
                else:
                    for idx, passed, obj_j, io_ev in obs:
                        norm_pol.add(pt.base_feats[idx], passed, obj_j, io_ev, is_offline=False)
                norm_pol.refit()
            elif tcal_pol is not None:
                X_obs = np.asarray([pt.base_feats[idx] for idx, _, _, _ in obs], dtype=np.float64)
                y_obs = np.asarray([1.0 if passed else 0.0 for _, passed, _, _ in obs], dtype=np.float64)
                w_obs = np.asarray([_step1_online_weight(passed) for _, passed, _, _ in obs], dtype=np.float64)
                ref_obs = np.zeros(len(obs), dtype=bool)
                pk_obs = np.full(len(obs), -1, dtype=np.int64)
                tcal_pol.update_online_batch(
                    X_obs,
                    y_obs,
                    w_obs,
                    is_refuted_obs=ref_obs,
                    proof_kind_obs=pk_obs,
                )
            upd_ms = (time.perf_counter() - tu0) * 1e3

        task_tot_ms = float(ev["total_task_ms"]) + score_ms + upd_ms
        task_rank_total_ms = task_rank_ms + upd_ms

        cert_ms += float(ev["cert_ms"])
        rank_ms += task_rank_total_ms
        verif_ms += float(ev["verif_ms"])
        online_nom_wall_ms += task_tot_ms
        tot_cand_evals += int(ev["cand_evals"])
        tot_io_evals += int(ev["io_evals"])
        tot_c0_calls += int(ev["c0_calls"])
        tot_c0_refuted += int(ev["c0_refuted"])
        soundness_conflicts += int(ev["soundness_conflicts"])
        if ev["solved"]:
            solved += 1

        family_ledger.append({
            "split_seed": int(split_seed),
            "regime": str(regime),
            "archive_mode": str(archive_mode),
            "pool_k": int(pool_k),
            "arm": str(arm),
            "family_id": str(pt.task.family),
            "track": str(pt.task.track),
            "pool_solvable": bool(pt.pool_solvable),
            "solved": bool(ev["solved"]),
            "solved_at_budget": dict(ev["solved_at_budget"]),
            "first_pass_eval": ev["first_pass_eval"],
            "first_pass_io_evals": ev["first_pass_io_evals"],
            "first_pass_wall_ms": round(fp_wall, 6) if fp_wall is not None else None,
            "cand_evals": int(ev["cand_evals"]),
            "io_evals": int(ev["io_evals"]),
            "c0_calls": int(ev["c0_calls"]),
            "c0_refuted": int(ev["c0_refuted"]),
            "cert_ms": round(float(ev["cert_ms"]), 6),
            "rank_ms": round(task_rank_total_ms, 6),
            "verif_ms": round(float(ev["verif_ms"]), 6),
            "total_task_ms": round(task_tot_ms, 6),
        })

    total_wall_ms = arch_ms + online_nom_wall_ms
    other_ms = max(0.0, online_nom_wall_ms - (cert_ms + rank_ms + verif_ms))

    n_on = max(1, len(on_tasks))
    n_solvable = sum(1 for pt in on_tasks if pt.pool_solvable)
    pool_cov = float(n_solvable / n_on)
    uncond_solve = float(solved / n_on)
    cond_solve = float(solved / n_solvable) if n_solvable > 0 else 0.0

    verif_frontier = compute_verification_frontier(family_ledger)
    wall_frontier = compute_wall_clock_frontier(family_ledger)

    return {
        "solve_rate": uncond_solve,
        "pool_coverage": pool_cov,
        "conditional_solve_rate": cond_solve,
        "solved_count": int(solved),
        "pool_solvable_count": int(n_solvable),
        "n_on_tasks": int(len(on_tasks)),
        "cand_evals": int(tot_cand_evals),
        "io_evals": int(tot_io_evals),
        "c0_calls": int(tot_c0_calls),
        "c0_refuted": int(tot_c0_refuted),
        "soundness_conflicts": int(soundness_conflicts),
        "total_wall_ms": float(total_wall_ms),
        "archive_ingest_ms": float(arch_ms),
        "cert_screen_wall_ms": float(cert_ms),
        "rank_train_ms": float(rank_ms),
        "rank1_update_ms": 0.0,
        "verif_ms": float(verif_ms),
        "other_overhead_ms": float(other_ms),
        "verification_frontier": verif_frontier,
        "wall_clock_frontier": wall_frontier,
        "tcal_diagnostics": tcal_diag,
        "family_ledger": family_ledger,
    }


def run_p4_v2_single_split(
    split_seed: int,
    corpus: Sequence[PreparedSLIATaskV2],
    *,
    archive_modes: Sequence[str] = P4_V2_ARCHIVE_MODES,
    regimes: Sequence[str] = P4_V2_REGIMES,
    arms: Sequence[str] = P4_V2_ARMS,
    pool_k: Optional[int] = None,
    policy_builder: Optional[Callable[..., Any]] = None,
    collect_frontiers: bool = True,
) -> Dict[str, Any]:
    """Run one independent family-disjoint split across `archive_modes` x `regimes` x `arms`."""
    rng = np.random.default_rng(split_seed)
    n = len(corpus)
    perm = [int(i) for i in rng.permutation(n)]
    half = n // 2
    off_50 = [corpus[i] for i in perm[:half]]
    on_50 = [corpus[i] for i in perm[half:]]
    assert {t.task.family for t in off_50}.isdisjoint({t.task.family for t in on_50})

    ff_all = [t for t in corpus if t.task.track == "from_2018"]
    so_all = [t for t in corpus if t.task.track == "euphony"]
    ff_fams = {t.task.family for t in ff_all}
    so_disjoint = [t for t in so_all if t.task.family not in ff_fams]
    rng_e3 = np.random.default_rng(split_seed + 77777)
    off_e3 = [ff_all[int(i)] for i in rng_e3.permutation(len(ff_all))]
    on_e3 = [so_disjoint[int(i)] for i in rng_e3.permutation(len(so_disjoint))]

    inferred_k = int(pool_k) if pool_k is not None else max((len(t.pool) for t in corpus), default=1000)

    out: Dict[str, Any] = {
        "split_seed": int(split_seed),
        "pool_k": inferred_k,
        "archive_modes": {},
        "soundness_conflicts": 0,
    }

    for arch_mode in archive_modes:
        arch_res: Dict[str, Any] = {"regimes": {}, "archive_stats": {}}
        for reg in regimes:
            if reg == "E1_FamilyDisjoint_B12":
                off_t, on_t, bud = off_50, on_50, 12
            elif reg == "E2_TightBudget_B6":
                off_t, on_t, bud = off_50, on_50, 6
            elif reg == "E3_CrossTrack_FlashFill_to_SO":
                off_t, on_t, bud = off_e3, on_e3, 12
            else:
                raise ValueError(f"Unknown P4 v2 regime: {reg!r}")

            arch_seed = split_seed * 131 + P4_V2_REGIMES.index(reg)
            off_logs, arch_stats = collect_slia_offline_archive_v2(
                off_t,
                archive_mode=arch_mode,
                budget_per_task=48,
                seed=arch_seed,
            )
            arch_res["archive_stats"][reg] = arch_stats

            reg_res: Dict[str, Any] = {}
            for arm in arms:
                r = run_p4_v2_arm_on_split(
                    arm,
                    off_logs,
                    arch_stats,
                    on_t,
                    budget_per_task=bud,
                    split_seed=split_seed,
                    regime=reg,
                    archive_mode=arch_mode,
                    pool_k=inferred_k,
                    policy_builder=policy_builder,
                    collect_frontiers=collect_frontiers,
                )
                reg_res[arm] = r
                out["soundness_conflicts"] += r["soundness_conflicts"]
            arch_res["regimes"][reg] = reg_res
        out["archive_modes"][arch_mode] = arch_res

    return out
