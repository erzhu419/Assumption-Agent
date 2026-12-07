"""Cost-Fair & Identifiable External SyGuS-Comp 2019 PBE_SLIA Benchmark v2 (Round 2 Priority 3).

Upgrades the external SyGuS-SLIA evaluation protocol while keeping frozen P4 (`external_sygus_slia_p4.py`)
100% untouched:
  1. Zero-Duplication Reuse: imports canonical `.sl` parser, concrete SMT-LIB2 evaluator, 9-kind static
     abstract interpreter (`C0`), and 52-dim static feature extractor directly from `external_sygus_slia_p4.py`.
  2. Strict Grammar-Admissible Pool Scaling (`K=1000` -> `K=4000`, ZERO output peeking):
     - Exact prefix parity with `generate_slia_grammar_pool` at `max_cands <= 1000` (`pool_1000 \\subset pool_4000`).
     - Exact `is_slia_grammar_admissible(ast, task)` validator against declared `.sl` `synth-fun` productions;
       100% of `K=1000..4000` expansion tail ASTs are strictly grammar-admissible (desugaring composite
       integers via declared `+`/`-` productions).
     - Reports BOTH `raw_pool_coverage` and `strict_grammar_pool_coverage` with exact 3-way decomposition.
  3. Syntactic DAG Pool Compiler (`CompiledSLIAPool`) + Bitmask `FastSLIAC0Screener` + Lazy Top-Down `C0`:
     - Bit-for-bit identical verdicts to `screen_slia_c0` and exact candidate-sequence parity with Eager `C0`.
     - Symmetric cold vs amortized wall-clock accounting (`cold_total_wall_ms` charging DAG compile, archive
       screening, archive concrete verification, archive fitting, and live online sorting/screening/verif).
  4. Capped Collection-Policy Factor (`Archive-U` vs `Archive-C0`, `<= 48` concrete verifications/family):
     - Explicitly tracks concrete verification spend and symmetric offline `C0` screening cost across all
       learned arms (including `B00_NoCertNeg_NoC0` when discarding refuted archive rows).
  5. Conditional Trace Frontiers + Matched `C0_MSE_B01` Control + Dual-Estimand Family-Clustered Bootstrap:
     - Exact Step-1 quality-adjusted targets (`y_reg`) passed to `C0_MSE_B01` (`< 1e-12` parity with `B01`).
     - Evaluator-only `c_v_skipped_ms` measured on actual `C0`-skipped candidates for exact `c_p / (r * c_v)`.
     - Paired 90-family clustered bootstrap supporting BOTH `pooled_row_weighted` and `equal_regime_macro`
       estimands with strict duplicate-key rejection.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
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
    "C3b_UnTypedMatchedSubspace_C0",
    "C4a_TCAL_Nuclear_C0",
    "C4b_PCST_Subspace_C0",
    "C5a_ShuffledProof_Nuclear_C0",
    "C5b_ShuffledProof_Subspace_C0",
)

P4_V2_ARMS: Tuple[str, ...] = (
    "NoLearn_C0_GrammarOrder",
    "B00_NoCertNeg_NoC0",
    "B11_ProofZeroW0",
    "S_SignedPrior_plus_C0",
) + TCAL_EXTERNAL_ARMS

P4_V2_REGIMES: Tuple[str, ...] = P4_EXTERNAL_REGIMES
P4_V2_ARCHIVE_MODES: Tuple[str, ...] = ("Archive-U", "Archive-C0")
P4_V2_POOL_SIZES: Tuple[int, ...] = (1000, 4000)
P4_V2_VERIF_BUDGETS: Tuple[int, ...] = (4, 8, 12, 24)
P4_V2_WALL_BUDGETS_MS: Tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0)

CONDITIONAL_TRACE_FRONTIER_SEMANTICS: str = (
    "per_task_conditional_trace_under_nominal_continual_policy "
    "(for matched-budget continual runs compare E2_TightBudget_B6 vs E1_FamilyDisjoint_B12)"
)


# ---------------------------------------------------------------------------
# Exact SyGuS `.sl` Grammar Admissibility Validator & Desugaring Helpers (P0-5)
# ---------------------------------------------------------------------------

def is_slia_grammar_admissible(ast: Tuple[Any, ...], task: SygusSLIATask) -> bool:
    """Verify exact sort-typed derivability of `ast` under `task`'s declared `.sl` `synth-fun` grammar."""
    str_set = set(task.str_lits)
    int_set = set(task.int_lits)
    ops = task.ops
    n_args = len(task.args)

    def _infer_sort(node: Any) -> Optional[str]:
        if not isinstance(node, tuple) or not node:
            return None
        op = node[0]
        ln = len(node)
        if op == "var":
            if ln == 2 and isinstance(node[1], int) and not isinstance(node[1], bool) and 0 <= node[1] < n_args:
                return "String"
            return None
        if op == "slit":
            if ln == 2 and isinstance(node[1], str) and node[1] in str_set:
                return "String"
            return None
        if op == "ilit":
            if ln == 2 and isinstance(node[1], int) and not isinstance(node[1], bool) and node[1] in int_set:
                return "Int"
            return None
        if op not in ops:
            return None
        if op == "str.++":
            return "String" if (ln == 3 and _infer_sort(node[1]) == "String" and _infer_sort(node[2]) == "String") else None
        if op == "str.replace":
            return (
                "String"
                if (
                    ln == 4
                    and _infer_sort(node[1]) == "String"
                    and _infer_sort(node[2]) == "String"
                    and _infer_sort(node[3]) == "String"
                )
                else None
            )
        if op == "str.at":
            return "String" if (ln == 3 and _infer_sort(node[1]) == "String" and _infer_sort(node[2]) == "Int") else None
        if op == "str.substr":
            return (
                "String"
                if (
                    ln == 4
                    and _infer_sort(node[1]) == "String"
                    and _infer_sort(node[2]) == "Int"
                    and _infer_sort(node[3]) == "Int"
                )
                else None
            )
        if op == "int.to.str":
            return "String" if (ln == 2 and _infer_sort(node[1]) == "Int") else None
        if op == "str.len":
            return "Int" if (ln == 2 and _infer_sort(node[1]) == "String") else None
        if op == "str.indexof":
            return (
                "Int"
                if (
                    ln == 4
                    and _infer_sort(node[1]) == "String"
                    and _infer_sort(node[2]) == "String"
                    and _infer_sort(node[3]) == "Int"
                )
                else None
            )
        if op in ("+", "-"):
            return "Int" if (ln == 3 and _infer_sort(node[1]) == "Int" and _infer_sort(node[2]) == "Int") else None
        if op in ("str.contains", "str.prefixof", "str.suffixof"):
            return "Bool" if (ln == 3 and _infer_sort(node[1]) == "String" and _infer_sort(node[2]) == "String") else None
        if op == "ite":
            if ln == 4 and _infer_sort(node[1]) == "Bool":
                if _infer_sort(node[2]) == "String" and _infer_sort(node[3]) == "String":
                    return "String"
            return None
        return None

    return _infer_sort(ast) == "String"


def _build_admissible_int_exprs(task: SygusSLIATask, targets: Sequence[int]) -> Dict[int, Tuple[Any, ...]]:
    """Construct compact strictly grammar-admissible `Int` ASTs for requested integer constants."""
    ops = task.ops
    exprs: Dict[int, Tuple[Any, ...]] = {int(c): ("ilit", int(c)) for c in task.int_lits}
    if 0 not in exprs and "-" in ops and task.int_lits:
        a = int(task.int_lits[0])
        exprs[0] = ("-", ("ilit", a), ("ilit", a))

    if "+" in ops and any(c > 0 for c in exprs):
        max_t = max([int(t) for t in targets if int(t) > 0], default=0)
        for val in range(1, max_t + 1):
            if val in exprs:
                continue
            best: Optional[Tuple[Any, ...]] = None
            best_sz = 10**9
            for a in range(1, val):
                b = val - a
                if a in exprs and b in exprs:
                    cand = ("+", exprs[a], exprs[b])
                    sz = len(repr(cand))
                    if sz < best_sz:
                        best, best_sz = cand, sz
            if best is not None:
                exprs[val] = best

    if "-" in ops and 0 in exprs:
        for t in targets:
            ti = int(t)
            if ti < 0 and ti not in exprs and (-ti) in exprs:
                exprs[ti] = ("-", exprs[0], exprs[-ti])

    return {int(k): exprs[int(k)] for k in targets if int(k) in exprs}


# ---------------------------------------------------------------------------
# Syntactic DAG Pool Compiler + Bitmask Sub-AST Memoized C0 Screener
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
    """Stateless wrapper around `FastSLIAC0Screener`."""
    return FastSLIAC0Screener(tsum).screen(ast)


# ---------------------------------------------------------------------------
# Strict Grammar-Admissible Pool Scaling (`K=1000` -> `K=4000`, ZERO Peeking!)
# ---------------------------------------------------------------------------

def generate_slia_grammar_pool_v2(task: SygusSLIATask, *, max_cands: int = 1000) -> List[Tuple[Any, ...]]:
    """Generate bottom-up SLIA ASTs strictly from public `.sl` grammar (`args, str_lits, int_lits, ops`).

    Guarantees:
      1. Exact parity with `generate_slia_grammar_pool(task, max_cands=max_cands)` for `max_cands <= 1000`.
      2. Strict prefix monotonicity (`pool_1000 == pool_4000[:len(pool_1000)]`) when `max_cands > 1000`.
      3. 100% of expansion tail ASTs (`pool_4000[len(pool_1000):]`) satisfy `is_slia_grammar_admissible(ast, task)`.
      4. STRICT ZERO access to `task.constraints` (invariant to arbitrary mutation of I/O examples).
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
        if e in seen or not is_slia_grammar_admissible(e, task):
            return
        if len(bucket) < cap:
            seen.add(e)
            bucket.append(e)
        else:
            raw_spill.append(e)

    # Read STRICTLY public `.sl` grammar attributes (NEVER `task.constraints`!)
    n_args = len(task.args)
    ops = task.ops
    decl_slits = list(task.str_lits)[:16]
    int_targets = list(
        dict.fromkeys([v for v in task.int_lits if -1 <= v <= 24][:16] + [0, 1, 2, 3, 4, 5, 6, 7, 8])
    )
    imap = _build_admissible_int_exprs(task, int_targets + [len(s) for s in decl_slits if len(s) > 1])

    vars_s = [("var", k) for k in range(n_args)]
    lits_s: List[Tuple[Any, ...]] = [("slit", s) for s in decl_slits]
    if "" not in decl_slits:
        if "str.substr" in ops and 0 in imap:
            lits_s.append(("str.substr", vars_s[0], imap[0], imap[0]))
        elif "int.to.str" in ops and -1 in imap:
            lits_s.append(("int.to.str", imap[-1]))
    ne_lits = [("slit", s) for s in decl_slits if s != ""]

    zero_e = imap.get(0)
    one_e = imap.get(1)
    lens_v = [("str.len", v) for v in vars_s] if "str.len" in ops else []
    idx1 = (
        [("str.indexof", v, l, zero_e) for v in vars_s for l in ne_lits[:12]]
        if ("str.indexof" in ops and zero_e is not None)
        else []
    )
    idx1_p1 = [("+", e, one_e) for e in idx1] if ("+" in ops and one_e is not None) else []
    pos_ints = [c for c in int_targets if c > 0 and c in imap][:10]

    b_substr: List[Tuple[Any, ...]] = []
    b_rep: List[Tuple[Any, ...]] = []
    b_cat: List[Tuple[Any, ...]] = []
    b_ite: List[Tuple[Any, ...]] = []

    cap_sub = max(900, extra_budget // 3)
    cap_rep = max(650, extra_budget // 5)
    cap_cat = max(1050, extra_budget // 3)
    cap_ite = max(500, extra_budget // 6)

    # 1. Wider strictly admissible str.at & str.substr
    per_var_atoms: Dict[int, List[Tuple[Any, ...]]] = {k: [] for k in range(n_args)}
    for k, v in enumerate(vars_s):
        lv = ("str.len", v) if "str.len" in ops else None
        v_idx1 = [e for e in idx1 if e[1] == v]
        v_idx1_p1 = [("+", e, one_e) for e in v_idx1] if ("+" in ops and one_e is not None) else []
        v_idx1_m1 = [("-", e, one_e) for e in v_idx1] if ("-" in ops and one_e is not None) else []
        v_idx1_pl = [
            ("+", e, imap[len(e[2][1])])
            for e in v_idx1
            if len(e[2][1]) > 1 and "+" in ops and len(e[2][1]) in imap
        ]
        v_idx2 = (
            [("str.indexof", v, e[2], ("+", e, one_e)) for e in v_idx1]
            if ("str.indexof" in ops and "+" in ops and one_e is not None)
            else []
        )
        v_idx2_p1 = [("+", e, one_e) for e in v_idx2] if ("+" in ops and one_e is not None) else []
        v_idx2_m1 = [("-", e, one_e) for e in v_idx2] if ("-" in ops and one_e is not None) else []
        v_idx3 = (
            [("str.indexof", v, e[2], ("+", e, one_e)) for e in v_idx2[:6]]
            if ("str.indexof" in ops and "+" in ops and one_e is not None)
            else []
        )
        v_idx3_p1 = [("+", e, one_e) for e in v_idx3] if ("+" in ops and one_e is not None) else []

        len_minus_c = [("-", lv, imap[c]) for c in pos_ints] if (lv is not None and "-" in ops) else []
        v_diffs: List[Tuple[Any, ...]] = list(len_minus_c)
        if lv is not None and "-" in ops:
            for e in v_idx1 + v_idx1_p1 + v_idx1_pl + v_idx2 + v_idx2_p1:
                v_diffs.append(("-", lv, e))
        if "-" in ops:
            for e1, e2 in zip(v_idx1, v_idx2):
                v_diffs.append(("-", e2, e1))
                if "+" in ops and one_e is not None:
                    v_diffs.append(("-", e2, ("+", e1, one_e)))
                if "+" in ops and len(e1[2][1]) > 1 and len(e1[2][1]) in imap:
                    v_diffs.append(("-", e2, ("+", e1, imap[len(e1[2][1])])))
                if one_e is not None:
                    v_diffs.append(("-", ("-", e2, e1), one_e))
            if "+" in ops and one_e is not None:
                for e2, e3 in zip(v_idx2[:6], v_idx3):
                    v_diffs.append(("-", e3, ("+", e2, one_e)))
            for a in v_idx1[:10]:
                for b in v_idx1[:10]:
                    if a != b:
                        v_diffs.append(("-", b, a))
                        if "+" in ops and one_e is not None:
                            v_diffs.append(("-", b, ("+", a, one_e)))
                        if "+" in ops and len(a[2][1]) > 1 and len(a[2][1]) in imap:
                            v_diffs.append(("-", b, ("+", a, imap[len(a[2][1])])))

        nonneg_c = [imap[c] for c in int_targets if c >= 0 and c in imap][:8]
        v_starts = list(
            dict.fromkeys(
                nonneg_c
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
                [imap[c] for c in pos_ints]
                + ([lv] if lv is not None else [])
                + v_idx1
                + v_idx1_m1
                + v_idx2
                + v_idx2_m1
                + v_diffs
            )
        )[:32]

        if "str.at" in ops:
            for st in v_starts[:18]:
                at_e = ("str.at", v, st)
                _emit(b_substr, at_e, cap_sub)
                if is_slia_grammar_admissible(at_e, task) and len(per_var_atoms[k]) < 8:
                    per_var_atoms[k].append(at_e)

        if "str.substr" in ops:
            anchor_starts = ([zero_e] if zero_e is not None else []) + v_idx1_p1[:4] + v_idx2_p1[:2] + len_minus_c[:2]
            for st in v_starts:
                for ln in v_lens:
                    sub_e = ("str.substr", v, st, ln)
                    _emit(b_substr, sub_e, cap_sub)
                    if is_slia_grammar_admissible(sub_e, task) and st in anchor_starts and len(per_var_atoms[k]) < 24:
                        per_var_atoms[k].append(sub_e)

    # 2. Wider 2-step & 3-step strictly admissible str.replace chains
    rep1: List[Tuple[Any, ...]] = [
        e
        for e in base
        if e[0] == "str.replace" and isinstance(e[1], tuple) and e[1][0] == "var" and is_slia_grammar_admissible(e, task)
    ]
    rep2: List[Tuple[Any, ...]] = []
    if "str.replace" in ops:
        for v in vars_s:
            for a in ne_lits[:12]:
                for b in lits_s[:12]:
                    if a != b:
                        e = ("str.replace", v, a, b)
                        _emit(b_rep, e, cap_rep)
                        if is_slia_grammar_admissible(e, task) and e not in rep1:
                            rep1.append(e)
        for r in rep1[:36]:
            for a in ne_lits[:8]:
                for b in lits_s[:6]:
                    b_str = b[1] if b[0] == "slit" else ""
                    if a != b and (a != r[2] or a[1] not in b_str):
                        e2 = ("str.replace", r, a, b)
                        _emit(b_rep, e2, cap_rep)
                        if is_slia_grammar_admissible(e2, task):
                            rep2.append(e2)
        for r2 in rep2[:30]:
            for a in ne_lits[:6]:
                for b in lits_s[:4]:
                    b_str = b[1] if b[0] == "slit" else ""
                    if a != b and (a != r2[2] or a[1] not in b_str):
                        _emit(b_rep, ("str.replace", r2, a, b), cap_rep)

        sub_picks = (
            [e for e in base if e[0] == "str.substr" and is_slia_grammar_admissible(e, task)][:12]
            + [e for e in b_substr if e[0] == "str.substr"][:16]
        )
        for sb in sub_picks:
            for a in ne_lits[:5]:
                for b in lits_s[:4]:
                    if a != b:
                        _emit(b_rep, ("str.replace", sb, a, b), cap_rep)

    # 3. Deeper strictly admissible str.++ (multi-arg + 2-way & 3-way with separator literals)
    if "str.++" in ops:
        if n_args >= 2:
            p0 = list(
                dict.fromkeys(
                    [vars_s[0]]
                    + [
                        e
                        for e in base
                        if e[0] in ("str.at", "str.substr") and "('var', 0)" in repr(e) and is_slia_grammar_admissible(e, task)
                    ][:8]
                    + per_var_atoms[0][:8]
                )
            )[:12]
            p1 = list(
                dict.fromkeys(
                    [vars_s[1]]
                    + [
                        e
                        for e in base
                        if e[0] in ("str.at", "str.substr") and "('var', 1)" in repr(e) and is_slia_grammar_admissible(e, task)
                    ][:8]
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
                        + [
                            e
                            for e in base
                            if e[0] in ("str.at", "str.substr") and "('var', 2)" in repr(e) and is_slia_grammar_admissible(e, task)
                        ][:6]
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
                + [l for l in lits_s[:10] if is_slia_grammar_admissible(l, task)]
                + [e for e in base if e[0] == "str.at" and is_slia_grammar_admissible(e, task)][:10]
                + [e for e in base if e[0] == "str.substr" and is_slia_grammar_admissible(e, task)][:14]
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

    # 4. Broader strictly admissible ite + int.to.str
    if "ite" in ops:
        bools: List[Tuple[Any, ...]] = []
        zero_str_e: Optional[Tuple[Any, ...]] = (
            ("slit", "0")
            if "0" in decl_slits
            else (("int.to.str", zero_e) if ("int.to.str" in ops and zero_e is not None) else None)
        )
        for v in vars_s:
            for l in ne_lits[:8]:
                if "str.contains" in ops:
                    bools.append(("str.contains", v, l))
                if "str.prefixof" in ops:
                    bools.append(("str.prefixof", l, v))
                if "str.suffixof" in ops:
                    bools.append(("str.suffixof", l, v))
            if "str.prefixof" in ops and "int.to.str" in ops and "-" in ops and "str.len" in ops and zero_str_e is not None:
                for c in pos_ints[:6]:
                    bools.append(("str.prefixof", zero_str_e, ("int.to.str", ("-", ("str.len", v), imap[c]))))
        ite_arms = list(
            dict.fromkeys(
                vars_s
                + [l for l in lits_s[:6] if is_slia_grammar_admissible(l, task)]
                + rep1[:10]
                + [e for e in base if e[0] == "str.substr" and is_slia_grammar_admissible(e, task)][:8]
                + [e for e in b_substr if e[0] == "str.substr"][:6]
                + [e for e in base if e[0] == "str.++" and is_slia_grammar_admissible(e, task)][:8]
                + b_cat[:8]
            )
        )[:26]
        for cond in bools[:20]:
            for a in ite_arms[:14]:
                for b in ite_arms[:14]:
                    if a != b:
                        _emit(b_ite, ("ite", cond, a, b), cap_ite)

    if "int.to.str" in ops:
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
        if e not in seen and is_slia_grammar_admissible(e, task):
            seen.add(e)
            cands.append(e)

    return cands[:max_cands]


# ---------------------------------------------------------------------------
# Corpus Preparation (Raw & Strict-Grammar Coverage Metadata Quarantined!)
# ---------------------------------------------------------------------------

@dataclass
class PreparedSLIATaskV2:
    task: SygusSLIATask
    tsum: Dict[str, Any]
    pool: List[Tuple[Any, ...]]
    compiled_pool: CompiledSLIAPool                  # Syntactic DAG interning (ZERO tsum/I/O access!)
    compile_ms: float                                # Cold syntactic DAG compilation wall-clock (ms)
    base_feat_prep_ms: float                         # Cold 52-dim feature matrix construction wall-clock (ms)
    base_feats: np.ndarray                           # shape (M, 52)
    complexity_keys: List[Tuple[int, int, int]]
    ck_nn: np.ndarray                                # int64 shape (M,)
    ck_d: np.ndarray                                 # int64 shape (M,)
    ck_idx: np.ndarray                               # int64 shape (M,)
    cand_grammar_admissible: Tuple[bool, ...]        # Exact `.sl` grammar membership per candidate
    pool_solvable: bool                              # Evaluator-only raw pool solvability
    grammar_admissible_pool_solvable: bool           # Evaluator-only strict `.sl` grammar solvability

    @property
    def admissible_flags(self) -> Tuple[bool, ...]:
        return self.cand_grammar_admissible


def prepare_sygus_slia_corpus_v2(
    slia_dir: Path = DEFAULT_SLIA_DIR,
    *,
    max_cands: int = 1000,
) -> List[PreparedSLIATaskV2]:
    """Load canonical 90 SyGuS-SLIA families and precompute grammar pools, timed syntactic DAGs, and timed features."""
    tasks = load_canonical_sygus_slia_tasks(slia_dir)
    out: List[PreparedSLIATaskV2] = []
    for t in tasks:
        tsum = build_slia_task_summary(t)
        pool = generate_slia_grammar_pool_v2(t, max_cands=max_cands)

        tc0 = time.perf_counter_ns()
        compiled_pool = CompiledSLIAPool(pool)
        compile_ms = (time.perf_counter_ns() - tc0) * 1e-6

        tf0 = time.perf_counter_ns()
        fmat = np.asarray([slia_base_features(tsum, ast) for ast in pool], dtype=np.float64)
        base_feat_prep_ms = (time.perf_counter_ns() - tf0) * 1e-6

        ck: List[Tuple[int, int, int]] = []
        nn_list: List[int] = []
        d_list: List[int] = []
        adm_list: List[bool] = []
        raw_solvable = False
        strict_solvable = False

        for idx, ast in enumerate(pool):
            d, nn, _, _, _, _ = _ast_stats(ast)
            ck.append((nn, d, idx))
            nn_list.append(nn)
            d_list.append(d)
            adm = is_slia_grammar_admissible(ast, t)
            adm_list.append(adm)
            if (not raw_solvable) or (adm and not strict_solvable):
                passed, _ = verify_slia_candidate(ast, t.constraints)
                if passed:
                    raw_solvable = True
                    if adm:
                        strict_solvable = True

        out.append(
            PreparedSLIATaskV2(
                task=t,
                tsum=tsum,
                pool=pool,
                compiled_pool=compiled_pool,
                compile_ms=float(compile_ms),
                base_feat_prep_ms=float(base_feat_prep_ms),
                base_feats=fmat,
                complexity_keys=ck,
                ck_nn=np.asarray(nn_list, dtype=np.int64),
                ck_d=np.asarray(d_list, dtype=np.int64),
                ck_idx=np.arange(len(pool), dtype=np.int64),
                cand_grammar_admissible=tuple(adm_list),
                pool_solvable=raw_solvable,
                grammar_admissible_pool_solvable=strict_solvable,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Capped Collection-Policy Factor (`Archive-U` vs `Archive-C0`, P1-6 & P0-7)
# ---------------------------------------------------------------------------

def collect_slia_offline_archive_v2(
    off_tasks: Sequence[PreparedSLIATaskV2],
    *,
    archive_mode: str = "Archive-U",
    budget_per_task: int = 48,
    max_scan_cap: int = 400,
    seed: int = 0,
    strict_grammar_only: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Collect offline archive under capped collection policies (`<= 48` concrete verifier calls/family).

    Times the entire archive collection pass (`t_coll0`) so RNG sampling, scan-order assembly, and row
    materialization are captured explicitly in `archive_collection_overhead_ms` (`P0-B`).
    """
    if archive_mode not in P4_V2_ARCHIVE_MODES:
        raise ValueError(f"Unknown archive_mode: {archive_mode!r}; expected one of {P4_V2_ARCHIVE_MODES}")

    t_coll0 = time.perf_counter_ns()
    rng = np.random.default_rng(seed)
    logs: List[Dict[str, Any]] = []
    screen_ns = 0
    verif_ns = 0
    tot_concrete_verifs = 0
    tot_io_evals = 0
    tot_c0_calls = 0
    pool_compile_ms = sum(float(pt.compile_ms) for pt in off_tasks)
    feat_prep_ms = sum(float(pt.base_feat_prep_ms) for pt in off_tasks)

    for pt in off_tasks:
        elig_indices = (
            [i for i, ok in enumerate(pt.cand_grammar_admissible) if ok]
            if strict_grammar_only
            else list(range(len(pt.pool)))
        )
        m = len(elig_indices)
        ts_init = time.perf_counter_ns()
        screener = FastSLIAC0Screener(pt.tsum, pt.compiled_pool)
        screen_ns += time.perf_counter_ns() - ts_init

        if archive_mode == "Archive-U":
            n_gram = min(budget_per_task // 2, m)
            chosen = list(elig_indices[:n_gram])
            rem = list(elig_indices[n_gram:])
            if rem and len(chosen) < budget_per_task:
                take = min(budget_per_task - len(chosen), len(rem))
                chosen.extend([int(rem[i]) for i in rng.choice(len(rem), size=take, replace=False)])

            for idx in chosen:
                ts0 = time.perf_counter_ns()
                pk = screener.screen_idx(idx)
                screen_ns += time.perf_counter_ns() - ts0
                tot_c0_calls += 1

                tv0 = time.perf_counter_ns()
                passed, io_evals = verify_slia_candidate(pt.pool[idx], pt.task.constraints)
                verif_ns += time.perf_counter_ns() - tv0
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
            max_scan = min(m, max_scan_cap)
            n_gram = min(max_scan // 2, m)
            gram_seq = list(elig_indices[:n_gram])
            rem = list(elig_indices[n_gram:])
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
                screen_ns += time.perf_counter_ns() - ts0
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
                    tv0 = time.perf_counter_ns()
                    passed, io_evals = verify_slia_candidate(pt.pool[idx], pt.task.constraints)
                    verif_ns += time.perf_counter_ns() - tv0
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

    wall_collect_ms = (time.perf_counter_ns() - t_coll0) * 1e-6
    screen_ms = screen_ns * 1e-6
    verif_ms = verif_ns * 1e-6
    overhead_ms = max(0.0, wall_collect_ms - (screen_ms + verif_ms))
    n_ref = sum(1 for r in logs if r["is_refuted"])
    n_unref = len(logs) - n_ref
    n_pos = sum(1 for r in logs if r["passed"])
    n_fam = max(1, len(off_tasks))
    semantics = (
        "fixed_draw_48_50pct_grammar_50pct_uniform"
        if archive_mode == "Archive-U"
        else f"capped_c0_assisted_collection_le{budget_per_task}_concrete_verifs_max_scan_{max_scan_cap}"
    )
    stats = {
        "archive_mode": archive_mode,
        "strict_grammar_only": bool(strict_grammar_only),
        "collection_semantics": semantics,
        "archive_feature_prep_ms": float(feat_prep_ms),
        "archive_pool_compile_ms": float(pool_compile_ms),
        "archive_screen_ms": float(screen_ms),
        "archive_verif_ms": float(verif_ms),
        "archive_collection_overhead_ms": float(overhead_ms),
        "archive_total_collect_ms": float(screen_ms + verif_ms + overhead_ms),
        "archive_cold_total_collect_ms": float(feat_prep_ms + pool_compile_ms + screen_ms + verif_ms + overhead_ms),
        "archive_c0_calls": int(tot_c0_calls),
        "archive_concrete_verifs": int(tot_concrete_verifs),
        "mean_concrete_verif_calls_per_family": float(tot_concrete_verifs / n_fam),
        "archive_io_evals": int(tot_io_evals),
        "n_offline_families": int(len(off_tasks)),
        "n_total_rows": int(len(logs)),
        "n_refuted_rows": int(n_ref),
        "n_unrefuted_rows": int(n_unref),
        "n_pos_rows": int(n_pos),
    }
    return logs, stats


# ---------------------------------------------------------------------------
# Eager vs Lazy Top-Down C0 Single-Task Evaluators (Fixes P0-7 & R1-P1-04)
# ---------------------------------------------------------------------------

def rank_candidate_indices(pt: PreparedSLIATaskV2, base_scores: Optional[np.ndarray]) -> np.ndarray:
    """Sort candidate indices live descending by `(score, -nn, -depth, -idx)` (always timed inside `rank_ms`)."""
    if base_scores is None:
        return np.lexsort((pt.ck_idx, pt.ck_d, pt.ck_nn))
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
    strict_grammar_only: bool = False,
    collect_frontiers: bool = True,
    measure_skipped_verif: bool = True,
    max_verif_frontier: int = 24,
    max_wall_frontier_ms: float = 25.0,
) -> Dict[str, Any]:
    """Lazy Top-Down C0 task evaluation supporting both raw (`strict_grammar_only=False`) and true strict (`True`) modes.

    Semantics (`P0-A`):
      - `strict_grammar_only=False` (default): preserves 100% frozen K=1000 raw trajectory parity; labels whether
        the first raw passing return happened to be grammar-admissible in `first_raw_return_grammar_admissible`
        (and sets `strict_grammar_solved = None` so raw runs are NEVER mislabeled as strict trajectories).
      - `strict_grammar_only=True`: skips `not pt.cand_grammar_admissible[idx]` BEFORE C0 screening, concrete
        verification, and online updates, producing a 100% genuine strict-grammar trajectory (`strict_grammar_solved: bool`).
    """
    t_task0 = time.perf_counter()

    tr0 = time.perf_counter()
    order = rank_candidate_indices(pt, base_scores)
    if strict_grammar_only:
        adm_flags = pt.cand_grammar_admissible
        order_list = [idx for idx in order.tolist() if adm_flags[idx]]
    else:
        order_list = order.tolist()
    rank_ms = (time.perf_counter() - tr0) * 1e3

    ts_init0 = time.perf_counter_ns()
    screener = FastSLIAC0Screener(pt.tsum, pt.compiled_pool) if uses_hard_c0 else None
    cert_ns_nom = (time.perf_counter_ns() - ts_init0) if uses_hard_c0 else 0

    nom_solved = False
    nom_first_return_adm = False
    nom_evaluated_indices: List[int] = []
    nom_skipped_indices: List[int] = []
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
    first_pass_return_adm: bool = False

    cum_evals = 0
    cum_io_evals = 0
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
                        nom_skipped_indices.append(idx)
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

        is_adm = pt.cand_grammar_admissible[idx]
        if strict_grammar_only and not is_adm:
            raise AssertionError(f"Inadmissible candidate reached verifier in strict_grammar_only mode: {pt.task.task_id}")

        if in_nominal:
            nom_verif_ns += dt_v_ns
            nom_io_evals += io_ev
            nom_evaluated_indices.append(idx)
            obj_j = float(pt.complexity_keys[idx][0]) / 10.0 if passed else 99.0
            nom_online_obs.append((idx, passed, obj_j, io_ev))
            if passed:
                nom_solved = True
                nom_first_return_adm = bool(is_adm)

        if passed:
            first_pass_eval = cum_evals
            first_pass_io_evals = cum_io_evals
            first_pass_wall_ms = (time.perf_counter() - t_task0) * 1e3
            first_pass_return_adm = bool(is_adm)
            if pt.pool_solvable is False:
                raise AssertionError(f"Pool coverage inconsistency on solved task {pt.task.task_id}")
            if strict_grammar_only and pt.grammar_admissible_pool_solvable is False:
                raise AssertionError(f"Strict pool coverage inconsistency on solved task {pt.task.task_id}")
            break

    if nom_total_ms is None:
        nom_total_ms = (time.perf_counter() - t_task0) * 1e3
    nom_cert_ms = cert_ns_nom * 1e-6
    nom_verif_ms = nom_verif_ns * 1e-6

    skipped_verif_ms_eval_only = 0.0
    skipped_verif_count = len(nom_skipped_indices)
    if measure_skipped_verif and skipped_verif_count > 0:
        cons = pt.task.constraints
        pool_ref = pt.pool
        tskip0 = time.perf_counter_ns()
        for s_idx in nom_skipped_indices:
            s_passed, _ = verify_slia_candidate(pool_ref[s_idx], cons)
            if s_passed:
                soundness_conflicts += 1
                raise AssertionError(f"ONLINE SKIPPED SOUNDNESS CONFLICT on {pt.task.task_id} idx={s_idx}")
        skipped_verif_ms_eval_only = (time.perf_counter_ns() - tskip0) * 1e-6

    solved_at_budget = {
        str(b): bool(first_pass_eval is not None and first_pass_eval <= b)
        for b in P4_V2_VERIF_BUDGETS
    }
    first_raw_return_admissible_at_budget = {
        str(b): bool(first_pass_eval is not None and first_pass_eval <= b and first_pass_return_adm)
        for b in P4_V2_VERIF_BUDGETS
    }
    strict_solved: Optional[bool] = bool(nom_solved) if strict_grammar_only else None
    strict_solved_at_budget: Optional[Dict[str, bool]] = (
        dict(solved_at_budget) if strict_grammar_only else None
    )

    return {
        "strict_grammar_only": bool(strict_grammar_only),
        "solved": nom_solved,
        "strict_grammar_solved": strict_solved,
        "first_raw_return_grammar_admissible": bool(nom_solved and nom_first_return_adm),
        "solved_at_budget": solved_at_budget,
        "strict_solved_at_budget": strict_solved_at_budget,
        "first_raw_return_admissible_at_budget": first_raw_return_admissible_at_budget,
        "first_pass_eval": first_pass_eval,
        "first_pass_io_evals": first_pass_io_evals,
        "first_pass_wall_ms": first_pass_wall_ms,
        "first_pass_return_grammar_admissible": first_pass_return_adm,
        "evaluated_indices": nom_evaluated_indices,
        "online_obs": nom_online_obs,
        "cand_evals": len(nom_evaluated_indices),
        "io_evals": nom_io_evals,
        "c0_calls": nom_c0_calls,
        "c0_refuted": nom_c0_refuted,
        "skipped_verif_count": skipped_verif_count,
        "skipped_verif_ms_eval_only": skipped_verif_ms_eval_only,
        "cert_ms": nom_cert_ms,
        "rank_ms": rank_ms,
        "verif_ms": nom_verif_ms,
        "total_task_ms": nom_total_ms,
        "soundness_conflicts": soundness_conflicts,
    }


# ---------------------------------------------------------------------------
# Policy Integration & Exact Step-1 Quality-Adjusted Targets (Fixes P0-6)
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


def _step1_quality_target(passed: bool, obj_j: float, verify_calls: int) -> float:
    """Exact Step-1 `NormalizedContinualPolicy` regression target (`B01` parity to `< 1e-12`)."""
    if not passed:
        return 0.0
    qual = math.exp(-2.5 * min(float(obj_j), 2.0)) / (1.0 + 0.12 * int(verify_calls))
    return 0.65 + 0.35 * qual


def _step1_offline_weight(passed: bool) -> float:
    return 3.0 if passed else 1.0


def _step1_online_weight(passed: bool) -> float:
    return 15.0 if passed else 5.0


# ---------------------------------------------------------------------------
# Conditional Trace Frontiers & Dual-Estimand Clustered Bootstrap (P0-8, P1-7, P2-3)
# ---------------------------------------------------------------------------

def compute_conditional_trace_verification_frontier(
    fam_ledger: Sequence[Dict[str, Any]],
    *,
    budgets: Sequence[int] = P4_V2_VERIF_BUDGETS,
) -> Dict[str, Any]:
    """Compute conditional-trace 3-way decomposition across `B in {4, 8, 12, 24}`.

    Distinguishes raw trajectory outcomes (`first_raw_return_grammar_admissible_rate`) from genuine
    `strict_grammar_only=True` trajectories (`strict_grammar_unconditional_solve`, `None` on raw runs).
    """
    n_tasks = len(fam_ledger)
    if n_tasks == 0:
        return {
            "frontier_semantics": CONDITIONAL_TRACE_FRONTIER_SEMANTICS,
            "strict_grammar_only": False,
            "n_tasks": 0,
            "pool_coverage": 0.0,
            "strict_grammar_pool_coverage": 0.0,
            "by_budget": {},
        }

    is_strict_run = all(bool(r.get("strict_grammar_only", False)) for r in fam_ledger)
    n_solvable = sum(1 for r in fam_ledger if r["pool_solvable"])
    n_strict_solvable = sum(1 for r in fam_ledger if r.get("grammar_admissible_pool_solvable", r["pool_solvable"]))
    eff_solvable = n_strict_solvable if is_strict_run else n_solvable
    pool_cov = float(eff_solvable / n_tasks)
    strict_cov = float(n_strict_solvable / n_tasks)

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
        n_raw_adm = sum(
            1
            for r in fam_ledger
            if (
                r["first_raw_return_admissible_at_budget"][bk]
                if bk in r.get("first_raw_return_admissible_at_budget", {})
                else (
                    r["first_pass_eval"] is not None
                    and r["first_pass_eval"] <= b
                    and bool(r.get("first_pass_return_grammar_admissible", True))
                )
            )
        )
        uncond = float(n_sol / n_tasks)
        cond = float(n_sol / eff_solvable) if eff_solvable > 0 else 0.0
        resid = abs(uncond - (pool_cov * cond))
        raw_adm_rate = float(n_raw_adm / n_tasks)

        entry: Dict[str, Any] = {
            "budget_evals": int(b),
            "solved_count": int(n_sol),
            "pool_solvable_count": int(eff_solvable),
            "n_tasks": int(n_tasks),
            "unconditional_solve": round(uncond, 6),
            "pool_coverage": round(pool_cov, 6),
            "conditional_solve": round(cond, 6),
            "decomposition_residual": float(resid),
            "first_raw_return_grammar_admissible_count": int(n_raw_adm),
            "first_raw_return_grammar_admissible_rate": round(raw_adm_rate, 6),
            "strict_grammar_pool_solvable_count": int(n_strict_solvable),
            "strict_grammar_pool_coverage": round(strict_cov, 6),
        }
        if is_strict_run:
            s_cond = float(n_sol / n_strict_solvable) if n_strict_solvable > 0 else 0.0
            entry["strict_grammar_solved_count"] = int(n_sol)
            entry["strict_grammar_unconditional_solve"] = round(uncond, 6)
            entry["strict_grammar_conditional_solve"] = round(s_cond, 6)
            entry["strict_grammar_decomposition_residual"] = float(abs(uncond - strict_cov * s_cond))
        else:
            entry["strict_grammar_solved_count"] = None
            entry["strict_grammar_unconditional_solve"] = None
            entry["strict_grammar_conditional_solve"] = None
            entry["strict_grammar_decomposition_residual"] = None
        by_b[bk] = entry

    return {
        "frontier_semantics": CONDITIONAL_TRACE_FRONTIER_SEMANTICS,
        "strict_grammar_only": bool(is_strict_run),
        "n_tasks": int(n_tasks),
        "pool_solvable_count": int(eff_solvable),
        "pool_coverage": round(pool_cov, 6),
        "strict_grammar_pool_solvable_count": int(n_strict_solvable),
        "strict_grammar_pool_coverage": round(strict_cov, 6),
        "by_budget": by_b,
    }


def compute_conditional_trace_wall_frontier(
    fam_ledger: Sequence[Dict[str, Any]],
    *,
    wall_budgets_ms: Sequence[float] = P4_V2_WALL_BUDGETS_MS,
) -> Dict[str, Any]:
    """Compute conditional-trace Wall-Clock Frontier + exact skipped-candidate `c_p / (r * c_v_skipped)` crossover."""
    n_tasks = len(fam_ledger)
    if n_tasks == 0:
        return {
            "frontier_semantics": CONDITIONAL_TRACE_FRONTIER_SEMANTICS,
            "n_tasks": 0,
            "c_p_ms": 0.0,
            "c_v_skipped_ms": 0.0,
            "c_v_admitted_ms": 0.0,
            "c_v_ms": 0.0,
            "refutation_rate_r": 0.0,
            "break_even_ratio": None,
            "break_even_ratio_admitted_denom": None,
            "by_wall_ms": {},
        }

    n_solvable = sum(1 for r in fam_ledger if r["pool_solvable"])
    pool_cov = float(n_solvable / n_tasks)

    tot_c0 = sum(int(r["c0_calls"]) for r in fam_ledger)
    tot_ref = sum(int(r["c0_refuted"]) for r in fam_ledger)
    tot_cert_ms = sum(float(r["cert_ms"]) for r in fam_ledger)
    tot_cand = sum(int(r["cand_evals"]) for r in fam_ledger)
    tot_verif_ms = sum(float(r["verif_ms"]) for r in fam_ledger)
    tot_skip_cnt = sum(int(r.get("skipped_verif_count", 0)) for r in fam_ledger)
    tot_skip_ms = sum(float(r.get("skipped_verif_ms_eval_only", 0.0)) for r in fam_ledger)

    c_p_ms = float(tot_cert_ms / tot_c0) if tot_c0 > 0 else 0.0
    c_v_adm_ms = float(tot_verif_ms / tot_cand) if tot_cand > 0 else 0.0
    c_v_skip_ms = float(tot_skip_ms / tot_skip_cnt) if tot_skip_cnt > 0 else c_v_adm_ms
    ref_r = float(tot_ref / tot_c0) if tot_c0 > 0 else 0.0

    denom_skip = ref_r * c_v_skip_ms
    break_even_skip = float(c_p_ms / denom_skip) if (tot_c0 > 0 and denom_skip > 1e-12) else None
    denom_adm = ref_r * c_v_adm_ms
    break_even_adm = float(c_p_ms / denom_adm) if (tot_c0 > 0 and denom_adm > 1e-12) else None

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
        "frontier_semantics": CONDITIONAL_TRACE_FRONTIER_SEMANTICS,
        "n_tasks": int(n_tasks),
        "c0_calls_total": int(tot_c0),
        "c0_refuted_total": int(tot_ref),
        "skipped_verif_count_total": int(tot_skip_cnt),
        "cand_evals_total": int(tot_cand),
        "c_p_ms": round(c_p_ms, 6),
        "c_v_skipped_ms": round(c_v_skip_ms, 6),
        "c_v_admitted_ms": round(c_v_adm_ms, 6),
        "c_v_ms": round(c_v_skip_ms, 6),
        "refutation_rate_r": round(ref_r, 6),
        "break_even_ratio": round(break_even_skip, 6) if break_even_skip is not None else None,
        "break_even_ratio_admitted_denom": round(break_even_adm, 6) if break_even_adm is not None else None,
        "by_wall_ms": by_t,
    }


# Backward-compatible aliases
compute_verification_frontier = compute_conditional_trace_verification_frontier
compute_wall_clock_frontier = compute_conditional_trace_wall_frontier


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


BOOTSTRAP_INFERENCE_NOTE: str = (
    "conditional_percentile_tail_on_fixed_split_predictions_not_full_retraining_null"
)


def family_clustered_bootstrap_diff(
    fam_records_a: Sequence[Dict[str, Any]],
    fam_records_b: Sequence[Dict[str, Any]],
    metric_key: str = "solved",
    n_boot: int = 2000,
    seed: int = 0,
    *,
    estimand: str = "pooled_row_weighted",
) -> Dict[str, Any]:
    """90-family clustered paired bootstrap over `(fam_records_a - fam_records_b)`.

    Inference safeguards (`P1-C`, `P2-3`):
      - Rejects duplicate pairing keys with `ValueError`.
      - Publishes ONLY explicitly labeled `cluster_bootstrap_percentile_p` (NO unqualified `p_two_sided`),
        returning `None` whenever `n_families_effective < 2`.
      - For `equal_regime_macro`, averages strictly over valid bootstrap draws in which ALL regimes are
        represented (`n_valid_boot_draws`), NEVER plugging in original sample regime means!
    """
    if estimand not in ("pooled_row_weighted", "equal_regime_macro"):
        raise ValueError(f"Unknown estimand: {estimand!r}")
    if len(fam_records_a) != len(fam_records_b):
        raise ValueError(f"Record length mismatch: {len(fam_records_a)} vs {len(fam_records_b)}")
    if len(fam_records_a) == 0:
        return {
            "estimand": estimand,
            "metric_key": metric_key,
            "mean_diff": 0.0,
            "ci95_low": None,
            "ci95_high": None,
            "cluster_bootstrap_percentile_p": None,
            "n_families_effective": 0,
            "n_valid_boot_draws": 0,
            "inference_note": BOOTSTRAP_INFERENCE_NOTE,
        }

    has_keys = all("split_seed" in r and "regime" in r for r in fam_records_a) and all(
        "split_seed" in r and "regime" in r for r in fam_records_b
    )
    triples: List[Tuple[str, str, float]] = []
    if has_keys:
        seen_a: Set[Tuple[Any, ...]] = set()
        for ra in fam_records_a:
            key_a = (
                ra.get("split_seed"),
                ra.get("regime"),
                ra.get("archive_mode"),
                ra.get("pool_k"),
                ra["family_id"],
            )
            if key_a in seen_a:
                raise ValueError(f"Duplicate pairing key in fam_records_a: {key_a}")
            seen_a.add(key_a)

        map_b: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        for rb in fam_records_b:
            key_b = (
                rb.get("split_seed"),
                rb.get("regime"),
                rb.get("archive_mode"),
                rb.get("pool_k"),
                rb["family_id"],
            )
            if key_b in map_b:
                raise ValueError(f"Duplicate pairing key in fam_records_b: {key_b}")
            map_b[key_b] = rb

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
            triples.append((str(ra["family_id"]), str(ra["regime"]), float(diff)))
    else:
        for ra, rb in zip(fam_records_a, fam_records_b):
            if ra["family_id"] != rb["family_id"]:
                raise ValueError(f"Mismatched family_id at aligned position: {ra['family_id']} vs {rb['family_id']}")
            diff = _extract_record_metric(ra, metric_key) - _extract_record_metric(rb, metric_key)
            reg_lbl = str(ra.get("regime", "default"))
            triples.append((str(ra["family_id"]), reg_lbl, float(diff)))

    fams = sorted({f for f, _, _ in triples})
    fam_idx_map = {f: i for i, f in enumerate(fams)}
    g_eff = len(fams)

    if estimand == "pooled_row_weighted":
        s_arr = np.zeros(g_eff, dtype=np.float64)
        m_arr = np.zeros(g_eff, dtype=np.float64)
        for fam_id, _, d in triples:
            fi = fam_idx_map[fam_id]
            s_arr[fi] += d
            m_arr[fi] += 1.0
        mean_diff = float(s_arr.sum() / m_arr.sum())
        if g_eff < 2:
            return {
                "estimand": estimand,
                "metric_key": metric_key,
                "mean_diff": float(mean_diff),
                "ci95_low": None,
                "ci95_high": None,
                "cluster_bootstrap_percentile_p": None,
                "n_families_effective": int(g_eff),
                "n_valid_boot_draws": 0,
                "inference_note": BOOTSTRAP_INFERENCE_NOTE,
            }
        if np.all(np.abs(s_arr) <= 1e-15):
            return {
                "estimand": estimand,
                "metric_key": metric_key,
                "mean_diff": 0.0,
                "ci95_low": 0.0,
                "ci95_high": 0.0,
                "cluster_bootstrap_percentile_p": 1.0,
                "n_families_effective": int(g_eff),
                "n_valid_boot_draws": int(n_boot),
                "inference_note": BOOTSTRAP_INFERENCE_NOTE,
            }
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, g_eff, size=(int(n_boot), g_eff))
        boot_diffs = s_arr[idx].sum(axis=1) / m_arr[idx].sum(axis=1)
        n_valid = int(len(boot_diffs))
    else:
        regs = sorted({r for _, r, _ in triples})
        reg_idx_map = {r: j for j, r in enumerate(regs)}
        n_reg = len(regs)
        s_mat = np.zeros((g_eff, n_reg), dtype=np.float64)
        m_mat = np.zeros((g_eff, n_reg), dtype=np.float64)
        for fam_id, reg_id, d in triples:
            fi = fam_idx_map[fam_id]
            rj = reg_idx_map[reg_id]
            s_mat[fi, rj] += d
            m_mat[fi, rj] += 1.0

        reg_means = s_mat.sum(axis=0) / np.maximum(m_mat.sum(axis=0), 1.0)
        mean_diff = float(np.mean(reg_means))
        if g_eff < 2:
            return {
                "estimand": estimand,
                "metric_key": metric_key,
                "mean_diff": float(mean_diff),
                "ci95_low": None,
                "ci95_high": None,
                "cluster_bootstrap_percentile_p": None,
                "n_families_effective": int(g_eff),
                "n_valid_boot_draws": 0,
                "inference_note": BOOTSTRAP_INFERENCE_NOTE,
            }
        if np.all(np.abs(s_mat) <= 1e-15):
            rng_z = np.random.default_rng(seed)
            idx_z = rng_z.integers(0, g_eff, size=(int(n_boot), g_eff))
            n_val_z = int(np.sum(np.all(m_mat[idx_z].sum(axis=1) > 0.0, axis=1)))
            return {
                "estimand": estimand,
                "metric_key": metric_key,
                "mean_diff": 0.0,
                "ci95_low": 0.0 if n_val_z > 0 else None,
                "ci95_high": 0.0 if n_val_z > 0 else None,
                "cluster_bootstrap_percentile_p": 1.0 if n_val_z > 0 else None,
                "n_families_effective": int(g_eff),
                "n_valid_boot_draws": n_val_z,
                "inference_note": BOOTSTRAP_INFERENCE_NOTE,
            }

        rng = np.random.default_rng(seed)
        # Keep ONLY valid bootstrap draws where ALL regimes have >= 1 resampled observation (NEVER plug in reg_means!)
        collected: List[np.ndarray] = []
        tot_collected = 0
        for _attempt in range(8):
            idx = rng.integers(0, g_eff, size=(int(n_boot), g_eff))
            boot_s = s_mat[idx].sum(axis=1)
            boot_m = m_mat[idx].sum(axis=1)
            valid_mask = np.all(boot_m > 0.0, axis=1)
            if np.any(valid_mask):
                valid_means = np.mean(boot_s[valid_mask] / boot_m[valid_mask], axis=1)
                collected.append(valid_means)
                tot_collected += int(valid_means.size)
                if tot_collected >= int(n_boot):
                    break
        if tot_collected == 0:
            return {
                "estimand": estimand,
                "metric_key": metric_key,
                "mean_diff": float(mean_diff),
                "ci95_low": None,
                "ci95_high": None,
                "cluster_bootstrap_percentile_p": None,
                "n_families_effective": int(g_eff),
                "n_valid_boot_draws": 0,
                "inference_note": BOOTSTRAP_INFERENCE_NOTE,
            }
        boot_diffs = np.concatenate(collected)[: int(n_boot)]
        n_valid = int(boot_diffs.size)

    ci_lo = float(np.quantile(boot_diffs, 0.025))
    ci_hi = float(np.quantile(boot_diffs, 0.975))
    n_le = int(np.sum(boot_diffs <= 0.0))
    n_ge = int(np.sum(boot_diffs >= 0.0))
    p_pct = min(1.0, 2.0 * min((n_le + 1.0) / (n_valid + 1.0), (n_ge + 1.0) / (n_valid + 1.0)))

    return {
        "estimand": estimand,
        "metric_key": metric_key,
        "mean_diff": float(mean_diff),
        "ci95_low": float(ci_lo),
        "ci95_high": float(ci_hi),
        "cluster_bootstrap_percentile_p": float(p_pct),
        "n_families_effective": int(g_eff),
        "n_valid_boot_draws": int(n_valid),
        "inference_note": BOOTSTRAP_INFERENCE_NOTE,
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
    strict_grammar_only: bool = False,
) -> Dict[str, Any]:
    """Run one v2 arm on disjoint online SyGuS-SLIA tasks with complete cold (incl. feature prep) & amortized costs."""
    if arm not in P4_V2_ARMS:
        raise ValueError(f"Unknown P4 v2 arm: {arm!r}; expected one of {P4_V2_ARMS}")

    uses_hard_c0 = arm != "B00_NoCertNeg_NoC0"
    uses_learning = arm != "NoLearn_C0_GrammarOrder"
    is_tcal_arm = arm in TCAL_EXTERNAL_ARMS

    norm_pol: Optional[NormalizedContinualPolicy] = None
    tcal_pol: Any = None
    tcal_diag: Dict[str, Any] = {}

    t_arch0 = time.perf_counter()
    # Complete cold offline charges for learned arms (P0-B: feature_prep_ms + compile + screen + verif + overhead!)
    off_feat_ms = float(archive_stats.get("archive_feature_prep_ms", 0.0)) if uses_learning else 0.0
    on_feat_ms = sum(float(pt.base_feat_prep_ms) for pt in on_tasks) if uses_learning else 0.0
    feature_prep_ms = off_feat_ms + on_feat_ms

    arch_screen_ms = float(archive_stats.get("archive_screen_ms", 0.0)) if uses_learning else 0.0
    arch_verif_ms = float(archive_stats.get("archive_verif_ms", 0.0)) if uses_learning else 0.0
    arch_overhead_ms = float(archive_stats.get("archive_collection_overhead_ms", 0.0)) if uses_learning else 0.0
    off_compile_ms = float(archive_stats.get("archive_pool_compile_ms", 0.0)) if uses_learning else 0.0

    if uses_learning:
        if arm == "B00_NoCertNeg_NoC0":
            norm_pol = NormalizedContinualPolicy(feat_dim=SLIA_BASE_FEAT_DIM, norm_l2=1e-2, prior_w0=None)
            for tr in off_logs:
                if tr["is_refuted"]:
                    continue
                norm_pol.add(tr["base_feat"], tr["passed"], tr["obj_j"], tr["verify_calls"], is_offline=True)
            norm_pol.refit()
        elif arm in ("S_SignedPrior_plus_C0", "B11_ProofZeroW0"):
            dim = SLIA_BASE_FEAT_DIM + SLIA_PROOF_DIM
            w0 = np.zeros(dim, dtype=np.float64)
            if arm == "S_SignedPrior_plus_C0":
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
                y_arch = np.asarray([1.0 if tr["passed"] else 0.0 for tr in off_logs], dtype=np.float64)
                y_reg_arch = np.asarray(
                    [_step1_quality_target(bool(tr["passed"]), float(tr["obj_j"]), int(tr["verify_calls"])) for tr in off_logs],
                    dtype=np.float64,
                )
                w_arch = np.asarray([_step1_offline_weight(bool(tr["passed"])) for tr in off_logs], dtype=np.float64)
                ref_arch = np.asarray([bool(tr["is_refuted"]) for tr in off_logs], dtype=bool)
                arm_uses_proof_kinds = arm in (
                    "C2_AdditiveLogit_C0",
                    "C4a_TCAL_Nuclear_C0",
                    "C4b_PCST_Subspace_C0",
                    "C5a_ShuffledProof_Nuclear_C0",
                    "C5b_ShuffledProof_Subspace_C0",
                )
                pk_arch: Optional[np.ndarray] = (
                    np.asarray(
                        [
                            int(tr["proof_kind_idx"])
                            if "proof_kind_idx" in tr
                            else (SLIA_PROOF_INDEX[tr["proof_kind"]] if tr["proof_kind"] is not None else -1)
                            for tr in off_logs
                        ],
                        dtype=np.int64,
                    )
                    if arm_uses_proof_kinds
                    else None
                )
                fam_arch = [str(tr.get("family_id", tr.get("task_id", "fam"))) for tr in off_logs]
                tcal_diag = tcal_pol.fit_archive(
                    X_arch,
                    y_arch,
                    w_arch,
                    ref_arch,
                    pk_arch,
                    family_ids=fam_arch,
                    y_reg=y_reg_arch,
                ) or {}
    raw_arch_fit_ms = (time.perf_counter() - t_arch0) * 1e3
    telemetry_wall_ms = min(raw_arch_fit_ms, float(tcal_diag.get("telemetry_wall_ms", 0.0)))
    arch_fit_ms = max(0.0, raw_arch_fit_ms - telemetry_wall_ms)
    arch_ms = arch_screen_ms + arch_fit_ms

    cert_ms = 0.0
    rank_ms = 0.0
    verif_ms = 0.0
    online_nom_wall_ms = 0.0
    solved = 0
    raw_return_adm_count = 0
    tot_cand_evals = 0
    tot_io_evals = 0
    tot_c0_calls = 0
    tot_c0_refuted = 0
    soundness_conflicts = 0
    family_ledger: List[Dict[str, Any]] = []

    for pt in on_tasks:
        ts_score0 = time.perf_counter()
        if norm_pol is not None:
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
            strict_grammar_only=strict_grammar_only,
            collect_frontiers=collect_frontiers,
        )
        task_rank_ms = score_ms + float(ev["rank_ms"])
        fp_wall = (float(ev["first_pass_wall_ms"]) + score_ms) if ev["first_pass_wall_ms"] is not None else None

        upd_ms = 0.0
        obs = ev["online_obs"]
        if obs:
            tu0 = time.perf_counter()
            if norm_pol is not None:
                if arm in ("S_SignedPrior_plus_C0", "B11_ProofZeroW0"):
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
                if arm == "C0_MSE_B01":
                    y_obs = np.asarray(
                        [_step1_quality_target(passed, obj_j, io_ev) for _, passed, obj_j, io_ev in obs],
                        dtype=np.float64,
                    )
                else:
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
        if ev["first_raw_return_grammar_admissible"]:
            raw_return_adm_count += 1

        family_ledger.append({
            "split_seed": int(split_seed),
            "regime": str(regime),
            "archive_mode": str(archive_mode),
            "pool_k": int(pool_k),
            "arm": str(arm),
            "strict_grammar_only": bool(strict_grammar_only),
            "family_id": str(pt.task.family),
            "track": str(pt.task.track),
            "pool_solvable": bool(pt.pool_solvable),
            "grammar_admissible_pool_solvable": bool(pt.grammar_admissible_pool_solvable),
            "solved": bool(ev["solved"]),
            "strict_grammar_solved": ev["strict_grammar_solved"],
            "first_raw_return_grammar_admissible": bool(ev["first_raw_return_grammar_admissible"]),
            "solved_at_budget": dict(ev["solved_at_budget"]),
            "strict_solved_at_budget": ev["strict_solved_at_budget"],
            "first_raw_return_admissible_at_budget": dict(ev["first_raw_return_admissible_at_budget"]),
            "first_pass_eval": ev["first_pass_eval"],
            "first_pass_io_evals": ev["first_pass_io_evals"],
            "first_pass_wall_ms": round(fp_wall, 6) if fp_wall is not None else None,
            "first_pass_return_grammar_admissible": bool(ev["first_pass_return_grammar_admissible"]),
            "cand_evals": int(ev["cand_evals"]),
            "io_evals": int(ev["io_evals"]),
            "c0_calls": int(ev["c0_calls"]),
            "c0_refuted": int(ev["c0_refuted"]),
            "skipped_verif_count": int(ev["skipped_verif_count"]),
            "skipped_verif_ms_eval_only": round(float(ev["skipped_verif_ms_eval_only"]), 6),
            "feature_prep_ms": round(float(pt.base_feat_prep_ms) if uses_learning else 0.0, 6),
            "pool_compile_ms": round(float(pt.compile_ms) if uses_hard_c0 else 0.0, 6),
            "cert_ms": round(float(ev["cert_ms"]), 6),
            "rank_ms": round(task_rank_total_ms, 6),
            "verif_ms": round(float(ev["verif_ms"]), 6),
            "total_task_ms": round(task_tot_ms, 6),
        })

    on_compile_ms = sum(float(pt.compile_ms) for pt in on_tasks) if uses_hard_c0 else 0.0
    cold_compile_ms = off_compile_ms + on_compile_ms
    other_ms = max(0.0, online_nom_wall_ms - (cert_ms + rank_ms + verif_ms))
    total_wall_ms = arch_ms + online_nom_wall_ms

    cold_cost_breakdown_ms = {
        "feature_prep_ms": float(feature_prep_ms),
        "cold_compile_ms": float(cold_compile_ms),
        "archive_screen_ms": float(arch_screen_ms),
        "archive_verif_ms": float(arch_verif_ms),
        "archive_collection_overhead_ms": float(arch_overhead_ms),
        "archive_fit_ms": float(arch_fit_ms),
        "online_cert_ms": float(cert_ms),
        "online_rank_ms": float(rank_ms),
        "online_verif_ms": float(verif_ms),
        "online_other_ms": float(other_ms),
    }
    cold_total_wall_ms = float(sum(cold_cost_breakdown_ms.values()))
    post_feature_subtotal_ms = float(cold_total_wall_ms - feature_prep_ms)

    n_on = max(1, len(on_tasks))
    n_solvable = sum(1 for pt in on_tasks if pt.pool_solvable)
    n_strict_solvable = sum(1 for pt in on_tasks if pt.grammar_admissible_pool_solvable)
    eff_solvable = n_strict_solvable if strict_grammar_only else n_solvable
    pool_cov = float(eff_solvable / n_on)
    raw_pool_cov = float(n_solvable / n_on)
    strict_pool_cov = float(n_strict_solvable / n_on)
    uncond_solve = float(solved / n_on)
    cond_solve = float(solved / eff_solvable) if eff_solvable > 0 else 0.0
    raw_return_adm_rate = float(raw_return_adm_count / n_on)

    strict_solve_rate: Optional[float] = uncond_solve if strict_grammar_only else None
    strict_cond_solve_rate: Optional[float] = (
        (float(solved / n_strict_solvable) if n_strict_solvable > 0 else 0.0) if strict_grammar_only else None
    )

    verif_frontier = compute_conditional_trace_verification_frontier(family_ledger)
    wall_frontier = compute_conditional_trace_wall_frontier(family_ledger)

    return {
        "strict_grammar_only": bool(strict_grammar_only),
        "solve_rate": uncond_solve,
        "pool_coverage": pool_cov,
        "raw_pool_coverage": raw_pool_cov,
        "conditional_solve_rate": cond_solve,
        "strict_grammar_pool_coverage": strict_pool_cov,
        "strict_grammar_solve_rate": strict_solve_rate,
        "strict_grammar_conditional_solve_rate": strict_cond_solve_rate,
        "first_raw_return_grammar_admissible_count": int(raw_return_adm_count),
        "first_raw_return_grammar_admissible_rate": raw_return_adm_rate,
        "solved_count": int(solved),
        "strict_grammar_solved_count": int(solved) if strict_grammar_only else None,
        "pool_solvable_count": int(n_solvable),
        "strict_grammar_pool_solvable_count": int(n_strict_solvable),
        "n_on_tasks": int(len(on_tasks)),
        "cand_evals": int(tot_cand_evals),
        "io_evals": int(tot_io_evals),
        "c0_calls": int(tot_c0_calls),
        "c0_refuted": int(tot_c0_refuted),
        "soundness_conflicts": int(soundness_conflicts),
        "amortized_online_wall_ms": float(online_nom_wall_ms),
        "post_feature_subtotal_ms": float(post_feature_subtotal_ms),
        "total_wall_ms": float(total_wall_ms),
        "cold_total_wall_ms": float(cold_total_wall_ms),
        "cold_cost_breakdown_ms": cold_cost_breakdown_ms,
        "archive_ingest_ms": float(arch_ms),
        "cert_screen_wall_ms": float(cert_ms),
        "rank_train_ms": float(rank_ms),
        "rank1_update_ms": 0.0,
        "verif_ms": float(verif_ms),
        "other_overhead_ms": float(other_ms),
        "conditional_trace_verification_frontier": verif_frontier,
        "conditional_trace_wall_frontier": wall_frontier,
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
    strict_grammar_only: bool = False,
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
        "strict_grammar_only": bool(strict_grammar_only),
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
                strict_grammar_only=strict_grammar_only,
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
                    strict_grammar_only=strict_grammar_only,
                )
                reg_res[arm] = r
                out["soundness_conflicts"] += r["soundness_conflicts"]
            arch_res["regimes"][reg] = reg_res
        out["archive_modes"][arch_mode] = arch_res

    return out
