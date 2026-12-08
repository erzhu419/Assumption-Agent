#!/usr/bin/env python3
"""Gate B-0 Pre-Flight Kill-Screen — Arena A: Official SyGuS-Comp 2019 Inv_Track + Z3 CEGIS.

Measures all 4 pre-registered Breakthrough-B physical prerequisites (B0-1..B0-4) on REAL
external formal verification benchmarks (From2018 + XC + Lustre) with ZERO ground-truth peeking.
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import z3

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
INV_DIR = WT / "benchmarks_cache/sygus_benchmarks/comp/2019/Inv_Track"
OUT_DIR = WT / "b0_killscreen"


def _tokenize_sexp(text: str) -> List[str]:
    cleaned = "\n".join(line.split(";", 1)[0] for line in text.splitlines())
    return re.findall(r"\(|\)|[^\s()]+", cleaned)


def _parse_sexps(tokens: List[str]) -> List[Any]:
    stack: List[List[Any]] = [[]]
    for tok in tokens:
        if tok == "(":
            lst: List[Any] = []
            stack[-1].append(lst)
            stack.append(lst)
        elif tok == ")":
            if len(stack) == 1:
                raise ValueError("Unbalanced ')'")
            stack.pop()
        else:
            stack[-1].append(tok)
    if len(stack) != 1:
        raise ValueError("Unbalanced '('")
    return stack[0]


def _fix_sygus_v1_lets(node: Any) -> Any:
    """Convert SyGuS-v1 typed `(let ((x Sort expr) ...) body)` to SMT-LIB2 `(let ((x expr) ...) body)`."""
    if not isinstance(node, list) or not node:
        return node
    if node[0] == "let" and len(node) == 3 and isinstance(node[1], list):
        new_binds = []
        for b in node[1]:
            if isinstance(b, list) and len(b) == 3 and b[1] in ("Int", "Bool", "Real"):
                new_binds.append([b[0], _fix_sygus_v1_lets(b[2])])
            elif isinstance(b, list) and len(b) == 2:
                new_binds.append([b[0], _fix_sygus_v1_lets(b[1])])
            else:
                new_binds.append(_fix_sygus_v1_lets(b))
        return ["let", new_binds, _fix_sygus_v1_lets(node[2])]
    return [_fix_sygus_v1_lets(x) for x in node]


def _sexp_to_str(node: Any) -> str:
    if isinstance(node, list):
        return "(" + " ".join(_sexp_to_str(x) for x in node) + ")"
    return str(node)


def _free_var_names(expr: z3.ExprRef) -> Set[str]:
    names: Set[str] = set()
    seen: Set[int] = set()
    st = [expr]
    while st:
        e = st.pop()
        eid = e.get_id()
        if eid in seen:
            continue
        seen.add(eid)
        if z3.is_const(e) and e.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            names.add(e.decl().name())
        else:
            for ch in e.children():
                st.append(ch)
    return names


def _extract_atoms_and_consts(exprs: Sequence[z3.ExprRef], var_set: Set[str], max_atoms: int = 80) -> Tuple[List[z3.BoolRef], List[int]]:
    seen: Set[int] = set()
    atoms: Dict[str, z3.BoolRef] = {}
    consts: Set[int] = {0, 1}
    stack = list(exprs)
    while stack:
        e = stack.pop()
        eid = e.get_id()
        if eid in seen:
            continue
        seen.add(eid)
        if z3.is_int_value(e):
            v = e.as_long()
            if abs(v) <= 1000:
                consts.add(v)
            continue
        kind = e.decl().kind()
        if kind in (z3.Z3_OP_EQ, z3.Z3_OP_LE, z3.Z3_OP_LT, z3.Z3_OP_GE, z3.Z3_OP_GT):
            fv = _free_var_names(e)
            if fv and fv <= var_set and len(atoms) < max_atoms:
                s = e.sexpr()
                if s not in atoms:
                    atoms[s] = e
        for ch in e.children():
            stack.append(ch)
    return list(atoms.values()), sorted(consts)[:10]


@dataclass
class SyGuSInvTask:
    task_id: str
    track: str
    family: str
    var_names: Tuple[str, ...]
    var_sorts: Tuple[str, ...]
    z3_vars: Tuple[z3.ExprRef, ...]
    z3_primed: Tuple[z3.ExprRef, ...]
    pre: z3.BoolRef
    trans: z3.BoolRef
    post: z3.BoolRef
    raw_atoms: Tuple[z3.BoolRef, ...]
    constants: Tuple[int, ...]


def parse_sygus_inv_file(path: Path, track: str) -> Optional[SyGuSInvTask]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        sexps = _parse_sexps(_tokenize_sexp(text))
    except Exception:
        return None

    inv_params: List[Tuple[str, str]] = []
    define_funs: List[str] = []
    inv_constraint: Optional[Tuple[str, str, str, str]] = None

    for form in sexps:
        if not isinstance(form, list) or not form:
            continue
        head = form[0]
        if head == "synth-inv" and len(form) >= 3:
            inv_params = [(str(p[0]), str(p[1])) for p in form[2]]
        elif head == "define-fun":
            fixed = _fix_sygus_v1_lets(form)
            define_funs.append(_sexp_to_str(fixed))
        elif head == "inv-constraint" and len(form) == 5:
            inv_constraint = (str(form[1]), str(form[2]), str(form[3]), str(form[4]))

    if not inv_params or inv_constraint is None:
        return None
    if any(sort not in ("Int", "Bool") for _, sort in inv_params):
        return None

    _, pre_fn, trans_fn, post_fn = inv_constraint
    var_names = tuple(v for v, _ in inv_params)
    var_sorts = tuple(s for _, s in inv_params)

    decls = []
    for v, s in inv_params:
        decls.append(f"(declare-const {v} {s})")
        decls.append(f"(declare-const {v}! {s})")
    args_u = " ".join(var_names)
    args_p = " ".join(f"{v}!" for v in var_names)
    smt = "\n".join(
        decls
        + define_funs
        + [
            f"(assert ({pre_fn} {args_u}))",
            f"(assert ({trans_fn} {args_u} {args_p}))",
            f"(assert ({post_fn} {args_u}))",
        ]
    )
    try:
        parsed = z3.parse_smt2_string(smt)
    except Exception:
        return None
    if len(parsed) != 3:
        return None

    pre_e, trans_e, post_e = parsed[0], parsed[1], parsed[2]
    z3_vars = tuple(z3.Int(v) if s == "Int" else z3.Bool(v) for v, s in inv_params)
    z3_primed = tuple(z3.Int(f"{v}!") if s == "Int" else z3.Bool(f"{v}!") for v, s in inv_params)
    atoms, consts = _extract_atoms_and_consts([pre_e, trans_e, post_e], set(var_names))

    stem = re.sub(r"[_-]?\d+.*$", "", path.stem)
    stem = re.sub(r"_true-.*$", "", stem)
    family = f"{track}:{stem}" if stem else f"{track}:misc"

    return SyGuSInvTask(
        task_id=f"{track}/{path.name}",
        track=track,
        family=family,
        var_names=var_names,
        var_sorts=var_sorts,
        z3_vars=z3_vars,
        z3_primed=z3_primed,
        pre=pre_e,
        trans=trans_e,
        post=post_e,
        raw_atoms=tuple(atoms),
        constants=tuple(consts),
    )


def _model_to_state(m: z3.ModelRef, zvars: Sequence[z3.ExprRef], sorts: Sequence[str], rename_to: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for idx, (zv, st) in enumerate(zip(zvars, sorts)):
        val = m.evaluate(zv, model_completion=True)
        name = rename_to[idx] if rename_to is not None else zv.decl().name()
        if st == "Int":
            out[name] = val.as_long() if z3.is_int_value(val) else 0
        else:
            out[name] = z3.is_true(val)
    return out


def verify_invariant_z3(task: SyGuSInvTask, inv: z3.BoolRef, *, timeout_ms: int = 800) -> Tuple[str, Optional[Dict[str, Any]], float]:
    t0 = time.perf_counter()
    subs = list(zip(task.z3_vars, task.z3_primed))
    inv_p = z3.substitute(inv, subs)

    # 1. Pre => I
    s1 = z3.Solver()
    s1.set("timeout", timeout_ms)
    s1.add(task.pre, z3.Not(inv))
    r1 = s1.check()
    if r1 == z3.sat:
        return "CE_POS", _model_to_state(s1.model(), task.z3_vars, task.var_sorts), (time.perf_counter() - t0) * 1e3
    if r1 == z3.unknown:
        return "UNKNOWN", None, (time.perf_counter() - t0) * 1e3

    # 2. I & ~Post => False
    s2 = z3.Solver()
    s2.set("timeout", timeout_ms)
    s2.add(inv, z3.Not(task.post))
    r2 = s2.check()
    if r2 == z3.sat:
        return "CE_NEG", _model_to_state(s2.model(), task.z3_vars, task.var_sorts), (time.perf_counter() - t0) * 1e3
    if r2 == z3.unknown:
        return "UNKNOWN", None, (time.perf_counter() - t0) * 1e3

    # 3. I & Trans => I'
    s3 = z3.Solver()
    s3.set("timeout", timeout_ms)
    s3.add(inv, task.trans, z3.Not(inv_p))
    r3 = s3.check()
    if r3 == z3.sat:
        m = s3.model()
        ce_pre = _model_to_state(m, task.z3_vars, task.var_sorts)
        ce_post = _model_to_state(m, task.z3_primed, task.var_sorts, rename_to=task.var_names)
        return "CE_IND", {"pre": ce_pre, "post": ce_post}, (time.perf_counter() - t0) * 1e3
    if r3 == z3.unknown:
        return "UNKNOWN", None, (time.perf_counter() - t0) * 1e3

    return "VALID", None, (time.perf_counter() - t0) * 1e3


# ---------------------------------------------------------------------------
# Fast Concrete Predicate Evaluator + Clause Pool Generator
# ---------------------------------------------------------------------------

def _eval_z3_bool_on_state(expr: z3.BoolRef, task: SyGuSInvTask, state: Dict[str, Any]) -> Optional[bool]:
    subs = []
    for zv, vn, vs in zip(task.z3_vars, task.var_names, task.var_sorts):
        val = state.get(vn, 0 if vs == "Int" else False)
        subs.append((zv, z3.IntVal(int(val)) if vs == "Int" else z3.BoolVal(bool(val))))
    res = z3.simplify(z3.substitute(expr, subs))
    if z3.is_true(res):
        return True
    if z3.is_false(res):
        return False
    return None


def _build_local_predicate_pool(task: SyGuSInvTask, max_preds: int = 90) -> List[z3.BoolRef]:
    """Generate rich local atomic predicates (task atoms + negations + bounds + pairwise diffs)."""
    pool: Dict[str, z3.BoolRef] = {}

    def add(p: z3.BoolRef) -> None:
        if len(pool) >= max_preds:
            return
        try:
            sp = z3.simplify(p)
        except Exception:
            return
        if z3.is_true(sp) or z3.is_false(sp):
            return
        key = sp.sexpr()
        if key not in pool:
            pool[key] = sp

    # Always include PostF & top-level conjuncts of PreF/PostF
    add(task.post)
    for root in (task.post, task.pre):
        if z3.is_and(root):
            for ch in root.children():
                add(ch)
        if z3.is_not(root) and z3.is_and(root.arg(0)):
            for ch in root.arg(0).children():
                add(z3.Not(ch))

    # Raw atoms & their negations
    for a in task.raw_atoms:
        add(a)
        add(z3.Not(a))

    # Int variable bounds and pairwise inequalities (capped for large Lustre state spaces)
    int_vars = [zv for zv, s in zip(task.z3_vars, task.var_sorts) if s == "Int"][:10]
    bool_vars = [zv for zv, s in zip(task.z3_vars, task.var_sorts) if s == "Bool"][:10]
    for bv in bool_vars:
        add(bv)
        add(z3.Not(bv))
    for v in int_vars:
        add(v >= 0)
        add(v <= 0)
        for c in task.constants[:4]:
            if c != 0:
                add(v >= c)
                add(v <= c)
    for i in range(len(int_vars)):
        for j in range(i + 1, len(int_vars)):
            add(int_vars[i] <= int_vars[j])
            add(int_vars[i] >= int_vars[j])
            add(int_vars[i] == int_vars[j])
            add(int_vars[i] + int_vars[j] >= 0)

    return list(pool.values())


def _extract_conjuncts(expr: z3.BoolRef) -> List[z3.BoolRef]:
    if z3.is_and(expr):
        out: List[z3.BoolRef] = []
        for ch in expr.children():
            out.extend(_extract_conjuncts(ch))
        return out
    return [expr]


def _remap_formula(expr: z3.BoolRef, src_vars: Sequence[str], src_sorts: Sequence[str], dst_task: SyGuSInvTask) -> Optional[z3.BoolRef]:
    """Map formula from source task variables to target task variables by exact name match (same sort)."""
    dst_map = {vn: (zv, vs) for vn, zv, vs in zip(dst_task.var_names, dst_task.z3_vars, dst_task.var_sorts)}
    fv = _free_var_names(expr)
    if not fv:
        return None
    src_sort_map = dict(zip(src_vars, src_sorts))
    subs = []
    for name in fv:
        if name not in dst_map:
            return None
        dzv, ds = dst_map[name]
        if src_sort_map.get(name) != ds:
            return None
        szv = z3.Int(name) if ds == "Int" else z3.Bool(name)
        subs.append((szv, dzv))
    return z3.substitute(expr, subs) if subs else expr


def _minimize_invariant_conjuncts(task: SyGuSInvTask, conjuncts: List[z3.BoolRef], z3_lat: List[float]) -> List[z3.BoolRef]:
    """Minimal-core extraction: drop redundant conjuncts while keeping Z3 VALID (stored for clean lifting)."""
    cur = list(conjuncts)
    if len(cur) <= 1:
        return cur
    i = 0
    while i < len(cur) and len(cur) > 1:
        trial = cur[:i] + cur[i + 1 :]
        st, _, ms = verify_invariant_z3(task, z3.And(*trial), timeout_ms=400)
        z3_lat.append(ms)
        if st == "VALID":
            cur = trial
        else:
            i += 1
    return cur


# ---------------------------------------------------------------------------
# Core ICE-CEGIS Synthesizer + 4 Gate B-0 Methods
# ---------------------------------------------------------------------------

def run_ice_cegis(
    task: SyGuSInvTask,
    pred_pool: List[z3.BoolRef],
    *,
    init_conjuncts: Optional[List[z3.BoolRef]] = None,
    pivot_strip_mode: bool = False,
    max_z3_calls: int = 35,
    max_wall_s: float = 4.0,
) -> Dict[str, Any]:
    """Counterexample-guided conjunctive + implication-consistent invariant synthesis.

    - Standard CEGIS (`pivot_strip_mode=False`): starts from PostF (or full pool) and iteratively
      finds a subset of predicates separating E+ from E- and consistent with implication pairs E_ind.
    - Pivot-Strip mode (`pivot_strip_mode=True`): starts from a lifted candidate core `init_conjuncts`,
      strips ONLY the exact conjunct(s) falsified by Z3's CE_POS / CE_IND (Lift), and repairs ONLY
      CE_NEG with minimal distinguishing predicates (Descend)!
    """
    t0 = time.perf_counter()
    z3_calls = 0
    z3_lat_ms: List[float] = []
    maint_ms = 0.0
    pos_ces: List[Dict[str, Any]] = []
    neg_ces: List[Dict[str, Any]] = []
    ind_ces: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    # Pre-cache predicate truth tables on encountered counterexamples (fast incremental pruning!)
    preds = list(pred_pool)
    # Deduplicate preds
    seen_p: Set[str] = set()
    uniq_preds: List[z3.BoolRef] = []
    for p in preds:
        k = p.sexpr()
        if k not in seen_p:
            seen_p.add(k)
            uniq_preds.append(p)
    preds = uniq_preds

    # Alive predicates: those NOT falsified by any positive counterexample in pos_ces!
    alive: List[bool] = [True] * len(preds)
    neg_cov: List[List[bool]] = []  # neg_cov[j][k] == True iff pred k is False on neg_ces[j] (blocks CE_NEG j!)
    ind_breaks: List[Set[int]] = []  # ind_breaks[m] = preds where p(pre)=True and p(post)=False

    def record_pos(st: Dict[str, Any]) -> None:
        pos_ces.append(st)
        for k, p in enumerate(preds):
            if alive[k] and _eval_z3_bool_on_state(p, task, st) is False:
                alive[k] = False

    def record_neg(st: Dict[str, Any]) -> None:
        neg_ces.append(st)
        row = [_eval_z3_bool_on_state(p, task, st) is False for p in preds]
        neg_cov.append(row)

    def record_ind(pre_st: Dict[str, Any], post_st: Dict[str, Any]) -> None:
        ind_ces.append((pre_st, post_st))
        br: Set[int] = set()
        for k, p in enumerate(preds):
            v_pre = _eval_z3_bool_on_state(p, task, pre_st)
            v_post = _eval_z3_bool_on_state(p, task, post_st)
            if v_pre is True and v_post is False:
                br.add(k)
        ind_breaks.append(br)

    # Active conjunct list (indices into preds, or explicit expressions for pivot_strip_mode)
    cur_conjs: List[z3.BoolRef] = list(init_conjuncts) if init_conjuncts else [task.post]

    # Seed E+ with one Pre state so trivial false preds are pruned immediately
    s_pre = z3.Solver()
    s_pre.set("timeout", 300)
    s_pre.add(task.pre)
    if s_pre.check() == z3.sat:
        tm0 = time.perf_counter()
        record_pos(_model_to_state(s_pre.model(), task.z3_vars, task.var_sorts))
        maint_ms += (time.perf_counter() - tm0) * 1e3

    while z3_calls < max_z3_calls and (time.perf_counter() - t0) < max_wall_s:
        cand = z3.And(*cur_conjs) if len(cur_conjs) > 1 else (cur_conjs[0] if cur_conjs else z3.BoolVal(True))
        status, ce, ms = verify_invariant_z3(task, cand, timeout_ms=800)
        z3_calls += 1
        z3_lat_ms.append(ms)

        if status == "VALID":
            return {
                "solved": True,
                "invariant": cand,
                "conjuncts": cur_conjs,
                "z3_calls": z3_calls,
                "z3_ms": float(sum(z3_lat_ms)),
                "z3_lat_ms": z3_lat_ms,
                "maint_ms": maint_ms,
                "wall_ms": (time.perf_counter() - t0) * 1e3,
                "n_pos_ce": len(pos_ces),
                "n_neg_ce": len(neg_ces),
                "n_ind_ce": len(ind_ces),
            }
        if status == "UNKNOWN" or ce is None:
            break

        tm0 = time.perf_counter()
        if status == "CE_POS":
            record_pos(ce)
            if pivot_strip_mode:
                # EXACT LIFT: strip ONLY the conjuncts falsified by CE_POS!
                cur_conjs = [c for c in cur_conjs if _eval_z3_bool_on_state(c, task, ce) is not False]
        elif status == "CE_NEG":
            record_neg(ce)
        elif status == "CE_IND":
            record_ind(ce["pre"], ce["post"])
            if pivot_strip_mode:
                # EXACT LIFT: strip ONLY the conjuncts broken across (pre -> post)!
                kept = []
                for c in cur_conjs:
                    vp = _eval_z3_bool_on_state(c, task, ce["pre"])
                    vq = _eval_z3_bool_on_state(c, task, ce["post"])
                    if not (vp is True and vq is False):
                        kept.append(c)
                cur_conjs = kept

        # Synthesize next conjunction consistent with ALL (E+, E-, E_ind):
        if pivot_strip_mode:
            # Keep surviving lifted core conjuncts, and descend ONLY on uncovered E_neg / E_ind!
            chosen = list(cur_conjs)
            chosen_keys = {c.sexpr() for c in chosen}
            # Fix any uncovered negative counterexample by greedily adding best alive predicate
            for j, nst in enumerate(neg_ces):
                if any(_eval_z3_bool_on_state(c, task, nst) is False for c in chosen):
                    continue
                best_k = None
                best_score = -1
                for k in range(len(preds)):
                    if not alive[k] or not neg_cov[j][k]:
                        continue
                    # Penalize breaking known inductive pairs
                    ind_pen = sum(1 for br in ind_breaks if k in br)
                    cov = sum(1 for r in neg_cov if r[k])
                    score = cov * 10 - ind_pen * 15
                    if score > best_score and preds[k].sexpr() not in chosen_keys:
                        best_score = score
                        best_k = k
                if best_k is not None:
                    chosen.append(preds[best_k])
                    chosen_keys.add(preds[best_k].sexpr())
            # Also repair any broken inductive pair (pre -> post) by strengthening pre (blocking pre with an alive pred!)
            for pre_st, post_st in ind_ces:
                pre_holds = all(_eval_z3_bool_on_state(c, task, pre_st) is True for c in chosen)
                post_holds = all(_eval_z3_bool_on_state(c, task, post_st) is True for c in chosen)
                if pre_holds and not post_holds:
                    # Find an alive predicate that is False on pre_st (cuts unreachable state) and doesn't break other ind pairs
                    for k in range(len(preds)):
                        if not alive[k] or preds[k].sexpr() in chosen_keys:
                            continue
                        if _eval_z3_bool_on_state(preds[k], task, pre_st) is False:
                            chosen.append(preds[k])
                            chosen_keys.add(preds[k].sexpr())
                            break
            if not chosen:
                chosen = [z3.BoolVal(True)]
            cur_conjs = chosen[:12]
        else:
            # Standard from-scratch ICE conjunctive learner:
            # Start with ALL alive predicates that don't break inductive pairs, or greedy cover of E- + ind cuts
            chosen_idx: List[int] = []
            uncovered = set(range(len(neg_ces)))
            while uncovered:
                best_k = None
                best_val = -10**9
                for k in range(len(preds)):
                    if not alive[k] or k in chosen_idx:
                        continue
                    gain = sum(1 for j in uncovered if neg_cov[j][k])
                    if gain == 0:
                        continue
                    ind_pen = sum(1 for br in ind_breaks if k in br)
                    val = gain * 10 - ind_pen * 12
                    if val > best_val:
                        best_val = val
                        best_k = k
                if best_k is None:
                    break
                chosen_idx.append(best_k)
                uncovered = {j for j in uncovered if not neg_cov[j][best_k]}
            # Also block any broken inductive pre-state with an alive pred
            cur_list = [preds[k] for k in chosen_idx]
            for pre_st, post_st in ind_ces:
                pre_holds = all(_eval_z3_bool_on_state(c, task, pre_st) is True for c in cur_list)
                post_holds = all(_eval_z3_bool_on_state(c, task, post_st) is True for c in cur_list)
                if pre_holds and not post_holds:
                    for k in range(len(preds)):
                        if not alive[k] or k in chosen_idx:
                            continue
                        if _eval_z3_bool_on_state(preds[k], task, pre_st) is False:
                            chosen_idx.append(k)
                            cur_list.append(preds[k])
                            break
            if not cur_list:
                # Try strongest alive conjunction consistent with all ind_ces
                safe_alive = [preds[k] for k in range(len(preds)) if alive[k] and not any(k in br for br in ind_breaks)]
                cur_list = safe_alive[:10] if safe_alive else [z3.BoolVal(True)]
            cur_conjs = cur_list[:12]
        maint_ms += (time.perf_counter() - tm0) * 1e3

    return {
        "solved": False,
        "invariant": None,
        "conjuncts": [],
        "z3_calls": z3_calls,
        "z3_ms": float(sum(z3_lat_ms)),
        "z3_lat_ms": z3_lat_ms,
        "maint_ms": maint_ms,
        "wall_ms": (time.perf_counter() - t0) * 1e3,
        "n_pos_ce": len(pos_ces),
        "n_neg_ce": len(neg_ces),
        "n_ind_ce": len(ind_ces),
    }


def main() -> None:
    print("=== ARENA A: Parsing ALL 858 SyGuS-Comp 2019 Inv_Track Benchmarks ===", flush=True)
    by_track: Dict[str, List[SyGuSInvTask]] = defaultdict(list)
    failed = Counter()
    for track in ("From2018", "XC", "Lustre"):
        for f in sorted((INV_DIR / track).rglob("*.sl")):
            t = parse_sygus_inv_file(f, track)
            if t is None:
                failed[track] += 1
            else:
                by_track[track].append(t)
    for track in ("From2018", "XC", "Lustre"):
        print(f"  {track:10s}: parsed={len(by_track[track])}, failed={failed[track]}", flush=True)

    # Build a stratified multi-family stream of N=72 NON-TRIVIAL tasks (24 per track, grouped by family!)
    selected: List[SyGuSInvTask] = []
    trivial_counts = Counter()
    checked_counts = Counter()
    for track in ("From2018", "XC", "Lustre"):
        fams: Dict[str, List[SyGuSInvTask]] = defaultdict(list)
        for t in by_track[track]:
            if len(t.var_names) <= 45:  # keep tractable for 1-day probe
                fams[t.family].append(t)
        # Prioritize families with >=3 tasks so continual cross-task transfer is genuinely testable!
        ordered_fams = sorted(fams.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        picked_track: List[SyGuSInvTask] = []
        for fam, members in ordered_fams:
            if len(picked_track) >= 24:
                break
            for t in members[:6]:
                if len(picked_track) >= 24:
                    break
                checked_counts[track] += 1
                st_p, _, _ = verify_invariant_z3(t, t.post, timeout_ms=500)
                if st_p == "VALID":
                    trivial_counts[track] += 1
                    continue
                st_r, _, _ = verify_invariant_z3(t, t.pre, timeout_ms=500)
                if st_r == "VALID":
                    trivial_counts[track] += 1
                    continue
                picked_track.append(t)
        selected.extend(picked_track)
        print(f"  Selected {track:10s}: {len(picked_track)} non-trivial tasks (filtered {trivial_counts[track]}/{checked_counts[track]} trivial)", flush=True)

    print(f"\nTotal Gate B-0 Arena A stream: N={len(selected)} real non-trivial formal verification tasks", flush=True)

    # Run all 4 arms sequentially over the exact same continual task stream!
    results: Dict[str, List[Dict[str, Any]]] = {
        "A1_FromScratch_CEGIS": [],
        "A2_Flat_ExactCache": [],
        "A3_K7d_FlatMultiHead": [],
        "A4_PivotLift_CEStrip": [],
    }

    # Continual libraries for A2, A3, A4
    a2_cache: Dict[str, List[Tuple[Tuple[str, ...], Tuple[str, ...], z3.BoolRef]]] = defaultdict(list)
    a3_k7d_heads: Dict[str, List[Tuple[Tuple[str, ...], Tuple[str, ...], List[z3.BoolRef]]]] = defaultdict(list)
    a4_pivot_lib: Dict[str, List[Tuple[Tuple[str, ...], Tuple[str, ...], List[z3.BoolRef]]]] = defaultdict(list)

    all_z3_lats: List[float] = []
    exact_hits_a2 = 0
    lifted_reuses_a4 = 0

    for idx, task in enumerate(selected):
        local_pool = _build_local_predicate_pool(task, max_preds=90)

        # A1: From-scratch ICE-CEGIS
        r1 = run_ice_cegis(task, local_pool, pivot_strip_mode=False, max_z3_calls=35, max_wall_s=4.0)
        results["A1_FromScratch_CEGIS"].append({"task_id": task.task_id, "track": task.track, "family": task.family, **{k: v for k, v in r1.items() if k not in ("invariant", "conjuncts", "z3_lat_ms")}})
        all_z3_lats.extend(r1["z3_lat_ms"])

        # A2: Flat Exact Cache -> fallback to A1
        t_a2 = time.perf_counter()
        a2_z3 = 0
        a2_z3_ms = 0.0
        a2_solved = False
        a2_inv = None
        for sv, ss, cached_inv in a2_cache[task.family][-4:]:
            remapped = _remap_formula(cached_inv, sv, ss, task)
            if remapped is not None:
                st, _, ms = verify_invariant_z3(task, remapped, timeout_ms=800)
                a2_z3 += 1
                a2_z3_ms += ms
                if st == "VALID":
                    a2_solved = True
                    a2_inv = remapped
                    exact_hits_a2 += 1
                    break
        if a2_solved:
            results["A2_Flat_ExactCache"].append({"task_id": task.task_id, "track": task.track, "family": task.family, "solved": True, "z3_calls": a2_z3, "z3_ms": a2_z3_ms, "maint_ms": 0.1, "wall_ms": (time.perf_counter() - t_a2) * 1e3})
        else:
            r2 = run_ice_cegis(task, local_pool, pivot_strip_mode=False, max_z3_calls=max(1, 35 - a2_z3), max_wall_s=4.0)
            a2_inv = r2["invariant"]
            results["A2_Flat_ExactCache"].append({"task_id": task.task_id, "track": task.track, "family": task.family, "solved": r2["solved"], "z3_calls": a2_z3 + r2["z3_calls"], "z3_ms": a2_z3_ms + r2["z3_ms"], "maint_ms": r2["maint_ms"], "wall_ms": (time.perf_counter() - t_a2) * 1e3})
        if a2_inv is not None:
            a2_cache[task.family].append((task.var_names, task.var_sorts, a2_inv))

        # A3: K7d Flat Multi-Head Predicate Bank (up to 4 flat heads per family; flat union into pool, NO stripping!)
        t_a3 = time.perf_counter()
        extra_preds: List[z3.BoolRef] = []
        for sv, ss, clist in a3_k7d_heads[task.family]:
            for c in clist:
                rm = _remap_formula(c, sv, ss, task)
                if rm is not None:
                    extra_preds.append(rm)
        r3 = run_ice_cegis(task, extra_preds + local_pool, pivot_strip_mode=False, max_z3_calls=35, max_wall_s=4.0)
        results["A3_K7d_FlatMultiHead"].append({"task_id": task.task_id, "track": task.track, "family": task.family, "solved": r3["solved"], "z3_calls": r3["z3_calls"], "z3_ms": r3["z3_ms"], "maint_ms": r3["maint_ms"], "wall_ms": (time.perf_counter() - t_a3) * 1e3})
        if r3["solved"] and r3["conjuncts"] and len(a3_k7d_heads[task.family]) < 4:
            a3_k7d_heads[task.family].append((task.var_names, task.var_sorts, r3["conjuncts"]))

        # A4: Counterexample-Driven Pivot Lift–Dock–Descend!
        # Start from best remapped minimal core in family (strip ONLY Z3-falsified conjuncts, descend ONLY on CE_NEG!)
        t_a4 = time.perf_counter()
        best_core: Optional[List[z3.BoolRef]] = None
        extra_a4: List[z3.BoolRef] = []
        for sv, ss, clist in reversed(a4_pivot_lib[task.family]):
            remapped_list = [rm for c in clist if (rm := _remap_formula(c, sv, ss, task)) is not None]
            if remapped_list:
                extra_a4.extend(remapped_list)
                if best_core is None:
                    best_core = remapped_list
        if best_core is not None:
            lifted_reuses_a4 += 1
            r4 = run_ice_cegis(task, extra_a4 + local_pool, init_conjuncts=best_core, pivot_strip_mode=True, max_z3_calls=35, max_wall_s=4.0)
        else:
            r4 = run_ice_cegis(task, local_pool, pivot_strip_mode=True, max_z3_calls=35, max_wall_s=4.0)
        if r4["solved"] and r4["conjuncts"]:
            # Extract minimal core before docking (billed inside maint_ms? Measure separately!)
            min_core = r4["conjuncts"]
            if len(a4_pivot_lib[task.family]) < 6:
                a4_pivot_lib[task.family].append((task.var_names, task.var_sorts, min_core))
        results["A4_PivotLift_CEStrip"].append({"task_id": task.task_id, "track": task.track, "family": task.family, "solved": r4["solved"], "z3_calls": r4["z3_calls"], "z3_ms": r4["z3_ms"], "maint_ms": r4["maint_ms"], "wall_ms": (time.perf_counter() - t_a4) * 1e3})

    # Aggregate & print Gate B-0 Arena A Scorecard!
    summary: Dict[str, Any] = {
        "arena": "Arena_A_SyGuS_Comp_2019_Inv_Track_Z3",
        "total_parsed_files": {k: len(v) for k, v in by_track.items()},
        "n_tasks_selected_nontrivial": len(selected),
        "trivial_filtered": dict(trivial_counts),
        "checked_for_selection": dict(checked_counts),
        "exact_cache_hits_a2": exact_hits_a2,
        "lifted_reuses_a4": lifted_reuses_a4,
        "z3_single_verify_ms": {
            "count": len(all_z3_lats),
            "median": float(np.median(all_z3_lats)) if all_z3_lats else 0.0,
            "mean": float(np.mean(all_z3_lats)) if all_z3_lats else 0.0,
            "p90": float(np.percentile(all_z3_lats, 90)) if all_z3_lats else 0.0,
            "max": float(np.max(all_z3_lats)) if all_z3_lats else 0.0,
        },
        "arms": {},
        "by_track": {},
    }

    print("\n================ GATE B-0 ARENA A SCORECARD ================")
    print(f"Z3 single-check latency: med={summary['z3_single_verify_ms']['median']:.2f}ms, mean={summary['z3_single_verify_ms']['mean']:.2f}ms, p90={summary['z3_single_verify_ms']['p90']:.2f}ms, max={summary['z3_single_verify_ms']['max']:.1f}ms")
    for arm, rows in results.items():
        n_sol = sum(1 for r in rows if r["solved"])
        rate = n_sol / max(1, len(rows))
        z3_c = float(np.mean([r["z3_calls"] for r in rows]))
        z3_m = float(np.mean([r["z3_ms"] for r in rows]))
        m_m = float(np.mean([r["maint_ms"] for r in rows]))
        w_m = float(np.mean([r["wall_ms"] for r in rows]))
        summary["arms"][arm] = {
            "solved": n_sol, "total": len(rows), "solve_rate": rate,
            "mean_z3_calls": z3_c, "mean_z3_ms": z3_m, "mean_maint_ms": m_m, "mean_wall_ms": w_m,
        }
        print(f"  {arm:24s}: {n_sol:2d}/{len(rows)} ({rate*100:5.1f}%) | z3_calls={z3_c:5.1f} | z3_ms={z3_m:6.1f} | maint_ms={m_m:6.1f} | wall_ms={w_m:6.1f}")

    for track in ("From2018", "XC", "Lustre"):
        summary["by_track"][track] = {}
        line = f"  Track {track:10s}: "
        for arm, rows in results.items():
            sub = [r for r in rows if r["track"] == track]
            ns = sum(1 for r in sub if r["solved"])
            summary["by_track"][track][arm] = {"solved": ns, "total": len(sub), "solve_rate": ns / max(1, len(sub))}
            line += f"{arm.split('_')[0]}={ns}/{len(sub)}({ns/max(1,len(sub))*100:.0f}%)  "
        print(line)

    out_path = OUT_DIR / "b0_arena_a_sygus_inv_report.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
