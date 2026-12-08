#!/usr/bin/env python3
"""Gate B-0 Arena A: Official SyGuS-Comp 2019 Inv_Track -> Z3 parser + physical kill-screen."""
from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import z3

WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
INV_DIR = WT / "benchmarks_cache/sygus_benchmarks/comp/2019/Inv_Track"
OUT_DIR = WT / "b0_killscreen"


# ---------------------------------------------------------------------------
# 1. Exact SyGuS-to-Z3 Parser (delegates formula parsing to Z3's native SMT2 parser!)
# ---------------------------------------------------------------------------

def _tokenize_sexp(text: str) -> List[str]:
    lines = []
    for line in text.splitlines():
        idx = line.find(";")
        lines.append(line[:idx] if idx >= 0 else line)
    cleaned = "\n".join(lines)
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


def _sexp_to_str(node: Any) -> str:
    if isinstance(node, list):
        return "(" + " ".join(_sexp_to_str(x) for x in node) + ")"
    return str(node)


@dataclass
class SyGuSInvTask:
    task_id: str
    track: str
    family: str
    path: str
    inv_name: str
    var_names: Tuple[str, ...]
    var_sorts: Tuple[str, ...]
    z3_vars: Tuple[z3.ExprRef, ...]
    z3_primed: Tuple[z3.ExprRef, ...]
    pre: z3.BoolRef
    trans: z3.BoolRef
    post: z3.BoolRef
    raw_atoms: Tuple[z3.BoolRef, ...]
    constants: Tuple[int, ...]


def _extract_atoms_and_consts(exprs: Sequence[z3.ExprRef], var_set: Set[str]) -> Tuple[List[z3.BoolRef], List[int]]:
    """Walk Z3 ASTs to collect atomic inequalities/equalities over unprimed state vars & integer constants."""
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
            if abs(v) <= 10000:
                consts.add(v)
            continue
        decl = e.decl()
        kind = decl.kind()
        if kind in (z3.Z3_OP_EQ, z3.Z3_OP_LE, z3.Z3_OP_LT, z3.Z3_OP_GE, z3.Z3_OP_GT):
            # Keep only atoms over unprimed state variables (no '!' primed vars)
            free_names = _free_var_names(e)
            if free_names and free_names <= var_set:
                s = e.sexpr()
                if s not in atoms:
                    atoms[s] = e
        for ch in e.children():
            stack.append(ch)
    return list(atoms.values()), sorted(consts)[:12]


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


def parse_sygus_inv_file(path: Path, track: str) -> Optional[SyGuSInvTask]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        sexps = _parse_sexps(_tokenize_sexp(text))
    except Exception:
        return None

    inv_name = None
    inv_params: List[Tuple[str, str]] = []
    define_funs: List[str] = []
    inv_constraint: Optional[Tuple[str, str, str, str]] = None

    for form in sexps:
        if not isinstance(form, list) or not form:
            continue
        head = form[0]
        if head == "synth-inv" and len(form) >= 3:
            inv_name = str(form[1])
            inv_params = [(str(p[0]), str(p[1])) for p in form[2]]
        elif head == "define-fun":
            define_funs.append(_sexp_to_str(form))
        elif head == "inv-constraint" and len(form) == 5:
            inv_constraint = (str(form[1]), str(form[2]), str(form[3]), str(form[4]))

    if inv_name is None or not inv_params or inv_constraint is None:
        return None
    if any(sort not in ("Int", "Bool") for _, sort in inv_params):
        return None

    _, pre_fn, trans_fn, post_fn = inv_constraint
    var_names = tuple(v for v, _ in inv_params)
    var_sorts = tuple(s for _, s in inv_params)

    # Build clean SMT-LIB2 script so Z3 parses Pre, Trans, Post natively with 100% fidelity!
    decls = []
    for v, s in inv_params:
        decls.append(f"(declare-const {v} {s})")
        decls.append(f"(declare-const {v}! {s})")
    args_unprimed = " ".join(var_names)
    args_primed = " ".join(f"{v}!" for v in var_names)
    smt_lines = (
        decls
        + define_funs
        + [
            f"(assert ({pre_fn} {args_unprimed}))",
            f"(assert ({trans_fn} {args_unprimed} {args_primed}))",
            f"(assert ({post_fn} {args_unprimed}))",
        ]
    )
    smt_str = "\n".join(smt_lines)
    try:
        parsed = z3.parse_smt2_string(smt_str)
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
        path=str(path),
        inv_name=inv_name,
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


def verify_invariant_z3(
    task: SyGuSInvTask,
    inv: z3.BoolRef,
    *,
    timeout_ms: int = 1000,
) -> Tuple[str, Optional[Dict[str, Any]], float]:
    """Verify (Pre => I), (I & ~Post => False), (I & Trans => I') via Z3.

    Returns: (status, counterexample, elapsed_ms)
      status in {"VALID", "CE_POS", "CE_NEG", "CE_IND", "UNKNOWN"}
    """
    t0 = time.perf_counter()
    subs = list(zip(task.z3_vars, task.z3_primed))
    inv_primed = z3.substitute(inv, subs)

    # 1. Pre => I  (check Pre & ~I)
    s1 = z3.Solver()
    s1.set("timeout", timeout_ms)
    s1.add(task.pre, z3.Not(inv))
    r1 = s1.check()
    if r1 == z3.sat:
        m = s1.model()
        ce = _model_to_state(m, task.z3_vars, task.var_sorts)
        return "CE_POS", ce, (time.perf_counter() - t0) * 1e3
    if r1 == z3.unknown:
        return "UNKNOWN", None, (time.perf_counter() - t0) * 1e3

    # 2. I & ~Post => False  (check I & ~Post)
    s2 = z3.Solver()
    s2.set("timeout", timeout_ms)
    s2.add(inv, z3.Not(task.post))
    r2 = s2.check()
    if r2 == z3.sat:
        m = s2.model()
        ce = _model_to_state(m, task.z3_vars, task.var_sorts)
        return "CE_NEG", ce, (time.perf_counter() - t0) * 1e3
    if r2 == z3.unknown:
        return "UNKNOWN", None, (time.perf_counter() - t0) * 1e3

    # 3. I & Trans => I'  (check I & Trans & ~I')
    s3 = z3.Solver()
    s3.set("timeout", timeout_ms)
    s3.add(inv, task.trans, z3.Not(inv_primed))
    r3 = s3.check()
    if r3 == z3.sat:
        m = s3.model()
        ce_pre = _model_to_state(m, task.z3_vars, task.var_sorts)
        ce_post = _model_to_state(m, task.z3_primed, task.var_sorts, rename_to=task.var_names)
        return "CE_IND", {"pre": ce_pre, "post": ce_post}, (time.perf_counter() - t0) * 1e3
    if r3 == z3.unknown:
        return "UNKNOWN", None, (time.perf_counter() - t0) * 1e3

    return "VALID", None, (time.perf_counter() - t0) * 1e3


def _model_to_state(
    m: z3.ModelRef,
    zvars: Sequence[z3.ExprRef],
    sorts: Sequence[str],
    rename_to: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for idx, (zv, st) in enumerate(zip(zvars, sorts)):
        val = m.evaluate(zv, model_completion=True)
        name = rename_to[idx] if rename_to is not None else zv.decl().name()
        if st == "Int":
            out[name] = val.as_long() if z3.is_int_value(val) else 0
        else:
            out[name] = z3.is_true(val)
    return out


if __name__ == "__main__":
    # Smoke-test parsing ALL 858 files + triviality rate on 90 stratified tasks!
    parsed_by_track: Dict[str, List[SyGuSInvTask]] = defaultdict(list)
    failed = Counter()
    for track in ("From2018", "XC", "Lustre"):
        for f in sorted((INV_DIR / track).rglob("*.sl")):
            t = parse_sygus_inv_file(f, track)
            if t is None:
                failed[track] += 1
            else:
                parsed_by_track[track].append(t)
    for track in ("From2018", "XC", "Lustre"):
        tasks = parsed_by_track[track]
        print(f"Track {track:10s}: parsed={len(tasks)}, failed={failed[track]}")

    # Check triviality & Z3 verification latency across 30 tasks per track (90 total!)
    print("\n=== TRIVIALITY & Z3 LATENCY PROBE (30 per track = 90 tasks) ===")
    for track in ("From2018", "XC", "Lustre"):
        tasks = parsed_by_track[track][:30]
        triv_post = triv_true = triv_pre = 0
        lat_ms = []
        atom_counts = []
        for t in tasks:
            atom_counts.append(len(t.raw_atoms))
            st_p, _, ms_p = verify_invariant_z3(t, t.post, timeout_ms=1000)
            lat_ms.append(ms_p)
            if st_p == "VALID":
                triv_post += 1
            else:
                st_t, _, ms_t = verify_invariant_z3(t, z3.BoolVal(True), timeout_ms=1000)
                lat_ms.append(ms_t)
                if st_t == "VALID":
                    triv_true += 1
                else:
                    st_r, _, ms_r = verify_invariant_z3(t, t.pre, timeout_ms=1000)
                    lat_ms.append(ms_r)
                    if st_r == "VALID":
                        triv_pre += 1
        lat_ms.sort()
        n_triv = triv_post + triv_true + triv_pre
        print(
            f"  {track:10s}: trivial={n_triv}/30 (post={triv_post}, true={triv_true}, pre={triv_pre}) | "
            f"Z3 latency med={lat_ms[len(lat_ms)//2]:.2f}ms p90={lat_ms[int(len(lat_ms)*0.9)]:.2f}ms max={lat_ms[-1]:.1f}ms | "
            f"raw_atoms med={sorted(atom_counts)[len(atom_counts)//2]}"
        )
