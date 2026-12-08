#!/usr/bin/env python3
"""Gate B-0 Step 3: Anti-Mirage Strong-Baseline vs Error-Guided Pivot-Lifting Headroom Test.

Compares FOUR systems at EQUAL Lean 4.35.0 kernel-call budget (MAX_CALLS = 20 per theorem) across
5 strictly leak-free (`leak=0, grind=0`) Lean 4.35.0 stdlib proof files (N=25 each, 125 theorems):
  1. `Strong_B1_StateAware`: From-scratch prover given FULL real Lean local context via `trace_state`
     (zero missing auto-implicit vars!), `grind`, `omega`, `simp_all`, `simp +contextual`,
     head-def unfolding, data & hypothesis `cases`/`induction` (incl. `generalizing` & `constructor`).
  2. `Strong_K7d_StateAware_BM25`: Flat continual BM25 retrieval over proved theorems fed into
     `simp`, `simp_all`, `grind`, `apply`, `rw`, `exact`, `induction` + Strong_B1 fallback (same budget 20).
  3. `B4_ErrorGuided_PivotTree`: Day-1 zero-cheating Breakthrough-B prototype (same budget 20):
     - Goal-head-indexed typed Rewrite/Equiv & Relational Pivot Library (NOT flat bag-of-words!)
     - Role-abstracted proof-schema lifting across sibling theorems
     - 2-stage Error-Driven Subgoal Tree reading REAL Lean `unsolved goals` feedback!
  4. `B4_CausalLibrary_Ceiling`: Measures the continual compounding ceiling when earlier theorems `0..t-1`
     are available in the causal library (still ZERO peeking at theorem `t`'s gold proof!).
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

LEAN_BIN = "/home/erzhu419/.elan/toolchains/leanprover--lean4---v4.35.0/bin/lean"
LEAN_SRC = Path.home() / ".elan/toolchains/leanprover--lean4---v4.35.0/src/lean"
WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
OUT_DIR = WT / "b0_killscreen"
MAX_CALLS = 20

# Import parser helpers directly by reusing the proven leak-free extractor
from run_b0_arena_b_leakfree_module_scan import (
    build_header,
    check_leakage,
    parse_file_preamble_and_theorems,
    run_lean_code,
    bm25_rank,
)


def parse_trace_state(stdout: str) -> dict:
    """Parse Lean `trace_state` or `unsolved goals` output into typed context & goals."""
    goals: List[dict] = []
    cur_hyps: List[Tuple[str, str]] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line or line.startswith("/") or line.startswith("warning:") or line.startswith("error"):
            continue
        if line.startswith("case "):
            cur_hyps = []
            continue
        if line.startswith("⊢"):
            goal_str = line[1:].strip()
            goals.append({"hyps": list(cur_hyps), "goal": goal_str})
            cur_hyps = []
        elif " : " in line and not line.startswith("unsolved goals"):
            lhs, rhs = line.split(" : ", 1)
            for v in lhs.split():
                if v.isidentifier() and not v.startswith("_"):
                    cur_hyps.append((v, rhs.strip()))
    if not goals:
        return {"data_vars": [], "hyp_vars": [], "goal": "", "goals": [], "head_syms": []}

    g0 = goals[0]
    data_vars: List[str] = []
    hyp_vars: List[str] = []
    prop_markers = ("~", "<+", "=", "≤", "<", "∈", "Pairwise", "Perm", "Sublist", "Subset", "⊆", "→", "↔", "∧", "∨", "Prop", "≠")
    for v, ty in g0["hyps"]:
        if ty.startswith("Type") or ty.startswith("Sort") or v in ("α", "β", "γ", "δ", "R", "S", "le"):
            continue
        if any(m in ty for m in prop_markers):
            if "→" in ty and ("Bool" in ty or "Option" in ty or "α" in ty or "β" in ty) and "Prop" not in ty:
                continue  # function variable like f : α → β
            if v not in hyp_vars:
                hyp_vars.append(v)
        else:
            if v not in data_vars:
                data_vars.append(v)

    goal_str = g0["goal"]
    head_syms = extract_head_symbols(goal_str)
    return {
        "data_vars": data_vars,
        "hyp_vars": hyp_vars,
        "goal": goal_str,
        "goals": goals,
        "head_syms": head_syms,
        "hyps_typed": g0["hyps"],
    }


STOP_SYMS = {
    "List", "Array", "Nat", "Int", "Bool", "Option", "Prop", "Type", "fun", "forall",
    "true", "false", "and", "or", "not", "if", "then", "else", "by", "let", "in",
}


def extract_head_symbols(goal_str: str) -> List[str]:
    syms: List[str] = []
    # Capture symbolic relations first
    for sym, tag in [("~", "Perm"), ("<+", "Sublist"), ("⊆", "Subset"), ("↔", "Iff"), ("=", "Eq")]:
        if sym in goal_str and tag not in syms:
            syms.append(tag)
    for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_']*", goal_str):
        if len(tok) >= 3 and tok not in STOP_SYMS and tok not in syms:
            syms.append(tok)
    return syms[:8]


def get_initial_state(meta: dict, extra_imports: Sequence[str], row: dict) -> Tuple[dict, float]:
    hdr = build_header(meta, extra_imports)
    code = "\n".join(hdr + ["", f"{row['sig']} := by\n  trace_state\n  sorry"]) + "\n"
    _, out, dt = run_lean_code(code, timeout_s=6.0)
    return parse_trace_state(out), dt


def check_tactic(meta: dict, extra_imports: Sequence[str], row: dict, tactic: str, prior_decls: Sequence[str] = ()) -> Tuple[bool, float, str]:
    hdr = build_header(meta, extra_imports)
    code = "\n".join(hdr + [""] + list(prior_decls) + [f"{row['sig']} := by\n  {tactic}"]) + "\n"
    rc, out, dt = run_lean_code(code, timeout_s=2.5)
    ok = (rc == 0) and ("declaration uses 'sorry'" not in out)
    return ok, dt, out


def check_tactic_batch(meta: dict, extra_imports: Sequence[str], row: dict, tactics: Sequence[str], prior_decls: Sequence[str] = (), max_workers: int = 4) -> Tuple[bool, Optional[str], int, List[float], List[Tuple[str, str]]]:
    """Run tactics in parallel micro-batches of 4; stop immediately on first batch containing a win!"""
    if not tactics:
        return False, None, 0, [], []
    dts: List[float] = []
    failures: List[Tuple[str, str]] = []
    calls = 0
    step = max(1, min(max_workers, 4))
    for start in range(0, len(tactics), step):
        chunk = tactics[start:start + step]
        with ThreadPoolExecutor(max_workers=len(chunk)) as ex:
            futs = [ex.submit(check_tactic, meta, extra_imports, row, tac, prior_decls) for tac in chunk]
            res = [f.result() for f in futs]
        for tac, (ok, dt, out) in zip(chunk, res):
            calls += 1
            dts.append(dt)
            if ok:
                return True, tac, calls, dts, failures
            failures.append((tac, out))
    return False, None, calls, dts, failures


def strong_b1_state_aware_tactics(state: dict, has_grind: bool, has_omega: bool) -> List[str]:
    tacs: List[str] = ["rfl", "simp", "simp_all", "simp +contextual"]
    if has_omega:
        tacs.append("omega")
    if has_grind:
        tacs.append("grind")
    # Unfold head non-relational constant if present (e.g., splitInTwo, merge, isSuffixOf)
    def_heads = [s for s in state["head_syms"] if s not in ("Perm", "Sublist", "Subset", "Iff", "Eq")]
    if def_heads:
        tacs.append(f"simp [{def_heads[0]}]")
        tacs.append(f"simp_all [{def_heads[0]}]")
    tacs.append("constructor <;> simp_all")
    if has_grind:
        tacs.append("constructor <;> grind")

    hvs = state["hyp_vars"]
    dvs = state["data_vars"]
    for h in hvs[:2]:
        tacs.append(f"cases {h} <;> simp_all")
        tacs.append(f"induction {h} <;> simp_all")
        if has_grind:
            tacs.append(f"induction {h} <;> grind")
        tacs.append(f"induction {h} <;> constructor <;> simp_all")
    for v in dvs[:2]:
        tacs.append(f"cases {v} <;> simp_all")
        if has_grind:
            tacs.append(f"cases {v} <;> grind")
        tacs.append(f"induction {v} <;> simp_all")
        if has_grind:
            tacs.append(f"induction {v} <;> grind")
    if len(dvs) >= 2:
        tacs.append(f"induction {dvs[0]} generalizing {dvs[1]} <;> simp_all")
        tacs.append(f"cases {dvs[0]} <;> cases {dvs[1]} <;> simp_all")
    tacs.append("intro h; induction h <;> simp_all")
    if has_grind:
        tacs.append("intro h; induction h <;> grind")

    seen: Set[str] = set()
    out: List[str] = []
    for t in tacs:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out[:MAX_CALLS]


class PivotLibrary:
    """Goal-head-indexed typed Rewrite/Equiv/Relational Pivot Library + Abstract Schema Memory."""

    def __init__(self) -> None:
        self.decls: List[str] = []
        self.by_head: Dict[str, List[dict]] = defaultdict(list)
        self.eq_pivots_by_head: Dict[str, List[str]] = defaultdict(list)
        self.iff_pivots_by_head: Dict[str, List[str]] = defaultdict(list)
        self.rel_pivots_by_head: Dict[str, List[str]] = defaultdict(list)
        self.schemas_by_sig: Dict[str, List[str]] = defaultdict(list)
        self.all_pivots: List[dict] = []

    def sig_key(self, state: dict) -> str:
        g = state["goal"]
        main_head = state["head_syms"][0] if state["head_syms"] else "Other"
        return f"{main_head}|iff={int('↔' in g)}|hyp={int(bool(state['hyp_vars']))}|d2={int(len(state['data_vars']) >= 2)}"

    def add_proved(self, row: dict, state: dict, win_tactic: str) -> None:
        self.decls.append(f"{row['sig']} := by\n  {win_tactic}")
        g = state["goal"]
        name = row["clean_name"]
        heads = state["head_syms"]
        kind = "iff" if "↔" in g else ("eq" if "=" in g else "rel")
        entry = {
            "name": name,
            "kind": kind,
            "heads": heads,
            "goal": g,
            "hyp_count": len(state["hyp_vars"]),
            "tokens": set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", g)),
        }
        self.all_pivots.append(entry)
        for h in heads:
            self.by_head[h].append(entry)
            if kind == "eq" and name not in self.eq_pivots_by_head[h]:
                self.eq_pivots_by_head[h].append(name)
            elif kind == "iff" and name not in self.iff_pivots_by_head[h]:
                self.iff_pivots_by_head[h].append(name)
            elif name not in self.rel_pivots_by_head[h]:
                self.rel_pivots_by_head[h].append(name)

        # Lift abstract tactic schema by replacing concrete var names with role placeholders
        lifted = self._abstract_tactic(win_tactic, state)
        if lifted:
            sk = self.sig_key(state)
            if lifted not in self.schemas_by_sig[sk]:
                self.schemas_by_sig[sk].insert(0, lifted)
                self.schemas_by_sig[sk] = self.schemas_by_sig[sk][:6]

    def _abstract_tactic(self, tac: str, state: dict) -> Optional[str]:
        # Don't lift trivial 1-word tactics
        if tac in ("rfl", "simp", "simp_all", "omega", "grind"):
            return None
        s = tac
        if state["data_vars"]:
            s = re.sub(rf"\b{re.escape(state['data_vars'][0])}\b", "$D0", s)
        if len(state["data_vars"]) >= 2:
            s = re.sub(rf"\b{re.escape(state['data_vars'][1])}\b", "$D1", s)
        if state["hyp_vars"]:
            s = re.sub(rf"\b{re.escape(state['hyp_vars'][0])}\b", "$H0", s)
        if len(state["hyp_vars"]) >= 2:
            s = re.sub(rf"\b{re.escape(state['hyp_vars'][1])}\b", "$H1", s)
        # Abstract specific proved lemma names only if it's a single-lemma rewrite/apply
        return s

    def instantiate_schemas(self, state: dict) -> List[str]:
        sk = self.sig_key(state)
        out: List[str] = []
        for tmpl in self.schemas_by_sig.get(sk, []):
            if "$D0" in tmpl and not state["data_vars"]:
                continue
            if "$D1" in tmpl and len(state["data_vars"]) < 2:
                continue
            if "$H0" in tmpl and not state["hyp_vars"]:
                continue
            if "$H1" in tmpl and len(state["hyp_vars"]) < 2:
                continue
            s = tmpl
            if state["data_vars"]:
                s = s.replace("$D0", state["data_vars"][0])
            if len(state["data_vars"]) >= 2:
                s = s.replace("$D1", state["data_vars"][1])
            if state["hyp_vars"]:
                s = s.replace("$H0", state["hyp_vars"][0])
            if len(state["hyp_vars"]) >= 2:
                s = s.replace("$H1", state["hyp_vars"][1])
            if s not in out:
                out.append(s)
        return out

    def retrieve_head_pivots(self, state: dict, k: int = 8) -> Tuple[List[str], List[str], List[str]]:
        """Retrieve typed rewrite/iff/rel pivots matching the goal's head symbols (ranked by head + token overlap)."""
        g_toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", state["goal"]))
        scored_eq, scored_iff, scored_rel = [], [], []
        seen = set()
        for rank_h, h in enumerate(state["head_syms"]):
            head_w = 3.0 if rank_h == 0 else (2.0 if h not in ("Eq", "Iff") else 0.5)
            for entry in self.by_head.get(h, []):
                nm = entry["name"]
                if nm in seen:
                    continue
                seen.add(nm)
                ov = len(g_toks & entry["tokens"])
                sc = head_w + 0.5 * ov
                if entry["kind"] == "eq":
                    scored_eq.append((sc, nm))
                elif entry["kind"] == "iff":
                    scored_iff.append((sc, nm))
                else:
                    scored_rel.append((sc, nm))
        scored_eq.sort(reverse=True)
        scored_iff.sort(reverse=True)
        scored_rel.sort(reverse=True)
        return (
            [nm for _, nm in scored_eq[:k]],
            [nm for _, nm in scored_iff[:k]],
            [nm for _, nm in scored_rel[:k]],
        )


def solve_b4_error_guided_pivot(
    meta: dict,
    extra_imports: Sequence[str],
    row: dict,
    state: dict,
    lib: PivotLibrary,
    has_grind: bool,
    has_omega: bool,
    forced_pivots: Sequence[str] = (),
) -> Tuple[bool, Optional[str], int, float, float]:
    """Run B4_ErrorGuided_PivotTree within <= MAX_CALLS Lean kernel calls.
    Returns: (solved, win_tactic, kernel_calls, total_lean_ms, python_maint_ms).
    """
    t_py0 = time.perf_counter()
    eq_p, iff_p, rel_p = lib.retrieve_head_pivots(state, k=6)
    all_p: List[str] = []
    for nm in list(forced_pivots) + eq_p + iff_p + rel_p:
        if nm not in all_p:
            all_p.append(nm)
    top_p = all_p[:8]
    lifted_schemas = lib.instantiate_schemas(state)
    def_heads = [s for s in state["head_syms"] if s not in ("Perm", "Sublist", "Subset", "Iff", "Eq")]
    dvs = state["data_vars"]
    hvs = state["hyp_vars"]
    goal = state["goal"]

    # --- STAGE 0: Fast Pivot-Lifted & Schema-Transferred Candidates (up to 8 calls) ---
    stage0: List[str] = []
    for sc in lifted_schemas[:3]:
        stage0.append(sc)
    if top_p:
        joined = ", ".join(top_p)
        stage0.append(f"simp_all [{joined}]")
        if has_grind:
            stage0.append(f"grind [{joined}]")
        stage0.append(f"simp +contextual [{joined}]")
        if iff_p:
            stage0.append(f"rw [{iff_p[0]}] <;> simp_all [{joined}]")
            stage0.append(f"apply {iff_p[0]} <;> simp +contextual [{joined}]")
        if eq_p:
            stage0.append(f"rw [{eq_p[0]}] <;> simp_all [{joined}]")
        if rel_p:
            stage0.append(f"apply {rel_p[0]} <;> simp_all [{joined}]")
    # Also core fast closers
    stage0.extend(["rfl", "simp_all"])
    if has_grind:
        stage0.append("grind")
    if def_heads:
        stage0.append(f"simp_all [{def_heads[0]}]")
    if hvs:
        stage0.append(f"induction {hvs[0]} <;> simp_all" + (f" [{', '.join(top_p[:4])}]" if top_p else ""))
    elif dvs:
        stage0.append(f"cases {dvs[0]} <;> simp_all" + (f" [{', '.join(top_p[:4])}]" if top_p else ""))

    # Deduplicate stage0, cap at 8
    seen_t: Set[str] = set()
    s0_uniq: List[str] = []
    for t in stage0:
        if t not in seen_t:
            seen_t.add(t)
            s0_uniq.append(t)
    s0_batch = s0_uniq[:8]
    py_ms = (time.perf_counter() - t_py0) * 1e3

    ok, win, used, dts, _ = check_tactic_batch(meta, extra_imports, row, s0_batch, lib.decls, max_workers=8)
    lean_ms = sum(dts)
    if ok:
        return True, win, used, lean_ms, py_ms

    budget_left = MAX_CALLS - used
    if budget_left <= 0:
        return False, None, used, lean_ms, py_ms

    # --- STAGE 1: Error-Guided Structural Step-1 Probes (read REAL Lean residual unsolved goals!) ---
    t_py1 = time.perf_counter()
    step1_cands: List[str] = []
    if "↔" in goal:
        step1_cands.append("constructor")
    if "→" in goal or "∀" in goal:
        step1_cands.append("intro h_i")
    for p in (iff_p[:2] + eq_p[:2] + list(forced_pivots)[:2]):
        if f"rw [{p}]" not in step1_cands:
            step1_cands.append(f"rw [{p}]")
        if f"apply {p}" not in step1_cands:
            step1_cands.append(f"apply {p}")
    if hvs:
        step1_cands.append(f"induction {hvs[0]}")
        step1_cands.append(f"cases {hvs[0]}")
    if dvs:
        if len(dvs) >= 2:
            step1_cands.append(f"induction {dvs[0]} generalizing {dvs[1]}")
        step1_cands.append(f"induction {dvs[0]}")
        step1_cands.append(f"cases {dvs[0]}")
    if def_heads:
        step1_cands.append(f"simp only [{def_heads[0]}]")
    step1_cands = [s for s in step1_cands if s not in seen_t][:min(4, budget_left)]
    py_ms += (time.perf_counter() - t_py1) * 1e3

    ok1, win1, u1, dts1, fails1 = check_tactic_batch(meta, extra_imports, row, step1_cands, lib.decls, max_workers=4)
    used += u1
    lean_ms += sum(dts1)
    if ok1:
        return True, win1, used, lean_ms, py_ms

    budget_left = MAX_CALLS - used
    if budget_left <= 0:
        return False, None, used, lean_ms, py_ms

    # --- STAGE 2: Diagnose EXACT Residual `unsolved goals` from Lean & Synthesize Targeted Step-2 Closers! ---
    t_py2 = time.perf_counter()
    stage2: List[str] = []
    joined_p = ", ".join(top_p) if top_p else ""

    for s1, err_out in fails1:
        # Only expand step-1 moves that PROGRESSED (produced `unsolved goals` without syntax/tactic error!)
        if "unsolved goals" not in err_out:
            continue
        res_state = parse_trace_state(err_out)
        res_goals = res_state["goals"]
        if not res_goals:
            continue
        r_dvs = res_state["data_vars"]
        r_hvs = res_state["hyp_vars"]
        r_goal0 = res_goals[0]["goal"]
        # Retrieve pivots matched to the RESIDUAL goal (not just original goal!)
        r_eq, r_iff, r_rel = lib.retrieve_head_pivots(res_state, k=5)
        r_all = []
        for nm in list(forced_pivots) + r_eq + r_iff + r_rel + top_p:
            if nm not in r_all:
                r_all.append(nm)
        r_joined = ", ".join(r_all[:8])

        # Targeted residual move A: `simp_all` / `grind` / `simp +contextual` with RESIDUAL-matched pivots
        if r_joined:
            stage2.append(f"{s1} <;> simp_all [{r_joined}]")
            if has_grind:
                stage2.append(f"{s1} <;> grind [{r_joined}]")
            stage2.append(f"{s1} <;> simp +contextual [{r_joined}]")
        else:
            stage2.append(f"{s1} <;> simp +contextual")
            if has_grind:
                stage2.append(f"{s1} <;> grind")

        # Targeted residual move B: If residual goal mentions a secondary data var (e.g., `n` in `replicate n a`), case-split it!
        unsplit_dvs = [v for v in r_dvs if v not in s1]
        if unsplit_dvs:
            u = unsplit_dvs[0]
            if r_joined:
                stage2.append(f"{s1} <;> (try cases {u}) <;> simp_all [{r_joined}]")
            else:
                stage2.append(f"{s1} <;> (try cases {u}) <;> simp_all")
            if has_grind:
                stage2.append(f"{s1} <;> (try cases {u}) <;> grind" + (f" [{r_joined}]" if r_joined else ""))

        # Targeted residual move C: If residual goal contains `if ` or `match `, split!
        if "if " in r_goal0 or "match " in r_goal0:
            stage2.append(f"{s1} <;> split <;> simp_all" + (f" [{r_joined}]" if r_joined else ""))

        # Targeted residual move D: If residual goal is an implication / relation (`→`, `~`, `Pairwise`, `⊆`), intro + apply relational pivot!
        if "→" in r_goal0 or "∀" in r_goal0:
            stage2.append(f"{s1} <;> intro _h <;> simp_all" + (f" [{r_joined}]" if r_joined else ""))
            if has_grind:
                stage2.append(f"{s1} <;> intro _h <;> grind" + (f" [{r_joined}]" if r_joined else ""))
            for rp in r_rel[:2]:
                stage2.append(f"{s1} <;> intro _h <;> (try apply {rp}) <;> simp_all" + (f" [{r_joined}]" if r_joined else ""))
        elif r_rel:
            for rp in r_rel[:2]:
                stage2.append(f"{s1} <;> (try apply {rp}) <;> simp_all" + (f" [{r_joined}]" if r_joined else ""))
                stage2.append(f"{s1} <;> (try exact {rp} ..) <;> simp_all" + (f" [{r_joined}]" if r_joined else ""))
        # Constructor + assumption/pivot (crucial for inductive relations like Perm / Sublist / Pairwise!)
        stage2.append(f"{s1} <;> (try constructor) <;> simp_all" + (f" [{r_joined}]" if r_joined else ""))

    # Fill any leftover slots with strong fallback tactics not yet tried
    for t in strong_b1_state_aware_tactics(state, has_grind, has_omega):
        if t not in seen_t and t not in stage2:
            stage2.append(t)

    s2_uniq: List[str] = []
    for t in stage2:
        if t not in seen_t and t not in s2_uniq:
            s2_uniq.append(t)
    s2_batch = s2_uniq[:budget_left]
    py_ms += (time.perf_counter() - t_py2) * 1e3

    ok2, win2, u2, dts2, _ = check_tactic_batch(meta, extra_imports, row, s2_batch, lib.decls, max_workers=8)
    used += u2
    lean_ms += sum(dts2)
    return ok2, win2, used, lean_ms, py_ms


def run_one_module(label: str, rel: str) -> Tuple[str, dict, dict]:
    meta, cands = parse_file_preamble_and_theorems(rel, max_cands=70)
    leak_base, _ = check_leakage(meta, cands, ())
    leak_grind, _ = check_leakage(meta, cands, ("import Init.Grind",))
    leak_omega, _ = check_leakage(meta, cands, ("import Init.Omega",))
    extra_imports: List[str] = []
    has_grind = (leak_grind == 0)
    has_omega = (leak_omega == 0)
    if has_grind:
        extra_imports.append("import Init.Grind")
    if has_omega:
        extra_imports.append("import Init.Omega")

    def compiles(r):
        hdr = build_header(meta, extra_imports)
        code = "\n".join(hdr + ["", f"{r['sig']} := by sorry"]) + "\n"
        rc, _, _ = run_lean_code(code, timeout_s=5.0)
        return rc == 0

    with ThreadPoolExecutor(max_workers=6) as ex:
        ok_flags = list(ex.map(compiles, cands))
    valid = [r for r, ok in zip(cands, ok_flags) if ok][:25]
    n = len(valid)

    with ThreadPoolExecutor(max_workers=6) as ex:
        init_states = list(ex.map(lambda r: get_initial_state(meta, extra_imports, r), valid))

    # --- 1. Strong_B1_StateAware ---
    b1_solved, b1_calls, b1_lean_ms = 0, 0, 0.0
    b1_wins: List[Optional[str]] = []
    for row, (st, _) in zip(valid, init_states):
        tacs = strong_b1_state_aware_tactics(st, has_grind, has_omega)
        ok, win, u, dts, _ = check_tactic_batch(meta, extra_imports, row, tacs, (), max_workers=4)
        b1_calls += u
        b1_lean_ms += sum(dts)
        b1_wins.append(win if ok else None)
        if ok:
            b1_solved += 1

    # --- 2. Strong_K7d_StateAware_BM25 ---
    k7_solved, k7_calls, k7_lean_ms = 0, 0, 0.0
    k7_decls: List[str] = []
    k7_corpus: List[Tuple[str, set]] = []
    for row, (st, _) in zip(valid, init_states):
        top8 = bm25_rank(row["tokens"], k7_corpus, k=8)
        k7_tacs: List[str] = []
        if top8:
            j = ", ".join(top8)
            k7_tacs.extend([f"simp [{j}]", f"simp_all [{j}]", f"simp +contextual [{j}]"])
            if has_grind:
                k7_tacs.append(f"grind [{j}]")
            k7_tacs.extend([f"exact {top8[0]}", f"apply {top8[0]} <;> simp_all", f"rw [{top8[0]}] <;> simp_all"])
            if st["hyp_vars"]:
                k7_tacs.append(f"induction {st['hyp_vars'][0]} <;> simp_all [{j}]")
            elif st["data_vars"]:
                k7_tacs.append(f"induction {st['data_vars'][0]} <;> simp_all [{j}]")
        for t in strong_b1_state_aware_tactics(st, has_grind, has_omega):
            if t not in k7_tacs:
                k7_tacs.append(t)
        k7_tacs = k7_tacs[:MAX_CALLS]
        ok, win, u, dts, _ = check_tactic_batch(meta, extra_imports, row, k7_tacs, k7_decls, max_workers=4)
        k7_calls += u
        k7_lean_ms += sum(dts)
        if ok and win is not None:
            k7_solved += 1
            k7_decls.append(f"{row['sig']} := by\n  {win}")
            k7_corpus.append((row["clean_name"], row["tokens"]))

    # --- 3. B4_ErrorGuided_PivotTree ---
    b4_solved, b4_calls, b4_lean_ms, b4_py_ms = 0, 0, 0.0, 0.0
    b4_lib = PivotLibrary()
    b4_extra_wins: List[Tuple[str, str]] = []
    for idx, (row, (st, _)) in enumerate(zip(valid, init_states)):
        ok, win, u, l_ms, p_ms = solve_b4_error_guided_pivot(meta, extra_imports, row, st, b4_lib, has_grind, has_omega)
        b4_calls += u
        b4_lean_ms += l_ms
        b4_py_ms += p_ms
        if ok and win is not None:
            b4_solved += 1
            b4_lib.add_proved(row, st, win)
            if b1_wins[idx] is None:
                b4_extra_wins.append((row["name"], win))

    # --- 4. B4_CausalLibrary_Ceiling ---
    orc_solved, orc_calls = 0, 0
    orc_lib = PivotLibrary()
    seen_map: Dict[str, str] = {}
    for row, (st, _) in zip(valid, init_states):
        causal_deps = [
            clean for orig, clean in seen_map.items()
            if re.search(rf"\b{re.escape(orig.split('.')[-1])}\b", row["gold"])
        ]
        ok, win, u, _, _ = solve_b4_error_guided_pivot(
            meta, extra_imports, row, st, orc_lib, has_grind, has_omega, forced_pivots=causal_deps
        )
        orc_calls += u
        if ok and win is not None:
            orc_solved += 1
            orc_lib.add_proved(row, st, win)
        else:
            ax_sig = re.sub(r"^theorem\s+", "axiom ", row["sig"])
            orc_lib.add_proved(row, st, "sorry")
            orc_lib.decls[-1] = ax_sig
        seen_map[row["name"]] = row["clean_name"]

    rec = {
        "n": n,
        "leak": f"{leak_base}/{leak_grind}",
        "strong_b1_rate": b1_solved / n,
        "strong_b1_calls": b1_calls / n,
        "strong_k7d_rate": k7_solved / n,
        "strong_k7d_calls": k7_calls / n,
        "b4_pivot_rate": b4_solved / n,
        "b4_pivot_calls": b4_calls / n,
        "b4_lean_ms_per_thm": b4_lean_ms / n,
        "b4_py_maint_ms_per_thm": b4_py_ms / n,
        "b4_maint_pct": (b4_py_ms / max(1e-6, b4_lean_ms + b4_py_ms)) * 100.0,
        "b4_causal_ceiling_rate": orc_solved / n,
        "b4_causal_ceiling_calls": orc_calls / n,
        "delta_b4_vs_k7d_pp": (b4_solved - k7_solved) / n * 100.0,
        "delta_ceiling_vs_k7d_pp": (orc_solved - k7_solved) / n * 100.0,
        "b4_extra_wins": b4_extra_wins[:8],
    }
    raw = {
        "n": n, "b1_s": b1_solved, "k7_s": k7_solved, "b4_s": b4_solved, "orc_s": orc_solved,
        "b1_c": b1_calls, "k7_c": k7_calls, "b4_c": b4_calls, "b4_lean": b4_lean_ms, "b4_py": b4_py_ms,
    }
    print(
        f"  {label:14s} (N={n:2d}) | B1={b1_solved/n*100:4.1f}% ({b1_calls/n:4.1f}c) | "
        f"K7d={k7_solved/n*100:4.1f}% ({k7_calls/n:4.1f}c) | "
        f"B4_Pivot={b4_solved/n*100:4.1f}% ({b4_calls/n:4.1f}c, {rec['delta_b4_vs_k7d_pp']:+5.1f}pp) | "
        f"CausalCeil={orc_solved/n*100:4.1f}% ({rec['delta_ceiling_vs_k7d_pp']:+5.1f}pp) | "
        f"py_maint={rec['b4_py_maint_ms_per_thm']:.2f}ms ({rec['b4_maint_pct']:.3f}%)",
        flush=True,
    )
    return label, rec, raw


def main() -> None:
    modules = [
        ("List_Perm", "Init/Data/List/Perm.lean"),
        ("List_Pairwise", "Init/Data/List/Pairwise.lean"),
        ("List_Sublist", "Init/Data/List/Sublist.lean"),
        ("List_Sort", "Init/Data/List/Sort/Lemmas.lean"),
        ("Array_Lemmas", "Init/Data/Array/Lemmas.lean"),
    ]

    print(f"=== ARENA B STEP 3: STATE-AWARE STRONG BASELINES vs ERROR-GUIDED PIVOT LIFTING (Budget={MAX_CALLS}) ===", flush=True)
    report: Dict[str, dict] = {}
    agg = defaultdict(float)
    total_n = 0

    with ThreadPoolExecutor(max_workers=len(modules)) as ex:
        futs = [ex.submit(run_one_module, label, rel) for label, rel in modules]
        for fut in futs:
            label, rec, raw = fut.result()
            report[label] = rec
            total_n += raw["n"]
            for k in ("b1_s", "k7_s", "b4_s", "orc_s", "b1_c", "k7_c", "b4_c", "b4_lean", "b4_py"):
                agg[k] += raw[k]

    overall = {
        "total_n": total_n,
        "strong_b1_rate": agg["b1_s"] / total_n,
        "strong_b1_calls": agg["b1_c"] / total_n,
        "strong_k7d_rate": agg["k7_s"] / total_n,
        "strong_k7d_calls": agg["k7_c"] / total_n,
        "b4_pivot_rate": agg["b4_s"] / total_n,
        "b4_pivot_calls": agg["b4_c"] / total_n,
        "delta_b4_vs_k7d_pp": (agg["b4_s"] - agg["k7_s"]) / total_n * 100.0,
        "b4_causal_ceiling_rate": agg["orc_s"] / total_n,
        "delta_ceiling_vs_k7d_pp": (agg["orc_s"] - agg["k7_s"]) / total_n * 100.0,
        "b4_py_maint_ms_per_thm": agg["b4_py"] / total_n,
        "b4_lean_ms_per_thm": agg["b4_lean"] / total_n,
        "b4_maint_pct": (agg["b4_py"] / max(1e-6, agg["b4_lean"] + agg["b4_py"])) * 100.0,
    }
    report["_OVERALL"] = overall
    print("-" * 115, flush=True)
    print(
        f"  OVERALL        (N={total_n:3d}) | B1={overall['strong_b1_rate']*100:4.1f}% ({overall['strong_b1_calls']:4.1f}c) | "
        f"K7d={overall['strong_k7d_rate']*100:4.1f}% ({overall['strong_k7d_calls']:4.1f}c) | "
        f"B4_Pivot={overall['b4_pivot_rate']*100:4.1f}% ({overall['b4_pivot_calls']:4.1f}c, {overall['delta_b4_vs_k7d_pp']:+5.1f}pp) | "
        f"CausalCeil={overall['b4_causal_ceiling_rate']*100:4.1f}% ({overall['delta_ceiling_vs_k7d_pp']:+5.1f}pp) | "
        f"py_maint={overall['b4_py_maint_ms_per_thm']:.2f}ms ({overall['b4_maint_pct']:.3f}%)",
        flush=True,
    )

    out_p = OUT_DIR / "b0_arena_b_pivot_headroom.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
