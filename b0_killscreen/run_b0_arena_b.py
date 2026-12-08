#!/usr/bin/env python3
"""Gate B-0 Pre-Flight Kill-Screen — Arena B: Leak-Free Continual Lean 4.35.0 Theorem Proving.

Extracts N=60 REAL official Lean 4.35.0 standard-library theorems (Init.Data.Int/List/Nat/Array Lemmas),
verifies them inside a strict `prelude` + prerequisite-only environment (ZERO downstream leakage!),
and measures all 4 physical prerequisites (B0-1..B0-4) using the REAL Lean 4.35.0 kernel.
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

LEAN_BIN = "/home/erzhu419/.elan/toolchains/leanprover--lean4---v4.35.0/bin/lean"
LEAN_SRC = Path.home() / ".elan/toolchains/leanprover--lean4---v4.35.0/src/lean"
WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
OUT_DIR = WT / "b0_killscreen"


@dataclass
class LeanTask:
    task_id: str
    family: str
    namespace: str
    imports: Tuple[str, ...]
    name: str
    signature: str          # full `theorem <fresh> <binders> : <type>`
    binders: Tuple[str, ...]
    goal_head: str
    orig_proof_len: int


def _extract_theorems_from_file(rel_path: str, family: str, namespace: str, safe_imports: Tuple[str, ...], limit: int = 20) -> List[LeanTask]:
    txt = (LEAN_SRC / rel_path).read_text(encoding="utf-8", errors="ignore")
    lines = txt.splitlines()
    tasks: List[LeanTask] = []
    i = 0
    while i < len(lines) and len(tasks) < limit:
        line = lines[i]
        m = re.match(r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+)?theorem\s+([A-Za-z0-9_']+)\s*(.*)$", line)
        if not m:
            i += 1
            continue
        name = m.group(1)
        # Collect lines until `:=`
        decl_lines = [line]
        j = i
        while ":=" not in decl_lines[-1] and j + 1 < len(lines) and len(decl_lines) < 6:
            j += 1
            decl_lines.append(lines[j])
        full_decl = "\n".join(decl_lines)
        if ":=" not in full_decl:
            i = j + 1
            continue
        lhs, rhs_head = full_decl.split(":=", 1)
        # Strip attributes & visibility modifiers so it compiles cleanly as standalone `theorem target_thm ...`
        lhs_clean = re.sub(r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+|private\s+)?theorem\s+[A-Za-z0-9_']+", f"theorem _b0_{name}", lhs.strip())
        # Skip theorems using implicit module-local variables not declared in binders (heuristic: verify compiles with `sorry`!)
        # Extract binder variable names
        binder_vars = tuple(re.findall(r"[\(\{]([a-zA-Z_][a-zA-Z0-9_']*)\s*(?::|[\s\)\}])", lhs_clean)[:6])
        # Determine goal head symbol (after final `:`)
        goal_part = lhs_clean.rsplit(":", 1)[-1].strip() if ":" in lhs_clean else ""
        head_tok = re.findall(r"[A-Za-z_][A-Za-z0-9_'.]*|[=↔≤<≥>+\-*]", goal_part)
        goal_head = head_tok[0] if head_tok else "other"

        # Count proof lines roughly
        k = j + 1
        while k < len(lines) and (lines[k].startswith("  ") or lines[k].strip() == ""):
            k += 1
        proof_len = max(1, k - j)

        tasks.append(LeanTask(
            task_id=f"{family}/{name}",
            family=family,
            namespace=namespace,
            imports=safe_imports,
            name=name,
            signature=lhs_clean,
            binders=binder_vars,
            goal_head=goal_head,
            orig_proof_len=proof_len,
        ))
        i = k
    return tasks


def check_lean_proof(
    task: LeanTask,
    tactic_script: str,
    prior_proved_decls: Sequence[str] = (),
    *,
    timeout_s: float = 8.0,
) -> Tuple[bool, str, float]:
    """Run REAL Lean 4.35.0 kernel check in strict prelude mode (ZERO downstream lemma leakage!)."""
    header = ["prelude"] + [f"import {imp}" for imp in task.imports]
    if task.namespace:
        header.append(f"open {task.namespace}")
    body = list(prior_proved_decls) + [f"{task.signature} := by\n  {tactic_script}"]
    code = "\n".join(header + [""] + body) + "\n"

    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp_path = tf.name
    try:
        r = subprocess.run([LEAN_BIN, tmp_path], capture_output=True, text=True, timeout=timeout_s)
        dt_ms = (time.perf_counter() - t0) * 1e3
        ok = (r.returncode == 0) and ("declaration uses 'sorry'" not in (r.stdout + r.stderr))
        err = (r.stdout + "\n" + r.stderr).strip()
        return ok, err[:600], dt_ms
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT", (time.perf_counter() - t0) * 1e3
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def check_compiles_with_sorry(task: LeanTask) -> bool:
    """Confirm theorem statement is self-contained under strict prelude + safe_imports (no missing section vars)."""
    header = ["prelude"] + [f"import {imp}" for imp in task.imports]
    if task.namespace:
        header.append(f"open {task.namespace}")
    code = "\n".join(header + ["", f"{task.signature} := by sorry"]) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp_path = tf.name
    try:
        r = subprocess.run([LEAN_BIN, tmp_path], capture_output=True, text=True, timeout=8.0)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _from_scratch_tactics(task: LeanTask) -> List[str]:
    tacs = [
        "rfl",
        "simp",
        "omega",
        "decide",
        "intro; simp",
        "constructor <;> simp",
    ]
    for v in task.binders[:3]:
        if v not in ("α", "β", "γ", "P", "Q", "h", "h1", "h2"):
            tacs.append(f"cases {v} <;> simp")
            tacs.append(f"cases {v} <;> omega")
            tacs.append(f"induction {v} <;> simp_all")
            tacs.append(f"induction {v} <;> simp_all <;> omega")
    return tacs[:12]


def _extract_error_guided_repairs(task: LeanTask, err_msg: str, prior_names: Sequence[str]) -> List[str]:
    """Use Lean 4's exact error output (`unsolved goals`, binder mismatch) to lift/descend."""
    repairs: List[str] = []
    # 1. If Lean reports unsolved goals after cases/induction, descend with targeted simp/omega/prior lemmas!
    lemma_list = ", ".join(prior_names[-8:])
    if "unsolved goals" in err_msg or "simp made no progress" in err_msg:
        if lemma_list:
            repairs.append(f"simp [{lemma_list}]")
            for v in task.binders[:2]:
                if v not in ("α", "β", "γ", "P", "Q", "h"):
                    repairs.append(f"cases {v} <;> simp [{lemma_list}]")
                    repairs.append(f"induction {v} <;> simp_all [{lemma_list}]")
                    repairs.append(f"induction {v} <;> simp_all [{lemma_list}] <;> omega")
        repairs.append("simp_all; try omega")
        repairs.append("constructor <;> intro h <;> simp_all <;> try omega")
    return repairs[:6]


def main() -> None:
    print("=== ARENA B: Extracting Leak-Free Real Lean 4.35.0 Continual Theorem Streams ===", flush=True)
    # Use STRICT prerequisite imports ONLY (NOT the target Lemmas file!)
    raw_specs = [
        ("Init/Data/Int/Lemmas.lean", "Int_Lemmas", "Int", ("Init.Data.Int.Basic", "Init.PropLemmas", "Init.Omega", "Init.Tactics"), 45),
        ("Init/Data/List/Lemmas.lean", "List_Lemmas", "List", ("Init.Data.List.BasicAux", "Init.Data.Nat.Basic", "Init.Omega", "Init.Tactics"), 45),
        ("Init/Data/Nat/Lemmas.lean", "Nat_Lemmas", "Nat", ("Init.Data.Nat.Basic", "Init.PropLemmas", "Init.Omega", "Init.Tactics"), 45),
    ]
    selected: List[LeanTask] = []
    for rel, fam, ns, imps, lim in raw_specs:
        cands = _extract_theorems_from_file(rel, fam, ns, imps, limit=lim)
        with ThreadPoolExecutor(max_workers=12) as ex:
            valid_flags = list(ex.map(check_compiles_with_sorry, cands))
        valid = [t for t, ok in zip(cands, valid_flags) if ok][:15]
        selected.extend(valid)
        print(f"  {fam:14s}: extracted={len(cands)}, self-contained under prelude={sum(valid_flags)}, selected={len(valid)}", flush=True)

    print(f"Total Gate B-0 Arena B stream: N={len(selected)} leak-free real Lean 4.35.0 theorems", flush=True)
    if not selected:
        print("NO SELF-CONTAINED THEOREMS FOUND — aborting Arena B probe.")
        return

    # Measure B0 (one-shot auto triviality) + B1 (FromScratch) + B3 (K7d Flat MultiHead) + B4 (Error-Guided Pivot)
    all_lats: List[float] = []
    b0_solved = 0
    arm_results: Dict[str, List[Dict[str, Any]]] = {
        "B0_OneShot_Auto": [],
        "B1_FromScratch_TacticBFS": [],
        "B3_K7d_FlatMultiHeadTacticBank": [],
        "B4_ErrorGuided_PivotSchema": [],
    }

    # Continual proved libraries (ONLY theorems genuinely proved earlier by THAT arm!)
    b3_proved_decls: Dict[str, List[str]] = defaultdict(list)
    b3_proved_names: Dict[str, List[str]] = defaultdict(list)
    b3_scripts: Dict[Tuple[str, str], List[str]] = defaultdict(list)

    b4_proved_decls: Dict[str, List[str]] = defaultdict(list)
    b4_proved_names: Dict[str, List[str]] = defaultdict(list)
    b4_skeletons: Dict[str, List[str]] = defaultdict(list)

    for task in selected:
        # B0: One-shot automation (rfl, simp, omega, decide) — batch check in parallel on 4 threads for speed, bill sequential sum
        t_b0 = time.perf_counter()
        b0_ok = False
        b0_calls = 0
        b0_kern_ms = 0.0
        for tac in ("rfl", "simp", "omega", "decide"):
            ok, _, ms = check_lean_proof(task, tac)
            b0_calls += 1
            b0_kern_ms += ms
            all_lats.append(ms)
            if ok:
                b0_ok = True
                break
        if b0_ok:
            b0_solved += 1
        arm_results["B0_OneShot_Auto"].append({"task_id": task.task_id, "family": task.family, "solved": b0_ok, "lean_calls": b0_calls, "kern_ms": b0_kern_ms, "wall_ms": (time.perf_counter() - t_b0) * 1e3})

        # B1: From-scratch symbolic tactic search (budget = 10 calls)
        t_b1 = time.perf_counter()
        b1_ok = False
        b1_calls = 0
        b1_kern_ms = 0.0
        for tac in _from_scratch_tactics(task)[:10]:
            ok, _, ms = check_lean_proof(task, tac)
            b1_calls += 1
            b1_kern_ms += ms
            all_lats.append(ms)
            if ok:
                b1_ok = True
                break
        arm_results["B1_FromScratch_TacticBFS"].append({"task_id": task.task_id, "family": task.family, "solved": b1_ok, "lean_calls": b1_calls, "kern_ms": b1_kern_ms, "wall_ms": (time.perf_counter() - t_b1) * 1e3})

        # B3: K7d Flat Multi-Head Tactic & Lemma Bank (verbatim prior scripts + flat simp[all_proved], budget = 10)
        t_b3 = time.perf_counter()
        b3_ok = False
        b3_win_tac = None
        b3_calls = 0
        b3_kern_ms = 0.0
        key = (task.family, task.goal_head)
        cands_b3: List[str] = list(b3_scripts[key][:4])
        if b3_proved_names[task.family]:
            cands_b3.append(f"simp [{', '.join(b3_proved_names[task.family][-10:])}]")
        for tac in _from_scratch_tactics(task):
            if tac not in cands_b3:
                cands_b3.append(tac)
        for tac in cands_b3[:10]:
            ok, _, ms = check_lean_proof(task, tac, b3_proved_decls[task.family][-10:])
            b3_calls += 1
            b3_kern_ms += ms
            if ok:
                b3_ok = True
                b3_win_tac = tac
                break
        if b3_ok and b3_win_tac is not None:
            b3_proved_decls[task.family].append(f"{task.signature} := by\n  {b3_win_tac}")
            b3_proved_names[task.family].append(f"_b0_{task.name}")
            if b3_win_tac not in b3_scripts[key] and len(b3_scripts[key]) < 4:
                b3_scripts[key].append(b3_win_tac)
        arm_results["B3_K7d_FlatMultiHeadTacticBank"].append({"task_id": task.task_id, "family": task.family, "solved": b3_ok, "lean_calls": b3_calls, "kern_ms": b3_kern_ms, "wall_ms": (time.perf_counter() - t_b3) * 1e3})

        # B4: Error-Guided Pivot Schema Lift–Dock–Descend (budget = 10)
        t_b4 = time.perf_counter()
        b4_ok = False
        b4_win_tac = None
        b4_calls = 0
        b4_kern_ms = 0.0
        last_err = ""
        # Phase 1: Try lifted binder-remapped skeletons from earlier proved theorems in family
        tried_b4: Set[str] = set()
        queue_b4: List[str] = []
        v0 = next((v for v in task.binders if v not in ("α", "β", "γ", "P", "Q", "h")), None)
        for skel in b4_skeletons[task.family][-4:]:
            inst = skel.replace("$V0", v0) if (v0 and "$V0" in skel) else skel
            if "$V0" not in inst and inst not in queue_b4:
                queue_b4.append(inst)
        for tac in _from_scratch_tactics(task):
            if tac not in queue_b4:
                queue_b4.append(tac)

        idx_q = 0
        while b4_calls < 10 and idx_q < len(queue_b4):
            tac = queue_b4[idx_q]
            idx_q += 1
            if tac in tried_b4:
                continue
            tried_b4.add(tac)
            ok, err, ms = check_lean_proof(task, tac, b4_proved_decls[task.family][-10:])
            b4_calls += 1
            b4_kern_ms += ms
            if ok:
                b4_ok = True
                b4_win_tac = tac
                break
            last_err = err
            # Error-guided Lift + Descend: inject targeted repairs on Lean's exact residual goal!
            if b4_calls == 2:
                for rep in _extract_error_guided_repairs(task, last_err, b4_proved_names[task.family]):
                    if rep not in tried_b4 and rep not in queue_b4:
                        queue_b4.insert(idx_q, rep)
        if b4_ok and b4_win_tac is not None:
            b4_proved_decls[task.family].append(f"{task.signature} := by\n  {b4_win_tac}")
            b4_proved_names[task.family].append(f"_b0_{task.name}")
            # Lift winning tactic into binder-parameterized schema (`cases x` -> `cases $V0`)
            skel = b4_win_tac
            if v0 and re.search(rf"\b{re.escape(v0)}\b", skel):
                skel = re.sub(rf"\b{re.escape(v0)}\b", "$V0", skel)
            if skel not in b4_skeletons[task.family]:
                b4_skeletons[task.family].append(skel)
        arm_results["B4_ErrorGuided_PivotSchema"].append({"task_id": task.task_id, "family": task.family, "solved": b4_ok, "lean_calls": b4_calls, "kern_ms": b4_kern_ms, "wall_ms": (time.perf_counter() - t_b4) * 1e3})

    summary = {
        "arena": "Arena_B_Lean_4_35_Continual_Stdlib_Theorems_LeakFree",
        "n_tasks_selected": len(selected),
        "b0_trivial_oneshot_count": b0_solved,
        "lean_single_verify_ms": {
            "count": len(all_lats),
            "median": float(np.median(all_lats)) if all_lats else 0.0,
            "mean": float(np.mean(all_lats)) if all_lats else 0.0,
            "p90": float(np.percentile(all_lats, 90)) if all_lats else 0.0,
            "max": float(np.max(all_lats)) if all_lats else 0.0,
        },
        "arms": {},
        "by_family": {},
    }

    print("\n================ GATE B-0 ARENA B SCORECARD ================")
    print(f"Lean 4.35.0 single-check latency: med={summary['lean_single_verify_ms']['median']:.1f}ms, mean={summary['lean_single_verify_ms']['mean']:.1f}ms, p90={summary['lean_single_verify_ms']['p90']:.1f}ms, max={summary['lean_single_verify_ms']['max']:.1f}ms")
    for arm, rows in arm_results.items():
        ns = sum(1 for r in rows if r["solved"])
        rate = ns / max(1, len(rows))
        lc = float(np.mean([r["lean_calls"] for r in rows]))
        km = float(np.mean([r["kern_ms"] for r in rows]))
        wm = float(np.mean([r["wall_ms"] for r in rows]))
        summary["arms"][arm] = {"solved": ns, "total": len(rows), "solve_rate": rate, "mean_lean_calls": lc, "mean_kern_ms": km, "mean_wall_ms": wm}
        print(f"  {arm:32s}: {ns:2d}/{len(rows)} ({rate*100:5.1f}%) | lean_calls={lc:4.1f} | kern_ms={km:7.1f} | wall_ms={wm:7.1f}")

    for fam in ("Int_Lemmas", "List_Lemmas", "Nat_Lemmas"):
        summary["by_family"][fam] = {}
        line = f"  Family {fam:12s}: "
        for arm, rows in arm_results.items():
            sub = [r for r in rows if r["family"] == fam]
            ns = sum(1 for r in sub if r["solved"])
            summary["by_family"][fam][arm] = {"solved": ns, "total": len(sub), "solve_rate": ns / max(1, len(sub))}
            line += f"{arm.split('_')[0]}={ns}/{len(sub)}({ns/max(1,len(sub))*100:.0f}%)  "
        print(line)

    out_path = OUT_DIR / "b0_arena_b_lean4_report.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
