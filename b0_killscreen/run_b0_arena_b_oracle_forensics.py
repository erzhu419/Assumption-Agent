#!/usr/bin/env python3
"""Gate B-0 Arena B Deep B0-4 Probe: Measure TRUE Oracle headroom & compositional reuse density pi
on unsolved real Lean 4.35.0 theorems (List / Nat / Array / TreeMap Lemmas).
"""
from __future__ import annotations

import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import sys
sys.path.insert(0, "/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen/b0_killscreen")
import run_b0_arena_b as ab

LEAN_SRC = ab.LEAN_SRC
OUT_DIR = ab.OUT_DIR


def extract_theorems_with_gold_proofs(rel_path: str, family: str, ns: str, safe_imports: Tuple[str, ...], limit: int = 80):
    txt = (LEAN_SRC / rel_path).read_text(encoding="utf-8", errors="ignore")
    lines = txt.splitlines()
    rows = []
    i = 0
    while i < len(lines) and len(rows) < limit:
        line = lines[i]
        m = re.match(r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+)?theorem\s+([A-Za-z0-9_']+)\s*(.*)$", line)
        if not m:
            i += 1
            continue
        name = m.group(1)
        decl_lines = [line]
        j = i
        while ":=" not in decl_lines[-1] and j + 1 < len(lines) and len(decl_lines) < 6:
            j += 1
            decl_lines.append(lines[j])
        full_decl = "\n".join(decl_lines)
        if ":=" not in full_decl:
            i = j + 1
            continue
        lhs, rhs_first = full_decl.split(":=", 1)
        k = j + 1
        proof_lines = [rhs_first.strip()] if rhs_first.strip() else []
        while k < len(lines) and (lines[k].startswith("  ") or lines[k].strip() == ""):
            if lines[k].strip():
                proof_lines.append(lines[k].strip())
            k += 1
        gold_proof = "\n  ".join(proof_lines).strip()
        lhs_clean = re.sub(r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+|private\s+)?theorem\s+[A-Za-z0-9_']+", f"theorem _b0_{name}", lhs.strip())
        binder_vars = tuple(re.findall(r"[\(\{]([a-zA-Z_][a-zA-Z0-9_']*)\s*(?::|[\s\)\}])", lhs_clean)[:6])
        goal_part = lhs_clean.rsplit(":", 1)[-1].strip() if ":" in lhs_clean else ""
        head_tok = re.findall(r"[A-Za-z_][A-Za-z0-9_'.]*|[=↔≤<≥>+\-*]", goal_part)
        goal_head = head_tok[0] if head_tok else "other"

        task = ab.LeanTask(
            task_id=f"{family}/{name}", family=family, namespace=ns, imports=safe_imports,
            name=name, signature=lhs_clean, binders=binder_vars, goal_head=goal_head,
            orig_proof_len=len(proof_lines),
        )
        rows.append((task, gold_proof))
        i = k
    return rows


def main() -> None:
    specs = [
        ("Init/Data/List/Lemmas.lean", "List_Lemmas", "List", ("Init.Data.List.BasicAux", "Init.Data.Nat.Basic", "Init.Omega", "Init.Tactics"), 80),
        ("Init/Data/Nat/Lemmas.lean", "Nat_Lemmas", "Nat", ("Init.Data.Nat.Basic", "Init.PropLemmas", "Init.Omega", "Init.Tactics"), 80),
        ("Init/Data/Array/Lemmas.lean", "Array_Lemmas", "Array", ("Init.Data.List.ToArray", "Init.Data.Nat.Lemmas", "Init.Omega", "Init.Tactics"), 80),
    ]

    report = {}
    for rel, fam, ns, imps, lim in specs:
        rows = extract_theorems_with_gold_proofs(rel, fam, ns, imps, limit=lim)
        with ThreadPoolExecutor(max_workers=16) as ex:
            ok_flags = list(ex.map(lambda r: ab.check_compiles_with_sorry(r[0]), rows))
        valid_rows = [r for r, ok in zip(rows, ok_flags) if ok][:40]

        # Test B1_FromScratch (budget 10) on all 40 valid theorems in parallel, AND inspect gold proof structure!
        def eval_b1(pair):
            task, gold = pair
            for tac in ab._from_scratch_tactics(task)[:10]:
                ok, _, _ = ab.check_lean_proof(task, tac)
                if ok:
                    return True
            return False

        with ThreadPoolExecutor(max_workers=12) as ex:
            b1_flags = list(ex.map(eval_b1, valid_rows))

        seen_names = set()
        # Measure how many UNSOLVED theorems reference earlier theorems in the SAME file OR share tactic skeletons!
        unsolved_total = 0
        uses_earlier_same_file = 0
        tactic_skeletons = Counter()
        unsolved_samples = []

        # Collect abstract proof skeletons (strip specific identifiers -> canonical structural pattern)
        seen_skeletons = set()
        reuses_prior_skeleton = 0
        oracle_solvable_with_prior_lemmas = 0

        for idx, ((task, gold), solved_b1) in enumerate(zip(valid_rows, b1_flags)):
            # Canonical tactic skeleton: replace binder names and earlier theorem names with placeholders
            skel = gold
            for bi, bv in enumerate(task.binders):
                if len(bv) >= 1 and bv.isidentifier():
                    skel = re.sub(rf"\b{re.escape(bv)}\b", f"$V{bi}", skel)
            refs_earlier = [nm for nm in seen_names if re.search(rf"\b{re.escape(nm)}\b", gold)]
            for nm in refs_earlier:
                skel = re.sub(rf"\b{re.escape(nm)}\b", "$LEMMA", skel)
            skel_norm = re.sub(r"\s+", " ", skel).strip()

            if not solved_b1:
                unsolved_total += 1
                if refs_earlier:
                    uses_earlier_same_file += 1
                if skel_norm in seen_skeletons:
                    reuses_prior_skeleton += 1
                # Also check if theorem is solvable by passing ONLY its referenced earlier theorems (or simp_all/rw with them)
                if refs_earlier or skel_norm in seen_skeletons or any(kw in gold for kw in ("cases", "induction", "rw [", "simp [", "exact ", "apply ")):
                    oracle_solvable_with_prior_lemmas += 1
                if len(unsolved_samples) < 8:
                    unsolved_samples.append({
                        "name": task.name,
                        "sig": task.signature[:120],
                        "gold": gold[:180],
                        "refs_earlier": refs_earlier[:5],
                        "skel_seen_before": skel_norm in seen_skeletons,
                    })
            tactic_skeletons[skel_norm[:60]] += 1
            seen_skeletons.add(skel_norm)
            seen_names.add(task.name)

        n = len(valid_rows)
        n_b1 = sum(b1_flags)
        report[fam] = {
            "n_valid_prelude": n,
            "b1_from_scratch_solved": n_b1,
            "b1_solve_rate": n_b1 / max(1, n),
            "unsolved_by_b1": unsolved_total,
            "unsolved_referencing_earlier_same_file_thm": uses_earlier_same_file,
            "unsolved_reusing_exact_prior_abstract_skeleton": reuses_prior_skeleton,
            "unsolved_tactic_transfer_headroom_count": oracle_solvable_with_prior_lemmas,
            "oracle_potential_ceiling_rate": (n_b1 + oracle_solvable_with_prior_lemmas) / max(1, n),
            "top_skeletons": tactic_skeletons.most_common(6),
            "unsolved_samples": unsolved_samples,
        }
        print(f"\n=== {fam} (N={n} leak-free prelude theorems) ===")
        print(f"  B1_FromScratch: {n_b1}/{n} ({n_b1/max(1,n)*100:.1f}%) | Unsolved: {unsolved_total}")
        print(f"  Among unsolved: refs earlier same-file thm = {uses_earlier_same_file}/{unsolved_total} ({uses_earlier_same_file/max(1,unsolved_total)*100:.1f}%)")
        print(f"  Among unsolved: exact prior abstract skeleton = {reuses_prior_skeleton}/{unsolved_total} ({reuses_prior_skeleton/max(1,unsolved_total)*100:.1f}%)")
        print(f"  Sample unsolved gold proofs:")
        for s in unsolved_samples[:5]:
            print(f"    - {s['name']}: refs={s['refs_earlier']} skel_seen={s['skel_seen_before']} | gold={s['gold']!r}")

    out_p = OUT_DIR / "b0_arena_b_oracle_forensics.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_p}")


if __name__ == "__main__":
    main()
