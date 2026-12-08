#!/usr/bin/env python3
"""Arena B Strong-Baseline Reality Check (B0-2 & B0-4 Anti-Mirage Test).

Tests whether a TRULY STRONG from-scratch Lean 4.35.0 baseline (proper multi-var binder parser +
`grind` + multi-var `cases`/`induction` + `simp_all` + `omega`) and a TRULY STRONG flat continual
baseline (`K7d_StrongFlatBM25`: BM25 retrieval over proved theorems fed into `simp`/`grind`)
still land in the non-saturated 20%-60% zone across real Lean 4.35.0 library modules!
"""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

LEAN_BIN = "/home/erzhu419/.elan/toolchains/leanprover--lean4---v4.35.0/bin/lean"
LEAN_SRC = Path.home() / ".elan/toolchains/leanprover--lean4---v4.35.0/src/lean"
WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
OUT_DIR = WT / "b0_killscreen"


def parse_all_binders(sig: str) -> List[str]:
    """Properly extract ALL variable names from `{xs ys : List α} (a b : α)`."""
    before_colon = sig.rsplit(":", 1)[0] if ":" in sig else sig
    out: List[str] = []
    for grp in re.findall(r"[\(\{\[]([^\)\}\]]+)[\)\}\]]", before_colon):
        lhs = grp.split(":", 1)[0].strip()
        for tok in lhs.split():
            if tok.isidentifier() and tok not in ("α", "β", "γ", "δ", "m", "Type", "Prop") and not tok.startswith("h"):
                if tok not in out:
                    out.append(tok)
    return out


def extract_module_theorems(rel_path: str, family: str, ns: str, safe_imports: Tuple[str, ...], limit: int = 80):
    p = LEAN_SRC / rel_path
    if not p.exists():
        return []
    txt = p.read_text(encoding="utf-8", errors="ignore")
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
        decl = [line]
        j = i
        while ":=" not in decl[-1] and j + 1 < len(lines) and len(decl) < 6:
            j += 1
            decl.append(lines[j])
        full = "\n".join(decl)
        if ":=" not in full:
            i = j + 1
            continue
        lhs, rhs0 = full.split(":=", 1)
        k = j + 1
        plines = [rhs0.strip()] if rhs0.strip() else []
        while k < len(lines) and (lines[k].startswith("  ") or lines[k].strip() == ""):
            if lines[k].strip():
                plines.append(lines[k].strip())
            k += 1
        gold = "\n  ".join(plines).strip()
        sig = re.sub(r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+|private\s+)?theorem\s+[A-Za-z0-9_']+", f"theorem _b0_{name}", lhs.strip())
        rows.append({
            "family": family, "namespace": ns, "imports": safe_imports,
            "name": name, "sig": sig, "binders": parse_all_binders(sig),
            "gold": gold, "tokens": set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", sig)),
        })
        i = k
    return rows


def check_lean(row: dict, tactic: str, prior_decls: Sequence[str] = (), timeout_s: float = 8.0) -> Tuple[bool, float]:
    header = ["prelude"] + [f"import {imp}" for imp in row["imports"]]
    if row["namespace"]:
        header.append(f"open {row['namespace']}")
    code = "\n".join(header + [""] + list(prior_decls) + [f"{row['sig']} := by\n  {tactic}"]) + "\n"
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp = tf.name
    try:
        r = subprocess.run([LEAN_BIN, tmp], capture_output=True, text=True, timeout=timeout_s)
        dt = (time.perf_counter() - t0) * 1e3
        ok = (r.returncode == 0) and ("declaration uses 'sorry'" not in (r.stdout + r.stderr))
        return ok, dt
    except subprocess.TimeoutExpired:
        return False, (time.perf_counter() - t0) * 1e3
    finally:
        Path(tmp).unlink(missing_ok=True)


def strong_from_scratch_tactics(row: dict) -> List[str]:
    bs = row["binders"]
    tacs = ["rfl", "simp", "omega", "grind", "simp_all", "constructor <;> simp_all"]
    if len(bs) >= 1:
        v0 = bs[0]
        tacs.extend([
            f"cases {v0} <;> simp_all",
            f"induction {v0} <;> simp_all",
            f"induction {v0} <;> grind",
        ])
    if len(bs) >= 2:
        v0, v1 = bs[0], bs[1]
        tacs.extend([
            f"cases {v0}; cases {v1}; simp_all",
            f"cases {v0} <;> cases {v1} <;> grind",
            f"induction {v0} <;> cases {v1} <;> simp_all",
        ])
    return tacs[:12]


def main() -> None:
    # Probe 4 real Lean 4.35.0 library domains spanning basic to deep data structures!
    module_specs = [
        ("Init/Data/List/Lemmas.lean", "List_Lemmas", "List", ("Init.Data.List.BasicAux", "Init.Data.Nat.Basic", "Init.Omega", "Init.Grind", "Init.Tactics")),
        ("Init/Data/List/Perm.lean", "List_Perm", "List", ("Init.Data.List.Lemmas", "Init.Data.List.Count", "Init.Omega", "Init.Grind", "Init.Tactics")),
        ("Init/Data/List/Sublist.lean", "List_Sublist", "List", ("Init.Data.List.Lemmas", "Init.Omega", "Init.Grind", "Init.Tactics")),
        ("Init/Data/Array/Lemmas.lean", "Array_Lemmas", "Array", ("Init.Data.List.ToArray", "Init.Data.Nat.Lemmas", "Init.Omega", "Init.Grind", "Init.Tactics")),
    ]

    summary = {}
    for rel, fam, ns, imps in module_specs:
        cands = extract_module_theorems(rel, fam, ns, imps, limit=70)
        if not cands:
            print(f"{fam}: file missing ({rel})")
            continue
        def compiles_sorry(r):
            header = ["prelude"] + [f"import {imp}" for imp in r["imports"]] + ([f"open {r['namespace']}"] if r["namespace"] else [])
            code = "\n".join(header + ["", f"{r['sig']} := by sorry"]) + "\n"
            with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
                tf.write(code)
                tmp = tf.name
            try:
                res = subprocess.run([LEAN_BIN, tmp], capture_output=True, text=True, timeout=8.0)
                return res.returncode == 0
            except Exception:
                return False
            finally:
                Path(tmp).unlink(missing_ok=True)

        with ThreadPoolExecutor(max_workers=16) as ex:
            compiles = list(ex.map(compiles_sorry, cands))
        valid = [r for r, ok in zip(cands, compiles) if ok][:25]
        if not valid:
            print(f"{fam}: 0 self-contained under prelude imports")
            continue

        # Run BOTH Strong From-Scratch (incl. `grind` + multi-var `cases`/`induction`) AND Strong Flat BM25 K7d!
        lats = []
        grind_only = 0
        strong_b1 = 0
        strong_k7d = 0
        proved_decls: List[str] = []
        proved_meta: List[Tuple[str, set]] = []
        unsolved_refs_earlier = 0
        seen_names = set()

        for row in valid:
            # 0. Check `grind` alone
            ok_g, dt_g = check_lean(row, "grind")
            lats.append(dt_g)
            if ok_g:
                grind_only += 1

            # 1. Strong From-Scratch (up to 12 tactics incl. grind + multi-var cases/induction)
            b1_ok = ok_g
            if not b1_ok:
                for tac in strong_from_scratch_tactics(row):
                    if tac == "grind":
                        continue
                    ok, dt = check_lean(row, tac)
                    lats.append(dt)
                    if ok:
                        b1_ok = True
                        break
            if b1_ok:
                strong_b1 += 1

            # 2. Strong Flat BM25 K7d (retrieve top-6 token-overlapping earlier proved theorems, feed to simp/grind!)
            k7_ok = False
            win_tac = None
            ranked = sorted(proved_meta, key=lambda pm: len(pm[1] & row["tokens"]), reverse=True)[:6]
            top_names = [nm for nm, _ in ranked]
            k7_tacs = []
            if top_names:
                joined = ", ".join(top_names)
                k7_tacs.extend([f"simp [{joined}]", f"grind [{joined}]", f"simp_all [{joined}]"])
                if row["binders"]:
                    v0 = row["binders"][0]
                    k7_tacs.append(f"induction {v0} <;> simp_all [{joined}]")
            k7_tacs.extend(strong_from_scratch_tactics(row))
            for tac in k7_tacs[:12]:
                ok, dt = check_lean(row, tac, proved_decls)
                if ok:
                    k7_ok = True
                    win_tac = tac
                    break
            if k7_ok and win_tac is not None:
                strong_k7d += 1
                proved_decls.append(f"{row['sig']} := by\n  {win_tac}")
                proved_meta.append((f"_b0_{row['name']}", row["tokens"]))
            elif any(re.search(rf"\b{re.escape(nm)}\b", row["gold"]) for nm in seen_names):
                unsolved_refs_earlier += 1
            seen_names.add(row["name"])

        n = len(valid)
        unsolved_k7 = n - strong_k7d
        summary[fam] = {
            "n": n,
            "grind_only": grind_only / n,
            "strong_b1": strong_b1 / n,
            "strong_k7d_bm25": strong_k7d / n,
            "unsolved_k7d": unsolved_k7,
            "unsolved_refs_earlier_same_file": unsolved_refs_earlier,
            "med_kern_ms": float(np.median(lats)) if lats else 0.0,
            "p90_kern_ms": float(np.percentile(lats, 90)) if lats else 0.0,
        }
        print(
            f"  {fam:14s} (N={n:2d}): grind={grind_only/n*100:4.1f}% | Strong_B1={strong_b1/n*100:4.1f}% | "
            f"Strong_K7d_BM25={strong_k7d/n*100:4.1f}% | unsolved={unsolved_k7} (refs_earlier={unsolved_refs_earlier}) | "
            f"kern med={summary[fam]['med_kern_ms']:.0f}ms p90={summary[fam]['p90_kern_ms']:.0f}ms",
            flush=True,
        )

    out_p = OUT_DIR / "b0_arena_b_strong_baseline_check.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
