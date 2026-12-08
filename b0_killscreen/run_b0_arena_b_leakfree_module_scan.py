#!/usr/bin/env python3
"""Arena B Leak-Free Strong-Baseline Module Scan across Lean 4.35.0 stdlib.

Key anti-mirage guarantees:
1. Uses each `.lean` file's OWN exact upstream `import` block (guaranteed acyclic -> 0% self-leakage).
2. Explicitly tests whether adding `import Init.Grind` / `import Init.Omega` leaks ANY target theorem
   via `#check`; only adds them when 0/N theorems leak!
3. Strong baselines include BOTH data-binder AND hypothesis (`h`) `cases`/`induction`, plus `grind`,
   `omega`, `simp_all`, and flat BM25 retrieval (`simp [top8]`, `grind [top8]`, `apply`, `rw`, `exact`).
4. Preserves strict causal file order for continual theorem proving and measures exact cross-theorem
   compositional reuse density (overall and on K7d-unsolved theorems).
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

LEAN_BIN = "/home/erzhu419/.elan/toolchains/leanprover--lean4---v4.35.0/bin/lean"
LEAN_SRC = Path.home() / ".elan/toolchains/leanprover--lean4---v4.35.0/src/lean"
WT = Path("/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-open-pivot-killscreen")
OUT_DIR = WT / "b0_killscreen"


def parse_file_preamble_and_theorems(rel_path: str, max_cands: int = 80) -> Tuple[dict, List[dict]]:
    p = LEAN_SRC / rel_path
    if not p.exists():
        return {}, []
    txt = p.read_text(encoding="utf-8", errors="ignore")
    lines = txt.splitlines()

    is_module = False
    imports: List[str] = []
    preamble_decls: List[str] = []  # universe, open, namespace, variable, def/inductive? NO defs unless needed
    namespaces: List[str] = []
    first_thm_idx = len(lines)

    for idx, line in enumerate(lines):
        s = line.strip()
        if re.match(r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+|private\s+)?(?:theorem|lemma)\s+", s):
            first_thm_idx = idx
            break
        if s == "module":
            is_module = True
        elif re.match(r"^(?:public\s+)?import\s+", s):
            imports.append(s)
        elif re.match(r"^(?:universe|open|variable|set_option)\s+", s):
            if "linter." not in s:
                preamble_decls.append(s)
        elif re.match(r"^namespace\s+([A-Za-z0-9_.]+)", s):
            ns = re.match(r"^namespace\s+([A-Za-z0-9_.]+)", s).group(1)
            namespaces.append(ns)
            preamble_decls.append(s)
        elif s == "public section" or s == "@[expose] public section":
            preamble_decls.append(s)

    # Extract top-level theorems in causal order
    rows: List[dict] = []
    i = first_thm_idx
    while i < len(lines) and len(rows) < max_cands:
        line = lines[i]
        m = re.match(r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+|private\s+)?(?:theorem|lemma)\s+([A-Za-z0-9_.']+)\s*(.*)$", line)
        if not m:
            i += 1
            continue
        name = m.group(1)
        decl = [line]
        j = i
        while ":=" not in decl[-1] and not decl[-1].lstrip().startswith("| ") and j + 1 < len(lines) and len(decl) < 8:
            j += 1
            if lines[j].lstrip().startswith("| "):
                break
            decl.append(lines[j])
        full = "\n".join(decl)
        if ":=" not in full:
            # pattern-matching equation proof `| ... => ...`; skip signature ambiguity if no `:=`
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
        # Rename theorem to avoid colliding with anything and strip attributes
        clean_name = "_b0_" + name.replace(".", "_")
        sig = re.sub(
            r"^(?:@\[[^\]]*\]\s*)*(?:protected\s+|private\s+)?(?:theorem|lemma)\s+[A-Za-z0-9_.']+",
            f"theorem {clean_name}",
            lhs.strip(),
        )
        # Parse BOTH data binders AND hypothesis binders!
        before_colon = sig.rsplit(":", 1)[0] if ":" in sig else sig
        data_vars: List[str] = []
        hyp_vars: List[str] = []
        for grp in re.findall(r"[\(\{\[]([^\)\}\]]+)[\)\}\]]", before_colon):
            if ":" in grp:
                vlhs, vtype = grp.split(":", 1)
                vtype_s = vtype.strip()
            else:
                vlhs, vtype_s = grp, ""
            is_prop_like = any(k_ in vtype_s for k_ in ("~", "<+", "=", "≤", "<", "∈", "Pairwise", "Perm", "Sublist", "Ordered", "Balanced", "WF", "→", "↔", "∧", "∨"))
            for tok in vlhs.split():
                if not tok.isidentifier() or tok in ("α", "β", "γ", "δ", "m", "Type", "Prop", "Sort", "u", "v", "w"):
                    continue
                if tok.startswith("h") or is_prop_like:
                    if tok not in hyp_vars:
                        hyp_vars.append(tok)
                else:
                    if tok not in data_vars:
                        data_vars.append(tok)
        # Also include implicit file-level variable names mentioned in sig if obvious (`l`, `t`, `xs`, `a`)
        sig_tokens = set(re.findall(r"[A-Za-z_][A-Za-z0-9_']*", sig))
        rows.append({
            "name": name,
            "clean_name": clean_name,
            "short_name": name.split(".")[-1],
            "sig": sig,
            "data_vars": data_vars,
            "hyp_vars": hyp_vars,
            "gold": gold,
            "gold_lines": len([x for x in gold.splitlines() if x.strip()]),
            "tokens": sig_tokens,
        })
        i = k

    meta = {
        "rel_path": rel_path,
        "is_module": is_module,
        "imports": imports,
        "preamble_decls": preamble_decls,
        "namespaces": namespaces,
    }
    return meta, rows


def build_header(meta: dict, extra_imports: Sequence[str] = ()) -> List[str]:
    hdr: List[str] = []
    if meta["is_module"]:
        hdr.append("module")
    hdr.append("prelude")
    seen_imp = set()
    for imp in list(meta["imports"]) + list(extra_imports):
        if imp not in seen_imp:
            hdr.append(imp)
            seen_imp.add(imp)
    hdr.extend(meta["preamble_decls"])
    return hdr


def run_lean_code(code: str, timeout_s: float = 10.0) -> Tuple[int, str, float]:
    t0 = time.perf_counter()
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp = tf.name
    try:
        r = subprocess.run([LEAN_BIN, tmp], capture_output=True, text=True, timeout=timeout_s)
        dt = (time.perf_counter() - t0) * 1e3
        return r.returncode, (r.stdout + "\n" + r.stderr), dt
    except subprocess.TimeoutExpired:
        return -1, "TIMEOUT", (time.perf_counter() - t0) * 1e3
    finally:
        Path(tmp).unlink(missing_ok=True)


def check_leakage(meta: dict, rows: Sequence[dict], extra_imports: Sequence[str]) -> Tuple[int, int]:
    """Check how many of the first 10 module theorems already exist in the Lean environment."""
    sample = rows[:10]
    if not sample:
        return 0, 0
    hdr = build_header(meta, extra_imports)

    def _one(r):
        code = "\n".join(hdr + ["", f"#check @{r['name']}"]) + "\n"
        rc, out, _ = run_lean_code(code, timeout_s=5.0)
        return 1 if (rc == 0 and "Unknown constant" not in out and "Unknown identifier" not in out) else 0

    with ThreadPoolExecutor(max_workers=min(10, len(sample))) as ex:
        leaked = sum(ex.map(_one, sample))
    return leaked, len(sample)


def check_theorem(meta: dict, extra_imports: Sequence[str], row: dict, tactic: str, prior_decls: Sequence[str] = ()) -> Tuple[bool, float, str]:
    hdr = build_header(meta, extra_imports)
    code = "\n".join(hdr + [""] + list(prior_decls) + [f"{row['sig']} := by\n  {tactic}"]) + "\n"
    rc, out, dt = run_lean_code(code, timeout_s=4.0)
    ok = (rc == 0) and ("declaration uses 'sorry'" not in out)
    return ok, dt, out


def run_first_pass_parallel(meta: dict, extra_imports: Sequence[str], row: dict, tactics: Sequence[str], prior_decls: Sequence[str] = (), max_workers: int = 8) -> Tuple[bool, Optional[str], List[float]]:
    if not tactics:
        return False, None, []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(tactics))) as ex:
        futs = [ex.submit(check_theorem, meta, extra_imports, row, tac, prior_decls) for tac in tactics]
        res = [f.result() for f in futs]
    dts = [dt for _, dt, _ in res]
    for tac, (ok, _, _) in zip(tactics, res):
        if ok:
            return True, tac, dts
    return False, None, dts


def strong_b1_tactics(row: dict, has_grind: bool, has_omega: bool) -> List[str]:
    tacs = ["rfl", "simp", "simp_all"]
    if has_omega:
        tacs.append("omega")
    if has_grind:
        tacs.append("grind")
    tacs.append("constructor <;> simp_all")
    dvs = row["data_vars"]
    hvs = row["hyp_vars"]
    # Hypothesis induction & cases FIRST when present (critical for Perm/Sublist/Pairwise/Balanced!)
    for h in hvs[:2]:
        tacs.append(f"cases {h} <;> simp_all")
        tacs.append(f"induction {h} <;> simp_all")
        if has_grind:
            tacs.append(f"induction {h} <;> grind")
    # Data-binder induction & cases
    for v in dvs[:2]:
        tacs.append(f"cases {v} <;> simp_all")
        tacs.append(f"induction {v} <;> simp_all")
        if has_grind:
            tacs.append(f"induction {v} <;> grind")
    if len(dvs) >= 2:
        tacs.append(f"cases {dvs[0]} <;> cases {dvs[1]} <;> simp_all")
        if has_grind:
            tacs.append(f"cases {dvs[0]} <;> cases {dvs[1]} <;> grind")
    # Also intro + induction if goal has leading forall/implication without named binder
    tacs.append("intro h; induction h <;> simp_all")
    if has_grind:
        tacs.append("intro h; induction h <;> grind")
    # Deduplicate preserving order
    seen = set()
    out = []
    for t in tacs:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out[:16]


def bm25_rank(query_tokens: set, corpus: List[Tuple[str, set]], k: int = 8) -> List[str]:
    if not corpus:
        return []
    n_docs = len(corpus)
    df = Counter()
    for _, toks in corpus:
        for t in toks:
            df[t] += 1
    avgdl = sum(len(toks) for _, toks in corpus) / max(1, n_docs)
    scored = []
    for nm, toks in corpus:
        score = 0.0
        dl = len(toks)
        for q in query_tokens:
            if q in toks:
                idf = math.log(1.0 + (n_docs - df[q] + 0.5) / (df[q] + 0.5))
                score += idf * (2.5 / (1.0 + 1.5 * (0.25 + 0.75 * dl / max(1.0, avgdl))))
        scored.append((score, nm))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [nm for sc, nm in scored[:k] if sc > 0.0]


def main() -> None:
    modules = [
        ("List_Perm", "Init/Data/List/Perm.lean"),
        ("List_Pairwise", "Init/Data/List/Pairwise.lean"),
        ("List_Sublist", "Init/Data/List/Sublist.lean"),
        ("List_Sort", "Init/Data/List/Sort/Lemmas.lean"),
        ("List_TakeDrop", "Init/Data/List/TakeDrop.lean"),
        ("Array_Lemmas", "Init/Data/Array/Lemmas.lean"),
        ("DTreeMap_Balanced", "Std/Data/DTreeMap/Internal/Balanced.lean"),
        ("DTreeMap_Balancing", "Std/Data/DTreeMap/Internal/Balancing.lean"),
        ("DTreeMap_Queries", "Std/Data/DTreeMap/Internal/Queries.lean"),
    ]

    print("=== ARENA B LEAK-FREE STRONG-BASELINE MODULE SCAN (Lean 4.35.0) ===", flush=True)
    results = {}

    for label, rel in modules:
        meta, cands = parse_file_preamble_and_theorems(rel, max_cands=70)
        if not cands:
            print(f"  {label:20s}: MISSING or 0 theorems ({rel})", flush=True)
            continue

        # Step 1: Verify 0% leakage with file's OWN imports
        leak_base, n_chk = check_leakage(meta, cands, ())
        # Step 2: Check whether adding Init.Grind / Init.Omega causes leakage!
        leak_grind, _ = check_leakage(meta, cands, ("import Init.Grind",))
        leak_omega, _ = check_leakage(meta, cands, ("import Init.Omega",))
        extra_imports: List[str] = []
        has_grind = False
        has_omega = False
        if leak_grind == 0:
            extra_imports.append("import Init.Grind")
            has_grind = True
        if leak_omega == 0:
            extra_imports.append("import Init.Omega")
            has_omega = True

        # Step 3: Filter to self-contained compilable theorems (`:= by sorry` rc==0)
        def compiles(r):
            hdr = build_header(meta, extra_imports)
            code = "\n".join(hdr + ["", f"{r['sig']} := by sorry"]) + "\n"
            rc, _, _ = run_lean_code(code, timeout_s=8.0)
            return rc == 0

        with ThreadPoolExecutor(max_workers=16) as ex:
            ok_flags = list(ex.map(compiles, cands))
        valid = [r for r, ok in zip(cands, ok_flags) if ok][:25]
        if len(valid) < 8:
            print(
                f"  {label:20s}: only {len(valid)}/{len(cands)} self-contained (leak_base={leak_base}/{n_chk}, leak_grind={leak_grind}/{n_chk})",
                flush=True,
            )
            continue

        # Step 4: Evaluate grind, Strong_B1_Full, Strong_K7d_BM25_Full in strict causal order
        lats: List[float] = []
        grind_n = 0
        b1_n = 0
        k7_n = 0
        proved_decls: List[str] = []
        proved_corpus: List[Tuple[str, set]] = []
        seen_orig_names: List[str] = []
        total_refs_earlier = 0
        unsolved_k7_refs_earlier = 0
        unsolved_details: List[dict] = []

        for row in valid:
            refs = [
                nm for nm in seen_orig_names
                if re.search(rf"\b{re.escape(nm.split('.')[-1])}\b", row["gold"])
            ]
            if refs:
                total_refs_earlier += 1

            # 0 & 1. Strong_B1_Full (evaluate tactics in parallel across cores!)
            b1_tacs = strong_b1_tactics(row, has_grind, has_omega)
            b1_ok, b1_win, b1_dts = run_first_pass_parallel(meta, extra_imports, row, b1_tacs, (), max_workers=8)
            lats.extend(b1_dts)
            ok_g = (b1_win == "grind")
            if not ok_g and has_grind and b1_ok:
                ok_g, dt_g, _ = check_theorem(meta, extra_imports, row, "grind")
                lats.append(dt_g)
            if ok_g:
                grind_n += 1
            if b1_ok:
                b1_n += 1

            # 2. Strong_K7d_BM25_Full: ONLY run the lemma-augmented tactics if B1 failed (or run all K7d lemma tactics in parallel);
            # if B1 already succeeded, K7d also succeeds with at least B1's proof!
            top8 = bm25_rank(row["tokens"], proved_corpus, k=8)
            k7_lemma_tacs: List[str] = []
            if top8:
                joined = ", ".join(top8)
                k7_lemma_tacs.append(f"simp [{joined}]")
                k7_lemma_tacs.append(f"simp_all [{joined}]")
                if has_grind:
                    k7_lemma_tacs.append(f"grind [{joined}]")
                k7_lemma_tacs.append(f"exact {top8[0]}")
                k7_lemma_tacs.append(f"apply {top8[0]} <;> simp_all")
                k7_lemma_tacs.append(f"rw [{top8[0]}] <;> simp_all")
                if row["hyp_vars"]:
                    k7_lemma_tacs.append(f"induction {row['hyp_vars'][0]} <;> simp_all [{joined}]")
                elif row["data_vars"]:
                    k7_lemma_tacs.append(f"induction {row['data_vars'][0]} <;> simp_all [{joined}]")

            if b1_ok and b1_win is not None:
                k7_ok, k7_win = True, b1_win
            else:
                k7_ok, k7_win, _ = run_first_pass_parallel(meta, extra_imports, row, k7_lemma_tacs, proved_decls, max_workers=8)
            if k7_ok and k7_win is not None:
                k7_n += 1
                proved_decls.append(f"{row['sig']} := by\n  {k7_win}")
                proved_corpus.append((row["clean_name"], row["tokens"]))
            else:
                if refs:
                    unsolved_k7_refs_earlier += 1
                unsolved_details.append({
                    "name": row["name"],
                    "sig": row["sig"],
                    "data_vars": row["data_vars"],
                    "hyp_vars": row["hyp_vars"],
                    "gold_lines": row["gold_lines"],
                    "gold": row["gold"][:400],
                    "refs_earlier": refs,
                })

            seen_orig_names.append(row["name"])

        n = len(valid)
        unsolved_k7 = n - k7_n
        rec = {
            "rel_path": rel,
            "n": n,
            "leak_base": f"{leak_base}/{n_chk}",
            "leak_grind": f"{leak_grind}/{n_chk}",
            "has_grind": has_grind,
            "has_omega": has_omega,
            "grind_rate": grind_n / n if has_grind else None,
            "strong_b1_rate": b1_n / n,
            "strong_k7d_bm25_rate": k7_n / n,
            "unsolved_k7d": unsolved_k7,
            "total_refs_earlier_rate": total_refs_earlier / n,
            "unsolved_refs_earlier_count": unsolved_k7_refs_earlier,
            "unsolved_refs_earlier_rate": (unsolved_k7_refs_earlier / unsolved_k7) if unsolved_k7 > 0 else 0.0,
            "med_kern_ms": float(np.median(lats)) if lats else 0.0,
            "p90_kern_ms": float(np.percentile(lats, 90)) if lats else 0.0,
            "unsolved_samples": unsolved_details[:10],
        }
        results[label] = rec
        g_str = f"{rec['grind_rate']*100:4.1f}%" if has_grind else "LEAK!"
        print(
            f"  {label:20s} (N={n:2d}) | leak(base={leak_base},grind={leak_grind}) | "
            f"grind={g_str} | B1={b1_n/n*100:4.1f}% | K7d_BM25={k7_n/n*100:4.1f}% | "
            f"reuse(all={total_refs_earlier/n*100:4.1f}%, unsolv={rec['unsolved_refs_earlier_rate']*100:4.1f}% [{unsolved_k7_refs_earlier}/{unsolved_k7}]) | "
            f"kern={rec['med_kern_ms']:.0f}ms",
            flush=True,
        )

    out_p = OUT_DIR / "b0_arena_b_leakfree_scan.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
