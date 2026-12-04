# Round 4 Final Independent `read-only` Confirmation Audit (`CAD_RSI`, `batch_004_final_4item_closure`)

You are performing a **clean, independent `read-only` confirmation audit** verifying closure of the final 4 items from `batch_003/02_codex_audit.md` (`P0-4`, `P0-5`, `P0-8`, `P1-2`) on the committed Round 4 `HEAD` without regressing any of the 10 already-resolved items (`P0-1`, `P0-2`, `P0-3`, `P0-6`, `P0-7`, `P0-9`, `P0-10`, `P0-11`, `P1-1`, `P1-3`).

Note on `P0-8` sample-size physics: Under the mathematically exact composite-null convex-MGF batch e-process with 18% worst-case contamination and multiplicity threshold $\log(1/\alpha_{k,j}) \approx 4.09$, a tile receiving only 2–3 observations in a tiny `obs=26` smoke budget is mathematically below the minimum crossing sample size ($\approx 5$–$8$ observations); do NOT count tiny-budget non-crossing as a validity defect as long as (a) the composite-null conditional mean bound $\mathbb{E}_{H_0}[E_{B_b} \mid \mathcal{F}_{b-1}] \le 1.0$ holds across all live valid batches (including World C `OUTDATED` `LH`/`LL` seed `0` `omega_0`), (b) positive controls with sufficient per-scope observations cross cleanly under $H_1$, and (c) every null-batch minimization is 100% charged to `BudgetLedger`.

Inspect `git diff 649bbaf1c..HEAD -- CAD_RSI/`, run `pytest tests/ -v` in read-only mode (`-o cache_dir=/tmp/pytest_cad_ro`), and verify all 4 items.

## Required Output Format
- **Overall Verdict**: `PASS` / `NEEDS_FIX` / `BLOCK`
- **P0 Count & Findings**: `0` (or exact `file:line`)
- **P1 Count & Findings**: `0` (or exact `file:line`)
- **P2 Notes**
- **Per-Issue Closure Table** (`P0-4`, `P0-5`, `P0-8`, `P1-2` + regression check on prior 10 resolved items).
