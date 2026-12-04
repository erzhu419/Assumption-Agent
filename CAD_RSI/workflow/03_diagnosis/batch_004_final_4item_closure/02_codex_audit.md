## Overall Verdict

**`BLOCK`** at committed `b50d38e1628c`. I inspected `git diff 649bbaf1c..HEAD -- CAD_RSI/`. The worktree is clean.

## P0 Count & Findings

**2**

- **P0-8 — Adaptive tail scoring can violate the conditional mean bound.** The runner scores a terminal batch with three observations and omits tails with one or two. Earlier responses can influence whether the scope receives another query. Under the shipped LH null, a controlled policy that continues after a saturated first score gives an exact omit-or-score mean of **1.077505**. A second controlled policy reproduced the failure in the live runner with the committed fitter, tracker, and ledger. The unmodified World C seed-0 LH and LL traces passed their fixed-design checks. The counterexample concerns the batch-mean guarantee. Threshold crossings remain bounded by the true-parameter pointwise supermartingale. [baselines.py:1563](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/baselines.py:1563>)
- **P0-9 — Stage 2 regressed on invalid observation coordinates.** Injecting one out-of-domain `omega_1` observation into World A F, seed `3`, produced `IMPLEMENTATION_ERROR` in live and final diagnosis at `649bbaf1c`, with Stage 3 disabled. Round 4 raises `ValueError` before diagnosis. [baselines.py:1359](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/baselines.py:1359>)

## P1 Count & Findings

**1**

- **P1-2 — Mixed-variance Gaussian mixtures still fail under uniform rescaling.** The public selector returns `1.38629427` nats for means `(0, 4.75e9)` with two equally weighted configurations of SDs `1` and `4.75e8`. Scaling all means and SDs by `1e12` raises `ArithmeticError` with an estimated quadrature error of `1.63733e-07`. The six specified equal-SD probes returned `log(2)`. [solver_bilevel.py:1022](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/solver_bilevel.py:1022>) · [solver_bilevel.py:1055](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/solver_bilevel.py:1055>)

## P2 Notes

- **91/91 tests passed** with `-o cache_dir=/tmp/pytest_cad_ro`, in-memory capture, cache writes disabled, and an in-memory fixture for the artifact test. The sandbox blocked the requested command’s default temporary-file capture and the disk-backed artifact fixture.
- The in-memory smoke replay completed **84 runs** with integrity `PASS`, zero provenance violations, and `INCOMPLETE_SMOKE`. It reconciled **2,612 learner fits**, including **60 null minimizations**, and verified all four artifact hashes. The **27.63 s** runtime exceeded the roadmap’s **<15 s** target in this environment. [Roadmap](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/workflow/ROADMAP.md:20>)

## Per-Issue Closure Table

| Issue | Status | Verification |
|---|---|---|
| P0-4 | Closed | All nine scope descriptions passed the formula scrub. Gate A Arm B made zero corpus or retrieval calls across 15 world and prior combinations. |
| P0-5 | Closed | The exact World A predictor scored `0.0` replay and `1.0` adaptation. A live World C unattributed B0 winner scored `0.0` adaptation and `1.0` recovery. |
| P0-8 | Open | Fixed-design null checks passed for 162 observed valid batches, including World C seed-0 LH and LL maxima of `0.439116` and `0.498587`. Both H1 controls crossed after eight observations with log evidence `5.493123` against `4.094345`. All 252 null fits in the 98-run audit were charged. The adaptive tail counterexample fails the batch-mean requirement independently of tiny-budget non-crossing. |
| P1-2 | Open | The specified separated-mode probes passed at all three scales. The mixed-variance probe still fails. |
| P0-1 | Held | Learner fits reconciled with ledger charges. Evaluator comparator fits used separate samples. |
| P0-2 | Held | Live A/B/D/E tests confirmed unweighted predictive variance divided by query cost. |
| P0-3 | Held | Perturbing certification outcomes preserved active and B0 queries, scheduler actions, and diagnosis traces in 24 paired configurations. |
| P0-6 | Held | Gate C composition and charged-fit checks passed. |
| P0-7 | Held | Verified primal fallback and constraint-aware point selection passed. |
| P0-9 | **Regressed** | The invalid-coordinate probe aborts before Stage 2. |
| P0-10 | Held | Scheduler holdout isolation, cost normalization, and action routing checks passed. |
| P0-11 | Held | False-`GO` and incomplete-matrix fixtures passed. |
| P1-1 | Held | Missing and duplicate cells were rejected. The tiny-difference sign-flip probe returned exact `p=0.25`. |
| P1-3 | Held | Variance-per-cost acquisition passed, and scope query totals reconciled across all 84 smoke records. |