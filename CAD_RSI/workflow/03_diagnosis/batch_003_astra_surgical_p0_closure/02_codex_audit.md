## Overall Verdict

**`BLOCK`** at committed `649bbaf1cf44`. Three P0s and one P1 remain open. The read-only audit left the worktree clean.

## P0 Count & Findings — 3

- **P0-4 — Gate A still exposes formula text.** In a live World B Gate A run, Arm B passed the retriever an empty query alongside the full textbook corpus, including “Ideal Gas Equation of State” and `P n*R*T/V`. The current retriever exits on the empty query. Learner-visible scope descriptions also retain `ideal-gas`, `virial`, `logistic`, and `Allee`. [baselines.py:1030](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/baselines.py:1030>) · [worlds.py:1087](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/worlds.py:1087>) · [worlds.py:1591](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/worlds.py:1591>)
- **P0-5 — Gate B still infers operator behavior from mechanism IDs.** F now executes historical proposals directly. The evaluator nevertheless classified an exact World A `WRONG_PLAUSIBLE` counterfactual predictor as replay on one of three changed tiles because its mechanism ID stayed fixed while the drive parameter changed from `3.2` to `3.5`. A live World C `OUTDATED` run also earned `1.0` adaptation from a B0 winner with `revision_op=None`. [metrics_and_gates.py:267](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/metrics_and_gates.py:267>)
- **P0-8 — The e-factor’s bound fails on a live valid tile.** The original correct-predictor LH/LL probe passes. The live code selects a reference by constraint compliance, which does not establish the predictive error bound required by the e-factor. In World C Standard, `OUTDATED`, LH, seed `0`, a query on valid `omega_0` gave an integrated conditional mean of **1.5012** under the shipped observation model. The required bound is 1. [baselines.py:1298](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/baselines.py:1298>) · [solver_bilevel.py:451](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/solver_bilevel.py:451>)

## P1 Count & Findings — 1

- **P1-2 — MI quadrature still depends on scale for separated modes.** The original `(1, 1000)` spread probe passes at all three scales. For an equal-weight mixture with means `(0, 6.09e9)` and common SD `1`, the public selector returns `0.693146` nats at unit scale and raises after uniform rescaling by `1e12`. With means `(0, 1e10)` and SD `1`, base `899e272ed` returns `0.69314717` nats and `HEAD` raises a quadrature error. [solver_bilevel.py:954](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/solver_bilevel.py:954>) · [solver_bilevel.py:1099](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/src/cad_rsi/solver_bilevel.py:1099>)

## P2 Notes

- **65/65 pytest tests passed** with `-o cache_dir=/tmp/pytest_cad_ro`, in-memory capture, cache writes disabled, and an in-memory filesystem for the artifact test. The sandbox blocked the default disk-backed test setup.
- The in-memory smoke replay matched all **84 records** and verified all four saved hashes. It reconciled **2,476 learner fits** with ledger charges and isolated **42 comparator fits** on samples disjoint from the scored grid. Integrity was `PASS` with zero provenance violations. The smoke verdict was `INCOMPLETE_SMOKE`. The saved **26.70 s** runtime exceeds the existing **<15 s** roadmap target. [Smoke report](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/outputs/smoke_kill_gate/kill_gate_report.md:1>) · [Roadmap](</home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI/workflow/ROADMAP.md:20>)
- The diff contains nine approved source and test files plus five relay documents. The roadmap, charter, frozen types, and data model are unchanged.

## Per-Issue Closure Table

| Issue | Status | Verification |
|---|---|---|
| P0-1 | `RESOLVED` | Fit counts reconcile across the smoke matrix. Comparator fits use a separate instance and sample. |
| P0-2 | `RESOLVED` | A/B/D/E share unweighted top-four predictive variance divided by query cost. |
| P0-3 | `RESOLVED` | At 34 evaluations, changing certification outcomes left active and B0 queries, scheduler actions, and diagnosis traces unchanged across 24 paired configurations. |
| P0-4 | `OPEN` | Opaque mechanism handles work. Gate A still passes formula text to the retriever and exposes formula names in scope metadata. |
| P0-5 | `OPEN` | F executes proposals directly. Evaluator replay and adaptation still misclassify operator behavior. |
| P0-6 | `RESOLVED` | C and E both invoked the shared composer and charged composed fits in all three worlds. |
| P0-7 | `RESOLVED` | The injected dual failure reached verified SLSQP. Point selection preferred the admissible candidate. |
| P0-8 | `OPEN` | The original isolated probe passes. Live valid-scope testing violates the conditional mean bound. |
| P0-9 | `RESOLVED` | Live and final Stage 2 share the implementation check and use frozen predictors for permutations. |
| P0-10 | `RESOLVED` | Scheduler gains use an internal holdout disjoint from fitting and normalize by charged fit and query costs. |
| P0-11 | `RESOLVED` | The Round 2 false-`GO` fixture is rejected. Per-quality floors, replay evidence, valid false-revision pairs, and smoke handling are enforced. |
| P1-1 | `RESOLVED` | A missing expected cell raises. Three positive `1e-13` differences give exact `p=0.25`. |
| P1-2 | `OPEN` | The original scale probe passes. Separated Gaussian modes expose a scale-dependent failure. |
| P1-3 | `RESOLVED` | Acquisition uses pure `Var/c_exp`. Scope counts and costs reconcile in all 84 records. |