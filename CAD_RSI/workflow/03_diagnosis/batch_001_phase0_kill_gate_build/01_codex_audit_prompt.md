# Mandatory Post-Build Forensic Audit (`CAD_RSI` Phase 0 Kill-Gate Build)

You are performing a strict **read-only local forensic code & fairness audit** of the newly built Paper 2 Kill-Gate codebase under `CAD_RSI/` (git branch `paper2/constructive-admissibility-rsi`).

Do **NOT** edit files and do **NOT** propose big-picture research pivots or invent arbitrary off-roadmap thresholds. Your job is strictly **factual forensic code/math/fairness inspection** against `CAD_RSI/00_research_charter_and_kill_gate.md` and `CAD_RSI/workflow/ROADMAP.md`.

## Files to Inspect Completely
- `CAD_RSI/00_research_charter_and_kill_gate.md`
- `CAD_RSI/src/cad_rsi/types.py`
- `CAD_RSI/src/cad_rsi/worlds.py`
- `CAD_RSI/src/cad_rsi/data_matrix.py`
- `CAD_RSI/src/cad_rsi/priors_and_experts.py`
- `CAD_RSI/src/cad_rsi/solver_bilevel.py`
- `CAD_RSI/src/cad_rsi/baselines.py`
- `CAD_RSI/src/cad_rsi/metrics_and_gates.py`
- `CAD_RSI/src/cad_rsi/runner.py`
- `CAD_RSI/tests/test_worlds_and_data.py`, `tests/test_bilevel_math.py`, `tests/test_equal_budget_and_gates.py`
- `CAD_RSI/outputs/smoke_kill_gate/kill_gate_report.md`

## Specific Forensic Checks (Hunt Ruthlessly for Cheating, Bias, and Math Bugs!)

1. **Equal-Budget & Baseline Fairness Forensics (CRITICAL — inspect smoke anomalies!)**:
   - In the initial 84-run smoke report (`outputs/smoke_kill_gate/kill_gate_report.md`), notice:
     - `Avg Evals` varied drastically (`B=5.8`, `E=6.0`, `C=11.7`, `A=23.7`, `D=39.4`, `F=53.8`, `F_minus_traj=54.4`) under `max_candidate_evals=72`. Why are `A`, `B`, `C`, `E` leaving most of their candidate-eval budget unused or artificially crippled? Is `A_pure_data` allowed to perform scope-wise fitting / piecewise splitting or active scope exploration comparable to `F`, or is `F` winning partly because only `F` has piecewise scope fitting / cost-aware querying?
     - Why did `C_static_constraints` score `Discovery=0.000` and `Hist Pres=0.009` even on `correct_out_of_scope` where `omega_0` IS valid? Is there a bug in `C_static_constraints` or `historical_preservation`?
     - Why did `E_expert_trajectory` get `Rej Recall=1.000` and `Adopt Prec=0.000`?
     - Why did `F_full_bidirectional` get higher `Disc/Cost` (`0.0247`) than `D_expert_grammar` (`0.0202`) when both had `Discovery=1.000` and `Avg Obs=30.0`? Is `F` gaming `c_exp` by only querying cheap `omega_0` (`cost=1.0`), or genuinely finding cheaper informative queries?
   - Check for ANY hidden oracle leakage (peeking at `true_valid_scopes`, `ground_truth_spec`, `is_composite_unseen`, `is_counterfactual`, or `prior.quality` inside ANY arm's decision logic in `baselines.py` / `solver_bilevel.py` / `priors_and_experts.py`!).
   - Check whether `B_0` budget in `F` and `F_MINUS_TRAJECTORY` is genuinely carved OUT OF total budget AND physically isolated (separate observations/state, verified on held-out real validation split rather than peeking).

2. **Mathematical & Statistical Rigor Forensics**:
   - `solve_inner_variational`: Verify strict non-negative `violation_matrix >= 0`, exact dual gradient, KKT feasibility/complementary slackness, and infeasibility handling.
   - `SequentialValidityTracker`: Verify the e-process / SPRT test is genuinely anytime-valid (valid supermartingale / likelihood ratio under $H_0$, proper multiplicity adjustment $\alpha_{k,j}=\alpha_{\text{total}}/(KJ)$, NEVER updates `z` from `lambda`, strictly calls `assert_real_provenance`). Does `SequentialValidityTracker` use true noise $\sigma$ from an oracle or an empirical noise estimate?
   - `diagnose_conflict`: Verify Stage 1/2/3 doesn't peek at ground-truth flags illegally (check `mapping_corrupted` handling — is it observable or oracle-leaked?).
   - `select_joint_mi_experiment`: Verify Gauss-Hermite / mixture mutual information computation for `ig_total`, `ig_M`, `ig_z` is mathematically valid (non-negative, $I((M,z);Y_x) \ge \max(I(M;Y_x), I(z;Y_x))$ up to numerical quadrature tolerance) and respects `scope.is_safe`.

3. **Anti-Memorization Gates A / B / C & Kill-Gate Evaluator Forensics**:
   - Gate A (`GATE_A_FORMULA_STRIPPED`): Verify `formula_name` and `formula_text` are truly stripped, and check whether `B_FORMULA_RAG` vs `D_EXPERT_GRAMMAR` is an honest comparison (not artificially rigged).
   - Gate B (`GATE_B_COUNTERFACTUAL_HISTORY`): Verify counterfactual flip is genuine, and check how `counterfactual_adapted` is computed (no trivial hardcoding!).
   - Gate C (`GATE_C_UNSEEN_COMPOSITION`): Verify unseen 3-primitive combinations are genuinely absent from `ExpertGrammar` templates/pairs, and check whether `D_EXPERT_GRAMMAR` truly generalizes compositionally vs `A_PURE_DATA`.
   - `evaluate_kill_gates`: Check paired bootstrap pairing keys, one-sided vs two-sided p-values, Holm-Bonferroni adjustment, and exact match to the 4 Kill-Gate rules in `00_research_charter_and_kill_gate.md` (especially notice `KG1` overall vs per-regime, `KG3` / `KG4` logic, and `Overall Verdict` roll-up: in the smoke run `KG3` and `KG4` were `REGIME_CONDITIONAL` with `n=3`, yet `Overall Verdict` printed `GO` — check whether the verdict aggregation rule is too permissive!).

## Required Output Format
Organize your audit strictly into:
- **Overall Verdict**: `PASS` / `NEEDS_FIX` / `BLOCK`
- **P0 (Critical Fairness / Leakage / Math Bugs — MUST fix before running Kill-Gate matrix)**: Each with `[P0-X]`, exact `file:line`, concrete failure mechanism, and minimal exact fix spec.
- **P1 (Important Methodological / Metric Tightening)**: Each with `[P1-X]`, exact `file:line`, and concrete fix.
- **P2 (Minor Cleanup / Notes)**.
- **Verified Clean Checks**: Brief list of invariants verified intact (e.g., provenance guard, equal-budget caps, test coverage).
