# Round 9 Tier-1 Codex Read-Only Forensic Audit — Phase 2.6 Option A Build (`L2 vs Huber` × `Top-1 vs Top-3` + `A_FAIR_COVERAGE` + `R8-P1-1` / `R8-P1-3`)

You are performing a **strict READ-ONLY forensic code, fairness, and statistical audit** of the Phase 2.6 Option A implementation inside `/home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI` (branch `paper2/constructive-admissibility-rsi`) BEFORE we run the capped `2×2` diagnostic and fresh-seed confirmation gate.

## Scope of Changes Under Audit (`git diff bb7d6a19c..HEAD`)
1. `src/cad_rsi/types.py`: Added `ArmName.A_FAIR_COVERAGE = "A_fair_coverage"` and `FittedHypothesis.is_scope_wise: bool = False`.
2. `src/cad_rsi/worlds.py`: Added shared fair non-oracle 2-stage bounded Huber fitter (`fit_loss="l2"|"huber"`) for BOTH linear (`_bounded_linear_fit_huber`) and nonlinear (`_bounded_nonlinear_fit_huber`) prediction paths while keeping `null_ramp is not None` (`minimize_null_ramp`) and `fit_loss="l2"` 100% unchanged.
3. `src/cad_rsi/baselines.py`:
   - Threaded `fit_loss` and `b0_refit_top_k` identically across all 8 arms.
   - Fixed **`R8-P1-3`** (Option B parameter-sharing collapse): added `_hypothesis_structure_key` using `is_scope_wise` + `scope_mechanisms` + `scope_params` and shared `_refit_b0_top_k_candidates` so same-formula per-scope-parameter hypotheses refit via `_fit_scope_wise_piecewise`, NOT `_fit_global_hypothesis`.
   - Added `b0_refit_top_k` (`1` vs `3`), ranked strictly on training data (`b0_winner` + top `K-1` structurally distinct `b0_hyps` ranked on `all_train_obs`, zero `val_obs` touched).
   - Added **`ArmName.A_FAIR_COVERAGE`**: pure data-only control receiving identical `b0_share` (`25%`), identical `_run_b0_isolated_branch` balanced scope exploration, identical `all_train_obs` fitting + `_refit_b0_top_k_candidates`, and identical untouched `val_obs` 3-layer certification (zero priors, grammar, constraints, RAG, or trajectories).
4. `src/cad_rsi/metrics_and_gates.py` & `src/cad_rsi/runner.py`:
   - Fixed **`R8-P1-1`** (40-regime Holm multiplicity bug): applies `holm_bonferroni` across ALL present regimes (`p_holm_all_regimes`) and across complementary regimes (`p_holm_complementary`), requiring `p_holm_all_regimes < alpha_holm` for `meets_10pct_ci_gt_0_and_p` and `winning_complementary_regimes`.
   - Added `A_FAIR_COVERAGE` to `GLOBAL_INTEGRITY_GATE` B0 checks, `active_single_arms` in `KG1` and `_nested_cluster_stats`, plus dedicated `compute_fair_coverage_contrast` (`F_vs_A_fair_coverage` and `F_vs_best_A_to_E`).
   - Threaded `fit_loss` and `b0_refit_top_k` through `runner.py` and Markdown reporting.
5. `tests/test_bilevel_math.py` & `tests/test_equal_budget_and_gates.py`: Expanded to 111 tests.

## Mandatory Forensic Verification Checklist (Run Adversarial Python Probes in Read-Only Sandbox!)
1. **P0 Guardrail #1 (`minimize_null_ramp` / E-Process Dominance)**:
   - Verify by code inspection AND live Python probe that `world.fit_mechanism(..., null_ramp=..., fit_loss="huber")` executes the EXACT same `minimize_null_ramp` path with bitwise-identical output to `fit_loss="l2"`, and that e-process conditional expectation $\mathbb{E}[E_B \mid \mathcal{F}_{b-1}] \le 1.0$ is completely untouched.
2. **P0 Guardrail #2 (Zero `val_obs` Leakage / Winner's Curse Under `Huber` + `Top-3`)**:
   - Run live validation-invariance probes on BOTH `Arm F` AND `Arm A_FAIR_COVERAGE` with `fit_loss="huber", b0_refit_top_k=3`: perturb/replace `val_obs` wildly and verify the selected finalist `mech_id`, `scope_mechanisms`, and `scope_params` are 100% invariant!
3. **P0 Guardrail #3 (Strict Equal-Budget & Fit-Ledger Accounting Across All 8 Arms)**:
   - Run live probes across all 8 arms × `(l2, huber)` × `(top_k=1, top_k=3)` asserting `world.fit_call_count == ledger.used_evals <= max_candidate_evals`, `used_obs <= max_obs_budget`, and zero provenance violations.
   - Verify `A..E` with `fit_loss="l2"` are NOT weakened relative to frozen `1d0ea9737` (identical fit inputs & finalist logic!).
4. **Fairness of `ArmName.A_FAIR_COVERAGE`**:
   - Audit EVERY line of `A_FAIR_COVERAGE` in `baselines.py` vs `A_PURE_DATA` and `F_FULL_BIDIRECTIONAL`:
     - Does `A_FAIR_COVERAGE` have any hidden handicap (e.g., eval starvation, missing dynamic 3-prim, missing piecewise, missing Option B Top-K refit, wrong RNG, or bad budget reservation) OR any accidental advantage/leakage (e.g., touching priors/grammar/val_obs)?
     - Check if `A_FAIR_COVERAGE` uses the exact same `b0_obs` / `b0_evals` caps and `b0_rng` as `F`!
5. **Non-Oracle Huber Fitter Quality & Edge Cases (`worlds.py`)**:
   - Verify `_bounded_linear_fit_huber` and `_bounded_nonlinear_fit_huber` NEVER read `info_spec`, `is_outlier`, or ground truth.
   - Test extreme edge cases: `n=0`, `n=1`, `n < k`, constant `y` (`y_mad == 0`), all-zero residuals (`mad_r == 0`), giant `1e4` outlier spikes, nonlinear `b_vdw_full` near denominator boundary. Verify finite parameters strictly within `param_bounds`, no Jacobian mutation bug, and `fit_loss="l2"` bit-for-bit preservation.
6. **Closure of `R8-P1-1` (40-Regime Holm) & `R8-P1-3` (Option B Parameter-Sharing Preservation)**:
   - Independently verify `metrics_and_gates.py` Holm indexing, ordering, tie-handling, and `REGIME_CONDITIONAL` gating on a synthetic 40-regime test (and verify `fair_coverage_contrast` math & cluster pairing!).
   - Independently verify `_hypothesis_structure_key` and `_refit_b0_top_k_candidates` on a same-`mech_id`, distinct-`scope_params` piecewise candidate AND on global vs piecewise deduplication when both exist for the same `mech_id`!

## Required Output Format
- **Verdict**: `PASS` | `PASS_WITH_P1` | `BLOCK`
- **Previous-Issue Status**: Explicitly mark `R8-P1-1` and `R8-P1-3` as `RESOLVED` / `PARTIAL` / `UNRESOLVED` (note `R8-P1-2/4/5/6` and `V1-P1-4/5` as diagnostic/reporting/deferred items).
- **Severity-Tagged Findings**: Exact `file:line`, reproduction probe, and minimal fix for every `P0`, `P1`, `P2`.
- **Dual-Model Convergence Declaration**: `new_direction_proposed`, `disagreement_status`, `goal_achieved`, `verdict`.
