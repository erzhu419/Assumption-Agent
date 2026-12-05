# Round 10 Fast Codex Read-Only Confirmation Audit — Pre-Confirmation P1 Closure (`R9-P1-1`, `R9-P1-2`, `R9-P1-3` + `P2-1..4`)

Perform a **fast, strictly READ-ONLY confirmation audit** of `git diff f8fa290d5..HEAD` inside `/home/erzhu419/mine_code/Asumption Agent/.worktrees/cad-rsi-paper2/CAD_RSI` (branch `paper2/constructive-admissibility-rsi`) BEFORE launching the ONE pre-registered unseen fresh-seed confirmation gate (`seeds = [100..104]`, `Huber + Top-3`).

## Items to Verify (Check Exact Diff & Run Targeted Adversarial Probes)
1. **`R9-P1-1` (`src/cad_rsi/metrics_and_gates.py`)**: Verify `regime_breakdown` uses within-regime nested `(world_id, seed)` cluster bootstrap + directional IU max-$p$ across all `active_single_arms` (including `A_fair_coverage`) BEFORE applying 40-regime Holm (`p_holm_all_regimes`), and confirm your Round 9 40-regime adversarial fixture (`F=0.020, A=0.018, A_fair_coverage=0.005/0.035`) NO LONGER triggers `REGIME_CONDITIONAL`.
2. **`R9-P1-2` (`src/cad_rsi/baselines.py`, `src/cad_rsi/runner.py`, `src/cad_rsi/metrics_and_gates.py`)**: Verify `world_fit_call_count` reconciliation BEFORE reset AND `GLOBAL_INTEGRITY_GATE` failures on (a) injected `world_fit_call_count != used_evals`, (b) `b0_reserved_evals == 0` or `b0_reserved_obs == 0`, (c) mismatched `(b0_reserved_obs, b0_reserved_evals)` across B0 arms within a cell.
3. **`R9-P1-3` (`src/cad_rsi/metrics_and_gates.py`)**: Audit `evaluate_phase26_confirmation_gate(results_n72, results_n48)` line-by-line against ALL 5 pre-registered criteria in `workflow/ROADMAP.md` Phase 2.6 (Criterion 1 `N=72` overall nested D/C vs `max(all single incl A_fair_coverage)` AND vs `max(A..E)`; Criterion 2 3 Discovery non-inferiority CIs vs `A_pure_data`; Criterion 3 `KG2` per-bad-prior `Retention >= 0.70`, `Recovery >= 0.50`, overall & per-bad-prior `FalseRev <= 0.05`, `KG2 == GO`; Criterion 4 residual `F > A_fair_coverage` CI > 0; Criterion 5 integrity `PASS` + `FAR_global <= 0.03` on both `N=72` and `N=48`). Verify exact numerical pairing and zero bugs!
4. **Zero Algorithm Drift + `P2-1..4`**:
   - Confirm `worlds.py` and `solver_bilevel.py` are UNTOUCHED (`0` lines changed).
   - Confirm `baselines.py` `P2-1` (zero-prior search boundary for `A_FAIR_COVERAGE`) + `world_fit_call_count` logging leaves all arm predictions/selections 100% identical to `cccea7ef9`.
   - Confirm `P2-2` (`nextafter` exact sign-flip fix), `P2-3` (IEEE-754 `scope_params` byte test), and `P2-4` (Markdown pipe escaping + `"All-Arm Summary"`).

## Required Concise Output
- **Verdict**: `PASS` | `PASS_WITH_P1` | `BLOCK`
- **Issue Status**: `R9-P1-1`, `R9-P1-2`, `R9-P1-3` -> `RESOLVED` / `PARTIAL` / `UNRESOLVED`
- **Any New P0/P1** (with `file:line`)
- **Dual-Model Convergence Declaration**: `new_direction_proposed`, `disagreement_status`, `goal_achieved`, `verdict`.
