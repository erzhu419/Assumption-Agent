# Round 9 Neon PI Triage Decision — Phase 2.6 Option A Build Codex Audit (`PASS_WITH_P1`, `0 P0`)

- **Audited Commit**: `cccea7ef9c1bddcc7b17e9ffd588f86d39f16dd2` (`111/111` pytest in `49.81s`)
- **Codex Read-Only Verdict**: **`PASS_WITH_P1` (`0 P0`, `3 P1`, `5 P2`)**
- **Closed Issues**: **`R8-P1-1`** (40-regime Holm multiplicity) & **`R8-P1-3`** (Option B per-scope parameter-sharing class preservation) — both verified **RESOLVED** by independent adversarial Codex probes.
- **Guardrails Cleared**:
  1. `minimize_null_ramp` bitwise identical across L2 and Huber (`432/432` calls, `110/110` live batches byte-identical, `max E[E_B | F_{b-1}] = 0.935979 <= 1.0`).
  2. Validation isolation preserved (`24/24` Huber/Top-3 `val_obs` perturbations preserved full finalist list, winner `mech_id`, `scope_mechanisms`, and IEEE-754 bytes of `scope_params`).
  3. Budget & frozen `A..E` parity verified (`288` arm runs, `11,352` learner fits 100% reconciled; `360` `A..E` L2 runs bit-for-bit identical to `1d0ea9737`; `36/36` `F` vs `A_fair_coverage` pairs share identical `B_0` branch).

## Triage of New Round 9 P1 Findings (Accepted — Must Fix BEFORE Fresh-Seed Confirmation!)
All 3 Codex P1s are accepted cleanly and do NOT block the dev `2×2` diagnostic (`cccea7ef9` cleared all 3 P0 guardrails and `run_phase26_dev_2x2.py` already enforces `world.fit_call_count == used_evals` per run):
1. **`R9-P1-1` (`metrics_and_gates.py:1213, 1255`)**: Within-regime `KG1` comparator selection should use within-regime intersection-union max-$p$ across all active single-sided comparators (including `A_fair_coverage`) + nested cluster resampling before applying 40-regime Holm.
2. **`R9-P1-2` (`runner.py:399`, `metrics_and_gates.py:1021`)**: Reconcile `world.fit_call_count` before resetting in `runner.py` and verify exact `B_0` reservation floors & within-cell parity across `B_0` arms inside `GLOBAL_INTEGRITY_GATE`.
3. **`R9-P1-3` (`metrics_and_gates.py:729, 1310`)**: Freeze a dedicated Phase 2.6 confirmation evaluator function over paired raw rows emitting all 5 pre-registered fresh-seed continuation criteria (`N=72` overall nested D/C vs `max(A..E, A_fair_coverage)` >= +10% & CI > 0; 3 Discovery non-inferiority CIs vs `A`; `KG2` per-bad-prior Retention/Recovery & FalseRev; residual `F > A_fair_coverage` CI > 0; integrity + `FAR_global <= 0.03`).

## Immediate Execution Plan
1. Pass `loop_controller.py check-pre-experiment --experiment-tier pilot` on `cccea7ef9`.
2. Execute the dev `2×2` diagnostic (`L2 vs Huber` × `Top-1 vs Top-3`, all 8 arms including `A_fair_coverage`, `N=48` and `N=72`, dev seeds `0..2`, `15,840` runs) + matched-input causal forensics (`R8-P1-4`) + World B 3-step `Ret-vs-Disc` decomposition.
3. Inspect the dev `2×2` results honestly:
   - If the winning config warrants fresh-seed confirmation -> close `R9-P1-1..3` (+ low-risk P2s), pass Codex confirmation, and run the ONE pre-registered fresh-seed confirmation (`seeds = [100..104]`) before routing to GPT-6 Pro.
   - If dev `2×2` already demonstrates zero residual bidirectional advantage over `A_fair_coverage` / `A_pure_data` -> route directly to GPT-6 Pro for clean archive verdict without wasting confirmation compute.
