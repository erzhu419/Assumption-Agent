# Round 6 (`batch_014_u6_phase1_build_and_g0`) Triage of Tier-2 ChatGPT `6 Pro` Max Review

- **Reviewed Code Pin**: `5415c73aca04154287ef3a250894b022b5068148`
- **Reviewed Receipts Pin**: `2e352f7e41f75401dfa5f2b186dad3f94febfaab` (`sha256 = c2faa5525de7f6ce87311bf0a81c9912e3beb2c6516f7e0e5d97891553e82a7d`)
- **Tier-1 Codex (`read-only`)**: `0 P0 / 0 P1 / 0 P2` (`milestone_passed`)
- **Tier-2 ChatGPT `6 Pro` Max (`03_web_diagnosis.md`)**: `VERDICT: REVISE_PHASE1_CODE` (`P0_COUNT: 0`, `P1_COUNT: 2`, `GO_U6DEV: false`, `numerical_backend_review: passed`, `receipt_provenance_review: passed`)

## Disposition (100% Accepted — Zero Disagreements)

1. **`U6-R6-P1-01` — Scoped template retirement uses mutable `epoch_{epoch_id}` instead of stable registered scope key** (`u6_prior_quarantine.py:559, 647, 744`):
   - **Disposition**: **ACCEPTED**.
   - **Action (Round 7)**: Replace `f"epoch_{epoch_id}"` with canonical stable `scope_guard_digest(registered_scope)` keyed strictly by `(template_id, domain_id, scope_guard_digest)` in `is_template_retired`, `retire_template_scoped`, `is_template_publicly_applicable`, `is_relation_publicly_applicable`, `evaluate_relation_revocation`, and `evaluate_prior_ledger`. Add explicit G0 & pytest regressions verifying (a) persistence across epoch transitions (`epoch 1 -> 2 -> 3`, including public smoke `30450000` `P3` `E05 -> E06` and `E04 -> E14`), and (b) strict scope/domain isolation (retiring `(T, D, "high")` does NOT retire `(T, D, "low")` or `(T, D2, "high")`).

2. **`U6-R6-P1-02` — Frozen main-event scheduler not preserved (2 manifestations)** (`u6_shared_proposer.py`, `u6_adaptive_flat.py`, `u6_tree_engine.py`):
   - **Disposition**: **ACCEPTED** (both manifestations).
   - **Action (Round 7)**:
     - *(Manifestation A)* Persist all event-level phase solve counters (`active_refit_solves_used <= 4`, `tier1_solves_used <= 10`, `phase1_solves_used <= 14`, `prior_solves_used <= 6`, `phase3_solves_used`) on `EventBudgetTracker` across all `propose_for_domain` calls within one event (including active-query continuation), guard frozen candidate evals against `main_cand_eval_cap`, log all phase counts in `EventStepTelemetry`, and enforce all phase ceilings in `contract_errors` across `U6TreeEngine`, `AdaptiveFlatEngine`, and `MatchedRevision`.
     - *(Manifestation B)* Replace Phase-2 `_best_overall_rob() <= 0.28 * U6_TOL` early-exit with the frozen `U6_FROZEN_SPEC_v5` line-193 screening comparison (`round(orb.screen_score, 12) < round(best_baseline_screen_score, 12)` once all testable target relations for `d` are tested).
     - Add explicit G0 & pytest regressions covering both the 6-row + 4-row active-query continuation across all three `WithPrior` engine configurations AND the exact `y = 0.06 * x0 * x1` better-screened bilinear prior fixture plus a worse-screened early-exit negative control.

## Locked Boundaries Preserved
- Directed-rounding numerical backend (`u6_interval_cert.py`): **PASSED — untouched**.
- `u6dev` (`30550000+`): **UNOPENED** until `GO_U6DEV: true`.
- `u6conf` (`30650000+`) & `u6real` (`30750000+`): **STRICTLY LOCKED**.
- Sealed Paper-1 U4 and Paper-2 U5 (`274730ce7`): **0 modifications**.
