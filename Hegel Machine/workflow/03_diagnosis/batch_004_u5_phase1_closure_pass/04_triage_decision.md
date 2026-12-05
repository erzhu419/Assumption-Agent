# Round 4 Triage Decision (`batch_004_u5_phase1_closure_pass`)

- **Pinned Code Commit Audited**: `d38287363ce273b877a3a31d0cfe78791e12efb6` (workflow handoff commit `205110e73`, zero code/test/receipt changes)
- **Tier-1 Codex `read-only` Verdict (`04_codex_final_signoff.md`)**: `PASS` (`0 P0`, `0 P1`, `179/179` pytest, `13/13` G0, `9/9` module SHA-256 verified, `0` sealed U4 files modified)
- **Tier-2 ChatGPT Web `6 Pro` Max Verdict (`03_web_diagnosis.md`)**: `REVISE_PHASE1_CODE` (`0` confirmed P0, **`1` concrete confirmed P1**)

## Triage Ruling (Neon)
1. **Accepted Closures (`R3-P1-02..07` + all 5 Round 4 edge cases)**:
   - `R3-P1-02`, `R3-P1-03`, `R3-P1-04`, `R3-P1-05`, `R3-P1-06`, `R3-P1-07`: **CLOSED**.
   - Round 4 Codex-surfaced edge cases `P0-1`, `P0-2`, `P1-1`, `P1-2`, `P1-3`: **ACCEPTED**.
2. **Single Concrete Confirmed P1 to Fix in Round 5 (`R3-P1-01` residual — `R4-P1-01`)**:
   - **Defect**: When `budget_fallback` (or no-eligible-winner abstention) returns `action="abstain"` on a domain holding a prior `trial_grounded` branch (`target_authority=False`), `predict_domain_detailed` / `predict_public_probe` continues reading and executing the retained trial branch (`status="valid"`), allowing `u5_runner.py` to award predictive utility right after the engine selected abstention.
   - **Verdict**: **CONFIRMED VALID P1** (strictly within the frozen `keep_best_valid_incumbent_or_abstain` contract and `R3-P1-01` capability split; zero scope creep).
3. **Round 5 Action Plan (`batch_005_u5_abstention_output_closure`)**:
   - Implement symmetric per-domain abstention deployment state (`abstained_domains: set[str]`) on both `U5TreeEngine` and `AdaptiveFlatEngine`, preserving historical trial/registry/provenance records while enforcing `status="abstained", predictions=None, certified_closure=False` on both ordinary and public prediction readers whenever `action == "abstain"`, clearing abstention on subsequent eligible installation / permitted revision / authorized reuse (including sibling propagation), keeping authorized-incumbent fallback and unrelated domains intact, and recording the per-domain abstention state in `execution_closure_digest` and `state_digest`.
   - Extend `test_option_b_scarce_predictions_never_gain_prior_authority` and add runner-level abstention utility + authorized-incumbent survival + recovery + unrelated-domain isolation regressions.
   - Run full 4-suite pytest + 13/13 G0 replay, commit & push clean `HEAD`, run fresh independent Tier-1 Codex `read-only` audit (`PASS`, `0 P0`, `0 P1`) on that exact pushed `HEAD`, and submit the concise Round 5 closure check to `hegel-next-gen-gpt` (`6 Pro` Max) for **`GO_U5DEV`**.
4. **Disclosure Noted (Non-Blocking)**: `6 Pro` Max noted cross-environment float drift in `NoPrior` smoke utility (`0.83129` in Python 3.12.16/NumPy 2.3.5/SciPy 1.17.0 vs `0.80475` locally) and explicitly classified it as NOT a P1; all 13 G0 Boolean checks, 9/9 module SHA-256s, reachability, and Option B positive revision passed identically.
