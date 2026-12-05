# Round 12 Final Neon PI Archival Decision — Dual-Model `HARD STOP & ARCHIVE` (`milestone_passed`)

- **Frozen Audited Confirmation Code**: `b2718ffa1ec396bbce0029ffe34139370b917d67` (code `9ee82420d`, `115/115` pytest, 3 Codex `read-only` audits `0 P0`, `0` new P1, `72/72` byte-identical zero-drift verification)
- **Sealed Phase 2.6 Confirmation & Forensic Archive**: `0d4a3bda9e631180c017f407796246f118158301` (`GLOBAL_INTEGRITY_GATE = PASS`, `0` provenance violations, `0` input validation errors)
- **Tier-2 Web Audit**: `03_web_diagnosis.md` (ChatGPT Web `6 Pro`, `model_downgrade_suspected = false`, `elapsed = 500.8s`, `12,596 chars`)
- **Final Dual-Model Convergence Verdict**: **`milestone_passed`** (`goal_achieved: yes`, `disagreement_status: aligned`, `new_direction_proposed: no`, `P0: 0`, `blocking P1: 0`, `6` non-blocking archival phrasing qualifiers `R12-P2-1..6` incorporated verbatim below).

---

## 1. Official Archival Conclusion (Incorporating All 6 `R12-P2` Precision Qualifiers)

> Across three synthetic scientific microworlds, two fixed equal-observation budgets (`N=72/E=120` and `N=48/E=100`, `b0=25%`), and five unseen confirmation seeds (`seeds = [100, 101, 102, 103, 104]`; **9,600 confirmation runs**, **600 paired cells / 15 `(world, seed)` clusters per budget**, concluding a **50,640-run** cumulative multi-stage audit process), CAD-RSI (`Huber + Top-3`) achieved a large cost-adjusted discovery gain over the original single-sided charter baselines `A..E` (`+25.42%` D/C at `N=72`, 95% CI `[+0.001247, +0.001703]`, $p = 0.0004$).
>
> However, a pure data-driven Fair Coverage Control (`A_fair_coverage`)—using **zero** expert priors, constraints, grammar, e-process, or trajectory modules while sharing the same `B_0` `25%` coverage budget, shared non-oracle Huber fitter, Top-3 structural refit, and untouched `val_obs` certification—reproduced **~97.78%** of the observed mean D/C increment over Huber-equipped `A_pure_data` (`(0.00725955 - 0.00581446) / (0.00729236 - 0.00581446)`), while achieving higher Discovery (`85.7%` vs `83.0%` at `N=72`; `77.3%` vs `74.0%` at `N=48`), Retention (`94.3%` vs `91.0%`), and Recovery (`87.2%` vs `83.3%`) with fewer candidate evaluations (`51.1` vs `68.1`).
>
> Both pre-registered continuation flags failed (`all_5_strict_passed = false`, `all_5_charter_plus_residual_passed = false`):
> - **C1 (FAIL)**: `N=72` nested-best D/C gain vs all active single-sided arms (`A_fair_coverage`): `+0.452%`, 95% CI `[-0.000193, +0.000271]`, IU $p = 0.7926$.
> - **C2 (PASS)**: Discovery non-inferiority vs `A_pure_data` passed all 3 slices (`N=48`: `+7.8` pp; `N=72 HIGH_q_fid`: `+16.3` pp; `N=72 LOW_q_fid`: `+8.7` pp). *(Diagnostic `F - A_fair_coverage` at `N=48`: `-3.33` pp, bootstrap CI `[-6.33, -0.33]` pp, sign-flip $p = 0.064$.)*
> - **C3 (PASS)**: `KG2 = GO` on `N=72` (`Retention 93.3%/95.8%/85.0%`, `Recovery 80.8%/90.8%/78.3%`, observed `FalseRev = 0.000`, `RejRecall = 17.4%`).
> - **C4 (FAIL)**: Dedicated paired `F - A_fair_coverage` on `N=72` D/C: `+0.452%`, 95% CI `[-0.000202, +0.000272]`, $p = 0.7934$.
> - **C5 (PASS)**: `GLOBAL_INTEGRITY_GATE = PASS`, `0` validation errors, `F` `FAR_global = 0.333%` (`2/600`, conditional error `0.641%`, coverage `52.00%`) at `N=72` and `0.833%` (`5/600`, conditional error `1.730%`, coverage `48.17%`) at `N=48`.
>
> Preserved favorable/nuanced details: `F` spent lower average experimental cost (`114.44` vs `118.84` at `N=72`; `73.99` vs `77.14` at `N=48`), reported lower average held-out MSE (`0.2326` vs `0.2671` at `N=72`; `0.7317` vs `2.3242` at `N=48`), and achieved one surviving Holm-corrected local regime win at `N=72` (`HL|correct_in_scope|low`, non-complementary, `+12.38%`, $p_{\mathrm{holm}} = 0.024$). The Layer 2 trajectory ablation (`F` vs `F_minus_trajectory`) yielded no positive gain (`N=72`: identical `83.0%`; `N=48`: `444/600` vs `445/600`).
>
> **Decision**: Per pre-registered stop rules, **HARD STOP** further patching on original Paper 2's overall bidirectional superiority and trajectory-module claims, **do NOT advance to Phase 3**, and archive the verified methodological/diagnostic findings (fair coverage control, estimator sensitivity in 36-trial matched-input `NMSE <= 0.08` forensics—noting `LL` degradation under L2 alongside `LH` improvement—parameter-sharing structural identity, untouched `val_obs` certification auditing, and conditional predictable-betting e-process validity, with `E_t^persistent` recorded strictly as an unimplemented theoretical note). Scope of negative verdict is limited to the tested implementation and synthetic benchmark family.

---

## 2. Final Ledger Disposition (All Remaining Open Issues Closed Under Archive)
- **`R8-P1-2`, `R8-P1-4`, `R8-P1-5`, `R8-P1-6`**: **RESOLVED** — all reporting, matched-input diagnostic, noise-envelope, and certification-boundary qualifiers fulfilled and archived verbatim above.
- **`V1-P1-4`, `V1-P1-5`**: **CLOSED (ARCHIVED — Phase 3 Not Authorized)** — Phase-3 library scaling and Layer 2 trajectory redesign are formally terminated under the pre-registered `HARD STOP & ARCHIVE` ruling.
