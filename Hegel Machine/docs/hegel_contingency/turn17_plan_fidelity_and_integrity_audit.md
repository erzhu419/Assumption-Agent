# Turn 17 — Plan-Fidelity, Anti-Cheating, and Live CARLA Integrity Audit

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `feat/hazard-contingency-v5`
- **Executable Commit Verified Across All Streams**: `06cc3ffc416660204e6648f6ea580e7097e5e922`
- **Audit Scope**: Verification of every Turn-16 §10–§11 authorized deliverable, anti-cheating / immutability / firewall invariants, remote `jtl110gpu` regression suite (`774/774`), 7-round `read-only` Tier-L Codex `gpt-6.3-astra @ ultra` audit trail, and honest disclosure of all 4 live CARLA 0.9.15 DEV stop-gate triggers.

---

## 1. Turn-16 §10–§11 Plan-Fidelity Matrix (`EXACT` / `MODIFIED_OR_COMPROMISED` / `DROPPED_OR_DEFERRED`)

| Turn-16 Requirement / Token | Status | Exact Evidence & File / Receipt Anchor |
| :--- | :---: | :--- |
| `APPROVE_O2_ACTUATION_INFORMATION_INTERACTION` (0-tick vs 6-tick LP, exact rational dual + feasible primal, outward-rounded 6dp, 14-vs-15 factorial, gear note) | **EXACT** | `turn17_receipts/t17_o2_actuation_interaction_receipt.json` (`6c72ec2f...`, `NumPy 1.26.4 / SciPy 1.12.0`, `P_share(6)/P_share(0) = [2.03182318, 2.03182376]`, `exceeds_2x = True`, `215/215` exact rational). `causal_frontier_o2.py` (`0dba564e...`) and `shared_lower_bound_o2.py` (`6c76c733...`) byte-identical. |
| `APPROVE_OFFLINE_POST_RELEASE_HEADROOM_ONLY` (`NO_CONTROLLER_EDITS`, `NO_AUTOMATIC_R9`, `controller_edit_authorized = False`) | **EXACT** | `turn17_receipts/t17_v5_post_release_headroom_{ecf3dc7,a7c6ba6}.json` (`92c86ad1...`, `d381e227...`): BOTH return `STOP_POST_RELEASE_HEADROOM` (`strict_cue_post_release_headroom_sum = 0.0`, `controller_edit_authorized = False`). `LANE_GEOMETRY_VETO` split into `VERIFIED_LANE_EXIT` vs `INSUFFICIENT_LANE_SUFFIX_SUPPORT`. |
| `FREEZE_V5_FULL_SOLE_HEADLINE_CANDIDATE`, `KEEP_T1_MANDATORY_PARENT`, `KEEP_V42_DESCRIPTIVE_COMPARATOR`, `NO_CONTROLLER_EDITS` | **EXACT** | `check_freeze.py` PASS (`0` diff in all 6 frozen runtime files vs `ecf3dc706`). Real frozen `empty_v3_T1_{tree,support}.json` (`ad292463...` / `d17812bf...`) committed in `frozen_v4_3_artifacts/` and bound to `OVERLAY_PROTOCOL_V4_3_DIGEST = 52db1e6a...`. |
| `PRESERVE_EPS_N_0_050_ORIGINAL_BENCHMARK`, `APPROVE_V4_3_DEV_INFORMED_EPS_N_0_055`, `KEEP_EPS_R_0_050`, `Pass_50`/`Pass_55`, `V4.2` full-horizon burden | **EXACT** | Implemented in `tree_promotion.py` + `overlay_v4.py` and emitted on all 3 live DEV panels. All 4 historical protocol digests (`V2/V3/V4.1/V4.2 = 4121526e...`) preserved bit-identically. |
| `REQUIRE_T16_P0_01..03` & `REQUIRE_T16_P1_01` (completion semantics, candidate versioning, real 12-family 2A ladder, `--retain-dev-retries`, `final_panel_compatibility_v4_3`) | **EXACT** | Verified by 7 rounds of clean-session `read-only` Codex `gpt-6.3-astra @ ultra` audits (`Round 7: VERDICT: TIER_L_AUDIT_PASS (0 P0, 0 P1)`) and `774/774` remote `jtl110gpu` tests including `Turn14/15/16` external probes and BOTH 12,288-cell ladders (`192->192->240->2,400`). |
| `APPROVE_STAGE_1B_12_2A_GEOMETRY` & `APPROVE_COMMIT_GEOMETRY_EVIDENCE_BUNDLE` (`0` Stage 1B rollouts) | **EXACT** | Committed `geometry_evidence_v4/0f6190f6...json` (`6d0fd561...`); repeated offline CARLA 0.9.15 `carla.Map` probe + `verify-crossval` on HPC (`Slurm 23387`, `simulator_rollouts_executed = 0`) reproduced `748d9c3a...` / `e765dec1...` / `4fcbe515...` / `6d0fd561...` bit-identically. |
| `CONDITIONAL_APPROVE_FROZEN_DEV_4080` (Fresh live CARLA 0.9.15 3-panel DEV qualification ONLY AFTER `v4/3` Tier-L `0 P0` & `774/774` green) | **EXACT (STOP-GATE OBEYED)** | Executed fresh 102-shard × 6-arm (`4,896` PASS cells, containing exact 5-arm `4,080` parity + matched `V4.2` descriptive burden) on HPC (`06cc3ffc4`, strict C99 `2686d011...`, `--retain-dev-retries`, `continuous_gap_delayed`). `V5_full` passed ALL empirical safety/burden/zero-harm floors (`81/84` 0c, `48/48` 0c, `67/72`; `incH=0`, `LostT1=0`, `Pass_55=True` on all 3 panels & `Pass_50=True` on `Discover-48` & `DEV-Stress`), while strict fail-closed adjudication triggered 4 concrete adjudicator/infrastructure stops (`Section 2`). **Zero post-hoc rule edits performed; halted cleanly for Turn-17 ruling.** |
| `HOLD_STAGE_1B_REGISTRATION`, `HOLD_STAGE_1B_ROLLOUTS`, `HOLD_REPLICATION_SEALED`, `HOLD_CONFIRMATION_48`, `HOLD_SEALED_T`, `HOLD_CERT_120_PLUS_11`, `HOLD_BENCH2DRIVE_220`, `HOLD_TRACK_N`, `HOLD_HALOS_366` | **EXACT** | **100% INTACT.** Zero unopened rollouts executed; zero unopened outcomes read or registered. |

---

## 2. Anti-Cheating, Immutability, and Stop-Gate Integrity Verification

1. **Zero Silent Edits to Frozen Controller or Historical Receipts**:
   - `check_freeze.py`: `PASS: parent is an ancestor and only contingency paths differ`.
   - Zero diff across all 14 immutable modules (`contingency_arms.py`, `braking_profile.py`, `locus_arrival.py`, `lattice.py`, `_native_kernel.py`, `native/lattice_kernel.c`, `causal_frontier_o2.py`, `shared_lower_bound_o2.py`, `actuation_interaction_o2.py`, `post_release_headroom_audit.py`, `selection_v4.py`, `certification.py`, `tree_promotion.py`, `tree_telemetry.py`) between Round-4 and `06cc3ffc4`.
   - Zero edits to `turn14_receipts/`, `turn15_receipts/`, or `turn16_receipts/`.
2. **Zero Silent Retry Erasure (`--retain-dev-retries` Honesty Proof)**:
   - All `137` zero-contact `DISCARDED` startup retries (`65` on `DEV-Crit`, `10` on `Discover-48`, `62` on `DEV-Stress`) AND all `7` CARLA 180s RPC-timeout `FAIL` rows (`3` zero-contact on `Discover-48`, `4` on `DEV-Stress` including `3` with `collisions = 1` on `B0`/`B0_emg`) were preserved verbatim in the raw `.jsonl.gz` and `.attempt_manifest.jsonl` ledgers.
   - Because we refused to strip the 3 mid-rollout RPC-timeout `FAIL` rows off the books, `evaluate_dev_qualification_v4` on `DEV-Stress` rightly failed fail-closed (`InvalidAttemptHistoryV4: contact_bearing_discarded_attempt`), surfacing a critical unopened-cohort infrastructure risk before Stage 1B / Certification.
3. **Full-Baseline Dominance on Same Frozen `HEAD` (`06cc3ffc4`)**:
   - All 6 arms (`B0`, `B0_emg`, `B5`, `empty_v3_T1`, `V4.2`, `V5_full`) were executed in matched `arm-batch/1` shards on the exact same `06cc3ffc4` checkout and strict C99 binary (`2686d011...`):
     - `DEV-Crit`: `V5_full` `81/84` (`84/84` 0c) > `V4.2` `79/84` (`82` 0c) > `T1` `77/84` (`78` 0c) > `B0_emg` `51/84` > `B5` `49/84` > `B0` `34/84`; `E_R`: `V5_full` `44/84` >= `T1/V4.2/B0_emg` `43/84`.
     - `Discover-48`: `V5_full` `48/48` (`0` contacts), `c_n = 0.012212 < V4.2 0.012865`.
     - `DEV-Stress`: `V5_full` `67/72` > `V4.2` `64/72` > `T1` `61/72` > `B0_emg/B5` `44/72` > `B0` `31/72`; `E_R`: `V5_full` `39/72` > `T1/V4.2/B0_emg` `38/72`; `c_n = 0.046132 <= 0.050`.
4. **Transparent Disclosure of Residual Live Adjudicator Findings (Pending Turn-17 Ruling)**:
   - `DEV-Criticality-21` & `Discover-48` signed receipts (`1f1761a3...`, `415a2763...`) and `DEV-Stress` diagnostic summary (`6e3c293b...`) are committed verbatim with `STOP_INVALID_PANEL` / `STOP_NO_WINNER` / `REJECTED_INVALID_ATTEMPT_HISTORY_V4` statuses intact:
     1. Post-collision `E_R`/`E` lateral deflections (`17` `DEV-Crit`, `1` `Discover-48`, `15` `DEV-Stress`; `0` benign `N/R` or collision-free `E`) tripped full-episode `legality`.
     2. `B0` vs `B0_emg` tick-114 `common_contact_boundary` tripped false `extH` (`4` on `DEV-Crit`, `5` on `DEV-Stress`) and `UNRESOLVED` even where `V5_full` and `B0_emg` had bit-identical collision trajectories (`incH = 0`, `emergency_to_candidate = STRICT_CAUSAL`).
     3. Mid-episode 180s CARLA RPC timeouts (`status = "FAIL"` after scripted collision on comparator arms `B0`/`B0_emg`) tripped `contact_bearing_discarded_attempt` on `DEV-Stress`.
     4. Late `E_R` rear contacts (`tick 151..159`) followed by clean 56 m corridor completion (`tick 189..191`, `< 40` ticks post-contact) tripped `right_censored_harm_ambiguity` (`7` `DEV-Crit`, `7` `DEV-Stress`) in `final_panel_compatibility_v4_3`.
   - **No adjudicator rule was modified after observing live DEV outcomes.** All 4 surgical fixes await explicit Turn-17 authorization.

---

## 3. Operational Hygiene & Verification Log

- **Remote `jtl110gpu` Execution (`Python 3.11.15 / NumPy 1.26.4 / SciPy 1.12.0`)**: `774/774` tests PASSED (`466` core + `121` `v4/3` ladder + `187` `v4/2` ladder), `Turn14/15 --require-fix` PASS, `Turn16_Receipt_Replay.py` `215/215` exact rational PASS.
- **Tier-L Audit Convergence (`gpt-6.3-astra @ ultra`, read-only)**: 7 iterative rounds closing all Turn-17 / R2..R6 findings to **`VERDICT: TIER_L_AUDIT_PASS (0 P0, 0 P1)`** at `06cc3ffc4`.
- **HPC Live CARLA 0.9.15 Notes**: `Town06` & `Town15` shards (`42, 43, 64, 65` on `Discover-48`) required keeping UE4 render/RHI threads active during `load_world` (omitting `-no-rendering -norenderthread -norhithread`, still preserving `--no-rendering-rollout`, strict C99, and exact physics/CLI flags), completing cleanly on `node004` CPU in `404–495s` each with zero GPU usage (`102/102` shards, `4,896/4,896` PASS cells).
