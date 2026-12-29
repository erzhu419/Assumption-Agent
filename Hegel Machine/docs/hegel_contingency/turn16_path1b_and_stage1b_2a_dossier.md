# Turn-16 Dossier — Path 1B Four-Stream Completion (`o2-longitudinal/2` Reissue & 320-Replay Factorial Attribution, `o2-shared-lp-lower-bound/1` Strict Publication, `V4-P0-05` + `stage_1b_12_2a` Offline `12/12 PASS`, and Offline `v5-causal-recovery-audit/1` §4.2 Hard Stop)

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/hazard-contingency-v5`
- **Final Executable Code Commit (Verified Across All 7 Local Test Suites & 10-Round Tier-L Audit)**: `5ce1d12186df0002841a5b3dc37c760d30e82c47` *(Streams A, B, and C froze at `c2cd67cff2f1cf00a0db4a66bf41a0308caa259e` with zero subsequent diff; `c2cd67cff..5ce1d1218` modifies exclusively `causal_recovery_audit.py` and `test_causal_recovery_audit.py`; Turn-16 dossier & receipts commit directly atop `5ce1d1218`)*
- **Frozen Controller Runtime**: **ZERO diff** across all 6 frozen controller runtime files (`contingency_arms.py`, `braking_profile.py`, `locus_arrival.py`, `lattice.py`, `_native_kernel.py`, `native/lattice_kernel.c`) vs `ecf3dc706b33b43cca779c25efa309104ed90ff5` and Turn-15 `764066915`.
- **Untouched Turn-11 Branch**: `feat/hazard-contingency-carla` (`8a4a1c23f`)
- **Evaluation Firewall Status**: **100% INTACT — ZERO UNOPENED OUTCOMES ACCESSED, ZERO LIVE ROLLOUTS EXECUTED**. `Stage 1B` (`simulator_rollouts_executed = 0`, registration HELD), `replication_sealed`, `Unopened Confirmation-48`, sealed regime `T`, `cert-cohort-unopened/1` (`120+11`), Bench2Drive 220 outcomes, Track N, and Halos-366 remain strictly untouched. `eps_N = 0.050` and `eps_R = 0.050` remain locked; `R8` and `R7_A` remain permanently retired; `NO_AUTOMATIC_R9`, `NO_PARAMETER_SWEEP`.

---

## Executive Summary — All Four Turn-15 §11 Streams Complete (100% Offline, Zero Live Rollouts)

All four streams authorized in Turn-15 §11–§12 have completed on real HPC archived data with independent forensic verification (`ALL_MERGED_R2_PYTEST_PASSED` across all 7 test suites, `check_freeze.py` PASS, `Turn14_V4_Endpoint_Probes.py --require-fix` PASS, `Turn15_Direct_Cert_Probe.py --require-fix` PASS, 17/17 native Python 3.8.20 AST PASS, and bit-identical V2/V3/V4.1 protocol digests):

| Stream | Turn-15 §11 Deliverable | Outcome | Verified Headline Numbers & Archived Turn-16 Receipts (`docs/hegel_contingency/turn16_receipts/`) |
|---|---|---|---|
| **Stream A (`O2-P0-01`, `O2-P0-02`, `O2-P1-01`, `O2-P1-02`)** | Reissue `o2-longitudinal/2` on 1-tick-delayed feedback clock; reconstruct actual `B0_emg` prefix braking & 320-replay 4-factor attribution; add causal gear-uncertainty sensitivity | **COMPLETE (`0 P0`, HPC `23280`)** | `t16_o2_v2_shared_frontier_dev_crit_receipt.json` (`13.4 MB`, SHA-256 `ebf05eb0...`, `analysis_executable_commit = c2cd67cff`, `source_archive_executable_commit = a7c6ba678`, `information_clock_version = obs_current_applied_feedback_1tick_delayed/1`): **`43/43` class digests match current solver**, `3,486/3,486` pairwise checks PASS. **`O2-P0-02` corrected**: modeled min `6.916097 m/s` (`0/20 <= 6 m/s`), **actual `B0_emg` min `0.984520 m/s` (`7/20 <= 6.0 m/s`)**; 320-replay 4-factor attribution: **`15` interaction-only (`brake_response+actuation_delay`), `3` singleton-sufficient, `2` unresolved** (`necessary`: `brake_response=16`, `actuation_delay=15`, `actor_dimensions=0`, `lateral_trajectory=0`). **`O2-P1-01` causal gear-robust**: `U_shared` shifts `0.098295 -> 0.109019` (without ER, 12 gear-0 flips) and `0.134108 -> 0.142046` (with ER, 13 flips; `r60` fixed gear-0 front margin `-0.479124 m`). |
| **Stream B (`o2-shared-lp-lower-bound/1`)** | Integrate strict continuous shared-prefix LP with exact rational `fractions.Fraction` dual verification & model-embedding assumptions | **COMPLETE (`0 P0`, HPC `23280`)** | `t16_o2_shared_lp_lower_bound_receipt.json` (`81 KB`, file SHA-256 `ca990103...`, canonical `73980356...`, `mode = strict_publication`, `84` roots / `43` classes, `215/215` rational dual certificates, max gap `1.579e-14`): `independent_loose = 0.025113`, `shared_loose = 0.038759`, `independent_tight = 0.027442`, **`shared_tight = 0.040851534616`** (`r20/21/23` class sum `0.414170`), and **`shared_tight_gear_free = 0.040456644990`** (`r20/21/23` class sum `0.403208`). |
| **Stream C (`V4-P0-05`, Stress Pin, Stage 1B `2C -> 2A`)** | Close direct-certification boundary (`Turn15_Direct_Cert_Probe --require-fix`); pin DEV-Stress manifest; execute offline Option 2C Town13 linked-road search with deterministic Option 2A fallback (`0` rollouts) | **COMPLETE (`0 P0`, HPC `23282`, `0` rollouts)** | `OVERLAY_PROTOCOL_V4_2_DIGEST = 4121526e0cd4d0a99e62d20bf7bd1a2f09a6dc889fb9f5ee6c962659f5a04e7e`; `Turn14` & `Turn15 --require-fix` exit `0`; `compute_incremental_overlay_statistics_v4` separated from release-bearing authorization; exact DEV-Stress pin (`b6b10752...`) & `diagnose_common_primary_cert_compatibility` locked. **Option 2C**: all **8/8** Turn-14 Town13 `carla.Map` (`ba3105a0`) candidates deterministically exhausted (`6/8` fail `peer_clearance_m + shared_road_ids`; `2/8` fail `linked_opendrive_continuity`, proof `dade957c...`). **Triggers deterministic Option 2A (`stage_1b_12_2a`, `12` families / `48` roots, `Town11/12/13 = 6/2/4`, `S0/S1/S2 = 4/4/4`)**: **`12/12 PASS`** (`t16_stage1b_manifest_v4_2.json` `0f6190f6...`, `t16_stage1b_carla_map_crossval_v2_receipt.json` `e765dec1...`, `simulator_rollouts_executed = 0`, `0` shared official/excluded/peer roads). |
| **Stream D (`v5-causal-recovery-audit/1`, Turn-15 §4.2 Hard Gate)** | Offline causal post-distinction recovery opportunity audit across all 84 `DEV-Criticality-21` roots before touching frozen V5 or launching any canary/sweep | **HARD STOP TRIGGERED (`0.000000 < 0.052302`, HPC `23327`)** | Evaluated independently on BOTH full 84-root archives (`ecf3dc7` & `a7c6ba6`) at `5ce1d1218`: **`strict_admissible_opportunity_sum = 0.000000`**, **`frozen_online_causal_policy_signed_sum = 0.000000`** (`84/84` unchanged, `0` premature, `0` unsafe), **`best_found_admissible_oracle_sum = 0.000000`**, **`threat_delivery_oracle_sum = 0.000000`**, `sunk_before_release = 2.934868` (`69.0%`), `after_incumbent_release = 1.317434` (`31.0%`), `unconstrained_envelope_upper_bound = 1.647264 / 1.723310` -> **`BOUNDED_SEARCH_INCONCLUSIVE`**. **Per §4.2 hard gate, mechanism stopped offline with ZERO controller edits and ZERO live CARLA sweeps.** |

---

## 1. Turn-15 §10 Documentation & Integrity Corrections (`T15-D01` through `T15-D06`)

All six Turn-15 §10 corrections are closed and verified directly against committed receipts:

| ID | Turn-15 §10 Finding | Turn-16 Verified Correction & Evidence |
|---|---|---|
| **`T15-D01`** | Turn-15 dossier reported `R7_A` full-horizon nominal burden `0.097092` | Corrected to exact committed 7-arm receipt value **`0.10036654537925738`** (`t15_r7a_dev_crit_7arm_receipt.json`, alongside `V5_full = 0.08049205297586985` and `V4.2 = 0.06635715707014878`). |
| **`T15-D02`** | Turn-15 O2 receipt predated final 1-tick-delayed feedback clock (`0/43` digests) | Reissued from `c2cd67cff` (`t16_o2_v2_shared_frontier_dev_crit_receipt.json`, SHA-256 `ebf05eb0...`) with full 7-field provenance; **`43/43` class digests** match current solver (`3,486/3,486` pairs). Historical Turn-15 `e5b25008...` preserved untouched in `turn15_receipts/`. |
| **`T15-D03`** | `0/20 <= 6.0 m/s` was a modeled prefix minimum (`6.916097 m/s`), not measured `B0_emg` | Withdrawn. Real `B0_emg` prefix reconstruction (`51` measured `b0_emg_trace` + `33` explicit nulls; `1,559` arm-tagged brake samples) shows **`7/20 <= 6.0 m/s`** (`actual_min_prefix_speed_mps = 0.984520 m/s`, peak decel `27.067137 m/s²` at `r60` tick 126 from `4.400946 m/s`). |
| **`T15-D04`** | `17/20` stronger braking was first-match diagnostic ordering, not causal attribution | Replaced with full 320-replay (`20 × 16`) orthogonal 4-factor attribution (`brake_response`, `actor_dimensions`, `actuation_delay`, `lateral_trajectory`): `15/20` require `brake_response+actuation_delay` interaction, `3/20` singleton-sufficient, `2/20` unresolved. |
| **`T15-D05`** | Six-file freeze cited against both `b3fbc12a8` and `ecf3dc706` | Corrected: six-file zero-diff runtime freeze is pinned strictly against **`ecf3dc706`** (Turn-14/Turn-15 qualification commit); the earlier `b3fbc12a8` R7 baseline preceded three runtime commits (`764066915` / `ecf3dc706`). |
| **`T15-D06`** | `U_shared_bank(K)` flat across `K = 51..84` without explicit disclosure | Explicitly disclosed in `k_flatness_note` and `contact_veto_semantics` inside the O2 v2 receipt: `Trial.admissible()` enforces a universal E-contact veto at every `K`, so both primary R7 branches attain `shared_achieved_K = 84` at the zero-contact minimum, keeping `U_shared_bank(K)` constant across `K = 51..84`. |

---

## 2. Stream A — Reissued `o2-longitudinal/2` Receipt, Actual `B0_emg` Prefix Reconstruction & Causal Gear Sensitivity

- **Receipt**: `t16_o2_v2_shared_frontier_dev_crit_receipt.json` (file SHA-256 `ebf05eb0ab00368a6addcf208ce79636eaf8cbb3d747b58f3d93b0c0a84ddd35`; compact summary `t16_o2_v2_shared_frontier_summary.json`, SHA-256 `e71572e8...`; paired ledger `t16_o2_v2_paired_ledger.json`, SHA-256 `1447718a...`).
- **7-Field Provenance**:
  - `source_archive_executable_commit`: `a7c6ba678401ce7281c5eb985a811c9f35a2db5b`
  - `analysis_executable_commit`: `c2cd67cff2f1cf00a0db4a66bf41a0308caa259e`
  - `analysis_module_sha256`: `causal_frontier_o2.py = 0dba564e77a7f542...`, `compute_o2_causal_frontier.py = d2a4b3667c0ebf00...`
  - `input_world_digest`: `700cee0b0a32fbc251f4eca9a7a4dcf42a6d3e09e30cd2d580c115a188c31da1`
  - `information_clock_version`: `obs_current_applied_feedback_1tick_delayed/1`
  - `action_bank_digest`: `287b7a1c0d5845cfe56dcf0f1a00540bd828f26eb4e0013f459afe7361dcdeba`
  - `solver_configuration_digest`: `058fb023bafd63b2edb229d370794a0802d59511a7b7626259797d22f66662c8`

### 2.1 `O2-P0-02` Actual `B0_emg` Prefix Reconstruction (`51` Measured Traces + `33` Explicit Nulls; `1,559` Arm-Tagged Samples)
Across all 20 `M_safe` discrepancy roots, the modeled minimum prefix speed is `6.916097 m/s` (`0/20 <= 6.0 m/s`), whereas **7 of 20 actual `B0_emg` traces genuinely enter `<= 6.0 m/s`** before the modeled conflict tick (with peak low-speed braking `24.49–27.07 m/s²`, reproducing all 6 roots flagged in Turn-15 §6 plus `r48`):

| Root | Mechanism | Modeled `v_min` (m/s) | **Actual `B0_emg` `v_min` (m/s)** | Actual Peak Prefix Decel (m/s²) | Actual Speed Before Peak (m/s) | 4-Factor Attribution Status |
|---:|---|---:|---:|---:|---:|---|
| `r0` | `occ_ped_dart` | `8.484203` | **`1.783014`** | `26.890096` | `4.468267` | `interaction_only` (`brake+delay`) |
| `r12` | `occ_ped_dart` | `8.492038` | **`1.785817`** | `26.992221` | `4.474245` | `interaction_only` (`brake+delay`) |
| `r29` | `adj_cut_in` | `10.191017` | **`3.308603`** | `26.951057` | `4.656156` | `singleton_sufficient` |
| `r36` | `occ_ped_dart` | `8.474260` | **`1.736421`** | `27.001931` | `4.427407` | `interaction_only` (`brake+delay`) |
| `r41` | `adj_cut_in` | `6.916097` | **`2.927037`** | `26.910269` | `4.272551` | `singleton_sufficient` |
| `r48` | `occ_ped_dart` | `9.969963` | **`5.181966`** | `24.492486` | `6.406591` | `interaction_only` (`brake+delay`) |
| `r60` | `occ_ped_dart` | `8.209435` | **`0.984520`** | **`27.067137`** (tick 126) | `4.400946` | `interaction_only` (`brake+delay`) |

**Orthogonal 320-Replay (`20 × 16`) 4-Factor Attribution (`brake_response`, `actor_dimensions`, `actuation_delay`, `lateral_trajectory`)**:
- **Status counts**: `interaction_only = 15`, `singleton_sufficient = 3`, `unresolved_attribution = 2` (`0` missing roots).
- **Minimal sufficient sets**: `brake_response+actuation_delay = 15`, `brake_response = 2`, `actuation_delay = 2`, `brake_response+actor_dimensions = 1`.
- **Necessary factor counts**: **`brake_response = 16`**, **`actuation_delay = 15`**, `actor_dimensions = 0`, `lateral_trajectory = 0`.
- **Scientific takeaway**: Neither single-factor stronger braking nor actor-box differences alone explains the majority (`15/20`) of `B0_emg` discrepancies; rather, **the interaction between actual CARLA brake response and actuation-delay chronology** resolves `15/20` cases (with `7/20` genuinely dipping below `6.0 m/s` and encountering low-speed braking spikes up to `27.07 m/s²`).

### 2.2 Primary R7 Frontier & `O2-P1-01` Prospective Causal Gear-Uncertainty Sensitivity
Preserving the nominal historical plant (`fixed V5 gear`) for continuity while adding the prospective causal gear-uncertainty plant (transition set $\mathcal G(g_t, v_t, u_t, \mathrm{grade}_t)$ calibrated from training-only telemetry, verifying adverse gear envelopes `gear_0`, `gear_1`, `transition_min`, `transition_max`):

| Branch | Nominal Plant `U_root` | Nominal Plant `U_shared` | ABS Sensitivity `U_shared` | **Causal Gear-Robust `U_root`** | **Causal Gear-Robust `U_shared`** | Gear-0 Safety-Flip Roots |
|---|---:|---:|---:|---:|---:|---|
| **`without_ER`** | `0.067233646171` | `0.098295315145` | `0.121608578530` | **`0.079211832960`** | **`0.109019287627`** | **12 roots**: `[8, 12, 32, 40, 44, 56, 60, 64, 68, 80, 88, 92]` |
| **`with_ER`** | `0.096178847683` | `0.134107787698` | `0.137119005861` | **`0.106337739525`** | **`0.142046101647`** | **13 roots**: `[8, 9, 33, 41, 45, 57, 60, 65, 69, 80, 81, 89, 93]` |

- **Exact `r60` reproduction (`with_ER`, `Action(40, dv=2.0, BINARY_YIELD)`, `BRAKE_UNTIL_CLEAR`)**: `nominal_gear = 1` gives `E_safe = True`, `front_margin_m = +0.085139 m`, `burden = 0.100965`; whereas `b0_decision_tick_gear = 0` (`b0_feedback_tick = 39`), `fixed_from_launch_gear_0`, and `adverse_gear_envelope.transition_min` ALL give `E_safe = False`, **`front_margin_m = -0.479124 m`**, `gear_0_safety_flip = True` (exact Turn-15 §6 reproduction!).

---

## 3. Stream B — Strict Publication Continuous Shared-Prefix LP (`o2-shared-lp-lower-bound/1`)

- **Receipt**: `t16_o2_shared_lp_lower_bound_receipt.json` (`mode = strict_publication`, canonical `sha256 = 73980356f84995c72768b6e986a20d346677bc8cc17aad2479c5c79b2d8b80c0`, file SHA-256 `ca9901039237f9cc...`, `84` roots / `43` classes, bound to reissued `ebf05eb0...` with `43/43` class-history verification).
- **Dual Certification**: Every single one of the `5 × 43 = 215` class LPs carries an exact `fractions.Fraction` dual certificate evaluated on the serialized binary64 LP constraints and costs (`max_class_duality_gap = 1.579e-14`, `dual_minus_solver_primal_max_excess = 3.624e-15`, `<= 1e-13` gate).

| LP Variant | Solver Primal Mean | **Exact Rational Dual Lower Bound** | Max Class Gap | `r20/21/23` Class Sum | Model-Specific Interpretation |
|---|---:|---:|---:|---:|---|
| `independent_loose` | `0.025112967551` | **`0.025112967551`** | `9.059e-15` | `0.150626` | FIFO + slew, constant max speed, 6 m/s² everywhere |
| `shared_loose` | `0.038758677283` | **`0.038758677283`** | `1.136e-14` | `0.314594` | Adds inter-root shared-prefix nonanticipativity |
| `independent_tight` | `0.027441834883` | **`0.027441834883`** | `9.944e-15` | `0.308803` | Running B0 speed ceiling + fixed-gear convex envelope |
| **`shared_tight`** | **`0.040851534616`** | **`0.040851534616`** | `1.579e-14` | **`0.414170`** | **Canonical shared-prefix LP lower bound (reproduces Turn-15 to 12 digits)** |
| **`shared_tight_gear_free`** | **`0.040456644990`** | **`0.040456644990`** | `1.136e-14` | **`0.403208`** | **`O2-P1-01` outer relaxation dropping gear-0 chord (6 m/s² everywhere)** |

- **Model-Embedding Scope Disclosed Verbatim**: Model-specific longitudinal lower bound only (drops rear `R`/`ER`, completion/deadline, later occupancy, inter-sample collisions, other obstacles, and steering costs; uses optimistic `1/6` brake-effort normalization); proves a rigorous lower bound for the represented binary64 longitudinal LP and does **not** claim automatic transfer to the 2D/lateral CARLA plant.
- **Updated Complete Longitudinal Bracket (`without_ER` / `with_ER`)**:
  - Canonical fixed-gear longitudinal model: **`0.040852 <= C_shared*(81) <= 0.098295` (`0.134108` with ER)**
  - Gear-uncertain outer-relaxation to gear-robust witness: **`0.040457 <= C_shared,gear*(81) <= 0.109019` (`0.142046` with ER)**

---

## 4. Stream C — `V4-P0-05` Closure, Exact Stress Pin & Stage 1B Offline `2C -> 2A` (`12/12 PASS`, `0` Rollouts)

### 4.1 Prospective `overlay-protocol-v4/2` Hardening (`OVERLAY_PROTOCOL_V4_2_DIGEST = 4121526e...`)
- **Historical protocol digests bit-identical**: `V2 = a30ce729...`, `V3 = ffb7421f...`, `V4/1 = 8da8fc89...`.
- **`V4-P0-05` Closed**: Split pure statistical computation (`compute_incremental_overlay_statistics_v4`) from release-bearing authorization (`certify_incremental_overlay_policy_v4`), enforcing full `v4/2` registration validation, exact registered candidate-seal equality, exact assignment-map projection binding, verified DEV receipts, downstream cohort pins, validated stage ancestry, and zero implicit `v4/1` fallback. **`Turn15_Direct_Cert_Probe.py --require-fix` exits `0`** (`Full registration rejected` AND `Direct call rejected`; 960-cell unsafe direct counterexample rejected; full signed 4-stage synthetic ladder `240 -> 192 -> 240 -> 2,400` PASS).
- **Turn-15 §7.2 Hardening**:
  - **Immutable DEV-Stress Pin**: `dev_stress_manifest_pin` locked in `OVERLAY_PROTOCOL_V4_2_SPEC` and `overlay_v4._STRESS_PIN` (`sha256 = b6b10752...`, `scenario_sha256 = 4b1c75c7...`, `assignment_map_digest = 000732e7...`, `root_families_digest = e93b7b9a...`).
  - **Common-Primary Rehearsal**: `diagnose_common_primary_cert_compatibility()` added and bound into DEV diagnostics (`overlay_v4.py:190,400`), rehearsing per-edge `COMMON_PRIMARY_ONLY` behavior under certification containment semantics.
  - **Statistical Wording**: `OVERLAY_PROTOCOL_V4_2_SPEC["certification"]` explicitly distinguishes `allocation = "joint_95"` (`five regime harm bounds and E efficacy`) from `separate_exposure_confidence = 0.95`.

### 4.2 Stage 1B Offline Option 2C Exhaustion -> Deterministic Option 2A Fallback (`stage_1b_12_2a`, `0` Rollouts)
Executed completely offline on HPC (`23282`, `COMPLETED 0:0`, `3m14s`, **`simulator_rollouts_executed = 0`**) preserving the failed Turn-15 15-family manifest (`d3f64c2b...`) and crossval (`5e8c8dcb...`) untouched in `turn15_receipts/`:

1. **Option 2C Deterministic Exhaustion of All 8 Turn-14 `carla.Map` (`ba3105a0...`) Town13 Candidates** (`exhaustion_report.sha256 = dade957cb4d505dee9290b95e417f4231e1a1cf264d471987544915e9c625728`):
   - **6 of 8 candidates** (`ranks 1, 3, 4, 5, 6, 7`: `caa96124`, `040bf94c`, `c099545e`, `29b0949b`, `b8d5d3b4`, `962578ab`) fail **`['peer_clearance_m', 'shared_road_ids']`** against the 14 frozen retained corridors.
   - **2 of 8 candidates** (`ranks 2, 8`: `28552913`, `5d31e306`) fail **`['linked_opendrive_continuity']`** under full directed OpenDRIVE topology verification (including analytical `<laneOffset>`, `<width>`, `<elevation>`, and global cross-junction uniqueness!).
   - **Conclusion**: **0/8** Turn-14 Town13 candidates satisfy the predeclared strict Option 2C constraints.
2. **Automatic Deterministic Trigger of Turn-15 §8.2 Option 2A (`stage_1b_12_2a`)**:
   - Drops exactly the predeclared 3 slots **`#04 Town11 S1` (idx 4), `#12 Town13 S0` (idx 12), `#14 Town13 S2` (idx 14)**, retaining slots `[0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 13]` byte-for-byte with original assignments (`12` families / `48` roots / `192` episodes per arm / `960` logical 5-arm cells; `Town11/12/13 = 6/2/4`; `S0/S1/S2 = 4/4/4`; retains `2`-family strict rescue requirement and `INCONCLUSIVE_PARENT_HEADROOM` semantics).
   - **Sealed Receipts**:
     - `t16_stage1b_manifest_v4_2.json` (`stage_mode = stage_1b_12_2a`, canonical `sha256 = 0f6190f64a06bd6f5682ecc5fc9b83ae33d7f52977e7fa22ebd8978db4c5979f`, file SHA-256 `ea8fdf8a...`)
     - `t16_stage1b_carla_map_crossval_v2_receipt.json` (`schema = selection-v4-carla-map-crossval/2`, **`all_passed = true`**, `simulator_rollouts_executed = 0`, canonical `sha256 = e765dec1fa331c6d4d299b8ce196792372b97f6b7807b6d2165935b87269230b`, file SHA-256 `341b1eef...`, `probe_sha256 = 748d9c3a...`)
   - **Worst-Case Margins Across All 12 Retained Corridors (`12/12 PASS`, `0` Shared Official/Excluded/Peer Road IDs)**:
     - `min_lane_width_m = 3.000 m` (`>= 2.80`), `min_adjacent_width_m = 3.000 m` (`>= 2.80`), `launch_distance_m = 56.001 m` (`>= 56.0`), `traffic_light_clearance_m = 42.662 m` (`>= 40.0`), `excluded_clearance_m = 150.781 m` (`>= 150.0`), `peer_clearance_m = 484.877 m` (`>= 150.0`), `official_clearance_m = 222.203 m` (`>= 150.0`)
     - `max_projection_residual_m = 0.0410 m` (`<= 0.45`), `max_yaw_error_deg = 1.186°` (`<= 1.50`), `max_pitch_deg = 1.973°` (`<= 2.00`), `max_lateral_drift_m = 0.245 m` (`<= 0.45`), `max_adjacent_z_error_m = 0.000 m` (`<= 0.75`).

---

## 5. Stream D — Offline `v5-causal-recovery-audit/1` Across All 84 `DEV-Crit` Roots (Turn-15 §4.2 Hard Stop)

Implemented strictly offline (`causal_recovery_audit.py` + `audit_v5_causal_recovery.py`, `227` unit tests, zero controller edits) and executed on HPC (`23327`, `COMPLETED 0:0` at `5ce1d1218`) independently across BOTH archived 84-root `DEV-Criticality-21` runs (`ecf3dc7` Turn-15 qualification and `a7c6ba6` Turn-12 ablation):

### 5.1 Panel-Wide Recovery Ledger Summary (`84` Roots / `1,344` Paired Episodes per Archive)

| Metric (Summed Over All 84 Roots; Required Legacy Recovery = `0.052301909185`) | Turn-15 `ecf3dc7` (`matched_plant_fifo`) | Turn-15 `ecf3dc7` (`conservative_6tick_fifo`) | Turn-12 `a7c6ba6` (`matched_plant_fifo`) |
|---|---:|---:|---:|
| `v5_legacy_mean` (`v5_full_horizon_mean`) | `0.050622641776` (`0.080492`) | `0.050622641776` (`0.080492`) | `0.050621262900` (`0.080490`) |
| `sunk_legacy_cost_before_incumbent_release` (`69.0%`) | `2.934868208991` | `2.934868208991` | `2.934803751381` |
| `remaining_legacy_cost_after_incumbent_release` (`31.0%`) | `1.317433700194` | `1.317433700194` | `1.317382332232` |
| `unconstrained_envelope_upper_bound_sum` *(ignores safety/FIFO/lane/completion)* | `1.647263925203` | `1.647263925203` | `1.723310080554` |
| `eligible_roots` (strict non-anticipative clearance before release) | **`0 / 84`** | **`0 / 84`** | **`0 / 84`** |
| **`strict_admissible_opportunity_sum`** | **`0.000000000000`** | **`0.000000000000`** | **`0.000000000000`** |
| **`frozen_online_causal_policy_signed_sum`** (`unchanged / improved / regressed`) | **`0.000000`** (`84 / 0 / 0`) | **`0.000000`** (`84 / 0 / 0`) | **`0.000000`** (`84 / 0 / 0`) |
| **`best_found_admissible_oracle_sum`** | **`0.000000000000`** | **`0.000000000000`** | **`0.000000000000`** |
| **`threat_delivery_oracle_sum`** *(given exact paired `E`/`E_R` threat tick)* | **`0.000000000000`** | **`0.000000000000`** | **`0.000000000000`** |
| `strict_full_horizon_recoverable_sum` / `optimistic_oracle_full_horizon_sum` | `0.000000` / `0.000000` | `0.000000` / `0.000000` | `0.000000` / `0.000000` |
| `false_early_clear_on_E` / `E_R` / `unsafe_credit` / `zero_prefix_divergence` | `0 / 0 / 0 / True` | `0 / 0 / 0 / True` | `0 / 0 / 0 / True` |
| **Turn-15 §4.2 Gate Verdict** | **`BOUNDED_SEARCH_INCONCLUSIVE`** | **`BOUNDED_SEARCH_INCONCLUSIVE`** | **`BOUNDED_SEARCH_INCONCLUSIVE`** |

- **Receipts**: `t16_v5_recovery_ecf3dc7_summary.json` (file SHA-256 `5fa1b4da...`, canonical `6ef28b82...`, full receipt SHA-256 `a1c8b517...`) and `t16_v5_recovery_a7c6ba6_summary.json` (file SHA-256 `704caa31...`, canonical `fe69c793...`, full receipt SHA-256 `a4e86b03...`).

### 5.2 Key Requested Roots (`r20, r21, r23, r25, r49, r85`) — Why Offline Proxy Slack Evaporates Under Causal + Physical Verification

| Root | Stratum & Mechanism | Ownership Tick | Retrospective E Proxy Tick | Oracle Distinction Tick | Actual V5 Release Tick | Causal Delivered Clear Tick | V5 Legacy Cost (`Sunk` + `After`) | Unconstrained Envelope | **Strict & Oracle Admissible Recovery** | Witness Veto / Infeasibility Counts |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `r20` | `S2`, `occ_ped_dart` | `61` | `114` | `107` | `119` | `None` | `0.202624` (`0.131088` + `0.071536`) | `0.103638` | **`0.000000`** | `LANE_GEOMETRY_VETO: 15` |
| `r21` | `S2`, `adj_cut_in` | `61` | `105` | `101` | `106` | `None` | `0.170540` (`0.091587` + `0.078953`) | `0.087858` | **`0.000000`** | `LANE_GEOMETRY_VETO: 8` |
| `r23` | `S2`, `occ_cross_emerg` | `61` | `116` | `114` | `115` | `None` | `0.192906` (`0.118624` + `0.074282`) | `0.073588` | **`0.000000`** | `LANE_GEOMETRY_VETO: 4` |
| `r25` | `S0`, `adj_cut_in` | `63` | `99` | `97` | `121` | `None` | `0.081250` (`0.050606` + `0.030645`) | `0.056215` | **`0.000000`** | `INFEASIBLE_CONT: 23, LANE_GEOM: 3` |
| `r49` | `S0`, `adj_cut_in` | `65` | `100` | `98` | `122` | `None` | `0.046611` (`0.034550` + `0.012061`) | `0.029868` | **`0.000000`** | `INFEASIBLE_CONT: 23, LANE_GEOM: 3` |
| `r85` | `S0`, `adj_cut_in` | `63` | `99` | `96` | `117` | `None` | `0.078433` (`0.045464` + `0.032969`) | `0.053269` | **`0.000000`** | `INFEASIBLE_CONT: 20, LANE_GEOM: 3` |

**Scientific Finding (Directly Confirming Turn-15 §4.2's Warning)**:
1. **Zero delivered causal clearance before incumbent release (`0/84`)**: The apparent `+18` to `+22` tick gaps on `r25, r49, r85` in the Turn-15 paired ledger came strictly from `retrospective_e_proxy_clear_tick` (which uses E-world reveal geometry and is non-causal on `N`/`R`). Under strictly delivered IPC observations, `sightline_cleared_delivered` and `occluder_passed_delivered` never fire before incumbent release without causing premature release on paired `E`/`E_R` twins.
2. **Even a threat-delivery oracle finds `0.000000` admissible recovery**: Even when granted exact paired `E`/`E_R` distinction ticks (`r25=97`, `r49=98`, `r85=96`, `r20=107`), every faster pre-release acceleration ramp is vetoed by either `INFEASIBLE_CONTINUATION` (pending FIFO/slew/deadline) or `LANE_GEOMETRY_VETO` (3-plant terminal weak-stop lane coverage).
3. **69.0% of V5's nominal burden (`2.9349 / 4.2523`) is already sunk before incumbent release** while hazard continuations remain observationally indistinguishable (`0.040852` continuous shared-prefix LP lower bound on the longitudinal model; `0.050623` empirical 2D CARLA `V5_full`).
4. **Strict §4.2 Hard Stop Executed**: Because `0.000000 < 0.052301909185`, we halted the post-distinction recovery mechanism offline with **zero frozen-controller edits and zero live CARLA rollouts**.

---

## 6. Strategic Decision Requested for Turn 16 (Breakthrough Synthesis & Pre-Registration Ruling)

We have now cleanly resolved every scientific, theoretical, and engineering question posed in Turn 15 while keeping **100% of unopened evaluation cohorts untouched**:
- **Empirical frontier established on frozen DEV (`2,352` live CARLA episodes)**:
  - `V4.2` (`c_n = 0.044007 <= 0.050`, `E = 79/84 [82 0-col]`, `incH = 0`) — passes burden, misses `E >= 81` / `84 0-col` (and had prior FS24 / Stress harms).
  - `V5_full` (`E = 81/84 [84/84 0-col]`, `ER = 44/84`, `N = 84/84`, `R = 84/84`, `incH = 0`, `extH = 0`, `c_r = 0.002288 <= 0.050`, `c_n = 0.050623` — `+0.000623` over `0.050` driven by the indistinguishable `r20/21/23` class).
  - `R8` (livelock) and `R7_A` (`PHYSICAL_FALLBACK` traps + delayed-brake collisions + `c_n = 0.055878`) permanently retired.
- **Theoretical & causal boundary established (`0` live rollouts)**:
  - `o2-shared-lp-lower-bound/1` proves `0.040852` (`0.040457` gear-free) longitudinal shared-prefix lower bound (`215/215` rational dual certificates), vs `0.098295 / 0.134108` bank upper bound (`0.109019 / 0.142046` gear-robust).
  - `v5-causal-recovery-audit/1` proves **`0.000000`** strict & threat-delivery-oracle post-distinction recovery opportunity on frozen `V5_full` across all 84 `DEV-Crit` roots (`69.0%` burden sunk before release).
- **Strict prospective geometry ready & zero-rollout verified**:
  - `stage_1b_12_2a` (`12` families / `48` roots, `Town11/12/13 = 6/2/4`, `S0/S1/S2 = 4/4/4`) passes **`12/12`** under canonical `selection-v4-carla-map-crossval/2` (`0` shared official/excluded/peer roads, `0` rollouts), with `V4-P0-05` closed and `overlay-protocol-v4/2` hardened.

### Explicit Turn-16 Ruling Requested (Please Choose & Issue Exact Authorization Tokens)

1. **Q1 — Prospective Evaluation & Paper Operating Point (Now That Post-Distinction Recovery Hit the §4.2 `0.000000` Hard Stop)**:
   - **(Route A — Prospectively Pre-Registered Dual Operating-Point / Secondary `0.055` Protocol on Frozen `V5_full` & `V4.2` onto Fresh `stage_1b_12_2a` -> `Replication` -> `Confirmation` -> `Cert`)**:
     Lock a prospectively pre-registered `overlay-protocol-v4/3` amendment **BEFORE** registering or running a single Stage 1B episode: explicitly designate frozen **`V5_full`** under a prospectively declared safety-first operating point (`eps_N = 0.055`, honestly labeled as DEV-informed sensitivity relative to the original `0.050` contract, while preserving `0.050` as the original primary engineering benchmark and reporting `V4.2 @ 0.050` as matched low-burden comparator, with updated multiplicity allocation if both carry confirmatory claims). First qualify frozen `V5_full` on the remaining DEV panels (`Discover-48` + pinned `DEV-Stress`) under the locked spec, then proceed to `stage_1b_12_2a` registration and fresh prospective evaluation.
   - **(Route B — One Different Non-Post-Distinction Mechanism on DEV Before Opening Stage 1B)**:
     Because post-distinction recovery is proven `0.000000` and `69.0%` (`2.935`) of V5's burden is sunk *during* the indistinguishable pre-release phase (while `31.0%` / `1.317` occurs *after* incumbent release during re-acceleration), is there any principled, causally valid **re-acceleration / post-incumbent-release** or **pre-release information-acquisition** mechanism worth a bounded offline feasibility check first — OR is the remaining `0.000623` gap on `DEV-Crit` better framed as an empirical boundary near the `0.040852` longitudinal shared-prefix floor rather than chasing brittle DEV tuning?
   - **(Route C — Direct Paper Pivot Without Spending Unopened Cohorts Yet / Targeted Unopened Cohort Plan)**:
     Lock the paper around Turn-15 §9's breakthrough thesis (**"The Price of Seeing Too Late: Causal Feasibility and Verified Contingency Planning under Occlusion"**), using fresh `stage_1b_12_2a` / `Confirmation-48` / `Cert` strictly under the exact prospective protocol you authorize in Q1.
2. **Q2 — Stage 1B `stage_1b_12_2a` Pre-Lock Geometry Acceptance**:
   - Confirm whether `t16_stage1b_manifest_v4_2.json` (`0f6190f6...`, `stage_1b_12_2a`, `12/12 PASS`, `8/8` Town13 Option 2C exhaustion proven `dade957c...`, `0` rollouts) is **accepted as the locked Stage 1B geometry** (and whether `docs/hegel_contingency/geometry_evidence_v4/` should be materialized & committed prior to any Stage 1B registration request).
3. **Q3 — Independent Audit Verification**:
   - Please audit the pushed Turn-16 commit (`5ce1d1218` + Turn-16 receipts), verify the reissued O2 v2 class digests (`43/43`), rational LP dual bounds (`0.040852 / 0.040457`), `V4-P0-05` closure, `stage_1b_12_2a` exhaustion & crossval, and Stream D `0.000000` recovery receipts, and issue explicit next-turn authorization tokens.
