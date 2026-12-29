# Turn-15 Dossier — Path 3 Four-Stream Completion (`R7_A` Full 84-Root `DEV-Crit` Hard Stop, `o2-longitudinal/2` Real-Trace Shared Frontier, `overlay-protocol-v4/2`, and Stage 1B Offline `carla.Map` Pre-Lock Audit)

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/hazard-contingency-v5`
- **Final Code Commit (Tier-L Verified)**: `7640669154979b0b3fece9851097816d189fda39` *(Turn-15 dossier & receipts commit directly atop this SHA; zero diff in all 6 frozen controller runtime files vs Turn-14 base `3e1c93446` and executable `ecf3dc706`)*
- **Untouched Turn-11 Branch**: `feat/hazard-contingency-carla` (`8a4a1c23f`)
- **Evaluation Firewall Status**: **100% INTACT — ZERO UNOPENED OUTCOMES ACCESSED**. `replication_sealed`, `Unopened Confirmation-48`, sealed regime `T`, `cert-cohort-unopened/1` (`120+11`), `Stage 1B` outcomes (`simulator_rollouts_executed = 0`), Bench2Drive 220 outcomes, Track N, and Halos-366 remain strictly unopened. Retired `Selection-16` and `Fresh Selection-24` remain permanently retired.

---

## Executive Summary (All Four Turn-14 §11 Streams Complete)

All four Turn-14 Path 3 streams have completed with independent real-HPC execution and multi-round `read-only` Codex `gpt-6.3-astra @ ultra` forensic sign-off (`P0 = 0`):

| Stream | Turn-14 §11 Objective | Outcome | Key Quantitative Evidence & Sealed Receipt |
|---|---|---|---|
| **Stream A (Live CARLA HPC)** | Frozen `R7_A` full 84-root `DEV-Criticality-21` 7-arm qualification (`ecf3dc706`, strict C99) | **`FAIL_DEV_CRIT_STOP` — `R7_A` RETIRED** (`NO_AUTOMATIC_R9`; zero `Discover-48`/`DEV-Stress` wasted) | `2,352/2,352` PASS (`100%` C99 `2686d011...`, `1` retained `B0/r24/E` timeout retry). **`R7_A`**: `E=78/84 (82 0-col), ER=44/84, R=82/84, incH=3, extH=3, lostT1=3, lostV5=3, c_n=0.055877740593, c_r=0.009563824377` — strictly dominated by **`V5_full`** (`E=81/84, 84 0-col, ER=44/84, R=84/84, incH=0, extH=0, c_n=0.050622641776`) and exceeds `0.050` by `+0.005878` (`+0.005255` worse than `V5_full`). **`V4.2`** passes `eps_N=0.050` (`E=79/84, 82 0-col, c_n=0.044006765380, incH=0, extH=0`). Receipt: `t15_r7a_dev_crit_7arm_receipt.json` (`sha256: d33fb528...`). |
| **Stream B (`o2-longitudinal/2` HPC Real Traces)** | Close `O2-F01..F04`, per-constraint attribution, and strictly-causal observation-conditioned shared-policy frontier `U_shared_bank(K)` | **COMPLETE on real 84-root CARLA DEV archive** (`0` negative physical reserves across `14,091,180` endpoints) | `510/510` v1 points & `324/324` witnesses preserved bit-identical. `20/20` real `B0_emg` `M_safe` traces: `0/20 <= 6 m/s` (`min = 6.916 m/s`), `18/20` persist at `fifo=0`, primary causes `17/20` stronger measured braking (median `8.03`, peak `27.07 m/s²`), `2/20` `fifo_sensitive`, `1/20` lateral clearance. `r7_a_honest_physics` (`43` causal classes, `I_t = (o_{0:t}, u_applied_{0:t-1}, m_t)`): **`U_shared_bank(81) = 0.098295` (without ER) / `0.134108` (with ER)** vs `U_root_bank = 0.067234 / 0.096179` & `L_relax(81) = 0.006691`; ABS sensitivity (`1,545` real samples / `84` cells): `0.121609 / 0.137119`. Receipt: `t15_o2_v2_shared_frontier_dev_crit_receipt.json` (`sha256: e5b25008...`) & compact `t15_o2_v2_shared_frontier_summary.json`. |
| **Stream C (`overlay-protocol-v4/2`)** | Close `V4-P0-01..04`, pass `Turn14_V4_Endpoint_Probes.py --require-fix`, and pass synthetic 4-stage signed chain | **ALL 4 BLOCKERS CLOSED + 4-Round Tier-L Hardened (`P0=0`)** | `OVERLAY_PROTOCOL_V4_2_DIGEST = 3a6df071eb42c1ada9fd16e48ffc593626a561f5c42cefa70337ef9d84757711`; `V2/V3 (ffb7421f...)/V4.1 (8da8fc89...)` bit-identical; `Turn14_V4_Endpoint_Probes.py --require-fix` exit 0; full-horizon symmetric-clipping FIFO attribution, producer-manifest + full decision-sidecar reconciliation, panel-wide `follower_cohort`, shared canonical `crossval/2` geometry validator across registration & direct certification (`240 -> 192 -> 240 -> 2,400` synthetic chain PASS). |
| **Stream D (Stage 1B Offline Geometry)** | Sealed pure-Python `.xodr` 15-family manifest + offline `carla.Map` cross-validation (`0` rollouts) | **COMPLETE + HONEST FAIL-CLOSED PRE-LOCK CATCH (`14/15`)** | `manifest_sha256 = d3f64c2b...`, `probe/2 = cd9b00e8...`, `crossval/2 wire = 5e8c8dcb...` (`canonical = 35125d2b...`), `simulator_rollouts_executed = 0`. **15/15** pass ALL physical geometry, `next(5.0)` (`<= 0.041 m`), yaw/pitch, lane width (`>= 3.00 m`), adjacent Z (`0.000 m`), S2 launch (`>= 56.001 m`), TL (`>= 40.26 m`), excluded (`>= 150.8 m`), peer (`>= 484.9 m`), and continuous official clearance (`>= 222.2 m`). **1/15 (`#04 Town11 S1`, `road_id=269`)** failed ONLY strict `shared_road_ids.official = [269]` (independently vertex-verified `0.0035 m`: `bench2drive220.xml` route `25424` occupies the southern end of `611.98 m` straight highway `road_id=269`, `266.98 m` away from `#04`). `overlay-protocol-v4/2` cleanly rejects this `14/15` receipt at registration. |

---

## 1. Stream A — Frozen `R7_A` Full 84-Root `DEV-Criticality-21` 7-Arm Live CARLA Qualification

### 1.1 Execution Provenance & Integrity
- **Executable commit**: `ecf3dc706b33b43cca779c25efa309104ed90ff5` (zero diff on all 6 controller runtime files from `b3fbc12a8` and `d0db1011a`).
- **Native backend**: `2,352 / 2,352` (`100%`) `c99_lattice_v1:strict_fail_closed` (`backend_seal_digest = 2686d011ea8ee441b7e34a1430400fe7566b24c387aefe4d2a28e8e2b8bc1e08`, `compiled_binary_sha256 = f0c0163b...`, `gcc 9.2.0 -O2 -fno-fast-math -ffp-contract=off`).
- **Policy uniqueness**: Exactly `1` distinct policy seal per arm across all 7 arms (`B0, B0_emg, B5, empty_v3_T1, V4.2, V5_full, R7_A`).
- **Operational accounting**: During initial Slurm array `23106` on `node002`, 24 shards exited in 15 s at bash startup (`fork: Resource temporarily unavailable` due to `pids.max` on `node002`); 1 shard (`23106_10`) wrote `1` retained non-PASS `FAIL` row (`B0`, `root_id=24`, `regime=E`, `attempt_uid=b3f0ad761a7e4629b0472ba6906dc310`, `RuntimeError: time-out of 180000ms`). All 24 affected shards were cleanly redistributed with `--resume` across `node001, node003..006` (jobs `23154..23158`), yielding `42/42` complete shards (`2,352` PASS + `1` retained `FAIL` row, `0` missing cells).
- **Cross-run reproducibility vs Turn-12 `a7c6ba6`**: On `V5_full`, `83/84` roots reproduced Turn-12 `a7c6ba6` `legacy_profile_burden` to `< 1e-6` (`Turn-12 mean = 0.050621262900` [summed overrun `0.052186083613`] vs `Turn-15 ecf3dc7 mean = 0.050622641776` [summed overrun `0.052301909185`], differing only on `r4` by `+0.000116`).

### 1.2 Complete 7-Arm Results on 84-Root `DEV-Criticality-21`

| Arm | `E` Safe (`0-col`) | `S0 / S1 / S2` `E` | `E_R` Safe | `N` Safe | `R` Safe | Mean `c_n` (`legacy_profile`, unrounded) | Mean `full_n` | Mean `c_r` (unrounded) | `incH / extH / lostT1 / lostV5 / lostB5` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `B0` | `34/84` (`34`) | `16/28, 9/24, 9/32` | `34/84` | `84/84` | `84/84` | `0.000000000000` | `0.000000` | `0.000000000000` | `0 / 26 / 43 / 47 / 16` |
| `B0_emg` | `51/84` (`52`) | `24/28, 11/24, 16/32` | `43/84` | `84/84` | `84/84` | `0.000086856230` | `0.000087` | `0.000086856230` | `0 / 0 / 26 / 30 / 7` |
| `B5` | `49/84` (`49`) | `19/28, 14/24, 16/32` | `49/84` | `84/84` | `84/84` | `0.033809392963` | `0.041205` | `0.015227463677` | `1 / 9 / 28 / 32 / 0` |
| `empty_v3_T1` | `77/84` (`78`) | `28/28, 19/24, 30/32` | `43/84` | `84/84` | `84/84` | `0.039558350557` | `0.052069` | `0.000651135021` | `0 / 0 / 0 / 4 / 0` |
| **`V4.2`** | `79/84` (`82`) | `28/28, 21/24, 30/32` | `43/84` | `84/84` | `84/84` | **`0.044006765380`** | `0.066357` | `0.000651135021` | **`0 / 0 / 0 / 2 / 0`** |
| **`V5_full`** | **`81/84` (`84`)** | **`28/28, 21/24, 32/32`** | **`44/84`** | **`84/84`** | **`84/84`** | **`0.050622641776`** | `0.080492` | `0.002287974751` | **`0 / 0 / 0 / 0 / 0`** |
| **`R7_A`** | **`78/84` (`82`)** | `28/28, 20/24, 30/32` | `44/84` | `84/84` | **`82/84`** | **`0.055877740593`** | `0.097092` | `0.009563824377` | **`3 / 3 / 3 / 3 / 1`** |

### 1.3 Mechanistic Autopsy of `R7_A` Failure (`FAIL_DEV_CRIT_STOP`)
`R7_A` (`enable_v52_shared_profile=True`) failed on **all three axes** — hazard safety (`E`), benign rear-follower safety (`R`), and nominal burden (`c_n`):
1. **Benign `R` dead-stop `PHYSICAL_FALLBACK` traps (`r48/R`, `r51/R`, both `S0`)**: Under `V5_full`, both entered `PHYSICAL_FALLBACK` briefly (`7` ticks, `min_speed = 11.336 m/s`, `0` collisions, completed in `164` ticks). Under `R7_A`'s softer shared braking profile, both remained trapped in `PHYSICAL_FALLBACK` (`243` ticks on `r48/R` -> dead stop `0.0 m/s`, timeout, `115` rear-end collision ticks; `108` ticks on `r51/R` -> dead stop `0.0 m/s`, `12` rear-end collision ticks).
2. **`E` dead-stop `PHYSICAL_FALLBACK` timeout (`r78/E`, `S1`)**: `V5_full` used `1` tick of `PHYSICAL_FALLBACK` (`min_speed = 1.258 m/s`, safe in `197` ticks); `R7_A` got trapped in `PHYSICAL_FALLBACK` for `195` ticks (`min_speed = 0.001 m/s`, timeout at tick `310`).
3. **`E` delayed-braking collisions (`r8/E`, `r92/E`, both `S2`, `occ_ped_dart`)**: Same contracts (`dv2/y0/early -> dv3/y±0.15/full`), but `R7_A`'s shared braking profile reduced speed less early (`r8/E` `min_speed = 1.043` vs `0.001 m/s` -> `4` collision ticks at frame `3305..3309`; `r92/E` -> `1` collision at frame `5405`).
4. **Nominal `c_n` blowup (`+0.005255` worse than `V5_full`)**: While `R7_A` shaved `-0.0005..-0.0173` on `r20/21/23`, its shared braking profile increased benign `c_n` dramatically on `r84 (+0.0688)`, `r24 (+0.0675)`, `r48 (+0.0618)`, `r87 (+0.0538)`, and `r27 (+0.0503)`.

**Disposition**: Following Turn-14 §4 & §11, `R7_A` is **retired**, `Discover-48` / `DEV-Stress` were **not** dispatched for `R7_A`, and **zero automatic R9 controller edits** were made.

---

## 2. Stream B — `o2-longitudinal/2` Real-Trace Causal Frontier & `B0_emg` Chronology Audit

Executed directly on the archived real 84-root `DEV-Criticality-21` CARLA traces (`v5_dev_ablation_a7c6ba6/crit_v1`, `t15_o2_v2_shared_frontier_dev_crit_receipt.json`, `sha256: e5b25008...`). Historical `o2-longitudinal/1` (`510` frontier points + `324` witnesses) reproduces bit-identically.

### 2.1 Strictly-Causal Observation-Conditioned Shared-Policy Frontier (`K = 81` and `K = 84`)
Information model: $I_t = (o_{0:t}, u^{\mathrm{applied}}_{0:t-1}, m_t)$ — observation-time channels through tick $t$, post-tick applied `B0` feedback (`brake`, `steer`, `gear`) delayed by 1 decision to $t-1$, causal running `B0` speed ceiling (no future `V5` gear and no future `B0` speed lookahead), and both `KEEP` and `BRAKE` emergency recourses enumerated. Across all 84 DEV roots, 43 initial equivalence classes emerge (22 singletons with exact `0.0` nonanticipativity price), and **100% (`3,486/3,486`) of pairwise shared-policy checks pass** with **0 negative physical stop reserves across all `14,091,180` checked committed endpoints** across all 3 measurement-age models.

| Regime / Measurement-Age Model | ER | Feasible Roots | Partial Min Sum | `L_relax(81)` | `U_root_bank(81)` | **`U_shared_bank(81)`** | `U_shared_bank(84)` | Status at `K=81` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`r7_a_honest_physics`** | without ER | `84/84` | `0.067234` | `0.006691` | `0.067234` | **`0.098295`** | `0.098295` | `feasible` (`+0.031062` sharing price) |
| **`r7_a_honest_physics`** | with ER | `84/84` | `0.096179` | `0.006691` | `0.096179` | **`0.134108`** | `0.134108` | `feasible` (`+0.037929` sharing price) |
| `r7_a_state_dependent_abs_sensitivity` (`1,545` real samples / `84` cells) | without ER | `84/84` | `0.077828` | `0.006691` | `0.077828` | **`0.121609`** | `0.121609` | `feasible` |
| `r7_a_state_dependent_abs_sensitivity` | with ER | `84/84` | `0.099462` | `0.006691` | `0.099462` | **`0.137119`** | `0.137119` | `feasible` |
| `ray / exact_timestamp_odometry` | both | `59/84` | `0.211875` | `0.006691` | `None` | `None` | `None` | `root_bank_infeasible` (`rear_r_gap`) |
| `ray / unknown_age_set_membership` | both | `56/84` | `0.201108` | `0.006691` | `None` | `None` | `None` | `root_bank_infeasible` (`rear_r_gap`) |
| `ray / worst_case_6tick_displacement` (v2 causal ceiling) | both | `72/84` | `0.254951` | `0.006691` | `None` | `None` | `None` | `root_bank_infeasible` (`rear_r_gap`) |
| `ray / worst_case_6tick_displacement` (v1 `measured_launch` repro) | both | `78/84` | `0.281115` | `0.006691` | `None` | `None` | `None` | `root_bank_infeasible` (`6` S2 roots, `882/966` reserves `>=0`, `0/966` R-gap `>0`) |
| `r8_ab_strict_no_empty_road_negative` | both | `0/84` | `0.000000` | **`None`** | `None` | `None` | `None` | **`infeasible`** (`63` empty-road livelock certificates) |

### 2.2 Closure of `O2-F01` through `O2-F04` on Real CARLA Traces
- **`O2-F01` (`20/20` real `B0_emg` `M_safe` chronology audit)**: `0/20` occur at `v <= 6.0 m/s` (`min_prefix_speed = 6.916097 m/s`, permanently refuting the low-speed ABS attribution); `18/20` remain conflicts at `fifo = 0`. Primary causes across the 20 real CARLA traces: **`17/20` `stronger_measured_prefix_braking`** (real CARLA `B0_emg` achieves median peak prefix decel **`8.032 m/s²`**, max **`27.067 m/s²`**, vs the conservative 1D model cap of `6.0 m/s²`), **`2/20` `fifo_sensitive`**, **`1/20` `lateral_clearance_at_model_conflict`** (`20/20` also have `smaller_measured_hazard_box`).
- **`O2-F02` (Follower launch speed vs cruise target)**: On `r92` (`Action(40, 8.0, False)`), `follower_speed_mps = 16.6432 m/s`, `follower_cruise_speed_mps = 17.0 m/s`: `measured_launch_target = -0.002305 m`, `configured_cruise_target = -0.000129 m`, and `scripted_target_velocity = +0.008361 m` (exact Turn-14 reproduction). `_follower_cruise()` never falls back to ego `posted_speed_limit_mps`.
- **`O2-F03` (3 measurement-age models & physical-reserve soundness)**: Nonnegative conservative age shift $\Delta_{\mathrm{age}} = \max(0, e - \hat{e}) \ge 0$ guarantees zero negative physical reserves across `14,091,180` endpoints (`EXACT` min `+6.15e-8 m`, `UNKNOWN` min `+7.12e-6 m`, `WORST` min `+0.01806 m`).
- **`O2-F04` (Two-sided empirical ABS sensitivity)**: Calibrated from `1,545` real low-speed CARLA DEV `E` braking samples across `84` `(speed_2mps_bin, gear, pedal_quartile, previous_braking, grade_deg)` cells; weakens front reserve at `b_min` and stresses rear clearance at `b_max` on fixed nominal pedal tapes while preserving the `3.65/6.0` baseline branch.

---

## 3. Stream C — Prospective `overlay-protocol-v4/2` Closing `V4-P0-01..04`

- **Historical digests preserved bit-identical**:
  - `OVERLAY_PROTOCOL_V2_DIGEST = a30ce7297658f9d74103d471ef9488b4c4ffbf1fff6d3d167d23e7b7607c862c`
  - `OVERLAY_PROTOCOL_V3_DIGEST = ffb7421f3d4f6a38b57ce8e2bcd0fc70a4dac7f870f425b32e9c49c56fd19051`
  - `OVERLAY_PROTOCOL_V4_DIGEST = 8da8fc898eb26e4f7f40a6b1eeb87e9ce1124a0f6d389fb284977c8180d3e478`
- **New prospective digest**:
  - **`OVERLAY_PROTOCOL_V4_2_DIGEST = 3a6df071eb42c1ada9fd16e48ffc593626a561f5c42cefa70337ef9d84757711`**
- **All four Turn-14 Q3 blockers closed & stress-tested across 4 Tier-L audit rounds**:
  1. **`V4-P0-01`**: Full-horizon FIFO policy-to-actuation attribution through `f_contact` on both arms (launch controls, `u_queued`, post-divergence ticks, identical effective clipping limits, and true unclipped `u_selected` difference at credited source); applied-only, asymmetric-clipping, or autonomous-gear divergence -> `UNRESOLVED`, zero rescue/retention credit.
  2. **`V4-P0-02`**: Absolute candidate `N/R` safety, legality, completion, and `C_completion == 0.0` veto; common all-arm noncompletion -> `STOP_INVALID_PANEL`, candidate-only -> `STOP_NO_WINNER`.
  3. **`V4-P0-03`**: Producer-side attempt manifest + monotonic `attempt_uid` chain + 1-to-1 `discarded_retry_metadata` + complete decision-sidecar field reconciliation (`phase`, `j_base`, controls, contracts) + panel-wide registered `follower_cohort` enforced across all statuses (`PASS`/`FAIL`/`DISCARDED`) and all regimes (`E, E_R, N, R, T`).
  4. **`V4-P0-04`**: Full `overlay-registration-v4/2` binding DEV receipts, attempt inventory, downstream cohort pins, `automatic_stage3 = False`, and a shared canonical **`selection-v4-carla-map-crossval/2`** geometry validator (enforcing `all_15_passed == True`, `max_adjacent_z_error_m <= 0.75`, reconciled official/excluded/peer/traffic-light counts, and rejecting all `/1` receipts and failing receipts across registration, preflight, and direct certification).
- **Verification**: `Turn14_V4_Endpoint_Probes.py --require-fix` exits `0`; synthetic 4-stage signed chain (`selection_v4: 240 ep -> replication_sealed: 192 ep -> unopened_confirmation: 240 ep -> certification: 2,400 ep / 9,600 edges / 480 net wins`) passes both integrated and direct certification.

---

## 4. Stream D — Stage 1B Pure-Python `.xodr` 15-Family Manifest & Real HPC Offline `carla.Map` Cross-Validation

- **Zero rollouts / zero simulator**: `simulator_rollouts_executed = 0` throughout `build` (Py3.11) -> `probe-carla-map` (`carla_py38` offline `carla.Map(town, xodr_text)`) -> `verify-crossval` (Py3.11).
- **Pinned artifacts**:
  - `t15_stage1b_pure_xodr_15fam_manifest.json` (`schema = selection-v4/1`, `sha256 = d3f64c2b5051f7173e1b7cd4e9890462b47144d1165412723b59ce9f8a84eab0`, `Town11:7, Town12:2, Town13:6`, `S0/S1/S2 = 5/5/5`, `60` roots, `222` excluded corridors, `0` borrowed cert reserves)
  - `probe/2` (`sha256 = cd9b00e86f95c90b54863cbb418e140fc17e5e133994d40e16149f0a526597b8`)
  - `t15_stage1b_offline_carla_map_crossval_receipt.json` (`schema = selection-v4-carla-map-crossval/2`, wire `sha256 = 5e8c8dcb7eacdf8788cc066521d454c97bec686fbe48e5639c2a0bee2772cb8c`, canonical `sha256 = 35125d2ba9fb64ca98e5b8184ef9af90f7173b61dd8fc76e50d4949df7e377b0`)
- **Result (`14/15`, `all_15_passed = False` — Honest Pre-Lock Catch)**:
  - **15/15 corridors PASS every physical & distance check**: `max_projection_residual_m <= 0.0410 m` (limit `0.45 m`), `max_next_residual_m <= 0.0410 m` (limit `0.45 m`), `max_yaw_error_deg <= 1.186°` (limit `1.5°`), `max_pitch_deg <= 1.973°` (limit `2.0°`), `min_lane_width_m >= 3.00 m` (limit `2.80 m`), `max_adjacent_z_error_m = 0.000 m` (limit `0.75 m`), `S2` launch `>= 56.001 m`, `traffic_light_clearance_m >= 40.26 m` (limit `40.0 m`), `excluded_clearance_m >= 150.8 m` (limit `150.0 m`), `peer_clearance_m >= 484.9 m`, `official_clearance_m >= 222.2 m` (limit `150.0 m`), and `0` shared road IDs vs the `222` excluded corridors or `15` peers.
  - **1/15 corridor (`#04 Town11 S1`, `corridor-41e9735b...`, `road_id = 269`) FAILED ONLY `shared_road_ids.official = [269]`**: Independent pure-Python OpenDRIVE verification confirmed **`official_shared_vertex_road_ids = [269]`** (min projection distance `0.0035 m` — genuine XML vertices, NOT a chord artifact). Specifically, `Town11` `road_id = 269` is a `611.98 m` straight non-junction highway; official `bench2drive220.xml` route `id=25424` occupies its southern end (`7445.9, -2120.2 -> 7496.2, -2215.7`), while corridor `#04` sits **`266.98 m` north** (`7232.., -1712.. -> 7322.4, -1883.5`).
  - Crucially, `overlay-protocol-v4/2` **cleanly rejects** this `14/15` receipt at registration (no silent waiver).

---

## 5. Strategic Questions for Turn-15 Ruling (Constructive Breakthrough Focus)

With `R8` and `R7_A` both cleanly falsified on live CARLA, `o2-longitudinal/2` quantifying the strictly-causal shared-policy frontier (`U_shared_bank(81) = 0.0983 / 0.1341`, `L_relax(81) = 0.0067`), `overlay-protocol-v4/2` closed (`P0=0`), and Stage 1B offline geometry exposing the exact `Town11 road_id=269` boundary — **zero unopened outcomes have been touched**. We request your explicit ruling on two concrete forks:

### Question 1 — Controller & Research Trajectory (Per Turn-14 §11 Decision Boundary)
Both `V4.2` and `V5_full` are already frozen and independently verified on the exact same 84-root `DEV-Criticality-21` panel (`ecf3dc706`):
- **`V4.2`**: `E = 79/84 (82/84 0-col)`, `ER = 43/84`, `N = 84/84`, `R = 84/84`, `incH = 0`, `extH = 0`, `lostT1 = 0`, **`c_n = 0.044007 <= 0.050000`** (`-0.005993` headroom under budget!).
- **`V5_full`**: `E = 81/84 (84/84 0-col)`, `ER = 44/84`, `N = 84/84`, `R = 84/84`, `incH = 0`, `extH = 0`, `lostT1 = 0`, `lostV5 = 0`, **`c_n = 0.050623`** (`+0.000623` over `0.050000`; summed overrun `0.052302` driven entirely by `+0.5625` on the single `r20/21/23` family, where `r20` is `M_safe`).

Which concrete path maximizes breakthrough scientific value while preserving strict methodological integrity?
- **Path 1A — Advance Frozen `V4.2` under Strict `eps_N = 0.050` + Publish Full Frontier**: Lock and qualify frozen `V4.2` (which already satisfies `eps_N = 0.050` with margin on DEV-Crit, plus check its `Discover-48` and `DEV-Stress` qualification under `v4/2`) for Stage 1B -> Replication -> Confirmation -> Certification, while presenting `V5_full`, `R7_A`, `R8`, and `o2-longitudinal/2` as the exact scientific Pareto / livelock / nonanticipativity frontier analysis (Turn-14 §12).
- **Path 1B — Targeted Mechanistic Investigation of `V5_full` vs `L_shared(K)` (Observation-Conditioned Lower Bound)**: Notice the wide gap between `L_relax(81) = 0.006691` (unconstrained non-shared relaxation) and `U_shared_bank(81) = 0.098295` (causal shared 161-action bank) vs live `V5_full = 0.050623`! Should we (i) tighten `L_relax(K)` into a **nonanticipative causal lower bound $L_{\mathrm{shared}}(K)$** calibrated to actual `B0_emg` braking (`O2-F01`), AND/OR (ii) design ONE principled, non-threshold-tuned causal mechanism targeting why `V5_full` incurs `0.201` on `r20/21/23` (`M_safe`) without inducing `R7_A`'s `PHYSICAL_FALLBACK` traps?
- **Path 1C — Prospective Pre-Registered Dual Operating-Point / Budget Update for Frozen `V5_full`**: Because ZERO unopened Stage 1B / Confirmation / Certification cohorts have been touched, is a prospectively pre-registered budget (e.g., `eps_N = 0.055` or dual-point evaluation of both frozen `V4.2` at `eps_N = 0.050` and frozen `V5_full` at `eps_N = 0.055` under `overlay-protocol-v4/2`) methodologically defensible, OR should `eps_N = 0.050` remain strictly locked?

### Question 2 — Stage 1B Geometry Pre-Lock Disposition (`#04 Town11 S1`, `road_id = 269`)
Given that all `15/15` pure-Python `.xodr` corridors pass every geometry, Z-elevation (`0.000 m`), traffic-light (`>= 40.26 m`), historical-exclusion (`>= 150.8 m`), peer (`>= 484.9 m`), and continuous official Bench2Drive clearance (`>= 222.2 m`) check, and ONLY `#04 Town11 S1` shares `road_id = 269` (`266.98 m` north of `bench2drive220.xml` route `25424` on a `611.98 m` straight road):
- **Option 2A — Strict 12-Family Pure-Python `.xodr` (`4/4/4` balanced `S0/S1/S2`)**: Exclude official XML road IDs during selection, dropping `Town11 road_id=269` -> `12` families (`Town11:6, Town12:2, Town13:4` or balanced `4/4/4`, `48` roots, `192` ep/arm, `960` 5-arm cells) with `0` shared official road IDs.
- **Option 2B — Retain 15-Family Pure-Python `.xodr` (`5/5/5`) under Distance-Based Official Firewall**: Explicitly align `crossval` with `OfficialFirewall` (`>= 150 m` continuous segment clearance for Bench2Drive XML routes — `266.98 m` verified here — while maintaining `shared_road_ids == []` strictly against the `222` excluded corridors and `15` peers).
- **Option 2C — Outcome-Blind 15-Family Replacement via Offline `carla.Map`**: Drop `Town11 road_id=269` and add 1 independently verified zero-shared-official-road `Town13` linked-road family (from Turn-14's 17-family offline `carla.Map` census), versioned and re-verified before any rollout.
