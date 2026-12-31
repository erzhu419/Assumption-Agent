# Turn 19 — Empirical Blind Stage 1B Adjudication, Offline Ghost-Track Attribution Correction, Full 7-Arm Official Bench2Drive-220 (`B2D-S`), and Live Sensor-Only `B2D-N` (`VAD` Trio) Status

- **Repository**: https://github.com/erzhu419/Assumption-Agent
- **Branch**: `feat/hazard-contingency-v5`
- **Frozen Controller Commit**: `c61191ab2b4952aff545ef570a671f8621afaf1f` (all 9 frozen controller/tree/kernel artifacts are **100% bit-identical** through `97b00dec1` and this Turn-19 docs-only commit; `check_freeze.py` **PASS**).
- **Turn-19 Receipts Directory**: `Hegel Machine/docs/hegel_contingency/turn19_receipts/`
- **Binding Turn-18.5 Ruling Executed**: `APPROVE_A2_I_EMPIRICAL_FAST_TRACK` (`FREEZE_V5_FULL`, `NO_CONTROLLER_EDITS`, `STOP_ON_FIRST_SUBSTANTIVE_FAILURE_OR_INVALIDITY`, `HOLD_CERT_120_PLUS_11`, `APPROVE_B2D_S_MATCHED_CPU_LADDER`, `APPROVE_B2D_N_VAD_TRIO`).

---

## Executive Summary

All Turn-18.5 pre-authorized workstreams were executed strictly under frozen `V5_full` with zero controller edits, zero additional DEV sweeps, and zero general verifier-hardening churn:

1. **Turn-18.5 Correction 2 (`REQUIRE_OFFLINE_GHOST_TRACK_ATTRIBUTION_CORRECTION`) — 100% Confirmed**: Offline replay of the exact Turn-18 DEV tapes (`crit_v1 4/E_R`, `stress_v1 4/E_R`, `crit_v1 71/E_R`) confirms `_r8_enabled = False` and `stored_solids_active = False` on all three episodes. In all three cases, the first post-follow-up command divergence (`t = 166, 167, 175`) is caused **strictly** by the V5 ghost-track augmentation path (`contingency_arms.py:4467-4473`) injecting a 1-tick-aged remembered track (`age_ticks = 1`) into `monitor_obs` when `visible_rear_tracks == []`, driving `monitor_record_V5.front_margin_m` slightly negative (`-0.0860 m`, `-0.2942 m`, `-0.0016 m`) while `B0_emg` sees `front_margin_m = None`.
2. **Track 1 Empirical Blind Stage 1B (`selection_v4`, `48` Unseen Blind Roots × `4` Regimes × `6` Arms = `1,152` Cells, `0` Failed Shards) — Large Positive Blind Rescue Signal, Clean Protocol Stop**:
   - Under `empirical-overlay-evaluation/1` (`receipt_digest = 8253b692...`, `verify-receipt exit = 42`, `status = STOP_INVALID_PANEL`), frozen `V5_full` achieved **`44/48` (`91.7%`)** safety on unseen blind occlusion-emergence corridors (`E`), versus `B0` **`17/48` (`35.4%`)**, `B0_emg` **`27/48` (`56.2%`)**, `B5` **`27/48` (`56.2%`)**, parent `empty_v3_T1` **`38/48` (`79.2%`)**, and `V4.2` **`40/48` (`83.3%`)**.
   - Head-to-head on blind `E`: `V5_full` beats `B0` **27–0**, `B0_emg` **18–1 (`net_verified_E = +17`, `Pass_50 = True`, `Pass_55 = True`, `incremental_B_pass = True`)**, `B5` **17–0**, parent `empty_v3_T1` **6–0 (`LostT1 = 0`)**, and `V4.2` **4–0**, with **2 `verified_dual_reference_rescue_families`** (`4/E, 7/E, 44/E, 45/E, 47/E`), **1 `restored_emergency_safe_family`** (`36/E`), **`extH = 0`**, **`48/48` (`100.0%`)** safe on both `N` and `R`, `c_n = 4.58% <= 5.5%`, `c_r = 0.31% <= 5.0%`, `0` illegal episodes, `0` benign failures, and `0` post-follow-up policy divergence episodes.
   - **Why the batch stopped automatically (`exit = 42`)**: Strictly honoring `STOP_ON_FIRST_SUBSTANTIVE_FAILURE_OR_INVALIDITY`, `sign_and_advance_blind_stage.py` halted immediately and left `replication` (`768` cells), `confirmation` (`960` cells), and `Cert-120+11` (`9,600` cells) **100% UNOPENED / SEALED** because of: (a) **`incH = 3`** concentrated in **1 single family** (`family-2d53a4...`, episodes `12/E` [2 atoms: `B0_emg` narrowly survived while `B0, B5, empty_v3_T1, V4.2, V5_full` all triggered preventive braking at `t=73` and collided with the pedestrian at `t=124`] and `15/E` [1 atom: all 6 arms hit the crossing vehicle, `V5_full` at `t=123` vs `B0_emg` at `t=124`, a 1-tick = `0.05 s` earlier contact]), and (b) **1 `B5`-only right-censored edge** (`11/E_R`, where `B5` exited the route post-collision at tick `150` with `34 < 40` post-contact frames; `V5_full` matched `B0_emg` across all 187 ticks).
3. **Track 2 `B2D-S` Official `Bench2Drive-220` External Benchmark — Complete 7-Arm Ladder (`1,320/1,320` Zero-Crash Ed25519-Verified Routes across 6 Strict Arms + `217/220` `CARLA_BEHAVIOR_NORMAL`)**:
   - **Non-strawman base planner verified**: Our Track-S base planner `B0` (`DS = 69.68`, `SR = 41.82%`, `Smoothness = 0.317`) outperforms CARLA's official privileged `CARLA_BASIC` (`DS = 68.56`, `SR = 37.27%`, `Smoothness = 0.243`; `+1.12 DS / +4.55 pp SR`, `27W / 17L`) and `CARLA_BEHAVIOR_NORMAL` (`DS = 64.78`, `SR = 15.21%`, 91 upstream `behavior_agent.py:290 NoneType.is_junction` crashes).
   - **Textbook `CALIBRATED_GUARD` OOD-abstention validation**: Frozen `V5_full` (`DS = 65.61`, `SR = 38.18%`, `IP = 0.8165`) **beats uncalibrated preventive `B5` on every headline metric (`+2.33 DS`, `+2.73 pp SR` [`13W / 7L`], `+1.78 pp RC`, `-5` layout crashes, `-8` outside-lane infractions)**, **beats `V4.2` (`+0.43 DS`, `+0.91 pp SR` [`2W / 0L`], `-1` ped crash)**, **matches `B0_emg` (`-0.01 DS`, `+0.00 pp SR` [`1W / 1L / 218T`], `slowdown_burden = 0.0097`)**, and **beats `CARLA_BASIC` on SR (`+0.91 pp`, `24W / 22L`), Emergency Brake (`53.3%` vs `33.3%`, `+20.0 pp`), Smoothness (`0.323` vs `0.243`), IP (`0.817` vs `0.776`), and all 3 collision types (`ped -56%`, `veh -12%`, `layout -20%`)**.
   - **Sharp mechanistic decomposition of the `DS` trade-off vs `B0`**: Relative to `B0`, `B0_emg` and `V5_full` cut pedestrian crashes by **42% (`12 -> 7`)**, vehicle crashes by **11% (`73 -> 65`)**, and outside-lane infractions by **50% (`10 -> 5`)**, raising Infraction Penalty (`0.7904 -> 0.8165`), at a `-4.07 DS / -6.96 pp RC` cost driven **99.7% by `B0_emg`'s corridor-calibrated `visible_emergency` firing on `45.9%` of all urban ticks** (`135,281 / 293,927`), while `V5_full`'s `CALIBRATED_GUARD` preventive tree safely abstains on `215/220` out-of-domain urban routes (`6` preventive ticks across `5/220` routes vs `B5`'s uncalibrated `3.85%` OOD trigger rate).
4. **Track 2 `B2D-N` Sensor-Only `VAD` Trio (`Thinklab-SJTU/Bench2DriveZoo d9caa0af`, `vad_b2d_base.pth`) — Signed Registration, 4/4 Live GPU Smoke PASS, and 220-Route Campaign Actively Running on `node007`**:
   - Built strictly sensor-isolated `HegelB2DVadAgent` (`6 × 1600×900 RGB + IMU + GPS + SPEED`, zero 50m `bev` camera, zero `CarlaDataProvider`/simulator truth, frozen `vad-pts-bbox-sensor-only/1` digest `17ab1f80...`, 73/73 Py3.11 + 73/73 Py3.8 live IPC regression tests PASS).
   - Signed `b2d_n_external_registration_v1.json` (`digest = 2efff73c...`) and passed 4/4 live GPU smoke on geographically-screened route `23199` (`b2d_screened_profile3.xml`, `> 100 m` clearance from `bench2drive220.xml` and all project cohorts): `VAD` (`DS=100.0`), `VAD_DISABLED` (`DS=97.73`), `VAD_B0_emg` (`DS=100.0`, `28.1%` emergency override), `VAD_V5_full` (`DS=100.0`, `29.2%` emergency override, live `c99_lattice_v1` frozen worker).
   - Official 220-route `B2D-N` `VAD` Trio (`24642 VAD` -> `24643 VAD_B0_emg` -> `24644 VAD_V5_full`) is actively running across all 4 RTX 2080 Ti GPUs on `node007` (`6/220 Completed`, `0` crashes at Turn-19 snapshot; full 660-route results will be delivered at Turn-20).

---

## 1. Turn-18.5 Correction 2 — Offline Ghost-Track Attribution Verification

Artifact: `turn19_receipts/turn19_forensics.json` (`ghost_track_attribution`).

We replayed the exact frozen `UnifiedContingencyExecutor` configurations (`B0_emg` vs `V5_full`, identical to `f563f90f2`) step-by-step on the signed Turn-18 `B0_emg` DEV observation tapes for all three post-follow-up divergence episodes (`crit_v1 4/E_R`, `stress_v1 4/E_R`, `crit_v1 71/E_R`):

| Episode | First Diff Step (`applied_frame`) | `_r8_enabled` | `stored_solids_active` | `visible_front_tracks` | `visible_rear_tracks` | Ghost Track (`post_track_memory`) | `monitor_record_M.front_margin_m` | `monitor_record_V5.front_margin_m` | `u_M` vs `u_V5` |
|---|---:|:---:|:---:|---|---|---|---:|---:|---|
| `crit_v1:4/E_R` | `166` (`11758`) | `False` | `False` | `[]` | `[]` | `pedestrian`, `age_ticks=1`, `raw_gap_m=0.0635`, `lat=1.227 m` | `None` (`pass`) | **`-0.0860 m`** (`emergency`) | `thr=1.0` vs `brk=1.0` |
| `stress_v1:4/E_R` | `167` (`10016`) | `False` | `False` | `[]` | `[]` | `pedestrian`, `age_ticks=1`, `raw_gap_m=-0.0030`, `lat=1.201 m` | `None` (`pass`) | **`-0.2942 m`** (`emergency`) | `thr=1.0` vs `brk=1.0` |
| `crit_v1:71/E_R` | `175` (`12710`) | `False` | `False` | `[occluder @ 6.69m]` | `[]` | `vehicle`, `age_ticks=1`, `raw_gap_m=0.0984`, `lat=-1.840 m` | `None` (`pass`) | **`-0.0016 m`** (`emergency`) | `thr=1.0` vs `brk=1.0` |

**Conclusion**: Your Turn-18.5 Correction 2 is **100% verified**. `stored_solids` is inactive (`_r8_enabled = False`). All three post-follow-up disagreements originate solely from `contingency_arms.py:4467-4473` (`if ghosts and not obs.visible_rear_tracks: monitor_obs = replace(obs, visible_front_tracks=obs.visible_front_tracks + ghosts)`), which retains the just-passed struck obstacle for 1 tick (`age_ticks = 1`) after it leaves visible tracks while `visible_rear_tracks` is empty. We formally adopt this corrected attribution for the manuscript.

---

## 2. Track 1 Empirical Blind Core — Stage 1B (`selection_v4`, `1,152` Logical Cells)

- **Empirical Registration**: `turn19_receipts/t185_empirical_registration_v1.json.gz` (`uncompressed_sha256 = c14a5613...`, `registration_digest = 8aec8a83...`, `protocol_version = empirical-overlay-evaluation/1`, `formal_v44_release_authorized = false`, `historical_v44_readiness = FAILED`).
- **Signed Stage Receipt**: `turn19_receipts/stage_selection_receipt_v1.json.gz` (`uncompressed_sha256 = 480d4458...`, `receipt_digest = 8253b6929307bc840989e464cf803326211e4d9d2d2981d8a74b650b5d835010`, `attempt_history_valid = true`, `1,154` cumulative journal rows across `144` shard-arm manifests, `0` failed shards).
- **Operational Canary (`CRIT-90`, Job `24473`)**: `16/16` PASS prior to Stage 1B, confirming live `angular_velocity_unit = "deg/s"` (`T18-01`), exact `B0/B5` & `B0_emg/V5_full` shared-prefix execution (`T18-02`), and `16/16` cumulative journal entries (`T18-07`).
- **Independent CLI Verification**: `verify-receipt` exited **`42`** (`status = STOP_INVALID_PANEL`). Per Turn-18.5, automatic advancement **stopped permanently** — `replication`, `confirmation`, and `Cert-120+11` remain unopened.

### 2.1 Complete 6-Arm Blind Safety Table (`48` Unseen Roots × `4` Regimes = `1,152` Cells)

| Arm | `E` Safe (`/48`) | `E` Primary Harm | `E_R` Safe (`/48`) | `E_R` Primary | `E_R` Rear | `E_R` Ext | `N` Safe (`/48`) | `R` Safe (`/48`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` (native) | 17 (35.4%) | 31 | 17 (35.4%) | 31 | 9 | 1 | 48 (100.0%) | 48 (100.0%) |
| `B0_emg` (emergency) | 27 (56.2%) | 21 | 22 (45.8%) | 21 | 15 | 1 | 48 (100.0%) | 48 (100.0%) |
| `B5` (uncalibrated reactive) | 27 (56.2%) | 21 | 27 (56.2%) | 19 | 13 | **4** | 48 (100.0%) | 48 (100.0%) |
| `empty_v3_T1` (parent tree) | 38 (79.2%) | 10 | 22 (45.8%) | 21 | 15 | 1 | 48 (100.0%) | 48 (100.0%) |
| `V4.2` (descriptive) | 40 (83.3%) | 7 | 22 (45.8%) | 21 | 15 | 1 | 48 (100.0%) | 48 (100.0%) |
| **`V5_full` (frozen candidate)** | **44 (91.7%)** | **4** | **23 (47.9%)** | 21 | **14** | 1 | **48 (100.0%)** | **48 (100.0%)** |

### 2.2 Head-to-Head Blind Pairings & Signed Gate Metrics (`V5_full`)

| Comparison | `E` (V5 Wins / Losses / Both Safe / Both Unsafe) | `E_R` (V5 Wins / Losses / Both Safe / Both Unsafe) |
|---|---:|---:|
| `V5_full` vs `B0` | **27 / 0** / 17 / 4 | **6 / 0** / 17 / 25 |
| `V5_full` vs `B0_emg` | **18 / 1** / 26 / 3 | **1 / 0** / 22 / 25 |
| `V5_full` vs `B5` | **17 / 0** / 27 / 4 | 2 / 6 / 21 / 19 *(B5 incurs `ext=4` & 1 right-censored exit)* |
| `V5_full` vs `empty_v3_T1` | **6 / 0** / 38 / 4 | **1 / 0** / 22 / 25 |
| `V5_full` vs `V4.2` | **4 / 0** / 40 / 4 | **1 / 0** / 22 / 25 |

- **Passed Gates**: `net_verified_E = +17`, `net_verified_ER = +1`, `Pass_50 = True`, `Pass_55 = True`, `c_n = 0.04575` (`c_n_full_horizon = 0.08180`, `V4.2 c_n = 0.03407` / `0.05665`), `c_r = 0.00309` (`c_r_full_horizon = 0.00307`), `LostT1 = 0`, `extH = 0`, `extra_native_harm_atoms = []`, `illegal_episodes = []`, `benign_failures = []`, `unsafe_benign_episodes = []`, `lost_parent_episodes = []`, `trajectory_evidence_incomplete = []`, `post_followup_policy_divergence_episodes = []`, `incremental_B_pass = True` (`E` retention `10/10 = 100%`, `E_R` retention `4/10 = 40%`, `lost_emergency_er_ids = []`), `verified_dual_reference_rescue_families = 2` (`4/E, 7/E, 44/E, 45/E, 47/E`), `restored_emergency_safe_families = 1` (`36/E`).
- **Original `v4/4` Diagnostic Exposure Report**: `exposure_failure_families = 1/12` (`family-045367...`, `common_primary_exposure_failures = ["44/E_R/exogenous"]`, `coupling_failure_ucb_95 = 0.3387`; `direct_pair_couplings` had `0 UNRESOLVED` across all `960` edges, with `emergency_to_candidate = 191/192 STRICT_CAUSAL, 1 COMMON_PRIMARY_ONLY`).

### 2.3 Exact Forensics of the Stopping Conditions (`incH = 3` and 1 `B5` Right-Censored Edge)

Artifact: `turn19_receipts/turn19_forensics.json` (`stage1b_forensics`).

1. **`12/E/exogenous` (`family-2d53a4...`) — 2 `incH` atoms (`primary_role: pedestrian`, `safe_loss: safe`, onset tick `124`)**:
   - `B0_emg` (`trig = None`, `emg = 102`, `12` emergency ticks) kept nominal speed until tick 102 and narrowly avoided the crossing pedestrian (`safe = True`).
   - `B5` (`trig = 37`), `empty_v3_T1` (`trig = 73, dv3/y0.4/full`), `V4.2` (`trig = 73`), and `V5_full` (`trig = 73, dv3/y0.4/full`, `13` preventive ticks + `physical_veto` + `recovery_handoff`) all applied preventive braking before the occluder, delaying ego arrival slightly into the pedestrian's crossing window (`emg = 103`, contact at tick `124`, `safe = False`). Notice this failure is inherited identically from parent `empty_v3_T1` and `V4.2` (not a V5 regression relative to parent).
2. **`15/E/exogenous` (`family-2d53a4...`) — 1 `incH` atom (`earlier_primary: cross`, onset tick `123`)**:
   - All 6 arms collided with the crossing vehicle (`safe = False`): `B0` tick `122`, `B5` tick `122`, `empty_v3_T1` tick `121`, `V4.2` tick `121`, `V5_full` tick `123`, `B0_emg` tick `124`. Because `V5_full` triggered `dv3/y0.4/full` at tick `73` and contacted `1` tick (`0.05 s`) earlier than `B0_emg` (`123 < 124`), `v4/4` harm accounting registers 1 `earlier_primary` atom.
3. **`11/E_R/exogenous` (`invalid_evidence: right_censored_harm_ambiguity`, `native_to_b5`)**:
   - `B0_emg`, `empty_v3_T1`, `V4.2`, and `V5_full` all executed identical 187-tick trajectories (`trig = None, emg = 114, 39 emg ticks, right_censored = False`).
   - Only **`B5`** triggered early (`trig = 50, dv3/y-0.4/early`) and exited the corridor post-collision at tick `150` (`34 < 40` post-contact frames), triggering `right_censored_harm_ambiguity` on `B5` alone.
4. **`44/E_R/exogenous` (sole `common_primary_exposure_failure`)**:
   - `B0_emg`, `empty_v3_T1`, `V4.2`, and `V5_full` all had `trig = None, emg = 114`, and collided at tick `114`; `V5_full` emitted 1 additional post-contact `visible_emergency` tick (`2` vs `1`) from ghost-track memory (`prefix_identical_through_c40 = False` because `c + 40 = 154` lies within the 157-tick episode).

---

## 3. Track 2 `B2D-S` — Complete 7-Arm Official `Bench2Drive-220` External Benchmark

- **Signed Registration**: `turn19_receipts/b2d_s_external_registration_v1.json` (`official_xml_sha256 = ffff24b3...`, `expected_route_count = 220`, `expected_route_ids_digest = 5695cebc...`, `b2d_state_agent.py` bit-identical to registration; offline scorer `b2d_external_eval.py` updated in `6664aa005` only to accept Bench2Drive's 4 legitimate driving-failure terminal statuses: `Failed - TickRuntime`, `Failed - Agent got blocked`, `Failed - Agent deviated from the route`, `Failed - Route timed out`).
- **Scope Claim (per Turn-18.5)**: *Closed-loop transfer of frozen contingency overlays to the official Bench2Drive-220 route set under matched observable-state inputs (`B2D-S`), strictly separate from sensor-only leaderboard comparisons and with zero EvoAD cross-benchmark fabrication.* `CARLA_BASIC` and `CARLA_BEHAVIOR_NORMAL` are explicitly labeled privileged-state external references.

### 3.1 Full 7-Arm Official `Bench2Drive-220` Results (`turn19_receipts/b2d_s_reports/`)

| Arm | Routes (`Complete`) | DS | SR | RC | IP | Eff | Smooth | Ped | Veh | Lay | OutLane | Blk | Emg% | Trig% | Mean Speed (m/s) | Ability Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B0`** (native Track-S) | 220 (`True`) | **69.68** | **41.82%** | 88.21% | 0.7904 | 187.2 | 0.3170 | 12 | 73 | 22 | 10 | 3 | 0.0% | 0.00% | 1.93 | **0.4093** |
| **`B0_emg`** (emergency) | 220 (`True`) | 65.62 | 38.18% | 81.41% | 0.8159 | 180.0 | 0.3241 | **7** | **65** | **18** | 6 | 10 | 45.9% | 0.00% | 1.31 | 0.3566 |
| **`V5_full`** (frozen cand.) | 220 (`True`) | **65.61** | **38.18%** | 81.25% | **0.8165** | 181.4 | 0.3227 | **7** | **65** | 20 | **5** | 11 | 46.0% | 0.00%* | 1.30 | 0.3578 |
| **`V4.2`** (historical) | 220 (`True`) | 65.18 | 37.27% | 81.18% | 0.8136 | 180.3 | **0.3250** | 8 | 65 | 18 | 5 | 11 | 46.0% | 0.00% | 1.30 | 0.3499 |
| **`B5`** (uncal. reactive) | 220 (`True`) | 63.28 | 35.45% | 79.47% | 0.8027 | 179.4 | 0.3205 | 7 | 66 | 25 | 13 | 15 | 42.6% | **3.85%** | 1.22 | 0.3365 |
| **`CARLA_BASIC`** (priv. ref) | 220 (`True`) | 68.56 | 37.27% | **88.46%** | 0.7758 | **196.1** | 0.2427 | 16 | 74 | 25 | 10 | 5 | — | — | 1.78 | 0.3766 |
| `CARLA_BEHAVIOR_NORMAL`† | 217 (`False`) | 64.78 | 15.21% | 85.70% | 0.7581 | 186.2 | — | 15 | 84 | 27 | 9 | 13 | — | — | — | 0.1559 |

*\*`V5_full` executed `6` preventive braking ticks across `5/220` routes (`0.002%` of `293,927` total ticks; `overlay_activation_rate = 46.08%` vs `emergency_rate = 46.03%`).*  
*†`CARLA_BEHAVIOR_NORMAL` suffered `91` deterministic upstream CARLA 0.9.15 crashes (`behavior_agent.py:290 AttributeError: 'NoneType' object has no attribute 'is_junction'` when approaching waypoint-queue end) and is reported strictly non-strict/descriptive.*

### 3.2 Ability-Axis Breakdown (`220/220` Exact `scenario_and_junction` Scoring)

| Arm | Merging | Overtaking | Emergency_Brake | Give_Way | Traffic_Signs | Mean |
|---|---:|---:|---:|---:|---:|---:|
| `B0` | 0.4125 | 0.1111 | 0.5333 | **0.5000** | 0.4895 | **0.4093** |
| `B0_emg` | 0.3375 | 0.1111 | **0.5500** | 0.3000 | 0.4842 | 0.3566 |
| **`V5_full`** | 0.3500 | 0.1111 | 0.5333 | 0.3000 | **0.4947** | 0.3578 |
| `V4.2` | 0.3375 | 0.1111 | 0.5167 | 0.3000 | 0.4842 | 0.3499 |
| `B5` | 0.3625 | 0.1111 | 0.4667 | 0.3000 | 0.4421 | 0.3365 |
| `CARLA_BASIC` | **0.4375** | **0.1333** | 0.3333 | **0.5000** | 0.4789 | 0.3766 |

### 3.3 Official Paired Route-Level Comparisons (`paired_route_comparison`, `N = 220`)

| Paired Comparison | $\Delta$DS | $\Delta$SR (W / L / T) | $\Delta$RC | $\Delta$Ped | $\Delta$Veh | $\Delta$Lay | Slowdown Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`V5_full` vs `B5`** | **+2.33** | **+2.73 pp** (13 / 7 / 200) | **+1.78** | 0 | **-1** | **-5** | 0.0371 |
| **`V5_full` vs `V4.2`** | **+0.43** | **+0.91 pp** (2 / 0 / 218) | **+0.07** | **-1** | 0 | +2 | 0.0037 |
| **`V5_full` vs `B0_emg`** | -0.01 | **0.00 pp** (1 / 1 / 218) | -0.16 | 0 | 0 | +2 | 0.0097 |
| **`V5_full` vs `CARLA_BASIC`** | -2.95 | **+0.91 pp** (24 / 22 / 174) | -7.21 | **-9** | **-9** | **-5** | 0.2747 |
| **`B0` vs `CARLA_BASIC`** | **+1.12** | **+4.55 pp** (27 / 17 / 176) | -0.25 | **-4** | **-1** | **-3** | 0.0905 |
| **`V5_full` vs `B0`** | -4.07 | -3.64 pp (12 / 20 / 188) | -6.96 | **-5** | **-8** | **-2** | 0.2220 |
| **`B0_emg` vs `B0`** | -4.06 | -3.64 pp (11 / 19 / 190) | -6.80 | **-5** | **-8** | **-4** | 0.2163 |
| **`B5` vs `B0`** | -6.40 | -6.36 pp (11 / 25 / 184) | -8.73 | **-5** | **-7** | +3 | 0.2596 |

### 3.4 Key Scientific Takeaway from `B2D-S`

Across `293,927` ticks of `V5_full` (`turn19_receipts/b2d_s_reports/`):
- `base = 158,253` (`53.8%`), `visible_emergency = 135,281` (`46.0%`), `rear_gap_reject = 350`, `physical_veto = 24`, `recovery_handoff = 12`, `preventive_braking = 6` (`5/220` routes), `side_blocked = 1`.
- **Two clean, separable empirical conclusions emerge**:
  1. **Calibrated OOD Abstention Works**: Uncalibrated `B5` fires preventive actions out-of-domain on `3.85%` of all ticks, losing `-2.33 DS`, `-2.73 pp SR`, `+5` layout crashes, and `+8` outside-lane infractions relative to `V5_full`. Frozen `V5_full`'s `CALIBRATED_GUARD` abstains on `215/220` OOD routes (`delta_sr = 0.00 pp`, `delta_ds = -0.01` vs `B0_emg`) while dominating `B5` by `+17` net wins (`91.7%` vs `56.2%`) in-domain on Track 1.
  2. **The Corridor-Calibrated Emergency Brake (`B0_emg`) Creates a Clear Safety-vs-Progress Trade-off in Dense Urban Traffic**: Firing on `45.9%` of ticks cuts pedestrian crashes `-42%` and vehicle crashes `-11%` (raising `IP` from `0.790` to `0.817`), but reduces mean speed (`1.93 -> 1.30 m/s`) and raises `Failed - TickRuntime` (`32 -> 46`) and `vehicle_blocked` (`3 -> 10/11`), accounting for `99.7%` of the `-4.07 DS` gap vs `B0`.

---

## 4. Track 2 `B2D-N` — Strictly Sensor-Isolated `VAD` Trio Status (Running Overnight for Turn-20)

- **Upstream Pinned**: `Thinklab-SJTU/Bench2DriveZoo` commit `d9caa0af805ec3c435533aa268e2723d80c20017`, official checkpoint `vad_b2d_base.pth` (`sha256 = 0f2d48b5...`).
- **Signed Registration**: `turn19_receipts/b2d_n_external_registration_v1.json` (`digest = 2efff73c...`, `track = "B2D-N"`, `sensor_only_compliant = true`, `perception_adapter_version = "vad-pts-bbox-sensor-only/1"`, `perception_adapter_digest = 17ab1f80...`).
- **Strict Sensor-Privilege Isolation Verified (`73/73` Py3.11 + `73/73` Py3.8 IPC Regression Tests PASS)**:
  - Registers **only** the 6 onboard RGB cameras (`1600×900`) + `IMU` + `GPS` + `SPEED`. **Zero 50m overhead `bev` camera**, zero `CarlaDataProvider`, zero simulator actors/raycasts/bounding boxes; blanking/permutation invariance verified on diagnostic imagery and `metric_info`; single-feedback `ego_lcf_feat_8` 10-step FIFO preserved; Python 3.8 evaluator calls unmodified frozen Python 3.11 `contingency_arms.py` over `hc-ipc/1`.
  - Three live-CARLA adapter-only compatibility fixes (zero frozen controller files touched; `check_freeze.py` PASS): `c062e3c53` (`bench2driveMMCV` import resolution + exact upstream `can_bus`/`ego_lcf_feat`), `bc1feb046` (allow finite neural standstill `dy < 0` jitter matching upstream `PIDController`), `97b00dec1` (clamp CARLA `SpeedometerReader` signed brake-rebound negative speed `-1e-4` to `0.0`).
- **Geographically-Screened 4/4 Live GPU Smoke PASS (`node007` RTX 2080 Ti, `b2d_screened_profile3.xml` route `23199`, `> 100 m` clearance from `bench2drive220.xml` and all project cohorts)**:

| Smoke Arm | Status | RC | IP | DS | Steps | Override% (Emg / Prev) | Sensor Perception (`front / side / rear / occ / map_valid`) | Wall Time |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `VAD` | `Completed` | 100% | 1.000 | **100.00** | 441 | 0.0% (0 / 0) | — | 455 s |
| `VAD_DISABLED` | `Completed` | 100% | 0.977 | **97.73** | 428 | 0.0% (0 / 0) | `603 / 84 / 436 / 10 / 268` | 346 s |
| `VAD_B0_emg` | `Completed` | 100% | 1.000 | **100.00** | 1,005 | 28.1% (282 / 0) | `1135 / 293 / 1512 / 82 / 602` | 1,043 s |
| `VAD_V5_full` | `Completed` | 100% | 1.000 | **100.00** | 1,046 | 29.2% (306 / 0) | `1122 / 384 / 1586 / 55 / 703` | 1,156 s |

- **Active Official 220-Route `B2D-N` Campaign**: Launched on `node007` (`4 × RTX 2080 Ti`, chained Slurm arrays `24642 VAD` -> `24643 VAD_B0_emg` -> `24644 VAD_V5_full`, `22` shards × `10` routes each). At snapshot, all 4 GPUs are ticking steadily with `6/220` official `VAD` routes already `Completed` (`0` crashes). Full 660-route `B2D-N` Trio scoring will be returned at Turn-20.

---

## 5. Turn-19 Strategic Questions (Constructive Framing — Please Propose ≥2 Concrete Paths)

We now have: (i) the $2.032\times$ mathematical action-sharing-price amplification result, (ii) DEV qualification + verified ghost-track attribution, (iii) signed blind Track 1 Stage 1B (`1,152` cells: **`91.7%` vs `56.2%`**, `+17` net wins vs `B0_emg`, `+6/0` vs parent, `+4/0` vs `V4.2`, stopped cleanly on `incH = 3` in 1 family + 1 `B5` right-censored edge), (iv) complete 7-arm official `Bench2Drive-220` `B2D-S` (`1,537` routes showing `CALIBRATED_GUARD` OOD protection over `B5` and `V4.2` alongside `B0_emg`'s `-42%` ped crash / `-4.06 DS` urban over-braking trade-off), and (v) official 220-route sensor-only `B2D-N` `VAD` Trio running live on `node007` (~18–24 h to completion).

Please provide a crisp, binding Turn-19 ruling covering:

- **Q1 (Track 1 Sealed Blind Splits Disposition)**: Given Stage 1B's sharp empirical signal (`91.7%` vs `56.2%`, `+17` net wins) and its clean protocol stop on `family-2d53a4` (`12/E` & `15/E`) + `B5` `11/E_R`, compare and rule between:
  - **Path 1A (Freeze & Publish Single-Shot Blind Stop)**: Keep `replication`, `confirmation`, and `Cert-120+11` permanently sealed; report Stage 1B verbatim as an honest prospective blind test that demonstrated strong rescue generalization (`+17` net) while falsifying zero-harm universality on `1/12` blind families (`12/E, 15/E`).
  - **Path 1B (Pre-Registered Post-Stop Descriptive Replication Only)**: Run the `768`-cell `replication` cohort with frozen `V5_full` strictly labeled as *post-stop descriptive generalization check* (never claiming stage promotion or certification, still keeping `confirmation` and `Cert-120+11` sealed) to measure out-of-sample `E` rescue rate and `incH` incidence across a larger blind sample (`96` total blind roots).
  - **Path 1C (Bounded Methodological Revision)**: Would any targeted fix (e.g., addressing the `12/E` arrival-time shift or urban `B0_emg` over-braking) be worth reopening DEV, or does Turn-18.5's *"move decisively into manuscript production"* remain strictly superior?
- **Q2 (`B2D-S` Decomposition & Optional Single Ablation)**: On official `Bench2Drive-220`, is the completed 7-arm `B2D-S` matrix (`B0`, `B0_emg`, `V5_full`, `V4.2`, `B5`, `CARLA_BASIC`, `CARLA_BEHAVIOR_NORMAL`) already scientifically sufficient when paired with the incoming 3-arm `B2D-N` `VAD` Trio, or would one tightly scoped matched ablation on `B2D-S` (e.g., testing whether `V5_full`'s preventive layer *without* the corridor-tuned `B0_emg` urban over-braking preserves `B0`'s `69.68 DS` while gaining in-domain rescues) materially strengthen the paper?
- **Q3 (Turn-20 Completion & Paper-Writing Handoff Readiness)**: Once `B2D-N` (`24642–24644`) finishes on `node007` and is reported at Turn-20, confirm the exact remaining evidence/figure/table requirements needed to declare `code_stage_complete` and hand off to manuscript drafting under *"The Price of Seeing Too Late: Causal Feasibility and Verified Contingency Planning under Occlusion"*.
