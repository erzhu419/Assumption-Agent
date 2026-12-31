# Turn-22 V6.1 Pre-Lock Closure & `Delta_2` Architectural Diagnostic Dossier

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `feat/hazard-contingency-v6-urban`
- **Code HEAD (V6.1 reconciled, Tier-L Pass 3 `PASS_ZERO_P0`)**: `3e8fd8cb0` (building on `0f2652741` and `1f287a011`, parent frozen V5 `2ece4d5e3`)
- **Freeze & Firewall Status**:
  - `python3 "Hegel Machine/scripts/hegel_contingency/check_freeze.py"`: **`PASS: parent is an ancestor and only contingency paths differ`** (`9/9` frozen V5 artifacts untouched).
  - `v6_urban_lockbox_SEALED.xml` (`be0bfe33...`, 63 routes): **100% SEALED — ZERO simulator runs** (XML geometry only inspected to confirm the 53 geographic families requested in Turn-21 §8.4).
  - Official `bench2drive220.xml` (`ffff24b3...`, 220 routes): **HELD**.
  - Job `24732` (`b2d_n_v2_4aa5f6f81/results/VAD/*.json`): **STRICT OUTCOME QUARANTINE PRESERVED** (zero outcome inspection).
  - Track 1 sealed cohorts (`replication`, `confirmation_48`, `sealed_T`, `Cert-120+11`, `Halos-366`): **UNOPENED**.
- **Explicit Turn-22 Request**: **DO NOT unseal Lockbox on `3e8fd8cb0`.** All Turn-21 engineering, safety, chronology, evaluator (`/2`), parity, and family-map requirements (`T21-P0-01..07`) are **CLOSED (`PASS_ZERO_P0`)**, but our honest 9-arm × 76-route `B2D-S` DEV76 requalification on `3e8fd8cb0` revealed a **negative incremental `Delta_2`** (`-0.415 DS` Path A, `-0.163 DS` Path B) once `T21-P0-01/02` closed the phantom 6-tick queue. Rather than conducting an unauthorized parameter sweep or route-specific hack on DEV, we report the exact empirical findings and trace forensics here and request:
  1. Formal closure confirmation on Deliverables #1, #2, #5, #6, #7;
  2. Root-cause diagnosis and **≥2 principled, zero-fit V6.2 architectural paths** to restore decisive positive `Delta_1` and `Delta_2` under true CARLA 0.9.15 actuation chronology;
  3. Guidance on `B2D-N` DEV Pilot16 (`26296–26300`) sharding/reacquisition on `node007`.

---

## 1. Status Matrix of the Seven Turn-21 §10 Deliverables

| # | Turn-21 §10 Deliverable | Status on `3e8fd8cb0` | Verified Artifact in `Hegel Machine/docs/hegel_contingency/turn21_prep/` |
|---|---|---|---|
| 1 | **Follower closure (`T21-P0-01`)** | **CLOSED (`PASS_ZERO_P0`)** | `turn22_readback_3e8fd8cb0.json` (`Turn21_Prelock_Readback.py --require-follower-fix` **exit 0**: 4/4 mirrored side cases reject native, 12/12 controls pass); shallow-turn OBB corner-sweep guard (`<= 0.20 m` lateral excursion); `tier_l_pass3_3e8fd8cb0_report.md` |
| 2 | **Physical chronology (`T21-P0-02`)** | **CLOSED (`PASS_ZERO_P0`)** | `turn21_carla0915_actuation_chronology.json` (live CARLA 0.9.15 Lincoln MKZ 2020: `d_transport = 0` ticks, hydraulic/gear-downshift ramp ticks 0–6); reconciled `CARLA_DELAY_TICKS = (0, 1)`, `strong_tail_commanded=True` (partial-brake `plant 1` only), `BRAKE_ONSET_LAG_S = 0.20` (emergency brake only); red-light 15.2 m probe now returns `SHIELD_MODULATED (brake=0.5)` |
| 3 | **Timing decision (Path A vs Path B)** | **EVALUATED — HOLD SELECTION FOR V6.2** | `dev76_v61_final_8arm_eval.json/.md` (Path A) + `dev76_v61_pathB_sep_summary.json` (Path B). Path B (`67.97 DS`) outperforms Path A (`67.72 DS`) and satisfies physical-world invariance, multi-locus empty-world nonanticipativity, and information monotonicity (216/216 probes), but both have `Delta_2 < 0` against the stronger V6.1 `B0_V6_emg` (`68.14 DS`). |
| 4 | **Fresh DEV qualification (`B2D-S` 76 + `B2D-N` Pilot16)** | **`B2D-S` COMPLETE (9 arms × 76); `B2D-N` IN PROGRESS** | `B2D-S`: all 9 arms (684 episodes, 0 `EVAL-03` violations). `B2D-N` Pilot16 (`26296–26300` on `node007`): Route 1/16 (`24906`, `Town03 Accident`) done (`VAD = 26.27 DS` vs `VAD_V6_full = 30.17 DS`, **`+3.90 DS`**); Route 2 (`25727`) running; `26298–26300` queued behind `24732_1/2`. |
| 5 | **Progress & harm forensics (§8.2)** | **CLOSED** | `turn21_8route_forensics_9e29a09d2.json` (all 8 §8.2 routes + all 1,403 preventive ticks: 0 negative rear-clearance passes, 0 negative visible-clearance passes) + Section 4 below (exact V6.1b `3e8fd8cb0` trace forensics on `18174, 21037, 21188, 26872, 17615, 34867, 29073`). |
| 6 | **Prospective `/2` negative tests (`T21-P0-03..07`)** | **CLOSED (`PASS_ZERO_P0`)** | `turn22_readback_3e8fd8cb0.json` (all 4 Turn-21 synthetic probes explicitly rejected); `test_b2d_v6_prospective_eval.py` (**214 passed / 1 skipped** Py3.11; **208 passed / 7 skipped** Py3.8 on HPC CPU). |
| 7 | **Unsigned `/2` registration pins & `VAD` §6.1 parity** | **CLOSED (schema & pins ready; awaiting final V6.2 SHA)** | `turn21_vad_preprocessing_parity_3e8fd8cb0.json` (`0.0` max abs diff on `img`, `ego_fut_cmd`, `local_command_xy`, `can_bus[2:]`; `ego_lcf_feat` unconsumed; `VAD == VAD_DISABLED` exact); `v6_lockbox63_family_map.json` (**53 families**, `58 + 53 = 111`, `min_cross_dist = 107.423 m`); `v6_official220_family_map.json` (136 families); `build_prospective_registration_v2` verified for parent + 4 children. |

---

## 2. Exact V6.1 Engineering Closures Verified on `3e8fd8cb0`

### 2.1 `T21-P0-01` — Footprint-Aware & Candidate-Dependent Rear Exemption
- Implemented in `swept_footprint.py` & `visible_shield.py` (`0f2652741` -> `1f287a011` -> `3e8fd8cb0`):
  - Wholly-aft footprint support check: `x + h_par + eps <= -L_e/2`.
  - Tightened same-lane corridor (`0.5 * (ego_w + track_w)`).
  - Candidate-dependent full-OBB corner lateral excursion guard (`<= 0.20 m`) so initially aft vehicles turning into side-sweep conflicts (including shallow-turn `(-6, 2.4), v=11`) are unconditionally routed through visible rejection.
- **Verification**:
  - `Turn21_Prelock_Readback.py "Hegel Machine" --require-follower-fix`: **exit 0** (`turn22_readback_3e8fd8cb0.json`): all 4 mirrored `±2.7 m` adjacent-moving side cases (`full`/`emg` × `±1`) return `SHIELD_MODULATED` (`returned_native=false, base_rejected=true`); all 12 parked / moving-corner / straight-tailgater controls pass (`expectation_met=true`).
  - `Tier-L Pass 3` (`tier_l_pass3_3e8fd8cb0_report.md`): **`PASS_ZERO_P0` (0 P0, 0 P1)**.

### 2.2 `T21-P0-02` — Live CARLA 0.9.15 Actuation Chronology & Delay Model Reconciliation
- Live CARLA 0.9.15 (Lincoln MKZ 2020, `dt = 0.05 s`) measurements archived in `turn21_carla0915_actuation_chronology.json`:
  - **Command transport delay**: strictly `d_transport = 0` ticks across launch, coast, brake onset, brake release, and steering reversal (`observed_control_after_tick == issued_control` on tick 0).
  - **Brake release**: brake drops to `0.0` immediately on tick 0 — **zero 6-tick pending braking credit**.
  - **Brake onset physics (from `12.9 m/s`, full brake `1.0`)**: decel starts at `-3.87 m/s²` (tick 0), `-5.05 m/s²` (tick 1), dips to `-3.05 m/s²` at tick 6 (`0.30 s`) during `gear 3 -> 0` downshift, then peaks at `-25.88 m/s²` at low speed.
- **Reconciled model in `3e8fd8cb0`**:
  - `VisibleShield` verifies jointly over `CARLA_DELAY_TICKS = (0, 1)` and both weak/strong braking plants. Turn-21's red-light 15.2 m brake-release probe (`v=10`, 6 prior full-brake ticks) now returns **`SHIELD_MODULATED` (`brake=0.5`)** instead of `BASE_PASS`.
  - When checking rear followers (`visible_shield.py`), `strong_tail_commanded=True` scales `plant 1` (strong rear-collision bound) by commanded `u_brake` for partial braking (`0.05 < u_brake < 1.0`) so gentle preventive braking (`a_soft`, `yield/dv*`) does not assume an uncommanded `-27 m/s²` slam; `plant 0` (front/road/stop-line) and all `u_brake <= 0.05` / `u_brake == 1.0` rollouts remain 100% full-brake `1.0` unchanged (verified across 270 unequal `(0, 1)` stacking combinations in Tier-L Pass 3 with zero discrepancies).
  - `preparation_value.py` incorporates `BRAKE_ONSET_LAG_S = 0.20` (CARLA steps 86–93) **strictly on post-reveal emergency braking** (`continue_with(-b, lag_s=0.20)` and wait stopping distance `arc + v_wait*0.20 + v_wait^2/(2b)`), with `WAIT_DELAYS = (0.25, 0.50)` and zero brake-release credit.

### 2.3 `T21-P0-03..07` — `bench2drive-v6-prospective/2` Negative Tests & `VAD` §6.1 Parity
- **All 4 Turn-21 synthetic false-acceptance probes rejected (`turn22_readback_3e8fd8cb0.json`)**:
  - `mismatched_seed_missing_emg` / contact-bearing `infra_crash` retry -> `"rejected: contact-bearing infra_crash cannot be silently replaced by retry lost"`
  - `preventive_despite_no_selection` -> `"rejected: unmapped contract selected"`
  - `removed_and_triggered` -> `"rejected: contradictory scenario evidence: setup failure with construction/trigger"`
  - `impossible_score` (`DS=101, RC=200, {}`) -> `"rejected: invalid score domain: DS=101, RC=200, IP=1"`
- **`/2` Registration & Preflight**: Common parent + 4 track/stage children (`B2D-S`/`B2D-N` × `lockbox_63`/`official_220`) enforcing mandatory `--registration-manifest`, per-route `config_digest`, bidirectional `dispatch_records` + `hc-tombstone/1` crash tombstones, completed Lockbox `predecessor_receipt` for `official_220`, typed `ScenarioEvent` lifecycle, separate `common_positively_constructed_routes` vs `common_no_setup_removal_routes`, nested opportunity funnel, `TickRuntime` + deduplicated `progress_failure`, and extended paired family bootstrap (`wlt`, `nonzero_families`, `sign_flip_p`, `ci95_lower_one_sided`, `two_way_iut_p`, `scenario_loo`).
- **`VAD` §6.1 Preprocessing Parity (`turn21_vad_preprocessing_parity_3e8fd8cb0.json`, HPC Py3.8 `torch 1.12.1+cu113`, `bench2driveMMCV 0.0.1`)**:
  - Upstream `Bench2DriveZoo/team_code/vad_b2d_agent.py` (`sha256: 65ffcafb...`) vs wrapped `HegelB2DV6VadAgent`: **`img` `[1,6,3,768,1280]` max abs diff = `0.0`**, **`ego_fut_cmd` = `0.0`**, **`local_command_xy` = `0.0`**, **`can_bus[2:]` = `0.0`**.
  - `ego_lcf_feat`: **`ego_lcf_feat_idx = None`** (`VAD_base_e2e_b2d.py:186`) and `CustomCollect3D(keys=['img', 'ego_fut_cmd'])` — **100% unconsumed** by the pinned model (`VAD.py:274,325`, `VAD_head.py:772,785`).
  - `can_bus[:2]`: Upstream `vad_b2d_agent.py:180` contains a constant-origin typo (`locx * x * 180` where `x = lat_ref ~ 0`), whereas `b2d_vad_agent.py:294` computes the exact inverse. Because `VAD.py:309–316` zeros `can_bus[:3]` on frame 0 and subtracts `prev_pos` on `t >= 1`, any constant route origin shift cancels identically to `0.0` inside the model forward pass.
  - `VAD` vs `VAD_DISABLED` 5-tick replay: **bit-for-bit identical** controls and PID memory digests.
- **Outcome-Blind Geographic Family Maps (XML geometry ONLY — zero CARLA runs)**:
  - `v6_dev76_family_map.json`: `76` routes -> `58` families (`01a167ae...`)
  - `v6_lockbox63_family_map.json`: `63` routes -> **`53` families** (`a78287bf...`), **exact family-disjoint partition** (`58 + 53 = 111`, `min_dev_lockbox_dist = 107.423 m`)
  - `v6_official220_family_map.json`: `220` routes -> `136` families (`ceef5475...`)

---

## 3. Honest 9-Arm × 76-Route `B2D-S` DEV76 Comparison (`3e8fd8cb0` vs `0f2652741` vs `9e29a09d2`)

All 7 behavior-affected arms were freshly acquired on HPC CPU (`27310–27316`, `0` `EVAL-03` violations across 532 live `hc-ipc/2` files) and paired against matched `B0` and frozen V5 `B0_emg` on the 76 DEV routes (`58` geographic families, `B=4000, seed=419`).

### 3.1 Complete 9-Arm Driving Outcomes (`3e8fd8cb0`)

| Arm | Pre-V6.1 `9e29a09d2` DS / SR | V6.1 `0f2652741` DS / SR | **V6.1b `3e8fd8cb0` DS / SR** | RC | IP | `ped` | `veh` | `lay` | `stp` | `blk` | `tr` (`pf`) | `prev` ticks | `mean / p95 ms` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0` (native) | 65.93 / 36.8% | 66.20 / 39.5% | **66.20 / 39.5%** | 81.58 | 0.820 | 1 | 22 | 14 | 5 | 0 | 20 (24) | 0 | 1.0 / 2.0 |
| `B0_emg` (V5 frozen) | 64.49 / 36.8% | 64.49 / 36.8% | **64.49 / 36.8%** | 79.17 | 0.829 | 3 | 18 | 11 | 5 | 2 | 19 (25) | 0 | 10.4 / 23.2 |
| `B0_V6_emg` | 66.99 / 40.8% | 67.74 / 43.4% | **68.14 / 44.7%** | 79.25 | **0.857** | 1 | **16** | 11 | 3 | 0 | 23 (27) | 0 | 13.4 / 24.8 |
| **`B0_V6_viscap`** | 66.96 / 40.8% | — | **68.57 / 44.7%** | **80.69** | 0.851 | 1 | 17 | 12 | 3 | 0 | **21 (25)** | 1,074 | 14.0 / 25.3 |
| `B0_V6_geom` | 67.99 / 44.7% | — | **65.65 / 40.8%** | 78.61 | 0.836 | 1 | 21 | 12 | 3 | 0 | 24 (28) | 1,223 | 14.4 / 27.5 |
| `B0_V6_full` (Path A) | **69.17 / 46.1%** | 67.54 / 43.4% | **67.72 / 42.1%** | 79.21 | 0.855 | 1 | 17 | **10** | 3 | 0 | 23 (27) | 1,422 | 14.6 / 28.2 |
| `B0_V6_full_fixed_delay` | 67.69 / 44.7% | — | **67.31 / 42.1%** | 79.47 | 0.844 | 1 | 19 | 11 | 3 | 0 | 23 (27) | 1,078 | 14.1 / 27.0 |
| `B0_V6_full_shuffled` | 67.44 / 43.4% | — | **66.43 / 39.5%** | 79.23 | 0.842 | 3 | 17 | 10 | 3 | 0 | 23 (27) | 1,317 | 13.9 / 27.5 |
| **`B0_V6_full_sep` (Path B)** | — | 66.46 / 40.8% | **67.97 / 43.4%** | 79.10 | 0.854 | 1 | **16** | 11 | 3 | 0 | 23 (27) | 1,823 | 15.0 / 33.1 |

### 3.2 Paired Family Bootstrap (`58` families, `B=4000, seed=419`) on `3e8fd8cb0`

| Contrast | Path A (`B0_V6_full`) DS [95% CI], `p1` | Path B (`B0_V6_full_sep`) DS [95% CI], `p1` | Path B SR, W/L/T (DS), `nonzero_fam` |
|---|---|---|---|
| `Delta_1` (`Full - B0`) | `+1.521 [-1.99, +5.23]`, `p1=0.207` | **`+1.773 [-1.54, +5.42]`**, `p1=0.160` | `+3.95 pp`, `9/16/51`, `23` |
| `Delta_2` (`Full - EMG`) | **`-0.415 [-2.42, +1.33]`**, `p1=0.668` | **`-0.163 [-3.00, +2.39]`**, `p1=0.519` | `-1.32 pp`, `4/5/67`, `9` |
| `Delta_3` (`EMG - B0`) | `+1.935 [-1.21, +5.28]`, `p1=0.125` (`IP +0.037, p1=0.00075`) | `+1.935 [-1.21, +5.28]`, `p1=0.125` | `+5.26 pp`, `SR p1=0.065` |
| Two-way IUT(`D1,D2`) | `p = 0.668` | `p = 0.519` | — |
| Clock ablations (Path A) | `full - geom = +2.07 (p=0.062)`, `full - fixed = +0.41`, `full - shuffled = +1.30` | — | `viscap - emg = +0.43 DS`, `viscap - B0 = +2.37 DS` |

**Headline scientific takeaway**: Closing `T21-P0-01` & `T21-P0-02` materially **strengthened the V6 emergency shield (`B0_V6_emg`: `66.99 -> 68.14 DS`, `veh: 19 -> 16`, `IP +0.037 p=0.00075`)**, and Path B (`B0_V6_full_sep`, `67.97`) now beats Path A (`67.72`), **but neither Path A nor Path B achieves `Delta_2 > 0` on `B2D-S` DEV76**, and `B0_V6_viscap` (`68.57 DS`, `+2.37 vs B0`, `+0.43 vs emg`) currently leads all 9 arms!

---

## 4. Mechanistic Root-Cause Forensics (`3e8fd8cb0` Trace Evidence)

Every discordant route between `B0_V6_full` / `B0_V6_full_sep` / `B0_V6_viscap` and `B0_V6_emg` on `3e8fd8cb0` reduces to **three clear physical mechanisms** (NOT parameter noise):

### 4.1 Route-by-Route Discordant Decomposition (`3e8fd8cb0` vs `9e29a09d2`)

| Route | Scenario | `9e29` `emg -> full` | `3e8f` `B0` | `3e8f` `emg` | `3e8f` `viscap` | `3e8f` `full` (A) | `3e8f` `full_sep` (B) | Exact First-Divergence & Failure Mechanism on `3e8fd8cb0` |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **21037** | `HazardAtSideLaneTwoWays` | 35.2 -> **100.0** | 100.0 | 53.44 | **100.0** | 53.44 | **100.0 (+46.6)** | Path B fires `yield/dv2.5` at `t=107` (`prev=6`) and rescues `TickRuntime -> 100.0`; Path A fires only 1 tick (`t=117`) and misses rescue. |
| **28008** | `T_Junction` | 48.0 -> **80.0** | 48.0 | 48.0 | 48.0 | **80.0 (+32.0)** | **80.0 (+32.0)** | Both Path A & Path B prevent `vehicle.lincoln.mkz_2020` collision (`48 -> 80`); `viscap` misses it (`48.0`). |
| **21188** | `HazardAtSideLaneTwoWays` | 36.0 -> **100.0** | 9.38 | 36.0 | **60.0 (+24)** | **60.0 (+24)** | **60.0 (+24)** | All 3 proactive arms eliminate 1 of 2 cyclist collisions (`36 -> 60`); Path B engages earliest (`t=82`, `prev=25`). |
| **18174** | `DynamicObjectCrossing` | 50.0 -> **100.0** | 50.0 | 50.0 | 50.0 | **50.0 (LOST)** | **50.0 (LOST)** | **Binary `wlf` gate failure under `d=(0,1)`** (details in §4.2): `pp=1` holds on 12 consecutive ticks `t=79..91`, but `wlf=0` suppresses action until `t=115` (1.85 s too late) -> pedestrian hit. |
| **34867** | `SignalizedJunctionLeftTurnEnterFlow` | 100.0 -> **60.0** | 100.0 | 100.0 | **60.0 (-40)** | **60.0 (-40)** | **60.0 (-40)** | **Mid-turn proactive braking harm** (details in §4.3): ALL 4 proactive arms brake mid-left-turn (`t=174..190`, `steer=-0.18..-0.28`, `v=6.9 m/s`), slowing into `nissan.patrol_2021` (`id=5122`). |
| **26872** | `NonSignalizedJunctionLeftTurn` | 100.0 -> 100.0 | 60.0 | 100.0 | 100.0 | 100.0 | **27.4 (-72.6)** | **Mid-turn proactive braking harm (Path B's ONLY big loss!)**: At `t=122`, `v=3.20 m/s`, `steer=-0.10`, Path B issues `yield/dv1.5 (brake=0.238)` while `emg` coasts (`brake=0`), delaying turn clearance into oncoming `lincoln.mkz_2020` -> `TickRuntime(1v)`. |
| **17615** | `SequentialLaneChange` | 100.0 -> 100.0 | 60.0 | 100.0 | 100.0 | **60.0 (-40)** | 100.0 | Path A fires `yield/dv1.5` at `t=32` (`v=4.68`), shifting merge timing into `mini.cooper_s_2021`; Path B waits until `t=47` (`v=6.71`) and finishes `100.0`. |
| **29073** | `HazardAtSideLane` | 39.7 -> 36.0 | 36.0 | 36.0 | 21.6 (-14.4) | 21.6 (-14.4) | 36.0 | Path B preserves `36.0`; Path A & `viscap` pick up a 3rd vehicle contact (`21.6`). |

### 4.2 Mechanism 1 — Why Path B Lost `18174` (`DynamicObjectCrossing`): Binary Dead-Stop `wlf` Gate vs Continuous `VoP_t`
- Under `9e29a09d2` (`_FIFO = 6`), `18174` had `wlf = 1, pf = 1` on ticks `t=73..78` (`v=7.44 m/s`), firing `yield/dv4.5` at `t=78` and avoiding `walker.pedestrian.0019` (`100.0 DS`).
- Under `3e8fd8cb0` (`_FIFO = 1`, `WAIT_DELAYS = (0.25, 0.50)`, `BRAKE_ONSET_LAG_S = 0.20`), the opportunity funnel shows:
  - Path A: marginal `preparation_preferred = 4,400`, nested `preparation_preferred = 1,422` (**2,978 ticks where `VoP_t > 0` was gated out by binary `wlf`/`pf`!**).
  - Path B: marginal `preparation_preferred = 2,623`, nested `preparation_preferred = 1,823` (**800 ticks gated out!**).
  - Specifically on `18174` ticks `t=79..91`, `preparation_preferred == 1` (`VoP_t > 0`) ALREADY fired on **12 consecutive ticks**, yet `waiting_loses_feasibility == 0` blocked every tick until `t=115` (`1.85 s` later) because the dead-stop test `stopping >= d_conflict` assumed ego can still halt before the conflict line under `d=0.05 s`, even though the pedestrian actually emerges and collides at `x=899.9` once reaction + deceleration plays out.

### 4.3 Mechanism 2 — Why ALL Proactive Arms Lose `34867` (`-40`) and Path B Loses `26872` (`-72.6`): Unmodeled Mid-Turn / Junction Conflict-Zone Dwell Risk
- In `preparation_value.py`, `J_prepare` evaluates only: (i) 1D longitudinal arc collision with the occluded latent hazard, (ii) rear-follower comfort/safety, and (iii) a small speed-loss penalty.
- It has **zero representation of crossing/oncoming exposure time when ego is already committed to a curved/turning maneuver** (`34867`: `t=174..190`, `steer=-0.18..-0.28`, `v=6.9 m/s`; `26872`: `t=122`, `steer=-0.10`, `v=3.2 m/s`).
- Inside an active unprotected turn across oncoming/crossing lanes, decelerating for a speculative side occlusion **increases** dwell time in the active traffic stream — turning a clean `100.0 DS` clearance (`B0_V6_emg`) into a side/front impact (`60.0` on `34867`, `27.4` on `26872`). Notice that on Path B (`B0_V6_full_sep`), just those two mid-turn braking losses (`-40` + `-72.6 = -112.6` DS points) completely erased `+102.6` DS points of real rescues (`21037 +46.6`, `28008 +32.0`, `21188 +24.0`)!

---

## 5. `B2D-N` DEV Pilot16 Status (`node007`, `26296–26300`)

- Running strictly under Turn-21's `APPROVE_COMPLETE_B2DN_DEV_PILOT16_26296_26300`:
  - `26296` (`VAD`, bare) & `26297` (`VAD_V6_full@9e29a09d2`): ~2.1 h elapsed on `node007` (16 routes running serially on 1 GPU each).
  - Route 1/16 (`RouteScenario_24906_rep0`, `Town03 Accident`) completed:
    - Bare `VAD`: `DS = 26.27, RC = 26.27, IP = 1.000, Failed - TickRuntime`
    - `VAD_V6_full`: **`DS = 30.17 (+3.90 DS), RC = 30.17, IP = 1.000, Failed - TickRuntime`**
  - Route 2/16 (`RouteScenario_25727_rep0`, `Town04 AccidentTwoWays`) currently running (`~1.1 s/tick`).
  - `26298` (`VAD_V6_emg`), `26299` (`VAD_V6_geom`), `26300` (`VAD_V6_viscap`): still pending (`0` routes started) behind `24732_1` & `24732_2` (`6h33m` elapsed, near completion of their 10-route shards; `24732` remains throttled `%1` under strict outcome quarantine).

---

## 6. Three Focused Decisions Requested for Turn-22

1. **Q1 — Formal Closure of Engineering / Evaluator / Parity Deliverables (#1, #2, #5, #6, #7)**:
   - On `3e8fd8cb0` (and `turn22_readback_3e8fd8cb0.json`, `turn21_carla0915_actuation_chronology.json`, `turn21_vad_preprocessing_parity_3e8fd8cb0.json`, `v6_lockbox63_family_map.json`, `tier_l_pass3_3e8fd8cb0_report.md`), do you confirm that **`T21-P0-01` through `T21-P0-07`** and **§6.1 `VAD` parity** are now **CLOSED**, with **zero further changes** needed to `swept_footprint.py`, `actuator_envelope.py`, `b2d_v6_prospective_eval.py`, or the `/2` manifest schema?
2. **Q2 — Principled Zero-Fit V6.2 Architecture for Layer 3 (`Delta_2` Recovery on Path B vs Path A vs `viscap`)**:
   - Given the trace-verified root causes in Section 4 (Path B `B0_V6_full_sep` beats Path A and cleanly rescues `21037 +46.6`, `28008 +32.0`, `21188 +24.0`, while `B0_V6_viscap` leads at `68.57 DS`, and Path B's losses are concentrated in mid-turn dwell braking `34867`/`26872` plus binary `wlf` gating out `18174` even when `pp=1`):
   - Please diagnose the structural flaw in Layer 3 and propose **≥2 concrete, zero-fit, scenario-agnostic architectural solutions** for ONE bounded V6.2 controller revision (strictly no parameter sweep, no scenario/route rules):
     - Specifically: **(i)** how should `J_prepare` / Layer 3 model **active-turn / crossing-conflict dwell exposure** from first principles (e.g., curvature/steering-rate/lateral-crossing exposure cost or non-blocking turn clearance)? **(ii)** should Path B (`separate_physical_clock=True`) be the sole foundation going forward, and how should its `waiting_loses_feasibility` vs continuous `VoP_t` activation condition and/or `viscap` geometric speed-bound be formulated cleanly without reintroducing phantom actuator lag?
3. **Q3 — `B2D-N` DEV Pilot16 Compute Plan (`26296–26300` -> Matched V6.2 Pilot16 + G3 Witness)**:
   - Serial 16-route execution on `node007` takes ~12–15h per arm (~30h for 5 arms). Once `24732_1/2` finish freeing 2 more GPUs on `node007`, do you approve:
     - preserving `26296` (bare `VAD`, controller-invariant — reusable across V6.2!) and `26297` to completion, AND
     - sharding the pending V6.2-matched primary arms (`VAD_V6_emg`, `VAD_V6_full` [V6.2]) across 2–4 GPUs in identical town-grouped order (with captured-frame logging on bare `VAD` for exact Turn-21 §4.3 G3 shared-prefix `D^{A|B}` witness reconstruction!) so matched 3-arm V6.2 Pilot16 completes in ~4–6h before Turn-23 Lockbox dispatch?
