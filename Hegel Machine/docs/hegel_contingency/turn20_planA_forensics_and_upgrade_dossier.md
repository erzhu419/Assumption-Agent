# Turn 20 — Plan A Engineering P0 Closure, Archived Forensic Root Causes & Next-Gen Urban-Positive Upgrade Proposal

**Repository**: https://github.com/erzhu419/Assumption-Agent  
**Branch**: `feat/hazard-contingency-v5`  
**Frozen Controller Guarantee**: All 9 frozen controller files remain **byte-identical** to `c61191ab2` (`check_freeze.py PASS`); Track 1 Stage 1B signed stop (`8253b692...`) and all sealed cohorts (`replication`, `confirmation`, `Cert-120+11`, `Halos-366`) remain **100% untouched / unopened**.

---

## 1. Strategic Context & User Decision After Turn 19

The user reviewed your Turn-19 ruling carefully and made two explicit strategic decisions:
1. **Defer manuscript drafting (`BEGIN_MANUSCRIPT` paused)**: While Track 1 blind `S1+S2` shows a large in-domain gain (`32/32` vs `14/32`, `+56.25 pp`), on the **public external benchmark Bench2Drive-220** our frozen `V5_full` currently sits at **`-4.07 DS / -3.64 pp SR` vs `B0`** (`-0.01 DS` tie vs `B0_emg`, with only `6` preventive ticks across `293,927` steps), and sensor-only `B2D-N` (`VAD`) had not yet yielded results. The user's explicit research bar before freezing for publication is a **decisive, indisputable POSITIVE gain on the official public Bench2Drive-220 benchmark** (especially on sensor-only `VAD` where bare `VAD` achieves `~42.35 DS / 15.0% SR`, and on `B2D-S` vs `B0` / `CARLA_BASIC`) — surpassing the relative benchmark margin of post-deployment self-evolution methods such as EvoAD (`~+4.5 to +5.5 PDMS` on NAVSIM) under a strictly zero-leakage protocol.
2. **Fix all Turn-19 engineering/evaluation bugs FIRST & diagnose exact root causes from archived data (Plan A)**: Before designing any controller upgrade, we cancelled queued `B2D-N` overlay jobs (`24643`/`24644`), repaired every engineering P0 you flagged, diagnosed a critical CARLA GPU rendering bug on `node007`, and ran complete read-only forensics over our archived Track 1 (`1,152` episodes) and `B2D-S` (`1,320` routes) tapes.

---

## 2. Turn-19 Engineering & Infrastructure P0s — Closed & Verified (`4aa5f6f81`)

### 2.1 Upstream-Parity Offline Scorer & Read-Only `B2D-N` Join (`b2d_external_eval_v2.py`)
- Preserved original `b2d_external_eval.py`, `test_b2d_external_eval.py`, and all `turn19_receipts/*` untouched.
- Added separately versioned `Hegel Machine/scripts/hegel_contingency/b2d_external_eval_v2.py` (schema `bench2drive-external-eval/2`) implementing exact single-vote upstream `Thinklab-SJTU/Bench2Drive` (`c10a3a91`, `tools/ability_benchmark.py` `5175baabc...`) Traffic Signs parity plus `reconcile-v1` CLI and read-only `merge_and_score_b2d_n_arm` (attempt ledger, contract execution audit including `/yield`, missing-metrics ledger).
- Committed full reconciliation ledger at `turn20_receipts/b2d_s_v2_reconciliation.json` (100% bit-match to `Turn19_readback.py`, non-ability metrics verified identical):

| Arm | v1 Signs | **v2 Upstream Signs** | v1 Mean Ability | **v2 Upstream Mean** | Signs Breakdown (Succ + Extra / Total) |
| --- | ---: | ---: | ---: | ---: | --- |
| `B0` | 48.95% | **60.00%** | 40.93% | **43.14%** | `36 + 21 / 95` |
| `B0_emg` | 48.42% | **60.00%** | 35.66% | **37.97%** | `35 + 22 / 95` |
| `V5_full` | 49.47% | **61.05%** | 35.78% | **38.10%** | `36 + 22 / 95` |
| `V4.2` | 48.42% | **60.00%** | 34.99% | **37.31%** | `35 + 22 / 95` |
| `B5` | 44.21% | **58.95%** | 33.65% | **36.60%** | `28 + 28 / 95` |
| `CARLA_BASIC` | 47.89% | **63.16%** | 37.66% | **40.71%** | `31 + 29 / 95` |

### 2.2 Non-Frozen `b2d_vad_agent.py` 3-Bug Repair (`vad-pts-bbox-sensor-only/2`, digest `995e8937...`)
1. **P0-N02 (Taxonomy & Config Audit)**:
   - Verified deployed `VAD_base_e2e_b2d.py` (`74548052...`) vs upstream Zoo commit `d9caa0af` (`e43af9c2...`): **0 lines differ** in `model`, `class_names`, `point_cloud_range`, `img_norm_cfg`, or `test_pipeline` (only offline training `NameMapping` and dataset paths differ).
   - Fixed `PERCEPTION_ADAPTER_SPEC["classes"]` index `5` (`traffic_cone` -> `None` instead of `"vehicle"`), bumped version to `vad-pts-bbox-sensor-only/2`, and logged per-step & summary `n_traffic_cone_raw`.
2. **P0-N03 (Full `/yield` Contract Mapping + Audit)**:
   - Extended `_CONTRACTS` with all 28 `V5_YIELD_LEVELS = (4.5, 5.5, 6.5, 8.0)` × `(-0.4, -0.25, -0.15, 0.0, 0.15, 0.25, 0.4)` yield contracts (`96` total contracts) and logged `contract_mapped` + `unmapped_contract_steps`.
3. **P0-N04 (Complete Telemetry)**:
   - Logged per-step & summary `vad_infer_ms`, `plan_ms`, `p95_plan_ms`, `step_ms`, `speed_mps`, `trigger_activate`, `emergency_active`, and `preventive_override_steps`.
4. **HPC CPU Verification**: **146/146 Py3.11** + **80/80 Py3.8** (`HC_TEST_WORKER_PYTHON` IPC) pytest PASS; `PY38_AST_OK`; `check_freeze.py PASS`.

### 2.3 `B2D-N` `node007` Infrastructure Fix & Clean Bare `VAD` Baseline Relaunch
- While monitoring the v1 bare `VAD` job (`24642`), we caught two CARLA 0.9.15 GPU crashes:
  1. `Town02` crashed `10/10` times immediately with `Signal 11` because `carla_node007_gpu_shim` forced `-quality-level=Low -carla-streaming-port=0` (which ALSO degraded RGB rendering quality relative to official Bench2Drive `Epic` quality that `VAD` was trained on!).
  2. Cross-town `client.load_world()` inside a single 6-camera `CarlaUE4` process frequently segfaulted on town transitions.
- Verified live on `node007` (`24731`, `RouteScenario_24224`, `Town02`) that removing `-quality-level=Low -carla-streaming-port=0` and stripping `"None"` eliminates the `Signal 11` crash completely (`0.049x` smooth stepping).
- Built `carla_node007_epic_shim` + 22 **town-grouped shards** (`0–1` town switches per shard, `MAX_TRIES=15`) and launched clean official-quality bare `VAD` (`24732`, `b2d_n_v2_4aa5f6f81`) across `node007`'s 4 RTX 2080 Ti GPUs as the permanent clean `B2D-N` baseline (while holding `VAD_B0_emg` / `VAD_V5_full` pending our Turn-20 design decision).

---

## 3. Complete Archived Forensic Root Causes (`turn20_receipts/turn20_planA_forensics.json`)

### Finding 1 (THE #1 URBAN BOTTLENECK): `91.64%` of `B2D-S` Emergency Braking is Standstill Deadlock (`v < 0.5 m/s`), NOT Moving Over-Braking!
- Across all `292,874` `B0_emg` steps on `B2D-S` (`134,394` emergency-active ticks = `45.89%`):
  - **`123,155 / 134,394` (`91.64%`) occurred while ego was already stopped (`speed < 0.5 m/s`)!**
  - Only `0.95%` at `0.5–2 m/s`, `3.81%` at `2–5 m/s`, `3.32%` at `5–8 m/s`, and `0.29%` at `>= 8 m/s`.
- **Root cause in `_shared_predictive_monitor` (`contingency_arms.py:3595-3624`)**: When ego is stopped (`v ≈ 0`) behind a stationary car/obstacle at close gap (e.g., exiting a parallel parking bay or creeping around a parked obstacle along a curved route), the straight-corridor monitor evaluates all targets along a **zero-steer straight ray**; `front_margin < 0` for every target, so `front_safe` is empty and line 3623 locks **`brake = 1.0, throttle = 0.0` FOREVER**.
- **Top deadlock vs moving-safety scenarios (`B0_emg` minus `B0` across all 44 Bench2Drive scenarios)**:
  - **Worst 5 (Standstill / Low-Speed Deadlock)**:
    - **`ParkingExit` (`n=5`)**: `B0 = 92.0 DS (80% SR)` -> **`B0_emg = 0.0 DS (0% SR, 0% RC)` (`ΔDS = -92.00` — costs `-2.09 DS` overall by itself, >51% of the entire `-4.06 DS` drop!)**
    - `VanillaSignalizedTurnEncounterRedLight` (`n=5`): `94.0 -> 69.2` (`ΔDS = -24.80`, `blocked 0 -> 2`)
    - `InvadingTurn` (`n=5`): `100.0 -> 79.5` (`ΔDS = -20.51`)
    - `InterurbanActorFlow` (`n=5`): `100.0 -> 84.0` (`ΔDS = -16.00`)
    - `SignalizedJunctionLeftTurnEnterFlow` (`n=5`): `84.0 -> 68.0` (`ΔDS = -16.00`)
    - *(Top 3 deadlock scenarios alone = **`-3.12 DS`** of the `-4.06 DS` gap!)*
  - **Best 6 (Moving Collision Prevention — ALREADY Strongly Positive!)**:
    - **`VehicleTurningRoutePedestrian` (`n=5`)**: `46.6 -> 76.6` (**`+30.00 DS, +40 pp SR, -4 ped`**)
    - **`HighwayExit` (`n=5`)**: `76.0 -> 84.0` (**`+8.00 DS, +20 pp SR, -1 veh`**)
    - **`SequentialLaneChange` (`n=5`)**: `50.4 -> 57.9` (**`+7.46 DS, +20 pp SR, -3 veh`**)
    - **`VehicleTurningRoute` (`n=5`)**: `39.5 -> 45.7` (**`+6.19 DS, -1 veh`**)
    - **`T_Junction` (`n=5`)**: `94.0 -> 100.0` (**`+6.00 DS, +20 pp SR`**)
    - **`EnterActorFlow` (`n=5`)**: `53.7 -> 58.8` (**`+5.13 DS, -1 veh`**)
- **Distance-normalized collision rates confirm genuine exposure-adjusted safety gain**:
  - `B0`: `20.87 km` -> `51.27 coll/10km` (`ped 5.75, veh 34.98, lay 10.54`)
  - `B0_emg`: `19.16 km` -> **`46.97 coll/10km`** (`ped 3.65, veh 33.92, lay 9.39`)
  - `V5_full`: `19.12 km` -> **`48.11 coll/10km`** (`ped 3.66, veh 33.99, lay 10.46`)
  - `B5`: `18.96 km` -> `51.69 coll/10km` (`ped 3.69, veh 34.81, lay 13.19`)
  - `CARLA_BASIC`: `20.84 km` -> `55.19 coll/10km` (`ped 7.68, veh 35.51, lay 12.00`)
- **7 DS-Divergent + 5 Preventive Routes (`V5_full` vs `B0_emg`) & Config Parity**:
  - On `5/7` DS-divergent routes (`1825 [-16.6]`, `1833 [-1.0]`, `3717 [+32.0]`, `26966 [+30.0]`, `27529 [0.0]`), `prev_ticks == []`: first divergence was `V5_full` firing `visible_emergency` (1-tick track memory) earlier than `B0_emg`.
  - On `2715` (`StaticCutIn`, the sole success loss `100.0 -> 51.92 blocked`), `first_reason_diff` at `t=251` was `v5_reason = 'side_blocked'` clamping `steer -0.0015 -> 0.0`.
  - On all 3 routes where `preventive_braking` fired (`3575`, `18252`, `25968`), both arms completed at `DS = 100.0`.
  - All 6 `B2D-S` configs used `<DEFAULT>` for `include_lane_geometry`, confirming `b2d_state_agent.py:205` resolved `False` for `B5` and `True` for `B0_emg/V4.2/V5_full`.

### Finding 2 (`12/E` Regression Root Cause PROVED 100%): CARLA `gear=0` vs `gear=1` Deceleration Bifurcation!
Exact same-clock replay (`t = 72..125`) disproves pure arrival-time coincidence and proves **Hypothesis 2 (gear/braking-response bifurcation)**:
- **`B0_emg` (`safe=True`)**: Stays at `12.75 m/s` through `t=95` -> CARLA automatic transmission shifts **`gear: 0 -> 1` at `t=100`**. When `visible_emergency` commands `brake=1.00` at `t=102`, **`gear=1` delivers `-7.23 m/s²` (`-26.78 m/s²` peak at `t=122..125`)**, decelerating from `12.06 m/s` to **`2.55 m/s`** at `t=124` (`ped_gap = 1.97 m`, SAFE).
- **`V5_full` / `empty_v3_T1` / `V4.2` / `B5` (`safe=False`)**: Preventive slowing (`0.14 m/s`, `12.70 -> 12.56 m/s` during `t=73..90`) keeps CARLA in **`gear = 0`**. When `visible_emergency` commands **`brake=1.00` EVERY tick `t=103..125`**, `gear=0` caps realized deceleration at **`-4.30 to -4.41 m/s²`** (~HALF of `gear=1`!), so `V5_full` is still doing **`8.54 m/s`** at `t=124` (`dist_73_124 = 30.39 m` vs `B0_emg 28.12 m`) and hits the pedestrian!

### Finding 3 (`E -> E_R` `18/18 -> 0/18` Collapse Root Cause PROVED 100%): Coupled Front-Rear Feasibility + `vop_b0 = -0.1985` Utility Veto
Counterfactual pure-Python replay of all 18 blind `E`-rescued roots under `E_R` (`turn20_planA_forensics.json`):
- `strip_rear_ER_triggered` = **`18 / 18`** (identical tick and contract as `E`!).
- `exact_ER` (`delay=1.3s`), `delay=0.8s`, `delay=0.5s`, `delay=0.3s`, AND `follower_tail=False` = **`0 / 18`**!
- Even `B5` (ignoring rear verification) is only **`1 / 18`** safe under `E_R` (`root 44`).
- Exact planner state on `root 4` at `t=58`: follower is closing faster than ego (`v_rear = 15.60 m/s > v_ego = 14.76 m/s` at `17.92 m` gap). All gentle contracts (`dv2/y0/early`) lose rear feasibility, leaving ONLY `dv8/y0/yield` (`j_imm = 0.413 < j_base = 0.612`, `vop_b0 = -0.1985`), so the VoP gate outputs `DEFER (delayed_option_superior)`.

---

## 4. Three Concrete Questions for Turn-20 Next-Gen Architecture Design

Given the user's goal of achieving a **clean, principled, substantial POSITIVE gain on the official Bench2Drive-220 benchmark (`B2D-N` `VAD` AND `B2D-S`)** — while keeping Track 1's sealed cohorts (`replication`, `confirmation`, `Cert-120+11`) 100% unopened until a formal pre-registered evaluation, and developing/tuning **strictly on geographically-screened DEV routes (`b2d_screened_profile3.xml` / Track 1 DEV)** with **ZERO peeking or tuning on the 220 official Bench2Drive routes** — please propose and compare **≥2 concrete architectural designs** addressing:

1. **Q1 — Urban-Safe Curved-Path & Standstill-Release Predictive Monitor (`V6_emg`)**:
   - Killing the `91.64%` standstill deadlock (`ParkingExit -92.0 DS`, `RedLight -24.8 DS`, `InvadingTurn -20.5 DS`) while preserving the `+30.0 DS` pedestrian & vehicle crash reductions!
   - Specifically, compare:
     - **Option 1A (Path-Projected Corridor + Closing/Moving Gate)**: Project visible tracks onto the **curved planned path** (`route_waypoints_local` / `VAD` predicted trajectory arc) instead of a straight zero-steer ray, AND gate stationary-obstacle braking so a stopped ego (`v < v_creep`, e.g., `1.0–1.5 m/s`) steering onto an unobstructed lateral/curved exit path (`ParkingExit`, `ParkedObstacle`) is NOT brake-locked at `1.0`, while any moving/closing threat (`closing_speed > 0` or `v_ego > v_creep` in swept path) still triggers full predictive braking.
     - **Option 1B (Trajectory-Swept Footprint Tube Shield — Unified for both `B2D-S` and `B2D-N` `VAD`)**: Directly sweep the ego vehicle footprint along the proposed short-horizon trajectory (`VAD` 3s waypoints / `B0` steered arc) against predicted obstacle motion (CV + uncertainty margin) and apply minimal deceleration / speed-cap modulation rather than binary `brake=1.0` deadlocks.
   - Which formulation has the cleanest mathematical semantics, preserves our causal nonanticipativity theory, and gives the largest zero-hack gain on BOTH `B2D-S` (beating `B0 = 69.68 / 41.82%`!) and `B2D-N` (`VAD`)?

2. **Q2 — Making Causal Occlusion Contingency Genuinely Active & High-Gain on Official Bench2Drive-220 (`VAD` + `V6_full` > `VAD` + `V6_emg` > bare `VAD`)**:
   - Why did `V5_full` only fire `6` preventive ticks on `B2D-S` (`0.002%`)? Because `empty_v3_T1` + `CALIBRATED_GUARD` leaf-support boxes were calibrated exclusively on high-speed straight corridors (`12–16 m/s`), so urban Bench2Drive speeds (`5–10 m/s`), intersections, parked rows, and crossing geometry fall outside leaf support and abstain `99.998%` of the time.
   - How should we design a **principled, physics-grounded urban occlusion-contingency layer (`V6_full`)** — using ONLY sensor-derived 3D detections + map polylines on `B2D-N` (zero simulator truth!) and observable state on `B2D-S` — so that:
     (a) it activates reliably in genuine urban occlusion/cut-in/turning-pedestrian/unprotected-intersection blind spots (NOT 0.002% abstention, and NOT B5's uncalibrated 3.85% layout-crashing spam),
     (b) it delivers a **measurable net gain over BOTH bare `VAD` (target: `+10 to +20+ DS` / `+10 to +20+ pp SR`) AND `VAD + V6_emg`**, AND
     (c) every rule/threshold is derived from physical occlusion-sightline kinematics / DEV-only screened routes with ZERO leakage from the 220 official Bench2Drive routes?

3. **Q3 — Clean Scientific & Evaluation Governance (Anti-Leakage Protocol & Track 1 Disposition)**:
   - Remember: we have ALREADY seen the 220 official `B2D-S` per-route outcomes for `V5_full` / `B0_emg` (though `B2D-N` `VAD` 220-route run `24732` is still running and we have NOT seen `VAD_V6`).
   - What exact **pre-registration, DEV-validation (using geographically disjoint `b2d_screened` routes + Track 1 DEV), and honest disclosure protocol** should govern `V6` so that:
     1. Our `B2D-N` (`VAD` vs `VAD_V6_emg` vs `VAD_V6_full` vs `VAD_V5_full`) official Bench2Drive-220 comparison is **100% prospective & uncontaminated**,
     2. Our `B2D-S` `V6` evaluation is transparently framed alongside archived `V5_full` (disclosing that `B2D-S` `V5` failure-mode diagnosis motivated the curved-corridor/standstill fix), and
     3. Track 1's still-unopened `replication` / `confirmation` / `Cert-120+11` splits remain properly guarded (and whether `12/E` gear-aware braking or `E_R` lateral/cooperative contingency belongs in `V6` or stays cleanly separated)?

Please reply in English with clear comparative analysis (≥2 concrete designs), exact mathematical/algorithmic specifications, falsification gates on screened DEV routes before any 220-route run, and binding authorization tokens for the next sprint.
