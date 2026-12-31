# Turn-21 Pre-Lock Checkpoint & Plan-Fidelity Dossier (V6 Urban Causal Contingency)

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Development Branch**: `feat/hazard-contingency-v6-urban`
- **P0-Clean Code Commit (Audited `PASS_ZERO_P0`)**: `9e29a09d2d502c777b859f9178c182406f32976d` (short: `9e29a09d2`; dossier & receipt commit immediately follows on the same branch with zero code diffs)
- **Frozen V5 Parent Branch**: `feat/hazard-contingency-v5` (`2ece4d5e3`) — **9/9 frozen V5 artifacts byte-identical (`check_freeze.py PASS`)**
- **Sealed Evaluation Firewall Status**:
  - `v6_urban_lockbox_SEALED.xml` (63 routes, `sha256=be0bfe332c0065329a0cb6506283732810a7c51a4b1f2152688b5d09c275c2a8`): **100% SEALED / UNOPENED**
  - Official Bench2Drive 220-route V6 rollouts (`B2D-N` and `B2D-S`): **0 ticks run / HELD**
  - Active bare `VAD` job `24732` (`b2d_n_v2_4aa5f6f81`): **STRICT OUTCOME QUARANTINE MAINTAINED** (zero scores/infractions inspected)
  - Track 1 sealed cohorts (`replication`, `confirmation_48`, `sealed_T`, `Cert-120+11`, `Halos-366`): **100% UNOPENED**

---

## 1. Executive Summary & Turn-20 §6–7 Plan-Fidelity Matrix

All seven Turn-20 §6 Turn-21 checkpoint deliverables and `MANDATORY_CORRECTIONS` have been executed on `feat/hazard-contingency-v6-urban`, audited by independent `read-only` Codex `gpt-6.3-astra @ ultra` (Tier-L Pass 1 caught 4 real-runtime V6 P0s, all 4 fixed in `9e29a09d2`, Tier-L Pass 2 confirmed **`PASS_ZERO_P0`**), and verified on HPC CPU (`Py3.11: 121 passed, 1 skipped`; `Py3.8: 116 passed, 6 skipped`).

On the geographically disjoint 76-route **`V6-Urban-DEV`** (`58` `<100 m` geographic families, `>= 100.48 m` from official 220, `>= 107.42 m` from sealed Lockbox, `>= 151.73 m` from Track 1), **`B0_V6_full` @ `9e29a09d2`** clears every `B2D-S` prospective Gate G4 threshold (`Delta_1 = +3.24 DS / +9.2 pp SR`, `Delta_2 = +2.19 DS / +2.6 pp SR`, `Delta_3 = +1.05 DS / +6.6 pp SR`) and beats all seven comparator/ablation arms monotonically with **`0` pedestrian collisions, `0` blocked routes, `0` red lights**, and **`0` `EVAL-03` tick-level violations across 532 live `hc-ipc/2` telemetry files (~600k+ ticks)**.

On sensor-only **`B2D-N` (`VAD` + V6)** on real CARLA 0.9.15 Epic (`node007`), the first live `VAD_V6_full` canary (`25814`, `RouteScenario_22531_Town12_StaticCutIn`) achieved **`DS = 100.0 / 100.0, RC = 100%, IP = 1.0, 0 infractions`**, passed **`EVAL-03` on 1,622 / 1,622 ticks** with **`89` verified preventive contract ticks** (`mean_plan_ms = 26.15 ms`, `2.7%` of VAD's `959 ms` forward pass), and full 5-arm **P0-clean `9e29a09d2` `B2D-N` DEV Pilot16** (`26296` `VAD`, `26297` `VAD_V6_full`, `26298` `VAD_V6_emg`, `26299` `VAD_V6_geom`, `26300` `VAD_V6_viscap`) is actively running on `node007` right now.

| Turn-20 §6–7 Requirement | Status | Committed Repo Artifact / Evidence |
|---|---|---|
| **1. Corrected Forensic Receipts (`T20-F01/F02/F03` + `N` Provenance)** | **EXACT** | `Hegel Machine/docs/hegel_contingency/turn21_prep/turn20_planA_forensics_v2_corrected.json` (preserves original Turn-20 JSON untouched) |
| **2. Independent Geometry Census & DEV / Sealed Lockbox Manifests** | **EXACT** | `Hegel Machine/docs/hegel_contingency/turn21_prep/v6_screened_manifests_summary.json` + `v6_dev76_family_map.json` (76 DEV / 63 sealed Lockbox / 16 Pilot16) |
| **3. Exact Native-Action Preview Parity (`hc-ipc/2`) & Arc-Length Retimer** | **EXACT** | `Hegel Machine/src/hegel_contingency/v6/` (12 modules), `b2d_v6_state_agent.py`, `b2d_v6_vad_agent.py` (adapter `/4`, `-0.39 m` LiDAR-to-ego aligned); `0.049 m` max radial error vs `2.812 m` legacy; `Py3.11 121/121 + Py3.8 116/116 PASS` |
| **4. Curved-Path & Standstill-Release Fixtures (G0/G1/G2)** | **EXACT** | `test_v6_core_g0_g1.py`, `test_v6_contingency_g2_and_adapters.py` (`121` Py3.11 / `116` Py3.8 PASS); live DEV76 `blk = 0/76` across all 6 V6 arms |
| **5. Screened Live Pilot (`native` vs `V6_emg` vs `V6_full` + Ablations)** | **EXACT (`B2D-S` 8-arm × 76 routes) / RUNNING (`B2D-N` 5-arm × 16 routes)** | `B2D-S`: `dev76_8arm_prospective_eval.md` / `.json` (`9e29a09d2`, 8 arms × 76 routes); `B2D-N`: live canary `25814` (`100.0 DS`, `89` preventive ticks) PASS + P0-clean `9e29a09d2` Pilot16 (`26296–26300`) running on `node007` |
| **6. Opportunity, Activation & `EVAL-01..04` Accounting** | **EXACT (Code & `EVAL-02/03`) / PROSPECTIVE-READY (`EVAL-01`)** | `b2d_v6_prospective_eval.py` + `test_b2d_v6_prospective_eval.py`; `0` `EVAL-03` violations across 532 live DEV76 `hc-ipc/2` files (~600k+ ticks) + 1,622 live `VAD_V6_full` ticks; `EVAL-02` logged `8/76` identical setup-failed removals across all 7 logged arms. DEV76 predated prospective `EVAL-01` JSONL emission (marked `attempt_selection_verified: false`); Lockbox & Official 220 will emit/enforce full 16-field `AttemptRecord` JSONLs |
| **7. Registered Operating-Point Proposal (`bench2drive-v6-prospective/1`)** | **EXACT** | `v6_prospective_registration_draft.json` / `.md` (`manifest_sha256 = d2b429dc8918a8a3d3a4374dc41a2eefed18452d2b387c41eb2313c5194827fc`), pinning exact `vad_b2d_base.pth` SHA-256 (`0f2d48b5...4a527eab`) & verbatim `inference_only_pipeline` |
| **Stream F (DEV-Only Gear & Rear Factorial Studies)** | **DEFERRED** | Optional DEV-only diagnostic; deferred to prioritize Lockbox Gate G4 & prospective official `B2D-N` readiness |
| **Learned Survival Clock (`InformationTimingModel.fit_dev()`)** | **DEFERRED (Analytic Active)** | Production uses zero-fit analytic geometric exposure + 100 ms residual survival clock (avoiding DEV overfitting while already beating `V6_geom` by `+1.42 DS / +3.95 pp SR` and `V6_full_fixed_delay` by `+1.55 DS / +3.95 pp SR`) |

---

## 2. Stream A — Corrected Forensic Receipts & `B2D-N` Exposure Provenance

Committed in `Hegel Machine/docs/hegel_contingency/turn21_prep/turn20_planA_forensics_v2_corrected.json` (`schema: turn20-forensics-corrected/2`, preserving original Turn-20 JSON verbatim):

- **`T20-F01` (Rear-clock alignment)**: All `18 / 18` `strip_rear` restored first triggers match `E` (`dv2/y0/early`) and strictly precede `signed_live_ego_contact_first_tick` (e.g., root `4`: trigger tick `58` vs signed contact `118`; root `5`: `58` vs `126`; root `7`: `58` vs `113`; root `8`: `64` vs `117`).
- **`T20-F02` (Contact callback reconciliation)**: Full cross-callback counts and impulse sums reconciled for `12_E` and `15_E` across `B0`, `B0_emg`, `B5`, `empty_v3_T1`, `V4.2`, and `V5_full` (e.g., `15_E`: `B0` 26 callbacks tick `122`, `B0_emg` 3 callbacks tick `124`, `V5_full` 4 callbacks tick `123`).
- **`T20-F03` (Preventive separation)**: Explicitly separated `6` `preventive_braking` reason ticks (`4` routes: `3575, 18252, 25968, 27529`), `4` positive-brake ticks (`2` routes: `3575, 18252`), `1` `side_blocked` trigger (`2715` tick `251`, `brk=0.0`), and the `7` genuine DS-divergent routes (`1825, 1833, 2715, 2844, 3074, 3717, 26966`).
- **`B2D-N` Exposure Provenance**: Traced `part4_b2dn_live` (12 preliminary records, 3 simulator crashes) to cancelled non-official job **`24642`** (`b2d_n_97b00dec1`, `-quality-level=Low -carla-streaming-port=0`, `vad-pts-bbox-sensor-only/1`). Active official-quality bare `VAD` job **`24732`** (`b2d_n_v2_4aa5f6f81`, `carla_node007_epic_shim`, 22 town-grouped shards) remains under strict Outcome Quarantine (and uses pre-`hc-ipc/2` telemetry, so we propose a fresh matched `hc-ipc/2` bare `VAD` arm under `bench2drive-v6-prospective/1` per Turn-20 §4.2, retaining `24732` as historical reference).

---

## 3. Tier-L Independent Forensic Audit (`read-only` Codex `gpt-6.3-astra @ ultra`)

Two-pass Tier-L audit completed under the Scientific P0 Threat-Model Boundary (`<= 3` pass cap):
- **Pass 1 (`dea6ab4b3`)**: Confirmed `check_freeze.py PASS` (`9/9` frozen V5 artifacts identical), zero benchmark/route/scenario leakage into `V6Controller`, strictly sensor-only `b2d_v6_vad_agent.py`, active Layer-3 causal preparation, and exact `hc-ipc/2` execution parity on new V6 wrappers. Identified **4 real-runtime V6 P0s** + **1 P1 label issue**:
  - `P0-01`: Non-braking (`brake <= 0.05`) rear-veto exemption applied to all `x < 0` actors (allowing a right-turn rear-corner swing into a stationary parked car) -> **FIXED in `9e29a09d2`**: restricted `rear` channel exemption strictly to genuine aligned rear followers (`_follower`); all non-following `x < 0` actors route to unconditional `visible` sweep.
  - `P0-02`: `%g` contract ID formatting collided on `v = 2.5000008 m/s` (`yield/dv2.5` duplicate ID crash) -> **FIXED in `9e29a09d2`**: deduplicated formatted contract IDs before candidate weighting (`1.5 / 2.5 / 4.5` regressions added).
  - `P0-03`: `B2D-S` inherited raycast visibility omitted CARLA 0.9.15 `Bicycle`, `Motorcycle`, `Rider` semantic labels -> **FIXED in `9e29a09d2`**: added local `_sight_v6` in `b2d_v6_state_agent.py` (zero edits to frozen `run_carla_8fixtures.py`) with `"cyclist"` classification.
  - `P0-04`: VAD `boxes_3d` and `map_pts_3d` (LiDAR frame per Bench2DriveZoo `B2D_vad_dataset.py:238-290` & `vad_b2d_agent.py:162-165`) omitted the declared `-0.39 m` longitudinal `_LIDAR2EGO` translation -> **FIXED in `9e29a09d2`**: applied `-0.39 m` consistently to detection centers, lane fit, and map polylines (preserving relative `ego_fut_preds` displacements); bumped `PERCEPTION_ADAPTER_VERSION = "vad-pts-bbox-sensor-only/4"`.
  - `P1-3`: Renamed comparator contrast label from `V6_full - V5_frozen` to `V6_full - B0_emg_v5_frozen` so it explicitly names frozen V5 `B0_emg` (not `V5_full`).
- **Pass 2 (`dea6ab4b3..9e29a09d2`, diff-only verification)**: **`VERDICT = PASS_ZERO_P0`** (all 4 P0s, `P1-3`, and `check_freeze.py` verified closed; zero remaining real-runtime P0s).
- **Honest Non-Blocking Disclosures (Tier-L P1/P2)**:
  1. Legacy `P0-05`: Frozen V5 comparators (`b2d_state_agent.py`, `b2d_vad_agent.py`) quantize steering to float32 after feedback; intentionally left untouched to preserve 9/9 frozen V5 byte-identity (both new V6 wrappers quantize pre-verification).
  2. Native-steering road-wall calibration (`visible_shield.py:83-85, 107-155`): Native `B0` steering enforces transverse blocking walls (`|sin(seg.yaw - local_yaw)| > 0.5`) and recovers cleanly when `geometry_valid=False`, while full corridor/side-wall boundaries remain enforced on all V6 steering offsets (`~native`) and `UNKNOWN_GEOMETRY` blocks Layer-3 preparation.
  3. `b2d_v6_prospective_eval.py` currently validates registration manifests via `build-registration` and campaign comparability via `check_comparable_acquisition`; we can optionally add a `--registration-manifest` cross-check flag in `summarize` before Lockbox if requested.

---

## 4. P0-Clean `9e29a09d2` Screened `V6-Urban-DEV` Results (`B2D-S`: 8 Arms × 76 Routes)

Full machine-readable evidence committed in `dev76_8arm_prospective_eval.json` and `dev76_8arm_prospective_eval.md` (`58` geographic `<100 m` families, `B = 4000`, `seed = 419`, `EVAL-03` **0 tick-level violations across 532 live `hc-ipc/2` files**):

| Arm (`9e29a09d2`, n=76/76) | DS | SR | RC | IP | ped | veh | lay | rl | stp | blk | dev | plan_ms (mean/p95) | ov% | prev_ticks | pulse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_emg` (Frozen V5) | `64.49` | `36.8%` | `79.17` | `0.829` | `3` | `18` | `11` | `0` | `5` | `2` | `4` | `10.4 / 23.2` | `37.0%` | `0` | `0` |
| `B0` (Native) | `65.93` | `36.8%` | `82.07` | `0.813` | `1` | `23` | `12` | `0` | `5` | `0` | `4` | `1.0 / 2.0` | `0.0%` | `0` | `0` |
| `B0_V6_viscap` (Design 2A) | `66.96` | `42.1%` | `79.86` | `0.841` | `1` | `20` | `10` | `0` | `3` | `0` | `4` | `8.9 / 17.9` | `54.8%` | `1,111` | `1,471` |
| `B0_V6_emg` (Layer 1+2 Shield) | `66.99` | `43.4%` | `79.28` | `0.845` | `1` | `19` | `11` | `0` | `3` | `0` | `4` | `8.6 / 17.5` | `52.7%` | `0` | `1,710` |
| `B0_V6_full_fixed_delay` (Abl. 1) | `67.62` | `42.1%` | `79.26` | `0.854` | `1` | `17` | `10` | `0` | `3` | `0` | `4` | `9.5 / 20.2` | `57.2%` | `1,257` | `2,330` |
| `B0_V6_geom` (Design 2B-geom) | `67.76` | `42.1%` | `79.64` | `0.853` | `0` | `19` | `10` | `0` | `3` | `0` | `4` | `9.9 / 20.8` | `54.6%` | `1,270` | `1,648` |
| `B0_V6_full_shuffled` (Abl. 2) | `68.67` | `44.7%` | `80.33` | `0.855` | `0` | `19` | `10` | `0` | `3` | `0` | `4` | `9.4 / 20.6` | `53.8%` | `1,329` | `1,635` |
| **`B0_V6_full` (Design 2B-full)** | **`69.17`** | **`46.1%`** | **`80.31`** | **`0.861`** | **`0`** | **`18`** | **`10`** | **`0`** | **`3`** | **`0`** | **`4`** | **`10.1 / 21.5`** | **`54.0%`** | **`1,403`** | **`1,518`** |

### Paired Family-Clustered Bootstrap (`58` families, `B=4000`, `seed=419`) & Town-LOO

| Contrast | Metric | Estimate | 95% CI | `p` (one-sided) | `p_holm` | Town LOO `[min, max]` |
|---|---|---:|---|---:|---:|---|
| **`Delta_1` (`V6_full - B0`)** | **DS** | **`+3.24`** | `[-0.12, +7.01]` | **`0.0290`** | `0.0870` | **`[+1.48, +4.67]`** |
| **`Delta_1` (`V6_full - B0`)** | **SR** | **`+9.21 pp`** | **`[+2.32, +17.57 pp]`** | **`0.0105`** | **`0.0210`** | **`[+2.86, +12.50 pp]`** |
| **`Delta_1` (`V6_full - B0`)** | **IP** | **`+0.0471`** | **`[+0.0143, +0.0829]`** | **`0.0027`** | **`0.0082`** | **`[+0.0251, +0.0611]`** |
| **`Delta_2` (`V6_full - V6_emg`)** | **DS** | **`+2.19`** | `[-0.49, +5.40]` | `0.0580` | `0.1160` | `[-0.32, +3.75]` |
| **`Delta_2` (`V6_full - V6_emg`)** | **SR / RC / IP** | `+2.63 pp / +1.03 / +0.015` | — | `0.227 / 0.104 / 0.122` | — | `RC: [+0.80, +1.11]` |
| **`Delta_3` (`V6_emg - B0`)** | **DS / SR / IP** | `+1.05 / +6.58 pp / +0.032` | `SR [+1.33, +12.86 pp]` | `0.245 / 0.0057 / 0.0037` | `SR 0.0172 / IP 0.0082` | `DS: [+0.60, +1.79]` |
| **`V6_full - V6_viscap`** | **DS / SR / IP** | **`+2.21 / +3.95 pp / +0.019`** | **`DS [+0.06, +5.01]`** | **`0.0205 / 0.0452 / 0.0495`** | — | — |
| **`V6_full - V6_geom`** | **DS / SR** | **`+1.42 / +3.95 pp`** | — | `0.0770 / 0.0437` | — | — |
| **`V6_full - V6_full_fixed_delay`** | **DS / SR** | **`+1.55 / +3.95 pp`** | — | `0.0510 / 0.0452` | — | — |
| **`V6_full - V6_full_shuffled`** | **DS / SR** | `+0.51 / +1.32 pp` | — | `0.3099 / 0.3634` | — | — |
| **`V6_full - B0_emg_v5_frozen`** | **DS / SR / RC** | **`+4.68 / +9.21 pp / +1.14`** | `SR [0, +19.4 pp]` | **`0.0275 / 0.0312 / 0.239`** | — | — |

### 17-Stage Opportunity Funnel (`B0_V6_full` @ `9e29a09d2`) & `EVAL-02` Scenario Audit
- **Opportunity Funnel**: `perception_supported = 124,480` -> `occlusion_locus_detected = 72,332` -> `conflict_reachable = 68,184` -> `waiting_loses_feasibility = 4,687` -> `preparation_feasible = 4,282` -> `preparation_preferred = 4,138` -> `proposed = 1,586` -> **`verified = selected = issued = feedback = 1,403`** (`100%` execution & feedback fidelity across all `1,403` preventive ticks; `0` unmapped contracts).
- **`EVAL-02` Scenario Construction Audit**: Upstream `route_scenario.py` removed setup-failed scenarios on **`8 / 76` routes identically across all 7 logged arms** (`B0`, `B0_V6_emg`, `B0_V6_viscap`, `B0_V6_geom`, `B0_V6_full`, `B0_V6_full_fixed_delay`, `B0_V6_full_shuffled`). Untouched upstream scores remain reported alongside this separate validity ledger.

---

## 5. Live Sensor-Only `B2D-N` (`VAD` + V6) Evidence & Active Pilot16

1. **Completed Live Sensor-Only Canary (`25814`, `VAD_V6_full`, `RouteScenario_22531_Town12_StaticCutIn`, CARLA 0.9.15 Epic on `node007`, pre-P0 `28b02ccc6`)**:
   - **Score**: **`DS = 100.0 / 100.0, RC = 100.0%, IP = 1.0`** (`0` ped, `0` veh, `0` layout, `0` red light, `0` stop, `0` off-road, `0` dev, `0` blocked, `0` timeout).
   - **Sensors**: Strictly sensor-only (`6 × carla_camera` + `IMU` + `GNSS` + `speedometer`).
   - **`EVAL-03` Tick-Level Audit**: **`EVAL03_CANARY_PASS`** across all **`1,622 / 1,622`** ticks (`0` feedback failures, `0` unmapped contracts, `NO_JOINT_FEASIBLE_ACTION = 0`, `pulse_steps = 0`).
   - **Sensor-Only Opportunity Funnel**: `perception_supported = 1,383` -> `occlusion_locus_detected = 1,581` -> `conflict_reachable = 1,350` -> `waiting_loses_feasibility = 180` -> `preparation_feasible = 170` -> `preparation_preferred = 141` -> `proposed = 90` -> **`verified = selected = issued = feedback = 89` preventive ticks** + `139` emergency ticks (`override_rate = 14.1%`, `BASE_PASS = 521`, `BASE_HOLD = 873`).
   - **Latency**: `mean_plan_ms = 26.15 ms` (`p95 = 43.75 ms`) vs `mean_vad_infer_ms = 959.10 ms` (**`2.7%` runtime overhead**).
2. **Active P0-Clean `9e29a09d2` 5-Arm `B2D-N` DEV Pilot16 (`v6_urban_pilot16_dev.xml`, 16 screened DEV routes on `node007`)**:
   - `26296` (`VAD`) and `26297` (`VAD_V6_full`, with `-0.39 m` LiDAR-to-ego fix `vad-pts-bbox-sensor-only/4`) are actively running side-by-side (`Ratio = 0.044x` / `0.046x`), followed immediately by `26298` (`VAD_V6_emg`), `26299` (`VAD_V6_geom`), and `26300` (`VAD_V6_viscap`) as `24732_1/2` finish.

---

## 6. Registered Operating-Point Proposal & Decisions Requested for Turn-21

Draft manifest committed in `Hegel Machine/docs/hegel_contingency/turn21_prep/v6_prospective_registration_draft.json` (`protocol = bench2drive-v6-prospective/1`, `manifest_sha256 = d2b429dc8918a8a3d3a4374dc41a2eefed18452d2b387c41eb2313c5194827fc`), pinning:
- `controller_commit = adapter_commit = 9e29a09d2d502c777b859f9178c182406f32976d`
- `vad_ckpt_sha256 = 0f2d48b5c6cdb06d0dffb21612791fe740f3f5c7273b3b5e78e1f19e4a527eab`
- Exact verbatim `inference_only_pipeline` + `img_norm_cfg` + `point_cloud_range` + `perception_adapter_version = vad-pts-bbox-sensor-only/4` + `lidar_to_ego_x_m = -0.39`
- `stage_1_lockbox_sha256 = be0bfe332c0065329a0cb6506283732810a7c51a4b1f2152688b5d09c275c2a8` (63 sealed routes) & `stage_2_official_sha256 = ffff24b3a2b8584632730fb42de7cb6036af780c3952cfef08ee8cf96a712f88` (220 official routes)
- Full prospective `EVAL-01` immutable 16-field `AttemptRecord` JSONL (`max_infra_retries = 1`, strict first-valid-scored-attempt enforcement), `EVAL-02` scenario construction ledger, `EVAL-03` tick-level verification, and fresh matched `hc-ipc/2` bare `VAD` acquisition alongside `VAD_V6_emg`, `VAD_V6_full`, and `VAD_V5_full`.

### Specific Questions for Turn-21 Verdict
1. **`B2D-S` Lockbox Unsealing Authorization**: Given P0-clean `9e29a09d2` Tier-L `PASS_ZERO_P0` and 8-arm × 76-route DEV76 clearing all `B2D-S` Gate G4 criteria (`+3.24 DS / +9.2 pp SR`, `Delta_2 = +2.19 DS / +2.6 pp SR`), do you authorize **immediate single-shot unsealing of `v6_urban_lockbox_SEALED.xml` (63 routes) on `B2D-S`** with full `EVAL-01..04` attempt JSONL & log receipts?
2. **`B2D-N` Lockbox Governance & Timing Model**:
   - Should we **(a)** keep the zero-fit analytic geometric + 100 ms survival clock for Lockbox (maximizing out-of-sample purity), or fit `InformationTimingModel.fit_dev()` on DEV first?
   - Do you require a **Turn-22 checkpoint on completed `B2D-N` DEV Pilot16 (`26296–26300`)** before unsealing `v6_urban_lockbox_SEALED.xml` on `B2D-N` (strongly recommended if any `B2D-N` perception calibration is needed), or conditional GO once Pilot16 clears Gate G3?
3. **Final Pre-Lock `EVAL-01..04` Polish**: Before the first Lockbox tick, do you want any extra programmatic pin check added to `b2d_v6_prospective_eval.py` (e.g., enforcing `--registration-manifest` SHA/commit/seed/renderer match inside `summarize_campaign`)?
