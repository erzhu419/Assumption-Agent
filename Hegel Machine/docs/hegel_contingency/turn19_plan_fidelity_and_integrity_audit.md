# Turn 19 — Plan-Fidelity, Anti-Cheating, and Protocol-Integrity Audit

- **Repository**: https://github.com/erzhu419/Assumption-Agent
- **Branch**: `feat/hazard-contingency-v5`
- **Frozen Controller Base**: `c61191ab2b4952aff545ef570a671f8621afaf1f` (`check_freeze.py` **PASS**; zero frozen files modified across `c61191ab2 -> 97b00dec1 -> HEAD`).
- **Scope**: Audits every binding Turn-18.5 token (`APPROVE_A2_I_EMPIRICAL_FAST_TRACK`) against executed artifacts on HPC and committed receipts under `Hegel Machine/docs/hegel_contingency/turn19_receipts/`.

---

## 1. Turn-18.5 Plan-vs-Execution Matrix

| Turn-18.5 Binding Item | Classification | Verifiable Evidence / Artifact |
|---|---|---|
| `FREEZE_V5_FULL` / `NO_CONTROLLER_EDITS` | **EXACT** | All 9 `frozen_controller_digests` (`contingency_arms.py`, `lattice.py`, `locus_arrival.py`, `braking_profile.py`, `tree_runtime.py`, `_native_kernel.py`, `lattice_kernel.c`, `empty_v3_T1_tree.json`, `empty_v3_T1_support.json`) match bit-for-bit across `t185_empirical_registration_v1`, `b2d_s_external_registration_v1`, and `b2d_n_external_registration_v1`; `check_freeze.py` PASS. |
| `CLOSE_FORMAL_V44_RELEASE_ATTEMPT` / `PRESERVE_V44_DIGEST_C2C020C1` / `PRESERVE_FAILED_V44_READINESS` | **EXACT** | `t185_empirical_registration_v1.json.gz` explicitly declares `formal_v44_release_authorized=false`, `historical_v44_readiness="FAILED"`, `statistical_release_certificate=false`; historical Turn-18 receipts untouched. |
| `REQUIRE_OFFLINE_GHOST_TRACK_ATTRIBUTION_CORRECTION` | **EXACT** | `turn19_receipts/turn19_forensics.json` (`ghost_track_attribution`) verifies `_r8_enabled=False`, `stored_solids_active=False`, `visible_rear_tracks=[]`, `age_ticks=1`, and negative `monitor_record_V5.front_margin_m` on all 3 DEV episodes (`crit_v1:4/E_R`, `stress_v1:4/E_R`, `crit_v1:71/E_R`). |
| `T18-01`, `T18-02`, `T18-07`, `T18-08` + `CRIT-90` Canary | **EXACT** | `CRIT-90` canary (`24473`) passed `16/16` (`angular_velocity_unit="deg/s"`, shared-prefix reuse verified, `16/16` journal rows). Stage 1B (`24516`) logged `1,154` cumulative journal rows across `144` shard-arm manifests (`attempt_history_valid=true`). |
| `STOP_ON_FIRST_SUBSTANTIVE_FAILURE_OR_INVALIDITY` + `HOLD_CERT_120_PLUS_11` | **EXACT** | `gate_sel_v2` (`24569`) signed `stage_selection_receipt_v1.json` (`receipt_digest=8253b692...`), ran CLI `verify-receipt` -> exit `42` (`STOP_INVALID_PANEL`, `incH=3`, `11/E_R` `B5` right-censored), and stopped permanently (`next_stage_submitted=null`). `replication`, `confirmation`, and `Cert-120+11` remain **100% unopened**. |
| `REQUIRE_NEW_GEOMETRY_SCREENED_PROFILING_XML` | **EXACT** | `routes_devtest.xml` and `dev10` excluded. Generated `b2d_screened_profile3.xml` (`sha256=22f1a8d7...`) via geographic firewall with `> 100 m` continuous clearance from `bench2drive220.xml` and all project cohorts; used for all `B2D-N` live GPU smoke runs (`route 23199`). |
| `APPROVE_B2D_S_MATCHED_CPU_LADDER` + `REQUIRE_EXACT_220_ROUTE_BIJECTION` | **EXACT** | All 6 zero-crash arms (`B0`, `B0_emg`, `B5`, `V4.2`, `V5_full`, `CARLA_BASIC`) achieved `220/220` unique route bijection (`complete=True`), verified against `b2d_s_external_registration_v1.json` (`official_xml_sha256=ffff24b3...`, `expected_route_ids_digest=5695cebc...`, `scenario_and_junction` exact Traffic Signs scoring). |
| `B2D-S` `CARLA_BEHAVIOR_NORMAL` & `PDM-Lite` | **MODIFIED_OR_DEFERRED** | `CARLA_BEHAVIOR_NORMAL` ran across all 22 shards (`217/220` recorded) and suffered `91` deterministic upstream CARLA 0.9.15 crashes (`behavior_agent.py:290 NoneType.is_junction`); disclosed non-strictly with zero editing of upstream CARLA. Optional P2 `PDM-Lite` deferred to avoid external dependency churn while `B2D-N` `VAD` Trio runs. |
| `B2D-S` offline scorer update (`6664aa005`) | **MODIFIED_OR_COMPROMISED** | `b2d_external_eval.py` (offline scorer only; `b2d_state_agent.py` & all frozen controllers 100% unchanged) was updated prior to unembargoed scoring solely to recognize Bench2Drive's 4 standard driving-failure terminal statuses (`Failed - TickRuntime`, `Failed - Agent got blocked`, `Failed - Agent deviated from the route`, `Failed - Route timed out`) rather than treating driving failures as infra crashes. Disclosed transparently. |
| `APPROVE_B2D_N_VAD_TRIO` + `REQUIRE_SENSOR_PRIVILEGE_ISOLATION` | **EXACT (IN-FLIGHT FOR TURN-20)** | `HegelB2DVadAgent` (`97b00dec1`) strictly isolates 6 onboard RGB cameras + IMU + GPS + SPEED (`0` overhead `bev` camera, `0` `CarlaDataProvider`/simulator truth, frozen `vad-pts-bbox-sensor-only/1` digest `17ab1f80...`, `73/73` Py3.11 + `73/73` Py3.8 IPC tests PASS). Signed `b2d_n_external_registration_v1.json` (`digest=2efff73c...`), passed 4/4 live GPU smoke on route `23199`, and launched official 220-route Trio (`24642->24643->24644`) on `node007` (`6/220` `VAD` Completed at snapshot). |
| `NO_EVOAD_CROSS_BENCHMARK_FABRICATION` | **EXACT** | Zero cross-benchmark numerical comparisons against EvoAD anywhere in code, receipts, or dossier. |

---

## 2. Anti-Cheating, Mechanism-Activation & Outcome-Embargo Verification

1. **Zero Outcome Contamination / Strict Embargo Honored**:
   - Track 1 Stage 1B (`selection_v4`) ran to 100% completion (`1,152/1,152` cells) and signed its stopping receipt (`8253b692...`) **before** any `B2D-S` official score was computed or inspected.
   - Zero tuning or controller edits occurred after seeing either Track 1 Stage 1B or `B2D-S` outcomes.
2. **Real Mechanism Activation Verified (Not Inert)**:
   - **Track 1 Blind Stage 1B**: `V5_full` actively altered trajectory outcomes relative to `B0_emg` on `19/48` blind `E` roots (`18` rescues, `1` loss; `+6/0` over parent `empty_v3_T1`, `+4/0` over `V4.2`) and `1/48` `E_R` roots (`+1/0`), with `2` strict dual-reference rescue families.
   - **Track 2 `B2D-S` (`293,927` live steps)**: `V5_full` executed `135,281` `visible_emergency` overrides, `350` `rear_gap_reject`, `24` `physical_veto`, `12` `recovery_handoff`, `6` `preventive_braking` ticks (`5/220` routes), and `1` `side_blocked` — demonstrating both active emergency protection (`-42%` pedestrian crashes, `-11%` vehicle crashes) and selective `CALIBRATED_GUARD` OOD abstention (`+2.33 DS / +2.73 pp SR` over uncalibrated `B5`).
   - **Track 2 `B2D-N` Live GPU Smoke (`route 23199`)**: `VAD_V5_full` processed live 6-camera `VAD_base_e2e_b2d` detections (`1,122` front, `384` side, `1,586` rear, `55` occluder, `703/1,046` valid map geometry steps) and executed `305` live overrides (`29.2%`) via the frozen `c99_lattice_v1` Python 3.11 IPC worker, achieving `DS = 100.0`.
3. **Zero Silent Retries or Data Filtering**:
   - Track 1 Stage 1B records all `1,154` physical attempts (`1,152` PASS + `2` recorded infra retries) in the signed cumulative journal (`attempt_history_valid = true`).
   - `B2D-S` includes every route in `bench2drive220.xml` (`220/220` bijection on all 6 strict arms) with zero route exclusions; `CARLA_BEHAVIOR_NORMAL`'s `91` upstream crashes are reported verbatim.
4. **Live-Simulator `B2D-N` Adapter Compatibility Fixes (Non-Frozen, Pre-Registration)**:
   - Commits `c062e3c53`, `bc1feb046`, and `97b00dec1` modified **only** non-frozen `B2D-N` adapter files (`b2d_vad_agent.py`, `track_n_vad.py`, and their unit tests) prior to signing `b2d_n_external_registration_v1.json` and launching `24642–24644`. Specifically: resolving `bench2driveMMCV` & matching upstream `can_bus`/`ego_lcf_feat`, accepting finite neural standstill `dy < 0` jitter matching upstream `PIDController`, and clamping CARLA `SpeedometerReader` signed brake-rebound negative values (`-1e-4 m/s`) to `0.0`.
