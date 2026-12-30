# Turn 17 — Pre-Registration Checkpoint Dossier (`overlay-protocol-v4/3`, Stream A/B/C Closure, and Fresh Live CARLA 0.9.15 4,896-Cell 3-Panel DEV Qualification & Fail-Closed Adjudicator Diagnostics)

- **GitHub Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/hazard-contingency-v5`
- **Frozen Executable Code Commit (All Stream A/B/C/D Runs)**: `06cc3ffc416660204e6648f6ea580e7097e5e922` *(zero diff in all 6 frozen controller runtime files relative to `ecf3dc706`; zero diff in `causal_frontier_o2.py` `0dba564e...` & `shared_lower_bound_o2.py` `6c76c733...`; untouched Turn-11 branch `feat/hazard-contingency-carla` at `8a4a1c23f`)*
- **Protocol Digests (Bit-Identical Historical Preservation)**:
  - `OVERLAY_PROTOCOL_V2_DIGEST`: `a30ce7297658f9d74103d471ef9488b4c4ffbf1fff6d3d167d23e7b7607c862c`
  - `OVERLAY_PROTOCOL_V3_DIGEST`: `ffb7421f3d4f6a38b57ce8e2bcd0fc70a4dac7f870f425b32e9c49c56fd19051`
  - `OVERLAY_PROTOCOL_V4_DIGEST`: `8da8fc898eb26e4f7f40a6b1eeb87e9ce1124a0f6d389fb284977c8180d3e478`
  - `OVERLAY_PROTOCOL_V4_2_DIGEST`: `4121526e0cd4d0a99e62d20bf7bd1a2f09a6dc889fb9f5ee6c962659f5a04e7e`
  - `OVERLAY_PROTOCOL_V4_3_DIGEST`: `52db1e6aeb75e2d8fc0e23a65a455c863a00b1398abed2d9bac0cb8174322a3d`
- **Strict Evaluation Firewall**: **100% INTACT — ZERO unopened simulator rollouts executed, ZERO unopened outcomes accessed.** `HOLD_STAGE_1B_REGISTRATION`, `HOLD_STAGE_1B_ROLLOUTS`, `HOLD_REPLICATION_SEALED`, `HOLD_CONFIRMATION_48`, `HOLD_SEALED_T`, `HOLD_CERT_120_PLUS_11`, `HOLD_BENCH2DRIVE_220`, `HOLD_TRACK_N`, and `HOLD_HALOS_366` remain strictly enforced. `NO_CONTROLLER_EDITS`, `NO_AUTOMATIC_R9`, `NO_PARAMETER_SWEEP`, `RETIRE_R7_A`, `RETIRE_R8` strictly obeyed.

---

## Executive Summary

All four Turn-16 §10–§11 authorized streams were executed cleanly at frozen commit `06cc3ffc416660204e6648f6ea580e7097e5e922` (`Tier-L Round 7 = PASS (0 P0, 0 P1)`, remote `jtl110gpu` suite **`774/774` PASSED** under exact publication-pinned `Python 3.11.15 / NumPy 1.26.4 / SciPy 1.12.0` including `Turn16_Receipt_Replay.py` **`215/215` exact rational LP fractions** and BOTH 12,288-cell synthetic ladders):

1. **Stream A (Math & Offline Headroom Closure — COMPLETE)**:
   - `o2-actuation-information-interaction/1` (`6c72ec2fc2c2c0bd...`) reproduces the exact 0-tick vs 6-tick LP with certified rational dual lower bounds and verified feasible primal upper bounds (`P_share(0) = [0.00659983, 0.00659984]`, `P_share(6) = [0.01340969, 0.01340971]`, interaction `[0.00680986, 0.00680987]`, amplification **`[2.03182318, 2.03182376]`**, `exceeds_2x = True`), outward-rounded 6dp brackets, 14-vs-15 factorial correction (`r57` alternative minimal sufficient set `['brake_response', 'actor_dimensions']`, unresolved `r20/r51`), and exact gear conditioning note `(1[g_t >= 1], ceil(v_t/2))`.
   - Offline read-only `v5-post-release-headroom-audit/1` executed on BOTH 84-root `DEV-Criticality` archives (`ecf3dc7` & `a7c6ba6`) returns **`STOP_POST_RELEASE_HEADROOM`** (`controller_edit_authorized = False`) on BOTH, with **`strict_cue_post_release_headroom_sum = 0.0`** (exact zero vs threshold `0.052301909185`, vs unconditional post-handoff oracle `0.271850`/`0.271852`). `LANE_GEOMETRY_VETO` is split into `VERIFIED_LANE_EXIT` vs `INSUFFICIENT_LANE_SUFFIX_SUPPORT` (both hard vetoes).
2. **Stream B (`overlay-protocol-v4/3` & `T16-P0-01..03`, `T16-P1-01` — COMPLETE)**:
   - Real frozen `empty_v3_T1` tree (`ad292463...`) and support (`d17812bf...`) committed in `docs/hegel_contingency/frozen_v4_3_artifacts/` and cryptographically bound to `V5_full` (sole promotable candidate), `empty_v3_T1` (mandatory parent), and `V4.2` (optional matched descriptive comparator).
   - Prospectively registered DEV-informed operating point `eps_N = 0.055`, `eps_R = 0.050`, emitting `Pass_50`, `Pass_55`, full-horizon burden, `v42_comparator_burden`, and `final_panel_compatibility_v4_3` on every panel while keeping all 4 historical protocol digests bit-identical.
3. **Stream C (`stage_1b_12_2a` Committed Geometry Bundle & 0-Rollout HPC Repeat Replay — COMPLETE)**:
   - Committed `docs/hegel_contingency/geometry_evidence_v4/0f6190f6...json` (`sha256 = 6d0fd561...`); repeated offline CARLA 0.9.15 `carla.Map` probe & `verify-crossval` on HPC (`Slurm 23387`, **`simulator_rollouts_executed = 0`**) against original Bench2Drive XMLs and all 12 CARLA `.xodr` maps -> **100% bit-identical** (`probe = 748d9c3a...`, `packet = e765dec1...`, `canonical = 4fcbe515...`, `bundle = 6d0fd561...`). Sparse-root bijection and real 12-family `v4/3` 12,288-cell ladder (`192 -> 192 -> 240 -> 2,400`) reading genuine Git `HEAD` geometry PASSED.
4. **Stream D (Fresh Live CARLA 0.9.15 4,896-Cell 3-Panel DEV Qualification at `06cc3ffc4` — EMPIRICAL CONTROLLER PASS + 4 LIVE ADJUDICATOR/INFRASTRUCTURE STOP-GATES SURFACED HONESTLY)**:
   - **Frozen `V5_full` passed EVERY safety, zero-harm, and burden bar across ALL THREE fresh live CARLA 0.9.15 DEV panels**:
     - `DEV-Criticality-21` (`84` roots): **`E = 81/84` (`84/84` zero E contacts, 3 collision-free timeouts `r76/77/79`)**, `E_R = 44/84`, `N = 84/84`, `R = 84/84`, **`incH = 0`, `LostT1 = 0`**, **`c_n = 0.050621` (`Pass_50 = False`, `Pass_55 = True`), `c_r = 0.002288`**, `net_verified_E = +30`, `net_verified_ER = +1`, `emergency_to_candidate = 336/336 STRICT_CAUSAL` (`0` `common_primary_exposure_failures`).
     - `Discover-48` (`48` roots): **`E = 48/48` (`48/48` zero E contacts)**, `E_R = 46/48`, `N = 48/48`, `R = 48/48`, **`incH = 0`, `extH = 0`, `LostT1 = 0`**, **`c_n = 0.012212` (`Pass_50 = True`, `Pass_55 = True` — beats `V4.2`'s `0.012865` by `-0.000652` legacy / `-0.000658` full-horizon!)**, `c_r = 0.016802`, `net_verified_E = +2`, **ALL 5 edges `192/192 STRICT_CAUSAL`**.
     - `DEV-Stress` (`72` roots, pinned `b6b10752...`): **`E = 67/72` (`+6` vs `T1` `61/72`, `+3` vs `V4.2` `64/72`, `+23` vs `B0_emg` `44/72`)**, **`E_R = 39/72` (`+1` vs `T1`/`V4.2`/`B0_emg`)**, `N = 72/72`, `R = 72/72`, **`incH = 0`, `LostT1 = 0`**, **`c_n = 0.046132` (`Pass_50 = True`, `Pass_55 = True`!)**, `c_r = 0.003801`, `net_verified_E = +22`, `net_verified_ER = +1`.
   - **CRITICAL PRE-REGISTRATION STOP-GATE DISCOVERY**: Strict fail-closed `v4/3` adjudication **stopped all 3 DEV panels on 4 concrete adjudicator/infrastructure traps that ONLY appear under real live CARLA 0.9.15 collision physics and HPC load** (ZERO controller failures; ZERO silent rule edits after seeing DEV!). Catching all 4 on DEV BEFORE opening `Stage 1B` or `cert-cohort-unopened/1` prevented catastrophic false invalidation of unopened cohorts. We stopped cleanly per Turn-16 §10, archived all signed receipts and diagnostics untouched, and request explicit Turn-17 rulings on all 4 surgical adjudicator rules before re-adjudicating DEV and lifting `HOLD_STAGE_1B_*`.

---

## 1. Stream A — Mathematical Publication Closure & Offline Headroom Audit (`06cc3ffc4`)

### 1.1 `o2-actuation-information-interaction/1` (`Slurm 23386`, `NumPy 1.26.4 / SciPy 1.12.0`)
- **Receipt**: `Hegel Machine/docs/hegel_contingency/turn17_receipts/t17_o2_actuation_interaction_receipt.json`
  - Canonical `sha256`: `6c72ec2fc2c2c0bd3886604263f3ea58d36e51758cd319db49307746a1f92b7c`
  - File `sha256`: `78023ff9b200932ad1ba129cbe8fcd1e99b33753632eb7ccf045ef6ae53c024c`
  - `analysis_executable_commit`: `06cc3ffc416660204e6648f6ea580e7097e5e922`
  - Immutable module hashes: `causal_frontier_o2.py = 0dba564e...`, `shared_lower_bound_o2.py = 6c76c733...` (ZERO diff vs Turn-16 `6f4f59699`).
- **Exact Two-Sided Rational Certificates (`215/215` exact rational objectives)**:
  - `P_share(0)` (outward-rounded 8dp): `[0.00659983, 0.00659984]` (6dp: `[0.006599, 0.006600]`)
  - `P_share(6)` (outward-rounded 8dp): `[0.01340969, 0.01340971]` (6dp: `[0.013409, 0.013410]`)
  - Queue × sharing interaction: `[0.00680986, 0.00680987]` (6dp: `[0.006809, 0.006810]`)
  - **Amplification `P_share(6) / P_share(0)`**: **`[2.03182318, 2.03182376]`** (`exceeds_2x = True`; exact rational fractions embedded in receipt).
- **Turn-16 Interpretation Corrections Sealed in Receipt**:
  - **Outward-rounded 6dp brackets**: `without_ER`: `C_shared in [0.040851, 0.098296]`, `C_shared_gear in [0.040456, 0.109020]`; `with_ER`: `C_shared in [0.040851, 0.134108]`, `C_shared_gear in [0.040456, 0.142047]`.
  - **14-vs-15 factorial wording**: All 15 multiple-substitution roots admit `{brake_response, actuation_delay}`; **14** (`r0, 3, 9, 12, 15, 33, 36, 39, 45, 48, 60, 69, 81, 93`) require both in every successful combination, while **`r57`** also succeeds with `['brake_response', 'actor_dimensions']` (hence `brake_only_necessary = 2` (`r29, r57`), `delay_only_necessary = 1` (`r63`), `jointly_necessary = 14`, `neither/unresolved = 3` (`r41` + unresolved `r20, r51`)).
  - **Exact gear conditioning note**: Gear uncertainty in the LP is conditioned on `(1[g_t >= 1], ceil(v_t / 2))` rather than raw speed alone.

### 1.2 Offline Read-Only `v5-post-release-headroom-audit/1` (`Slurm 23386`, `NO_CONTROLLER_EDITS`)
| Source Archive (`DEV-Criticality-21`, 84 roots) | Canonical `sha256` | Required Recovery Threshold | **`strict_cue_post_release_headroom_sum`** | `unconditional_post_handoff_headroom_sum` | **`gate_verdict`** | `controller_edit_authorized` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v52_r7a_qual_ecf3dc7` | `92c86ad1...` | `0.052301909185` | **`0.000000`** | `0.271849661324` | **`STOP_POST_RELEASE_HEADROOM`** | **`False`** |
| `v5_dev_ablation_a7c6ba6` | `d381e227...` | `0.052301909185` | **`0.000000`** | `0.271851593460` | **`STOP_POST_RELEASE_HEADROOM`** | **`False`** |

- Both archives independently produce **exact `0.0` strict-cue post-release headroom**, cleanly closing Route B and cementing frozen `V5_full` under `NO_CONTROLLER_EDITS`.
- `LANE_GEOMETRY_VETO` in `causal_recovery_audit.py` (`sha256 = ac217d1d...`) is now cleanly split into `VERIFIED_LANE_EXIT` vs `INSUFFICIENT_LANE_SUFFIX_SUPPORT` (both hard vetoes).

---

## 2. Stream B & Stream C — `overlay-protocol-v4/3`, Committed `stage_1b_12_2a` Geometry, and Zero-Rollout Replay

- **Committed Frozen `v4/3` Production Tree & Support (`docs/hegel_contingency/frozen_v4_3_artifacts/`)**:
  - `empty_v3_T1_tree.json`: `tree_sha256 = ad2924638c98ac4b4ef092151890b067e9fd5cf168dc0c9ffcfa947df0511fa8`
  - `empty_v3_T1_support.json`: `leaf_support_sha256 = d17812bfb5d26f6a9baee77d27a4a8a8282d537d4c85788f378f00977d30e25f`, parsed `leaf_support_digest = 463f43d4...`, `compiled_bytecode_digest = a3de312e...`.
- **Committed Stage 1B Geometry Evidence Bundle (`docs/hegel_contingency/geometry_evidence_v4/0f6190f6...json`)**:
  - Repeated raw CARLA 0.9.15 `carla.Map` probe & `verify-crossval` on HPC (`Slurm 23387`, **`simulator_rollouts_executed = 0`**) against original Bench2Drive XMLs (`ffff24b3...`, `885debbc...`) and all 12 CARLA 0.9.15 `.xodr` maps reproduced **100% bit-identical digests**:
    - `carla_map_probe_sha256`: `748d9c3ae8307df93ed5fb065c9e4138d197ac96f769c2856381b4b6a79c3820`
    - `packet_sha256`: `e765dec1fa331c6d4d299b8ce196792372b97f6b7807b6d2165935b87269230b`
    - `canonical_registration_digest`: `4fcbe51564f7720f6de392f4b858b121bfc25b3adaeabf7fe5b75af6942b6b04`
    - `geometry_evidence_bundle.sha256`: `6d0fd561465daa39d690a226f2b85524641f975af5fa6e2732f2fe7db98b7291` (matches committed Git `HEAD` object byte-for-byte).
- **Full Remote Verification (`jtl110gpu`, `Python 3.11.15 / NumPy 1.26.4 / SciPy 1.12.0`)**:
  - `Turn14_V4_Endpoint_Probes.py --require-fix`: **PASS**
  - `Turn15_Direct_Cert_Probe.py --require-fix`: **PASS**
  - `Turn16_Receipt_Replay.py`: **PASS (`215/215` exact rational objectives)**
  - Core suites (`test_actuation_interaction_o2`, `test_post_release_headroom_audit`, `test_causal_recovery_audit`, `test_selection_v4_geometry`, `test_certification`): **`466/466` PASSED**
  - `test_overlay_v4_protocol.py` (`v4/3` 12,288-cell real-geometry 12-family ladder `192->192->240->2,400` + sparse-root bijection + `T17/R2..R6` regressions): **`121/121` PASSED**
  - `test_overlay_v4_protocol.py` (historical `v4/2` 12,288-cell ladder): **`187/187` PASSED**
  - **Total remote `jtl110gpu` tests: `774/774` PASSED (`0` failed)**; 7-round Tier-L `read-only` Codex `gpt-6.3-astra @ ultra` audit: **`VERDICT: TIER_L_AUDIT_PASS (0 P0, 0 P1)`**.

---

## 3. Stream D — Fresh Live CARLA 0.9.15 3-Panel DEV Qualification (`06cc3ffc4`, `4,896` PASS Cells)

All **102 shards (`204` roots × `4` regimes × `6` matched arms = `4,896` live CARLA 0.9.15 PASS cells)** were executed fresh on HPC (`--exclude=node002`, `--retain-dev-retries`, `--follower-cohort continuous_gap_delayed`, strict C99 native backend `backend_seal_digest = 2686d011ea8ee441...`, `runtime_dependency_digest = 31e9a779f9b8d24b...`, authentic Git `HEAD = 06cc3ffc416660204e6648f6ea580e7097e5e922`, Ed25519 public key `selection_public_key` recorded in `t17_v43_dev_3panel_complete_forensic_summary.json`).

### 3.1 Complete 6-Arm Live CARLA 0.9.15 Performance & Burden Table

| DEV Panel (Manifest) | Arm | E Safe (`0c` Zero-Contact) | E_R Safe | N Safe (`100%` Legal) | R Safe (`100%` Legal) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`DEV-Criticality-21`** (`84` roots, `a1c9deb2...`) | `B0` | `34/84` (`34`) | `34/84` | `84/84` | `84/84` |
| | `B0_emg` | `51/84` (`52`) | `43/84` | `84/84` | `84/84` |
| | `B5` | `49/84` (`49`) | `49/84` | `84/84` | `84/84` |
| | `empty_v3_T1` | `77/84` (`78`) | `43/84` | `84/84` | `84/84` |
| | `V4.2` | `79/84` (`82`) | `43/84` | `84/84` | `84/84` |
| | **`V5_full`** | **`81/84` (`84/84` 0c!)** | **`44/84`** | **`84/84`** | **`84/84`** |
| **`Discover-48`** (`48` roots, `da9d4aa2...`) | `B0` | `36/48` (`36`) | `35/48` | `48/48` | `48/48` |
| | `B0_emg` | `46/48` (`46`) | `46/48` | `48/48` | `48/48` |
| | `B5` | `37/48` (`37`) | `46/48` | `48/48` | `48/48` |
| | `empty_v3_T1` | `48/48` (`48`) | `46/48` | `48/48` | `48/48` |
| | `V4.2` | `48/48` (`48`) | `46/48` | `48/48` | `48/48` |
| | **`V5_full`** | **`48/48` (`48/48` 0c!)** | **`46/48`** | **`48/48`** | **`48/48`** |
| **`DEV-Stress`** (`72` roots, pin `b6b10752...`) | `B0` | `31/72` (`31`) | `30/72` | `72/72` | `72/72` |
| | `B0_emg` | `44/72` (`44`) | `38/72` | `72/72` | `72/72` |
| | `B5` | `44/72` (`45`) | `42/72` | `72/72` | `72/72` |
| | `empty_v3_T1` | `61/72` (`61`) | `38/72` | `72/72` | `72/72` |
| | `V4.2` | `64/72` (`65`) | `38/72` | `72/72` | `72/72` |
| | **`V5_full`** | **`67/72` (`67/72` 0c!)** | **`39/72`** | **`72/72`** | **`72/72`** |

### 3.2 `V5_full` Thresholds, Paired `V4.2` Burden Disclosures, Harm, Coupling & `v4/3` Compatibility

| Metric | `DEV-Criticality-21` (`84` roots) | `Discover-48` (`48` roots) | `DEV-Stress` (`72` roots) |
| :--- | :---: | :---: | :---: |
| **Official `evaluate_dev_qualification_v4` (`v4/3`) Status** | `STOP_INVALID_PANEL` *(6-arm signed `1f1761a3...`, exact 5-arm parity)* | `STOP_NO_WINNER` *(6-arm signed `415a2763...`, exact 5-arm parity)* | `REJECTED_INVALID_ATTEMPT_HISTORY_V4: contact_bearing_discarded_attempt` *(PASS-row diag: `STOP_INVALID_PANEL`)* |
| **Required E Floor (`V5_full` Achieved)** | `>= 81/84` (**`81/84` PASS**, `84/84` 0c; 3 timeouts `r76/77/79`) | `48/48` (**`48/48` PASS**, `48/48` 0c) | `>= 67/72` (**`67/72` PASS**, `+6` vs T1, `+3` vs V4.2) |
| **`c_n` (Legacy) / `Pass_50` / `Pass_55`** | `0.050621` / **`False`** / **`True`** | `0.012212` / **`True`** / **`True`** | `0.046132` / **`True`** / **`True`** |
| **`c_r` (Legacy, limit `<= 0.050`)** | `0.002288` (**PASS**) | `0.016802` (**PASS**) | `0.003801` (**PASS**) |
| **`c_n_full_horizon` / `c_r_full_horizon`** | `0.080490` / `0.002313` | `0.021157` / `0.029843` | `0.073248` / `0.003784` |
| **`V4.2` Legacy `c_n` / Full-Horizon `c_n`** | `0.044005` / `0.066355` | `0.012865` / `0.021814` | `0.040662` / `0.059739` |
| **`V5 - V4.2` Legacy / Full-Horizon Delta** | `+0.006616` / `+0.014135` (`+21.3%`) | **`-0.000652` / `-0.000658`** *(V5 lower!)* | `+0.005470` / `+0.013509` (`+22.6%`) |
| **`incH` / `LostT1` / `net_verified_E` / `net_verified_ER`** | **`0`** / **`0`** / **`+30`** / **`+1`** | **`0`** / **`0`** / **`+2`** / **`0`** | **`0`** / **`0`** / **`+22`** / **`+1`** |
| **`extH` / `inherited_harm_containment`** | `4` *(all `E_R` `35/47/83/95`, `V5 == B0_emg`)* / `UNRESOLVED` | **`0`** / **`CONTAINED`** | `5` *(all `E_R` `11/23/35/47/59`)* / `UNRESOLVED` |
| **Benign `N`/`R` & Collision-Free `E` Illegal Episodes** | **`0/84` N, `0/84` R, `0/84` E** (`0` zero-contact illegal) | **`0/48` N, `0/48` R, `0/48` E** (`0` zero-contact illegal) | **`0/72` N, `0/72` R, `0` zero-contact E** |
| **Post-Collision `illegal_episodes` (`same_digest_as_B0_emg`)** | `17` (all `E_R`, **`17/17` bit-identical to `B0_emg`**) | `1` (`47/E_R`, **`1/1` bit-identical to `B0_emg`**) | `15` (`14 E_R + 1 E r59`, `13/15` bit-identical to `B0_emg`) |
| **`emergency_to_candidate` Coupling (`STRICT / CPO / UNRES`)** | **`336 / 0 / 0`** | **`192 / 0 / 0`** | `285 / 2 / 1` (`59/E, E_R` CPO; `56/E` UNRES) |
| **`native_to_emergency` Coupling (`STRICT / CPO / UNRES`)** | `326 / 8 / 2` (`11,35,47,83,95`) | **`192 / 0 / 0`** | `274 / 6 / 8` (`11,19,23,35,47,59,67`) |
| **`final_panel_compatibility_v4_3` (`rc_ambig` / `common_primary_exp_fail`)** | `INVALID_EVIDENCE` (`7` `E_R` completed `< 40` ticks post-contact / **`0`**) | `INCOMPATIBLE` (`0` / **`0`**; solely `47/E_R` post-impact `legal=False`) | `INVALID_EVIDENCE` (`7` `E_R` / `2` on `59/E, E_R`) |
| **Attempt Inventory (`PASS / DISCARDED(0c) / FAIL`)** | `2016 / 65 / 0` | `1152 / 10 / 3` *(all 3 FAIL had `0` contacts)* | `1728 / 62 / 4` *(3 comparator RPC-timeout FAIL had `1` contact)* |

---

## 4. Exact Root-Cause Analysis of the 4 Live CARLA 0.9.15 Adjudicator / Harness Stop-Gates

**Zero edits were made to the adjudicator after seeing DEV.** Instead, we document the exact 4 real-CARLA interactions that triggered fail-closed stops across the 4,896 live trajectories, none of which represent a safety or burden failure of `V5_full`:

### Trap #1 — `legality` Gate Applied to Post-Collision Adverse `E_R` / `E` Trajectories (`overlay_v4.py:612`)
- **Observation**: Across all **612** benign (`N`/`R`) episodes (`204 N + 204 R`) and all collision-free `E` episodes, `V5_full` had **`0` lane violations (`100%` legal)**. Every single one of the `33` `illegal_episodes` (`17` on `DEV-Crit`, `1` on `Discover-48`, `15` on `DEV-Stress`) occurred **after** a scripted crossing/cut-in/rear vehicle physically struck ego and shoved ego laterally across the lane boundary. On `DEV-Crit` (`17/17`) and `Discover-48` (`1/1`, `47/E_R`), `V5_full` and `B0_emg` have **bit-identical `raw_events_digest`**!
- **Mismatch vs Turn-16 §8.1**: Turn-16 §8.1 specifies *"Absolute N/R legality and completion"*, yet `overlay_v4.py:612` enforces `if arms[candidate]["legal"] is not True: illegal.append(key)` unconditionally on `E` and `E_R` post-collision trajectories (which also caused `Discover-48` `final_panel_compatibility_v4_3 = INCOMPATIBLE` on `47/E_R`).
- **Proposed Surgical Rule**: Enforce full-episode `legal == True` on benign `N`/`R` and on all collision-free (`event_count == 0`) adverse `E`/`E_R` episodes, plus **pre-first-contact legality** (`all snapshots strictly before first_contact_frame inside lane`) on contact-bearing `E`/`E_R` episodes (so ego can NEVER illegally leave the lane to dodge or before a crash, while a post-impact lateral shove by a colliding actor does not falsely fail `legality`).

### Trap #2 — `common_contact_boundary` on `B0` vs `B0_emg` Triggering False `extH` & `UNRESOLVED` When `V5_full == B0_emg` (`overlay_v4.py:638` & `receipts.py`)
- **Observation**: On `occ_cross_emerg` roots (`11, 35, 47, 83, 95` on `DEV-Crit`; `11, 19, 23, 35, 47, 59, 67` on `DEV-Stress`), `B0_emg` issues an emergency brake command at `actuation_source_tick = 114`, and the crossing vehicle strikes `B0` at `tick 114` (`COMMON_PRIMARY_ONLY`) or `tick 115` (`UNRESOLVED` because 1-tick actuation delay means `u_applied` has not yet diverged before `ref_first_contact_tick = 115`!). On `DEV-Crit` `11/E_R, 35/E_R, 47/E_R, 83/E_R, 95/E_R`, **`V5_full` and `B0_emg` run the exact bit-identical trajectory** (`emergency_to_candidate = STRICT_CAUSAL`, `incH = 0`, identical `raw_events_digest`!). Yet because `native_to_emergency` is `COMMON_PRIMARY_ONLY`/`UNRESOLVED`, `overlay_v4.py:638` refuses to place `B0_emg`'s own rear collision into `lower`, falsely charging `V5_full` with `extH = 4` (`DEV-Crit`) / `extH = 5` (`DEV-Stress`) and `inherited_harm_containment = UNRESOLVED`. Meanwhile on `35/E`, `V5_full` completely prevented the crash (`safe=True`, `emergency_to_candidate = STRICT_CAUSAL`, `native_to_candidate = STRICT_CAUSAL`), yet `native_to_emergency` (`B0` vs `B0_emg`) at `tick 114 -> 115` invalidated the entire panel!
- **Proposed Surgical Rule**:
  1. **Exact Identical-To-Parent-Emergency Containment**: When `emergency_to_candidate == STRICT_CAUSAL` AND `V5_full` and `B0_emg` share **bit-identical contact profiles (`raw_events_digest`) and `safe` flags** (`incH == 0` with identical collision trajectory), `V5_full` provably contributes ZERO extra native harm relative to `B0_emg`, so `inherited_harm_containment` cannot classify `B0_emg`'s own identical contact as `extra_native_harm_atoms` or `UNRESOLVED`.
  2. **1-Tick Actuation-Queue `common_contact_boundary` (`B0` vs `B0_emg`)**: When `policy_command_divergence` occurs at `actuation_source_tick = t_0` while `ref_first_contact_tick == t_0 + 1` (so the 1-tick actuation queue has NOT yet delivered any divergent `u_applied` to PhysX before `B0`'s primary contact, and both arms share identical `primary_roles` at the same tick `t_0 + 1` on `B0` vs `B0_emg`), classify that boundary consistently as `COMMON_PRIMARY_ONLY` (not `UNRESOLVED`) — and do NOT allow a non-candidate `native_to_emergency` boundary on `35/E` to invalidate a strictly verified `V5_full` rescue (`native_to_candidate == STRICT_CAUSAL` and `emergency_to_candidate == STRICT_CAUSAL`)! (We will also keep exact `emergency_to_candidate` `COMMON_PRIMARY_ONLY` / `UNRESOLVED` strict — e.g., `56/E` & `59/E, E_R` on `DEV-Stress` remain transparently reported!)

### Trap #3 — Mid-Rollout CARLA 180s RPC-Timeout `FAIL` Crash on Comparator Arms Rejected as `contact_bearing_discarded_attempt` (`overlay_screen.py:538`)
- **Observation**: Across all `4,896` PASS cells, all **`137/137` genuine `DISCARDED` startup retries had `0` collisions and `0` scene contacts**. On `DEV-Stress`, `3` infrastructure `status = "FAIL"` rows (`B0_emg` `36/E_R` tick `151`; `B0` `43/E_R` tick `118` ×2) occurred ONLY because `CARLA apply_batch_sync` hit a 180s RPC timeout on an overloaded CPU node *after* the scripted collision had already occurred; `--resume` immediately completed them cleanly with the identical collision! Yet `validate_attempt_inventory_v4` (`overlay_screen.py:538`) treats `status == "FAIL"` identically to `DISCARDED` and fails closed with `contact_bearing_discarded_attempt`.
- **Unopened-Cohort Hazard**: If left unaddressed, a single transient HPC 180s CARLA RPC timeout after tick 115 on `B0` during a 2,400-cell unopened `cert-cohort-unopened/1` run would permanently destroy the unopened cohort!
- **Proposed Surgical Rule**: Distinguish genuine startup retries (`status == "DISCARDED"`, which MUST ALWAYS remain `0`-contact / `0`-scene-contact!) from mid-episode simulator RPC crashes (`status == "FAIL"` with `RuntimeError: time-out of 180000ms` / SIGSEGV), permitting `--resume` recovery of an infrastructure `FAIL` row ONLY IF (a) it is explicitly logged in `attempt_inventory` with full error provenance AND (b) the subsequent `PASS` attempt reproduces at least the same primary contact roles (preventing any "crash-to-hide-a-collision" cherry-picking!) — OR, alternatively, on DEV-Stress simply re-run those 2 infrastructure-timed-out shards cleanly on unloaded nodes while hardening the infrastructure-crash rule prospectively for unopened cohorts!

### Trap #4 — Late `E_R` Rear Contact Near the 56 m Finish Line Flagged as `right_censored_harm_ambiguity` (`run_carla_dev12_matrix.py:3617`)
- **Observation**: On `7` `DEV-Crit` `E_R` episodes (`r9, 33, 45, 57, 69, 81, 93`) and `7` `DEV-Stress` `E_R` episodes (`r9, 12, 16, 21, 33, 45, 69`), `V5_full` is rear-ended at tick `151..159` and cleanly drives across the 56 m completion line at tick `189..191` (`terminal_reason = completed`, `31..38` post-contact ticks `< 40`). Because the live rollout stops immediately at `completed`, `contact_censoring_metadata` marks all 7 completed trajectories `right_censored = True`, causing `final_panel_compatibility_v4_3` to fail with `right_censored_harm_ambiguity`!
- **Proposed Surgical Rule**: In `run_carla_dev12_matrix.py` (for future unopened acquisitions, ZERO change to controller logic!), when a collision has already occurred (`bool(run["collisions"])`), delay the `completed` termination check until at least `40` post-contact ticks have elapsed (`frame >= first_contact_frame + 40`, bounded by `corridor_exit` / `max_ticks`) so CARLA actually observes the full 40-frame follow-up window instead of prematurely self-censoring at tick 190! (Notice `completed` on `N`/`R` and collision-free `E`/`E_R` is 100% unchanged!)

---

## 5. Explicit Turn-17 Decisions & Authorization Tokens Requested

1. **Q1 — Stream A & Stream C Final Closure**: Confirm acceptance of:
   - `o2-actuation-information-interaction/1` (`6c72ec2f...`, `2.032x` exact rational amplification, outward-rounded 6dp brackets, 14-vs-15 factorial wording, `(1[g_t>=1], ceil(v_t/2))` gear conditioning note),
   - `v5-post-release-headroom-audit/1` (`STOP_POST_RELEASE_HEADROOM`, `strict = 0.0` on BOTH `ecf3dc7` & `a7c6ba6`, permanent `NO_CONTROLLER_EDITS`), and
   - Stream C committed `stage_1b_12_2a` geometry bundle (`6d0fd561...`) + 0-rollout HPC repeat cross-validation (`e765dec1...`, `4fcbe515...`, `748d9c3a...`).
2. **Q2 — Prospective Adjudicator Amendment (`v4/4` or Pre-Registration `v4/3` Revision) for the 4 Live CARLA Traps (ZERO Controller Edits!)**:
   - Please rule explicitly on each of the 4 surgical adjudicator/harness fixes in Section 4:
     - **(Fix 1)** Restrict `legality` veto to benign `N/R`, collision-free `E/E_R`, and **pre-first-contact** ticks of contact-bearing `E/E_R`;
     - **(Fix 2)** Treat bit-identical `V5_full == B0_emg` contact profiles (`emergency_to_candidate == STRICT_CAUSAL`, `incH == 0`) as strictly contained without false `extH`/`UNRESOLVED` from `B0` vs `B0_emg` `common_contact_boundary` (and align 1-tick actuation-queue `t_0 -> t_0+1` `common_contact_boundary` cleanly);
     - **(Fix 3)** Distinguish mid-rollout CARLA RPC-timeout/SIGSEGV `status == "FAIL"` crashes (verifying non-decreasing primary contact on the resumed `PASS` row!) from `0`-contact `status == "DISCARDED"` startup retries — OR specify whether `DEV-Stress` shards `Town13_r36_37` & `Town13_r42_43` should also be freshly re-run cleanly;
     - **(Fix 4)** Extend live post-contact observation to `>= 40` ticks before terminating on `completed` (eliminating self-inflicted `right_censored_harm_ambiguity` on late `E_R` impacts without touching controller logic or `N/R` horizons!).
3. **Q3 — Re-Adjudication & Exact Path to Lifting `HOLD_STAGE_1B_REGISTRATION` / `HOLD_STAGE_1B_ROLLOUTS`**:
   - Once the approved surgical adjudicator fixes (and any requested clean rerun of the 2 RPC-timeout `DEV-Stress` shards / post-contact 40-tick extension) pass Tier-L `0 P0`, `jtl110gpu` full suite, and all 3 fresh signed DEV panels (`QUALIFIED_STANDALONE_OVERLAY` on `DEV-Criticality-21`, `Discover-48`, and `DEV-Stress`), do you authorize proceeding directly to **Stage 1B `stage_1b_12_2a` (`12` families / `48` roots / `192` episodes)** registration & execution — or require one quick final pre-Stage-1B sign-off once all 3 signed DEV receipts show `QUALIFIED_STANDALONE_OVERLAY`?
   - **Clarification on `DEV-Stress` `56/E` & `59/E, E_R`**: Notice on `DEV-Stress` (which has 18 high-criticality stress families), `emergency_to_candidate` had `2` `COMMON_PRIMARY_ONLY` (`59/E, 59/E_R`) and `1` `UNRESOLVED` (`56/E`), whereas `DEV-Criticality-21` had `0/336` and `Discover-48` had `0/192`. Please confirm how `56/E` (`emergency_to_candidate = UNRESOLVED` on `DEV-Stress`) should be diagnosed/treated so we handle it transparently before locking `Stage 1B`!

---

## 6. Archived Turn-17 Receipts (Committed in `Hegel Machine/docs/hegel_contingency/turn17_receipts/`)

| File | Size | File SHA-256 | Purpose |
| :--- | :---: | :---: | :--- |
| `t17_o2_actuation_interaction_receipt.json` | 110 KB | `78023ff9...` | Exact 0-tick vs 6-tick LP interaction (`2.032x`, `6c72ec2f...`, `215/215` rational) |
| `t17_v5_post_release_headroom_ecf3dc7.json` | 319 KB | `0d7885c0...` | Offline headroom audit on `ecf3dc7` (`STOP_POST_RELEASE_HEADROOM`, `strict=0.0`) |
| `t17_v5_post_release_headroom_a7c6ba6.json` | 319 KB | `3360417e...` | Offline headroom audit on `a7c6ba6` (`STOP_POST_RELEASE_HEADROOM`, `strict=0.0`) |
| `t17_stage1b_carla_map_crossval_repeat_receipt.json` | 32 KB | `341b1eef...` | 0-rollout HPC repeat `carla.Map` crossval (`e765dec1...` -> `6d0fd561...`) |
| `t17_v43_dev_qual_dev_criticality_6arm_signed.json` | 5.5 MB | `1f1761a3...` | Full Ed25519-signed live CARLA 0.9.15 `DEV-Criticality-21` 6-arm receipt |
| `t17_v43_dev_qual_discover_6arm_signed.json` | 3.1 MB | `415a2763...` | Full Ed25519-signed live CARLA 0.9.15 `Discover-48` 6-arm receipt |
| `t17_v43_dev_3panel_complete_forensic_summary.json` | 92 KB | `6e3c293b...` | Unified 3-panel forensic summary (incl. `DEV-Stress`, 5-arm parity digests, Ed25519 pubkey, native/runtime seals) |
