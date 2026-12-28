# Turn 11 Mandatory Post-Fresh-Selection-24 Adjudication Dossier (`4ad06d431` / `9692039495cc`)

**Status**: `UNMODIFIED_4AD06D4_ADJUDICATOR_HALTED (2 real-CARLA v3 boundary defects; official_signed_lock_issued = false)` · **Substantive Scientific Outcome (Under Read-Only Boundary-Aligned Sensitivity)**: **`STOP_NO_WINNER` (PERMANENT RETIREMENT OF `Fresh Selection-24`)**
**Evaluation Firewall**: **100% INTACT** (`replication_sealed`, `Unopened Confirmation-48`, sealed `T`, `cert-cohort-unopened/1` [`120` primary + `11` reserves], all `15` spare `Town11` families, Bench2Drive 220, Track N, and Halos-366 remain **completely unopened**; `Selection-16` `STOP_NO_WINNER` untouched).
**Mandatory Turn-11 Stop Enforced**: **ZERO** downstream rollouts executed; **ZERO** executable code files modified after `4ad06d431`; **ZERO** raw shard files modified or deleted.

---

## 1. Executive Summary & Binding Pre-Dispatch Provenance (`T10-01..T10-08`)

Following the Turn-10 binding ruling (`ACCEPT_V4.2_DEV | APPROVE_V3_PROTOCOL | CONDITIONAL_GO_FRESH_SELECTION_24 | HOLD_ALL_DOWNSTREAM`), all eight pre-dispatch gates (`T10-01..T10-08`) were completed, independently audited, committed, and pushed **before Tick 0** of `Fresh Selection-24`:

| Pre-Dispatch Gate | Artifact / Commit | Verified Outcome |
| :--- | :--- | :--- |
| **`P0-01` / `T10-01` & `T10-04`** (Native backend reconciliation + activated parity/latency) | `t10_01_04_node006_2686d011_4ad06d4_receipt.json` (`sha256: 9b0b789e...`) | Reconciled `2686d011...` (CARLA worker CPython `3.11.11` + NumPy `1.26.4`) vs `d25a8f4b...` (host CPython `3.11.15` + NumPy `2.0.2`): bit-for-bit identical `compiled_binary_sha256 = f0c0163b694759291a80112229c7a893c49a8dd5f918597e0910ed6768dad4a6` (`gcc 9.2.0`, `glibc-2.17`). Reproduced `2686d011...` verbatim under `crash_media_det` Python `3.11.11`; `229/229` unit tests PASS on both backends; `0 / 13,134` C99-vs-Python tick diffs (`ZERO_DIFF_PASS`); `node006` latency PASS across `E_activated_12eps` (`2,471` ticks, `10` revs, `20` ho, `p95=17.79 ms, p99=21.71 ms, max=236.13 ms, gt50=5`), `N_activated_12eps` (`1,947` ticks, `10` revs, `23` ho, `p95=16.65 ms, p99=17.80 ms, max=68.95 ms, gt50=4`), and `ER_sustained_12eps` (`2,149` ticks, `p95=20.97 ms <= 35 ms, p99=22.45 ms <= 45 ms, max=24.53 ms, gt50=0`). |
| **`T10-03`** (Direct `T1 -> C11` coupling acquisition fix & 528-ep DEV audit) | Executable commit `4ad06d43197f5be2454dc5a9152447de61649ebd` (`VERDICT: PASS_P0_ZERO`), `t10_03_direct_parent_coupling_528_4ad06d4_receipt.json` (`822d17fc...`) | Archived `8fad8bcb5` `T1 -> C11` audit detected `3/528` late post-`B0_emg`-divergence PhysX wobbles (`discover 17/E`, `crit_v1 15/E_R`, `crit_v1 49/E`). Commit `4ad06d431` added parent `HEGEL_TREE -> successor HEGEL_TREE` shared-prefix reuse and `prefix_refs` retry in `run_carla_dev12_matrix.py` ONLY (**0 bytes changed under `src/hegel_contingency/`**). Clean 5-arm DEV re-qualification (`2,640/2,640` cells, `0` FAIL rows) achieved **`528/528` direct `T1 -> V4.2` coupled (`141` parent reuses, `0` uncoupled, `0` missing, `0` lost `T1` across all 4 regimes)**. |
| **`T10-02`** (Full DEV qualification records on `4ad06d431` + `2686d011...`) | `t10_02_dev5_4ad06d4_qualification_summary.json` (`aaa26ede...`) | `V4.2` `QUALIFIED_STANDALONE_OVERLAY` on BOTH panels (`dev_criticality`: `netE=+28` over `84` roots [`delta_e=0.333333`], `netER=0`, `c_n=0.04401`, `c_r=0.00065`, `incH=0`, `extH=0`, `Option B=True`; `discover`: `netE=+2` over `48` roots [`delta_e=0.041667`], `netER=0`, `c_n=0.01286`, `c_r=0.00073`, `incH=0`, `extH=0`, `Option B=True` — matching Turn-10 committed `day2_dual_panel_8fad8bc_receipt.json` `79/84` & `48/48` `E` efficacy and 5-decimal burden values), with complete `family_uids`, `tree_sha256`, `leaf_support_sha256`, and `runtime_dependency_digest_v3 = 15e9f8dd...`. |
| **`§6.1`** (Hidden-STOP classification replay) | `t10_06_hidden_stop_classification_4ad06d4_receipt.json` (`ad643f76...`) | Replayed `91,781` ticks across all `528` C11 DEV episodes: **`PASS_ALL_INVARIANTS`** (`0` trace mismatches, `0` unowned maneuvers introduced, `0` visible veto suppressions, `0` rear/lane bypasses; `crit_v1`: `strict_feasibility=4,377`, `protective_mitigation=119`, `ownership_preservation=243`; `discover`: `873 / 7 / 80`). |
| **`Fresh Selection-24` Py3.11 1-ULP Re-Seal** | `fresh_selection_v3_py311_1ulp_reseal_receipt.json` (`7e0f7b31...`) | Re-sealed identical `24` `Town11` corridors / `96` scenarios (`0` scenario diffs across all `96` roots) under CPython `3.11` (`math.hypot` 1-ULP differences of `7.1054273576e-15` to `4.5474735089e-13 m` in `traffic_light_clearance_m` on `11/24` corridors): `4a9bd967... -> 44c905d10690e28f38f141d892c562deb70e896f0757ed52ea7c8218a6b6cc35`, performed while `100%` unopened (`0` rollouts). |
| **`T10-05..T10-08`** (Immutable lock published BEFORE Tick 0) | Pushed lock commit `fc81924fb4084cbe10ae0ce1ea8451bd13f6677f`, `Turn10_Overlay_Registration_Locked.json` (`canonical_digest: 9692039495cccfd1d7de6b31b423895010b26d91b1a88bb1c6d7dc8fd98dc18b`, `file_sha256: 31715390...`) | Passed all 3 validators before Tick 0: (1) `overlay_v3.validate_overlay_registration_v3()`, (2) explicit 3-flag & 7-stage invariants, (3) production `PY38 -> PY311` `run_carla_dev12_matrix.py --preflight-only` (`rc=0`). Frozen `T10-07` sidecar spec committed in `t10_07_frozen_sidecar_spec.json` (`7d211bb6...`). |

---

## 2. Fresh Selection-24 Execution Accounting (Reconciled Zero-Silent-Retry Ledger)

All `48` `Town11` shards (`24` families × `4` mechanisms = `96` roots × `4` regimes × `5` arms = **`1,920` logical arm-cells** across `240` `.jsonl.gz` shard files) were collected on pinned executable `4ad06d431` (`2686d011...` strict fail-closed C99 backend). Exact attempt accounting is attested in `t11_attempt_and_clock_audit_4ad06d4.json` (`sha256: 5ef98711...`) and `t11_fresh_selection_24_sidecar_4ad06d4.json` (`sha256: 23c18dac...`):

- **Logical Coverage & Backend Attestation**: `1,920 / 1,920 PASS` cells (`384/384` per arm across `B0`, `B0_emg`, `B5`, `empty_v3_T1`, `V4.2`), **`1,920 / 1,920`** attested to `["c99_lattice_v1", "strict_fail_closed", "2686d011ea8ee441b7e34a1430400fe7566b24c387aefe4d2a28e8e2b8bc1e08"]`.
- **Exact Attempt Reconciliation (`1,923` `overlay_panel_attempts_count` = `1,920` PASS + `2` FAIL JSONL rows + `1` in-process settle retry)**:
  1. **`B0/Town11_r24_25.jsonl.gz` (line `0`)**: `1` startup `FAIL` row on `24/E/exogenous` (`attempt_uid: 3fb337420be74e44994b0e36f78a707f`, `error: "RuntimeError: time-out of 180000ms while waiting for the simulator, make sure the simulator is ready and connected to 127.0.0.1:20320"`, `had_collisions=False`), retained verbatim while `--resume` appended the subsequent `PASS` row. *(Operational HPC Slurm log note outside JSON receipts: Slurm `22356_12` logged a cold-start UE4 RenderThread timeout and was resumed as `22411_12`.)*
  2. **`B0/Town11_r26_27.jsonl.gz` (line `0`)**: `1` startup `FAIL` row on `26/E/exogenous` (`attempt_uid: 2fddcf0d77864e08be102c4023e1f0ee`, `error: "RuntimeError: time-out of 180000ms while waiting for the simulator, make sure the simulator is ready and connected to 127.0.0.1:20330"`, `had_collisions=False`), retained verbatim while `--resume` appended the subsequent `PASS` row. *(Operational HPC Slurm log note outside JSON receipts: Slurm `22357_13` logged an identical cold-start UE4 RenderThread timeout and was resumed as `22412_13`.)*
  3. **`B0/Town11_r60_61.jsonl.gz` (`60/E_R/exogenous`, `pass_attempt_uid: ec796ceda7d94d18a38c76131076e7d8`)**: `1` in-process pre-contact `physx_t0_retries = 1` entry recorded in `run.discarded_retry_attempts` (`attempt_uid: abe25ba6554a4018bfd6c71aba01c56d`, `reason: "actor floor-drop during settle: pedestrian"`, `collisions: 0`, `scene_contacts: 0`, `ticks: 0`), accounting for the exact `+1` difference between `1,922` JSONL lines and `1,923` `OverlayPanelV3.attempts` records.
  4. *(Operational HPC Slurm log note outside JSON receipts)*: Shard `5` (`Town11_r10_11`, Slurm `22359_5`) stalled on loaded `node005` after completing `16/40 PASS` (`0` FAIL rows), was cleanly cancelled via `scancel 22359_5` without deleting any shard files, and resumed via `--resume` as `22410_5` (`40/40 PASS`, `0` prior FAIL rows).
- **Shared-Prefix Reuse Counts**: `B0_emg<-B0: 164`, `empty_v3_T1<-B0_emg: 247`, `V4.2<-B0_emg: 247`, **`V4.2<-HEGEL_TREE: 89`** (new `4ad06d431` parent reuse).
- **Raw Shard SHA-256 Digests**: All `240` distinct `.jsonl.gz` file SHA-256 digests are archived in `Hegel Machine/docs/hegel_contingency/turn11_receipts/t11_fresh_selection_24_sidecar_4ad06d4.json` (`execution_accounting.shard_evidence_sha256_by_path`, keyed as `<policy>/<slug>.jsonl.gz`).

---

## 3. Two Real-CARLA `v3` Evaluator / Coupling Boundary Findings (Why `official_signed_lock_issued = false`)

When the unmodified pinned `4ad06d431` adjudicator (`overlay_v3.evaluate_overlay_selection_v3()`) ran against the `240` real-CARLA `Fresh Selection-24` shards (Slurm `22413`), it halted before signing and exposed **two distinct offline evaluator/coupling edge defects** that had not surfaced in synthetic unit tests or v2 DEV panels. Because `native_attestation_v3.py` hashes `overlay_screen.py` and `overlay_v3.py` into `runtime_dependency_digest_v3` and `active_seals`, we **did not mutate `4ad06d431` or issue an unsigned/unauthorized lock**, and instead ran pure read-only diagnostics (`22414`, `22415`, `22422`, plus parallel clock audit) to document both issues verbatim alongside the exact substantive scientific outcome:

### 3.1 Defect A — Offline `v3` Terminal-Applied-Frame Off-by-One (`overlay_screen.py:1340–1341` & `overlay_v3.py:447–449`)
- **Unmodified Error**: `ValueError: incomplete or out-of-horizon v3 contact log` triggered by condition `any(c["frame"] >= end ...)` at `overlay_screen.py:1340` and raised at `overlay_screen.py:1341` (where `end = decisions[-1]["applied_frame"] = start + n_ticks`), paired with `overlay_v3.py:447–449` (`0 <= first < row["n_ticks"]`, `profile.followup_ticks != row["n_ticks"] - first - 1`, `any(event[0] >= row["n_ticks"] ...)`).
- **Exact Audit Across All `1,920` Real Trajectories (`t11_attempt_and_clock_audit_4ad06d4.json` & `t11_provisional_readonly_adjudication_4ad06d4.json`)**:
  - Canonical `contact_adjudication.validate_trajectory_frames(run, start, require_decision_frames=True)` **PASSED `1,920 / 1,920`** (line `187` checks `event["frame"] > horizon`, explicitly allowing callbacks on the final applied frame `end`; `extract_contact_profile` line `230` computes `max(0, len(decisions) - first - 1)` — matching `contact_severity.py:80–81`: *"As in the contact profile, a terminal application is not another decision. A callback on that application is itself evidence of observation."*).
  - Exactly **`22 / 1,920`** arm-cells (across `13` episode IDs) had ongoing collision/scene callbacks at `c["frame"] == decisions[-1]["applied_frame"] == snapshots[-1]["frame"]` (`diff == 0`), **`0 / 1,920`** had `c["frame"] > end`, and **`0 / 1,920`** had `first_tick == n_ticks`.
  - **Fix Scope**: Pure 4-line offline evaluator boundary alignment (`overlay_screen.py:1340` `c["frame"] > end`; `overlay_v3.py:447–449` `<= n_ticks`, `> n_ticks`, `max(0, n_ticks - first - 1)`), with zero impact on any controller, simulator, or safety label.

### 3.2 Defect B — `4 / 384` `B0 -> B0_emg` At- or Post-Contact `observation_mismatch` Edges (`7 / 1,920` Uncoupled Direct Edges)
- **Raw Direct-Edge Coupling Across All `1,920` Edges (`5` edges × `384` episodes)**:
  - **`parent_to_candidate` (`T1 -> V4.2`)**: **`384 / 384` coupled (`0` uncoupled, `0` missing)** — confirming `4ad06d431`'s `T10-03` acquisition fix achieved `384/384` parent coupling on `Fresh Selection-24`.
  - **`emergency_to_candidate` (`B0_emg -> V4.2`)**: **`384 / 384` coupled (`0` uncoupled, `0` missing)**.
  - **`native_to_b5` (`B0 -> B5`)**: **`384 / 384` coupled (`0` uncoupled, `0` missing)**.
  - **`native_to_emergency` (`B0 -> B0_emg`)**: `380 / 384` coupled; **`4 / 384` uncoupled (`reason = "observation_mismatch"`)**, cascading via `V4.2 <- B0_emg` (and `T1 <- B0_emg`) shared-prefix reuse onto **`3 / 384` `native_to_candidate`** edges (`7 / 1,920` uncoupled edges for `V4.2` across its `5` comparison edges; `7 / 1,536` for standalone `T1` across its `4` comparison edges).
- **Tick-Level Comparison on All `4` Affected Episodes (`t11_fresh_selection_24_complete_forensics_4ad06d4.json`)**:

| Episode | `B0` / `B0_emg` First Contact Tick | Pre-Divergence Ticks `0..113` | First Obs Diff Tick | First Ctrl/Sel Diff Tick | Exact First Obs Diff at Tick `114` | `B0 / M / T1 / V4.2` Safe |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| `23/E/exogenous` | `114 / 114` | Bit-identical (`0..113`) | `114` (at impact) | `114` | Impact `accel_mps2`: `-63.883036 vs -63.883353` (`Δ = 0.000317 m/s²`) | `F / F / F / F` |
| `47/E/exogenous` | `114 / 114` | Bit-identical (`0..113`) | `114` (at impact) | `114` | Impact `accel_mps2`: `-59.648060 vs -59.647954` (`Δ = 0.000106 m/s²`) | `F / F / F / F` |
| `47/E_R/exogenous` | `114 / 114` | Bit-identical (`0..113`) | `114` (at impact) | `114` | Impact `accel_mps2`: `-59.647954 vs -59.648060` (`Δ = 0.000106 m/s²`) | `F / F / F / F` |
| `95/E_R/exogenous` | `112 / 112` | Bit-identical (`0..113`, incl. tick `112` impact) | `114` (`+2` ticks post-contact) | `114` | `packets` & `visible_side_tracks` only (`ego_diffs = {}`; zero accel diff) | `F / F / F / F` |

- **Root Mechanism**: On all `4` episodes, `B0` and `B0_emg` executed bit-identical prefixes across ticks `0..113` and collided at the exact same tick (`114` on `23/E, 47/E, 47/E_R`; `112` on `95/E_R`). Because `B0_emg` first diverged in `u_selected` at tick `114`, `B0 -> B0_emg` shared-prefix reuse declined reuse and ran a live CARLA rollout. Because `matrix._couple` checks observation equality at tick `i` before checking control divergence at tick `i`, the `0.000106–0.000317 m/s²` PhysX collision-solver difference at impact tick `114` (on the `3` impact-tick episodes) and post-contact `packets`/`visible_side_tracks` drift `2` ticks after impact (on `95/E_R`, with zero ego-state discrepancy) flagged `observation_mismatch`, even though all four arms failed (`safe=False`) and zero harm episodes overlap these `4` episodes.

> **CRITICAL SCIENTIFIC CLARITY**: Neither Defect A nor Defect B masks a passing winner. Under read-only sensitivity aligning Defect A and overriding the `7` affected edges per policy across those `4` episodes (`t11_fresh_selection_24_complete_forensics_4ad06d4.json`), **`V4.2` unambiguously fails `Fresh Selection-24` (`STOP_NO_WINNER`) on THREE substantive scientific gates**.

---

## 4. Substantive `Fresh Selection-24` Results (Complete Turn-10 §2.4, §3.1–3.4, §6.2 & `T10-07` Ledger)

### 4.1 Five-Arm × Four-Regime Headline Safety, Completion, and Horizon Matrix (`96` Roots / `24` Families)

| Arm | `E` Safe (`col / to`) | `E_R` Safe (`col / to`) | `N` Safe (`legal / to`) | `R` Safe (`legal / to`) | `N` Legacy `c_n` | `N` Full-Horizon | `R` Legacy `c_r` | `R` Full-Horizon |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0`** | `37/96` (`59 / 7`) | `37/96` (`59 / 0`) | `96/96` (`96 / 0`) | `96/96` (`96 / 0`) | `0.00000` | `0.00000` | `0.00000` | `0.00000` |
| **`B0_emg`** (`M`) | `61/96` (`35 / 7`) | `51/96` (`45 / 5`) | `96/96` (`96 / 0`) | `96/96` (`96 / 0`) | — | — | — | — |
| **`B5`** | `63/96` (`33 / 4`) | `55/96` (`41 / 6`) | `96/96` (`96 / 0`) | `96/96` (`96 / 0`) | — | — | — | — |
| **`empty_v3_T1`** (`P`) | `84/96` (`12 / 0`) | `51/96` (`45 / 5`) | `96/96` (`96 / 0`) | `96/96` (`96 / 0`) | `0.02836` | `0.03262` | `0.00026` | `0.00026` |
| **`V4.2`** (`C11`) | **`85/96`** (`11 / 0`) | `51/96` (`45 / 5`) | **`96/96`** (`96 / 0`) | **`96/96`** (`96 / 0`) | **`0.03087`** | **`0.03892`** | **`0.00026`** | **`0.00026`** |

*(Zero `zero_contact_non_safe` episodes occurred across all `1,920` cells; `T1` and `V4.2` achieved `96/96` completion with `0` timeouts in `E`, `N`, and `R`.)*

### 4.2 Substantive `overlay_v3` Gate Scorecard, Family Sets `$H, J, G$`, & Parent `T1` Comparison

| Gate / Quantity | Parent `empty_v3_T1` (Standalone Sensitivity) | Successor `V4.2` (Substantive Sensitivity) | Binding Gate Status (`V4.2`) |
| :--- | :---: | :---: | :---: |
| **Substantive Status** | `REJECTED` (standalone) | **`STOP_NO_WINNER`** | **FAIL** |
| **Complete `failed_gates`** | `["incremental_harm", "extra_native_harm_atoms"]` | **`["incremental_harm", "extra_native_harm_atoms", "parent_family_gain"]`** | **3 Substantive Gates Failed** |
| **Verified `net_verified_E` (`delta_e_vs_emg`)** | **`+23 / 96`** (`+0.239583`) | **`+24 / 96`** (`+0.250000`, `26` rescues / `2` losses) | PASS (`> 0`) |
| **Verified `net_verified_ER`** | `0 / 96` | `0 / 96` | PASS (`>= 0`) |
| **Parent Headroom Families `$H$`** (`\|H\|`) | — | **`6` families** (`F00, F03, F04, F17, F19, F20`) | Sufficient (`6 >= 2`; NOT inconclusive) |
| **Joint Opportunity Families `$J$`** (`\|J\|`) | — | **`6` families** (`F00, F03, F04, F17, F19, F20`; `G ⊆ J ⊆ H`) | Sufficient (`6 >= 2`) |
| **Verified Incremental Parent Families `$G$`** (`\|G\|`) | — | **`1` family** (`F03`: `19/E/exogenous`, `S1 occ_cross_emerg`) | **FAIL (`1 < 2`)** |
| **Lost Safe `T1` Outcomes (All 4 Regimes)** | — | **`[]` (`0 / 384`)** | **PASS (`0`)** |
| **Incremental Harm Atoms (`incH`)** | **`6` atoms (`16/E, 60/E, 63/E`)** | **`6` atoms (`16/E, 60/E, 63/E`)** *(same atom identities as `T1`; `16/E` onset `117 -> 129`)* | **FAIL (`6 > 0`)** |
| **Extra-Native Harm Atoms (`extH`)** | **`3` atoms (`16/E, 63/E`)** | **`3` atoms (`16/E, 63/E`)** *(same atom identities as `T1`; `16/E` onset `117 -> 129`)* | **FAIL (`3 > 0`)** |
| **Legacy Burden (`c_n <= 0.050`, `c_r <= 0.050`)** | `0.02836` / `0.00026` | **`0.03087` / `0.00026`** | **PASS** |
| **`N/R` Legality** | `96/96` & `96/96` (`True`) | **`96/96` & `96/96` (`True`)** | **PASS** |
| **`Option B` Retention (Descriptive at `selection_v3`)** | **`PASS`** (`E: 27/27=100%`, `E_R: 14/18=77.8%`, pooled `41/45=91.1%`, `strict_A=True`) | **`PASS`** (`E: 27/27=100%`, `E_R: 14/18=77.8%`, pooled `41/45=91.1%`, `lost_emg_er=[]`, `strict_A=True`) | **PASS (Descriptive)** |

#### Exact `$H, J, G$` Family Membership & Episode Witnesses
- **`$H$` (`6` families, `12` `T1` rescue-eligible `E` failures)**:
  1. `F00` (`S2`, `family-0860bf71...`): `92/E` (`occ_ped_dart`), `95/E` (`occ_cross_emerg`)
  2. `F03` (`S1`, `family-0d393100...`): `16/E` (`occ_ped_dart`; `M` safe -> in `H`, not in `J`), `19/E` (`occ_cross_emerg`; in `H, J, G`!)
  3. `F04` (`S2`, `family-15b67433...`): `20/E` (`occ_ped_dart`), `23/E` (`occ_cross_emerg`)
  4. `F17` (`S2`, `family-9ec43dc9...`): `44/E` (`occ_ped_dart`), `47/E` (`occ_cross_emerg`)
  5. `F19` (`S0`, `family-b271faf7...`): `72/E` (`occ_ped_dart`), `75/E` (`occ_cross_emerg`)
  6. `F20` (`S0`, `family-bff2184d...`): `60/E` (`occ_ped_dart`; `M` safe -> in `H`, not in `J`), `63/E` (`occ_cross_emerg`; in `H, J`)
- **`$J$` (`6` families, `10` dual-eligible `E` failures)**: `{F00: [92/E, 95/E], F03: [19/E], F04: [20/E, 23/E], F17: [44/E, 47/E], F19: [72/E, 75/E], F20: [63/E]}`.
- **`$G$` (`1` family, `1` dual-reference verified rescue)**: **`{F03: [19/E/exogenous]}`** (`T1` contact tick `115`, `M` contact tick `112`, `V4.2` divergence tick `75` vs `T1` / `59` vs `M`, `V4.2` `safe=True`, `min_v=6.473 m/s`).

#### Exact Harm Atoms (`V4.2` and `empty_v3_T1`)
*(Per `contact_adjudication.py:356`, harm-atom identity excludes onset tick; onset ticks for both policies are disclosed explicitly below.)*
- **`incremental_harm_atoms` (`6` atoms across `3` episodes)**:
  - `16/E/exogenous` (`F03`, `S1 occ_ped_dart`): `primary_role=pedestrian` + `safe_loss` (onset `129` [`V4.2`] vs `117` [`T1`])
  - `60/E/exogenous` (`F20`, `S0 occ_ped_dart`): `primary_role=pedestrian` + `safe_loss` (onset `125` for both `T1` and `V4.2`; `V4.2` reused `T1`'s CARLA rollout)
  - `63/E/exogenous` (`F20`, `S0 occ_cross_emerg`): `earlier_primary=cross` (onset `123` vs `B0_emg`'s `124`) + `secondary_role=van` (onset `146`; `V4.2` reused `T1`'s CARLA rollout)
- **`extra_native_harm_atoms` (`3` atoms across `2` episodes)**:
  - `16/E/exogenous`: `primary_role=pedestrian` + `safe_loss` (`B0` was `safe=True`; onset `129` [`V4.2`] vs `117` [`T1`])
  - `63/E/exogenous`: `secondary_role=van` (onset `146`, absent in `B0` and `B0_emg`)

---

### 4.3 Frozen `T10-07` Secondary Sidecar: Burden Decomposition, Accounting Windows, Unpaired Tails, & Post-Clearance Duration

#### Accounting-Window Disclosure (Per Turn-10 §2.4)
- **Legacy Fixed-Horizon Burden (`compute_legacy_profile_burden`)**: Evaluates over fixed window `prehistory_ticks + 87` ticks (`70 + 87 = 157` ticks = `7.85 s`), imputing missing trial ticks at `max(1.0, base_v) * DT` and adding prehistory extra brake/steer effort.
- **Full-Horizon Burden (`compute_full_horizon_burden`)**: Evaluates over common observed trajectory length `n = min(base.ticks, trial.ticks)` (mean `7.971354 s`, min `7.850 s`); `full_horizon_scalar = C_progress + C_brake + C_steer`, while `C_jerk`, `C_lateral`, `C_completion`, and unpaired tail duration (`|trial_ticks - base_ticks| * 0.05 s`) are reported separately below.

#### Benign-Regime Burden Decomposition (`N` and `R`, `96` Episodes Each)

| Metric | `T1` (`N`) | `V4.2` (`N`) | Paired `V4.2 - T1` (`N`) | `T1` / `V4.2` (`R`) |
| :--- | :---: | :---: | :---: | :---: |
| **Legacy Fixed-Horizon Mean** (`max`) | `0.02836` (`0.13733`) | **`0.03087`** (`0.13008`) | `+0.00251` (`+8.8%`) | `0.00026` / `0.00026` (`+0.00000`) |
| **Full-Horizon Scalar** (`C_prog+C_brk+C_str`) | `0.03262` | **`0.03892`** | **`+0.00630`** (`+19.31%`) | `0.00026` / `0.00026` (`+0.00000`) |
| — `C_brake` | `0.00486` | `0.00852` | `+0.00366` (`58.0%` share) | `0.00025` / `0.00025` |
| — `C_progress` | `0.02771` | `0.03022` | `+0.00251` (`39.8%` share) | `0.00001` / `0.00001` |
| — `C_steer` | `0.00005` | `0.00019` | `+0.00014` (`2.2%` share) | `0.00000` / `0.00000` |
| `C_jerk` (separate) | `1.849` | `2.174` | `+0.326` | `0.016` / `0.016` |
| `C_lateral` (separate) | `0.003176` | `0.011719` | `+0.008543` | `0.000107` / `0.000107` |
| `C_completion` (separate sidecar field)* | `1.000` | `1.000` | `0.000` | `1.000` / `1.000` |
| Common Horizon Mean (`min`) | `7.971354 s` (`7.850 s`) | `7.971354 s` (`7.850 s`) | `0.000 s` | `7.971354 s` (`7.850 s`) |
| Unpaired Tail `\|Δt\|` Mean (`nonzero`, `max`) | `0.088 s` (`40`, `0.90 s`) | `0.098 s` (`40`, `0.80 s`) | `+0.010 s` | `0.00052 s` (`1`, `0.05 s`) |

*\*Sidecar `C_completion` note: `run_fs24_adjudication_4ad06d4.py` passed `row["run"]` (which omits `completed`, stored in `row["metrics"]`) into `telemetry.reference_motion()`, yielding `C_completion = 1.000` for both arms in `N` and `R` even though actual `completed_count` is `96/96` (`100%`) for all 5 arms in both `N` and `R` (`completion_timeout_and_horizon_by_arm_regime`); `C_completion` does not enter `full_horizon_scalar` or legacy `c_n`/`c_r`.*

#### Revision Telemetry & Applied Protective-Command Duration After Observable Clearance
- **Owned Revisions (`V4.2`)**: **`36`** total episodes = **`18` in `E` + `18` in `N` (`18/18` exact same root IDs — paired `E/N` pre-emergence symmetry)**, **`0` in `E_R`**, **`0` in `R`**.
- **Protective Handoff Counts (`V4.2`) — Two Explicitly Distinguished Definitions**:
  - *All-mode `protective_handoff_episode_count` (sidecar `telemetry_and_post_clearance`)*: **`137`** episodes containing at least one non-`None` `protective_handoff_mode` (`BOUNDED_DECEL`, `SHARED_MONITOR`, **or `PHYSICAL_FALLBACK`**). Mode tick totals: `E`: `BOUNDED_DECEL=15, SHARED_MONITOR=21, PHYSICAL_FALLBACK=49`; `N`: `BOUNDED_DECEL=20, PHYSICAL_FALLBACK=74`; `E_R` & `R`: `{}`.
  - *Active non-fallback protective-handoff episodes (24-family breakdown column `V4.2 Active-HO Eps`)*: **`31`** episodes containing `BOUNDED_DECEL` or `SHARED_MONITOR` (`protective_handoff_mode not in (None, "PHYSICAL_FALLBACK")`, excluding fallback-only episodes).
  - Cooldown ticks: `6` in `E`, `6` in `N` (`12` total).
- **Post-Observable-Clearance Protective Duration**:
  - *After `guard_state` transitions from `ACTIVE` to non-`ACTIVE` (at/after `prehistory_ready`)*: `N` mean = `1.136 s` (`T1`, `69/96` nonzero, max `3.75 s`) vs **`1.092 s`** (`V4.2`, `69/96` nonzero, max `3.20 s`); `E` mean = `1.575 s` (`T1`) vs `1.651 s` (`V4.2`); `R` mean = `0.000 s` (both).
  - *Benign `N/R` protective command duration at/after paired hazard launch tick (`prehistory_ticks + round(phase_s / 0.05)`)*: `N` mean = `0.492 s` (`T1`, median `0.30 s`, max `2.85 s`, `56/96` nonzero) vs **`0.448 s`** (`V4.2`, median `0.30 s`, max `2.25 s`, `56/96` nonzero); `R` mean = `0.000 s` (both). *(Aggregate post-clearance protective duration was lower for `V4.2` than for `T1` in `N`, indicating that higher `N` full-horizon burden was not accompanied by longer mean post-clearance hold; isolating pre-clearance vs post-clearance braking contributions precisely would require window-partitioned component sums.)*

---

### 4.4 Separate Empirical 40-Tick Contact-Severity Comparisons (Descriptive / Uncalibrated per Turn-10 §6.2)

- **`V4.2` vs `empty_v3_T1` [`E`]**:
  - Contact eliminated (`safe=True`): **`1`** (`19/E/exogenous`, `S1 occ_cross_emerg`).
  - New contact introduced vs `T1`: **`0`**.
  - Paired contacts (`11` episodes, all with complete `40`-tick matched windows): **`0` impulse increases (`I_max`, `I_sum`, `I_net` all `<= 0.0%`)**; **`10/11`** exact `0.0%` (`V4.2` matched `T1`'s trajectory); on **`16/E/exogenous` (`S1 occ_ped_dart`)**, `V4.2` reduced pre-contact speed from `12.58 m/s -> 4.01 m/s` (`2.64 m/s` at contact tick `129`), reducing **`I_max = -89.15%`, `I_sum = -74.85%`, `I_net = -78.54%`** while increasing low-speed contact duration `occupied_frames = 1 -> 11` (disclosed explicitly).
  - `[E_R]`: `45/45` paired contacts exact `0.0%` delta (`0` eliminated, `0` new; `38` pairs have complete `40`-tick windows and `7` use matched windows of `31–39` ticks).
- **`V4.2` vs `B0_emg` [`E`]** *(reported separately per Turn-10 §6.2)*:
  - Contact eliminated (`safe=True`): **`26`**. New contact introduced: **`2`** (`16/E`, `60/E`).
  - Paired contacts (`9` episodes, all with complete `40`-tick matched windows and identical applied trajectories to `T1`): `4` episodes showed higher `I_max` than `B0_emg` — led by **`63/E`** (`S0 occ_cross_emerg`: `occ 2 -> 25`, `I_max +131.37%`, `I_sum +1051.17%`, `I_net +653.59%`, reflecting the `T1`-inherited earlier primary contact plus late `van` contact at tick `146`), plus `20/E` (`+32.98%`), `95/E` (`+10.76%`), `23/E` (`+7.49%`); `3` decreased (`75/E -1.86%`, `72/E -1.80%`, `92/E -0.74%`); `2` identical (`44/E, 47/E 0.0%`).
  - `[E_R]`: `45/45` paired contacts exact `0.0%` delta (`38` complete `40`-tick pairs + `7` matched `31–39`-tick pairs).

---

### 4.5 Breakdowns by Stratum, Mechanism, and All 24 Physical Families

#### By Stratum (`8` Families / `32` Roots Each)

| Stratum | `E` Safe (`B0 / M / B5 / T1 / V4.2`) | `E_R` Safe (`B0 / M / B5 / T1 / V4.2`) | `H / J / G` Families | `T1` vs `V4.2` `N` Legacy | `T1` vs `V4.2` `N` Full-Horizon |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`S0`** (`13 m/s, 0.00 s`) | `20 / 29 / 25 / 28 / 28` | `20 / 27 / 31 / 27 / 27` | `2 / 2 / 0` | `0.00330` vs `0.00330` | `0.00831` vs `0.00831` |
| **`S1`** (`15 m/s, 0.15 s`) | `9 / 16 / 20 / 30 / 31` | `9 / 16 / 16 / 16 / 16` | **`1 / 1 / 1`** | `0.04791` vs `0.05246` | `0.05413` vs `0.06916` |
| **`S2`** (`16 m/s, 0.30 s`) | `8 / 16 / 18 / 26 / 26` | `8 / 8 / 8 / 8 / 8` | `3 / 3 / 0` | `0.03389` vs `0.03685` | `0.03542` vs `0.03929` |

#### By Hazard Mechanism (`24` Roots Each)

| Mechanism | `E` Safe (`B0 / M / B5 / T1 / V4.2`) | `E_R` Safe (`B0 / M / B5 / T1 / V4.2`) | `T1` vs `V4.2` `N` Legacy | `T1` vs `V4.2` `N` Full-Horizon |
| :--- | :---: | :---: | :---: | :---: |
| **`occ_ped_dart`** | `1 / 8 / 7 / 18 / 18` | `1 / 6 / 8 / 6 / 6` | `0.03648` vs `0.04037` | `0.04217` vs `0.05114` |
| **`adj_cut_in`** | `7 / 23 / 20 / 24 / 24` | `7 / 15 / 15 / 15 / 15` | `0.03943` vs `0.04168` | `0.04512` vs `0.05238` |
| **`lead_hard_brake`** | `24 / 24 / 24 / 24 / 24` | `24 / 24 / 24 / 24 / 24` | `0.00106` vs `0.00106` | `0.00103` vs `0.00103` |
| **`occ_cross_emerg`** | `5 / 6 / 12 / 18 / 19` | `5 / 6 / 8 / 6 / 6` | `0.03648` vs `0.04037` | `0.04217` vs `0.05114` |

#### All 24 Physical Families (`Town11`)

*(Column `V4.2 Rev / Active-HO Eps` reports owned-revision episodes [`sum = 36`] and active non-fallback protective-handoff episodes [`BOUNDED_DECEL` or `SHARED_MONITOR`, `sum = 31`], excluding `PHYSICAL_FALLBACK`-only episodes which are included in the sidecar's `137` all-mode `protective_handoff_episode_count`.)*

| ID | Stratum | Roots | `H/J/G` | `E` Safe (`B0/M/B5/T1/V4.2`) | `E_R` Safe (`B0/M/B5/T1/V4.2`) | `V4.2` Rev / Active-HO Eps | Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `F00` | `S2` | `92..95` | `HJ.` | `1/2/2/2/2` | `1/1/1/1/1` | `0 / 0` | Late `T1` trigger (`t=97`) -> `0` `V4.2` revs (`reuse=T1`) |
| `F01` | `S0` | `24..27` | `...` | `3/4/4/4/4` | `3/4/4/4/4` | `0 / 0` | `T1` already `4/4` |
| `F02` | `S1` | `40..43` | `...` | `1/2/4/4/4` | `1/2/2/2/2` | `6 / 2` | `T1` already `4/4`; `V4.2` revised `6` eps, `0` lost |
| **`F03`** | **`S1`** | **`16..19`** | **`HJG`** | **`2/2/1/2/3`** | **`2/2/2/2/2`** | **`6 / 6`** | **Sole `S1` headroom family**: `19/E` rescued (`G`), `16/E` `I_max -89.15%` (`T1`-inherited harm) |
| `F04` | `S2` | `20..23` | `HJ.` | `1/2/1/2/2` | `1/1/1/1/1` | `0 / 0` | Late `T1` trigger (`t=96`) -> `0` `V4.2` revs (`reuse=T1`; `PHYSICAL_FALLBACK` only) |
| `F05` | `S0` | `84..87` | `...` | `3/4/4/4/4` | `3/4/4/4/4` | `0 / 0` | `T1` already `4/4` |
| `F06` | `S2` | `32..35` | `...` | `1/2/3/4/4` | `1/1/1/1/1` | `6 / 0` | `T1` already `4/4`; `V4.2` revised `6` eps, `0` lost |
| `F07` | `S1` | `52..55` | `...` | `1/2/3/4/4` | `1/2/2/2/2` | `0 / 1` | `T1` already `4/4` |
| `F08` | `S0` | `36..39` | `...` | `3/4/4/4/4` | `3/4/4/4/4` | `0 / 0` | `T1` already `4/4` |
| `F09` | `S1` | `64..67` | `...` | `1/2/2/4/4` | `1/2/2/2/2` | `0 / 2` | `T1` already `4/4` |
| `F10` | `S2` | `80..83` | `...` | `1/2/4/4/4` | `1/1/1/1/1` | `6 / 0` | `T1` already `4/4`; `V4.2` revised `6` eps, `0` lost |
| `F11` | `S2` | `68..71` | `...` | `1/2/1/4/4` | `1/1/1/1/1` | `6 / 6` | `T1` already `4/4`; `V4.2` revised `6` eps, `0` lost |
| `F12` | `S2` | `8..11` | `...` | `1/2/4/4/4` | `1/1/1/1/1` | `6 / 0` | `T1` already `4/4`; `V4.2` revised `6` eps, `0` lost |
| `F13` | `S1` | `28..31` | `...` | `1/2/2/4/4` | `1/2/2/2/2` | `0 / 2` | `T1` already `4/4` |
| `F14` | `S1` | `88..91` | `...` | `1/2/2/4/4` | `1/2/2/2/2` | `0 / 2` | `T1` already `4/4` |
| `F15` | `S0` | `12..15` | `...` | `2/4/2/4/4` | `2/3/4/3/3` | `0 / 0` | `T1` already `4/4` |
| `F16` | `S1` | `76..79` | `...` | `1/2/3/4/4` | `1/2/2/2/2` | `0 / 2` | `T1` already `4/4` |
| `F17` | `S2` | `44..47` | `HJ.` | `1/2/1/2/2` | `1/1/1/1/1` | `0 / 0` | `T1` never triggered (`phase0=None`, `reuse=B0_emg`) -> `0` `V4.2` revs |
| `F18` | `S0` | `48..51` | `...` | `3/4/4/4/4` | `3/4/4/4/4` | `0 / 0` | `T1` already `4/4` |
| `F19` | `S0` | `72..75` | `HJ.` | `1/2/2/2/2` | `1/2/4/2/2` | `0 / 2` | Late `T1` trigger (`t=96`) -> `0` `V4.2` revs (`reuse=T1`) |
| `F20` | `S0` | `60..63` | `HJ.` | `2/3/2/2/2` | `2/2/3/2/2` | `0 / 2` | `T1` veto/re-entry harms (`60/E, 63/E`); `0` `V4.2` revs (`reuse=T1`) |
| `F21` | `S1` | `4..7` | `...` | `1/2/3/4/4` | `1/2/2/2/2` | `0 / 1` | `T1` already `4/4` |
| `F22` | `S2` | `56..59` | `...` | `1/2/2/4/4` | `1/1/1/1/1` | `0 / 2` | `T1` already `4/4` |
| `F23` | `S0` | `0..3` | `...` | `3/4/3/4/4` | `3/4/4/4/4` | `0 / 1` | `T1` already `4/4` |

---

## 5. Deep Mechanistic Root-Cause Analysis (Why `STOP_NO_WINNER` Happened)

`Fresh Selection-24` yielded **two sharp, fundamental mechanistic findings** that DEV-only testing (`Town12/Town13`) never revealed:

### 5.1 Finding 1 — Parent-Inherited `Town11` Incremental Harm: Proactive Slowdown-Coincidence (`16/E`) & Veto/Re-Entry Interaction (`60/E, 63/E`)
- **`16/E` (`F03`, `S1 occ_ped_dart`, `v=15.0 m/s, delay=0.15 s`) — Arrival-Window Coincidence Hypothesis**:
  - Bare `B0` and `B0_emg` maintained `~15.1 m/s` (`min_v = 14.39 / 13.53 m/s`) without proactive deceleration and completed `safe=True` with zero contact.
  - `B5` (`col=117, 14.26 m/s`) and frozen parent `empty_v3_T1` (`dv2/y0/early` at tick `58`, vetoed at tick `94`, `col=117, 12.49 m/s`) both decelerated moderately and collided with the pedestrian at tick `117`.
  - `V4.2` revised `dv2/y0/early -> dv6.5/y0.15/yield` at tick `75` + `BOUNDED_DECEL` (`ticks 98..103`), cutting speed down to `2.64 m/s` at contact tick `129` (`I_max = -89.15%` vs `T1`, `occ = 1 -> 11`) while simultaneously **rescuing sibling `19/E` (`occ_cross_emerg`) completely (`safe=True`)**.
  - **Mechanistic interpretation** *(inferred from observed ego speeds and contact ticks; exact pedestrian lane-entry coordinates are not tabulated in the summary JSON)*: Under causal occlusion uncertainty, moderate proactive deceleration (`dv2`) creates a **non-monotone arrival-time coincidence hazard** whenever bare `B0` would otherwise clear the conflict zone before the pedestrian enters the ego lane — delaying ego into the crossing window without providing sufficient stopping authority to stop short of the locus.
- **`60/E` (`F20`, `S0 occ_ped_dart`) & `63/E` (`F20`, `S0 occ_cross_emerg`) — Unrevised `T1` Veto/Re-Entry Interaction**:
  - On `60/E`, `B0` collided at tick `124` (`10.42 m/s`), whereas `B0_emg` braked cleanly starting at tick `103` (`a = -7.0 m/s² -> -26.7 m/s²`, `min_v = 0.55 m/s`, `safe=True`).
  - `T1` initiated `dv3/y0.4/full` at tick `73`, transitioned to `BASE` by tick `98` following a tick-`91` `physical_veto` (`V4.2` logs `PHYSICAL_FALLBACK` at tick `91`), re-entered `COMMITTED` `dv3/y0.4/full` by tick `100`, entered `visible_emergency` (`emg=True`, ticks `103–110`, reaching `a ≈ -4.4 m/s²` at ticks `108–110` following `-0.73` and `-3.22 m/s²` at ticks `104` and `106`), released braking during ticks `118–122`, and collided at tick `125` (`9.18 m/s`). `V4.2` fired `0` revisions, reused `T1`'s CARLA rollout (`reuse=HEGEL_TREE`, identical applied controls and outcome), and additionally logged a single `SHARED_MONITOR` tick at tick `103` (while `T1` records no `protective_handoff_mode`).
  - On `63/E`, `T1` and `V4.2` (`reuse=HEGEL_TREE`, `0` revisions, single `V4.2` `SHARED_MONITOR` tick at `109`) shifted primary `cross` contact `1` tick earlier (`123` vs `B0_emg`'s `124`) and incurred a secondary `van` contact at tick `146` (`I_max +131.37%, I_sum +1051.17%` vs `B0_emg`).

### 5.2 Finding 2 — Structural Inertness of Revision-Only `V4.2` on Late/Untriggered `S0/S2` Headroom Families
- **`V4.2`'s mechanism succeeded on `1 / 1` `S1` headroom families**: across all `8` `S1` families, `T1` was already `4/4` on `7/8` families, leaving only **`F03`** (`|H_S1| = 1`); on `F03`, `V4.2` fired `rev=[75]` -> rescued `19/E` (`G = {F03}`) and cut `16/E` `I_max` by `-89.15%`.
- **Yet across all `5` remaining headroom families (`F00, F04, F17` in `S2`; `F19, F20` in `S0` — `10/10` episodes), `V4.2` fired `0/10` owned revisions (`revs = []`) and reused the reference CARLA rollout (`8/10` `reuse=HEGEL_TREE`, `2/10` `reuse=B0_emg`)**:
  - `F17` (`44/E, 47/E`): frozen `T1` tree never triggered (`phase0 = None`) -> revision-only `V4.2` had zero ownership to revise.
  - `F00` (`92/E, 95/E`), `F04` (`20/E, 23/E`), `F19` (`72/E, 75/E`): `T1` only initiated at tick `96–97` (late initiation followed `2–12` ticks later by `PHYSICAL_FALLBACK` / `SHARED_MONITOR` handoff without revision).
  - `F20` (`60/E, 63/E`): `T1` started `dv3/y0.4/full` at tick `73`, but `evaluate_owned_revision_bank` did not activate before tick-`91` `physical_veto`.
- **Activation Concentration**: `30 / 36` (`83.3%`) of `V4.2`'s owned revisions fired on `5` families (`F02, F06, F10, F11, F12`) where `T1` was already `4/4` safe (`0` lost outcomes; mean `N` full-horizon burden on those `5` already-safe families rose from `0.05973 -> 0.06806`, **`+13.95%`**, alongside the whole 24-family panel increase `0.03262 -> 0.03892`, **`+19.31%`**), leaving only `6` revisions (`3 E + 3 N`) on the sole `S1` headroom family `F03`.

---

## 6. Constructive Turn-11 Rulings & Solution-Path Advice Requested (Please Respond Strictly in English)

Please review this Turn-11 dossier, integrity audit, and the four machine-readable Turn-11 receipts (`Hegel Machine/docs/hegel_contingency/turn11_receipts/`) constructively, verify the root-cause attribution, and provide explicit rulings and **≥ 2 concrete architectural/methodological solution paths** on **Q1–Q4**:

1. **Q1 — Permanent Retirement of `Fresh Selection-24` (`STOP_NO_WINNER`) & Strict Firewall Hold**:
   - Confirm permanently archiving `Fresh Selection-24` as **`STOP_NO_WINNER`** (alongside `Selection-16 STOP_NO_WINNER`), keeping `replication_sealed`, `Unopened Confirmation-48`, `T`, `cert-cohort-unopened/1`, all `15` untouched spare `Town11` families, Bench2Drive 220, Track N, and Halos-366 **completely sealed**.
2. **Q2 — Clean Remediation of the Two Real-CARLA `v3` Evaluator / Coupling Boundary Defects (For Future Registrations Only)**:
   - Confirm the cleanest protocol-preserving fixes for future `v3` work:
     - *(a)* Align the `4` offline evaluator lines (`overlay_screen.py:1340` `c["frame"] > end` and `overlay_v3.py:447–449` `<= n_ticks`, `> n_ticks`, `max(0, n_ticks - first - 1)`) to canonical `contact_adjudication.py:187, 230`.
     - *(b)* For the `4` `B0 -> B0_emg` episodes (`23/E, 47/E, 47/E_R` impact-tick `114` `0.000106–0.000317 m/s²` solver diff + `95/E_R` post-contact tick `114` `packets`/`visible_side_tracks` diff `2` ticks after tick-`112` impact, all with bit-identical pre-divergence ticks `0..113` and `first_ctrl_diff == 114`), what is the cleanest causal-coupling rule that eliminates false `INVALID_PANEL` rejects without weakening pre-contact or pre-divergence verification?
3. **Q3 — Core Strategic & Architectural Crossroads (Please Propose ≥ 2 Concrete Breakthrough Paths)**:
   - Given the prospective evidence — strong `E` safety lift (`B0 37/96 -> M 61/96 -> T1 84/96 -> V4.2 85/96`, `Option B 91.1%` retention, `0` lost `T1` outcomes, `c_n = 0.03087 <= 0.050`) juxtaposed against **`T1`-inherited `Town11` incremental harms (`16/E` slowdown-coincidence + `60/E, 63/E` veto/re-entry interaction)** and **`V4.2` revision-only inertness (`0/10` revisions on `S0/S2` headroom families)** — compare concrete paths forward:
     - **Path 1 (Targeted Controller/Tree Breakthrough on DEV — V5)**: Jointly solve (i) **arrival-window coincidence elimination** (avoid moderate `dv2` slowdowns that delay arrival into darting windows without stopping authority, plus eliminate `physical_veto -> re-entry` monitor interference on `60/E, 63/E`), AND (ii) **earlier initiation / tree-plus-revision co-design** so `S0/S2` late/untriggered families (`F00, F04, F17, F19`) receive proactive protection before tick `96`, before considering any new registration.
     - **Path 2 (Scientific Contract & Evaluation Re-Examination)**: Evaluate whether deterministic **strict zero-atom incremental harm (`0/384`)** across unseen geometries is physically attainable under causal hidden-obstacle preparation (since causal proactive slowdown before an occluded zone can convert a high-speed "clear-before-arrival" `B0` pass like `16/E` into a low-speed contact unless ego stops completely before every occluder — which conflicts with `c_n <= 0.050`), OR whether a **stronger stopping/coincidence-avoidance law CAN still achieve `0/384` harm**, vs what statistically principled harm/risk-control gate should govern prospective certification.
     - **Path 3 (Principled Boundary / Stop-Loss Synthesis)**: Assess when it is scientifically stronger to pivot into an honest mechanistic/boundary study vs investing in one more targeted DEV breakthrough cycle.
4. **Q4 — Preservation of the `15` Untouched `Town11` Spare Families & Separate Two-Phase `E_R` Track**:
   - Confirm keeping all `15` spare `Town11` families untouched (never used as outcome-dependent replacements for `Fresh Selection-24`) and keeping the decoupled two-phase `E_R` DEV track paused until Q3 is resolved.
