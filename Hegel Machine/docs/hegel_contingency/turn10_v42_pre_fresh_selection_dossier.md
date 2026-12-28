# Turn 10 Mandatory Pre-Fresh-Selection Checkpoint Dossier — V4.2 Ownership-Preserving Contingent Revision (`8fad8bcb5`), Strict C99 Acceleration (`PERF-01`), Dual-Panel Qualification (`79/84 +28` & `48/48 +2`, `0` Lost `T1` Rescues), `incremental-overlay-v3`, Sealed Outcome-Blind `Fresh Selection-24` (`4a9bd967`), and Binding Authorization Request

---

## 0. Executive Summary & Binding Compliance Declaration

All six Turn-9 streams (**Streams A, B, C, D, E, F**) under the binding Turn-9 verdict (**`ACCEPT_STAGE_0 | ACCEPT_SELECTION_STOP | APPROVE_V4.2_DEV | HOLD_STAGE_3`**) have been executed on `https://github.com/erzhu419/Assumption-Agent`, branch **`feat/hazard-contingency-carla`**, pinned executable **`HEAD = 8fad8bcb5d9cd87bed0cc9e72a0293a2a98236d1`** (zero executable code changes in this Turn-10 documentation update). All 11 machine-readable JSON receipts referenced below are prepared in `Hegel Machine/docs/hegel_contingency/turn10_receipts/` (currently untracked pending the Turn-10 documentation commit).

- **Historical `Selection-16` Permanently Preserved**: `693b47ce7` remains untouched and reproducible (`STATUS = STOP_NO_WINNER`; `OVERLAY_PROTOCOL_V2_DIGEST = a30ce7297658f9d74103d471ef9488b4c4ffbf1fff6d3d167d23e7b7607c862c`; historical `693b47c` `runtime_dependency_digest = c63dd563abf48ef2a941ed2889d025aa088c7c1728182d958869ce11414a5051`). Zero tuning or re-opening of `Selection-16` occurred.
- **Stream F (Non-Certification `Town11` `4/T B5` Recovery — DONE)**: Original timeout failure archived verbatim (`sha256: 3ff9295f...`); documented recovery replay (`output_sha256: 10299519...`) completed `197` ticks with execution `status = "PASS"` (`safe = false`, `n_collisions = 3`, `ego.geometry_valid = True` on `197/197` ticks, direct coupling `B0` vs `B5` verified through first divergence at tick `37`), closing combined non-cert `B5` execution coverage at **`40/40`** (`turn10_receipts/town11_4T_B5_recovery_receipt.json`).
- **Stream C (`PERF-01` Strict IEEE-754 C99 Kernel + Native Sealing — `ba6e1f77c` — DONE)**: Compiled C99 kernel (`gcc 9.2.0`, `-O2 -fno-fast-math -ffp-contract=off -std=c99`, strict fail-closed `native-backend-seal/1`) recorded **zero behavioral differences across `10` DEV datasets / `2,640` episodes / `460,503` ticks / `14,451,787` lattice rows across all 6 boundaries** (`turn10_receipts/perf01_final_full_dev_zero_diff_receipt.json`). On target HPC CPU `node006`, final **`CTRL-03b` (`8fad8bcb5`) `C11_p2`** recorded sustained `12`-episode `E_R` (`2,153` ticks) **`p50 = 15.46 ms`, `p95 = 20.62 ms` (vs `<= 35 ms` target), `p99 = 22.19 ms` (vs `<= 45 ms`), `max = 23.60 ms`, `gt_25ms = 0`, `gt_50ms = 0`**, with **`0 / 10,756`** C99-vs-Python tick diffs across `48` arm-episodes and `193/193` passing unit tests per backend (`turn10_receipts/ctrl03b_8fad8bc_node006_latency_and_parity_receipt.json`).
- **Stream A & Stream B (`CTRL-01` `377c8648b` -> `CTRL-02` `09a9b7544` -> `CTRL-03` `987a8d4d1` -> `CTRL-03b` `8fad8bcb5` — DONE)**:
  - Experiment C2 (`turn10_receipts/exp_c2_v42e_09a9b75_receipt.json`, 5 arm summaries + 36 `E` witness records summarizing the 6-witness × 4-regime DEV ablation) established that `GRID_V3`'s `dv3` ceiling failed to solve `28/31/76/79 E` (`C10_v3`: `0/6` safe, `incH=2`), motivating Turn-9 §5 Pivot 2 (`dv6.5/yield` causal yield-bank escalation + verified protective handoff: `C11_p2` rescued `28/E` & `31/E` cleanly and achieved `0` collisions on `76/E` & `79/E`).
  - Matched posted-speed (`8.333 m/s`) DEV sensitivity (`turn10_receipts/posted_speed_09a9b75_receipt.json`, `32` arm-cells across `B0, B0_emg, C00, C11_p2`) recorded **`16/16` `safe=True, completed=True, ncols=0, red_ticks=0, revs=[]`** on `Town12 28/31` (`E` and `N`), and **`16/16` `ncols=0, revs=[], red_ticks=143..159, timeout=True, safe=False`** on `Town13 76/79` — including bare `B0` on `4/4` `Town13` cases (`2/2` nominal: `76/N` `red_ticks=159`, `79/N` `red_ticks=159`), demonstrating a red-light-associated completion timeout confounder within the simulated horizon.
  - Final full Dual-Panel Live-CARLA Qualification of **`CTRL-03b` (`8fad8bcb5`, `3,648/3,648` logical arm-cells = `2,688` `DEV-Criticality-v1` + `960` `Discover-48`, `missing=0`, `prior_fail_rows=[]`, `100% c99_lattice_v1 / strict_fail_closed` seal `2686d011...`, `turn10_receipts/day2_dual_panel_8fad8bc_receipt.json`)** achieved **`QUALIFIED_STANDALONE_OVERLAY` on BOTH DEV panels** for **`empty_v3_V42_C11`** (`active_policy_seal: ffa228ea128ba5e6157144237cd8ef1338086a3e05d1ea54b4b3c51f49cf719c`):
    - **`DEV-Criticality-v1` (`336/336`)**: **`E = 79/84 (netE = +28/84)`** (meeting Turn-9 §5's `>= 28/84` gate), **`26/26` `T1` rescues preserved (`0` lost)**, **`28/E` & `31/E` rescued (`ncols=0, safe=True`)**, **`76/E` & `79/E` `0`-collision (`timeout=True, safe=False`)**, **`incH = 0, extH = 0`**, **`c_n = 0.04401 <= 0.050`**, **`c_r = 0.00065 <= 0.050`**, **full-horizon `c_n = 0.06635`** (vs `T1` `0.05207`, disclosed transparently), **`Option B PASS (25/31)`**, and **zero empirical contact-severity regressions** across all 7 non-safe `E` episodes (`21/E` `I_max: 8303.96 -> 7590.26 [-8.6%]`, `I_sum: 15251.06 -> 13032.35 [-14.5%]`, `occ: 16 -> 13`; `23/E` `I_max: 3618.56 -> 3618.12`, `I_sum: 5282.46 -> 5261.59`, `occ: 3 -> 3`).
    - **`Discover-48` (`192/192`)**: **`E = 48/48 (netE = +2)`**, **`2/2` `T1` rescues preserved (`0` lost)**, **`incH = 0, extH = 0`**, **`c_n = 0.01286 << 0.050`** (lower than `T1`'s `0.01320`), **full-horizon `c_n = 0.02181 << 0.050`**, **`c_r = 0.00073`**, **`Option B PASS (16/16)` & `strict_A PASS (16/16)`**.
- **Stream E (V4.2 Attribution & `PASS_same_stack` — DONE)**:
  - On `09a9b7544` (`turn10_receipts/day2_stream_e_09a9b75_receipt.json`), `PASS_same_stack_raw` matched `B0_emg` aggregate safety counts on both panels (`crit_v1`: `51/84 E, 43/84 E_R, 84/84 N, 84/84 R`; `discover48`: `46/48 E, 46/48 E_R, 48/48 N, 48/48 R`).
  - On final `8fad8bcb5` (`DEV-Criticality-v1`, 5 overlay arms), **`empty_v3_V42_C11`** achieves strictly higher `E` efficacy (`79/84, netE=+28`) than `video_v3_cand0_V42` (`77/84, +26`), `permuted_v3_T1_V42` (`77/84, +26`), and `text_only_v3_cand0_V42` (`71/84, REJECTED`), while `video`/`permuted` have slightly lower `DEV-Criticality` nominal burden (`c_n = 0.04349` vs `0.04401`; `fh_n = 0.05771` vs `0.06635`) — all three satisfy the `<= 0.050` legacy `c_n` ceiling (while their full-horizon `c_n` values of `0.05771` and `0.06635` exceed `0.050`, disclosed explicitly). Moreover, `video_v3_cand0_V42` and `permuted_v3_T1_V42` remain outcome- and burden-identical (`77/84` vs `77/84`, `c_n = 0.043488` vs `0.043488`, `fh_n = 0.057710` vs `0.057710`, `0` `safe_diffs`, `4` late ticks `t = 123..151` across `57,655` matched ticks).
- **Stream D (`incremental-overlay-v3`, Sealed `Fresh Selection-24`, & `Town11` Spare Census — `4c5d4ce94..9a698b4d8` — DONE)**:
  - Implemented `overlay_v3.py`, `selection_v3.py`, `native_attestation_v3.py`, pure-Python RFC 8032 `_ed25519_v3.py`, and CLI prerequisite gating (`OVERLAY_PROTOCOL_V3_DIGEST = ffb7421f3d4f6a38b57ce8e2bcd0fc70a4dac7f870f425b32e9c49c56fd19051`), closing all four Turn-9 §7 wiring blockers.
  - Built the outcome-blind **`Fresh Selection-24`** (`fresh-selection-v3/1`, `manifest_sha256: 4a9bd967d77c79109b371929fdb8eb24aa0b4cc3c3410e40e039aa56e720e0ef`, `turn10_receipts/fresh_selection_v3_9a698b4_summary.json`) on HPC static CARLA 0.9.15 OpenDRIVE maps against all 4 exclusion sources (`198` unique corridors, `borrowed_cert_reserves = 0`, `shared_road_ids = []`, `min_clearance_witnessed_m = 156.281 m >= 150.0 m`, `traffic_light_clearance_witnessed_m = 42.459 m >= 40.0 m`, `24` families = `S0:8 / S1:8 / S2:8`, `100% Town11`, `96` roots, `384` eps/arm, `1,920` logical cells, `status = SEALED_UNOPENED_AWAITING_TURN10_SIGNOFF`).
  - **Outside-Frame `Town11` Spare-Corridor Census (Turn-9 §6.4)**: Static OpenDRIVE census (`turn10_receipts/town11_spare_corridor_census_8fad8bc.json`, `0` simulator rollouts) excluding all `198 + 24 = 222` corridors under `>= 150 m` clearance, unique `road_id`s, and `>= 40 m` OpenDRIVE traffic-light clearance (`602` signals) found `688` surviving candidates yielding **`15` mutually disjoint spare `Town11` families** still available outside all `222` excluded/sealed corridors. We kept all `15` untouched awaiting your Turn-10 Q3 ruling (proceed directly to `Fresh Selection-24` vs run a `6`-family `Town11` DEV probe first).
- **Strict Evaluation Firewall Declaration**: Within all audited repository files, prepared receipts, and operational HPC directory inventories, **`Fresh Selection-24` (`4a9bd967...`), `replication_sealed`, `Unopened Confirmation-48`, sealed `T`, `cert-cohort-unopened/1` (`120` primary + `11` reserves), Official Bench2Drive 220, Track N, and Halos-366 have zero executed policy rollouts and remain unopened.** *(As in Turn 8 and Turn 9, host-wide historical access logs are not archived in this repository.)*

---

## 1. Commit Chain, Freeze Verification, and Prepared Receipt Manifest (`37f1fbf93..8fad8bcb5`)

- **Repository / Branch**: `https://github.com/erzhu419/Assumption-Agent` | `feat/hazard-contingency-carla`
- **Pushed Executable `HEAD`**: `8fad8bcb5d9cd87bed0cc9e72a0293a2a98236d1`

| Commit | Stream | Summary (per Git commit history) |
| :--- | :--- | :--- |
| `ba6e1f77c` | Stream C (`PERF-01`) | Strict IEEE-754 C99 lattice kernel, multi-rear sharing, and native backend sealing (`native-backend-seal/1`) |
| `377c8648b` | Stream B (`CTRL-01`) | V4.2 ownership-preserving contingent revision (`VoP^rev`), verified protective handoff, and contact-severity audit |
| `09a9b7544` | Stream B (`CTRL-02`) | Pivot-2 causal `dv6.5/yield` escalation bank, causal STOP clocks, sustained `BOUNDED_DECEL`, and delayed-FIFO invariants |
| `4c5d4ce94` | Stream D (`v3`) | `incremental-overlay-v3` evaluator, `selection_v3` builder/verifier, native attestation, and pure-Python RFC 8032 Ed25519 |
| `d54cb42de` | Stream D (`v3`) | `1e-6 m` IEEE-754 boundary tolerance on OpenDRIVE `<signal s=...>` for real CARLA 0.9.15 `.xodr` maps |
| `9a698b4d8` | Stream D (`v3`) | Per-town OpenDRIVE `road_id` scoping in `selection_v3._clear` |
| `987a8d4d1` | Stream B (`CTRL-03`) | Four control invariants fixing `09a9b7544` Day-2 failures: unrevised lateral preservation, continuous-guard re-arm latch (`_handoff_rearm_required`), scoped protective handoff, and strict `is_yield_authority` (`owned.delta_v < target.delta_v`) |
| **`8fad8bcb5`** | Stream B (`CTRL-03b`) | Non-degradation fix: when `enable_owned_revision=True` (`C10`/`C11`), skip only the hidden-obstacle executable STOP veto (`include_hidden=True`) for unrevised, undropped, non-full-brake owned `HEGEL_TREE` caps while preserving `include_hidden=False`, `C01`, `B5`, revised, `KEEP`, adoption, and full-brake checks |

### Protected Invariants Verified Locally on `8fad8bcb5`
- `python3 scripts/hegel_contingency/check_freeze.py`: **exit `0` (`PASS`)**; zero executable files modified relative to `HEAD = 8fad8bcb5`.
- Historical protocol & runtime digests verified verbatim:
  - `OVERLAY_PROTOCOL_V2_DIGEST`: `a30ce7297658f9d74103d471ef9488b4c4ffbf1fff6d3d167d23e7b7607c862c`
  - `OVERLAY_PROTOCOL_V3_DIGEST`: `ffb7421f3d4f6a38b57ce8e2bcd0fc70a4dac7f870f425b32e9c49c56fd19051`
  - Historical `693b47c` `runtime_dependency_digest` (`34/34` runtime dependencies): `c63dd563abf48ef2a941ed2889d025aa088c7c1728182d958869ce11414a5051`
- Worktree `.so` / `.o` artifacts: **`0`**.
- *(Note on audit provenance: prior implementation commits `ba6e1f77c..8fad8bcb5` record verification summaries and test counts in Git commit messages — including `C00` invariance vs `PERF-01` and `222/222` dual-backend CTRL+PERF tests recorded in `8fad8bcb5`, matching `193` CTRL + `29` PERF test methods — while `193/193` per-backend unit tests on `node006` are backed directly by `turn10_receipts/ctrl03b_8fad8bc_node006_latency_and_parity_receipt.json`; external operational scratch logs are outside this repository.)*

### Machine-Readable Receipts Prepared for Turn-10 Documentation Commit (`Hegel Machine/docs/hegel_contingency/turn10_receipts/`, currently untracked)

| Receipt File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `day2_dual_panel_8fad8bc_receipt.json` | 311,706 | `95dd82484f61b2872bf14a594fe157bc166a607fd4a061c2cae6420210b95c54` |
| `day2_dual_panel_987a8d4_receipt.json` | 308,389 | `c4b8372fe3460ee6b2dc3659cec1acd253ae7491bbc8743af98b5b84547b86c8` |
| `day2_stream_e_09a9b75_receipt.json` | 354,324 | `c791a30dd887595c375f152f823149878ceb5e87305aa3182d1e4a5fd2fb583d` |
| `ctrl03b_8fad8bc_node006_latency_and_parity_receipt.json` | 5,957 | `f70ccdc1331ad1f2e92d4e3b65fc6daf59dea9335a55ec4ca17886894f8810a1` |
| `perf01_final_node006_latency_receipt.json` | 20,823 | `956a130f04d79633ac4ab74a412523389ff8a70a9418088a42f5b4abe65a39a8` |
| `perf01_final_full_dev_zero_diff_receipt.json` | 7,100 | `683bca179cbaef94217d2bb3f621956a40accfe3849199453c6b07372fcfd897` |
| `exp_c2_v42e_09a9b75_receipt.json` | 111,927 | `036e794eb0652d6586e770c1a30ba95043436f9dfa8ce7d5f72dca5c68964ce3` |
| `posted_speed_09a9b75_receipt.json` | 7,450 | `2b53e06a2e60179be6c0661d2d9c4c4306255d7110369b3f504c330687cea865` |
| `fresh_selection_v3_9a698b4_summary.json` | 7,155 | `d47e77af72eaa577467b1c3f44fe158d9df70bea301e576fd2fd650df2976a41` |
| `town11_spare_corridor_census_8fad8bc.json` | 1,744 | `e50193af4c5142378301a7389a0a07637c35a96d07f6216d46615c43a9f26459` |
| `town11_4T_B5_recovery_receipt.json` | 2,482 | `f32b856ee9afd551582824e1091d3b42563fa90c77b346cdb441cb38b5247dc4` |

---

## 2. Stream A & Stream B — Mechanistic Diagnosis, DEV Iteration, and Final Dual-Panel Qualification (`8fad8bcb5`)

### 2.1 Experiment C2 ($2\times2$ + Turn-9 Pivot-2 Validation)
Source: `turn10_receipts/exp_c2_v42e_09a9b75_receipt.json` (5 arm summary tables and 36 `E` witness records summarizing the 6-witness [`21, 23, 28, 31, 76, 79`] × 4-regime [`E, E_R, N, R`] DEV ablation on `09a9b7544`).

| Arm (`09a9b7544`) | Owned Revision | Yield Bank (`dv6.5`) | Protective Handoff | Witness `E` Safe (`6`) | `N` / `R` Safe | `incH` / `extH` | Legacy `c_n` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C00` (`T1` ref) | Off | Off | Off | `0/6` | `6/6` / `6/6` | `0 / 0` | `0.016271` |
| `C01` | Off | Off | On | `0/6` | `6/6` / `6/6` | `0 / 0` | `0.039642` |
| `C10_v3` (Turn-9 §4.2 `dv3` cap) | On | Off | Off | `0/6` | `6/6` / `6/6` | `2 / 2` | `0.028687` |
| `C10_p2` (Pivot-2 yield only) | On | On | Off | `1/6` (`31/E`) | `6/6` / `6/6` | `0 / 0` | `0.036093` |
| **`C11_p2`** (Pivot-2 + Handoff) | **On** | **On** | **On** | **`2/6` (`28/E, 31/E`; `76/E, 79/E` `0`-col)** | **`6/6` / `6/6`** | **`0 / 0`** | **`0.047741`** |

- **Causal Finding**: Under `GRID_V3`'s `3.0 m/s` ceiling (`C10_v3`), no owned revision resolved any target witness (`0/6`, `incH=2`), directly triggering Turn-9 §5 **Pivot 2**. Adding the causally verified `dv6.5/yield` bank (`C10_p2`) rescued `31/E`, and combining it with sustained `BOUNDED_DECEL` protective handoff (`C11_p2`) rescued **both `28/E` and `31/E`** (`ncols=0, safe=True`) and eliminated collisions on **`76/E` and `79/E`** (`ncols=0`) via executed `dv6.5/yield` revisions.

### 2.2 Matched Posted-Speed (`8.333 m/s`) DEV Sensitivity & `Town13 76/79` Red-Light Confounder
Source: `turn10_receipts/posted_speed_09a9b75_receipt.json` (`32` arm-cells across `28/E, 28/N, 31/E, 31/N, 76/E, 76/N, 79/E, 79/N` × `[B0, B0_emg, C00, C11_p2]` with controller speed limit matched to posted `8.333 m/s`).

- **`Town12` (`28/E, 28/N, 31/E, 31/N`)**: **`16/16` `safe=True, completed=True, ncols=0, red_ticks=0, revs=[]`** across all four arms (no collisions, no red-signal ticks, and zero owned revisions when speed matches the posted `8.333 m/s` limit).
- **`Town13` (`76/E, 76/N, 79/E, 79/N`)**: **`16/16` pooled across all four arms (`4/4` per arm, including bare `B0` on `76/E, 76/N, 79/E, 79/N`, i.e., `2/2` nominal `B0` episodes!)** recorded **`ncols=0, revs=[], timeout=True, completed=False, safe=False`** with **`red_ticks = 143` (`76/E`), `159` (`76/N`), `156` (`79/E`), `159` (`79/N`)** identically across all four arms. Separately, in the original `DEV-Criticality-v1` `S1` runs (controller speed **`15 m/s`** per `dev_criticality_v1.py:23–26`, `day2_dual_panel_8fad8bc_receipt.json`), `T1` collided on `76/E` and `79/E` (`I_max = 376.81` and `5924.62`), whereas `V4.2` (`C11`) eliminated collisions (`ncols=0`) while still ending in `timeout=True, safe=False` (the final `8fad8bcb5` receipt logs aggregate safety counts for bare `B0` and does not archive red-signal identity across speed regimes or bare-`B0` episode-level collision timestamps). Together, the matched posted-speed sensitivity establishes a red-light-associated completion timeout confounder on `Town13 76/79` within the simulated horizon and motivates the outcome-blind `>= 40 m` OpenDRIVE traffic-light filter in `fresh-selection-v3/1`.

### 2.3 Transparent Disclosure of DEV Qualification Progression (`09a9b7544 -> 987a8d4d1 -> 8fad8bcb5`)
All three full Dual-Panel Live-CARLA DEV runs are archived as machine-readable receipts prepared in `turn10_receipts/` (DEV panels only; zero access to any sealed split):
1. **`09a9b7544` (`CTRL-02`, `turn10_receipts/day2_stream_e_09a9b75_receipt.json`)**: `empty_v3_V42_C11` was **`REJECTED`** on both panels (`crit_v1`: `E=76/84, incH=1, extH=1, c_n=0.06516`, gained `28/E, 31/E`, lost `44/E, 78/E, 80/E`; `discover48`: `E=48/48, incH=0, extH=0, c_n=0.06196`). *(Disclosure: `day2_stream_e_09a9b75_receipt.json` also records `1` prior simulator timeout `FAIL` row on `text_only_v3_cand0_V42` `80/E`, and logs `0` protective handoffs and `0` command differences despite observed safety differences; historical source confirms the actual telemetry keys are `u_selected`/`u_applied`/`protective_handoff_mode`, and our external aggregation script — not archived in the repository — had queried legacy key names, which was corrected before `987a8d4d1` and `8fad8bcb5`.)*
2. **`987a8d4d1` (`CTRL-03`, `turn10_receipts/day2_dual_panel_987a8d4_receipt.json`)**: `missing=0, prior_fail_rows=[]`. Landed the 4 invariants (unrevised lateral preservation, guarded re-arm latch, scoped protective handoff, strict `is_yield_authority`) -> achieved **`QUALIFIED_STANDALONE_OVERLAY` on BOTH panels** (`crit_v1`: `E=77/84, netE=+26, incH=0, extH=0, c_n=0.04202`; `discover48`: `E=47/48, netE=+1, incH=0, extH=0, c_n=0.01134`), resolving `78/E` harm and cutting `c_n` well below `0.050`, while still losing 3 unrevised straight `T1` rescues (`crit_v1 44/E, 80/E` and `discover48 44/E`). Based on `HEAD` (`8fad8bcb5`) source analysis and synthetic regression tests (the `987a8d4` summary receipt itself does not archive per-tick emergence traces), vetoing an unrevised straight preparation under `enable_owned_revision=True` (where protective handoff is disabled for unrevised preparations) triggered `PHYSICAL_FALLBACK` (`BASE` throttle).
3. **`8fad8bcb5` (`CTRL-03b` — FINAL, `turn10_receipts/day2_dual_panel_8fad8bc_receipt.json`)**: `missing=0, prior_fail_rows=[]`. Removed only the `include_hidden=True` hidden-STOP veto on unrevised straight `HEGEL_TREE` caps when `enable_owned_revision=True` (keeping visible `include_hidden=False`, `C01`, `B5`, revised, `KEEP`, adoption, and full-brake checks intact) -> recovered **3/3 lost `T1` rescues (`0` lost across both panels)**!

### 2.4 Final Full Dual-Panel Live-CARLA Qualification Table (`8fad8bcb5`, `3,648/3,648` Logical Arm-Cells, `0` Prior `FAIL` Rows)
Source: `turn10_receipts/day2_dual_panel_8fad8bc_receipt.json` (`2,688` `DEV-Criticality-v1` + `960` `Discover-48` = `3,648` logical arm-cells, `missing=0`, `prior_fail_rows=[]`, `100%` `c99_lattice_v1 / strict_fail_closed`, `backend_seal_digest: 2686d011ea8ee441b7e34a1430400fe7566b24c387aefe4d2a28e8e2b8bc1e08`).

#### Panel 1 — `DEV-Criticality-v1` (`21` families, `84` roots, `336` eps/arm; 5 overlay arms + 3 comparators)

| Arm (`8fad8bcb5`) | Status | `E` Safe | `netE` vs `M` | `E_R` Safe | `N` / `R` Safe | `incH` / `extH` | Legacy `c_n` | Legacy `c_r` | Full-Horizon `c_n` | Option B (`25/31`) | vs `T1` on `E` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `B0` | comparator | `34/84` | `-17` | `34/84` | `84/84` / `84/84` | — | — | — | — | — | — |
| `B0_emg` (`M`) | comparator | `51/84` | `0` | `43/84` | `84/84` / `84/84` | — | — | — | — | — | — |
| `PASS_same_stack`* | control (`09a9b75`) | `51/84` | `0` | `43/84` | `84/84` / `84/84` | — | — | — | — | — | `== B0_emg` |
| `B5` (`v2+legacy`) | comparator | `49/84` | `-2` | `49/84` | `84/84` / `84/84` | — | — | — | — | — | — |
| `empty_v3_T1_C00` (`T1`) | `QUALIFIED_STANDALONE_OVERLAY` | `77/84` | `+26` | `43/84` | `84/84` / `84/84` | `0 / 0` | `0.03956` | `0.00065` | `0.05207` | `PASS (25/31)` | reference |
| **`empty_v3_V42_C11`** | **`QUALIFIED_STANDALONE_OVERLAY`** | **`79/84`** | **`+28`** | **`43/84`** | **`84/84` / `84/84`** | **`0 / 0`** | **`0.04401`** | **`0.00065`** | **`0.06635`** | **`PASS (25/31)`** | **`+[28/E, 31/E], -[]`** |
| `video_v3_cand0_V42` | `QUALIFIED_STANDALONE_OVERLAY` | `77/84` | `+26` | `43/84` | `84/84` / `84/84` | `0 / 0` | `0.04349` | `0.00065` | `0.05771` | `PASS (25/31)` | `+0` net |
| `permuted_v3_T1_V42` | `QUALIFIED_STANDALONE_OVERLAY` | `77/84` | `+26` | `43/84` | `84/84` / `84/84` | `0 / 0` | `0.04349` | `0.00065` | `0.05771` | `PASS (25/31)` | `+0` net |
| `text_only_v3_cand0_V42` | `REJECTED` | `71/84` | `+20` | `43/84` | `84/84` / `84/84` | `5 / 3` | `0.05082` | `0.00052` | `0.07003` | `PASS (23/31)` | failed `incH, extH, c_n` |

#### Panel 2 — `Discover-48` (`12` families, `48` roots, `192` eps/arm; 2 overlay arms + 3 comparators)

| Arm (`8fad8bcb5`) | Status | `E` Safe | `netE` vs `M` | `E_R` Safe | `N` / `R` Safe | `incH` / `extH` | Legacy `c_n` | Legacy `c_r` | Full-Horizon `c_n` | Option B & A (`16/16`) | vs `T1` on `E` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `B0` | comparator | `36/48` | `-10` | `35/48` | `48/48` / `48/48` | — | — | — | — | — | — |
| `B0_emg` (`M`) | comparator | `46/48` | `0` | `46/48` | `48/48` / `48/48` | — | — | — | — | — | — |
| `PASS_same_stack`* | control (`09a9b75`) | `46/48` | `0` | `46/48` | `48/48` / `48/48` | — | — | — | — | — | `== B0_emg` |
| `B5` (`v2+legacy`) | comparator | `37/48` | `-9` | `46/48` | `48/48` / `48/48` | — | — | — | — | — | — |
| `empty_v3_T1_C00` (`T1`) | `QUALIFIED_STANDALONE_OVERLAY` | `48/48` | `+2` | `46/48` | `48/48` / `48/48` | `0 / 0` | `0.01320` | `0.00073` | `0.02223` | `PASS (16/16)` | reference |
| **`empty_v3_V42_C11`** | **`QUALIFIED_STANDALONE_OVERLAY`** | **`48/48`** | **`+2`** | **`46/48`** | **`48/48` / `48/48`** | **`0 / 0`** | **`0.01286`** | **`0.00073`** | **`0.02181`** | **`PASS (16/16)`** | **`+[], -[]`** |

*\*Footnote: `PASS_same_stack` originates from `turn10_receipts/day2_stream_e_09a9b75_receipt.json` (`PASS_same_stack_raw`), confirming identical aggregate safety counts to `B0_emg` across all four regimes on both panels.*

### 2.5 Empirical 40-Tick Contact-Severity Summary & Final Telemetry Breakdown (`8fad8bcb5`)
Every non-safe `E` episode under either `T1` or `C11` across both panels is itemized below (`Discover-48` has **0** collisions and **0** non-safe `E` episodes under both `T1` and `C11`). *(Scope note: this table reports the empirical 40-tick impulse/occupancy/recontact summaries from `day2_dual_panel_8fad8bc_receipt.json`, comprising **two paired-contact comparisons (`21/E`, `23/E`)**, **four contact eliminations (`28/E`, `31/E`, `76/E`, `79/E`)**, and **one unchanged non-contact failure (`77/E`)**. Under `contact_severity.py:219–237`, matched-window ticks are zero when either trajectory lacks contact; the receipt does not separately record `matched_window_ticks` or censoring fields, and formal repeated-control threshold calibration per `contact_severity.py:240–286` was not performed on DEV and remains available for prospective stages.)*

| Episode (`DEV-Criticality-v1`) | `M` / `T1` / `C11` Safe | `T1` `I_max` / `I_sum` / `I_net` (`occ`, `rec`) | `C11` `I_max` / `I_sum` / `I_net` (`occ`, `rec`) | Empirical Outcome |
| :--- | :---: | :---: | :---: | :--- |
| `28/E` (Town12 S1 target) | `F / F / T` | `389.71 / 534.06 / 460.60 (11, 2)` | **`None (0 collisions, safe=True)`** | **RESCUED (contact eliminated)** |
| `31/E` (Town12 S1 target) | `F / F / T` | `6080.12 / 17892.80 / 17775.60 (6, 0)` | **`None (0 collisions, safe=True)`** | **RESCUED (contact eliminated)** |
| `76/E` (Town13 S1 target) | `F / F / F (to)` | `376.81 / 590.20 / 487.38 (5, 2)` | **`None (0 collisions; C11 timeout=True)`** | **0-COLLISION (contact eliminated)** |
| `79/E` (Town13 S1 target) | `F / F / F (to)` | `5924.62 / 17140.00 / 17032.46 (6, 0)` | **`None (0 collisions; C11 timeout=True)`** | **0-COLLISION (contact eliminated)** |
| `21/E` (paired-contact control) | `F / F / F` | `8303.96 / 15251.06 / 15236.23 (16, 0)` | **`7590.26 / 13032.35 / 13026.93 (13, 0)`** | **IMPROVED (`-8.6% / -14.5%`, `occ 16->13`)** |
| `23/E` (paired-contact control) | `F / F / F` | `3618.56 / 5282.46 / 5273.33 (3, 0)` | **`3618.12 / 5261.59 / 5252.59 (3, 0)`** | **NO REGRESSION (`occ 3->3`)** |
| `77/E` (non-contact control) | `F / F / F` | `None (0 collisions, unsafe)` | `None (0 collisions; C11 timeout=True)` | **UNCHANGED (non-contact)** |

**Final `8fad8bcb5` `empty_v3_V42_C11` `DEV-Criticality-v1` Telemetry Breakdown**:
- `total_owned_revisions = 60` (`30` in `E` episodes + `30` in `N` episodes), `total_protective_handoffs = 75` (**`57 BOUNDED_DECEL` + `18 SHARED_MONITOR`**), `total_cooldown_ticks = 24`.
- Across the **four target episodes**, protective handoffs were **exclusively `BOUNDED_DECEL`** (`0` other-mode activations): **`28/E` = `3`** (`safe=True`), **`31/E` = `4`** (`safe=True`), **`76/E` = `3`** (`0`-collision, `timeout=True, safe=False`), and **`79/E` = `6`** (`0`-collision, `timeout=True, safe=False`).

**Turn-9 §5 Day-2 Gate Scorecard (`empty_v3_V42_C11` on `8fad8bcb5`)**:
- **Targeted efficacy (`28/31` + `76/79`)**: `28/E & 31/E` strict `safe=True`; `76/E & 79/E` `0`-collision (`timeout=True, safe=False`), accompanied by the separate `8.333 m/s` posted-speed sensitivity where `Town13 76/79` showed `16/16` pooled red-light-associated timeouts across all 4 arms including bare `B0` `4/4` (`2/2` nominal) -> **PASS (with explicit red-light sensitivity disclosure)**.
- **Existing DEV wins**: **`26/26` `T1` rescues preserved (`0` lost)** -> **PASS**.
- **DEV-Criticality net `E`**: **`+28 / 84` (`79/84`) >= `+28 / 84` gate** -> **PASS**.
- **Discover-48**: **`48/48` `E` contact-free (`+2` net)** -> **PASS**.
- **Safety**: **`incH = 0`, `extH = 0`**, `100%` legal `N`/`R` on both panels -> **PASS**.
- **Legacy Burden**: `DEV-Criticality c_n = 0.04401 <= 0.050`, `c_r = 0.00065 <= 0.050`; `Discover-48 c_n = 0.01286 <= 0.050`, `c_r = 0.00073 <= 0.050` -> **PASS**.
- **Full-Horizon Burden (disclosed transparently)**: `Discover-48 = 0.02181 <= 0.050`; `DEV-Criticality = 0.06635` (measured over `N` episodes, vs `T1`'s `0.05207`; `DEV-Criticality-v1` records `30` owned revisions in `N` episodes alongside `30` in `E` episodes, without a per-revision causal burden decomposition in the receipt).
- **Retention (Option B)**: **PASS on both panels** (`25/31` on `DEV-Criticality`, `16/16` on `Discover-48`).
- **Empirical 40-Tick Contact-Severity Summary**: **Zero regressions across all 7 non-safe `E` episodes** (four contact eliminations `28/31/76/79`, one unchanged non-contact `77/E`, and two paired-contact controls `21/E` & `23/E` where all three impulse measures `I_max`, `I_sum`, `I_net` decreased on both episodes, while occupied frames decreased on `21/E` [`16 -> 13`] and remained unchanged on `23/E` [`3 -> 3`]).
- **Evidence Integrity**: `3,648/3,648` logical arm-cells, `0` missing, `0` uncoupled pairs, `prior_fail_rows = []`, `100%` `c99_lattice_v1` strict seal `2686d011...` -> **PASS**.

---

## 3. Stream C (`PERF-01` & `CTRL-03b` Target-CPU `node006` Latency & Parity)

Sources: `turn10_receipts/perf01_final_full_dev_zero_diff_receipt.json`, `turn10_receipts/perf01_final_node006_latency_receipt.json`, `turn10_receipts/ctrl03b_8fad8bc_node006_latency_and_parity_receipt.json`, and historical Turn-9 `turn9_receipts/hpc_cpu_latency_breakdown.json`.

| Metric on Target HPC `node006` (ms) | Historical `693b47c` (Pure Python, single `0/E_R` ep)* | `ba6e1f77c` (`PERF-01` C99, sustained 12 `E_R` eps) | **`8fad8bcb5` (`CTRL-03b` `C11_p2` C99, sustained 12 `E_R` eps)** | Turn-9 §9.3 Target |
| :--- | :---: | :---: | :---: | :---: |
| `test_v3_latency` (`n=50`, untouched `25 ms` test) | `25.202` (`rc=1`) | `7.518` (`rc=0`) | *(not re-timed separately; `193/193` unit tests `rc=0` both backends)* | `< 25 ms` (target `< 15 ms`) |
| `rear3_v3_synthetic` microbench (`n=50`) | `143.541` (`PERF-01` `python_reference` on `node006`) | `17.140` (`8.37x` vs `py_ref`) | — | `<= 25 ms` |
| `E_R` `library_ms` `p95` | `52.232` (`n = 101`) | `20.249` (`n = 2,153`) | **`16.887`** (`n = 2,153`, `max 20.60`, `gt_25ms=0`) | `<= 25 ms` |
| `E_R` `total_step_ms` `p95` | `55.905` (`n = 195`) | `24.877` (`n = 2,153`) | **`20.616`** (`n = 2,153`, `2.71x` ratio vs `693b47c` `0/E_R` `p95`) | `<= 35 ms` |
| `E_R` `total_step_ms` `p99` | `60.205` (`n = 195`) | `26.558` (`n = 2,153`) | **`22.191`** (`n = 2,153`) | `<= 45 ms` |
| `E_R` deadline misses (`> 50 ms`) | `not archived` (`n = 195`, `max 74.635 ms`) | `1 / 2,153` | **`0 / 2,153`** (`max 23.599 ms`, `gt_25ms=0`) | report explicitly (`0`!) |
| C99-vs-Python Parity Diffs | — | **`0 / 14,451,787` rows** (`2,640` eps, `460,503` ticks) | **`0 / 10,756` ticks** (`48` arm-eps, `ZERO_DIFF_PASS`) | **`0`** |

*\*Workload note: historical `693b47c` measurements (`turn9_receipts/hpc_cpu_latency_breakdown.json`) sampled one `0/E_R` episode (`n = 101` library ticks, `n = 195` full-step ticks), whereas `PERF-01` and `CTRL-03b` measured a sustained `12`-episode `E_R` workload (`n = 2,153` ticks). In `ctrl03b_8fad8bc_node006_latency_and_parity_receipt.json`, `C10_p2` recorded one transient full-step spike (`max = 201.8939 ms`, `library_ms max = 196.6642 ms`, `3` ticks `> 25 ms`, `1` tick `> 50 ms`; `p95 = 20.8046 ms`, `p99 = 22.5393 ms`; cause on shared `node006` not instrumented), whereas headline `C11_p2` recorded `0/2,153` ticks `> 25 ms` (`max = 23.5986 ms`).*

---

## 4. Stream D (`incremental-overlay-v3`, Sealed `Fresh Selection-24`, & `Town11` Spare Census)

Sources: `Hegel Machine/docs/hegel_contingency/incremental_overlay_v3.md`, `turn10_receipts/fresh_selection_v3_9a698b4_summary.json`, `turn10_receipts/town11_spare_corridor_census_8fad8bc.json`.

- **Protocol & Evaluator Wiring (`4c5d4ce94..9a698b4d8`)**:
  - Closes all four Turn-9 §7 wiring blockers: binds `Option B` explicitly on `replication_sealed`, `unopened_confirmation`, and `certification` (while keeping retention descriptive at `selection_v3`, per `tree_promotion.py:1225–1231` and `overlay_v3.py:541–551`); decouples `Fresh Selection-24` from `dev_manifest_v2` / `Discover-48`; pins every stage independently (`source_manifest_digests` + `stage_specific_manifest_digests` across `selection_v3`, `replication_sealed`, `unopened_confirmation` [`12/48/240` including `T`], and `certification`); enforces the complete prerequisite chain (`DEV -> Fresh Selection -> replication_sealed -> Confirmation-48 -> N=120`) at CLI dispatch, aggregation, and release; and seals the native backend (`native-backend-seal/1`) + pure-Python RFC 8032 Ed25519 attestation (`_ed25519_v3.py`).
  - **Roster Key Mapping (`overlay_v3.py`)**: Registration requires exact canonical keys **`empty_v3_T1`** (mapping to DEV arm `empty_v3_T1_C00`, active seal `1eab4c7d9ffc7fe1cb0581efa648adf3dce9cb01a3b4c79f211baa1109c56a64`) and **`V4.2`** (mapping to DEV arm `empty_v3_V42_C11`, active seal `ffa228ea128ba5e6157144237cd8ef1338086a3e05d1ea54b4b3c51f49cf719c`) alongside frozen comparators `B0`, `B0_emg`, `B5`.
- **Sealed Outcome-Blind `Fresh Selection-24` (`fresh-selection-v3/1`)**:
  - HPC sealed manifest path: `/home/zhengliang01/carla_bench2drive/gate0b_v4/fresh_selection_v3_9a698b4/fresh_selection_v3_manifest.json` (`status = SEALED_UNOPENED_AWAITING_TURN10_SIGNOFF`).
  - `manifest_sha256`: `4a9bd967d77c79109b371929fdb8eb24aa0b4cc3c3410e40e039aa56e720e0ef` (`corridor_sha256`: `6ee1bf10591ee71f975fdb4b517d578593f6ffa21299b358327686220ecc98e0`; `scenario_sha256`: `e9f36e2ca0b4434045c49c8a103199633285b7e3c7cfa1d5be54f5a0870dbedd`).
  - All 4 exclusion sources recorded (`198` unique corridors = `29 + 36 + 131 + 2`): `dev_manifest_v2` (`da9d4aa25c...`), `dev_criticality_v1` (`a1c9deb2bf...`), `cert_cohort_n120_v1` (`120 primary + 11 reserve`, `860cf52904...`), `town11_noncert_bb67939` (`7261b7862e...`).
  - Design & Geometry Guarantees: `24` families (`S0: 8, S1: 8, S2: 8`, `Town11: 24`), `96` roots, `384` eps/arm, `1,920` logical arm-cells; `borrowed_cert_reserves = 0`; `shared_road_ids = []`; `min_clearance_witnessed_m = 156.281 m >= 150.0 m`; `traffic_light_clearance_witnessed_m = 42.459 m >= 40.0 m`; pinned `Town11.xodr` SHA-256 `52ffa8412425b87394afa6a37bf0b688c0584a24df6ae88fea53866acb91e222`.
- **Outside-Frame `Town11` Spare-Corridor Census (Turn-9 §6.4)**:
  - Source: `turn10_receipts/town11_spare_corridor_census_8fad8bc.json` (`0` simulator rollouts; `fresh_selection_v3_status = UNOPENED_GEOMETRY_EXCLUSION_ONLY`).
  - Against all `222` unique excluded/sealed corridors (`198` historical/cert + `24` sealed `Fresh Selection-24`) and all `602` `Town11.xodr` OpenDRIVE traffic lights (`>= 150 m` clearance, unique `road_id`s, `>= 40 m` TL clearance), `21,546` raw candidates (`20,272` valid S2 launch candidates) yielded `688` surviving candidates and **`15` mutually disjoint spare `Town11` families**. All `15` remain untouched pending your Q3 ruling.

---

## 5. Stream E — V4.2 Attribution Factorial & Single Headline Candidate Ruling

Sources: `turn10_receipts/day2_dual_panel_8fad8bc_receipt.json` (final `8fad8bcb5` `V42` 4-initializer comparison on `DEV-Criticality-v1`) and `turn10_receipts/day2_stream_e_09a9b75_receipt.json` (`09a9b7544` `2x4` `C00+V42` factorial + `PASS_same_stack`).

1. **Headline Efficacy Separation on `8fad8bcb5`**: On `DEV-Criticality-v1`, **`empty_v3_V42_C11`** achieves strictly higher `E` efficacy (`79/84, netE = +28`) than `video_v3_cand0_V42` (`77/84, +26`), `permuted_v3_T1_V42` (`77/84, +26`), and `text_only_v3_cand0_V42` (`71/84, REJECTED` with `incH=5, extH=3, c_n=0.05082`), rescuing `28/E` and `31/E` where `video_v3_cand0_V42` and `permuted_v3_T1_V42` fail (`60` owned revisions across `30 E + 30 N` episodes and `75` protective handoffs = `57 BOUNDED_DECEL + 18 SHARED_MONITOR`, with exclusively `BOUNDED_DECEL` on `28/E[3], 31/E[4], 76/E[3], 79/E[6]`; executed `dv6.5/yield` revisions on those four target episodes are established in `exp_c2_v42e_09a9b75_receipt.json`). Trade-off disclosure: `video_v3_cand0_V42` and `permuted_v3_T1_V42` carry slightly lower `DEV-Criticality` nominal burden (`c_n = 0.04349` vs `0.04401`, `fh_n = 0.05771` vs `0.06635`), while all three satisfy the `<= 0.050` **legacy `c_n`** ceiling (their full-horizon `c_n` values of `0.05771` and `0.06635` exceed `0.050`; on `Discover-48`, `empty_v3_V42_C11` is lower than `T1` on both legacy `0.01286` vs `0.01320` and full-horizon `0.02181` vs `0.02223`).
2. **`video_v3_cand0_V42` vs `permuted_v3_T1_V42` under V4.2 (`8fad8bcb5`)**: Identical safety (`77/84 E, 43/84 E_R, 84/84 N, 84/84 R`, `safe_diffs = []`), identical legacy burden (`c_n = 0.043488, c_r = 0.000651`), identical full-horizon burden (`0.057710`), and only `4` late post-event ticks (`33/E t=151`, `49/E t=123`, `77/E t=126`, `93/E t=132`) across `57,655` matched ticks. *(Disclosure: in our earlier `09a9b7544` receipt `day2_stream_e_09a9b75_receipt.json`, the summary recorded `0` command differences even where `text_only` safety differed; historical source confirms the actual telemetry keys are `u_selected`/`u_applied`, and our external aggregation script — not archived in this repository — had queried legacy key names, which was fixed before `8fad8bcb5`, whose `57,655`-tick / `4`-late-tick attribution is authoritative.)*
3. **Conclusion**: Confirms Turn-9 §8 cleanly — **`empty_v3_V42_C11` (`8fad8bcb5`, registered roster key `V4.2`)** is the sole headline deployment candidate (with frozen `empty_v3_T1_C00` as registered parent `empty_v3_T1`), while wild-video initialization (`+24` Round-0 cold-start `E` coverage) is reported honestly as a cold-start and execution-layer attribution finding.

---

## 6. Decisive Turn-10 Authorization Rulings Requested (Constructive Evaluation; Strictly in English)

We have satisfied the Turn-9 Phase-1 exit criteria while keeping all sealed cohorts unopened. Please review this dossier and the 11 prepared receipts (`8fad8bcb5` + docs commit) and issue explicit, binding rulings on **Q1–Q4**:

1. **Q1 — Authorize `turn10-overlay-registration-v3/1` Lock & Single-Shot `Fresh Selection-24` (`4a9bd967...`) Execution**:
   - Do you approve locking `turn10-overlay-registration-v3/1` on executable `8fad8bcb5d9cd87bed0cc9e72a0293a2a98236d1` (with roster keys `V4.2` -> `empty_v3_V42_C11` [`ffa228ea...`] and `empty_v3_T1` -> `empty_v3_T1_C00` [`1eab4c7d...`] alongside `B0`, `B0_emg`, `B5`) and executing sealed outcome-blind **`Fresh Selection-24`** (`24` `Town11` families, `8/8/8 S0/S1/S2`, `1,920` logical arm-cells, `c99_lattice_v1` strict)?
   - **Pre-Registration Burden Gate Confirmation**: Confirm that **legacy `c_n, c_r <= 0.050`** remains the binding burden gate under `incremental-overlay-v3` while **full-horizon burden** (`0.06635` on `DEV-Criticality-v1`, `0.02181` on `Discover-48`) is published transparently alongside it (matching Turn-9 §5).
2. **Q2 — Binding `Fresh Selection-24` Gate & Turn-11 Stop Checkpoint**:
   - Under frozen `overlay_v3.py:529–551` and `tree_promotion.py:1225–1231`, `Option B` retention is **descriptive at `selection_v3`** and **binding at `replication_sealed`, `unopened_confirmation`, and `certification`**, while `selection_v3` binds `netE > 0` vs `B0_emg`, `incH=0`, `extH=0`, `c_n/c_r <= 0.050`, `0` lost `empty_v3_T1` safety outcomes, and **positive incremental efficacy in `>= 2` distinct physical families where each credited family contains an eligible `E` episode on which BOTH `B0_emg` and `empty_v3_T1` failed (rescue-eligible) and `V4.2` achieved a verified rescue against both references on that same episode** (with `INCONCLUSIVE_PARENT_HEADROOM` when `empty_v3_T1` leaves `< 2` physical families containing eligible `T1` failures on `E`). Confirm whether we should keep frozen `overlay_v3.py` semantics unchanged AND pause unconditionally after `Fresh Selection-24` for a mandatory **Turn-11 checkpoint** (especially if `INCONCLUSIVE_PARENT_HEADROOM` occurs) before unsealing `replication_sealed`, `Confirmation-48`, or `N=120`.
3. **Q3 — `Town11` Geographic Transfer (`15` Spare Outside-Frame Families Verified)**:
   - Our static census (`town11_spare_corridor_census_8fad8bc.json`) confirmed **`15` mutually disjoint spare `Town11` families** outside all `222` excluded/sealed corridors (`>= 150 m` & `>= 40 m` TL). Should we **(A)** proceed directly to sealed `Fresh Selection-24` (`24` `Town11` families, `100% Town11`, preserving all `15` spare families untouched) as our prospective `Town11` transfer gate, OR **(B)** first execute a `6`-family (`2/2/2`) outside-frame `Town11` DEV transfer probe drawn from those `15` spare families?
4. **Q4 — Scope of Optional Two-Phase Causal `E_R` Track (Turn-9 §10)**:
   - Confirm keeping the optional two-phase causal `E_R` controller decoupled from the first `V4.2` headline registration so `Fresh Selection-24` and the prospective holdout ladder proceed without delay.
