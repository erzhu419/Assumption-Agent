# Turn-24 Stop-Loss & Strategic Fork Dossier — Frozen V6.2 (`7b1153ded`) Path B Partial Repeatability Evidence & Turn-23 Stream A/D Closure

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/hazard-contingency-v6-urban`
- **Frozen Controller & Scorer Commit**: `7b1153dedef0e6eac95977ea9c436bc7a3456823` (**ZERO diffs** under `Hegel Machine/src/` or any Turn-22 frozen file)
- **Turn-23 Stream A/D Engineering Commit**: `fdddf421251af66a23b655bf99a88dbce71cacff`
- **Turn-24 Audit Snapshot Directory**: `Hegel Machine/docs/hegel_contingency/turn24_stop_loss/` (contains `path_b_partial_audit_summary.json` and full verbatim `raw_ledgers/` from both `jtl110gpu` and `jtl110gpu2`)
- **Firewall & Freeze Integrity**:
  - `check_freeze.py`: **PASS** (all 9 frozen V5 artifacts untouched; parent ancestor verified)
  - `v6_urban_lockbox_SEALED.xml` (63 routes) & `v6_urban_lockbox62_clean_SEALED.xml` (62 routes / 52 families): **100% SEALED — ZERO CARLA executions**
  - `bench2drive220.xml` (Official 220 V6): **ZERO executions**
  - Job `24732` outcome quarantine & all Track 1 sealed cohorts: **100% UNTOUCHED**

---

## Executive Summary & Requested Ruling

Following the Turn-23 binding authorization, we completed **100% of Stream A and Stream D engineering closures** (`fdddf4212`, verified on HPC via `scheduleurm` job `t246128`: Py3.11 **223/223 passed**, Py3.8 **59/59 passed**) and launched **Stream C / Path B (`v62_b2dn_repeatability_dev16_v1`)** on the homogeneous two-host RTX 3080 Ti pool (`jtl110gpu` + `jtl110gpu2`, same-route-same-physical-GPU, Latin-square arm order, frozen `7b1153ded`).

After ~10 wall-clock hours (~34 GPU-hours across 4 dedicated RTX 3080 Ti GPUs, 58 total attempt records across 52 unique `(route, repeat, arm)` cells), the operator invoked **early stop-loss (Option A)** rather than burning another 20+ GPU-hours, for **two decisive, independently auditable reasons**:

1. **Empirical Collapse of 100%+ of Pilot16's Positive Signal Under Homogeneous Repeatability**:
   - The **7 routes that completed clean, non-crash matched triplets** (`3816, 11333, 20999, 24906, 25612, 25727, 25753`) happened to be **the exact subset that carried > 100% of original Pilot16's positive net signal**:
     - **Original Pilot16 on these exact 7 routes**: `VAD = 54.43 (28.6% SR)`, `EMG = 38.33 (0.0% SR)`, `FULL = 67.57 (42.9% SR)` -> **`Delta_1 = +13.14 DS (+14.3 pp SR)`**, **`Delta_2 = +29.24 DS (+42.9 pp SR)`**.
     - **Original Pilot16 on the remaining 9 routes**: `VAD = 45.25`, `EMG = 53.42`, `FULL = 45.53` -> **`Delta_1 = +0.28 DS`**, **`Delta_2 = -7.89 DS`**.
   - **In homogeneous RTX 3080 Ti Path B Repeat 1 on those exact 7 routes**:
     - `VAD = 57.68 (28.6% SR)`, `EMG = 55.30 (28.6% SR)`, `FULL = 54.92 (28.6% SR)` -> **`Delta_1 = -2.76 DS (+0.00 pp SR)`** (a **`-15.90 DS` collapse**), **`Delta_2 = -0.38 DS (+0.00 pp SR)`** (a **`-29.62 DS` collapse**).
   - Across **all 11 clean matched route-repeat triplets** (`7` Repeat-1 + `4` Repeat-2): `Delta_1 = -1.97 DS (+0.00 pp SR)` (`-2.48 DS` equal-route-weight), `Delta_2 = +5.51 DS (+0.00 pp SR)` (`+4.45 DS` equal-route-weight), where **100% of positive `Delta_2`** comes from a single stochastic `emg` crash on `25612 r2` (`emg = 4.90`, 7 layout collisions) while `VAD` and `FULL` tied at `70.00`.
   - Even if all 9 remaining routes replicated their original Pilot16 deltas verbatim (`Delta_1 = +0.28`, `Delta_2 = -7.89`), combining with the 7 repeated routes yields a full 16-route ceiling of **`Delta_1 ≈ -1.05 to -0.93 DS` and `Delta_2 ≈ -4.60 to -2.49 DS` with `0.00 pp SR`** — far below both the Turn-23 Path B advancement screen (`Delta_1 >= +5 DS / +5 pp SR`, `Delta_2 >= +3 DS / +3 pp SR`) and primary G4 (`+10 DS / +10 pp SR`).

2. **Three Disclosed Path B Runner/Hardware Infrastructure Defects**:
   - **12 GB RTX 3080 Ti VRAM Ceiling on Town12 / Town05**: 6 zero-progress runs (`28008` × 5 on `jtl110gpu:GPU0` with `CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)`; `2460 r1 VAD` on `jtl110gpu2:GPU1` with `CUDA out of memory. Tried to allocate 92.00 MiB`) were misclassified by the repeatability runner as `driving_failure` (`DS=0.0`). Separately, `19681` (Town12) on `jtl110gpu2:GPU0` (where desktop Xorg + gnome-shell occupy 161 MiB) hit `11.76 / 12.29 GB` VRAM, causing 5× PCIe thrashing (`Ratio = 0.011x`, **5.2 hours** for a single `emg` episode).
   - **300s Startup Retry Hang**: `--timeout 300.0` caused `leaderboard_evaluator.py` to retry failed TrafficManager/world loads 16–60 times, wasting **5.1 hours (`18,331s`)** on a single failed startup (`block_1 28147 att1`).
   - **Concurrent Shared-Directory Telemetry Cross-Match Bug**: On `jtl110gpu`, `block_1` (`28147 r1 VAD att1`, `infra_crash`) matched `RouteScenario_3816_..._telemetry.json` created concurrently by `block_0` because `classify_episode` diffed `telemetry/<arm>/` without filtering by `RouteScenario_{rid}_`.

We explicitly disclose **both** the scientific collapse and all three runner defects, label the partial Path B dataset strictly **descriptive / early-stopped (NOT a prospective `/2` rehearsal)**, and request a binding Turn-24 ruling on:
- **Q1**: Formal **Path C Stop-Loss closure** of frozen V6.2 (`7b1153ded`) across both tracks (keeping Lockbox 62 and Official 220 sealed) and formal acceptance of Turn-23 Streams A & D engineering closures (`fdddf4212`).
- **Q2**: **Post-Stop-Loss Strategic Fork Adjudication** — comparing **Path 1 (Publish Now: Honest Negative-Boundary + Longitudinal Information-Feasibility Theory + Track 1 Causal Findings + Sensor Repeatability Audit)** vs. **Path 2 (Genuine Architectural Pivot away from post-hoc low-level throttle/brake overrides on VAD if pursuing a reproducible `+10 DS / +10 pp SR` Bench2Drive-220 breakthrough)**, with concrete mechanisms, target-venue realism, and exact falsification criteria.

---

## Section 1 — Completed Turn-23 Stream A & Stream D Engineering Closures (`fdddf4212`)

Every Turn-23 offline/infrastructure requirement was implemented strictly outside frozen controller/scorer files (verified by `git diff 7b1153ded..fdddf4212`, `check_freeze.py PASS`, and HPC pytest `t246128`: **223/223 Py3.11 + 59/59 Py3.8 passed**):

| Turn-23 Requirement | Committed Artifact (`fdddf4212`) | Verified Result |
|---|---|---|
| **Stream A — Post-Stop Clearance Diagnostic (§2.2)** | `Hegel Machine/scripts/hegel_contingency/b2d_v6_poststop_audit.py`<br>`Hegel Machine/tests/hegel_contingency/test_b2d_v6_poststop_audit.py`<br>`Hegel Machine/docs/hegel_contingency/turn21_prep/pilot16_v62_poststop_audit.json` | Independently reproduces Turn-23 §2.2 synthetic weak-plant post-stop OBB gaps (`-1.987 m` at `d=0`, `-2.314 m` at `d=1`; strong-plant `+1.857 m` / `+1.530 m`). Audits all **611** live Pilot16 selected preparations (`VAD_V6_full` 431 + `VAD_V6_viscap` 180): **611/611** honestly classified as `insufficient_observation_support` because live `hc-ipc/2` telemetry does not serialize full crossing-actor post-stop kinematics (`negative_poststop=0`, `revised_before_conflict=0` asserted only where supported). |
| **Stream D — Historical Route `23199` Overlap Audit (§5.4)** | `Hegel Machine/docs/hegel_contingency/turn21_prep/lockbox_overlap_audit_t23.json`<br>`Hegel Machine/docs/hegel_contingency/turn21_prep/v6_lockbox62_family_map.json`<br>Sealed XML: `v6_urban_lockbox62_clean_SEALED.xml` (`sha256=732be9d00a939046...`) | Outcome-blind geometric scan of all **8** historical smoke/dev/profile XMLs against `v6_urban_lockbox_SEALED.xml` (`be0bfe33...`): **only** `23199` (`profiling/b2d_screened_profile3.xml`, `22f1a8d7cda1`, `Town12 ControlLoss`, singleton `lockbox63_fam_025`, `min_dist_m=0.0`) overlapped. Prospectively excluded with no replacement -> clean **62 routes / 52 geographic families** (canonical family-map digest `3e705015471804e3...`, raw SHA-256 `300722b3ea731df7...`). Both original 63-route and clean 62-route records preserved. |
| **Stream D — Blockers D1 & D2 Canonical `/2` Manifests (§5.1–§5.2)** | `Hegel Machine/docs/hegel_contingency/turn21_prep/v62_registration_v2_1_canonical/` (`parent_v2_1_canonical.json`, `b2dn_lockbox62_v2_1_canonical.json`, `b2dn_official220_v2_1_canonical.json`) | Replaced raw-byte hashes with canonical parsed-JSON family-map digests (`3e705015...` for Lockbox 62; `ceef5475...` for Official 220), pinned full executable worker configs (`telemetry_dir`, `vad_config_path`, `vad_ckpt_path`, `bench2drive_zoo_root`, `device`, `perception_score_threshold`, `effective_controller_mode`) on identical logical mount `/home/erzhu419/b2d_v62_logical_root` across both RTX 3080 Ti hosts, and verified `b2dn_lockbox62_v2_1_canonical.json` passes `ev._preflight()` cleanly. |
| **Stream D — Blocker D3, Tightened G3 Witness Verifier & Two-Way G4 Checker (§4.4, §5.3, §7.3, §8.1)** | `Hegel Machine/scripts/hegel_contingency/b2d_v6_release_gate_v2.py` (`b2d-v6-release-gate/2`, `g4-b2dn-two-way-superiority/1`)<br>`Hegel Machine/tests/hegel_contingency/test_b2d_v6_release_gate_v2.py`<br>`Hegel Machine/docs/hegel_contingency/turn21_prep/pilot16_v62_g3_exact_48_witnesses.json` | Rejects Turn-23 §4.4 malformed G3 witness (`full_v62_no_clear`, `ticks_checked=0`, `u_ref==u_shadow`), rejects Turn-23 §5.3 mutated checkpoint digest and mutated `full->emg` mode, enforces same-route-same-physical-GPU hardware-assignment digest, implements two-way G4 (`+10/+10` primary, `+5/+5` secondary, full safety/PF non-regression), and re-verified **48/48** exact Pilot16 primary G3 witnesses (`16/16` Full-vs-VAD, `16/16` EMG-vs-VAD, `13/16` Full-vs-EMG). |
| **Stream C/D — Dual-Host Homogeneous RTX 3080 Ti Numerical Equivalence (§6.3, §8.1)** | Logical mount `/home/erzhu419/b2d_v62_logical_root` on `jtl110gpu` & `jtl110gpu2` | Verified identical `CarlaUE4-Linux-Shipping` SHA-256 (`1da989e4ff136e06...`), identical `vad_b2d_base.pth` SHA-256 (`0f2d48b5c6cdb06d...`), identical Torch `1.12.1+cu113` / CUDA `11.3` / cuDNN `8302`, and **exact `0.000e+00` bitwise-identical 2× VAD forward-pass replay** both within and across hosts (`default_tf32`: `fut=a50860d19398a57b`, `score=7a6e4d6057ab9f57`; `tf32_off`: `fut=bac4920bfb0b5320`, `score=72898b2e25ae2a0d`). |

---

## Section 2 — Partial Path B (`v62_b2dn_repeatability_dev16_v1`) Complete Empirical Audit

### 2.1 Execution Accounting Across All 4 Dedicated-GPU Blocks (Zero Omissions)

All raw attempt ledgers (`block_{0..3}_attempts.jsonl`) and CARLA result JSONs are committed under `Hegel Machine/docs/hegel_contingency/turn24_stop_loss/raw_ledgers/` and aggregated in `path_b_partial_audit_summary.json`.

| Block | Host (Dedicated RTX 3080 Ti) | Total Attempts | Clean Valid Completed | Clean Valid Driving Failure | Agent-Crashed (Confirmed CUDA OOM) | Infra Crash (CARLA/TM) | Total Wall Time |
|---|---|---:|---:|---:|---:|---:|---:|
| `block_0` | `jtl110gpu` GPU0 | 26 | 12 | 9 | **5** (`28008` × 5: `CUBLAS_STATUS_ALLOC_FAILED`) | 0 | 35,276 s (9.8 h) |
| `block_1` | `jtl110gpu` GPU1 | 10 | 0 | 4 | 0 | **6** (`28147` × 6; `att1` hung **18,331 s**) | 34,454 s (9.6 h) |
| `block_2` | `jtl110gpu2` GPU1 | 20 | 7 | 9 | **1** (`2460 r1 VAD`: `CUDA out of memory`) | **3** (`2460` CARLA crash) | 30,739 s (8.5 h) |
| `block_3` | `jtl110gpu2` GPU0 | 2 | 1 | 1 | 0 | 0 (`19681 r1 emg` thrashed **18,698 s**; `full` cancelled at ~14.4 ks) | 21,351 s (5.9 h) |
| **Total** | **4 GPUs** | **58** | **20** | **23** | **6** | **9** | **121,820 s (33.8 GPU-h)** |

- Unique `(route, repeat, arm)` cells attempted: **52** -> **43** clean valid scored cells, **6** confirmed CUDA OOM cells (excluded from clean driving totals, fully disclosed), **3** infra-only cells (`28147 r1` all 3 arms).
- Complete clean matched `(VAD, VAD_V6_emg, VAD_V6_full)` triplets: **11 route-repeats** across **7 unique routes** (`7` Repeat-1 triplets + `4` Repeat-2 triplets).

### 2.2 Route-by-Route Comparison: Original Pilot16 vs. Homogeneous Path B (The 7 Clean Matched Routes)

| Route | Town | Pilot16 `prev` | Original Pilot16 (`VAD / EMG / FULL`) | Pilot16 `d1 / d2` | Path B Repeat 1 (`VAD / EMG / FULL`) | Path B r1 `d1 / d2` | Path B Repeat 2 (`VAD / EMG / FULL`) | Path B r2 `d1 / d2` | Repeatability Verdict |
|---|---|---:|---|---:|---|---:|---|---:|---|
| **`11333`** | Town12 | 5 | `7.07 / 52.59 / 100.00` | **`+92.93 / +47.41`** | **`27.23 / 14.13 / 14.13`** | **`-13.10 / 0.00`** | — | — | **98.29% of Pilot16 `Delta_1` COMPLETELY VANISHED** (`lay: 2/0/0`, all 3 PF) |
| **`3816`** | Town13 | 60 | `100.00 / 48.31 / 100.00` | `0.00 / +51.69` | `100.00 / 100.00 / 100.00` | `0.00 / 0.00` | `100.00 / 100.00 / 100.00` | `0.00 / 0.00` | Pilot16 `+51.69` `d2` vanished in **both** repeats |
| **`20999`** | Town12 | 0 | `100.00 / 60.00 / 100.00` | `0.00 / +40.00` | `100.00 / 100.00 / 100.00` | `0.00 / 0.00` | — | — | Pilot16 `+40.00` `d2` (`prev=0`) vanished |
| **`25612`** | Town05 | 75 | `70.00 / 7.54 / 70.00` | `0.00 / +62.46` | `70.00 / 70.00 / 70.00` | `0.00 / 0.00` | `70.00 / 4.90 / 70.00` | `0.00 / +65.10` | Intermittent `emg` crash (`lay=7` in r2) rescued by `full`, but **`0.00` vs bare `VAD` in 3/3 runs** |
| **`25753`** | Town11 | 1 | `34.58 / 30.95 / 32.77` | `-1.81 / +1.82` | `34.58 / 32.77 / 30.95` | **`-3.63 / -1.82`** | `34.58 / 32.77 / 30.95` | **`-3.63 / -1.82`** | Deterministically negative vs both `VAD` and `emg` in **both** repeats |
| **`24906`** | Town03 | 4 | `26.27 / 27.57 / 28.87` | `+2.60 / +1.30` | `28.87 / 28.87 / 26.27` | `-2.60 / -2.60` | `27.57 / 28.87 / 28.87` | `+1.30 / 0.00` | Pure `TickRuntime` noise band (`r3` partial: `VAD=18.89`, `FULL=26.27`) |
| **`25727`** | Town04 | 8 | `43.09 / 41.36 / 41.36` | `-1.73 / 0.00` | `43.09 / 41.36 / 43.09` | `0.00 / +1.73` | — | — | `TickRuntime` tie vs `VAD` (`~41–43`) |

### 2.3 Aggregate Collapse Summary & Remaining-9 Ceiling Calculation

| Cohort / Slice | `n` | `VAD` DS (SR) | `EMG` DS (SR) | `FULL` DS (SR) | `Delta_1 = FULL - VAD` | `Delta_2 = FULL - EMG` | `Delta_3 = EMG - VAD` | PF (`V/M/F`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Original Pilot16 — ALL 16 routes** | 16 | 49.27 (25.0%) | 46.82 (18.8%) | 55.17 (31.3%) | `+5.91 (+6.3 pp)` | `+8.35 (+12.5 pp)` | `-2.45 (-6.3 pp)` | 9 / 10 / 10 |
| **Original Pilot16 — EXACT 7 repeated routes** | 7 | 54.43 (28.6%) | 38.33 (0.0%) | 67.57 (42.9%) | **`+13.14 (+14.3 pp)`** | **`+29.24 (+42.9 pp)`** | `-16.10 (-28.6 pp)` | — |
| **Original Pilot16 — remaining 9 routes** | 9 | 45.25 (22.2%) | 53.42 (33.3%) | 45.53 (22.2%) | **`+0.28 (+0.0 pp)`** | **`-7.89 (-11.1 pp)`** | `+8.17 (+11.1 pp)` | — |
| **Path B Repeat 1 — EXACT 7 repeated routes** | 7 | **57.68** (28.6%) | 55.30 (28.6%) | 54.92 (28.6%) | **`-2.76 (+0.0 pp)`** | **`-0.38 (+0.0 pp)`** | `-2.38 (+0.0 pp)` | 4 / 4 / 4 |
| **Path B Equal-Route Mean — 7 routes (r1+r2)** | 7 | **57.59** (28.6%) | 50.65 (28.6%) | 55.11 (28.6%) | **`-2.48 (+0.0 pp)`** | `+4.45 (+0.0 pp)` | `-6.93 (+0.0 pp)` | 4 / 4 / 4 |
| **Path B All 11 Clean Triplets (r1+r2)** | 11 | **57.81** (27.3%) | 50.33 (27.3%) | 55.84 (27.3%) | **`-1.97 (+0.0 pp)`** | `+5.51 (+0.0 pp)` | `-7.48 (+0.0 pp)` | 6 / 6 / 6 |

**Additional Clean Partial Cells Observed Outside Complete Triplets**:
- `19681 r1` (Town12 `ParkedObstacle`, Pilot16 was `33.14 / 33.89 / 33.14`): Path B **`VAD = 100.00` (`Completed` in 44 min)**, `EMG = 33.14` (`TickRuntime`, 5.2h VRAM thrash), `FULL` cancelled mid-thrash. This directly confirms **bare `VAD` alone can swing by `+66.86 DS` (`33.14 <-> 100.00`) across homogeneous repeats** on the same route and GPU!
- `2460 r1 & r2` (Town12): `EMG = 100.00`, `FULL = 100.00` in both repeats (`VAD` suffered CUDA OOM on `r1` and 300s×16 startup hang on `r2`).
- `24906 r3` (Town03): `VAD = 18.89` (1 veh collision, `TickRuntime`), `FULL = 26.27` (`TickRuntime`); `EMG` was running at cancellation.
- `26872 r1` (Town11): `VAD = 12.20` (`TickRuntime`); `28008 r1` (Town05): `VAD = 10.15` (`TickRuntime`, 2 veh + 1 lay).

**Key Scientific Attribution Finding (Variance Decomposition)**:
Because our dual-host VAD forward-pass probe (`fdddf4212`) established **`0.000e+00` bitwise identity** of PyTorch/MMCV/CUDA inference on fixed camera tensors within and across both RTX 3080 Ti hosts, the dramatic cross-repeat trajectory divergence observed on identical hardware (`11333 FULL`: `100.0 -> 14.13`; `19681 VAD`: `33.14 -> 100.0`; `3816 EMG`: `48.31 -> 100.0`; `20999 EMG`: `60.0 -> 100.0`; `25612 EMG`: `7.54 -> 70.0 -> 4.90`) proves that **closed-loop CARLA Vulkan rendering / asynchronous sensor-frame & physics micro-variations are amplified into massive bimodal score swings (`30 <-> 100`) by `VAD`**. Single-run exploratory `B2D-N` deltas (`n=1` per route) are therefore severely confounded by simulator-amplified variance — and once controlled via matched homogeneous repeats on the exact 7 routes that produced Pilot16's gains, **frozen V6.2 shows zero repeatable superiority over bare `VAD` (`-2.76 DS`, `0.00 pp SR`)**.

---

## Section 3 — Root-Cause Diagnosis: Why Post-Hoc Low-Level Contingency (`V6.2`) Cannot Beat `VAD` on Bench2Drive

Across **both** closed-loop Bench2Drive tracks (`B2D-S` DEV76: `Delta_1 = +1.40, Delta_2 = -0.54, Full - viscap = -0.97`; `B2D-N` partial Path B: `Delta_1 = -2.76` on r1 of Pilot16's 7 winning routes), a consistent structural picture has emerged:

1. **Dominant Failure Mode in `VAD` Is Not Preventable by Longitudinal Braking Overrides**:
   - In both Pilot16 (`9/16` PF in VAD, `10/16` PF in Full) and Path B (`4/7` PF in all three arms on the 7 clean routes), the overwhelming majority of lost Driving Score comes from **`Failed - TickRuntime` (4000-tick deadlock / hesitation / stalled progress at `10–43%` RC)** and **lateral/semantic mis-maneuvers** (e.g., parked-obstacle bypasses, unprotected left turns, junction deadlocks, layout scrapes during narrow overtakes).
   - A post-hoc longitudinal safety/contingency layer that only modulates `throttle/brake` (while keeping `VAD`'s steering and trajectory planner untouched) **cannot unblock a stalled planner, cannot synthesize an evasive lateral/lane-change trajectory around an obstacle, and often slightly exacerbates hesitation/RC loss** (seen deterministically on `25753`: `VAD 34.58 > EMG 32.77 > FULL 30.95` in both repeats).
2. **Where `V6.2` Does Help Is Too Narrow to Move Headline Bench2Drive-220 DS/SR by `+10/+10`**:
   - Geometric crossing clearance (`crossing_clearance.py`) is genuinely helpful on narrow conflict-zone cases (`26872/29073` in `B2D-S`), and `Full` intermittently avoids `emg`'s over-braking layout crashes (`25612 r2`). However, preventing `emg`'s own self-inflicted crash merely returns `Full` to parity with bare `VAD` (`70.00 = 70.00`), yielding `Delta_1 = 0.00`.
3. **Runtime / Compute Overhead Under Real End-to-End Inference**:
   - Even on synchronous CARLA, adding V6.2 planning (`p95 = 79.3 ms` in B2D-S; up to `188 ms` on preventive-heavy routes in B2D-N) alongside 12 GB VRAM pressure with `VAD` cannot meet 20 Hz real-time constraints without major architectural redesign.

---

## Section 4 — Questions for Turn-24 Binding Adjudication

Please verify the pushed Turn-24 artifacts (`raw_ledgers/`, `path_b_partial_audit_summary.json`, and `fdddf4212` Stream A/D deliverables) and respond in **English** with binding adjudication on:

### Q1 — Formal Path C Stop-Loss Closure for Frozen V6.2 (`7b1153ded`) & Stream A/D Acceptance
1. Do you formally verify and accept the **Turn-23 Stream A & Stream D engineering closures** committed at `fdddf4212` (post-stop clearance diagnostic, outcome-blind `23199` overlap resolution & clean 62-route/52-family Lockbox, canonical `/2` registration manifests, tightened 48/48 G3 witness verifier + cross-stage semantic identity checker `b2d-v6-release-gate/2`, and dual-host bitwise VAD probe)?
2. Given the collapse of the 7 Pilot16 winning routes from `Delta_1 = +13.14 / Delta_2 = +29.24` (Pilot16) to `Delta_1 = -2.76 / Delta_2 = -0.38` (`0.00 pp SR`) in Path B Repeat 1 (and `-2.48 / +4.45` equal-route-weight across r1+r2), do you formally issue **Path C Stop-Loss closure (`CLOSE_V62_B2DN_STOP_LOSS`)** for frozen V6.2 (`7b1153ded`), keeping **Lockbox 62 (`v6_urban_lockbox62_clean_SEALED.xml`)** and **Official 220** strictly sealed and untouched?
3. Specifically, is there ANY scientific reason to spend 3–4 GPU-hours finishing a clean Repeat-1 on the remaining 9 Pilot16 routes (after fixing the 3 runner bugs) for a symmetric 16-route negative-result table, OR is the 7-route collapse + Pilot16 decomposition already sufficient to close V6.2 immediately?

### Q2 — Post-Stop-Loss Strategic Fork (Honest Comparison of Two Paths)
The user must now choose between **two fundamentally different next steps**. Please provide a sharp, realistic, non-evasive comparative assessment and concrete blueprint for both:

- **Strategic Path 1 — Consolidate & Publish Now (Honest Boundary / Theory + Track 1 + Bench2Drive Negative-Boundary & Variance Audit Paper)**:
  - Using **only** our already-verified frozen artifacts (longitudinal information-feasibility theory + V5 frozen artifacts + Track 1 blind actuation-by-information results + B2D-S DEV76 negative incremental boundary & crossing-clearance diagnostic + B2D-N Pilot16 vs. homogeneous repeatability audit exposing closed-loop rendering-amplified variance vs. bitwise-deterministic neural inference), what is the **single strongest, reviewer-proof thesis**, what claims must be **strictly retired**, what **target venue tier** (e.g., *RA-L / T-ITS / IV / ITSC / CoRL / ICRA*) is realistically competitive without overclaiming, and does it require **zero** further CARLA runs (or at most a small, bounded symmetry completion)?

- **Strategic Path 2 — Genuine Paradigm Pivot Toward a Reproducible Positive Bench2Drive-220 Breakthrough (`>= +5` to `+10 DS / pp SR`)**:
  - Suppose the user instead prioritizes achieving an **indisputable positive gain on Bench2Drive-220** over publishing a negative-boundary study. Given our diagnosis that post-hoc longitudinal throttle/brake overrides on top of `VAD` cannot fix `TickRuntime` deadlocks or lateral/semantic planning failures (and **explicitly banning** incremental V6.3 parameter sweeps), please propose **2–3 genuinely distinct, architecturally sound candidate mechanisms** (e.g., planner-level multimodal trajectory scoring / contingency-aware lateral+longitudinal replanning / deadlock-recovery & interactive occlusion-aware trajectory generation integrated with open Bench2Drive baselines like `VAD` / `UniAD` / `TCP` / `DriveTransformer`, or an alternative high-leverage paradigm) — **with exact mechanism contrasts, realistic expected DS/SR ceiling, compute footprint on our 2×2 RTX 3080 Ti + HPC CPU cluster, and a strict 1-week minimal falsification gate** before touching Lockbox 62 or Official 220.

Please include your usual **Binding Turn-24 Tokens** at the end of your review.
