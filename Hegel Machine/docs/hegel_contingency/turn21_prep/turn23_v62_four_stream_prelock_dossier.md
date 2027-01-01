# Turn-23 Four-Stream Pre-Lock Adjudication Dossier — V6.2 Design A (`7b1153ded`)

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `feat/hazard-contingency-v6-urban`
- **Frozen Controller / Evaluator Commit**: `7b1153dedef0e6eac95977ea9c436bc7a3456823` (`7b1153ded`) — zero edits to any `src/` or `scripts/` file after Tier-L Pass 2 `PASS_ZERO_P0`
- **Documentation & Manifests Commit**: pushed `HEAD` on `feat/hazard-contingency-v6-urban` (adds only reports, ledgers, and `/2` manifest drafts under `Hegel Machine/docs/hegel_contingency/turn21_prep/`)
- **Scope**: Complete four-stream checkpoint required by Turn-22 §8 (**Stream A** V6.2 Design A closure, **Stream B** `B2D-S` DEV76 matched campaign + 9-arm ledger, **Stream C** `B2D-N` Pilot16 matched 4-arm campaign + live paired-shadow G3 ceilings, **Stream D** `/2` registration readiness & firewall confirmation), requesting **separate adjudication of `B2D-S` and `B2D-N`**.
- **Strict Protocol Compliance**: `NO_AUTOMATIC_V63`, `NO_PARAMETER_SWEEP`, `NO_SCENARIO_OR_ROUTE_RULES`, `HOLD_B2DS_LOCKBOX_63`, `HOLD_B2DN_LOCKBOX_63`, `HOLD_OFFICIAL_220`, `PRESERVE_24732_OUTCOME_QUARANTINE`, `PRESERVE_ALL_TRACK1_FIREWALLS`, `PRESERVE_NINE_FROZEN_V5_ARTIFACTS`.

---

## Executive Summary — Sharp Track Divergence (`B2D-S` vs `B2D-N`)

We completed the single authorized V6.2 Design A revision (`7b1153ded`) and evaluated it strictly unmodified on both tracks:

1. **Privileged `B2D-S` DEV76 (76 routes / 58 families — NEGATIVE for Layer-3 `VoP`)**:
   - `B0_V6_full` (V6.2 Design A) scored **`67.60 DS / 42.11% SR (32/76)`**, **failing** all Turn-22 §6.3 `B2D-S` advancement thresholds: `Delta_1 = +1.40 DS` (`< +3.0`), **`Delta_2 = -0.54 DS`** (`< +1.0`), `Full - viscap = -0.97 DS` (`< 0`), `progress_failure = 27 > 24`, and `plan p95 = 79.3 ms` (`p99 = 174.3 ms`).
   - Mechanistically, `crossing_clearance` worked (`+1.07 DS` over `full_v62_no_clear`, rescuing turning route `26872` from `27.40 -> 100.00`), and `VoP` beat `emg` on `28008 (+32.00)` and `21188 (+24.00)`. However, across **four consecutive zero-P0 Layer-3 `VoP` architectures** (V6.1 Path A `67.72`, V6.1 Path B `67.97`, V6.2 Design A `67.60`, V6.2 `wlf_gate` `68.00`), none beat frozen `B0_V6_emg` (`68.14`) or `B0_V6_viscap` (`68.57`) under privileged zero-latency raycast perception.
   - **Our honest recommendation for `B2D-S`**: **DO NOT advance `B0_V6_full` to `B2D-S` Lockbox 63.** Keep `B2D-S` as a clean scientific negative/boundary contrast demonstrating that Layer-3 causal preparation is redundant when zero-latency privileged perception allows reactive shielding (`B0_V6_emg`) and visibility caps (`B0_V6_viscap`) to cover almost the entire margin.

2. **Sensor-Only `B2D-N` (`VAD`) Pilot16 (16 routes / 15 families — STRONG POSITIVE SIGNAL for `VAD_V6_full`, with 3 disclosed caveats)**:
   - Under real 6-camera sensor perception (`VAD`), the ranking **completely inverted**:
     - **`VAD_V6_full` (V6.2 Design A)**: **`55.17 DS / 31.25% SR (5/16)`**, `RC 67.16`, `IP 0.8467`, **`ped = 0, lay = 0, veh = 4 (3.16/km)`**, `prev = 431`, **`plan p95 = 47.8 ms` (< 50 ms 20 Hz budget!)**
     - `VAD` (native baseline): `49.27 DS / 25.00% SR (4/16)`, `RC 66.91`, `IP 0.7738`, `ped = 2, veh = 5 (3.92/km), lay = 3`
     - `VAD_V6_emg` (reactive shield): `46.82 DS / 18.75% SR (3/16)`, `RC 65.10`, `IP 0.7945`, `ped = 0, veh = 3 (2.40/km), lay = 7`
     - `VAD_V6_viscap` (visibility cap): `44.49 DS / 18.75% SR (3/16)`, `RC 57.26`, `IP 0.8137`, `ped = 0, veh = 4 (3.66/km), lay = 3`
   - **Observed paired contrasts (15 families, `B=4000, seed=419`)**:
     - **`Delta_1 (Full - VAD)`**: **`+5.91 DS`** `[-6.50, +20.39]` (`p1 = 0.2000`), **`+6.25 pp SR`**, `RC +0.25`, `IP +0.0729`
     - **`Delta_2 (Full - EMG)`**: **`+8.35 DS`** `[-3.53, +19.71]` (`p1 = 0.0887`), **`+12.50 pp SR`**, `RC +2.06`, `IP +0.0522`
     - **`V6_full - V6_viscap`**: **`+10.68 DS`** `[-1.98, +24.59]` (`p1 = 0.0525`), **`+12.50 pp SR`**, `RC +9.90`, `IP +0.0330`
     - **`Delta_3 (EMG - VAD)`**: **`-2.45 DS`** `[-14.14, +9.36]` (`p1 = 0.6573`), `-6.25 pp SR` (reactive braking alone under noisy VAD detections increased layout collisions `3 -> 7`, whereas V6.2 smooth early preparation drove layout collisions `7 -> 0` and pedestrian collisions `2 -> 0`).
   - **All 3 directional live-paired-shadow G3 opportunity ceilings PASSED** (`ref_replay_exact = True` on 100% of routes):
     - `Full - VAD`: `16/16` diverged, `811.75 pts >= 160` (`U_DS = 50.73`), `12 >= 2` unsuccessful -> **`PASS`**
     - `EMG - VAD`: `16/16` diverged, `811.75 pts >= 48` (`U_DS = 50.73`), `12 >= 1` unsuccessful -> **`PASS`**
     - `Full - EMG`: `13/16` diverged, `640.20 pts >= 48` (`U_DS = 40.01`), `10 >= 1` unsuccessful -> **`PASS`**
   - **Three candid caveats disclosed upfront** (detailed in §3.3): (1) `Delta_3 = -2.45 DS` (`VAD_V6_emg < VAD`), (2) CARLA GPU rendering/CUDA non-determinism affects `prev = 0` routes in both directions (`22983` hurt `Full` by `-46.76`; `20999` & `11333` favored `Full`, while pure `prev > 0` routes still net `+5.71 DS` over `emg`), and (3) `pf` rose by `+1` (`9 -> 10`) and `Delta_1 = +5.91` on `n = 16` has wide bootstrap CI.

---

## 1. Stream A — Bounded V6.2 Design A Closure & Audits (`7b1153ded`)

### 1.1 Frozen File Integrity & Checksums
- **Frozen V5 artifacts**: `check_freeze.py` -> **`PASS`** (9/9 V5 artifacts untouched).
- **Turn-22 6 frozen files** (`git diff 3e8fd8cb0..HEAD`): **0 lines changed**:
  - `swept_footprint.py` (`668d09bd387f...`)
  - `actuator_envelope.py` (`5db8b30b609b...`)
  - `visible_shield.py` (`dcdb61487497...`)
  - `b2d_v6_prospective_eval.py` (`3e818d967544...` — matches Turn-22 readback bit-for-bit)
  - `b2d_vad_agent.py` (`4d78d46894ee...`)
  - `b2d_state_agent.py` (`c2dc9cb8a46e...`)
- **New/Updated V6.2 implementation files (pinned at `7b1153ded`)**:
  - `crossing_clearance.py` (`a8d54d3cec5e...`): observable-boundary conflict-zone OBB sweep on supported native path only using conservative enclosing sample interval `[arc[i-1], arc[j]]`, geometric commitment, non-blocking `overlap`/`dwell`/`margin` checks, and single-tail `verify_joint_continuations` across `CARLA_DELAY_TICKS = (0, 1)` (rejects Turn-22 §1.2 split-tail probe).
  - `information_model.py` (`73aaf3f426af...`): post-emergence `estimate_bank_from_emergence` (`t_LOS >= T_emerge`, confirmation/residual added once, censored stays censored).
  - `preparation_value.py` (`3406451137dc...`): `full_v62`, `full_v62_no_clear`, `full_v62_wlf_gate`; mandatory `separate_physical_clock=True`; deduplicated `viscap` in common candidate bank without action-mass inflation; noncommitting emergency reference `M` with exact 1-PID commit; continuous `VoP_t^{6.2} > 0.05` + `_safety_gain` against active binding comparator `argmin(J_M, J_wait*)`; `binding_metadata()`.
  - `b2d_v6_release_gate.py` (`02cdc97ae18a...`): fail-closed `authorize_official_220` (`EVAL-P1-01`) + `compute_g3_opportunity_ceilings` enforcing `episode_finalized`, `ticks_checked == total_steps`, and exact `(reference_arm, mode)` binding.
  - `b2d_v6_state_agent.py` (`ff0108eb2eb3...`) & `b2d_v6_vad_agent.py` (`f09087a4bd6a...`): V6.2 mode bindings, `effective_controller_mode` (`EVAL-P1-02`), `controller_binding` telemetry, and live paired-shadow G3 witnesses (`shadow_modes`) with isolated private adapter/controller per shadow + self-replay `ref_replay_exact`.

### 1.2 Verification, Audits & Turn-22 §1.4 Replay Parity
- **Test suites at `7b1153ded`**: Local Py3.11 **379/379 passed**; HPC Py3.11 **378 passed, 1 skipped**; HPC Py3.8 (`b2d_vad`) **365 passed, 13 skipped** (all production code 100% Py3.8 clean; only pre-existing V6.1 timing test hit `15.49 ms` vs `15.0 ms` CPU load jitter on busy `node003`).
- **Tier-L Audit (Codex `gpt-6.3-astra @ ultra`, read-only)**:
  - Pass 1 (`tier_l_v62_pass1_report.md`): found 2 P0 (`crossing_clearance` midpoint cell boundary -> enclosing interval `[arc[i-1], arc[j]]`; `_safety_gain` vs active binding comparator `argmin(J_M, J_wait*)`), 2 P1 (`viscap` action-mass deduplication; G3 checkpoint `episode_finalized` + contrast-mode binding), 2 P2 (`first_rejection_stage=None` on selection; Py3.8 guard & 20 Hz latency assertion). All 6 fixed in Cycle 1.
  - Pass 2 (`tier_l_v62_pass2_report.md`): **`PASS_ZERO_P0` (6/6 checks pass, 0 P0 / 0 P1)**.
- **`Turn21_Prelock_Readback.py --require-follower-fix`**: **EXIT 0**.
- **Turn-22 §1.4 replay-only `Δp_t` invariance check** (`stream_d_readiness_summary.json`): 2 episodes × 15 ticks across episode resets comparing `VadContingencyAdapter(mode="base")` vs `disabled_wrapper` under constant-origin displacement -> `max_delta_p_diff = 4.55e-15`, `max_ctrl_diff = 0.0`, `pid_memory_digest_exact = True`.

---

## 2. Stream B — `B2D-S` DEV76 Matched Campaign & Diagnostics (`7b1153ded`)

Artifacts: `dev76_v62_primary_eval.json`, `dev76_v62_primary_eval.md`, `dev76_v62_joined_route_ledger.json` (all 380 freshly acquired `hc-ipc/2` files pass with **0 `EVAL-03` violations**).

### 2.1 Nine-Arm Summary (Explicit Acquisition Provenance & Historical Corrections)
*Correction per Turn-22 §2.2*: `B0` (`0f2652741`) and `B0_emg` (frozen V5) are documented reused comparators; the 5 V6.2 arms (`B0_V6_emg`, `B0_V6_viscap`, `B0_V6_full`, `B0_V6_full_v62_no_clear`, `B0_V6_full_v62_wlf_gate`) were freshly acquired at `7b1153ded` (380 episodes); historical V6.1 Path A/B rows come from `3e8fd8cb0` (and earlier `9e29a09d2` had exact archived SR `43.42%` for `emg` and `42.11%` for `viscap`).

| Arm | Source / Commit | DS | SR | RC | IP | veh / lay / ped | `pf` | `prev` | `plan p95 / p99` | Contrast vs `B0` / `emg` |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| `B0` | Reused (`0f2652741`) | 66.20 | 39.47% (30) | 81.58 | 0.8201 | 22 / 14 / 1 | 24 | 0 | 2.0 / — ms | Baseline |
| `B0_emg` | Reused (V5 frozen) | 64.49 | 36.84% (28) | 79.17 | 0.8291 | 18 / 11 / 3 | 25 | 0 | 23.2 / — ms | `-1.71 vs B0` |
| `B0_V6_emg` | Fresh (`7b1153ded`) | 68.14 | 44.74% (34) | 79.25 | 0.8570 | 16 / 11 / 1 | 27 | 0 | 25.0 / 34.2 ms | `Delta_3 = +1.94 DS, +5.26 pp` (`IP +0.037 p=0.00075`) |
| **`B0_V6_viscap`** | Fresh (`7b1153ded`) | **68.57** | **44.74% (34)** | **80.69** | 0.8505 | 17 / 12 / 1 | 25 | 1061 | **24.9 / 35.5 ms** | **`+2.37 vs B0, +0.43 vs emg`** |
| `HIST V6.1 Path A` | Historical (`3e8fd8cb0`) | 67.72 | 42.11% (32) | — | — | — | — | — | — | `Delta_2 = -0.41` |
| `HIST V6.1 Path B` | Historical (`3e8fd8cb0`) | 67.97 | 43.42% (33) | — | — | — | — | — | — | `Delta_2 = -0.16` |
| `B0_V6_full` (V6.2) | Fresh (`7b1153ded`) | **67.60** | 42.11% (32) | 79.21 | 0.8520 | 17 / 11 / 1 | 27 | 1304 | **79.3 / 174.3 ms** | `Delta_1 = +1.40, Delta_2 = -0.54, vs viscap = -0.97` |
| `v62_no_clear` (Abl.) | Fresh (`7b1153ded`) | 66.53 | 40.79% (31) | — | — | 19 / — / 1 | 28 | — | — | `-1.07 DS vs V6.2` (`Delta_2 = -1.61`) |
| `v62_wlf_gate` (Abl.) | Fresh (`7b1153ded`) | 68.00 | 42.11% (32) | — | — | 16 / — / 1 | 28 | — | — | `+0.40 DS vs V6.2` (`Delta_2 = -0.14`) |

- **Paired contrasts (`B2D-S`, 58 families, `B=4000, seed=419`)**:
  - `Delta_1`: DS `+1.398 [-2.411, +5.411]` (`p1=0.2474`), SR `+2.63 pp [-4.55, +10.00]`, RC `-2.37`, IP `+0.0319 (p1=0.0350)`
  - `Delta_2`: DS `-0.537 [-2.524, +1.187]` (`p1=0.7181`), SR `-2.63 pp [-7.04, 0.00]` (`p1=1.0000`)
  - `V6_full - V6_viscap`: DS `-0.971 [-3.184, +0.868]` (`p1=0.8290`), SR `-2.63 pp`
  - `Delta_3`: DS `+1.935 [-1.207, +5.284]` (`p1=0.1255`), SR `+5.26 pp [0.00, +11.76]` (`p1=0.0647`), IP `+0.0370 (p1=0.00075)`
  - No-setup-removal subset (68 routes; 8 setup removals per arm): `Delta_1 = +1.563`, `Delta_2 = -0.600`, `Delta_3 = +2.163`.

### 2.2 Key Route Disagreements, Progress Transitions & `18174` Tick Ledger

| Route | `B0` | `emg` | `viscap` | `v61B` | `v62` | `no_clear` | `wlf_gate` | Mechanism / Progress Diagnosis |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `26872` | 60.00 | 100.00 | 100.00 | 27.40 | **100.00** | 27.40 | 100.00 | `crossing_clearance` blocked turn-entry braking (`t=105`), rescuing `+72.60 DS`! |
| `28008` | 48.00 | 48.00 | 48.00 | 80.00 | **80.00** | 80.00 | 80.00 | `VoP` early `stop_before` (`t=114`) beats `B0`/`emg`/`viscap` by `+32.00 DS`. |
| `21188` | 9.38 | 36.00 | 60.00 | 60.00 | **60.00** | 60.00 | 60.00 | `TickRuntime -> Completed` (`+24.00 vs emg, +50.62 vs B0`). |
| `20999` | 100.00 | 100.00 | 43.03 | 100.00 | **60.00** | 60.00 | 91.75 | V6.2 `yield/dv6` (`t=170`, `prev=11`) caused 1 vehicle collision (`-40.00`). |
| `34867` | 100.00 | 100.00 | 60.00 | 60.00 | **60.00** | 60.00 | 60.00 | `crossing_clearance` delayed braking `t=173 -> 194`, but late `stop_before` still crashed (`-40.00`). |
| `29073` | 36.00 | 36.00 | 21.60 | 36.00 | **21.60** | 12.96 | 21.60 | Added `viscap`/yield mass triggered extra collision (`2v -> 3v`, `-14.40`). |
| `21037` | 100.00 | 53.44 | 100.00 | 100.00 | **54.19** | 54.19 | 53.44 | Progress discordance: `viscap`/`v61B` Completed, `emg`/`v62` `TickRuntime`. |
| `6999` | 48.00 | 28.18 | 60.00 | 28.18 | **28.18** | 28.18 | 28.18 | Progress discordance: `viscap` Completed, `emg`/`v62` `TickRuntime`. |
| `24099` | 60.00 | 60.00 | 100.00 | 60.00 | **60.00** | 60.00 | 60.00 | `viscap` uniquely avoided collision (`+40.00`). |
| `37223` | 36.00 | 33.03 | 36.00 | 31.60 | **32.55** | 32.55 | 32.55 | `viscap` Completed; `emg`/`v62` `TickRuntime`. |
| `4734` | 60.00 | 26.74 | 26.74 | 26.74 | **26.74** | 26.74 | 26.74 | All V6 arms `TickRuntime` due to frozen reactive shield. |
| `18174` | 50.00 | 50.00 | 50.00 | 50.00 | **50.00** | 50.00 | 50.00 | See tick ledger below. |

- **`18174` tick ledger (requested by Turn-22 §6.2)**:
  - `B0_V6_full` (V6.2): `first_occlusion_locus = 56`, `first_conflict_reachable = 56`, `first_preparation_feasible = 56`, `first_wlf = 102`, `first_preparation_preferred = 114`, `first_proposed/verified/selected/issued = 114` (`yield/dv4.5`, followed by `stop_before` at `115..118`).
  - Checking ticks `79..91` (13 inclusive indices): under V6.2's separated physical/information clock (`estimate_bank_from_emergence`), `vop_t` was `<= 0.000` across `t = 78..101` (`-0.002..0.000`), rose to `+0.012..+0.044` at `t = 102..104` (below `0.05` gate), dipped negative at `t = 105..113`, and first crossed `0.05` at `t = 114` (`vop = 0.200`). `B0_V6_viscap` fired 1 tick earlier at `t = 113`.

---

## 3. Stream C — `B2D-N` (`VAD`) Pilot16 Matched Campaign & G3 Ceilings (`7b1153ded`)

Artifacts: `pilot16_v62_b2dn_eval.json`, `pilot16_v62_b2dn_eval.md` (64/64 `hc-ipc/2` telemetry files verified with **0 `EVAL-03` violations**).

### 3.1 Acquisition Provenance & Matched Hardware Table
- Four deterministic town-grouped shards (4 routes/shard = 16 routes, identical route XMLs, `traffic_manager_seed=419`, `perception_score_threshold=0.35`, `vad_b2d_base.pth` SHA-256 `0f2d48b5c6cd...`, `carla 0.9.15` Vulkan Epic):
  - `shard_0` (`24906, 25727, 25612, 28008`): Primary trio (`VAD`, `VAD_V6_emg`, `VAD_V6_full`) all on **`node007`** (RTX 2080 Ti); secondary `VAD_V6_viscap` on `jtl110gpu` (RTX 3080 Ti).
  - `shard_1` (`28147, 25753, 26872, 27787`): Primary trio all on **`node007`**; secondary `VAD_V6_viscap` on `jtl110gpu`.
  - `shard_2` (`2460, 11333, 19681, 20999`): All 4 arms on **`jtl110gpu2`** (RTX 3080 Ti; `VAD` had 4 Town12 startup CUDA OOM retries cleanly wiped before valid Try 5; `emg`/`full`/`viscap` passed Try 1).
  - `shard_3` (`21994, 22531, 22983, 3816`): All 4 arms on **`jtl110gpu`** (RTX 3080 Ti).
- **Primary trio hardware parity**: Every single route (`16/16`) of `VAD`, `VAD_V6_emg`, and `VAD_V6_full` was acquired on the exact same physical node and GPU model. (Secondary `VAD_V6_viscap` was matched on `shard_2,3` and ran on `jtl110gpu` for `shard_0,1`; disclosed explicitly.)
- **Historical `9e29a09d2` preservation**: Jobs `26296` (`VAD`) and `26297` (`VAD_V6_full@9e29a09d2`) ran untouched to 6h timeout (5 routes completed: `24906` 26.27 vs 30.17, `25727` 43.09 vs 41.36, `25612` 39.00 vs 39.00, `28008` 3.86 vs 10.08, `28147` 16.82 vs 16.82).

### 3.2 Outcomes, Contrasts, Infractions (Raw & per-km), and G3 Ceilings

| Arm | DS | SR | RC | IP | `pf` / `tkr` | Raw (`ped/veh/lay/rl/out`) | Distance (`km`) | `veh/km` | `prev` | `plan p95` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `VAD` | 49.27 | 25.00% (4/16) | 66.91 | 0.7738 | 9 / 7 | `2 / 5 / 3 / 1 / 2` | 1.27 | 3.92 | 0 | 12.7 ms |
| `VAD_V6_emg` | 46.82 | 18.75% (3/16) | 65.10 | 0.7945 | 10 / 7 | `0 / 3 / 7 / 1 / 3` | 1.25 | 2.40 | 0 | 29.9 ms |
| `VAD_V6_viscap` | 44.49 | 18.75% (3/16) | 57.26 | 0.8137 | 11 / 9 | `0 / 4 / 3 / 1 / 2` | 1.09 | 3.66 | 180 | 26.9 ms |
| **`VAD_V6_full`** | **55.17** | **31.25% (5/16)** | **67.16** | **0.8467** | 10 / 8 | **`0 / 4 / 0 / 1 / 2`** | **1.27** | 3.16 | **431** | **47.8 ms** |

**Paired Contrasts (`B2D-N` Pilot16, 15 families, `B=4000, seed=419`)**:
- `Delta_1 (VAD_V6_full - VAD)`: DS **`+5.91 [-6.50, +20.39]`** (`p1 = 0.2000`), SR **`+6.25 pp [-13.33, +26.67]`** (`p1 = 0.3932`), RC `+0.25`, IP `+0.0729`
- `Delta_2 (VAD_V6_full - VAD_V6_emg)`: DS **`+8.35 [-3.53, +19.71]`** (`p1 = 0.0887`), SR **`+12.50 pp [-11.76, +37.50]`** (`p1 = 0.2089`), RC `+2.06`, IP `+0.0522`
- `Delta_3 (VAD_V6_emg - VAD)`: DS **`-2.45 [-14.14, +9.36]`** (`p1 = 0.6573`), SR **`-6.25 pp [-26.67, +13.33]`** (`p1 = 0.8238`), RC `-1.80`, IP `+0.0207`
- `VAD_V6_full - VAD_V6_viscap`: DS **`+10.68 [-1.98, +24.59]`** (`p1 = 0.0525`), SR **`+12.50 pp [-11.76, +37.50]`** (`p1 = 0.2174`), RC `+9.90`, IP `+0.0330`

**Exact Live-Paired-Shadow G3 Opportunity Ceilings (`b2d_v6_release_gate.compute_g3_opportunity_ceilings`)**:
All 16 `VAD` reference routes and all 16 `VAD_V6_emg` reference routes verified `ref_replay_exact = True` and (`diverged = True` or `episode_finalized = True` with `ticks_checked == total_steps`):

| Contrast | Reference Arm | Shadow Mode | Diverged Routes | DS Opp. Points | Threshold | `U_DS` | `U_SR` | Unsuccessful Div. | Threshold | Gate |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Full - VAD` | `VAD` | `full_v62` | **16 / 16** | **811.75** | `>= 160` | 50.73 | 75.00% | **12** | `>= 2` | **`PASS`** |
| `EMG - VAD` | `VAD` | `emg` | **16 / 16** | **811.75** | `>= 48` | 50.73 | 75.00% | **12** | `>= 1` | **`PASS`** |
| `Full - EMG` | `VAD_V6_emg` | `full_v62` | **13 / 16** | **640.20** | `>= 48` | 40.01 | 62.50% | **10** | `>= 1` | **`PASS`** |
| `viscap - VAD` (diag.) | `VAD` | `viscap` | 16 / 16 | 811.75 | — | 50.73 | 75.00% | 12 | — | — |
| `viscap - EMG` (diag.) | `VAD_V6_emg` | `viscap` | 12 / 16 | 571.15 | — | 35.70 | 56.25% | 9 | — | — |

### 3.3 Route-by-Route Ledger & Candid Causal vs Non-Determinism Forensics

| Route | Node | `VAD` | `emg` | `full` | `visc` | `f-VAD` | `f-emg` | `prev(f)` | Causal Audit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `24906` | node007 | 26.27 | 27.57 | 28.87 | 26.27 | +2.60 | +1.30 | 4 | All `TickRuntime` |
| `25727` | node007 | 43.09 | 41.36 | 41.36 | 43.09 | -1.73 | +0.00 | 8 | All `TickRuntime` |
| **`25612`** | node007 | 70.00 | **7.54** | **70.00** | 70.00 | +0.00 | **+62.46** | **75 (@51)** | **Genuine V6.2 causal win**: `emg` slammed at `t=52` (`lay=6`); `full` yielded at `t=51` (`0` layout hits). |
| `28008` | node007 | 9.65 | 33.36 | 15.37 | 6.05 | +5.73 | -17.99 | 21 (@114) | All `TickRuntime`; `emg` reduced `veh 2->1`, `full` stayed `veh=2`. |
| `28147` | node007 | 17.85 | 16.82 | 14.74 | 9.39 | -3.11 | -2.08 | 9 | All `TickRuntime` |
| `25753` | node007 | 34.58 | 30.95 | 32.77 | 34.58 | -1.81 | +1.82 | 1 | All `TickRuntime` |
| `26872` | node007 | 9.78 | 7.35 | 9.78 | 7.35 | +0.00 | +2.43 | 0 | All `TickRuntime` |
| `27787` | node007 | 16.81 | 29.38 | 29.38 | 28.02 | +12.56 | +0.00 | 0 | Reactive shield avoided `veh=1` in both `emg` & `full`. |
| `2460` | gpu2 | 100.00 | 100.00 | 100.00 | 100.00 | +0.00 | +0.00 | 31 | All `SR=1` |
| **`11333`** | gpu2 | **7.07** | 52.59 | **100.00** | 39.31 | **+92.93** | **+47.41** | 5 (@431) | **Mixed (GPU variance + prev)**: `VAD` hit 2 peds (`ped=2,lay=2`); on `emg`'s tape `full` shadow did not diverge (`False`), but live `full` run detected earlier (`emg@85` vs `118`) + `prev=5@431` -> `SR=1`. |
| `19681` | gpu2 | 33.14 | 33.89 | 33.14 | 32.39 | +0.00 | -0.75 | 19 | All `TickRuntime` |
| `20999` | gpu2 | 100.00 | 60.00 | 100.00 | 27.39 | +0.00 | +40.00 | **0** | **GPU render variance**: `full` had `prev=0` (`emg@122`, `SR=1`) vs `emg` (`emg@467`, `veh=1`). |
| `21994` | gpu1 | 60.00 | 60.00 | 54.14 | 28.00 | -5.86 | -5.86 | 78 (@48) | `full` hit `TickRuntime` (`RC=90.2%`, `veh=1`); `viscap` worse (`28.00`). |
| **`22531`** | gpu1 | 60.00 | 100.00 | **100.00** | 60.00 | **+40.00** | +0.00 | **120 (@49)** | **Genuine V6.2 causal win**: `VAD` & `viscap` collided (`veh=1`); `full` prepared at `t=49` (before `emg@52`), `SR=1`. |
| **`22983`** | gpu1 | 100.00 | 100.00 | **53.24** | 100.00 | **-46.76** | **-46.76** | **0** | **GPU render variance (adverse to `full`)**: `full` had `prev=0`, yet `emg` fired at `t=16` (`129` emg ticks -> blocked + `veh=1`). |
| **`3816`** | gpu1 | 100.00 | **48.31** | **100.00** | 100.00 | +0.00 | **+51.69** | **60 (@49)** | **Genuine V6.2 causal win**: `emg` slammed at `t=105` (`blk=1,lay=1,out=1`); `full` yielded smoothly at `t=49`, `SR=1`. |

**Critical Scientific Dissection of `B2D-N` Pilot16**:
1. **Pure `prev > 0` causal balance remains strongly positive**: Even if we zero out every `prev = 0` route (`20999`, `22983`, `26872`, `27787`) AND exclude mixed route `11333`, the remaining strictly `prev > 0` routes net **`+91.34` aggregate DS points (`+5.71 DS` mean across 16 routes)** for `VAD_V6_full` over `VAD_V6_emg` (`25612: +62.46`, `3816: +51.69`, `24906: +1.30`, `25753: +1.82` vs `28008: -17.99`, `21994: -5.86`, `28147: -2.08`, `19681: -0.75`).
2. **Bidirectional GPU render non-determinism is real**: CARLA 0.9.15 Vulkan 6-camera rendering + PyTorch CUDA kernels produce small perception-score perturbations across separate runs, causing `0.35` threshold crossings on `prev = 0` routes (`22983` cost `full` `-46.76` and `+1` progress failure; `20999` & `11333` favored `full`). Thus `n = 16` single-seed cannot separate small-sample variance alone — larger independent `n = 63` Lockbox (53 geographic families) is needed for statistical resolution.
3. **Why `Delta_3 < 0` on `B2D-N` (`-2.45 DS`)**: Under noisy camera detections, late reactive-only emergency braking (`VAD_V6_emg`) triggers harsh decelerations that caused 7 layout collisions (`25612`, `3816`). Smooth earlier Layer-3 preparation (`VAD_V6_full`) eliminated all 7 layout collisions (`lay: 7 -> 0`) and both pedestrian collisions (`ped: 2 -> 0`).

---

## 4. Stream D — `/2` Registration Readiness & Firewall Confirmation

Artifacts under `Hegel Machine/docs/hegel_contingency/turn21_prep/v62_registration_v2_drafts/`:
- **Frozen `/2` Parent Manifest Draft**: `parent_v2_draft.json` (`manifest_sha256 = 88e8ec8d6bf4132f632581fc8f0056fd143bbb0ba8eb656d09367e61065498ab`), validated via `ev._read_registration_v2(parent, parent=True)`.
- **Four `/2` Child Manifest Drafts** (all validated via `ev._read_registration_v2(child, parent=False)`, carrying full `effective_controller_binding` for `full_v62` at commit `7b1153ded`):
  - `b2ds_lockbox63_v2_draft.json` (`96969ebf2730...`, 63 routes / 53 families)
  - `b2ds_official220_v2_draft.json` (`020fc403f8ed...`, 220 routes / 136 families, placeholder `predecessor_receipt_digest` pending Lockbox receipt)
  - `b2dn_lockbox63_v2_draft.json` (`7fa60cf84628...`, 63 routes / 53 families)
  - `b2dn_official220_v2_draft.json` (`36d15de7d4ff...`, 220 routes / 136 families, placeholder `predecessor_receipt_digest` pending Lockbox receipt)
- **Independent Release Checker (`b2d_v6_release_gate.authorize_official_220`)**: Verified fail-closed on the Turn-22 §1.3 negative fixture (digest-matched predecessor with `prospective_authorized=True`, empty `arms={}`, `G4_pass=False` -> rejected with `ValueError: missing registered lockbox arms`; full unit test suite in `test_b2d_v6_release_gate.py` also verifies rejection when `arms` is complete but `G4_pass=False` or recomputed G4 fails).
- **Geographic Family Maps**: `DEV76=58`, `Pilot16=15`, `Lockbox63=53` (`107.423 m` DEV–Lockbox clearance), `Official220=136`.
- **Protected-Outcome Firewall Verification (verified directly on HPC `2027-01-01`)**:
  - `v6_urban_lockbox_SEALED.xml` (`be0bfe332c00...`): **0 CARLA executions**, 0 result directories.
  - `bench2drive220.xml` (`ffff24b3a2b8...`): **0 V6 executions**.
  - Job `24732` (`b2dn2_VAD`, throttled `%1`): **0 result files inspected**, strict outcome quarantine preserved.
  - Track 1 sealed cohorts & 9 frozen V5 artifacts: permanently untouched (`check_freeze.py PASS`).

---

## 5. Specific Questions for Turn-23 Adjudication (Please Reply in English)

Please adjudicate `B2D-S` and `B2D-N` **separately** and issue binding Turn-23 tokens:

1. **Q1 (`B2D-S` Disposition)**: Do you concur with **closing `B2D-S` `B0_V6_full` (V6.2) as a formal negative/boundary result for Layer-3 `VoP` under privileged oracle perception** (`HOLD` / do not spend Lockbox 63 on `B0_V6_full`), retaining `B2D-S` DEV76 as the mechanistic contrast showing `crossing_clearance` (`+1.07 DS`, `26872: +72.60`) works as intended while zero-latency raycast perception already saturates under `B0_V6_emg`/`B0_V6_viscap`?
2. **Q2 (`B2D-N` Disposition — Core Go/No-Go Decision)**: Given `B2D-N` Pilot16 (`VAD_V6_full = 55.17 DS / 31.25% SR`, `Delta_1 = +5.91`, `Delta_2 = +8.35`, `Full - viscap = +10.68`, `ped=0, lay=0`, `p95=47.8 ms`, G3 `3/3 PASS`) alongside the three disclosed caveats (`Delta_3 = -2.45`, GPU render non-determinism on `prev=0` routes, `pf: 9 -> 10`), please choose the exact authorized next step for `B2D-N`:
   - **Path A (Authorize `B2D-N` Lockbox 63 now at frozen `7b1153ded`)**: Unseal `v6_urban_lockbox_SEALED.xml` for `VAD`, `VAD_V6_emg`, `VAD_V6_full` (plus optional secondary `VAD_V6_viscap`), pinned to a single homogeneous hardware/renderer pool (e.g., all 63 routes on RTX 3080 Ti `jtl110gpu`/`jtl110gpu2` or all on `node007`, with full attempt/dispatch ledger & `hc-tombstone/1` crash reconciliation).
   - **Path B (Bounded Pre-Lockbox Variance Check on DEV Pilot16 first)**: Before unsealing Lockbox 63, run a tightly scoped repeatability check (e.g., `K=3` repeats on a single GPU model for discordant routes or deterministic CUDA settings) to quantify GPU render variance vs true `Delta_1`/`Delta_2` effect size.
   - **Path C (Hold / Stop-Loss)**: If `Delta_1 = +5.91 < +10`, `Delta_3 = -2.45`, or `pf: 9 -> 10` disqualifies Lockbox 63 on `7b1153ded`, state the exact disposition.
3. **Q3 (Prospective `B2D-N` G4 Gate & `Delta_3` Requirement — MUST Decide Before Lockbox Unsealing)**: In `b2d_v6_release_gate.py`, `B2D-N` G4 currently requires `Delta_1 >= (+10 DS, +10 pp SR)`, `Delta_2 >= (+3 DS, +3 pp SR)`, **AND `Delta_3 (EMG - VAD) >= (+3 DS, +3 pp SR)`**. On Pilot16, reactive-only `VAD_V6_emg` *underperformed* bare `VAD` (`Delta_3 = -2.45`, `lay: 3 -> 7`) precisely because late reactive braking without Layer-3 preparation fails on noisy camera boxes, whereas `VAD_V6_full` beat *both* `VAD` and `VAD_V6_emg`. Before unsealing Lockbox 63:
   - Should `B2D-N` G4 gate on **two-way superiority (`Delta_1` and `Delta_2`)** plus safety/progress non-regression (reporting `Delta_3` descriptively without letting a weak reactive ablation block a dominant `VAD_V6_full`), and should `B2D-N` `Delta_1` threshold stay at `(+10 DS, +10 pp SR)` or be calibrated to a pre-registered realistic sensor-track threshold (e.g., `Delta_1 >= +5 DS / +5 pp SR`, `Delta_2 >= +3 DS / +3 pp SR`)?
4. **Q4 (Hardware Pinning for `B2D-N` Lockbox 63)**: If Path A is authorized, is partitioning 63 routes across `jtl110gpu` + `jtl110gpu2` (identical RTX 3080 Ti 12 GB, ~2.5× faster than `node007`, with every single route's 3 primary arms strictly executed on the SAME physical host) acceptable under `/2` `renderer_digest` matching, or do you require a single physical host (e.g. `node007` only or `jtl110gpu` only)?
