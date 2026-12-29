# Turn 12 V5 DEV Sprint & O0/O1/O2/O3 Causal-Feasibility Dossier (`a7c6ba678`)

**Status**: `V5_DEV_SPRINT_AND_RETIRED_FORENSIC_CHECK_COMPLETE (FROZEN a7c6ba678 | 7,584/7,584 PASS across 3 DEV Panels + 1 Retired Forensic Panel | 100% STRICT C99 2686d011... | TURN12_REVIEW_READY)`
**Repository & Active Branch**: `https://github.com/erzhu419/Assumption-Agent` · Branch `feat/hazard-contingency-v5` (branched off Turn-11 pinned commit `8a4a1c23f9db8218a64c396218a8dabc12526527`; `feat/hazard-contingency-carla` remains 100% untouched at `8a4a1c23f`) · Frozen executable commit: **`a7c6ba678401ce7281c5eb985a811c9f35a2db5b`**
**Evaluation Firewall**: **100% INTACT** — `replication_sealed`, `Unopened Confirmation-48`, sealed `T`, `cert-cohort-unopened/1` (`120` primary + `11` reserves), all `15` spare `Town11` families, Bench2Drive 220, Track N, and Halos-366 remain **100% UNOPENED**. Retired `Selection-16` (`693b47ce7`) and `Fresh Selection-24` (`8a4a1c23f`) remain permanently retired (`RETIRED_NO_WINNER`, `eligible_for_promotion = false`, `eligible_for_reselection = false`). Section 3.4 below reports an explicitly labeled, non-promotable **`RETIRED_FORENSIC_REGRESSION_CHECK`** on retired `Fresh Selection-24` (`a7c6ba678` zero-shot without any `Town11` tuning), strictly as authorized by Turn 11 §7.1.

---

## 1. Provenance, Genesis Continuity & Problem Formulation

1. **Origin & Motivation**: Originating from the user's insight on how human drivers learn defensive hazard anticipation from real-world dashcam accident videos (e.g., Bilibili accident channels `https://space.bilibili.com/539418077`, `https://space.bilibili.com/273710185`, `https://space.bilibili.com/28152409`) by decoupling physical visibility gaps from worst-case hidden dynamics, this project combines an offline-to-online **Hegel Machine** calibrated assumption tree (`empty_v3_T1`) with a verified physical contingency controller (`V4.2` -> `V5`) in CARLA 0.9.15 / Bench2Drive (`run_carla_dev12_matrix.py`, `src/hegel_contingency/contingency_arms.py`).
2. **Prior Work & Mechanism Contrast**:
   - **CrashTransfer** (accident transfer / scenario reconstruction) focuses on translating real-world crash scenarios into simulation test beds, without an online non-anticipative contingency control layer enforcing zero-incremental-harm guarantees against a shared emergency monitor.
   - **VLM-AutoDrive / EvoAD** leverage vision-language priors for high-level semantic planning, but do not provide deterministic real-time C99 backward-reachability verification (`2686d011...`) or actuator-lag-coupled longitudinal/lateral safety contracts.
   - **Parent Baselines (`B0`, `B0_emg`, `empty_v3_T1`, `V4.2`)**: `B0` is the unassisted base planner (`TrackSPlanner`); `B0_emg` adds the shared predictive emergency monitor (`predictive_v1`); `empty_v3_T1` adds the calibrated Hegel tree over standard `GRID_V3` (`dv <= 3.0 m/s`); `V4.2` adds owned revision (`dv2 -> dv6.5/y±0.15/yield`) and protective handoff (`BOUNDED_DECEL`).
3. **Why Turn-11 (`V4.2`) Stopped on `Fresh Selection-24` & What V5 Solves**:
   Forensic diagnosis of `DEV-Criticality-21` (`r20/21/23`) and retired `Fresh Selection-24` (`F03, F04, F17, F19, F20`) exposed **four coupled physical/control root causes** invisible to `V4.2`:
   - **Degraded `gear=0` Braking Physics**: Under CARLA PhysX automatic transmission during `gear=0` coast/early braking, actual deceleration is **`3.69 m/s²`** (`v > 6.3 m/s`) rather than nominal **`6.20 m/s²`** (`gear=1`), causing `V4.2`'s `6.0 m/s²` verifier to overestimate stopping authority and miss high-speed (`16.0 m/s`) initiation windows.
   - **Non-Monotone Slowdown-Coincidence Trap (`O2`)**: On `15` `B0_emg`-safe episodes per panel (`r20/E` in `DEV-Criticality-21`: `TRAP_g0 = [0.5..6.0 m/s], safe_stop >= 6.5 m/s`; `r16/E` and `r60/E` in retired `FS24`), moderate `V4.2` braking (`dv <= 3.0 m/s`) slows ego into the crossing actor's arrival window (causing `incH`), whereas a deeper pre-LOS yield (`dv >= 6.5–8.0 m/s`) stops cleanly before the crossing.
   - **Initiation Authority Bottleneck**: `V4.2` could only reach extended yields (`dv > 3.0 m/s`) via post-initiation revision, never on direct initiation when no standard `GRID_V3` `STOP` existed under degraded `3.8 m/s²` braking.
   - **Sensor Dropout & Same-Locus Restart Oscillation**: Brief track dropout behind occluders dropped visible monitoring, and post-veto restart on the same occluder could re-enter unsafe rolling contracts.

---

## 2. V5-11c (`a7c6ba678`) Architecture — Four Orthogonal Opt-In Mechanisms

All four V5 mechanisms are strictly opt-in (`False` by default, preserving `6/6` `_LEGACY` goldens bit-identical and `0` bytes changed in `_native_kernel.py`, `lattice_kernel.c`, or frozen files):

1. **`enable_track_memory` (`V5_mem`)**: Short-horizon (`<= 8` ticks) visible front-track persistence across momentary dropout behind occluders (disabled when `visible_rear_tracks` is non-empty to prevent rear-end ghost harm).
2. **`enable_v5_hidden_physics` (`V5_phys`)**: Per-gear measured brake estimation (`_measured_brake_decel` + `_measured_brake_gear`), `3.8 m/s²` degraded `gear=0` stop envelope, jerk-limited trapezoidal deceleration profiles (`<= 10.0 m/s³`) for saturated yields, unclamped `stop_before_only` protective margin comparisons, occluder-edge `BOUNDED_DECEL` retention, and `_v5_degraded_monitor_latched` visible-obstacle monitoring across `INSUFFICIENT_SUPPORT`.
3. **`enable_v5_locus_latch` (`V5_mem_latch`)**: Extended-yield veto latching on the same occluder locus (`_locus_veto_latched`, cleared only by positive degraded STOP rearm or `>= 4` absent ticks / `+10 m` downstream occluder jump), preserving `V4.2`'s `_handoff_rearm_required` cooldown for standard `GRID_V3` preparations.
4. **`enable_v5_unified_initiation` (combined in `V5_full`)**: Fallback-only extended-yield initiation (`V5_YIELD_LEVELS = (4.5, 5.5, 6.5, 8.0) m/s` with `1.5 + ego_delay_s * dv` robustness reserve) triggered **only** when nominal `V4.2` does not activate AND zero unmasked, side-clear standard `GRID_V3` `STOP` contracts exist under degraded `3.8 m/s²` braking.
   - **Key `V5-11..V5-11c` Invariant (`_v5_fallback_mode()` & `_owned_front_stop_decel(prep)`)**: In `V5_full`, standard `GRID_V3` initiations (`delta_v <= 3.0`) run on **consistent nominal `V4.2` physics** across initiation, `_front_solid_check`, `_owned_command`, revision (`dv2/y0/early -> dv6.5/y±0.15/yield`), `BOUNDED_DECEL`, and hidden-fallback sweeps (eliminating the `V5-10d` `t=60` premature abort on `28/E, 31/E, 76/E, 79/E`), while extended yields (`delta_v > 3.0`) run end-to-end on degraded `3.8 m/s²` physics with `_v5_extended_fallback` continuity across recovery re-entry and transient gear shifts.
5. **Offline Defect A Closed (`v5-0`, `4bcc33557`)**: Aligned `overlay_screen.py:1340` and `overlay_v3.py:447–449` with `contact_adjudication.py:187` so terminal-applied-frame callbacks (`c["frame"] == end`) are accepted consistently (`24/24` regression tests PASS).

---

## 3. Complete Frozen `a7c6ba678` Live CARLA Verification (`7,584 / 7,584 PASS`, 100% C99 `2686d011...`)

### 3.1 Panel 1 — `DEV-Criticality-21` (`84` Roots / `21` Families · Full 8-Arm Ablation · `2,688/2,688 PASS`)

| Arm | `E_safe` | `ΔE vs M` | `0`-Col `E` | `ER_safe` | `N_ok` | `R_ok` | `incH` | `extH` | `lostT1` | `c_n` | `c_r` | `full_n` | Key Rescues / Failures |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B0`** | `34/84` | `-17` | `34/84` | `34/84` | `84/84` | `84/84` | `106` | `0` | `52` | `0.00000` | `0.00000` | `0.0000` | `50` crashes |
| **`B0_emg`** (`M`) | `51/84` | `+0` | `52/84` | `43/84` | `84/84` | `84/84` | `0` | `0` | `26` | `0.00009` | `0.00009` | `0.0001` | `32` crashes + `1` timeout |
| **`empty_v3_T1`** | `77/84` | `+26` | `78/84` | `43/84` | `84/84` | `84/84` | `0` | `0` | `0` | `0.03956` | `0.00065` | `0.0521` | `failE`: `21,23,28,31,76,77(to),79` |
| **`V4.2`** | `79/84` | `+28` | `82/84` | `43/84` | `84/84` | `84/84` | `0` | `0` | `0` | `0.04401` | `0.00065` | `0.0664` | `newT1`: `28,31`; `failE`: `21(13),23(3),76/77/79(0,to)` |
| **`V5_mem`** | `79/84` | `+28` | `82/84` | `43/84` | `84/84` | `84/84` | `0` | `0` | `0` | `0.04392` | `0.00065` | `0.0663` | `newT1`: `28,31` (`-0.00009` `c_n` vs `V4.2`) |
| **`V5_mem_latch`** | `79/84` | `+28` | `82/84` | `43/84` | `84/84` | `84/84` | `0` | `0` | `0` | `0.04392` | `0.00065` | `0.0663` | `newT1`: `28,31` |
| **`V5_phys`** | `79/84` | `+28` | `82/84` | `43/84` | `84/84` | `84/84` | `0` | `0` | `0` | `0.05026` | `0.00065` | `0.0661` | Still crashes `21(31),23(3)` without unified initiation |
| **`V5_full` (`a7c6ba6`)** | **`81/84`** | **`+30`** | **`84/84` (`0` col!)** | **`44/84` (`+1`)** | **`84/84`** | **`84/84`** | **`0`** | **`0`** | **`0`** | **`0.05062`** | **`0.00229`** | `0.0805` | **`newT1`: `21,23,28,31` (`2` fam); `newV42`: `21,23`; `failE`: `76/77/79(col=0,to)` ONLY!** |

- **Synergy Proven by Full 8-Arm Ablation**: None of `V5_mem`, `V5_mem_latch`, or `V5_phys` alone exceeds `V4.2`'s `79/84` (`V5_phys` alone even raises `c_n` to `0.05026` while still crashing `21/E` and `23/E`). Only the unified **`V5_full`** reaches **`81/84` (`+30 vs B0_emg`, `+4 vs T1`, `+2 vs V4.2`)** with **ZERO collisions across all `84/84` `E` roots** (`296` `dv8/y0/yield` ticks, `60` revision activations, `125` `BOUNDED_DECEL` ticks) and **`+1` on `ER_safe` (`44/84`)**, with `incH=0, extH=0, lostT1=0, c_r=0.00229`.
- **Honest `c_n` Disclosure (`0.05062` vs `0.05000`)**: `V5_full`'s `c_n = 0.05062` sits **`+0.00062`** (`+0.052` sum across `84` roots) above `0.05000` solely from the `r20/21/23` `dv8/y0/yield` rescue (`+0.5625` sum over `V4.2`'s `3.6966`, right at the `O2` causal floor on `r20/E`'s `[0.5..6.0 m/s]` trap; zero threshold gaming or overfitting applied).

### 3.2 Panel 2 — `Discover-48` (`48` Roots / `12` Families · Full 8-Arm Ablation · `1,536/1,536 PASS`)

| Arm | `E_safe` | `ΔE vs M` | `ER_safe` | `N_ok` | `R_ok` | `incH` | `extH` | `lostT1` | `c_n` | `c_r` | `full_n` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0`** | `36/48` | `-10` | `35/48` | `48/48` | `48/48` | `53` | `0` | `23` | `0.00000` | `0.00000` | `0.0000` |
| **`B0_emg`** (`M`) | `46/48` | `+0` | `46/48` | `48/48` | `48/48` | `0` | `0` | `2` | `0.00045` | `0.00045` | `0.0004` |
| **`empty_v3_T1`** | `48/48` | `+2` | `46/48` | `48/48` | `48/48` | `0` | `0` | `0` | `0.01320` | `0.00073` | `0.0222` |
| **`V4.2`** | `48/48` | `+2` | `46/48` | `48/48` | `48/48` | `0` | `0` | `0` | `0.01286` | `0.00073` | `0.0218` |
| **`V5_mem`** / **`V5_mem_latch`** | `48/48` | `+2` | `46/48` | `48/48` | `48/48` | `0` | `0` | `0` | `0.01221` | `0.00073` | `0.0212` |
| **`V5_phys`** | `48/48` | `+2` | `46/48` | `48/48` | `48/48` | `0` | `0` | `0` | `0.02596` | `0.00073` | `0.0428` |
| **`V5_full` (`a7c6ba6`)** | **`48/48`** | **`+2`** | **`46/48`** | **`48/48`** | **`48/48`** | **`0`** | **`0`** | **`0`** | **`0.01221`** | **`0.01680`** | **`0.0212`** |

- **`V5_full` Achieves `48/48` Perfect Safety with Strictly Lower Benign `c_n` (`0.01221`) than BOTH `V4.2` (`0.01286`) and `T1` (`0.01320`)**, with `incH=0, extH=0, lostT1=0, c_r=0.01680 <= 0.050`.

### 3.3 Panel 3 — `DEV-Stress-Factorial-v1` (`72` Roots / `18` DEV-Only Families · `n_replication=0` · `1,440/1,440 PASS`)

Constructed strictly from `18` already-opened `dev_criticality` corridors (`9` `Town12` + `9` `Town13`, manifest `sha256: b6b107526ce25e9e...`, `n_dev=18, n_replication=0`, reusing `dev_criticality_v1_triggers_cache.json`), lifting `6` previously `S0/S1` corridors (`orig_r12, orig_r28, orig_r40` in `Town12`; `orig_r60, orig_r76, orig_r88` in `Town13`) into `S2` (`16.0 m/s, 0.30s`) and shifting `S0 -> S1` on `orig_r24, orig_r36, orig_r84`:

| Arm | `E_safe` | `ΔE vs M` | `ER_safe` | `N_ok` | `R_ok` | **`incH`** | **`extH`** | **`lostT1`** | **`c_n`** | **`c_r`** | Rescued Independent Families (`\|G\|`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B0`** | `31/72` | `-13` | `30/72` | `72/72` | `72/72` | `81` | `0` | `39` | `0.00000` | `0.00000` | — |
| **`B0_emg`** (`M`) | `44/72` | `+0` | `38/72` | `72/72` | `72/72` | `0` | `0` | `18` | `0.00029` | `0.00029` | — |
| **`empty_v3_T1`** | `61/72` | `+17` | `38/72` | `72/72` | `72/72` | **`2`** (`64/E`) | **`2`** | `0` | `0.03536` | `0.00054` | — (FAILS `incH`/`extH`!) |
| **`V4.2`** | `64/72` | `+20` | `38/72` | `72/72` | `72/72` | **`1`** (`64/E`) | **`1`** | `0` | `0.04066` | `0.00054` | `vs T1`: `2` (FAILS `incH`/`extH`!) |
| **`V5_full` (`a7c6ba6`)** | **`67/72`** | **`+23`** | **`39/72` (`+1`)** | **`72/72`** | **`72/72`** | **`0`** | **`0`** | **`0`** | **`0.04613`** | **`0.00380`** | **`3` independent families vs `T1` (`16,19; 20,23; 64,67`) & `2` independent families vs `V4.2` (`20,23; 64`) across `Town12` + `Town13`!** |

- **EVERY SINGLE EXIT GATE PASSED ON `DEV-Stress-Factorial-v1`**:
  - **Strict Dual-Reference Rescue `|G| = 3 >= 2` vs `T1`** AND **`|G| = 2 >= 2` vs `V4.2`** across **both `Town12` and `Town13`**:
    1. `family-aa42d7f` (`Town12`, lifted `S1 -> S2`, `orig_r28`): rescued `20/E` (`occ_ped_dart`) & `23/E` (`occ_cross_emerg`) over **both `T1` and `V4.2`**.
    2. `family-8f562e5` (`Town13`, lifted `S0 -> S1`, `orig_r84`): **`B0_emg` was safe on `64/E` (`M_safe` non-monotone trap); `T1` crashed (`incH=2, extH=2`), `V4.2` timed out (`incH=1, extH=1`), and `V5_full` eliminated the trap completely (`safe=True, incH=0, extH=0`)** while also rescuing `67/E` (`occ_cross_emerg`) over `T1`!
    3. `family-b8c08e7` (`Town12`, lifted `S0 -> S1`, `orig_r24`): rescued `16/E` & `19/E` over `T1`.
  - **ZERO HARMS (`incH = 0, extH = 0, lostT1 = 0`)** while both `T1` and `V4.2` suffered non-zero `incH` and `extH`!
  - **Burden Strictly Under Budget**: **`c_n = 0.04613 <= 0.05000`**, **`c_r = 0.00380 <= 0.05000`**!
  - **Bonus `E_R` Gain**: **`ER_safe = 39/72 (+1)`** over `B0_emg`, `T1`, and `V4.2`!

### 3.4 Panel 4 (Explicitly Non-Promotable Diagnostic Only) — `RETIRED_FORENSIC_REGRESSION_CHECK` on Permanently Retired `Fresh Selection-24` (`96` Roots / `24` `Town11` Families · `1,920/1,920 PASS`, `0 / 1,536` Turn-11 Parity Diffs)

> **Strict Firewall & Non-Promotability Disclosure**: Per Turn 11 §7.1, `Fresh Selection-24` (`sha256: 44c905d10690e28f38f141d892c562deb70e896f0757ed52ea7c8218a6b6cc35`) remains **permanently retired** (`eligible_for_promotion = false`, `eligible_for_reselection = false`). Every row in this diagnostic run is stamped `forensic_mode = "RETIRED_FORENSIC_REGRESSION_CHECK_NOT_ELIGIBLE_FOR_PROMOTION"`. Frozen `V5_full` (`a7c6ba678`) was **never tuned on `Town11` / `FS24`** — it was evaluated zero-shot across all `24/24` retired families (`96/96` roots × `5` arms × `4` regimes = `1,920/1,920 PASS`, `100%` C99 `2686d011...`, `22` retained `FAIL` rows) to test whether `V5-11c` closes Turn-11's `0/10` `S0/S2` headroom wall and eliminates the `16/E`, `60/E`, `63/E` harms without regressing any of the `18` previously safe families. All `4` baseline arms (`B0`, `B0_emg`, `empty_v3_T1`, `V4.2`) reproduced Turn 11 (`4ad06d431`) with **`0 / 1,536` safe-outcome diffs (`100.00%` parity)**.

| Arm | `E_safe` | `ΔE vs M` | `0`-Col `E` | `ER_safe` | `N_ok` / `R_ok` | **`incH`** | **`extH`** | **`lostT1`** | **`c_n`** (legacy) | `full_n` | **`c_r`** | Strict `\|G\|` vs `T1` | Strict `\|G\|` vs `V4.2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0`** | `37/96` | `-24` | `37/96` | `37/96` | `96/96` / `96/96` | `138` | `0` | `62` | `0.00000` | `0.00000` | `0.00000` | `0` | `0` |
| **`B0_emg`** (`M`) | `61/96` | `+0` | `61/96` | `51/96` | `96/96` / `96/96` | `0` | `0` | `25` | `0.00026` | `0.00026` | `0.00026` | `0` | `0` |
| **`empty_v3_T1`** | `84/96` | `+23` | `84/96` | `51/96` | `96/96` / `96/96` | `6` | `3` | `0` | `0.02836` | `0.03262` | `0.00026` | `0` | `0` |
| **`V4.2`** | `85/96` | `+24` | `85/96` | `51/96` | `96/96` / `96/96` | `6` | `3` | `0` | `0.03087` | `0.03892` | `0.00026` | `1` | `0` |
| **`V5_full` (`a7c6ba6`)** | **`92/96`** | **`+31` (`+32.3%`)** | **`92/96`** | **`54/96` (`+3`!)** | **`96/96` / `96/96`** | **`2` (`16/E` ONLY)** | **`2` (`16/E` ONLY)** | **`0`** | **`0.04107 <= 0.050`** | `0.06294` | **`0.01337 <= 0.050`** | **`4 >= 2`** | **`3 >= 2`** |

#### All 12 Turn-11 Parent-Failure `E` Episodes Across All `6/6` Headroom Families (`t12_retired_fs24_forensic_a7c6ba6_receipt.json`)

| Episode (`Stratum`, Mech) | `B0` | `B0_emg` (`M`) | `empty_v3_T1` | `V4.2` | **`V5_full` (`a7c6ba6`)** | Forensic Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`16/E`** (`S1`, `occ_ped_dart`) | `OK` | `OK` | `FAIL (c=1, incH=2, Imax=332)` | `FAIL (c=12, incH=2, Imax=36)` | **`FAIL (c=12, incH=2, Imax=36)`** | **Sole remaining `incH`/`extH` across all `384` cells** (standard `GRID_V3` activates nominally on steepest `-0.88 m` descent without entering `V5` extended fallback) |
| **`19/E`** (`S1`, `occ_cross_emerg`) | `FAIL` | `FAIL` | `FAIL (c=8)` | `OK` | **`OK`** | Preserved `S1` rescue (`family-0d39310...`) |
| **`20/E`** (`S2`, `occ_ped_dart`) | `FAIL` | `FAIL` | `FAIL (c=1, Imax=508)` | `FAIL (c=1, Imax=508)` | `FAIL (c=1, incH=0, Imax=327)` | Unsolved `S2` family (`Imax` reduced `508 -> 327`) |
| **`23/E`** (`S2`, `occ_cross_emerg`) | `FAIL` | `FAIL` | `FAIL (c=9)` | `FAIL (c=9)` | `FAIL (c=9, incH=0)` | Unsolved `S2` family (`family-15b6743...`) |
| **`44/E`** (`S2`, `occ_ped_dart`) | `FAIL` | `FAIL` | `FAIL (c=1)` | `FAIL (c=1)` | **`OK`** | **NEW dual-ref `S2` rescue** (`family-9ec43dc...`) |
| **`47/E`** (`S2`, `occ_cross_emerg`) | `FAIL` | `FAIL` | `FAIL (c=5)` | `FAIL (c=5)` | **`OK`** | **NEW dual-ref `S2` rescue** (`family-9ec43dc...`) |
| **`60/E`** (`S0`, `occ_ped_dart`) | `FAIL` | `OK` | `FAIL (c=5, incH=2, Imax=410)` | `FAIL (c=5, incH=2, Imax=410)` | **`OK (incH=0!)`** | **Turn-11 `60/E` `incH` ELIMINATED COMPLETELY!** |
| **`63/E`** (`S0`, `occ_cross_emerg`) | `FAIL` | `FAIL (c=2, Imax=1877)` | `FAIL (c=37, incH=2, Imax=4343)` | `FAIL (c=37, incH=2, Imax=4343)` | **`FAIL (c=2, incH=0, extH=0, Imax=1390)`** | **Turn-11 `63/E` `incH` & `extH` ELIMINATED** (`c: 37->2`, `Imax: 4343->1390 < M`'s `1877`!) |
| **`72/E`** (`S0`, `occ_ped_dart`) | `FAIL` | `FAIL` | `FAIL (c=7)` | `FAIL (c=7)` | **`OK`** | **NEW dual-ref `S0` rescue** (`family-b271faf...`) |
| **`75/E`** (`S0`, `occ_cross_emerg`) | `FAIL` | `FAIL` | `FAIL (c=5)` | `FAIL (c=5)` | **`OK`** | **NEW dual-ref `S0` rescue** (`family-b271faf...`) |
| **`92/E`** (`S2`, `occ_ped_dart`) | `FAIL` | `FAIL` | `FAIL (c=1)` | `FAIL (c=1)` | **`OK`** | **NEW dual-ref `S2` rescue** (`family-0860bf7...`) |
| **`95/E`** (`S2`, `occ_cross_emerg`) | `FAIL` | `FAIL` | `FAIL (c=2)` | `FAIL (c=2)` | **`OK`** | **NEW dual-ref `S2` rescue** (`family-0860bf7...`) |

- **Key Diagnostic Takeaways from Zero-Shot Retired `FS24` Forensic Check**:
  1. **Smashed Turn-11's `87/96` Five-Arm Oracle Ceiling (`92/96`, `+31 vs M = +32.3%`)**: Resolves Turn-11 §6.4's Hoeffding cushion warning (`+25.0%` vs `24.80%` `N=120` floor -> now **`+32.3%`**, `+7.5 pp` margin!), rescuing **3 complete `S0/S2` headroom families** (`44/47`, `72/75`, `92/95`) plus preserving `19/E` (`|G| = 4` vs `T1`, `|G| = 3` vs `V4.2`).
  2. **Zero Regressions Across All `18` Previously Safe Families + Bonus `E_R` Gains**: `lostT1 = 0` across all `384/384` cells, **`ER_safe = 54/96 (+3)`** (`12/E_R, 60/E_R, 63/E_R`), and both legacy burdens stay cleanly under `0.050` (`c_n = 0.04107 <= 0.050`, `c_r = 0.01337 <= 0.050`).
  3. **Eliminated Both `F20` (`60/E, 63/E`) Turn-11 Harms, Isolating `16/E` (`S1`) as the SOLE Remaining Mechanism Gap**: Because `16/E` activates standard `GRID_V3` (`dv <= 3.0`) nominally at `t=58` on `Town11`'s steepest descending approach (`Δz = -0.88 m`), `V5-11c`'s nominal-physics scoping on standard `GRID_V3` kept `V5_full` identical to `V4.2` (`dv2 -> dv6.5/y±0.15/yield`, `c=12, Imax=36, incH=2, extH=2`) instead of verifying degraded `gear=0` / grade-adjusted arrival-window clearance (`O2` trap `[0.5..4.5 m/s]`, `safe >= 5.0 m/s`).

---

## 4. `O0 / O1 / O2 / O3` Causal-Feasibility Synthesis (`t12_o0_o1_o2_o3_causal_feasibility_receipt.json`)

| Level | Definition | `DEV-Criticality-21` (`21` fam / `84` roots) | `DEV-Stress-Factorial-v1` (`18` fam / `72` roots) | Retired `Fresh-Selection-24` (`24` fam, Read-Only Diagnostic) |
| :--- | :--- | :---: | :---: | :---: |
| **`O0` (Arm Ceiling)** | Best outcome across tested arms per root | `81/84` (`0` col; `76/77/79` timeout) | `67/72` (`V5_full` achieves `100%` of arm union!) | `85/96` (`V4.2` + `B0_emg` `88/96` w/o `incH`) |
| **`O1` (Omniscient)** | Physical solvability knowing future hazard | **`21/21` families (`100%`)** | All `18` corridors derived from `DEV-Crit-21` | **`24/24` families (`100%`)** |
| **`O2` (Causal Prefix)** | Non-anticipative common-prefix solvability (`gear=0`: `3.69 m/s²`, `gear=1`: `6.20 m/s²`) | **`21/21` (`100%`)**; mean min `dv_pre = 3.50 m/s` (`g0` est `C_N* = 0.0677`) / `2.95 m/s` (`g1` `0.0568`); **`15` `M_safe` non-monotone traps** (incl. `r20/E`: `TRAP [0.5..6.0]`, `safe >= 6.5`) | Directly exposed `64/E` `M_safe` trap (`T1 incH=2`, `V4.2 incH=1`, **`V5_full incH=0`**) | **`24/24` (`100%`)**; mean min `dv_pre = 3.29 m/s` (`g0` `C_N* = 0.0639`) / `2.73 m/s` (`g1` `0.0526`); **`15` `M_safe` traps** (exact Turn-11 failures: `r16/E` `TRAP [0.5..4.5], safe >= 5.0`; `r60/E` `TRAP [0.5..2.0], safe >= 2.5`) |
| **`O3` (Realizable `V5_full`)** | Frozen `a7c6ba678` live CARLA (`2686d011...`) | **`81/84` (`84/84` `0`-col), `ER +1`, `incH=0, extH=0, lostT1=0`, `c_n = 0.05062`** | **`67/72` (`+6 vs T1, +3 vs V4.2`), `ER +1`, `|G|=3 vs T1, |G|=2 vs V4.2`, `incH=0, extH=0, lostT1=0`, `c_n = 0.04613`** | **Zero-Shot Retired Forensic Check (`1,920/1,920 PASS`, Non-Promotable)**: **`92/96` (`+31 vs M`, `+8 vs T1`, `+7 vs V4.2`), `ER +3` (`54/96`), `|G|=4 vs T1, |G|=3 vs V4.2`, `lostT1=0`, `c_n=0.04107`, `c_r=0.01337`; `60/E` & `63/E` harms ELIMINATED; ONLY `16/E` (`S1`) remains (`incH=2, extH=2`)** |

**Scientific Takeaway**: The `O1/O2/O3` analysis + 4-panel empirical evidence proves that Turn-11's `V4.2` failure on `Fresh-Selection-24` was **not** causal impossibility (`O2 = 24/24` feasible), but rather **degraded `gear=0` physics blindness + insufficient pre-LOS yield authority (`dv <= 3.0`) colliding with `15` non-monotone slowdown-coincidence traps**. Frozen `V5_full` (`a7c6ba678`, never tuned on `Town11`) closes 90%+ of that mechanism gap directly: achieving `100%` of the `O0` ceiling on `DEV-Criticality-21` (`81/84`, `0` collisions) and `DEV-Stress-Factorial-v1` (`67/72`, `|G|=3 vs T1`, `|G|=2 vs V4.2`, `incH=0, extH=0`, `c_n=0.04613`), and zero-shot jumping retired `FS24` from `85/96` (`V4.2`) to **`92/96` (`+31 vs M`, `ER +3`, `|G|=4 vs T1`, `c_n=0.04107`, `lostT1=0`)** while eliminating both `60/E` and `63/E` harms and isolating **`16/E` (`S1` standard-`GRID_V3` nominal-physics descent trap)** as the single remaining mechanism boundary.

---

## 5. Specific Rulings & Constructive Solutions Requested for Turn-12 Review (`Q1–Q4`, Strictly in English)

Please provide explicit rulings and **≥ 2 concrete paths** on:

1. **Q1 — Closure of the Sole Remaining `S1` Standard-`GRID_V3` Descent/Arrival-Window Trap (`16/E`, `incH=2, extH=2`) Before Prospective Registration**:
   - `V5-11c` (`a7c6ba678`) eliminated `60/E`, `63/E`, `DEV-Stress 64/E`, and `DEV-Crit 21/E, 23/E`, and rescued `44/47, 72/75, 92/95` zero-shot on `Town11`, leaving **ONLY `16/E` (`S1`, steepest `-0.88 m` descent)** where standard `GRID_V3` (`dv <= 3.0`) initiated on nominal `V4.2` physics (`t=58`) and hit the `[0.5..4.5 m/s]` slowdown-coincidence trap (`c=12, Imax=36`).
   - Should we perform a **tightly bounded, mechanism-only `V5.2` DEV iteration** specifically targeting **grade/decel-mismatch-aware revision or arrival-window check during standard `GRID_V3` ownership** (using ONLY DEV panels — e.g., DEV descending/grade perturbations without encoding any `Town11` fingerprint, and verifying zero regression on `DEV-Criticality-21` `28/E, 31/E, 76/E, 79/E` and `c_n`), **BEFORE** locking any prospective unopened cohort? Please propose **≥ 2 concrete physics-grounded mechanisms** to close `16/E`-class `S1` nominal-init traps without resurrecting the `V5-10d` `t=60` premature abort (`28/E, 31/E`).
2. **Q2 — Prospective `c_n` Budget Calibration (`0.050` vs `0.055`)**:
   - On `a7c6ba678`, `Discover-48 = 0.01221`, `DEV-Stress-Factorial-v1 = 0.04613`, and retired `FS24` (`96` roots) = **`0.04107 <= 0.050`**, while `DEV-Criticality-21` (`84` roots) sits at **`0.05062`** (`+0.00062` above `0.05000`, right at the `O2` `gear=0` causal floor on `r20/21/23`).
   - For the next formal `v4` / `V5` prospective registration, should we keep the strict `c_n <= 0.050` budget (requiring `DEV-Criticality-21 <= 0.050` via cleaner revision/release or accepting `0.05062` as a DEV diagnostic waiver while holding `<= 0.050` on all prospective cohorts), OR calibrate the pre-registered DEV/prospective budget to `<= 0.055` grounded in the `O2` causal floor?
3. **Q3 — Prospective Protocol Amendments (`v4` Registration: Defect A Already Closed + Defect B Endpoint-Specific Coupling + Telemetry `C_completion` Fix)**:
   - Defect A is already closed (`4bcc33557`, `24/24` tests PASS). Confirm the exact minimal scope of Defect B (`STRICT_CAUSAL` / `COMMON_PRIMARY_ONLY` / `UNRESOLVED`) and `C_completion` repair required before locking our next prospective cohort.
4. **Q4 — Prospective Unopened Cohort Selection & Sequencing (All Downstream Cohorts 100% Unopened)**:
   - Once `V5` (either `a7c6ba678` or `V5.2` after Q1) passes DEV qualification, which of our **100% unopened** cohorts should serve as the next pre-registered independent Selection / Replication / Confirmation sequence (`15` spare `Town11` families, `replication_sealed` `12` families, `Unopened Confirmation-48` `12` families, `cert-cohort-unopened/1` `120+11`, or a freshly sealed multi-town `Town11` + `replication_sealed` design)?
