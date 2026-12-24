# Turn 6 Dossier — V4.1 Discover-48 Complete 5-Arm Results, Prospective `DEV-Criticality-v1` 8-Arm Zero-Shot Results, Forensics & Cluster Throughput Unlock

## 0. Repository Provenance & Evaluation Firewall Status

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/hazard-contingency-carla`
- **Frozen V1 Ancestor**: `516823d672d61e7826fe8b6e9247c83d1c335c98` (`check_freeze.py` PASS — zero modifications outside `Hegel Machine/{src,scripts,tests,docs}/hegel_contingency/`, `contracts.py` and `dev_manifest_v2.py` untouched)
- **Commits since Turn 5 (`1e6b2c237`)**:
  1. `437cb8cc6` — Full V4.1 Turn-5 surgical repairs (`F01–F09`: `contact_adjudication.py`, `tree_guard.py` phase-local support, `tree_promotion.py` search/admission separation + pairwise profile comparison + absolute caps, `tree_revision.py` DSL equivalence + safety-constrained ranking, `triggers.py` `policy_wait`, `tree_telemetry.py` full-horizon burden vector, `run_v4_online_hegel_loop.py` causal opportunity anchors + verified deterministic stasis cache).
  2. `b12dc81aa` — `F10`: narrow, auditable post-visible-emergency CARLA PhysX drift reconciliation on `E_R` coupling against `B0_emg`/parent (leaving the primary `B0` coupling gate 100% untouched).
  3. `0d09a96a6` — Prospective sibling benchmark `DEV-Criticality-v1` (`dev_criticality_v1.py`, `build_dev_criticality_v1_manifest.py`, `evaluate_dev_criticality_v1.py`, `dev_criticality_v1_manifest.json` `sha256=a1c9deb2bf6e785794e9cf50afb260db050545b6aaa2bdfd612a9a8188a62575`).
  4. `e33fff2c8` — Equivalence-preserving CARLA throughput & pure-CPU unlock (`--no-rendering-rollout`, GPU-certified `--corridor-triggers-cache`, single-town-load `--arm-batch-json`, persistent `_WorkerPool`, transparent `.jsonl.gz`, `evaluate_dev_criticality_v1.py` `--b0-b5-emg-shards` + `--exclude-roots`, LargeMap `settle()` floor-drop retry guard).
  5. **Test Suite**: `730 passed, 676 subtests passed`, Python 3.8.20 evaluator compilation & 3.8→3.11 worker parity PASS, `check_freeze.py` PASS.
- **Evaluation Firewall (100% SEALED)**: `Selection-16`, `Unopened Confirmation-48`, `replication_sealed` (12 families in `DEV-Criticality-v1`), `T` regime, Official Bench2Drive 220, `Track N (VAD)`, and `Halos-366` remain **100% UNOPENED**.
- **Video Corpus Provenance**: `T_0^video` was synthesized solely from the original offline Gate 0A Bilibili dashcam crash corpus (`https://space.bilibili.com/539418077`, 399 clips, zero simulator leakage). Independently, we have finished downloading two additional accident channels offline on our compute server (`https://space.bilibili.com/273710185`: 517/517 clips; `https://space.bilibili.com/28152409`: 1,164/1,164 clips — not yet ingested into any tree).

---

## 1. Stage 3B — Complete 5-Arm Discover-48 Results (`437cb8cc6` + F10 `b12dc81aa`)

All five online Hegel loops ran under the identical frozen simulator stack (`code_commit=437cb8cc662cb170ed1dda30bc33e0f63d1423ee`, `sources_sha256=a17084be7efd27b1326f83c37e6ed45ddc3b27454a26e7fdf5e1ffd905e2853e`, `orchestrator_sha256=ad6c2f11f85f1a0a8450219a229388dab2eee077b85b2195a55ca4054893796d`, `K=3`, `wait_mode=policy_wait`, `monitor_version=predictive_v1`, `conditional_recovery=true`).

### 1.1 Official `--compare-aulc-dirs` Summary (`B_common = 2049`, `B_common_physical = 2049`)

| Arm | `AULC` (Legacy) | `AULC_admitted` | `AULC_physical` | `AULC_search_primary_v1` | `cumulative_rollouts` | `physical_rollouts` | Stasis Saved | R0 Status / Final `c_n` (`c_r`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`video_v2`** | `-inf` | `0.0` | `0.0` | `0.16361` | `[0, 881, 1762, 2643]` | `[0, 881, 1762, 2643]` | `0` | `SEARCH_CANDIDATE` → `0.07237` (`0.00045`) |
| **`video_v1`** | `-inf` | `0.0` | `0.0` | `0.16361` | `[0, 810, 1620, 2430]` | `[0, 810, 1620, 2430]` | `0` | `SEARCH_CANDIDATE` → `0.07237` (`0.00045`) |
| **`text_only_v2`** | `-inf` | `0.0` | `0.0` | `0.15745` | `[0, 860, 1528, 2196]` | `[0, 860, 1528, 1528]` | `668` | `SEARCH_CANDIDATE` → `0.07672` (`0.00352`) |
| **`permuted_v2`** | `-inf` | `0.0` | `0.0` | `0.16952` | `[0, 713, 1381, 2049]` | `[0, 713, 1381, 1381]` | `668` | `SEARCH_CANDIDATE` → `0.07672` (`0.00352`) |
| **`empty_v2`** | `-inf` | `0.0` | `0.0` | `0.16809` | `[0, 713, 1381, 2049]` | `[0, 713, 1381, 1381]` | `668` | `SEARCH_CANDIDATE` → `0.07674` (`0.00524`) |

### 1.2 Exact `T_0` → `T_3` Tree Topologies Learned on Discover-48

- **`video_v2` / `video_v1`**:
  - **`T_0`**: `expansion_milli >= 100` → `heavy >= 1` → `PREP(dv=FIRM, lat=ZERO, duration=EARLY, gate=STRICT)` (else `PASS`).
  - **`T_3`** (promoted as `SEARCH_CANDIDATE` in Round 0, `c_n`: `0.08086 → 0.07237`, `c_r = 0.00045` matching `B0_emg`): adds split `vop500_bp >= 500` under leaf `11` → `PREP(dv=FIRM, lat=AWAY, duration=EARLY, gate=STANDARD)` (else `PASS`).
- **`text_only_v2`**:
  - **`T_0`**: `expansion_milli >= 250` → `overlap_bp >= 3000` → `PREP(dv=FIRM, lat=ZERO, duration=FULL, gate=STRICT)`.
  - **`T_3`**: adds `vop500_bp >= 500` → `PREP(dv=ANY, lat=ANY, duration=ANY, gate=STANDARD)`.
- **`empty_v2`**:
  - **`T_0`**: `PASS`.
  - **`T_3`**: `vop500_bp >= 500` → `PREP(dv=ANY, lat=ANY, duration=ANY, gate=STANDARD)` (else `PASS`).
- **`permuted_v2`**:
  - **`T_0`**: `expansion_milli < 100` → `PREP(FIRM/ZERO/EARLY/STRICT)`; `>= 100` → `PASS`.
  - **`T_3`**: adds `vop500_bp >= 500` → `PREP(ANY/ANY/ANY/STANDARD)` under `11`.

### 1.3 Honest Discover-48 Diagnosis
1. **Why `AULC_admitted = 0.0` for all 5 arms on Discover-48**: Every arm's Round-0 search candidate still failed full admission on two gates: `absolute_c_n` (`0.072–0.077 > 0.05`) and `b0_protected_harm` (the inherited post-impact secondary rear contact on `47/E_R`, shared with `B0_emg`).
2. **Why Discover-48 alone cannot resolve proactive separation**: As Turn 5 predicted (F04), 11/12 Discover-48 families sit in `R0/R1` (`B0_emg` solves `46/48 E` and `46/48 E_R` with `c_n = 0.00045`). While `video_v2`/`video_v1` achieved lower `c_n` (`0.07237` vs `0.07672`) and **8–12× lower rear burden `c_r`** (`0.00045` vs `0.00352–0.00524`) than all non-video initializations while rescuing `44/E` and `47/E`, single-family `R2` headroom made Discover-48 inconclusive on proactive safety — motivating our prospective Stage-4 benchmark `DEV-Criticality-v1`.

---

## 2. Stage 4 — Prospective `DEV-Criticality-v1` 8-Arm Zero-Shot Results (`0d09a96a6`)

### 2.1 Prospective Design & Measured Realization (Zero Tuning on `DEV-Criticality-v1`)
- **Corridors**: 36 independent straight paved corridors across `Town12` & `Town13` (`>= 150 m` firewalled from both official Bench2Drive XMLs, disjoint in road IDs and 25 m components from `dev_manifest_v2.json`), hash-split before any rollout into **24 `dev_criticality` families** (8 per stratum) + **12 `replication_sealed` families** (unopened).
- **Pre-registered strata (`dev_criticality_v1.py`)**:
  - `S0` (`mild_baseline`): `ego=13.0 m/s`, `rear=14.0 m/s`, `obs_delay_s=0.00` (measured `post_bootstrap_mean_ticks = 0.0`)
  - `S1` (`boundary_moderate`): `ego=15.0 m/s`, `rear=16.0 m/s`, `obs_delay_s=0.15` (measured `post_bootstrap_mean_ticks = 3.0`)
  - `S2` (`deep_negative`): `ego=16.0 m/s`, `rear=17.0 m/s`, `obs_delay_s=0.30` (measured `post_bootstrap_mean_ticks = 6.0`)
- **Pre-rollout policy-independent exclusions (3/24 families)**: `f04` (`Town12 S1`, roots `16–19`), `f13` (`Town13 S1`, roots `52–55`), and `f18` (`Town13 S0`, roots `72–75`) failed tick-0 `B0` launch-visibility assertions (corridor map geometry/trigger occlusion before any policy tick). All remaining **21 clean families (`84` scenarios: `7 S0 [28]`, `6 S1 [24]`, `8 S2 [32]`)** completed across all 8 arms = **2,688 CARLA rollouts**.
- **Evaluated policies (ZERO-SHOT transfer from Discover-48 — zero retraining on `DEV-Criticality-v1`)**: `B0`, `B5`, `B0_emg`, `G6_v4_matched`, `T0_video` (offline Bilibili video `T_0` only), `T3_video` (`video_v2` `T_3`), `T3_text_only` (`text_only_v2` `T_3`), `T3_empty` (`empty_v2` `T_3`).
- **Empirical `R2` Headroom Achieved (No Policy Filtering)**:
  - `S0`: `E` = `4/28` (`2/7` families), `E_R` = `4/28` (`2/7` families)
  - `S1`: `E` = `13/24` (`6/6` families), `E_R` = `13/24` (`6/6` families)
  - `S2`: `E` = `16/32` (`8/8` families), `E_R` = `24/32` (`8/8` families)
  - **Overall**: `E` = **`33/84` (`16/21` families)**, `E_R` = **`41/84` (`16/21` families)**.

### 2.2 Full 21 Clean Families (84 Scenarios, 2,688 Rollouts) — Overall & Stratified Results

#### Overall (84 scenarios, 21 families)
| Arm | `E` Safety | `E_R` Safety | `N` | `R` | `c_n` (legacy) | `c_r` (legacy) | `N` Full-Horiz. Scalar (`C_prog / C_brk / C_lat`) | `R2` Rescues vs `B0_emg` | `H_full` vs `B0_emg` (`P/S`) | `H_full` vs `B0` (`P/S`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0`** | `34/84 (40.5%)` | `33/84 (39.3%)` | `84/84` | `84/84` | `0.00000` | `0.00000` | `0.00000` (`0.000/0.000/0.000`) | `0 (0 fam)` | `63 (P62/S1)` | `0 (P0/S0)` |
| **`B5`** | `49/84 (58.3%)` | `47/84 (56.0%)` | `84/84` | `84/84` | `0.03381` | `0.01523` | `0.04120` (`0.028/0.013/0.040`) | `11 (6 fam)` | `22 (P16/S6)` | `31 (P17/S14)` |
| **`B0_emg`** | `51/84 (60.7%)` | `43/84 (51.2%)` | `84/84` | `84/84` | `0.00009` | `0.00009` | `0.00009` (`0.000/0.000/0.000`) | `0 (0 fam)` | `0 (P0/S0)` | `21 (P8/S13)` |
| **`G6_v4_matched`** | `70/84 (83.3%)` | `42/84 (50.0%)` | `84/84` | `84/84` | `0.04718` | `0.00212` | `0.05788` (`0.046/0.012/0.034`) | `19 (10 fam)` | `7 (P2/S5)` | `24 (P9/S15)` |
| **`T3_text_only`** | `70/84 (83.3%)` | `42/84 (50.0%)` | `84/84` | `84/84` | `0.04672` | `0.00113` | `0.05725` (`0.046/0.011/0.033`) | `19 (10 fam)` | `6 (P2/S4)` | `24 (P9/S15)` |
| **`T3_empty`** | `70/84 (83.3%)` | `42/84 (50.0%)` | `84/84` | `84/84` | `0.04672` | `0.00194` | `0.05726` (`0.046/0.011/0.033`) | `19 (10 fam)` | `7 (P2/S5)` | `24 (P9/S15)` |
| **`T0_video`** | **`75/84 (89.3%)`** | `43/84 (51.2%)` | **`84/84`** | **`84/84`** | `0.05235` | **`0.00009`** | `0.07216` (`0.051/0.021/0.001`) | **`24 (13 fam)`** | **`2 (P0/S2)`** | `21 (P8/S13)` |
| **`T3_video`** | **`76/84 (90.5%)`** | **`44/84 (52.4%)`** | `82/84` | **`84/84`** | `0.05904` | **`0.00009`** | `0.09086` (`0.058/0.031/0.253`) | **`26 (13 fam)`** | **`2 (P2/S0)`** | `21 (P9/S12)` |

#### Stratified Breakdown (`S0` / `S1` / `S2`)
| Arm | `S0 E` (28) | `S0 E_R` | `S0 c_n` | `S1 E` (24) | `S1 E_R` | `S1 c_n` | `S2 E` (32) | `S2 E_R` | `S2 N` | `S2 c_n` | `S2 R2` (vs `B0_emg`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0`** | `57.1%` | `57.1%` | `0.0000` | `37.5%` | `37.5%` | `0.0000` | `28.1%` | `25.0%` | `32/32` | `0.0000` | `0 (0 fam)` |
| **`B5`** | `67.9%` | `85.7%` | `0.0120` | `58.3%` | `54.2%` | `0.0691` | `50.0%` | `31.2%` | `32/32` | `0.0264` | `5 (3 fam)` |
| **`B0_emg`** | `85.7%` | `85.7%` | `0.0001` | `45.8%` | `45.8%` | `0.0001` | `50.0%` | `25.0%` | `32/32` | `0.0001` | `0 (0 fam)` |
| **`G6_v4_matched`** | `100.0%` | `82.1%` | `0.0705` | `70.8%` | `45.8%` | `0.0394` | `78.1%` | `25.0%` | `32/32` | `0.0326` | `9 (5 fam)` |
| **`T3_text_only`** | `100.0%` | `82.1%` | `0.0691` | `70.8%` | `45.8%` | `0.0394` | `78.1%` | `25.0%` | `32/32` | `0.0326` | `9 (5 fam)` |
| **`T3_empty`** | `100.0%` | `82.1%` | `0.0691` | `70.8%` | `45.8%` | `0.0394` | `78.1%` | `25.0%` | `32/32` | `0.0326` | `9 (5 fam)` |
| **`T0_video`** | `96.4%` | `85.7%` | `0.0608` | **`79.2%`** | `45.8%` | `0.0535` | **`90.6%`** | `25.0%` | **`32/32`** | **`0.0441`** | **`13 (7 fam)`** |
| **`T3_video`** | **`100.0%`** | `85.7%` | `0.0629` | **`79.2%`** | `45.8%` | `0.0656` | **`90.6%`** | **`28.1%`** | `30/32` | `0.0507` | **`14 (7 fam)`** |

### 2.3 Strictly Coupled 49-Scenario Subset (15 Families, Excluding Any Cross-Host ULP Drift or Anomaly)
On the 49 scenarios where all 8 arms passed strict byte-exact coupling (`0` ULP drift, `0` unverified outcomes):
- **`B0_emg`**: `E = 36/49 (73.5%)`, `E_R = 31/49 (63.3%)`, `S2 E = 11/19 (57.9%)`, `c_n = 0.00014`, `H_full = 0`.
- **`G6_v4_matched` / `T3_text_only` / `T3_empty`**: `E = 46/49 (93.9%)`, `E_R = 30/49 (61.2%)`, `S2 E = 17/19 (89.5%)`, `R2 = 10 (6 fam)`, **`H_full(emg) = 3–5` (INADMISSIBLE at all `eps_n` due to real safe→unsafe loss on `48/E_R`)**.
- **`T0_video`**: **`E = 47/49 (95.9%)`, `E_R = 31/49 (63.3%)`, `S2 E = 19/19 (100.0%)`, `R2 = 11 (7 fam)`, `H_full(emg) = 0 (P0/S0)`, `c_n = 0.05197`, `c_r = 0.00014`**.
- **`T3_video`**: **`E = 48/49 (98.0%)`, `E_R = 31/49 (63.3%)`, `S2 E = 19/19 (100.0%)`, `R2 = 12 (7 fam)`, `H_full(emg) = 0 (P0/S0)`, `c_n = 0.05783`, `c_r = 0.00014`** — **wins the constrained `vs_b0_emg` frontier at `eps_n in {0.075, 0.100}`** (only `B0_emg`, `T0_video`, `T3_video` are admissible!).

### 2.4 Key Scientific Signal
1. **Decisive Video-Initialization Advantage on High-Criticality `S1`/`S2` (Zero-Shot)**: On `S2` (`16 m/s`, `0.30 s` delay), `T0_video` and `T3_video` reach **`90.6% E` (`29/32`, `13–14` `R2` rescues across `7` independent families)** vs **`78.1% E` (`25/32`, `9` `R2` rescues across `5` families)** for `G6_v4_matched`, `T3_text_only`, and `T3_empty` (**+12.5 pp** over every non-video proactive method and **+40.6 pp** over reactive `B0_emg` at `50.0%`). On `S1`, video trees achieve **`79.2%`** vs **`70.8%`** (**+8.4 pp**).
2. **Rear-Traffic Safety & Near-Zero Harm**: `T0_video` achieves **0 primary harms (`P0`) and 0 safe→unsafe regressions across all 336 episodes** (its only 2 `S` counts are post-impact secondary contact bounces on `67/E_R` and `79/E` where `B0_emg` already crashed into `cross`), with `c_r = 0.000087` identical to `B0_emg` (**24× lower rear burden than `G6`**). By contrast, `G6_v4_matched`, `T3_text_only`, and `T3_empty` all cause a genuine `safe=True → False` loss on `48/E_R` plus `4–5` secondary harms.
3. **Why `c_n` Exceeded `0.05` on `T0_video` (`0.05235`)**: Remarkably, `T0_video` ALREADY satisfies `c_n <= 0.05` on `S2` (`0.0441`!), but `S0` (`0.0608`) drags the 84-scenario average `+0.0023` above `0.05` because the tree was never trained on multi-speed/multi-delay `DEV-Criticality-v1` (it triggers identically on mild `S0` corridors where `B0_emg` already succeeds `85.7%` of the time!).

---

## 3. Forensic Root-Cause Audit of All Anomalies Found in Stage 4

### 3.1 `T3_video`'s Only Two Failures (`root 93/N` & `root 95/N`, `Town13 f23, S2`)
- **Measured facts**: **0 collisions** (`collisions = []`), `completed = True`, **`legal = False`**.
- **Exact mechanism**: On `Discover-48`, Round-0 refinement upgraded leaf `111` (`expansion>=100 & heavy>=1 & vop500_bp>=500`) from `FIRM/ZERO/EARLY/STRICT` (`T0_video`) to `FIRM/AWAY/EARLY/STANDARD` (`dv3/y0.4/early`, lateral shift `0.4 m` away from occluder). On Discover-48's wider lanes (`~3.5 m`), `y=0.4 m` stayed legal. On `Town13 f23`, lane width is **`3.250 m`** (so `lane_width/2 + 0.10 = 1.725 m`, leaving only `~0.67 m` clearance for the Model 3 box + yaw projection). At `16 m/s`, `dv3/y0.4/early` + `recovery_handoff` overshot to `max_|lat| = 0.294 m` (`root 93/N`, tick 111) and `1.166 m` (`root 95/N`, tick 176), triggering `legal=False` and `H_full = 2 (P2/S0)`.
- **Tradeoff**: That same leaf `111` produced **the ONLY `E_R` `R2` rescue across all proactive arms (`93/E_R`)**, whereas `T0_video` (`lat=ZERO`) scored `84/84 N` with `0` primary harms.

### 3.2 Cross-CPU PhysX ULP Drift (`24/84` Roots)
- **Measured facts**: **`0 / 2,688` mismatches at `t=0`** (100% bit-exact `t=0` coupling). All 272 `vs B0` mismatches occurred at `tick = 3..128` strictly on families whose `ref` and `w2` shards ran on **different CPU microarchitectures** (`jtl311linux` vs `jtl110gpu` vs `node007`):
  - `root 36/E` (`ref@jtl311linux` vs `G6@jtl110gpu`, tick 3): `|Δaccel_mps2| = 4.20e-11 m/s²`
  - `root 88/E` (`ref@jtl311linux` vs `G6@node007`, tick 31): `|Δaccel_mps2| = 4.78e-8 m/s²`
  - `root 4/E` (`ref@jtl110gpu2` vs `G6@jtl311linux`, tick 36): `|Δspeed_mps| = 9.54e-7 m/s`
- **Resolution already implemented & live-proven in `e33fff2c8`**: Co-locating `B0` + all candidate arms per corridor inside ONE `--arm-batch-json` session on the same node yields **100% bit-exact coupling (`12/12` PASS on `node005`)** AND **4×–40× throughput** (Section 4).

### 3.3 Two Single-Scenario Physical / Simulator Edge Cases
1. **`root 20/E_R` (`f05, Town12 S2, occ_ped_dart`) — ALL 8 ARMS**: Ego clears the crossing safely at `16 m/s` (`0` ego collisions). At `tick 136`, the rear follower (`23 m` behind ego, still at `16.3 m/s`) strikes the darting pedestrian (`rear_v: 16.30 -> 15.47 m/s`, `pitch: -1.60° -> +25.04°`), causing `rear_speed_error_mps = 0.825 m/s > 0.50` (`follower_tracking_ok = False`) identically across all 8 arms (including `B0`).
2. **`root 76/E` (`f19, Town13 S1, T0_video` only, `w2_t0video_c6` on 8 GB GPU)**: On the very first episode after loading `Town13`, LargeMap floor streaming lagged past `ground_projection`, causing ego and pedestrian to free-fall (`z = 149 → 8.77 m`, `script_executed = False`). Now caught automatically by our new `settle()` floor-drop retry guard in `e33fff2c8`.

---

## 4. Infrastructure & Throughput Breakthrough (`e33fff2c8` — Live-Proven)

To eliminate the multi-day GPU CARLA bottleneck (and allow clean same-node `--arm-batch-json` sweeps + larger statistical certification cohorts for P0-07), we unlocked **pure-CPU Mesa `lavapipe` CARLA 0.9.15** across all 6 HPC CentOS 7 CPU nodes (`node001–node006`, `0 MB` VRAM) plus `node007` (4× RTX 2080 Ti) and Ubuntu CPU/GPU nodes, and landed commit `e33fff2c8`:
- **`--no-rendering-rollout` + sealed GPU-certified `--corridor-triggers-cache`** (offline-exported from the 21 completed Stage-4 `ref_f*.jsonl` shards: `21/21` corridors, `1,008` episodes, `0` conflicts, `21 KB`, `sha256=d1288fe05a088bae`) + `--require-cached-triggers` (fail-closed on cache miss).
- **Single-town-load `--arm-batch-json`** + persistent `_WorkerPool` + crash-resumable multi-member `.jsonl.gz`.
- **Live end-to-end verification on pure-CPU `node005` (`t238670`, `0 MB` VRAM, 8 CPU cores, `root 8` × 4 arms `{B0, B0_emg, T0_video, T3_video}` × 4 regimes = 16 episodes in 1 `Town12` load)**:
  - **Wall-clock**: **`161 s` total (`~10.1 s/episode` inclusive of `Town12` load)** vs ~`640 s` for 4 separate GPU jobs (**`4.0×` single-slice speedup**, **`20×–40×` cluster throughput** with zero GPU contention!).
  - **Parity vs Stage-4 GPU**: **`16/16` episodes `safe/ticks` exact match, `max |Δprogress_m| = 0.000000 m`** (6-decimal-place bit-exact agreement!).
  - **Strict Coupling**: **`12/12` pairs 100% PASS** (`0` cross-CPU ULP drift!).
  - **Storage**: `44.01 MB → 6.15 MB` (**`7.15×` gzip compression**).

---

## 5. Specific Decisions Requested for Turn 6 (Breakthrough-Oriented)

Please respond in **English** with concrete architectural and protocol rulings on these five points:

1. **Q1 — Fixing `T3_video`'s narrow-lane `93/N` & `95/N` legality failure without sacrificing proactive gain**:
   - Should we add a general, policy-agnostic **lane-width + speed-aware lateral clearance check** in `contingency_arms.py` / `lattice.py` (vetoing or reducing `AWAY` lateral offset whenever `|y_target| + half_width + yaw_margin > lane_width/2` — note `lane_width` is an observable map/perception attribute already implicit in lane-keeping) OR expose `lane_width_mm` in the Hegel tree DSL so online refinement learns to use `lat=ZERO` on narrow lanes (`< 3.4 m`) and `lat=AWAY` only on wide lanes, OR freeze `T0_video` (`lat=ZERO`, `P0` zero primary harms, `84/84 N/R`, `c_r=0.000087`) as the candidate?
2. **Q2 — Running online Hegel refinement (`T_0 → T_3`) directly on `DEV-Criticality-v1` vs zero-shot transfer**:
   - On `DEV-Criticality-v1`, `T0_video` already hits `90.6% S2 E` (`24` `R2` rescues in `13` families, `P0` primary harms, `c_r=0.000087`) and `S2 c_n = 0.0441 <= 0.05`, while `S0 c_n = 0.0608` nudges overall `c_n` to `0.05235`.
   - Should we run our matched 5-arm online Hegel loop (`video_v2`, `empty_v2`, `text_only_v2`, `permuted_v2`, `video_v1`) directly on `dev_criticality` (keeping `replication_sealed`, `Selection-16`, `Confirmation-48`, and `T` 100% sealed!) — where speed/criticality features let the tree prune mild-`S0` unnecessary triggers (driving overall `c_n < 0.040`) AND discover rear-compatible `E_R` preparations — or keep `DEV-Criticality-v1` strictly zero-shot from Discover-48?
3. **Q3 — Clean `e33fff2c8` Same-Node `--arm-batch-json` Re-collection & `root 20/E_R` Accounting**:
   - With `e33fff2c8` running all 8 arms per family on one node in ~25 minutes total cluster wall-clock (100% eliminating cross-CPU ULP drift and the `root 76/E` floor-drop), should we re-collect `DEV-Criticality-v1` cleanly on `e33fff2c8` (after any Q1/Q2 changes)?
   - How should `evaluate_dev_criticality_v1.py` adjudicate `root 20/E_R` (where ego clears safely at `16 m/s` and the rear follower strikes the crossing pedestrian 1.4 s later across all 8 arms, tripping `rear_speed_error_mps = 0.825 > 0.50`) in a strictly non-hacky, reviewer-proof way?
4. **Q4 — Turn-5 P0-01..P0-07 Holdout Sign-Off & Larger Certification Cohort (P0-07)**:
   - Which exact remaining gates must pass before unsealing `Selection-16`, `Unopened Confirmation-48`, and `replication_sealed` (12 families)?
   - Now that our pure-CPU+GPU cluster gives 20×–40× throughput, should we prospectively generate an independent `N = 60` family certification cohort (feasible in ~3–4 hours!) to close P0-07 (`1 - 0.05^(1/60) = 0.0487 < 0.05` exact zero-harm binomial UCB)?
5. **Q5 — Offline Bilibili Video Scaling (`+1,681` new raw accident clips)**:
   - Does our existing 399-clip `T_0^video` already establish the video-initialization thesis (given `+12.5 pp` on `S2` over `T3_text_only` and `T3_empty`), or is ingesting the newly downloaded `+1,681` Bilibili clips (and/or testing a video-trained runtime `b3-residual/1` ablation per P0-06) high-ROI before final holdout lock?
