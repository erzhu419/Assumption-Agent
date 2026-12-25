# Turn 7 Dossier — Complete Sprint A–D Execution: Clean `3a622bd` (`v3 + actual_v1`) Breakthroughs, Matched `phase-local-support/1` `b3-residual/1` 2×2, Crossed Speed × Delay Probe, Discover-48 Regression, and `N = 120 (+11)` Unopened Certification Cohort

## 0. Repository Provenance, Pinned Commits, Test Suite & Evaluation Firewall

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/hazard-contingency-carla`
- **Frozen V1 Ancestor & Post-Turn-6 Immutability**:
  - `check_freeze.py`: **PASS** against frozen V1 ancestor `516823d672d61e7826fe8b6e9247c83d1c335c98` (confirms ancestor relationship and zero diffs outside permitted `Hegel Machine/{src,scripts,tests,docs}/hegel_contingency/` paths).
  - Separately, verified via `git diff ef67cab6c..3a622bd76`, the branch's post-V1 core evaluator/manifest/guard modules (`contracts.py`, `dev_manifest_v2.py`, `dev_criticality_v1.py`, `guard.py`) and `_lane_footprint()` (`+0.10 m` evaluator tolerance in `src/`/`scripts/`) have **zero code diffs since Turn 6 (`ef67cab6c`)**.
- **Executable Code Commit Evaluated**: `3a622bd7654e79f3dbffee6bea7621b5c3255d68` (the Turn-7 dossier commit adds documentation only — zero executable code change from the evaluated `3a622bd` rollouts).
- **Complete Commit Chain Since Turn 6 (`ef67cab6c`)**:
  1. `e8d4f8006` — **Sprint A**: conditional `B0_emg` harm verification support, unified profile-aware burden function (`compute_legacy_profile_burden` with exact `v_ref ∈ {13, 15, 16}` parity), independent rear/actor `scene_contacts` ledger + pre-impact follower tracking cutoff + separated `geometric_completed`, and strict `R2_contact_rescue` vs `R2_outcome_reversal` accounting.
  2. `77f0e24e9` — **Sprint B**: policy-agnostic actual-geometry lateral & recovery verifier (`lane_verifier_version="actual_v1"`), `v3` adaptive lateral grid `LATERAL_OFFSETS_M = (0.0, 0.15, 0.25, 0.40)` (`GRID68`), `hc-ipc/1` explicit lane/box geometry observations (`--include-lane-geometry`), whole-scene floor-drop readiness guards, `b3-residual/1` CLI/batch propagation (`--allow-learned-residual`, `--prior-model-json`, `--require-prior-digest`), and separated Selection-16 / Confirmation-48 engineering screen entry points *(noting `evaluate_v4_engineering_screen.py:320–332` still permits omitted emergency shards when not supplied)*.
  3. `552cabf5d` — **Sprint C**: mandatory `dev_criticality` `B0_emg` harm verification (`discover` remains conditional per `run_v4_online_hegel_loop.py:104–106,1273–1274`), typed `DevelopmentScope` (`ALLOWED_TRAINING_SCOPES = {("dev-roots/2","discover"), ("dev-criticality/1","dev_criticality")}`), non-authorizing `REPAIR_ONLY` staged search state with shrinking violation set $\mathcal{V}(T') \subseteq \mathcal{V}(T)$, causal `v3` physical predicates (`stop_margin_mm`, `opt_loss_500_bp` ($\Delta A_{500}$), `full_rear_margin_mm`), `CONTINUATION_BANK_V3`, causal stopping-time anchor `causal_stopping_v1`, and `run_crossed_speed_delay_probe.py` *(noting `masked_wait` mode already existed on this branch prior to Turn 7)*.
  4. `3a622bd76` — **P0 Verification Fixes**: P0-V4-1 planner-monitor `actual_v1` lane consistency and P0-V4-2 `settle()` pre-observation ground-contact leak fix.
- **Unit Test Suite (`3a622bd`, operational verification)**: `Ran 545 tests in 112.184s — OK (skipped=1)` (`0` failures, `check_freeze.py` PASS).
- **Evaluation Firewall**: Our newly constructed `N = 120 (+11 reserve)` `cert-cohort-unopened/1` manifest records `status: 100_PERCENT_UNOPENED_PROSPECTIVE_ONLY` in `cert_cohort_n120_summary.json`; operationally, `Selection-16`, `Unopened Confirmation-48`, `replication_sealed` (12 families in `DEV-Criticality-v1`), regime `T`, Official Bench2Drive 220, Track N (VAD), and Halos-366 have had zero rollouts executed and remain unopened.
- **Original Conception & External Media Anchors**:
  - Offline structural prior `T_0^video` synthesized strictly from Gate 0A Bilibili dashcam crash corpus (`https://space.bilibili.com/539418077`, 399 clips, zero simulator leakage).
  - Independent 3-channel raw archive expanded offline on `jtl110gpu2` (`https://space.bilibili.com/539418077`: 1,703 clips / 191.41 GB; `https://space.bilibili.com/273710185`: 517 clips / 22.49 GB; `https://space.bilibili.com/28152409`: 1,164 clips / 147.76 GB; total **3,384 clips / 361.66 GB**, audited on remote GPU storage via `audit_bilibili_3ch.py` in §5.2 — operational remote-storage report, not yet ingested into any tree).

---

## 1. Sprint A — `Stage4-ZS-replay-v1` (`e8d4f8006`), Coupling Disclosures, `R2` Reconciliation & Determinism Sentinels

### 1.1 Same-Node Eight-Arm Recollection (`Stage4-ZS-replay-v1`, 2,688/2,688 PASS)
All 8 original frozen policies were recollected on our uniform HPC CPU domain under `e8d4f8006` (`21` clean families = `84` scenarios = `336` regime cells × `8` arms = `2,688/2,688` PASS; authoritative ledger: `stage4_zs_replay_v1_full84_audit.json`) with unified profile-aware burden, `scene_contacts` logging, pre-impact follower tracking cutoff, and strict `R2_contact_rescue` vs `R2_outcome_reversal` separation.
**Coupling & drift disclosure (`stage4_zs_replay_v1_full84_audit.json:2,2517–2539`)**: Although all `2,688/2,688` rollouts completed with `PASS`, the audit ledger explicitly records **`f10_drift_count = 58`**, **`uncoupled_b0_count = 41`**, **`uncoupled_emg_count = 79`**, affecting **`19` `uncoupled_roots`** (`[4, 5, 6, 7, 21, 23, 31, 32, 40, 59, 64, 67, 71, 76, 77, 78, 87, 91, 93]`).

| Arm (`Stage4-ZS-replay-v1`, `e8d4f80`) | `E` (`/84`) | `E_R` (`/84`) | `N` (`/84`) | `R` (`/84`) | `c_n` (profile) | `c_r` (profile) | `H_emg` (`P/S`) | `R2_contact` (`fam`) | `R2_reversal` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | `34` | `34` | `84` | `84` | `0.00000` | `0.00000` | `63 (62P/1S)` | `0 (0)` | `0` |
| `B0_emg` | `51` | `44` | `84` | `84` | `0.00009` | `0.00009` | `0 (0P/0S)` | `0 (0)` | `0` |
| `B5` | `49` | `49` | `84` | `84` | `0.03381` | `0.01522` | `22 (15P/7S)` | `11 (6)` | `12` |
| `G6_v4_matched` | `70` | `43` | `84` | `84` | `0.04718` | `0.00206` | `8 (2P/6S)` | `19 (10)` | `19` |
| `T3_empty` | `70` | `43` | `84` | `84` | `0.04672` | `0.00189` | `7 (2P/5S)` | `19 (10)` | `19` |
| `T3_text_only` | `70` | `43` | `84` | `84` | `0.04672` | `0.00113` | `5 (2P/3S)` | `19 (10)` | `19` |
| **`T0_video`** | **`75`** | **`44`** | **`84`** | **`84`** | `0.05235` | **`0.00009`** | `4 (0P/4S)` | **`24 (13)`** | `24` |
| **`T3_video`** | **`76`** | **`44`** | **`84`** | **`84`** | `0.05896` | **`0.00009`** | `1 (0P/1S)` | **`25 (13)`** | `25` |

Key Sprint-A forensic reconciliations:
1. **`root 20/E_R` Adjudication**: Separating ego completion from post-clearance follower–pedestrian `scene_contacts` and pre-impact follower tracking (`t_cut`) restored `root 20/E_R` (`+1` across `B0: 33→34`, `B0_emg: 43→44`, `T0_video: 43→44`; operationally, `B5` rose `47→49` relative to the earlier `0d09a96` baseline, which cannot be attributed solely to `20/E_R`).
2. **`93/E_R`, `93/N`, `95/N` Under Clean Same-Domain Replay (`f23_detail`)**: Under `e8d4f80`, `T3_video` did **not** fire on `93/E_R` (`contracts=[]`, `roles=["rear"]`, `safe=False`, matching `B0_emg`'s outcome) and passed `93/N` & `95/N` (`N=84/84`). On `3a622bd` with `actual_v1`, all **final matched arms** in Tables 3.1 and 5.1 passed `N=84/84` (`84/84` legal, including narrow `3.25 m` `f23`; note that the initial unmatched-guard `D_video_b3resid` run in `audit_b3_and_synth_3a622bd.json` recorded `N=82/84, N_leg=84/84`). *(We do not claim cross-host causation for the historical `0d09a96` difference, nor universal proof against narrow-lane overshoots beyond the evaluated panels.)*
3. **Single-Host Determinism Sentinels (`Town11/12/13`, `node005` — `determinism_sentinel_{town11,town12,town13}.json`)**:
   - `Town11` live server load check succeeded in **`31.32 s`** with **`3,166` spawn points** (`host = node005`).
   - Across **20 single-host checks on `node005`** (`10` checks on `Town12 r06` [`6/E, 6/N`] + `10` checks on `Town13 r77` [`77/E, 77/N`] spanning repeated unchanged `B0`, normal vs reversed candidate order, persistent vs cold town load, and `--no-rendering` vs rendered):
     - **`20/20` checks had identical safety outcomes (`exact_outcomes = True`)** and **`20/20` had `0 ULP` position & lane-margin equality (`max_pos_diff = 0.0`, `lane_margin_diff = 0.0`)**.
     - **`9/20` checks had bit-exact commands (`exact_commands = True`)**, **`7/20` had bit-exact observation digests (`exact_obs_digests = True`)**, and **`0/20` had identical event lists (`exact_events = False`)**.
     - Specifically, `Town13_r77_1_repeated_unchanged_B0` exhibited `max_accel_diff = 1.905`, `max_cmd_diff = 0.127`, `max_speed_diff = 0.113`, and `56` observation-digest diffs on `77/E` (with `exact_outcomes = True`), whereas `Town13_r77_4b/4c` (`norender vs rendered` on `T0`/`B0_emg`) and `Town12_r06_3b/3c` (`persistent vs cold` on `T0`/`B0_emg`) had `0` command/obs diffs. Thus the sentinels establish **observed same-host (`node005`) trajectory drift with `20/20` outcome preservation** on `r06/r77`, without establishing server-instance identity, specific PhysX root causation, or cross-node determinism.
4. **Strict `R2_contact_rescue` Accounting & `sprintb_15arm_audit.json` Discrepancy**:
   - In the authoritative `stage4_zs_replay_v1_full84_audit.json` (on `e8d4f80`), `T0_video` (`24/24`) and `T3_video` (`25/25`) passed strict contact-opportunity & execution-validity accounting (`r2_rescues = 24 / 25`, `13` families); `B5` lost 1 rescue (`12` reversals → `11` strict rescues vs `B0_emg`, excluding `7/E_R`). Likewise, all `3a622bd` arms report strict `R2_contact` in `audit_3a622bd_full84.json` and `audit_pl_b3_optloss_3a622bd.json` (selected examples: `12/24/22/26`; other arms in Tables 3.1/5.1 also record `13/14/16/18`).
   - **Audit-script discrepancy explicitly disclosed (cause unresolved)**: `sprintb_15arm_audit.json` (generated by `audit_sprintb_full.py`) reports `r2_contact = 0` across all 15 arms even while recording `r2_outcome` counts such as `12/19/21/24/25` on the same `e8d4f80` shards. Because `audit_sprintb_full.py:95–99,187` checks three `rescue_eligible` sources before the metrics fallback and the pinned rollout code writes both fallback flags, the root cause of `audit_sprintb_full.py`'s `r2_contact = 0` output remains **unresolved**; accordingly, Table 1.1 (`stage4_zs_replay_v1_full84_audit.json`) and Tables 3.1/5.1 (`audit_3a622bd_full84.json`, `audit_pl_b3_optloss_3a622bd.json`) are authoritative for strict `R2_contact`, and Table 2.1 omits `r2_contact` from `sprintb_15arm_audit.json`.

---

## 2. Sprint B — 4-Way `e8d4f80` Factorial, `PASS_tree` vs `B0_emg`, `B5` Forensics & 2×2 Structural Attribution (`e8d4f80`)

### 2.1 Complete 15-Arm Sprint-B Matrix (`e8d4f80`, 336/336 each; source: `sprintb_15arm_audit.json`)

| Arm (`e8d4f80`, `336/336`) | `E` (`S0/S1/S2`) | `E_R` | `N` (`Nleg`) | `R` | `c_n` | `c_r` | `H_b0` (`P/S`) | `H_emg` (`P/S`) | `B5 E_R` Ret. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | `34 (16/9/9)` | `34` | `84 (84)` | `84` | `0.00000` | `0.00000` | `0 (0P/0S)` | `63 (62P/1S)` | `0/15` |
| `B0_emg` | `51 (24/11/16)` | `44` | `84 (84)` | `84` | `0.00009` | `0.00009` | `22 (8P/14S)` | `0 (0P/0S)` | `10/15` |
| `PASS_tree` | `51 (24/11/16)` | `44` | `84 (84)` | `84` | `0.00009` | `0.00009` | `22 (8P/14S)` | `1 (0P/1S)` | `10/15` |
| `B5` | `49 (19/14/16)` | `49` | `84 (84)` | `84` | `0.03381` | `0.01522` | `31 (16P/15S)` | `22 (15P/7S)` | `15/15` |
| `G6_v4_matched` | `70 (28/17/25)` | `43` | `84 (84)` | `84` | `0.04718` | `0.00206` | `25 (9P/16S)` | `8 (2P/6S)` | `9/15` |
| `T3_empty` | `70 (28/17/25)` | `43` | `84 (84)` | `84` | `0.04672` | `0.00189` | `24 (9P/15S)` | `7 (2P/5S)` | `9/15` |
| `T3_text_only` (`T00`) | `70 (28/17/25)` | `43` | `84 (84)` | `84` | `0.04672` | `0.00113` | `23 (9P/14S)` | `5 (2P/3S)` | `9/15` |
| `T3_permuted` | `70 (28/17/25)` | `43` | `84 (84)` | `84` | `0.04672` | `0.00119` | `23 (9P/14S)` | `5 (2P/3S)` | `9/15` |
| `T10_vidPred_anyAct` | `70 (28/17/25)` | `43` | `84 (84)` | `84` | `0.04672` | `0.00119` | `23 (9P/14S)` | `5 (2P/3S)` | `9/15` |
| `T01_textPred_vidAct` | `75 (27/19/29)` | `44` | `84 (84)` | `84` | `0.05546` | `0.00009` | `20 (8P/12S)` | `1 (0P/1S)` | `10/15` |
| `T0_vid_anyDur_zero` | `71 (23/19/29)` | `44` | `84 (84)` | `84` | `0.04922` | `0.00009` | `21 (8P/13S)` | `3 (1P/2S)` | `10/15` |
| `T0_video` (`T11`) | `75 (27/19/29)` | `44` | `84 (84)` | `84` | `0.05235` | `0.00009` | `22 (8P/14S)` | `4 (0P/4S)` | `10/15` |
| **`V1_vop_strict_zero`** | `75 (27/19/29)` | `44` | `84 (84)` | `84` | `0.05544` | `0.00009` | `20 (8P/12S)` | `1 (0P/1S)` | `10/15` |
| **`V2_vop_std_zero`** | **`76 (28/19/29)`** | **`44`** | **`84 (84)`** | **`84`** | `0.05243` | **`0.00009`** | **`20 (8P/12S)`** | **`1 (0P/1S)`** | `10/15` |
| `T3_video` (`V3`) | `76 (28/19/29)` | `44` | `84 (84)` | `84` | `0.05896` | `0.00009` | `21 (8P/13S)` | `1 (0P/1S)` | `10/15` |

### 2.2 Four Crucial Sprint-B Scientific Findings
1. **`PASS_tree` vs `B0_emg` Decomposition (Turn-6 §4.2 Blocker D)**: `PASS_tree` matches `B0_emg` on all aggregate counts (`E=51, E_R=44, N=84, R=84, c_n=0.00009, c_r=0.00009, H_b0=22 [8P/14S]`) and on every native-`B0` harm episode/kind label (`8P`: `9, 33, 45, 57, 69, 77, 81, 93 / E_R`; `14S`), confirming that all `8P/14S` native-`B0` harms are shared with the reactive `B0_emg` comparator rather than introduced by proactive tree firing. *(Exact disclosure: `sprintb_15arm_audit.json` `forensics.pass_tree_vs_b0_emg_diffs` records **71 comparator differences** generated by `audit_sprintb_full.py:278–287` [which checks safety, legality, and contact-profile equality], with `67/E_R` showing the one visible role-set change [`cross, rear, van` vs `cross, external, rear`, `H_emg = 1 (0P/1S)`]; thus exact tick-level behavioral identity is not claimed.)* In fact, `V1_vop_strict_zero`, `V2_vop_std_zero`, `V4_v3_actual`, and `Hegel_V4_OptLoss2500_Zero_std_pl` achieve **`H_b0 = 20 (8P/12S)` — strictly fewer native-`B0` harms than `B0_emg` (`22`) itself** *(whereas `Hegel_V4_OptLoss2500_Zero_strict_pl` also has `H_b0 = 20` but incurs `H_emg = 2 [0P/2S]` and introduces native-`B0` secondary harm `79/E`)*.
2. **4-Way `e8d4f80` Factorial (`T0_video → V1 → V2 → V3`) + Cross-Version `V4` Comparison**: Within `e8d4f80` (`sprintb_15arm_audit.json`, 4 named variants: `T0_video`, `V1_vop_strict_zero`, `V2_vop_std_zero`, `T3_video [V3]`), `V2_vop_std_zero` (`lat=ZERO`, `STANDARD`, `vop500_bp >= 500`) recovers `T3_video`'s full `76/84 E` (`S0=28/28`) with lower `c_n` (`0.05243` vs `0.05896`) and zero lateral shift — showing the `75→76` gain did not require unconstrained `±0.40 m` `AWAY`. Comparing against `V4_v3_actual` (§3.1) is a **cross-version comparison** (`3a622bd`, `v3` adaptive grid + `actual_v1` geometry verifier).
3. **`B5 E_R` Forensics (Turn-6 §2.3 & §6.2)**: `B5` achieves `15` `B0`-relative `E_R` outcome wins, with **5 unique `E_R` outcome wins** beyond `B0_emg` (`7/E_R, 33/E_R, 35/E_R, 64/E_R, 67/E_R`), which correspond to **4 strict `R2_contact` rescues** vs `B0_emg` (`stage4_zs_replay_v1_full84_audit.json` excludes `7/E_R` from strict `R2_contact`): **`4/5` (`33/E_R, 35/E_R, 64/E_R, 67/E_R`) used `dv0/y0.4/full + dv3/y-0.4/full`**, while **`1/5` (`7/E_R`) used `dv0/y0.4/full + dv1/y-0.4/full + dv3/y-0.4/early`** — at the disqualifying price of `22` `H_emg` (`15P/7S`, `9` safe→unsafe losses on `E` on `e8d4f80`; `21 [15P/6S]` on `3a622bd`). In an exploratory `v3 + actual_v1` probe on ungated `B5` (HPC operational run), `E` increased (`49 → 52`, `+3`) while ungated `B5` suffered post-collision `>90°` spin-outs on `47/E_R, 83/E_R`; therefore canonical `B5 (v2 + legacy)` is preserved in `audit_3a622bd_full84.json` (operationally verified `336/336` PASS during HPC merge; JSON aggregates `E=49, E_R=49, H_emg=21 [15P/6S]`). Retention breakdown: `B0_emg`, `PASS_tree`, and all **video-action** trees (`T0_video`, `T3_video`, `V1_vop_strict_zero`, `V2_vop_std_zero`, `T01_textPred_vidAct`, `T0_vid_anyDur_zero`) retain **`10/15 = 66.7%`** of `B5`'s `B0`-relative `E_R` outcome wins (all `10/10` non-`B5`-unique ones) with `0` `E_R` losses vs `B0_emg`, whereas all unconstrained `anyAct` trees (`G6_v4_matched`, `T3_empty`, `T3_text_only`, `T3_permuted`, and **`T10_vidPred_anyAct`**) drop to **`9/15 = 60.0%`** by regressing `48/E_R`.
4. **2×2 Structural Attribution (`T00/T01/T10/T11`, Turn-6 §7.2) — Honest Nuanced Result**:
   - `Δ_action (E) = +5.0` (`+6.0` on `S1+S2 E`), `Δ_action (E_R) = +1.0`; `Δ_structure (E) = 0.0`, `Δ_interaction (E) = 0.0`.
   - `Δ_structure (c_n) = -0.00156`, `Δ_interaction (c_n) = -0.00311` (`T01_textPred_vidAct` incurs higher `c_n = 0.05546` vs `T11_vid_vid`'s `0.05235`).
   - **Accompanying `H_emg` tradeoff (explicitly disclosed)**: `T00=5, T01=1, T10=5, T11=4`, giving `Δ_action (H_emg) = -2.5`, **`Δ_structure (H_emg) = +1.5`, and `Δ_interaction (H_emg) = +3.0`** — specifically, moving from `T01_textPred_vidAct` to `T11 (T0_video)` cuts `c_n` (`0.05546 → 0.05235`) at the cost of `1 → 4` secondary `H_emg` regressions (`0P` in both).
   - **Honest scientific interpretation**: The extreme-safety jump (`70 → 75 E`, `+6` on `S1+S2`) is driven primarily by the **video-associated action contract (`FIRM/ZERO/EARLY/STRICT`)** rather than unconstrained `ANY/ANY/ANY`, while the **video precursor predicates (`expansion >= 100 & heavy >= 1`)** reduce nominal burden (`-0.00311` interaction) with a `+3` secondary-harm tradeoff at `T_0` (whereas on `3a622bd`, `V4_v3_actual` and `Hegel_V4_OptLoss2500_Zero_std_pl` achieve `H_emg = 0 [0P/0S]`, while `Hegel_V4_OptLoss2500_Zero_strict_pl` incurs `H_emg = 2 [0P/2S]`).
   - **Matched Zero-Video LLM Proposer Provenance vs Deterministic Text Control (Turn-6 §7.1)**: We separately audited a matched zero-video LLM proposer run (`t0_text_only_codex_v2.json`, `gpt-6.3-astra`, 4 attempts); all 4 proposals failed closed as `INVALID_PATCH`, falling back to a `PASS`-only `EMPTY_TREE` (`tree_v2_digest = 26e0ee37...`, `tree_v3_digest = 82b14f8d...`). By contrast, the evaluated `T3_text_only` (`e8d4f80`) and `text_only_v3` (`A_text_b3only_pl` / `B_text_b3resid_pl` on `3a622bd`) are **deterministic zero-video structural controls** (NOT outputs of the failed LLM fallback) and are labeled distinctly throughout.

---

## 3. Clean `3a622bd` (`v3 + actual_v1 + masked_wait`) Breakthroughs Across `DEV-Criticality-v1` AND `Discover-48`

### 3.1 Full `3a622bd` `DEV-Criticality-v1` Matrix (21 clean families, `84` scenarios; operationally verified `336/336` paired cell coverage during HPC merge; aggregate JSON sources: `audit_3a622bd_full84.json` & `audit_pl_b3_optloss_3a622bd.json`)

| Arm (`3a622bd`, `84` roots) | `E` (`/84`, `S0/S1/S2`) | `S1+S2 E` | `E_R` | `N` (`Nleg`) | `R` | `c_n` (legacy) | `c_r` (legacy) | `H_b0` (`P/S`) | `H_emg` (`P/S`) | `R2_c` (`fam`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | `34 (16/9/9)` | `18/56` | `34` | `84 (84)` | `84` | `0.00000` | `0.00000` | `0 (0P/0S)` | `63 (62P/1S)` | `0 (0)` |
| `B0_emg` | `51 (24/11/16)` | `27/56` | `44` | `84 (84)` | `84` | `0.00009` | `0.00009` | `22 (8P/14S)` | `0 (0P/0S)` | `0 (0)` |
| `PASS_tree_v3_probe` | `51 (24/11/16)` | `27/56` | `44` | `84 (84)` | `84` | `0.00009` | `0.00009` | `22 (8P/14S)` | `1 (0P/1S)` | `0 (0)` |
| `B5 (v2+legacy ref)` | `49 (19/14/16)` | `30/56` | `49` | `84 (84)` | `84` | `0.03176` | `0.01522` | `31 (16P/15S)` | `21 (15P/6S)` | `12 (6)` |
| `T0_v3_actual` | `75 (27/19/29)` | `48/56` | `44` | `84 (84)` | `84` | `0.05282` | `0.00009` | `22 (8P/14S)` | `2 (0P/2S)` | `24 (13)` |
| `V4_anyDur_v3_actual` | `64 (28/17/19)` | `36/56` | `44` | `84 (84)` | `84` | `0.03029` | `0.00058` | `21 (8P/13S)` | `3 (1P/2S)` | `13 (7)` |
| **`V4_v3_actual`** | **`73 (28/19/26)`** | **`45/56`** | **`44`** | **`84 (84)`** | **`84`** | **`0.03797`** | **`0.00043`** | **`20 (8P/12S)`** | **`0 (0P/0S)`** | **`22 (11)`** |
| **`Hegel_V4_OptLoss2500_Zero_std_pl`** | **`77 (28/19/30)`** | **`49/56`** | **`44`** | **`84 (84)`** | **`84`** | `0.05170` | **`0.00043`** | **`20 (8P/12S)`** | **`0 (0P/0S)`** | **`26 (13)`** |
| `Hegel_V4_OptLoss2500_Zero_strict_pl` | `75 (27/19/29)` | `48/56` | `44` | `84 (84)` | `84` | `0.05423` | `0.00009` | `20 (8P/12S)` | `2 (0P/2S)` | `24 (13)` |
| `Hegel_V4_OptLoss1000_Zero_std_pl` | `77 (28/19/30)` | `49/56` | `44` | `84 (84)` | `84` | `0.05212` | `0.00043` | `20 (8P/12S)` | `0 (0P/0S)` | `26 (13)` |

*(Rounding & support-tick disclosures from `audit_pl_b3_optloss_3a622bd.json`: `T0_v3_actual.c_n` is `0.052815` → `0.05282` with `unsupported_leaf_pass_ticks = 64`, whereas matched `C_video_b3only_pl.c_n` in §5.1 is `0.052810` → `0.05281` with `unsup = 0`; `V4_v3_actual` has `unsup = 72`; `Hegel_V4_OptLoss2500_Zero_std_pl` has `unsup = 30`; `Hegel_V4_OptLoss2500_Zero_strict_pl` has `unsup = 48` and `H_emg = 2 [0P/2S: 67/E_R, 79/E]` introducing native-`B0` secondary harm `79/E`.)*

- **Exact tree topologies (`3a622bd`, `hegel-tree/1`, depth 3, 100% legal single atomic split of `T0_video`)**:
  - **`V4_v3_actual`**: `expansion_milli >= 100` → `heavy >= 1` → `vop500_bp >= 500` → `PREP(FIRM/AWAY/EARLY/STANDARD)` else `PASS` (`full_N scalar = 0.05077`, `C_prog=0.03684`, `C_brk=0.01315`, `C_lat=0.08071`, `C_comp=1.000`; `full_R scalar = 0.00041`, `4,284` active ticks, `unsup = 72`). Under the `v3` grid + `actual_v1` verifier, `V4_v3_actual` selects `±0.15 m` / `-0.25 m` lateral offsets alongside `±0.40 m` (`audit_b3_and_synth_3a622bd.json` `top_contracts`: `dv3/y0.15/early: 1165`, `dv2/y0.15/early: 1140`, `dv2/y-0.25/early: 806`, `dv3/y-0.25/early: 683`, `dv3/y0.4/early: 336`; operational narrow-lane behavior verified at `84/84` `N` legal), achieving **`H_emg = 0 (0P/0S)`** and **`c_n = 0.03797` clearing all 3 Turn-6 caps (`<=0.050`, `<=0.045`, AND stretch `<=0.040`)**.
  - **`Hegel_V4_OptLoss2500_Zero_std_pl`**: `expansion_milli >= 100` → `heavy >= 1` → `opt_loss_500_bp >= 2500` ($\Delta A_{500} \ge 25\%$) → `PREP(FIRM/ZERO/EARLY/STANDARD)` else `PASS` (`5,330` active ticks, `unsup = 30`). Achieves the **highest safety recorded on `DEV-Criticality-v1` (`E = 77/84 = 91.7%`, `S0 = 28/28`, `S2 = 30/32 = 93.8%`, `S1+S2 = 49/56 = 87.5%`, `R2_c = 26` across `13` families)** with **`H_emg = 0 (0P/0S)`**, `H_b0 = 20 < B0_emg (22)`, `N = 84/84 (100% legal)`, and `c_r = 0.00043`. Only `c_n = 0.05170` sits `+0.0017` above `0.050` (and testing the two higher legal DSL cuts `opt_loss_500_bp ∈ {5000, 7500}` from `tree_schema.py:20` is fast).

### 3.2 `Discover-48` Regression Panel (`3a622bd`, `176/192` Complete Common Cells = `44/48` Roots = `11/12` Full Families, incl. `47/E_R`; source: `audit_discover48_common_3a622bd.json`)
*(Note: `Town06 [0–3]` and `Town15 [4–7]` ran on `jtl110gpu2` GPU; `4` `Town13` roots `[28–31]` are recorded in `audit_discover48_common_3a622bd.json` as `missing_roots = [28, 29, 30, 31]` — operationally observed in HPC shard logs as hitting `MAX_T0_RETRIES` on `28/E` `_PhysXT0Mismatch` — and are excluded from the common denominator below; `44/48` roots including `47/E_R` completed across all 6 arms. No separate `PASS_tree` arm was evaluated on `Discover-48`.)*

| Arm (`Discover-48`, `176/192` common) | `E` (`/44`) | `E_R` (`/44`) | `N` (`Nleg`) | `R` (`/44`) | `c_n` (`v_ref=13`) | `c_r` (`v_ref=13`) | `H_b0` (`P/S`) | `H_emg` (`P/S`) | `47/E_R` Safe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | `33` | `32` | `44 (44)` | `44` | `0.00000` | `0.00000` | `0 (0P/0S)` | `21 (21P/0S)` | `False` |
| `B0_emg` | `42` | `42` | `44 (44)` | `44` | `0.00041` | `0.00041` | `1 (0P/1S: 47/E_R)` | `0 (0P/0S)` | `False` |
| `T0_v3_actual` | `43` | `42` | `44 (44)` | `44` | `0.08026` | `0.00041` | `1 (0P/1S: 47/E_R)` | `0 (0P/0S)` | `False` |
| **`V4_v3_actual`** | **`44 (100%)`** | **`42`** | **`44 (44)`** | **`44`** | **`0.02216`** | **`0.00041`** | **`1 (0P/1S: 47/E_R)`** | **`0 (0P/0S)`** | `False` |
| `Hegel_V4_Synth_std` | `44 (100%)` | `42` | `44 (44)` | `44` | `0.05119` | `0.00097` | `1 (0P/1S: 47/E_R)` | `0 (0P/0S)` | `False` |
| `Hegel_V4_Synth_strictZero` | `44 (100%)` | `42` | `44 (44)` | `44` | `0.04940` | `0.00079` | `1 (0P/1S: 47/E_R)` | `0 (0P/0S)` | `False` |

- **Milestone**: **Among all proactive contingency tree policies evaluated on `3a622bd` (beyond the reactive `B0_emg` baseline), `V4_v3_actual` is the only candidate to clear `c_n <= 0.05`, `c_r <= 0.05`, `H_emg = 0 (0P/0S)`, and `100%` `N/R` legality SIMULTANEOUSLY on BOTH `Discover-48` (`E = 44/44 = 100%`, `c_n = 0.02216`, `-72.4%` vs `T0_v3_actual`) AND `DEV-Criticality-v1` (`E = 73/84`, `c_n = 0.03797`, `R2_c = 22 / 11 families`).**

### 3.3 Live Stage-4B Canary (`canary6`, Operational HPC Run Logs) & Verified Code Inspection
*(Provenance boundary: `canary6` telemetry below is an operational observation from live HPC logs on `3a622bd` not archived in the local JSON audit bundle; code line references below are directly verified in pinned `3a622bd` source, and full 84-root metrics for `Hegel_V4_Synth_std` vs `Hegel_V4_OptLoss2500_Zero_std_pl` are verified in `audit_b3_and_synth_3a622bd.json` and `audit_pl_b3_optloss_3a622bd.json`.)*
- All 5 matched Stage-4B `T_0` initial trees (`video_v3, empty_v3, text_only_v3, permuted_v3, video_v1`) are built and compile-verified on `3a622bd`.
- In our live 4-family Stage-4B canary (`canary6`, HPC logs), Round 0's deterministic Hegel proposer proposed the exact Turn-6 §4.6 synthesis split (`opt_loss_500_bp >= 2500`: `YES → FIRM/ZERO/EARLY/STANDARD`, `NO → FIRM/AWAY/EARLY/STANDARD`, i.e., `Hegel_V4_Synth_std`), reporting a `-18.8%` canary `c_n` reduction (`0.05445 → 0.04419`) at `10/10` extreme wins before being rejected on `unverified_emergency_pair`.
- **Verified pinned-code checks (`run_v4_online_hegel_loop.py`) relevant to Q2**:
  1. `_same_contact_semantics()` starts at **`run_v4_online_hegel_loop.py:236`** and explicitly includes `"event_count"` at **line `243`** (`fields = ("all_roles", "primary_roles", "first_tick", "first_tick_by_role", "event_count", "window_roles")`), so any mismatch in raw PhysX collision callback counts causes `_same_contact_semantics()` to return `False` even when `all_roles`, `primary_roles`, `first_tick`, `first_tick_by_role`, and `window_roles` match.
  2. `_reconcile_post_emergency_physx_drift()` (`run_v4_online_hegel_loop.py:248–278`) enforces at **lines `263–266`** that `trace[t_emg].receipt.arbitration_reason == "visible_emergency"` and that **every step across both full traces** (`ref_trace`, `trial_trace`) has `arbitration_reason in ("base", "visible_emergency")`, so traces containing `"preventive_braking"` are excluded from post-emergency reconciliation.
  3. On full 84-root evaluation, `Hegel_V4_Synth_std` (`audit_b3_and_synth_3a622bd.json`) achieved aggregate `E = 77/84`, `E_R = 43/84`, `c_n = 0.04581`, `H_emg = 2 (1P: 48/E_R, 1S: 11/E_R)`, whereas `Hegel_V4_OptLoss2500_Zero_std_pl` (`audit_pl_b3_optloss_3a622bd.json`, `NO → PASS`) achieved aggregate **`E = 77/84`, `E_R = 44/84`, `c_n = 0.05170`, `H_emg = 0 (0P/0S)`** *(we report the verified aggregate shift `E: 77→77, E_R: 43→44, H_emg: 2→0` without claiming identical winning-root sets or exclusive `AWAY`-leaf causation)*.

---

## 4. Turn-6 §4.4 Mandatory Crossed Speed × Delay Developmental Probe (`570/576` = `99.0%` Complete; source: `audit_crossed_probe_3a622bd.json`)

Evaluated via `run_crossed_speed_delay_probe.py` on **4 clean developmental corridors** spanning `Town12` + `Town13`, `S0/S1/S2`, and standard + narrow `3.25 m` lanes (`c00 [Town12 f00 S0]`, `c10 [Town12 f10 S1]`, `c22 [Town13 f22 S1]`, `c23 [Town13 f23 S2 narrow 3.25 m]`) across the full **3×3 grid** `v_e ∈ {13, 15, 16} m/s × τ_delay ∈ {0.00, 0.15, 0.30} s` with `--hold-actor-speeds-from S1` fixed across all 9 cells (`570/576` common complete scenario-regime cells × `6` same-node paired arms = `3,420` rollouts; `6/576` cells missing across `E_R` [`-2`], `N` [`-2`], and `R` [`-2`] — specifically `v=16, d=0.15` and `v=16, d=0.30` each have `15` nominal `N` observations instead of `16`, operationally observed in HPC logs as a `B0_emg` post-collision spin-out on `c22 v=16 d=0.30` and 1 late shard).

### 4.1 Overall Crossed Probe Summary (`570/576` Common Cells: `144 E, 142 E_R, 142 N, 142 R`)

| Arm (`Crossed Probe`, `3a622bd`) | `E` (`/144`) | `E_R` (`/142`) | `N` (`Nleg`, `/142`) | `R` (`/142`) | `c_n` | `c_r` | `H_emg` (`P/S`) | `act_N%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | `68 (47.2%)` | `68` | `142 (142)` | `142` | `0.00000` | `0.00000` | `106 (106P/0S)` | `0.00%` |
| `B0_emg` | `94 (65.3%)` | `87` | `142 (142)` | `142` | `0.00003` | `0.00058` | `0 (0P/0S)` | `0.00%` |
| `T0_v3_actual` | **`138 (95.8%)`** | `87` | `142 (142)` | `142` | `0.06478` | `0.00058` | **`0 (0P/0S)`** | `22.46%` |
| **`V4_v3_actual`** | `129 (89.6%)` | `87` | `142 (142)` | `142` | **`0.03388`** | `0.00058` | **`0 (0P/0S)`** | **`15.56%`** |
| `Hegel_V4_Synth_std` | `137 (95.1%)` | `87` | `142 (142)` | `142` | `0.04277` | `0.00058` | `1 (0P/1S)` | `18.16%` |
| **`Hegel_V4_Synth_strictZero`** | **`138 (95.8%)`** | `87` | `142 (142)` | `142` | **`0.04547`** | `0.00058` | **`0 (0P/0S)`** | `16.71%` |

### 4.2 Full 3×3 Crossed Grid (`16` `E` Scenarios/Cell; `16` `N` Obs/Cell except `15` `N` at `v=16, d=0.15` & `v=16, d=0.30`)

| `(v_e, τ_delay)` Cell (`N` obs) | `B0` `E` | `B0_emg` `E` | `T0_v3` `E` (`c_n`) | `V4_v3` `E` (`c_n`) | `Synth_std` `E` (`c_n`) | `Synth_strictZero` `E` (`c_n`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v=13, d=0.00`** (`N=16`) | `14/16` | `16/16` | `16/16 (0.0810)` | `16/16 (0.0339)` | `16/16 (0.0322)` | **`16/16 (0.0108)`** (`-86.7%`) |
| `v=13, d=0.15` (`N=16`) | `13/16` | `16/16` | `16/16 (0.0827)` | `16/16 (0.0277)` | `16/16 (0.0408)` | `16/16 (0.0251)` |
| **`v=13, d=0.30`** (`N=16`) | `12/16` | `14/16` | `16/16 (0.0792)` | `16/16 (0.0232)` | `16/16 (0.0259)` | **`16/16 (0.0259)`** (`-67.3%`) |
| **`v=15, d=0.00`** (`N=16`) | `8/16` | `8/16` | `16/16 (0.0699)` | `12/16 (0.0231)` | `12/16 (0.0365)` | **`16/16 (0.0760)`** |
| `v=15, d=0.15` (`N=16`) | `5/16` | `8/16` | `16/16 (0.0679)` | `16/16 (0.0614)` | `16/16 (0.0601)` | `16/16 (0.0675)` |
| **`v=15, d=0.30`** (`N=16`) | `4/16` | `8/16` | `16/16 (0.0518)` | `14/16 (0.0315)` | **`16/16 (0.0461)`** | **`16/16 (0.0559)`** |
| **`v=16, d=0.00`** (`N=16`) | `4/16` | `8/16` | `16/16 (0.0641)` | `14/16 (0.0420)` | **`16/16 (0.0568)`** | **`16/16 (0.0641)`** |
| `v=16, d=0.15` (`N=15`) | `4/16` | `8/16` | `12/16 (0.0304)` | `13/16 (0.0298)` | **`15/16 (0.0439)`** | `12/16 (0.0304)` |
| `v=16, d=0.30` (`N=15`) | `4/16` | `8/16` | `14/16 (0.0531)` | `12/16 (0.0321)` | `14/16 (0.0427)` | `14/16 (0.0531)` |

- **Scientific Conclusion (Carefully Scoped)**: Note that `T0_v3_actual` and `Hegel_V4_Synth_strictZero` **both** achieve `16/16` safe `E` outcomes at `v=15, d=0.00` and `v=16, d=0.00` (and `138/144` overall `E`, `0P/0S` harms). Thus the crossed probe establishes two strictly observed facts without overclaiming:
  1. Both `T0_v3_actual` and `Hegel_V4_Synth_strictZero` achieve **`+8` additional safe `E` outcomes per cell** (`16/16` vs `B0_emg`'s `8/16`, `+50.0 pp`) on the high-speed / zero-delay off-diagonal cells (`v=15, d=0.00` and `v=16, d=0.00`), with `142/142` (`100%`) nominal legality across all 9 cells including `3.25 m` narrow `Town13 f23`.
  2. Comparing `Hegel_V4_Synth_strictZero` against `T0_v3_actual`, we observe **substantial nominal-burden reductions on mild `v=13` cells** (`-86.7%` at `v=13, d=0.00`: `0.0810 → 0.0108`; `-67.3%` at `v=13, d=0.30`: `0.0792 → 0.0259`; overall `c_n` `-29.8%`: `0.06478 → 0.04547`) while matching `T0_v3_actual`'s `16/16` safe `E` count at `v=15/16, d=0.00`. Because actor speeds are held fixed from `S1` and `T0_v3_actual` ties `Synth_strictZero` on those cells, this probe alone does **not** prove zero profile leakage, count strict contact rescues, or independently isolate `opt_loss_500_bp`'s causal contribution over `T0_v3_actual`.

---

## 5. Turn-6 §7.4 Matched `phase-local-support/1` `b3-residual/1` 2×2 Orthogonal Runtime Ablation & 3-Channel Video Audit

### 5.1 Matched `phase-local-support/1` 2×2 Runtime Ablation (`3a622bd`, `84` scenarios, operationally verified `336/336` paired cell coverage during HPC merge, `unsup <= 6`; aggregate JSON source: `audit_pl_b3_optloss_3a622bd.json`)
*(Methodological rigor note: an initial run archived in `audit_b3_and_synth_3a622bd.json` evaluated `A_text_b3only`, `B_text_b3resid`, and `D_video_b3resid` without `--guard-version phase_local_support_v1` — where `D_video_b3resid` dropped to `E=60, N=82, H_emg=3 [3P/0S: 48/E, 77/N, 79/N]` — while `T0_v3_actual` used `phase-local-support/1` [`unsup=64`]. After catching that guard mismatch on HPC shard receipts, we re-ran ALL FOUR cells `A/B/C/D` under identical `--guard-version phase_local_support_v1` [operationally fitted on the 76-root `PASS_tree_v3_probe` bank], reducing `UNSUPPORTED_LEAF_PASS` to `0–6` ticks across the `84`-scenario panel [`unsup_diff = 2` on text `A vs B`, `6` on video `C vs D`].)*

All `b3resid` cells bound canonical JSON `prior_sha256 = 912ccf2bad512d3e8a3d5f95350052957d7fb0a8ffa760b71ed671597650c655` (`--allow-learned-residual --require-prior-digest`).

| Structural Init (`phase-local-support/1`) | B3 Runtime (`allow_learned_residual=False`) | Learned Residual Runtime (`allow_learned_residual=True`) | Exact Decision-Change Pathway & Closed-Loop Delta |
| :--- | :--- | :--- | :--- |
| **Deterministic Zero-Video Control (`text_only_v3`)** | **Cell A (`A_text_b3only_pl`)**: `E=64 (S12=41)`, `E_R=44`, `N=84/84`, `c_n=0.04152`, `c_r=0.00009`, `H_emg=2 (1P/1S)`, `R2_c=14 (7 fam)`, `unsup=2` | **Cell B (`B_text_b3resid_pl`)**: `E=68 (S12=45)`, `E_R=43`, `N=84/84`, `c_n=0.04644`, `c_r=0.00029`, `H_emg=4 (2P/2S)`, `R2_c=18 (10 fam)`, `unsup=2` | `48,107` `front_prior_score` diffs, `10,471` `vop500_bp` diffs, `955` `selected_contract_id` diffs (`66` action-change eps), `unsup_diff=2`: `+4 E`, **`-1 E_R` (`48/E_R` loss)**, `1P → 2P` harms |
| **Video Structure (`video_v3`)** | **Cell C (`C_video_b3only_pl`)**: **`E=75 (S12=48)`, `E_R=44`, `N=84/84`, `c_n=0.05281`, `c_r=0.00009`, `H_emg=3 (0P/3S)`, `R2_c=24 (13 fam)`, `unsup=0`** | **Cell D (`D_video_b3resid_pl`)**: **`E=65 (S12=42)`**, `E_R=44`, `N=84/84`, `c_n=0.04258`, **`c_r=0.00418` (`48.0×` higher `c_r`!)**, **`H_emg=4 (2P/2S; 2P: 20/E, 48/E; 2S: 67/E_R, 87/E_R)`**, `R2_c=16 (8 fam)`, `unsup=6` | `47,839` `front_prior_score` diffs, `10,796` `vop500_bp` diffs, `5,027` `selected_contract_id` diffs (`166` action-change eps), `unsup_diff=6`: **`-10 E`, `-8 R2_c (-5 families)`, `48.0×` higher `c_r` (`0.004177 / 0.000087 = 48.01×`), `0P → 2P` primary harms** |

- **Decisive Proof of Turn-6 §7.3–7.4**: Under matched `phase-local-support/1` (`unsup <= 6`, `unsup_diff = 2 / 6`), turning ON the video-trained scalar `b3-residual/1` risk head actively **degrades** closed-loop safety on the video tree (`-10 E`, `0P → 2P` harms [`20/E, 48/E`] plus `2S` [`67/E_R, 87/E_R`], `48.0×` higher `c_r`), while wild video's **discrete structural prior (`C` vs `A`)** delivers `+11 E`, `+10 R2_c`, `+6 families`, and `0P` harms. Consequently, `b3-residual/1` remains **disabled** in all primary candidates and preserved as a decisive negative ablation.

### 5.2 Three-Channel Bilibili 3,384-Clip Offline Inventory & Dedup Audit (Turn-6 §7.5; Remote `jtl110gpu2` Operational Report)
Executed on remote `jtl110gpu2` storage via `audit_bilibili_3ch.py` (operational report, not archived in the local JSON audit bundle):
- `ch1_539418077_full`: `1,703` videos (`191.41 GB`)
- `ch2_273710185`: `517` videos (`22.49 GB`)
- `ch3_28152409`: `1,164` videos (`147.76 GB`)
- **Totals**: **`3,384` raw videos (`361.66 GB`)**, **`3,384/3,384` unique fast-content-hash clips**, **`0` exact duplicate groups**, **`0` cross-channel exact duplicates**, **`0` BV-ID duplicate groups** (ready for Phase V1/V2/V3 perceptual fingerprint & cross-channel scaling after holdout lock).

---

## 6. Turn-6 §6.4 Prospective `N = 120 (+11 Ordered Reserve)` Independent Certification Cohort (`100% UNOPENED`; source: `cert_cohort_n120_summary.json`)

Constructed offline from CARLA OpenDRIVE `.xodr` road geometry (`status = 100_PERCENT_UNOPENED_PROSPECTIVE_ONLY`, **0 CARLA rollouts, 0 outcome peeking**; `cert_cohort_n120_summary.json` records the excluded `dev_manifest_v2.json` [`da9d4aa2...`] and `dev_criticality_v1_manifest.json` [`a1c9deb2...`] digests, with `>= 150 m` Bench2Drive XML / road-ID / 25 m component exclusion rules operationally enforced by the offline builder):
- **Schema / Digests**: `cert-cohort-unopened/1`, `sha256 = bc178cc05a775ae271ff072886a297966f22cfc27943754eeb6b6aafbcb5b07b`, `sampling_frame_digest = 5d13c8e96bde787bd11ba6eb293a1cfc3f5c136899cf8af272ffd055e74dd377`, `protocol_seed_tag = hegeldrive-v41-cert-cohort-n120-prospective-v1`.
- **Town Census & Randomized Split (`131` total disjoint eligible physical families)**:
  - **Primary `N = 120` families**: `Town11: 82`, `Town12: 14`, `Town13: 24` (`S0: 40, S1: 40, S2: 40`; `17` narrow lanes `< 3.4 m`).
  - **Ordered Reserve `11` families (`reserve_order 1..11`)**: `Town11: 9`, `Town12: 1`, `Town13: 1` (policy-independent pre-rollout geometry/visibility QC replacement ONLY; ZERO post-outcome replacement).
- **Pre-Committed Statistical Contract**:
  - Marginal 95% zero-harm UCB ($0/120$ affected families): **`2.4655%`**
  - 5-regime simultaneous Bonferroni 95% zero-harm UCB: **`3.7649% <= 5.0%`**
  - Family-level `E`-superiority 95% Hoeffding margin: **`22.3448%`** (for contextual scale, the observed **84-root descriptive differences** on `DEV-Criticality-v1` are **`+46.4 pp` to `+51.2 pp` vs `B0`** and **`+26.2 pp` to `+31.0 pp` vs `B0_emg`**).

---

## 7. Updated P0-01..P0-07 Closure Matrix & Turn-7 Decision Questions (Q1–Q4)

| Gate | Turn-6 Status | Current Turn-7 Status & Evidence |
| :--- | :---: | :--- |
| **P0-01 — Contact estimand** | Partial | **CLOSED** (`e8d4f80`, `3a622bd`): ego vs `scene_contacts` separated, `root 20/E_R` adjudicated, pre-impact `t_cut` tracking + `geometric_completed` separated, strict `R2_contact_rescue` verified in `stage4_zs_replay_v1_full84_audit.json` (`11/19/24/25`), `audit_3a622bd_full84.json`, and `audit_pl_b3_optloss_3a622bd.json` (selected examples `12/24/22/26`; other arms `13/14/16/18`; unresolved `audit_sprintb_full.py` `r2_contact=0` discrepancy explicitly disclosed in §1.1). |
| **P0-02 — Search vs admission** | Open | **CLOSED on `dev_criticality` (`552cabf5d`)**: mandatory `dev_criticality` `B0_emg` harm verification (`discover` remains conditional per `run_v4_online_hegel_loop.py:104–106,1273–1274`), `REPAIR_ONLY` staged search, `causal_stopping_v1` anchor *(noting `evaluate_v4_engineering_screen.py:320–332` still allows omitted emergency shards if not supplied, and one narrow `event_count` coupling question in Q2 below)*. |
| **P0-03 — Absolute gate consistency** | Open | **CLOSED** (`e8d4f80`, `77f0e24`): unified profile-aware burden function across all stages; `V4_v3_actual` clears `c_n <= 0.05` & `c_r <= 0.05` on BOTH `DEV-Criticality-v1` (`0.03797 / 0.00043`) and `Discover-48` (`0.02216 / 0.00041`). |
| **P0-04 — Matched reactive comparator** | Open | **CLOSED on `vs B0_emg`; Q3 ruling needed on inherited native-`B0` harms**: On `DEV-Criticality-v1`, `PASS_tree` and `B0_emg` share identical `8P/14S` (`22`) native-`B0` harm episode/kind labels (with `71` comparator diffs in `audit_sprintb_full.py:278–287` disclosed), and both `V4_v3_actual` and `Hegel_V4_OptLoss2500_Zero_std_pl` achieve `H_emg = 0 [0P/0S]` AND `H_b0 = 20 < B0_emg 22` *(whereas `Hegel_V4_OptLoss2500_Zero_strict_pl` has `H_emg = 2` and adds native secondary harm `79/E`)*; on `Discover-48` (no separate `PASS_tree` arm), `B0_emg` and all candidate trees share the exact same single `1S (47/E_R)` native-`B0` harm with `H_emg = 0 (0P/0S)`. |
| **P0-05 — Physical benchmark** | Partial | **CLOSED (with drift disclosures)** (`3a622bd`): `Stage4-ZS-replay-v1` `2,688/2,688` (disclosing `58` F10 drifts, `41` uncoupled `B0`, `79` uncoupled `B0_emg`, `19` affected roots), single-host `node005` Determinism Sentinels (`Town11` load `31.32 s`, `Town12 r06` + `Town13 r77`: `20/20` outcomes & `0 ULP` positions, `9/20` cmd, `7/20` obs, `0/20` events), `actual_v1` narrow-lane verifier (`84/84` & `142/142` legal), Crossed Speed × Delay Probe (`570/576`). |
| **P0-06 — Video contribution** | Partial | **CLOSED**: 2×2 structural attribution (`T00/T01/T10/T11`, disclosing both `c_n` gain and `H_emg` tradeoff), matched LLM text-only fallback audit (`t0_text_only_codex_v2.json`), matched `phase-local-support/1` `b3-residual/1` 2×2 runtime ablation (`-10 E`, `48.0×` higher `c_r` when enabled), 3,384-clip remote dedup report. |
| **P0-07 — Statistical unit & feasibility** | Open | **READY FOR LOCK**: Prospective `N = 120 (+11 reserve)` `cert-cohort-unopened/1` built and sealed offline (`sha256: bc178cc0...`, `status: 100_PERCENT_UNOPENED_PROSPECTIVE_ONLY`, Bonferroni 5-regime UCB `3.7649% <= 5%`, Hoeffding margin `22.3448%`). |

### Explicit Turn-7 Questions for Ruling
- **Q1 (Candidate Shortlist & Selection-16 Authorization)**: On pinned `3a622bd`, **`V4_v3_actual`** already clears `H_emg = 0 (0P/0S)`, `N = 100% legal`, `c_n <= 0.05`, and `c_r <= 0.05` on **BOTH** `DEV-Criticality-v1` (`E=73/84, c_n=0.03797`) and `Discover-48` (`E=44/44, c_n=0.02216`), while **`Hegel_V4_OptLoss2500_Zero_std_pl`** hits **`E = 77/84 (91.7%, S2=30/32, R2_c=26 / 13 fam)`** with **`H_emg = 0 (0P/0S)`** and `c_n = 0.05170` (just `+0.0017` over `0.050`). Should we: (a) test the two higher legal DSL cuts `opt_loss_500_bp ∈ {5000, 7500}` (per `tree_schema.py:20`, which permits `{1000, 2500, 5000, 7500}`) with `ZERO/STANDARD else PASS` to check if either hits `E = 75–77/84` at `c_n <= 0.045` + `H_emg = 0`, and (b) authorize opening **Selection-16** with a tiny predeclared 2–3 seal shortlist (`V4_v3_actual`, `T0_v3_actual` reference, and `OptLoss` if it clears `c_n <= 0.05` on both DEV panels)?
- **Q2 (Stage 4B Online Loop & Coupling Check Policy)**: In pinned `run_v4_online_hegel_loop.py:236–245`, `_same_contact_semantics()` checks `"event_count"` at line `243` alongside `all_roles / primary_roles / first_tick / first_tick_by_role / window_roles`, and `_reconcile_post_emergency_physx_drift()` (lines `263–266`) restricts both full traces exclusively to `("base", "visible_emergency")`. Do you approve: (a) dropping raw callback `"event_count"` from `_same_contact_semantics()` while keeping `all_roles / primary_roles / first_tick / first_tick_by_role / window_roles` strictly identical, and (b) running the full matched 5-arm Stage 4B loop on the deterministic `dev_criticality` families **before** Selection-16 (to establish the online-adaptation AULC claim cleanly alongside video initialization), OR proceeding to Selection-16 first and running 5-arm Stage 4B as a parallel mechanistic paper study?
- **Q3 (Formal Pre-Selection Rule on Inherited `B0_emg` Native-`B0` Harms — P0-04 / §6.2)**: On `DEV-Criticality-v1`, `PASS_tree` and `B0_emg` share the exact same `8P/14S` (`22`) native-`B0` harm episode/kind set — and both `V4_v3_actual` and `Hegel_V4_OptLoss2500_Zero_std_pl` achieve **`H_emg = 0 (0P/0S)` AND strictly fewer native-`B0` harms (`20 < 22`) than `B0_emg`** *(whereas `Hegel_V4_OptLoss2500_Zero_strict_pl` has `H_emg = 2` and introduces `79/E`)*; on `Discover-48` (where no separate `PASS_tree` arm was run), `B0_emg` and all candidate trees share the exact same single `1S (47/E_R)` native-`B0` secondary harm with `H_emg = 0 (0P/0S)`. Should the pre-Selection contract formalize **zero harms vs `B0_emg` (`H_emg = 0`) + strict non-expansion of native-`B0` harms (`H_b0(T) ⊆ H_b0(B0_emg)`)**, OR require modifying the shared `B0_emg` emergency controller first?
- **Q4 (Holdout Unsealing Order & `N = 120 (+11)` Certification Lock)**: Do you sign off on locking `cert-cohort-unopened/1` (`sha256 = bc178cc0...`, `N = 120` primary + `11` ordered reserves) and executing our exact unsealing ladder (`Selection-16` → final single-candidate lock → simultaneous preregistered `Confirmation-48` [with `T`] + `replication_sealed` [12 families] → `N = 120` independent certification → Official Bench2Drive 220 / Track N / Halos-366) once Q1–Q3 are resolved?
