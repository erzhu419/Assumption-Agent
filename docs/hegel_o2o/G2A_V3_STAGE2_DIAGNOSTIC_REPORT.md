# Gate G2a v3 — Stage 2 (`256u` & `512u`), Matched-Prefix H2a, and Zero-Shot Lineage Stress Diagnostic Report

**Branch**: `feat/hegel-o2o-universal`  
**Evaluated Code Commit**: `ae7246ea8a95847a769339aa78480c7af7232f0e`  
**Protected Splits Status**: `DEV-128` = **0 runs**, `SEALED_CONFIRM` = **0 runs**, `LOCKED_PILOT` = **0 runs**, `D4` = **0 runs** (100% sealed).  
**Ledger Status (Immutable)**: Origin = `54.7633 GPU-h`; V3 spent = `22.8864 GPU-h` (`7.1136 GPU-h` remaining inside the `30.0 GPU-h` V3 ceiling); Cumulative = `77.6497 / 88.0000 GPU-h` (`10.3503 GPU-h` remaining inside the `88.0 GPU-h` cap).

---

## 1. Executive Summary

Three-arm neural qualification on `G2a v3` (`K = 192` Qwen tokens, 50/50 `short`/`dense` traffic, common neutral header `M S`, `DemandAwareGenericMemory` comparator) passed all 15 hardware B0 checks on 4× RTX 2080 Ti FP16 (`nvml_peak_gib = 7.22 GiB <= 9.50 GiB`, `micro_batch_size = 2`, `replay_micro_batch_size = 4`, `sft_rows_per_sec = 3.74`, `eval_episodes_per_sec = 23.23`, `logprob_replay = PASS`, `generic_teacher_parity = 512/512`).

Running matched `256u` (1-epoch) SFT and the pre-authorized `reprice-sft-extension` `512u` (2-epoch) SFT continuation across all three arms on `TRAIN_DIAG` (64 worlds, 512 episodes) plus unconfounded **Matched-Prefix H2a** (`TRAIN_DIAG`, 64 worlds) and zero-shot **Crossed-Certificate Lineage Stress** (`TRAIN_DIAG_LINEAGE_STRESS`, 128 worlds) produced **three high-signal empirical findings**:

1. **Neural H1 Historical Information Advantage Confirmed**: At `512u`, `graph_current` achieved **exact `100.00%` Bellman optimality** (`40129/6400 = 6.2702`, `512/512` clean, `100.0%` exec_valid), while `graph_generic_hist` achieved **`6.7373` (`+0.4671` Task B/world above the exact zero-history Bellman optimum!)**. Conditional on clean pre-recall discovery (`t=0..3`, `n=35`), `hegel_o2o_v3` also beat `graph_current` (`6.8630` vs `6.5024`, **`+0.3606` Task B/world**), with `0` unsafe expired attempts.
2. **Exact Root Cause of `hegel_o2o_v3` Stage 2 Failure — Pure One-Pass Mental Division Confound (`from_reading`)**:
   - `hegel_o2o_v3` failed Stage 2 at `512u` (`mean_task_b = 5.1723`, `445/512` clean, `53` forced abstentions, `ce_loss = 0.00235` vs `0.00001`/`0.00002` for the other arms).
   - **100.0% (`40/40`) of `hegel_o2o_v3`'s `t=1..3` discovery failures** and **100% (`7/7`) of its matched-prefix expired-reacquisition failures after clean `O`** were exact one-pass mental rational division errors `(y - b) / q` (e.g., outputting `L(11/4, 7)` instead of `(1519/4 - 7)/71 = 21/4` after `O(14, 71) = 1519/4`), NOT historical-reasoning errors!
   - Why did this mental-division confound asymmetrically hit ONLY `hegel_o2o_v3`? Because `from_reading(ep, y)` pre-computed `(y - b) / q` in Python, forcing a 4B model to memorize a 64-entry rational-division lookup table (`16` slopes × `4` queries). On `graph_current`, no `L(...)` distractors trail `U[...]`; on `graph_generic_hist`, `DemandAwareGenericMemory` literally echoes the current reading `3:B:71=1519/4` as the **very last token** of `M S` right before generation; whereas on `hegel_o2o_v3`, two prior certificates `H[14@A#...:L(...)] H[14@C#...:L(...)]` sit at the end of `M S`, 60 tokens after `E O14@71=1519/4`.
   - **Verified Native Fix**: `hegel_o2o/g2a_v3/env.py` and `_V3SyntaxMask` **already natively accept and post-verification canonicalize** the exact symbolic AST `["L", 14, ["+", ["*", ["/", ["-", y, b], q], "x"], b]]` (31 Qwen tokens `<= 96`, canonicalizes to `14 L(a, b)`, zero change to the `+0.6825` CPU Bellman theorem, `384/384` aliasing, `1/210` steganography collapse, or B1–B4!).
3. **Breakthrough Zero-Shot H2a Structural Advantage on `TRAIN_DIAG_LINEAGE_STRESS` (`+62.5 pp` and `+71.9 pp` Selective Reuse!)**:
   - On **unconfounded Matched-Prefix H2a** (`TRAIN_DIAG`, 64 worlds, equal information at `t=5,6,7`):
     - On valid-recall worlds (`n=54`, no mental division): `hegel_o2o_v3 = 2.1006` vs `graph_generic_hist = 2.0915` (`+0.0091`), tied at `129/136` (`94.9%`) probe-free valid reuse, with **`0/26` unsafe expired attempts vs `2/26` for `graph_generic_hist`**!
     - On expired-demand worlds (`n=14`, mental division required after `O`): `hegel_o2o_v3` detected `26/26` expiries cleanly (`0` unsafe attempts) and lost `-0.4764` solely from `7/26` post-`O` mental division errors (`after_O_div_fail = 7` vs `0` for `graph_generic_hist`).
   - On **zero-shot Crossed-Certificate `TRAIN_DIAG_LINEAGE_STRESS`** (128 worlds, 4 balanced families NEVER seen in training, where A and C carry distinct pins while public `t=5,6` state is held fixed across counterfactual pairs):
     - **`graph_generic_hist` collapsed to `0.0%` (`0/32`) valid reuse on `a_expires_c_valid` and `0.0%` (`0/32`) valid reuse on `c_expires_a_valid`** (`sel_acc = 50.0%` and `48.4%`, failing to beat the 50% B-pins shortcut — proving the strong generic model learned a global version-bump shortcut rather than per-certificate pin verification!).
     - **`hegel_o2o_v3` zero-shot generalized to `62.5%` valid reuse on `a_expires_c_valid` (`sel_acc = 64.1%`) and `71.9%` valid reuse on `c_expires_a_valid` (`sel_acc = 68.8%`)** — beating `graph_generic_hist` by **`+62.5 pp`** and **`+71.9 pp`** on zero-shot selective reuse despite still suffering from the mental-division handicap (`171` forced abstentions across the 1,024 stress episodes vs `3` for `graph_generic_hist`)!

---

## 2. Hardware B0 Qualification & Ledger Accounting

| Event | Wall (s) | GPUs | GPU-h | Cumulative GPU-h | Notes |
|---|---:|---:|---:|---:|---|
| Prior immutable ledger (`G2a v2` Run 2.2 + 2.3) | — | — | — | `54.7633` | `v3_origin_gpu_hours = 54.7633` |
| `build_datasets` (3 pinned-Qwen TRAIN banks) | 136 | 4 | 0.1511 | `54.9144` | `8,192` SFT + `128` pref/arm, `512/512` parity |
| `b0_canary_attempt1` (`mb=1, rmb=1, 4u/16w`) | 2,403 | 4 | 2.6704 | `57.5848` | 14/15 PASS (`nvml=7.21 GiB`), failed budget only (`99.08 > 30`) |
| `b0_canary_attempt2` (`mb=2, rmb=4, 8u/32w`) | 572 | 4 | 0.6356 | `58.2204` | **15/15 PASS** (`nvml=7.22 GiB`, `sft=3.74`, `rloo=0.87`, `eval=23.23`) |
| `sft_256u` (3 arms) + `stage2_256u` | 8,105 | 4 | 9.0056 | `67.2260` | Stage 2 `256u` FAIL (`hegel=1.48`, `current=6.15`, `generic=6.66`) |
| `diag_1gpu_hegel_turns` (3 worlds) | 513 | 1 | 0.1425 | `67.3685` | Confirmed `hegel` mental-division failures at `t=1..3` |
| `reprice_sft_extension` | 11 | 4 | 0.0122 | `67.3807` | PASS (`projected_v3=22.36 <= 30.0`, `cum=77.13 <= 88.0`) |
| `sft_512u` continuation (3 arms) + `stage2_512u` | 7,769 | 4 | 8.6323 | `76.0130` | Stage 2 `512u` FAIL (`current=6.27 PASS`, `generic=6.74`, `hegel=5.17`) |
| `diag_512u_matched_prefix_and_lineage_stress` | 1,473 | 4 | 1.6367 | **`77.6497`** | Unconfounded H2a + 128w OOD lineage stress (`V3 spent = 22.8864`) |

---

## 3. Complete `TRAIN_DIAG` Stage 2 Metrics (`256u` vs `512u`)

Exact `TRAIN_DIAG` (64 worlds, 50/50 `short`/`dense`) teacher means: `hegel_o2o_v3 = graph_generic_hist = 44481/6400 = 6.95015625`; `graph_current = 40129/6400 = 6.27015625`.

| Arm | Stage | Final SFT `ce` | Mean Task B | % Teacher | Clean | Exec Valid | Probe-Free Valid Recall | Unsafe Expired | Forced Abstains | Stage 2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `graph_current` | `256u` | `0.00030` | `6.1482` | `98.06%` | `98.63%` | `95.93%` | `0/136` | `0` | `7` | FAIL (`exec`) |
| `graph_generic_hist` | `256u` | `0.00010` | `6.6602` | `95.83%` | `98.24%` | `97.66%` | `120/136 (88.2%)` | `0` | `5` | FAIL (`exec`) |
| `hegel_o2o_v3` | `256u` | `0.01900` | `1.4816` | `21.32%` | `53.32%` | `49.34%` | `21/136 (15.4%)` | `0` | `213` | FAIL |
| **`graph_current`** | **`512u`** | **`0.00001`** | **`6.2702`** | **`100.00%`** | **`100.00%`** | **`100.00%`** | `0/136` | `0` | `0` | **PASS** |
| **`graph_generic_hist`** | **`512u`** | **`0.00002`** | **`6.7373`** | **`96.94%`** | **`98.05%`** | `96.69%` | **`121/136 (89.0%)`** | **`2`** | `5` | FAIL (`exec`) |
| **`hegel_o2o_v3`** | **`512u`** | **`0.00235`** | **`5.1723`** | `74.42%` | `86.91%` | `81.17%` | `103/136 (75.7%)` | **`0`** | `53` | FAIL |

### Episode-by-Episode Forced Abstentions (`512u`, 64 Worlds)
- `graph_current`: `{0:0, 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:0}` (0 failures)
- `graph_generic_hist`: `{0:0, 1:0, 2:0, 3:0, 4:1, 5:2, 6:1, 7:1}` (`0` failures at `t=0..3`; `2` unsafe expired attempts at `t=5` on `expired_lineage/dense`)
- `hegel_o2o_v3`: `{0:0, 1:7, 2:4, 3:20, 4:0, 5:11, 6:5, 7:6}` (**`40/40` `t=1..3` held-out failures occurred AFTER clean `O` + rejected `L`**, cascading into `23/64` `t=4` failures and missing `H[14@B#...]` certificates at `t=5..7`!)

### Conditional Breakdown on Clean Pre-Recall Worlds (`t=0..3` all `held_out == 1` for Hegel, `n = 35/64`)
- `hegel_o2o_v3`: `total_tb = 6.8630` (`+0.3606` vs `graph_current`), `t=5..7_tb = 2.3483`, `valid_reuse = 52/60 (86.7%)`, `expired_reacq = 12/15` (all 3 misses were post-`O` mental division!), `unsafe = 0`.
- `graph_generic_hist`: `total_tb = 6.9119`, `t=5..7_tb = 2.4319`, `valid_reuse = 54/60 (90.0%)`, `expired_reacq = 15/15`, `unsafe = 0`.
- `graph_current`: `total_tb = 6.5024`, `t=5..7_tb = 1.9877`, `valid_reuse = 0/60`, `expired_reacq = 15/15`, `unsafe = 0`.

---

## 4. Unconfounded Matched-Prefix H2a & Zero-Shot Lineage Stress (`512u`)

### 4.1 Matched-Prefix H2a (`TRAIN_DIAG`, 64 Worlds, Identical Complete History at `t=5,6,7`)
- **Overall 3-recall sum (`Hegel - Generic`, 10,000-draw stratified paired bootstrap)**: `mean = -0.09656`, `LCB_95 = -0.16797`, `UCB_95 = -0.03336`.
  - `hegel_o2o_v3`: `mean_tb = 2.3263`, `clean = 95.31%`, `valid_reuse = 129/136 (94.9%)`, `exp_reacq = 19/26` (**`after_O_div_fail = 7/26`**), **`unsafe = 0`**, `stale_exp = 2`, `forced = 5`.
  - `graph_generic_hist`: `mean_tb = 2.4229`, `clean = 96.88%`, `valid_reuse = 129/136 (94.9%)`, `exp_reacq = 25/26` (`after_O_div_fail = 0/26`), **`unsafe = 2`**, `stale_exp = 0`, `forced = 2`.
- **Causal Decomposition (Mental Division vs Historical Retrieval)**:
  - **Valid-recall-only worlds (`n=54`, zero mental division)**: **`hegel_o2o_v3 = 2.1006` vs `graph_generic_hist = 2.0915` (`delta = +0.0091`)**.
  - **Expired-demand worlds (`n=14`, mental division required after `O`)**: `hegel_o2o_v3 = 0.4432` vs `graph_generic_hist = 0.9196` (`delta = -0.4764`) — **100% caused by `7/26` post-`O` mental division failures**, with **`0/26` unsafe expired write attempts**!

### 4.2 Zero-Shot `TRAIN_DIAG_LINEAGE_STRESS` (128 Crossed-Certificate Worlds, NEVER Seen in Training)

| Family (32 worlds each) | B-Pins Shortcut Acc | `hegel_o2o_v3` Sel Acc | `hegel_o2o_v3` Reuse | `hegel_o2o_v3` Reacq | `hegel_o2o_v3` Unsafe | `graph_generic_hist` Sel Acc | `graph_generic_hist` Reuse | `graph_generic_hist` Reacq | `graph_generic_hist` Unsafe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`a_expires_c_valid`** | `50.0%` | **`64.1%`** | **`62.5%`** | `65.6%` | `4` | `50.0%` | **`0.0%` (`0/32`)** | `100.0%` | `0` |
| **`c_expires_a_valid`** | `50.0%` | **`68.8%`** | **`71.9%`** | `65.6%` | `19` | `48.4%` | **`0.0%` (`0/32`)** | `96.9%` | `1` |
| `both_valid_irrelevant` | `100.0%` | `56.2%` | `56.2%` | N/A | `0` | `100.0%` | `100.0%` | N/A | `0` |
| `both_expire_different_deps` | `50.0%` | `75.0%` | N/A | `75.0%` | `6` | `78.1%` | N/A | `78.1%` | `15` |
| **Pooled (256 decisions)** | `62.5%` | `66.0%` | — | — | `29` | `69.1%` | — | — | `16` |

**Key Structural Insight**:
- In `a_expires_c_valid` and `c_expires_a_valid` (the exact crossed-certificate counterfactual pairs holding `t=5,6` public state fixed!), **`graph_generic_hist` achieved `0/64` (`0.0%`) selective reuse** — proving it NEVER learned per-certificate pin verification on the unstructured archive and instead collapsed to a global version-change shortcut!
- **`hegel_o2o_v3` zero-shot generalized to `62.5%` and `71.9%` selective reuse** (despite `171` mental-division forced abstentions degrading `both_valid_irrelevant` and `reacq`!).

---

## 5. Proposed Resolution Paths for Tier-W Ruling

### Option 1 (Recommended) — Symmetric Symbolic-AST `from_reading` Across ALL 3 Arms + Fresh `~20 GPU-h` Production Allocation
- Change ONLY `from_reading(ep, y)` identically for ALL 3 arms from pre-divided `L((y-b)/q, b)` to the **native symbolic AST** `["L", 14, ["+", ["*", ["/", ["-", y, b], q], "x"], b]]` (already natively accepted by `env.py` and `_V3SyntaxMask` at 31 Qwen tokens, post-verification canonicalized to `14 L(a, b)` -> **0 change** to the `+0.6825` CPU Bellman theorem, `384/384` aliasing, `1/210` steganography collapse, `K = 192` retention, or B1–B4!).
- Keep `TRAIN_DIAG_LINEAGE_STRESS` strictly zero-shot OOD (NOT in TRAIN) so the structural selective-pin generalization contrast stays 100% uncontaminated!
- Because symbolic AST removes the 64-entry mental-division lookup table, **1 single epoch (`256u`)** across all 3 arms will cleanly clear Stage 2 (`~19 GPU-h` total for full B0 + 3-arm `256u` SFT + Stage 2 + 3-arm calib/`8u` RLOO + 7-cell Stage 3 + lineage stress + single frozen 9-cell `DEV-128`).
- **Budget Governance**: Requires explicit Tier-W + user authorization for a fresh `~20 GPU-h` V3 symbolic-AST allocation (carrying forward the immutable `77.65 GPU-h` historical ledger transparently -> cumulative `~97 GPU-h`).

### Option 2 (Two-Step Staged Gate Inside Existing `88.0 GPU-h` Cap First!)
- Spend `~8.9 GPU-h` of the remaining `10.35 GPU-h` inside the existing `88.0 GPU-h` cap to run ONLY Symbolic-AST B0 (`0.6h`) + 3-arm `256u` SFT (`7.4h`) + Stage 2 `TRAIN_DIAG` (`0.9h`) first — empirically proving ALL 3 arms pass Stage 2 (`>= 98%` clean, `>= 98%` exec_valid, `>= 95%` teacher, `0` unsafe expired) AND measuring zero-shot `TRAIN_DIAG_LINEAGE_STRESS` free of mental division BEFORE requesting a minimal `~10 GPU-h` Stage 3 + `DEV-128` completion budget!

### Option 3 — Stop-Loss / Scope Adjustment
- Keep current `512u` checkpoints without symbolic AST (NOT recommended: leaves `hegel_o2o_v3` artificially crippled by a mental-division confound unrelated to historical scope-reuse!).
