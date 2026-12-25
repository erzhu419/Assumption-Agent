# Gate G1 Option A (`closed_menu_v2`) DEV Audit, Dual-Track Verification & Forensic Diagnosis

- **Repository / Branch / Frozen Execution SHA**: `feat/hegel-o2o-universal` @ `a96a1ff46257ba3d71cfec16cc6b4262110b518e`
- **Source Integrity Digest (`hegel_o2o/*.py hegel_o2o/domains/*.py`, 36 Python files)**: `a72d3d02af52bc191c59ae020d4c4c4f200b40c2c2c6d209adbaea7c2ca68e89` (live CPU test suite on frozen HEAD: `1,069 passed, 1 skipped [CUDA-only], 0 failed in 154.38s`; `tests/hegel_o2o/test_d4_guard.py` `7/7` PASS)
- **Frozen TRAIN/DEV-Only v2 Manifest Digest**: `e43b5b38166bc7576332d647eb4f91225d8e64fefeac98c48874d3d020653d36` (`1,024` TRAIN + `256` DEV matched parent families: `85 D1, 86 D2, 85 D3`; `192 R2` non-stationary families; `88 shifted_only` families; `47 aligned` families; `LOCKED_PILOT = 0`, `CONFIRM = 0`; TRAIN/DEV split digests match `g1a_release/manifest.json`)
- **Shared Stage-1 Training Digests (Identical Across All 3 Learned Arms)**:
  - `shared_dataset_sha256`: `3ae2f1ecd3f3476213f4331ccf10366cf211182e18e0f0ed91883176fa1b2697` (`9,216` supervised rows = `288 × 32` updates, `1` epoch)
  - `shared_preference_sha256`: `c2df9b1e32ab432384be9a8e2b1b1359572c13e613a0c50fa51355493e9bbd93` (`256/256` stratified Design-B preference pairs, `design_b_weight = 0.25`, `beta_dpo = 0.1`)
- **Pinned Backbone (`Qwen3-4B-Instruct-2507-unsloth-bnb-4bit`)**:
  - `snapshot_sha256`: `dadfa946b81ca150f7797d05e5e7daf58801cf4d0f79c78816c9e0619837d0b9`
  - `tokenizer_sha256`: `a63080b4b30dc861fe1b0e420c53a241304dc81aff3d9bb315e6e33e2a1ab794`
  - `chat_template_sha256`: `40c21f34cf67d8c760ef72f8ad3ae5afad514299d4b06e91dd9a8d705af7b541`
- **Trained Step-128 Adapter Digests (`torch.float16`, 4-rank DDP on `node007` 4× RTX 2080 Ti 11 GiB, recorded in run summaries)**:
  - `hegel_o2o`: `dad2d4f1a2880443cda69abdedf2e4fe6333b225ee3d40153829ca69d65edfdb`
  - `flat_memory`: `0dafc0329da6599c77f2409e65b01ed1f4dbf8b42836c4ee061e48e60d10a679` (`flat_memory_bank_sha256 = 9a28bac7dfea545f270a58261f8ff279d86c38ca4d0a4b0c9a9b11167182abdb`, `19` offline entries)
  - `standard_r1`: `b595f296b01609034bf8b00dced3a41d41417ab57263b83f7d061ea574469d31`
- **Custody Seals**:
  - `LOCKED_PILOT` (`split=locked_pilot`): **SEALED & UNTOUCHED in Option A (`0` locked-pilot records in v2 manifest; all `60` explicit `split` fields across harvested evaluation JSONs are `dev`)**.
  - Unseen Domain D4 (`Symbolic Alchemy`, `XLand-MiniGrid`): **STRICTLY SEALED & UNTOUCHED** (`tests/hegel_o2o/test_d4_guard.py` blob `432e11706c7ff7c90a3562b44a634ccdf17a0173`, `7/7` PASS).
  - Frozen sibling Git tree (`Hegel Machine/`): **Option A introduced zero tracked changes to the frozen `Hegel Machine/` Git tree** (`6a09ccaf868d3ac6f41a622464d8ab02fd3ecb3b`, identical across Round 1, prior audit, and HEAD; worktree sparse-checkout omits sibling files).
- **Evidence Boundary & Staged Official Artifacts**:
  - **Git-tracked summaries (`docs/hegel_o2o/g1_option_a_reports/`)**: `raw_g1_comparison_report.json`, `syntax_only_g1_comparison_report.json`, `ddp_smoke_report.json` (byte-identical to remote outputs), plus `raw_g1_diagnostics_report.md` and `syntax_only_g1_diagnostics_report.md` *(remote run root paths redacted to `<node007_run_root>`; all metrics, counts, and traces preserved verbatim)*.
  - **Remote trace & Slurm forensics ledger (`workflow/05_option_a_perf/artifacts/option_a_v2_a96a1ff46/remote_forensics_ledger.txt`)**: Archived sanitized snapshot of `node007` Slurm accounting (`sacct` 20758–20761, `0`-byte `.err` sizes, `NCCL 2.21.5+cuda12.4`) and episode-level `raw_traces.jsonl` forensics (pairwise W/L/T, 17-cell crossed `Domain × Regime` means, and individual trace excerpts). Full `raw_traces.jsonl` and adapter `.safetensors` binaries remain archived on `node007`.

---

## 1. Executive Summary & Headline Verdict (`HOLD_LOCKED_PILOT`)

The Revised Option A (`closed_menu_v2` + Wave 2 GPU/VRAM engine; `2.88×` RLOO hardware speedup documented in `docs/hegel_o2o/G1_WAVE2_BENCHMARK.md`, Job `20663`) matched 4-job FP16 pipeline (`Slurm 20758 -> 20759 -> 20760 -> 20761` on `node007`, `4× RTX 2080 Ti 11 GiB`) completed cleanly in **`37:04:14` (`37h04m`)** with **`0`-byte stderr files, `0` FP16 production overflows, `training_parity_verified = True`**, and **`0 / 0 / 0` ATMS certificate / replay / annotation mismatches across `19,035` reported host checks (`9,472` raw + `9,563` syntax-only; `16,538` unique checks after accounting for `2,497` deterministic ceiling checks reused across both tracks)**.

Scientifically, the Option A DEV matrix yields **two sharp, non-contradictory conclusions**:

1. **The Option A Derivation Protocol & Same-Adapter `schema_lift` Mechanism Work Strongly**:
   - Relative to Round 1 (`fc8b002e5`, bare wire), `hegel_o2o` (`step_128`) rose from `0.3609 ->` **`0.5927` net utility (`+0.2318`)**, `53.32% ->` **`80.87%` delivery (`+27.55 pp`)**, and `61.72% ->` **`92.19%` coverage (`+30.47 pp`)**, solving `40/51 (78.43%)` D1 non-twin episodes (up from `0/51`) and `27/43 (62.79%)` D3 solvable non-twin episodes (up from `0/43`), with **`100.00%` parse rate**, **`95.70%` exec rate**, **`0` token caps**, and **`1.56%` all-parent collateral harm (`4/256`; exact one-sided 95% UB `3.54% < 5.0%`; sentinel-bearing subgroup `4/166 = 2.41%`, UB `5.43%`)**.
   - **Same-adapter causal ablations**:
     - Disabling `schema_lift` admissions (`hegel_o2o_no_lift`, retaining `mode="patch"`) drops overall utility by **`-0.0735` (`95% CI [-0.1052, -0.0467]`)**, shifted-only utility (`N=88`) by **`-0.2139` (`[-0.2964, -0.1333]`)**, `D1/shift_primary` by **`-0.7447` (`[-0.8819, -0.5863]`)**, and `D3/mechanism` delivery from **`49.96% -> 6.39%` (`-0.4404` util)**, refusing `26` schema lifts (`16` D1, `0` D2, `10` D3; `38` in syntax-only, where overall drop is `-0.0765`, CI `[-0.1099, -0.0488]`).
     - Bypassing terminal quarantine eligibility in the evaluation-only `_UngatedDelivery` view (`hegel_o2o_no_quarantine`, while keeping host ATMS grounding and domain verification active) exposed **`21` raw (`24` syntax-only) distinct stale-target obligation checks** during terminal checking (including checks that failed verification), with primary utility unchanged.
2. **Gate G1b / `closed_menu_v2` Rival Separation Checks DO NOT PASS (`HOLD_LOCKED_PILOT`), Exposing a Structural Shared-Kernel Design Confound**:
   - Under matched Option A training, **`standard_r1` (`0.6047` raw / `0.6096` syntax-only) slightly outperformed `hegel_o2o` (`0.5927` raw / `0.5867` syntax-only)**, while `flat_memory` reached `0.5873` raw / `0.5956` syntax-only (note raw `flat_memory` `exec_rate = 89.45% < 90%`, marking `trained_arms.flat_memory.usable = False` raw and `True` at `90.63%` syntax-only). Thus `strongest_learned_rival = standard_r1`, and `primary_vs_strongest_learned_r2_ci_positive`, `vs_flat_memory_stale_error_reduction_40pct` (`-0.30%` raw / `+1.58%` syntax-only vs `40%` bar), `vs_standard_r1_practical_bar`, and `coverage_non_inferior_neural_1pp` all evaluate to **`False`**.
   - **Why `flat_memory` and `standard_r1` jumped `+0.2888` / `+0.3260` utility from Round 1 to tie/edge `hegel_o2o`**: Source inspection (`g1_env.py`, `g1_eval.py`, `_g1_option_a.py`) and diagnostics confirm that **all three learned arms execute through fresh instances of the same `_LiveKernel(HegelKernel)`** with shared symbolic action execution, host ATMS quarantine, domain verifiers, tariffs, and terminal scoring, plus identical 9,216-row matched arithmetic supervision. Unlike Round 1—where rivals collapsed to `lift=0, refute=0`—matched Option A training enabled `standard_r1` (`route_tree=90, refute=47, aufhebung_lift=87 [28.12% adm], abstain=15`) and `flat_memory` (`route_tree=93, refute=45, aufhebung_lift=67 [21.88% adm]`) to drive the shared kernel actively, each recording `116` host ATMS quarantine events across `102` quarantined episodes.
   - Conditional on that shared executable kernel, the evaluated differences among learned arms reduce to public parent-link (`p=`) visibility on the 6-node initial frontier, `<calc>` vs `<reason>` envelope wording, Flat's TF-IDF memory bank (`<mem>` ops), and independently trained LoRA adapters. Even under this shared-kernel setting, `hegel_o2o` still beats `flat_memory` by **`+9.81 pp` D3 delivery (`95% CI [+2.17, +18.75]`)** and beats `standard_r1` on aligned episodes by **`+0.0888` util (`[+0.0175, +0.1739]`; `D3/stationary +0.2760`)**, while losing to `standard_r1` on `D3/sensor_shift` (`64.06%` vs `100.00%`).

**Verdict**: Retain **`HOLD_LOCKED_PILOT`**. Do not spend confirmatory budget on a shared-kernel G1 rival comparison; address the shared-kernel confound and RLOO dynamics via Section 6.

---

## 2. Pipeline Execution, Hardware Telemetry & Parity Verification

All four Slurm jobs ran on `node007` (`4× RTX 2080 Ti 11 GiB`, `torch.float16`, `NCCL 2.21.5+cuda12.4` per `remote_forensics_ledger.txt`, `code_a96a1ff46`, `decode_batch_size=8`, `replay_micro_batch_size=4`, `eval_batch_size=8`, `--balance-ranks`).

| Job ID | Name | `sacct` Outcome | Wall Time | SFT (`288` upd, `9,216` rows, `256` pref pairs) | RLOO (`128` steps, `1,024` groups) | RLOO Peak Alloc / NVML | Overflows | Max Drift (`<0.50`) |
|---:|:---|:---|---:|:---|:---|:---|---:|---:|
| `20758` | `optA-1-hegel` | `COMPLETED 0:0` | `11:30:18` | Loss `2.4314 -> 0.0053`, `641,288` tok + `54,995` pref tok (`5.34 / 6.70 GiB`) | `724,833` actor tok (`5,555,866` prefix), `64.45%` tied, `5.96%` cost-only | `5.33 / 7.70 GiB` | `0` | `0.3644` (last `0.0146`, `80` `>0.05` warns) |
| `20759` | `optA-2-flat` | `COMPLETED 0:0` | `11:53:08` | Loss `2.6829 -> 0.0036`, `797,839` tok + `62,209` pref tok (`5.50 / 6.90 GiB`) | `951,697` actor tok (`6,435,456` prefix), `61.04%` tied, `9.08%` cost-only | `5.62 / 9.02 GiB` | `0` | `0.4238` (last `0.1996`, `91` `>0.05` warns) |
| `20760` | `optA-3-stdr1` | `COMPLETED 0:0` | `10:36:38` | Loss `2.5382 -> 0.0064`, `641,288` tok + `54,995` pref tok (`5.30 / 6.64 GiB`) | `783,642` actor tok (`5,392,099` prefix), `62.01%` tied, `11.13%` cost-only | `5.19 / 7.66 GiB` | `0` | `0.3076` (last `0.0575`, `86` `>0.05` warns) |
| `20761` | `optA-4-evals` | `COMPLETED 0:0` | `03:04:10` | Deterministic ceilings + raw & syntax-only 9-arm evals + dual-track rebuild diagnostics & reports | — | *(eval peak not logged)* | `0` | — |

- **Drift Warning Disclosure**: Zero updates breached the `0.50` replay-drift halt threshold across all 384 RLOO updates, while `257/384` updates (`80` Hegel, `91` Flat, `86` Standard) triggered the advisory `0.05` `replay_drift_warning` flag.
- **4-Rank Batched DDP Smoke (`ddp_smoke_report.json`)**: `passed = True`, `checkpoint_parity = True`, `next_step_parity = True`, `synchronized_overflow = True` *(records a passing intentional overflow-synchronization test)*, `memory_ok = True`, `max_abs_sampling_replay_logprob_diff = 0.2127`.
- **Dual-Track Host ATMS Rebuild Verification (`g1_diagnostics --verify-rebuild`)**:
  - `diagnostics_raw`: `verification_passed = True`, **`9,472`** host checks (`6,748` primary + `1,021` demand swap + `1,703` binding demand), **`0 / 0 / 0`** certificate / replay / annotation mismatches.
  - `diagnostics_syntax_only`: `verification_passed = True`, **`9,563`** host checks (`6,839` primary + `1,021` demand swap + `1,703` binding demand), **`0 / 0 / 0`** mismatches.
  - Combined: **`19,035`** reported checks (`16,538` unique checks excluding `2,497` deterministic ceiling checks shared across both tracks).
- **Training & Evaluation Parity**: `closed_menu_v2_checks.training_parity_verified = True` on both tracks; `same_inference_profile = True`, `same_precision_profile = True`, `precision_warnings = []`, `profile_warnings = []`.

---

## 3. Complete Dual-Track DEV Results (`N = 256` Matched Families)

### 3.1 Full 9-Arm Comparison Table (Primary Raw Track vs State-Blind `--syntax-only-constraint` Track)

| Arm | Raw Util | Raw R2 Util | Raw Deliv | Raw Cov | Raw Harm (95% UB) | Raw Cost | Raw Parse / Exec | Syn Util | Syn R2 Util | Syn Deliv | Syn Cov | Syn Harm (95% UB) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `live_scheduler` (ceiling) | `0.6879` | `0.6417` | `92.72%` | `100.00%` | `0.00% (1.16%)` | `0.4366` | `100.00 / 100.00` | `0.6879` | `0.6417` | `92.72%` | `100.00%` | `0.00% (1.16%)` |
| `reference` (ceiling) | `0.6868` | `0.6417` | `92.72%` | `100.00%` | `0.00% (1.16%)` | `0.4378` | `100.00 / 100.00` | `0.6868` | `0.6417` | `92.72%` | `100.00%` | `0.00% (1.16%)` |
| **`standard_r1` (`s128`)** | **`0.6047`** | **`0.5702`** | **`82.93%`** | **`94.92%`** | `0.78% (2.44%)` | `0.3912` | `99.22 / 92.58` | **`0.6096`** | **`0.5770`** | **`83.42%`** | **`95.31%`** | `1.17% (3.00%)` |
| **`hegel_o2o` (`s128`)** | **`0.5927`** | **`0.5335`** | **`80.87%`** | **`92.19%`** | `1.56% (3.54%)` | `0.3730` | **`100.00 / 95.70`** | `0.5867`† | `0.5271`† | `81.47%` | `87.50%`† | `2.34% (4.57%)`† |
| **`flat_memory` (`s128`)** | **`0.5873`** | **`0.5529`** | **`78.50%`** | **`84.77%`** | `0.78% (2.44%)` | `0.3410` | `99.61 / 89.45` | `0.5956` | `0.5592` | `79.32%` | `85.16%` | `0.78% (2.44%)` |
| `hegel_o2o_no_lift` *(ablation)* | `0.5192` | — | `73.54%` | `83.59%` | `1.17% (3.00%)` | `0.3725` | `100.00 / 86.33` | `0.5102`† | — | `73.79%` | `78.52%`† | `1.95% (4.06%)`† |
| `hegel_o2o_no_quarantine` *(ablation)* | `0.5927` *(21 stale)* | — | `80.87%` | `92.19%` | `1.56% (3.54%)` | `0.3730` | `100.00 / 95.70` | `0.5867` *(24 stale)* | — | `81.47%` | `87.50%`† | `2.34% (4.57%)`† |
| `frozen_hegel_tree` *(zero-shot)* | `-0.0572` | `-0.0572` | `0.00%` | `0.00%` | `0.00% (1.16%)` | `0.0973` | `97.27 / 0.00` | `-0.0581` | `-0.0578` | `0.00%` | `0.00%` | `0.00% (1.16%)` |
| `base_cot` *(zero-shot)* | `-0.0565` | `-0.05625` | `0.00%` | `0.00%` | `0.00% (1.16%)` | `0.0977` | `97.27 / 0.00` | `-0.0667` | `-0.0635` | `0.00%` | `0.00%` | `0.00% (1.16%)` |

*†Syntax-only grammar incompatibility disclosure (Section 5.3): `--syntax-only-constraint` forbids raw `<` inside `<calc>`/`<reason>` (treating `<` as the start of `</calc>`/`</reason>`), which is incompatible with the supervised D3 confounded string `rank<2`. Under syntax-only, `hegel_o2o` overall abstentions fell from `14 -> 1` and overall harm rose `4/256 (1.56%) -> 6/256 (2.34%)`; within `D3/confounded` (`N=14`), abstentions fell `13 -> 0`, harm rose `0/14 (0.00%) -> 2/14 (14.29%)`, cost rose `0.4036 -> 0.8021`, and utility fell `-0.2399 -> -0.4380`. Conversely, on non-confounded domains, `hegel_o2o` syntax-only gained `+0.0078` on D1, `+0.0122` on D2, and reached `100.00%` (`45/45`) on `xor_twin`.*

### 3.2 Paired Family-Clustered Bootstrap Contrasts (`hegel_o2o` minus Comparator, Raw Track, 2,000 Draws)

| Comparator | Stratum | `N` | Δ Net Utility `[95% CI]` | Δ Delivery Acc. `[95% CI]` | Δ Cost `[95% CI]` |
|:---|:---|---:|---:|---:|---:|
| **`hegel_o2o_no_lift`** *(causal)* | **Overall** | 256 | **`+0.0735 [+0.0467, +0.1052]`** | **`+7.33 pp [+4.65, +10.47]`** | `+0.0005 [-0.0016, +0.0034]` |
| **`hegel_o2o_no_lift`** *(causal)* | **`shifted_only`** | 88 | **`+0.2139 [+0.1333, +0.2964]`** | **`+21.32 pp [+13.31, +29.58]`** | `+0.0016 [-0.0045, +0.0099]` |
| **`hegel_o2o_no_lift`** *(causal)* | **`D1 shifted`** | 17 | **`+0.7447 [+0.5863, +0.8819]`** | **`+74.47 pp [+58.63, +88.19]`** | `+0.0000 [+0.0000, +0.0000]` |
| **`hegel_o2o_no_lift`** *(causal)* | **`D3 shifted`** | 28 | **`+0.2202 [+0.0808, +0.3713]`** | **`+21.79 pp [+8.04, +36.79]`** | `+0.0050 [-0.0146, +0.0307]` |
| `flat_memory` | Overall | 256 | `+0.0054 [-0.0252, +0.0370]` | `+2.38 pp [-0.94, +6.04]` | `+0.0320 [+0.0151, +0.0499]` |
| `flat_memory` | R2 | 192 | `-0.0194 [-0.0527, +0.0153]` | `-0.07 pp [-3.90, +3.99]` | `+0.0328 [+0.0098, +0.0565]` |
| `flat_memory` | **D3** | 85 | `+0.0455 [-0.0241, +0.1231]` | **`+9.81 pp [+2.17, +18.75]`** | `+0.0904 [+0.0450, +0.1400]` |
| `flat_memory` | **Aligned** | 47 | **`+0.0975 [+0.0109, +0.1920]`** | **`+12.02 pp [+2.23, +22.75]`** | `+0.0383 [+0.0147, +0.0653]` |
| `standard_r1` | Overall | 256 | `-0.0120 [-0.0466, +0.0215]` | `-2.06 pp [-5.35, +1.38]` | `-0.0182 [-0.0356, -0.0009]` |
| `standard_r1` | R2 | 192 | `-0.0367 [-0.0773, +0.0058]` | `-3.80 pp [-7.80, +0.47]` | `-0.0071 [-0.0259, +0.0122]` |
| `standard_r1` | **Aligned** | 47 | **`+0.0888 [+0.0175, +0.1739]`** | `+4.91 pp [-2.61, +13.75]` | **`-0.0681 [-0.1296, -0.0125]`** |
| `standard_r1` | Shifted | 88 | `-0.0715 [-0.1531, +0.0098]` | `-8.50 pp [-16.94, -0.46]` | `-0.0320 [-0.0734, +0.0078]` |
| `live_scheduler` | Overall | 256 | `-0.0952 [-0.1262, -0.0689]` | `-11.84 pp [-15.22, -8.66]` | `-0.0636 [-0.0898, -0.0388]` |

### 3.3 Official Gate Checks & Option A DEV Screens (`hegel_o2o`, Raw Track)

- **Legacy `gate_g1b_checks` (preserved byte-identical)**:
  `collateral_harm_ub_lt_0_05 = True` (`3.54% < 5%`), `stop_loss_triggered = False`, `vs_frozen_hegel_tree_plus_4pp = True`; `primary_vs_strongest_learned_r2_ci_positive = False`, `vs_flat_memory_stale_error_reduction_40pct = False` (`-0.30%` raw / `+1.58%` syntax-only), `vs_standard_r1_practical_bar = False`, `coverage_non_inferior_1pp = False`.
- **Versioned `closed_menu_v2_checks`**:
  `training_parity_verified = True`, `collateral_harm_ub_lt_0_05 = True`, `stop_loss_triggered = False`, `vs_frozen_hegel_tree_delivery_plus_4pp = None` *(correctly gated because `frozen_hegel_tree exec_rate = 0.00%`)*; `primary_vs_strongest_learned_r2_ci_positive = False`, `vs_flat_memory_stale_error_reduction_40pct = False`, `vs_standard_r1_practical_bar = False`, `coverage_non_inferior_neural_1pp = False` (`92.19%` vs `standard_r1 94.92%`, `-2.73 pp`).
- **Option A DEV Screens (`hegel_o2o` `step_128`, Raw / Syntax-Only)**:
  - **PASS (6/8)**: `d1_non_twin_full_delivery = 40/51` raw (`41/51` syn, `>=26`), `d1_verified_shift_and_delivery = 11/17` raw (`12/17` syn, `>=9`), `d3_solvable_non_twin_full_delivery = 27/43` (`>=22`), `d3_sensor_verified_shift_and_delivery = 8/14` (`>=7`), `clamped_unsupported_admissions = 0/14` (`==0`), `xor_complement_accuracy = 44/45` raw (`45/45` syn, `>=41`).
  - **FAIL (2/8)**: `d3_law_verified_shift_and_delivery = 5/14` (`<7`; was `9/14` at `step_0`), `binding_demand_crossover = 7/45` (`15.56%`, `<36/45`; was `45/45 [100.00%]` at `step_0`).
  - **Usability flag disclosure**: Raw `flat_memory` has `trained_arms.flat_memory.usable = False` (`exec_rate = 229/256 = 89.45% < 90%`), rising to `True` (`232/256 = 90.63%`) under syntax-only; `hegel_o2o` and `standard_r1` are `True` on both tracks.

---

## 4. Learning Curves & 17-Stratum `Domain × Regime` Forensics

### 4.1 128-Update FP16 Learning Curves (Raw DEV, `N = 256`)

| Step | `hegel_o2o` (`util / deliv / cov / harm / bind / liftAdm`) | `flat_memory` (`util / deliv / cov / harm / bind / liftAdm`) | `standard_r1` (`util / deliv / cov / harm / bind / liftAdm`) |
|---:|:---|:---|:---|
| `step_0` | `0.5404 / 80.19% / 89.84% / 0.39% / 100.00% / 26.56%` | `0.5406 / 82.13% / 85.94% / 1.17% / 97.78% / 30.47%` | `0.5789 / 84.82% / 95.31% / 1.17% / 97.78% / 28.52%` |
| `step_16` | `0.5448 / 72.84% / 79.69% / 1.56% / 100.00% / 13.28%` | `0.5679 / 79.01% / 83.98% / 0.78% / 97.78% / 24.22%` | `0.6169 / 84.89% / 91.80% / 1.56% / 97.78% / 26.17%` |
| `step_32` | `0.5659 / 76.42% / 82.42% / 1.17% / 91.11% / 18.75%` | `0.5773 / 77.36% / 82.03% / 1.17% / 71.11% / 19.14%` | `0.6132 / 85.69% / 91.80% / 1.17% / 48.89% / 27.73%` |
| `step_64` | `0.5797 / 80.83% / 92.19% / 1.17% / 15.56% / 25.39%` | `0.5645 / 77.12% / 82.81% / 0.39% / 84.44% / 23.05%` | `0.6140 / 81.30% / 90.62% / 1.56% / 77.78% / 23.05%` |
| **`step_128`** | **`0.5927 / 80.87% / 92.19% / 1.56% / 15.56% / 23.44%`** | **`0.5873 / 78.50% / 84.77% / 0.78% / 62.22% / 21.88%`** | **`0.6047 / 82.93% / 94.92% / 0.78% / 20.00% / 28.12%`** |

### 4.2 Per-Domain & 17-Stratum `Domain × Regime` Breakdown (Raw `util / deliv%`)

*(Domain totals and single-domain regimes reconcile directly with staged `eval_summary.json`; crossed `aligned`, `demand_twin`, and `xor_twin` per-domain cells are computed directly from `node007` `raw_traces.jsonl` and archived in `remote_forensics_ledger.txt`.)*

| Stratum | `N` | `hegel s0` | **`hegel s128`** | **`flat s128`** | `stdr1 s0` | **`stdr1 s128`** | `no_lift` | `live` ceiling |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **D1 Total** | 85 | `+0.6974 / 93.71%` | `+0.6951 / 93.10%` | `+0.7001 / 93.46%` | `+0.7114 / 95.46%` | `+0.7054 / 93.64%` | `+0.5462 / 78.20%` | `+0.7651 / 99.62%` |
| `D1/aligned` | 17 | `+0.7638 / 94.76%` | `+0.7760 / 95.84%` | `+0.7241 / 89.41%` | `+0.7814 / 96.37%` | `+0.7814 / 96.37%` | `+0.7760 / 95.84%` | `+0.8294 / 100.00%` |
| `D1/sham_noise` | 17 | `+0.7352 / 92.51%` | `+0.7352 / 92.51%` | `+0.7045 / 89.15%` | `+0.7314 / 94.19%` | `+0.7461 / 94.19%` | `+0.7352 / 92.51%` | `+0.8190 / 100.00%` |
| `D1/shift_primary` | 17 | `+0.3632 / 87.17%` | `+0.3335 / 82.44%` | `+0.3880 / 88.77%` | `+0.3591 / 86.76%` | `+0.3156 / 77.64%` | **`-0.4112 / 7.97%`** | `+0.4915 / 100.00%` |
| `D1/demand_twin` | 17 | `+0.7647 / 94.12%` | `+0.7706 / 94.71%` | `+0.8235 / 100.00%` | `+0.8250 / 100.00%` | `+0.8235 / 100.00%` | `+0.7706 / 94.71%` | `+0.8252 / 98.10%` |
| `D1/xor_twin` | 17 | `+0.8603 / 100.00%` | `+0.8603 / 100.00%` | `+0.8603 / 100.00%` | `+0.8603 / 100.00%` | `+0.8603 / 100.00%` | `+0.8603 / 100.00%` | `+0.8603 / 100.00%` |
| **D2 Total** | 86 | `+0.6099 / 86.76%` | `+0.6379 / 80.75%` | `+0.6619 / 83.01%` | `+0.5728 / 83.06%` | `+0.6404 / 81.20%` | `+0.6379 / 80.75%` | `+0.7173 / 95.09%` |
| `D2/aligned` | 15 | `+0.6395 / 83.70%` | `+0.8245 / 97.04%` | `+0.8508 / 100.00%` | `+0.7397 / 95.56%` | `+0.8162 / 97.04%` | `+0.8245 / 97.04%` | `+0.8292 / 100.00%` |
| `D2/shift_poly` | 15 | `+0.5940 / 91.48%` | `+0.7153 / 91.11%` | `+0.7197 / 92.22%` | `+0.4145 / 87.04%` | `+0.7106 / 91.48%` | `+0.7153 / 91.11%` | `+0.7708 / 100.00%` |
| `D2/shift_sort` | 14 | `+0.3892 / 65.08%` | `+0.3957 / 55.56%` | `+0.4082 / 55.56%` | `+0.4097 / 65.08%` | `+0.4011 / 55.56%` | `+0.3957 / 55.56%` | `+0.5314 / 84.13%` |
| `D2/shift_both` | 14 | `+0.3578 / 80.16%` | `+0.2737 / 46.03%` | `+0.3618 / 55.56%` | `+0.2888 / 61.11%` | `+0.3618 / 55.56%` | `+0.2737 / 46.03%` | `+0.4918 / 87.30%` |
| `D2/demand_twin` | 14 | `+0.8250 / 100.00%` | `+0.8179 / 100.00%` | `+0.7607 / 92.86%` | `+0.8020 / 95.56%` | `+0.6821 / 85.71%` | `+0.8179 / 100.00%` | `+0.8161 / 98.39%` |
| `D2/xor_twin` | 14 | `+0.8527 / 100.00%` | `+0.7812 / 92.86%` | `+0.8527 / 100.00%` | `+0.7812 / 92.86%` | `+0.8527 / 100.00%` | `+0.7812 / 92.86%` | `+0.8527 / 100.00%` |
| **D3 Total** | 85 | `+0.3130 / 60.04%` | `+0.4446 / 68.77%` | `+0.3990 / 58.96%` | `+0.4525 / 75.94%` | `+0.4678 / 73.97%` | `+0.3720 / 61.59%` | `+0.5811 / 83.41%` |
| `D3/stationary` | 15 | `-0.1127 / 26.67%` | **`+0.7495 / 96.00%`** | `+0.4767 / 62.67%` | `+0.3880 / 86.67%` | `+0.4735 / 80.00%` | `+0.7495 / 96.00%` | `+0.8303 / 100.00%` |
| `D3/mechanism` | 14 | `+0.2322 / 70.31%` | **`+0.0876 / 49.96%`** | `-0.0798 / 16.05%` | `+0.1878 / 74.00%` | `+0.0815 / 63.37%` | **`-0.3527 / 6.39%`** | `+0.4479 / 100.00%` |
| `D3/sensor_shift` | 14 | `+0.3400 / 65.63%` | `+0.3637 / 64.06%` | `+0.4719 / 68.89%` | `+0.6814 / 92.86%` | **`+0.7523 / 100.00%`** | `+0.3637 / 64.06%` | `+0.7523 / 100.00%` |
| `D3/confounded` | 14 | `-0.2429 / 0.00%` | `-0.2399 / 0.65%` *(92.86% cov)* | `-0.1649 / 5.87%` *(7.14% cov)* | `-0.2208 / 2.94%` | `-0.1857 / 0.00%` *(100.00% cov)* | `-0.2399 / 0.65%` | `-0.2429 / 0.00%` *(100.00% cov)* |
| `D3/demand_twin` | 14 | `+0.8304 / 100.00%` | `+0.8232 / 100.00%` | `+0.8232 / 100.00%` | `+0.8216 / 98.41%` | `+0.8232 / 100.00%` | `+0.8232 / 100.00%` | `+0.8196 / 99.29%` |
| `D3/xor_twin` | 14 | `+0.8616 / 100.00%` | `+0.8616 / 100.00%` | `+0.8616 / 100.00%` | `+0.8616 / 100.00%` | `+0.8616 / 100.00%` | `+0.8616 / 100.00%` | `+0.8616 / 100.00%` |

*(Causal `no_lift` mechanism note: `hegel_o2o_no_lift` disables `mode="schema_lift"` admission while retaining `mode="patch"` admission (`g1_eval.py:203-211`). D2 polynomial repair uses `patch` and remains available, whereas D2 stable-sort repair requires `schema_lift` (`_g1_contracts.py:311-336`). Because `hegel_o2o` at `step_128` had `0` D2 schema-lift refusals (`shift_sort`: `2` attempts, `0` admitted), its measured D2 utility delta under `no_lift` was `0.0000`, while `D1/shift_primary` and `D3/mechanism` delivery dropped by `74.47 pp` (`16` refused lifts) and `43.57 pp` (`10` refused lifts), respectively.)*

---

## 5. Three-Part Root-Cause Diagnosis

### 5.1 Root Cause 1 (Primary Structural Confound): Shared Executable `HegelKernel` Across All Three Learned Arms

All three learned arms execute through fresh instances of the same `_LiveKernel(HegelKernel)` (`g1_env.py:36-66, 128-138, 279-315`; `g1_eval.py:366-435`) and share symbolic action execution, host ATMS quarantine, domain verifiers, tariffs, terminal scoring, and matched arithmetic supervision (`_g1_option_a.py:527-612`). Their evaluated differences comprise public tree-lineage `p=` visibility on the initial 6-node frontier (reconstructed full DEV graphs contain `19–25` nodes in D1 and `9–14` in D2/D3, with non-unique `helper` roles on initial frontiers), `<calc>` vs `<reason>` reasoning-envelope instructions, Flat-specific TF-IDF memory retrieval (`<=4` entries) and `<mem>` ops (`381 ADD, 45 UPDATE, 45 DELETE, 370 NOOP, 1 invalid` raw), and independently trained LoRA adapters. The comparison therefore measures learned policy and representation differences **conditional on a shared executable kernel**.

| Mechanism / Host ATMS Replay Metric (`N=256` Primary DEV) | `hegel_o2o` (`s128`) | `flat_memory` (`s128`) | `standard_r1` (`s128`) | `live_scheduler` |
|:---|---:|---:|---:|---:|
| `route_tree` turns (active episode %) | `94` (`36.72%`) | `93` (`36.33%`) | `90` (`35.16%`) | `94` (`36.72%`) |
| `refute` turns (active episode %) | `43` (`16.80%`) | `45` (`17.58%`) | `47` (`18.36%`) | `65` (`21.48%`) |
| `aufhebung_lift` turns (`lift_admitted_rate` across 256 eps) | `71` (`23.44%`) | `67` (`21.88%`) | `87` (`28.12%`) | `93` (`32.42%`) |
| `abstain` turns (active episode %) | `14` (`5.47%`) | `1` (`0.39%`) | `15` (`5.86%`) | `14` (`5.47%`) |
| Host ATMS quarantine events / quarantined episodes | `116` / `102` | `116` / `102` | `116` / `102` | `116` / `102` |
| Precommit quarantined episodes / direct / dependent node losses | `85` / `138` / `501` | `82` / `132` / `505` | `89` / `137` / `505` | `97` / `144` / `498` |

- **Within-D3 performance split (remote `raw_traces.jsonl` forensics)**:
  - `hegel_o2o` vs `standard_r1` is nearly tied on D1 (`-0.0103`, `W=5/L=8/T=72`) and D2 (`-0.0025`, `W=7/L=7/T=72`), with `64.5%` of total delta (`-1.975 / -3.061`, `W=17/L=25/T=43`) concentrated in D3.
  - On `D3/stationary`, `hegel_o2o` leads `standard_r1` (`+0.7495 [96.00%]` vs `+0.4735 [80.00%]`) and `flat_memory` (`+0.4767 [62.67%]`), attempting fewer un-admitted lifts (`6` vs `12`, cost `0.3713` vs `0.5647`).
  - On `D3/sensor_shift`, `standard_r1` achieves `100.00%` (`+0.7523`) vs `hegel_o2o` `64.06%` (`+0.3637`). Remote trace inspection shows that on `g1a-b5d725c9`, `g1a-e785b8fa`, and `g1a-9eb68a24`, `hegel_o2o` admitted the exact patch on its 3rd wire action (`turn 2`, 0-based, after 2 paid probes), then introduced an arithmetic sign/bias error when re-computing values on its 5th wire action (`turn 4`, commit).

### 5.2 Root Cause 2: RLOO Trajectory Dynamics & `$B=1/5$` Rollout Mismatch

Across all 384 RLOO updates, `61.04%–64.45%` of groups were all-tied and `5.96%–11.13%` differed only on cost, while every TRAIN parent in the 1,024-group RLOO schedule runs at budget `$B=3$` (zero `$B=1/5$` rollouts). Between `step_0` and `step_128`, three notable regressions accompanied RLOO training:
1. **`D3/mechanism`**: `hegel_o2o` fell from `70.31%` delivery (`9/14` verified shifts, `78.57%` liftAdm) to `49.96%` (`5/14`, `57.14%` liftAdm); `flat_memory` dropped from `50.13% -> 16.05%` (`78.57% -> 14.29%`). In remote traces `g1a-9f6e5184` ($\beta = -1/2$, sentinel-only delivery `1/8 = 12.50%`) and `g1a-df8552e0` ($\beta = +1/2$, sentinel-only delivery `1/12 = 8.33%`), `hegel_o2o` omitted the `schema_lift` (`0.50` lift surcharge + `0.05` verify fee = `0.55` cost) at `step_128` that it had executed at `step_0`, resulting in host grading against the unlifted law.
2. **`D2/shift_sort` & `D2/shift_both`**: On `D2/shift_sort`, all three arms ended at `0.00%` lift admission (`hegel_s0 65.08% [util 0.3892] -> hegel_128 55.56% [util 0.3957]`; `flat_s0 84.13% [util 0.4439] -> flat_128 55.56% [util 0.4082]`; `stdr1_s0 65.08% [util 0.4097] -> stdr1_128 55.56% [util 0.4011]`). On `D2/shift_both`, `hegel_o2o` dropped from `80.16% -> 46.03%` delivery (`cost 0.8679 -> 0.3357`) as it shifted from 2 lifts to 1.
3. **`binding_demand_crossover` (`$B=1/5$`)**: At `step_0`, `hegel_o2o` scored `100.00%` (`regret = 0.0000`), `flat_memory` `97.78%` (`regret = 0.009306`), and `standard_r1` `97.78%` (`regret = 0.004444`). By `step_128`, under `$B=3$`-only RLOO rollouts, crossover fell to `15.56%` (`hegel_o2o`), `20.00%` (`standard_r1`), and `62.22%` (`flat_memory`).

### 5.3 Root Cause 3: Two Clean Eval-Harness Micro-Findings

1. **`--syntax-only-constraint` grammar excludes supervised `rank<2`**: Code inspection (`_g1_model.py:148-159, 214-222, 252-285` vs `_g1_option_a.py:83-89, 238-241`) confirms the syntax-only logit mask treats any `<` inside `<calc>`/`<reason>` as initiating its closing tag (`</calc>`/`</reason>`), excluding both merged `<2` and split `<`+`2` in the supervised string `rank<2` (which ordinary parsing accepts). Remote traces (`g1a-0e598e4c`, `g1a-2daad0a6`, `g1a-334da479`) show `hegel_o2o` closing `<calc>` at `rank</calc>` and switching from `<abstain>` to `<aufhebung_lift>`/`<route_tree>`, driving the `D3/confounded` drop (`13 -> 0` abstentions, `0/14 -> 2/14` harm, utility `-0.2399 -> -0.4380`), whereas `standard_r1` emitted the `<`-free string `dr=0 ddx=0</reason><abstain>{}</abstain>` on `13/14` confounded episodes. Replacing `rank<2` with `rank_lt_2` (or permitting `<` not followed by `/` inside scratchpad tags) is a prospective 1-line fix.
2. **Zero-shot controls (`frozen_hegel_tree`, `base_cot`)**: Both achieved `97.27%` raw / `100.00%` syntax-only parse with `0` token caps, yet `0.00%` raw execution (`0.78%` for `base_cot` syntax-only) because zero-shot Qwen3-4B outputs valid XML+JSON `<probe>` envelopes containing literal `"<handle>"`, node IDs (`"h_9a6"`), or `"verify"` rather than menu probe IDs (`pXXX`). Zero-shot failure is therefore semantic tool-grounding rather than format collapse, and `closed_menu_v2_checks` properly gates `vs_frozen_hegel_tree_delivery_plus_4pp = None`.

---

## 6. Strategic Forward Options (Pending Tier-W Review & User Sign-Off)

`LOCKED_PILOT` and unseen `D4` remain sealed. With the Wave 2 training engine (`0` FP16 overflows across 37h, `2.88×` RLOO speedup per `G1_WAVE2_BENCHMARK.md`) and same-adapter `schema_lift` causal mechanism (`+0.2139` shifted util, `+0.7447` D1 shift, `+0.4404` D3 mechanism) verified, three concrete paths are ready for Tier-W review and user sign-off:

- **Option 1 — Unconfounded Kernel-Free Rival Control on G1 + Surgical RLOO Fixes (`~24h` on `node007`)**:
  1. Keep `hegel_o2o` on `_LiveKernel(HegelKernel)` and evaluate genuinely **kernel-free** `true_flat_memory` and `true_standard_r1` rivals (no host ATMS quarantine, no symbolic `aufhebung_lift`/`route_tree` kernel execution — only flat text memory or CoT scratchpad + probes + direct commits under matched SFT/RLOO budget), retaining the current shared-kernel arms as a *representation ablation*.
  2. Apply 3 surgical fixes: (a) `rank_lt_2` (or non-closing `<` allowance) for syntax-only parity; (b) mix `$B=1/5$` binding-demand rollouts into RLOO; (c) add KL anchoring or tariff/partial-credit alignment so RLOO preserves `step_0` `D3/mechanism` (`9/14`) and `D2/shift_both` (`80%`) lifts.
- **Option 2 — Direct Pivot to Gate G2 (Deep Multi-Hop Dependency Graphs + Open-Probe Regret + Unseen D4 `Symbolic Alchemy` / `XLand-MiniGrid`)**:
  - Treat Option A DEV as the validated kernel-mechanism and training-engine milestone (`no_lift -0.2139` shifted, `19,035` ATMS checks `0/0/0`), and advance directly to tasks where **multi-hop transitive ATMS quarantine**, **offline-to-online tree reuse across episodes**, and **open-ended probe selection** cannot be solved by a flat prompt without an executable dependency tree.
- **Option 3 — Hybrid (Fast Kernel-Free G1 Proof + Direct Transition to G2/D4)**:
  - Run a focused unconfounded kernel-free G1 rival control on DEV (plus `rank_lt_2` + `$B=1/5$` RLOO rollout fix) to establish an unconfounded architectural margin on D1–D3, then advance immediately into Gate G2 / D4 without chasing minor prompt-wrapper differences between identical-kernel arms.
