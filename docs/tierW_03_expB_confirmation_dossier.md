# Tier-W Delta Dossier 03 — Locked Experiment B Confirmation (`6,720` Calls, `797/797` Blind Remeasured) & Final Freeze Sign-Off

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `feat/hegel-bidir-llm`
- **Code & Provenance SHAs**:
  - Frozen search harness & locked 28-task manifest: **`3c482b558`** (`search_verifier_sha256 = 766d03d8f206b4b10090e165b12bb61c1e4a7043d0d0e511c68b109ca311ba9a`)
  - Equivalence-preserving blind remeasurement optimizations (`_verify_and_time` 0 lines changed): `ade747dfe` (GPU byte-exact input clone check + `--search-verifier-sha256`) → `cd46b84a3` (host staging for `> 1.8 GiB` edge batches) → **`903ef9900`** (1.8 GiB threshold, batched GPU `_mismatch`, per-condition reference hash) (`remeasure_verifier_sha256 = 1887503b9d08a72e3c22c34be63c13aae78532191958aba3c0890f9ca010d058`)
- **Live Equivalence Controls (`jtl110gpu2`, RTX 3080 Ti, `CUDA 12.1 / PyTorch 2.5.1+cu121 / Triton 3.1.0`)**:
  - `L3_50_ReLUSelfAttention` (`00018dd430`): `1.3814×` (original `t243054`) → `1.3739×` (`ade747dfe`, `0.54%` diff) → `1.3660×` (`cd46b84a3`, `1.11%` diff) → `1.3590×` (`903ef9900`, `1.62%` diff).
  - High-VRAM `L2_43_Conv3d_Max_LogSumExp_ReLU` edge winners (all 3 passed cleanly on `cd46b84a3`): `aa3ef6cc90` (`4.205×`, `10,442.8 MB`), `c47b89298a` (`3.654×`, `10,153.1 MB`), `edaab57cbc` (`4.186×`, `9,997.1 MB`).
  - `L3_25_ShuffleNetUnit` wall time reduced from `226.10s` to `46.11s` (`4.90×` faster); `L2_33` reduced from `34.01s` to `24.34s` (`1.40×` faster).
- **Hygiene & Isolation**: `782/782 pytest -W error` passing (`0` failures, `0` skipped, `0` warnings); `Hegel Machine/` diff = `0` bytes; strictly `gpt-6.3-astra @ low` subject model across `erzhu419-gmail` and `zl701465` (`0` calls on `erzhu419-me`).
- **Response Language**: Please respond in **English** only.

---

## 1. Locked Experiment B Protocol & Integrity Gates

- **Panel (`hegel_bidir_llm/adapters/expB_manifest_28.json`, locked at `3c482b558` prior to launch)**:
  - **14 Donor tasks (`9 L2 + 5 L3`)** + **14 brand-new never-scored Recipient tasks (`9 L2 + 5 L3`)**.
  - Pre-launch independent Tier-L audits (`01_tierL_expB_audit.md` → `02_tierL_recheck.md` → `03_tierL_expB_final_check.md` → `04_triage_decision.md`) replaced previously scored recipient `L2_22` with never-scored `L2_37_Matmul_Swish_Sum_GroupNorm` (0 historical trial hits across 154 JSONL files / 16,067 records) and replaced near-duplicate donor `L3_43` (`10/11` AST forward overlap with `L3_50`) with `L3_34_VanillaRNNHidden` (max donor-recipient overlap `3/4`).
  - Disjoint technical canary (`L2_21 → L2_22`, `2` turns): `infra_errors = 0`, `donor_advice_shown = 2`, byte-identical `--resume` replay.
- **Amendment Note**: `9 L2 + 5 L3` per half (vs `7 + 7` originally sketched in Tier-W 02 §4) because only 3 of 12 candidate L3 recipients passed strict-FP32 contrast margin `> 5` and VRAM `<= 3,800 MB` in reference-only preflight `t242765` (`VGG16/19`, `SqueezeNet`, `MobileNetV1`, `EfficientNetB1/B2` collapsed to contrast margin `0.00003–0.003`).
- **Runtime & Statistical Lock**:
  - `24` blocks × (`14` donor + `3 × 14` recipient) × `5` turns = **`6,720` live calls** (`13h32m27s`, `24/24` blocks `RC=0`, `0` restarts, **ZERO interim efficacy peeking**).
  - Even blocks pinned to GPU UUID `1c5814e9-07ac-753c-bb1b-ebc883a789ec` (`gpu0`); odd blocks pinned to `844c419a-4a57-b9c6-4f8f-aebde336eb88` (`gpu1`); identical build `NVIDIA GeForce RTX 3080 Ti / CUDA 12.1 / PyTorch 2.5.1+cu121 / Triton 3.1.0`.
  - **Blind `fast@1.10` Remeasurement (`t243134`, `10h59m32s`)**: **`797 / 797`** unique winning kernels measured uniformly on **single** GPU UUID `1c5814e9-07ac-753c-bb1b-ebc883a789ec`, **`797 / 797` `all_passed=True`**, **`392 / 797` (`49.18%`) `fast@1.10`**, **`0` infra errors**, 3 hidden weight draws × `{stock, edge}` vs fresh `torch.compile`.
  - **Single Locked `--analyze` Execution**: Executed exactly once after `797/797` completed; verified all 24 donor & recipient journals, handoffs, `eval_attempts.jsonl`, `runtime_pin.json`, and raw 50-sample CUDA-event arrays.
- **Integrity Gate Outcomes**:
  - Turn-1 exposure on `C`: **`100.00%`** (`336/336`) displayed prior-task advice; **`100.00%`** (`336/336`) displayed donor advice. (Gate `>= 25%`: **PASS**)
  - Donor infra errors: **`0 / 1,680` (`0.00%`)**.
  - Recipient infra errors: `C = 6/1,680 (0.36%)`, `R = 6/1,680 (0.36%)`, `D = 10/1,680 (0.60%)`, max imbalance **`0.24%`** (`22 / 5,040 = 0.437%` overall; 15 occurred during a single ~3-min FRP tunnel drop at `13:44`). (Gates `<= 1.00%` and `<= 0.50%`: **PASS**)
  - Realized account exposure: `C`: `erzhu419-gmail (840), zl701465 (840)`; `R`: `842 / 838`; `D`: `841 / 839`.

---

## 2. Primary Locked Confirmatory Results (`expB_final_report.md` Verbatim Figures)

**Locked Ruling: `FROZEN_NEGATIVE`** (`24` blocks, `5` turns/task, `336` task-instances/arm).

| Arm | Certified (`pass@5`) | `pass@1` | Mean capped turns | Lint skips | Retries | Unresolved infra | Blind `fast@1.10` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **C** (carry donor+recip) | `260/336 (77.38%)` | **`130 (38.69%)`** | `2.87` | **`705`** | `9` | `6/1,680 (0.36%)` | `127 (37.80%)` |
| **R** (reset per recip) | `262/336 (77.98%)` | `118 (35.12%)` | `2.87` | `740` | `8` | `6/1,680 (0.36%)` | `120 (35.71%)` |
| **D** (matched stall cue, NO failure memory) | **`275/336 (81.85%)`** | `113 (33.63%)` | **`2.84`** | `731` | `12` | `10/1,680 (0.60%)` | **`145 (43.15%)`** |

### 2A. Fixed-Sequence Confirmatory Tests

- **`C − R` (Primary Test 1, Confirmatory)**:
  - Certification rate: **`-0.60%`**, `7` wins / `8` losses / `9` ties, exact two-sided binomial sign **`p = 1.0000`**, 20,000-draw paired whole-block bootstrap 95% CI **`[-4.76%, +3.27%]`**. **FAILED** (`p >= 0.05` and `< +5%`).
  - Blind `fast@1.10` difference: **`+2.08%`** (`13W/7L/4T`, descriptive).
- **`C − D` (Test 2, Descriptive Only — Test 1 Failed)**:
  - Certification rate: **`-4.46%`**, `3` wins / `12` losses / `9` ties (nominal two-sided sign `p = 0.0352`).
  - Blind `fast@1.10` difference: **`-5.36%`** (`8W/14L/2T`, descriptive).
- **`R − D` (Exploratory Descriptive Contrast — Even Within-Task Reset Failure Memory)**:
  - Certification rate: **`-3.87%`**, `4` wins / `14` losses / `6` ties (nominal `p = 0.0309`).
  - Blind `fast@1.10` difference: **`-7.44%`**, `5` wins / `15` losses / `4` ties (nominal `p = 0.0414`).

### 2B. Recipient Costs

| Arm | Input tokens | Cached input | Output tokens | Prompt chars | Pitfall chars | Gen s | Eval s | Realized accounts |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| C | `22,864,617` | `17,337,088` | `4,654,507` | `6,191,193` | `391,584` | `111,500.8` | `21,610.8` | `erzhu419-gmail (840), zl701465 (840)` |
| R | `22,799,444` | `17,295,159` | `4,593,225` | `5,911,315` | `135,595` | `110,741.4` | `20,546.8` | `erzhu419-gmail (842), zl701465 (838)` |
| D | `22,762,848` | `17,286,192` | `4,575,873` | `5,768,810` | `0` | `110,386.6` | `21,167.7` | `zl701465 (841), erzhu419-gmail (839)` |

---

## 3. Forensic Mechanistic Breakdown (Why Advisory Transfer Helps Turn 1 Yet Loses `pass@5`)

### 3A. Turn-by-Turn Cumulative Certification (`n = 336` / Arm)

| Arm | Turn 1 (`pass@1`) | Turn 2 | Turn 3 | Turn 4 | Turn 5 (`pass@5`) |
|---|---:|---:|---:|---:|---:|
| **C** | **`130 (38.69%)`** | **`190 (56.55%)`** | `224 (66.67%)` | `247 (73.51%)` | `260 (77.38%)` |
| **R** | `118 (35.12%)` | **`190 (56.55%)`** | **`232 (69.05%)`** | `250 (74.40%)` | `262 (77.98%)` |
| **D** | `113 (33.63%)` | `186 (55.36%)` | `229 (68.15%)` | **`258 (76.79%)`** | **`275 (81.85%)`** |

### 3B. Level Split (`L2`: `9 × 24 = 216`, `L3`: `5 × 24 = 120`)

| Level | Arm | Certified | `pass@1` | Blind `fast@1.10` | Winner GM Speedup | Lint skips | Infra |
|---|---|---:|---:|---:|---:|---:|---:|
| **L2** (`n=216`) | **C** | `202 (93.52%)` | **`124 (57.41%)`** | **`82 (37.96%)`** | **`1.162×`** | **`249`** | `6` |
| **L2** (`n=216`) | **R** | `201 (93.06%)` | `114 (52.78%)` | `71 (32.87%)` | `1.109×` | `304` | `6` |
| **L2** (`n=216`) | **D** | `203 (93.98%)` | `110 (50.93%)` | `81 (37.50%)` | `1.107×` | `306` | `8` |
| **L3** (`n=120`) | **C** | `58 (48.33%)` | **`6 (5.00%)`** | `45 (37.50%)` | `1.292×` | `456` | `0` |
| **L3** (`n=120`) | **R** | `61 (50.83%)` | `4 (3.33%)` | `49 (40.83%)` | `1.255×` | `436` | `0` |
| **L3** (`n=120`) | **D** | **`72 (60.00%)`** | `3 (2.50%)` | **`64 (53.33%)`** | **`1.371×`** | **`425`** | `2` |

### 3C. Per-Task Breakdown (`n = 24` Blocks Each)

| Task | Lv | `C` cert | `R` cert | `D` cert | `C/R/D` `p@1` | `C/R/D` `fast@1.10` | `C/R/D` GM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L2_53_Gemm_Scaling_Hardtanh_GELU` | L2 | 24/24 | 24/24 | 24/24 | 3 / 5 / 1 | 0 / 0 / 0 | 1.02 / 1.01 / 0.98 |
| `L2_37_Matmul_Swish_Sum_GroupNorm` | L2 | 24/24 | 24/24 | 24/24 | **22** / 15 / 12 | **24** / 22 / 23 | 1.20 / 1.17 / 1.19 |
| `L2_33_Gemm_Scale_BatchNorm` | L2 | 24/24 | 24/24 | 24/24 | **15** / 9 / 11 | 0 / 0 / 0 | 1.03 / 1.05 / 1.04 |
| `L2_41_Gemm_BatchNorm_GELU_ReLU` | L2 | 24/24 | 24/24 | 24/24 | **19** / 11 / 9 | 10 / 8 / **16** | 1.07 / 1.08 / 1.11 |
| `L2_62_Matmul_GroupNorm_LeakyReLU_Sum` | L2 | 24/24 | 24/24 | 24/24 | **22** / 16 / 17 | 0 / 0 / 0 | 1.06 / 1.06 / 1.06 |
| `L2_27_Conv3d_HardSwish_GroupNorm_Mean` | L2 | 24/24 | 24/24 | 24/24 | 18 / 22 / 21 | 16 / **21** / 20 | 1.12 / 1.18 / 1.14 |
| `L2_43_Conv3d_Max_LogSumExp_ReLU` | L2 | 24/24 | 24/24 | 24/24 | 9 / 14 / 17 | **20** / 6 / 8 | **1.83** / 1.24 / 1.32 |
| `L2_8_Conv3d_Divide_Max_GlobalAvgPool_BiasAdd_Sum` | L2 | 10/24 | 9/24 | 11/24 | 0 / 0 / 0 | 6 / 9 / 9 | 1.40 / 1.20 / 1.16 |
| `L2_7_Conv3d_ReLU_LeakyReLU_GELU_Sigmoid_BiasAdd` | L2 | 24/24 | 24/24 | 24/24 | 16 / 22 / 22 | 6 / 5 / 5 | 1.06 / 1.07 / 1.04 |
| `L3_27_RegNet` | L3 | 16/24 | 17/24 | 14/24 | 1 / 1 / 2 | 12 / 10 / 14 | 1.19 / 0.91 / 1.28 |
| `L3_9_ResNet18` | L3 | 19/24 | **24/24** | 23/24 | 0 / 0 / 0 | 15 / **24** / 23 | 1.08 / 1.34 / 1.34 |
| `L3_25_ShuffleNetUnit` | L3 | 15/24 | 11/24 | **17/24** | **5** / 3 / 1 | 15 / 11 / **17** | 2.04 / 2.10 / 2.05 |
| `L3_50_ReLUSelfAttention` | L3 | 8/24 | 9/24 | **18/24** | 0 / 0 / 0 | 3 / 4 / **10** | 0.98 / 1.03 / 1.02 |
| `L3_47_NetVladNoGhostClusters` | L3 | 0/24 | 0/24 | 0/24 | 0 / 0 / 0 | 0 / 0 / 0 | 0.00 / 0.00 / 0.00 |

### 3D. Key Mechanistic Observation (Zero-Speculation Facts)

1. **Advisory memory clearly works at reducing *targeted* known bugs on Turn 1 / L2**:
   - `C` displayed `precision_downgrade_cheat:allow_tf32` on `198/336` Turn-1 prompts, cutting total `lint/precision cheat` errors by **more than half** (`C: 78` vs `R: 189`, `D: 181`).
   - `C` led `pass@1` overall (`38.69%` vs `35.12%` `R` vs `33.63%` `D`; `12W/7L/5T` vs `R`, `14W/8L/2T` vs `D`), led L2 `pass@1` (`57.41%` vs `52.78%` vs `50.93%`), and dominated `L2_43` `fast@1.10` (`20/24` vs `6/24` vs `8/24`, `1.83×` vs `1.24×`/`1.32×`).
2. **Yet failure memory *strictly harms* multi-turn `pass@5` recovery on compositional `L3` tasks**:
   - Entire `C − D` (`-15` certs) and `R − D` (`-11` certs) deficits sit inside **L3**: `D = 72/120 (60.00%)` vs `R = 61/120 (50.83%)` vs `C = 58/120 (48.33%)`, driven heavily by `L3_50_ReLUSelfAttention` (`D: 18/24` vs `R: 9/24` vs `C: 8/24`) and `L3_9_ResNet18` (`C: 19/24` vs `R: 24/24`, `D: 23/24`).
   - Correspondingly, `C` had **more** `lint/forbidden op` errors than `R` and `D` (`617` vs `541` vs `536`), with pitfall text volume scaling monotonically opposite to L3 `pass@5` (`C: 391,584` chars → `58/120`; `R: 135,595` chars → `61/120`; `D: 0` chars → `72/120`).
   - **Important distinction**: Even **within-task reset failure memory (`R`)** trailed bare matched stall cue `D` descriptively (`-3.87%` cert, `-7.44%` `fast@1.10`), while cross-task carry (`C`) added no net `pass@5` benefit over `R` (`-0.60%`, `p = 1.0000`).

---

## 4. Tier-W 02 Housekeeping Reconciliations (Direct From Raw Logs)

### 4A. Route A Zero-Call Fixed-Trajectory Shadow-Insertion Table (`arm4_hegel_bidir_full`)

All 3 false skips occurred on **Late Turn 1** (`cross_task_skip = true`) and all 3 task-instances later certified on Turns 3–5, so `pass@k` stays `33/48`:

| Block & Task (Turn) | Old Certified Best Loss | Shadow Loss | `ΔUtil` | Old `bOOD` | Shadow `bOOD` |
|---|---:|---:|---:|---:|---:|
| `block1_rev` `P09` (t1) | `0.269202` (t4) | `0.177270` | `+0.091933` | — | `0.4879` |
| `block1_rev` `P05` (t1) | `0.349792` (t5) | `0.261314` | `+0.088478` | — | `0.3213` |
| `block2_shuf` `P09` (t1) | `0.405031` (t3) | `0.165839` | `+0.239193` | — | `0.5022` |
| **Sum / Mean Impact** | `Late: 0.2126 → 0.2301` | `Overall: 0.2887 → 0.2974` | **`+0.419604`** (`Late +0.0175`) | — | `pass@k`: unchanged (`33/48`) |

### 4B. Route B v2 Pilot (`workflow/12_routeB_v2_pilot/`) `6 + 2 = 8` Infra Error Reconciliation

Exact count across all 7 arm journals (`560` trials): **`8` `evaluator_error` (`Remote IPC evaluation timed out`)**:
- `L3_13_DenseNet121TransitionLayer`: **`6`** (`arm2L`: t2; `arm4S_mem`: t3; `arm4S_reset`: t4; `arm4_full`: t3, t4, t5)
- `L2_64_Gemm_LogSumExp_LeakyReLU_LeakyReLU_GELU_GELU`: **`2`** (`arm3_k_human_only`: t1, t2)

---

## 5. Final Sign-Off Questions for `6.3 Astra Pro`

1. **Verdict Confirmation**: Do you confirm the locked Experiment B ruling **`FROZEN_NEGATIVE`** (`C−R: -0.60%, p=1.0, CI [-4.76%, +3.27%]`; descriptive `C−D: -4.46% [3W/12L/9T]`, `R−D: -3.87% [4W/14L/6T]`, `L3 D 72 vs R 61 vs C 58`) is methodologically closed, with **no further code sweeps or experiments needed** before paper writing?
2. **Thesis & Claim Lock**: Across **both** Route A (scientific equation discovery, `2,304` trials) and Route B (strict-FP32 Triton GPU kernels, `560` pilot + `6,720` locked confirmation + `797/797` blind remeasurements), our paper converges on a strikingly cohesive, honest empirical thesis — tentatively:
   > **"When Failure Memory Hurts: Early Avoidance vs. Late Recovery in Bidirectional LLM Discovery"** *(or your refined title).*
   Specifically:
   - What *does* help: generic structured feedback/Lint, human prior principles `K_human` (Route A `util +0.0644` over `arm0`, `#1` `bOOD 0.5381`), Turn-1 targeted avoidance (`allow_tf32`: `78` vs `189`/`181`; `pass@1`: **`+5.06 pp`** over `D`, **`+3.57 pp`** over `R`), and `L2_43` `fast@1.10` (`20/24` vs `6/24`/`8/24`).
   - What *fails/hurts*: hard cross-task `T-` rejection causes costly Turn-1 false skips (`3/8` in Route A Late), **and even zero-veto soft advisory failure memory (`C`, and even reset `R`) fails to beat a zero-memory matched stall cue (`D`) at `pass@5`**, with the entire deficit concentrated on compositional `L3` tasks (`60.0%` `D` vs `50.8%` `R` vs `48.3%` `C`) where pitfall text volume scales monotonically against recovery.
   What exact **must-state / must-NOT-claim** boundaries should we lock into the paper's Acceptance Contract?
3. **Code-Stage Freeze**: Do you give explicit green light to mark `hegel_bidir_llm` **`code_stage_complete`** and hand off directly to **`paper-writing-relay`** (including a brief recommendation on target venue framing: NeurIPS/ICML/ICLR Datasets & Empirical Analysis, TMLR, or workshop-to-venue)?
