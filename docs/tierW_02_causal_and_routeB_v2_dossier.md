# Tier-W Delta Dossier 02 — Option 2 Causal Replication (Route A) & Repaired L2+L3 Pilot (Route B v2)

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `feat/hegel-bidir-llm` (code `1b891b61c`, prior Tier-W dossier `6845fc965`)
- **Total New Live Trials**: **`2,864`** (`2,304` Route A + `560` Route B v2), strict `gpt-6.3-astra @ low` subject model, exact 50/50 account rotation (`erzhu419-gmail` + `zl701465`; `0` calls on `erzhu419-me`), `665/665` `pytest -W error` passing, `Hegel Machine/` diff = `0` bytes.
- **Response Language**: Please respond in **English** only.

---

## 1. Summary of Changes Implemented Since `TierW_01_Review.md`

All six confounders/bugs identified in your prior Tier-W review (`6845fc965`) were fixed, audited through two independent read-only Tier-L Codex `gpt-6.3-astra @ ultra` audits (`01_tierL_audit.md` -> `02_tierL_recheck.md` -> `04_triage_decision.md`), and verified live:

1. **Route A Causal Controls & Mechanics (`1b891b61c`)**:
   - Matched `2×2` factorial + causal controls: `arm2L_t_minus_lint`, `arm4_reset` (resets `T-` and `K_human` between tasks), `arm4_warn` (`T-` hints & learning enabled, hard skip disabled), `arm_text_memory` (equal-300-char-budget cross-task verbal lessons, zero executable pre-screen).
   - Simultaneous `Lint` + `T-` shadow evaluation in `controller.py:_evaluate` (mandatory `Lint` precedence without hiding `T-` overlap or consuming `T-` recheck cadence).
   - Compact incumbent equation shown identically across all `reflect=True` arms; objective label generalized from `ms` to `loss` on Route A.
   - Expanded `K_human` catalog from `10` to **`20` general scientific principles** (`>= 4` matching cards per gap class, zero dataset-specific spoilers).
   - Expanded grammar `c0..c7 -> c0..c9` (10 params; max valid cert loss `0.595 < 0.60 = C`), scale-aware perturbation (`1%` when `|v| > 1e-15`), isolated shadow-evaluation of every `T-`-skipped candidate, train-only classical sparse regression baseline (`<= 322` subsets evaluated per task), 3 task orders (`original`, `reversed`, `shuffled seed=2026`), and randomized starting Codex account (`start_offset`).
2. **Route B Harness Repair & L2+L3 Expansion (`1b891b61c`)**:
   - Fixed `L2_24_Conv3d_Min_Softmax` false rejections: allowed `IndexError` in `_SCALAR_CALLS`, fixed `_HostCalls.visit_For` for scalar shape loops (while keeping tensor loops, `torch.stack([abs(x), x])`, and `[v*2 for v in x]` blocked), and replaced constant-sum anti-cache checksum with triangle-inequality high-contrast `make_contrast_inputs` probe (`max_tolerance_margin > 5.0`), eliminating both false negatives (`L2_23`/`L3_3` exemplars) and false positives (legitimate `3.73e-9`-error Softmax).
   - Fixed `L2_23_Conv3d_GroupNorm_Mean` degeneracy via deterministic `init_nondegenerate_norm_affine` applied identically across baseline, reference, and candidate (`norm_affine_nondegenerate == True`).
   - Enforced strict L3 policy (`cat`/`stack` layout copies only; exact core GEMM/Conv count; unknown task prefixes rejected; `L3_34` edge batch axes `(1, 0)`).
   - Immutable reference state cloning + SHA-256 digests (`align_state` / `check_state`), per-call cloned timing inputs + `50/50` output/launch/precision checks + `3` unpredictable `SystemRandom()` brand-new random-seed guarded probes, IPC `verifier_sha256` revision binding on both `READY.json` and every response JSON, and non-veto `SpeedMemory` (`arm4S_hegel_speed_mem`, `arm4S_reset`).
   - Balanced **`10 L2 + 6 L3`** stream (`STREAM_L2_L3_16`) after replacing oversized `L3_1`/`L3_2`/`L3_17`/`L3_6` and insensitive `L3_3`. All 16 baselines succeeded on `jtl110gpu2` (`RTX 3080 Ti`), peak VRAM `238.1–4,832.2 MB`.
   - **Live RTX 3080 Ti Control Verification (`t242529`)**:
     - `l2_23_const_rejected = true` (old degenerate `mean(bias)` shortcut rejected, `max abs diff 0.0774858`)
     - `l2_24_valid_passed = true` (`edge_qualified = true`, `median_ms = 3.4058 ms`)
     - `l2_24_cached_rejected = true` (uniform cached softmax rejected, `max abs diff 0.045233`)

---

## 2. Route A — 3-Block Shuffled Causal Replication (`2,304` Live Trials, `0` Infra Errors, Exact `144:144` Parity)

Protocol: 3 blocks (`block0_orig`, `block1_rev`, `block2_shuf [seed=2026]`) × 16 tasks × 8 arms × 6 turns.
All-task imputed failure-aware loss uses `C = 0.60` (`util = max(0, 0.60 - best_cert_loss)` if certified else `0`; `bOOD = e/(1+e)` if certified else `1.0`).

- **Classical Train-Only Sparse Baseline (`<= 322` subsets)**: **`8/16` certified**, `mean_impL = 0.3914`, `mean_util = 0.2086`, `mean_bOOD = 0.7025`. Every single LLM arm outperforms it substantially (`arm3` `dUtil = +0.1150`, `arm4_warn` `+22.9 pp` pass rate).

### 2A. Pooled 3-Block Results (`48` Task-Instances / Arm)

| Arm | `pass@k` | `impL` | `util` | `bOOD` | `TTC` | `Lint` | `T-` | `xSk` | `ShF/Ev` | `Auf` | `Escape` | `Infra` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_best_of_n` | 29/48 | 0.3408 | 0.2592 | 0.6174 | 3.73 | 0 | 0 | 0 | 0/0 | 0 | 3.8% | 0 |
| `arm1b_raw_reflect_lint` | 34/48 | 0.2931 | 0.3069 | 0.5662 | 3.21 | 13 | 0 | 0 | 0/0 | 0 | 1.9% | 0 |
| `arm2L_t_minus_lint` | 31/48 | 0.3285 | 0.2715 | 0.6159 | 3.54 | 16 | 6 | 4 | 0/6 | 0 | 6.6% | 0 |
| **`arm3_k_human_only`** | 34/48 | **0.2764** | **0.3236** | **0.5381** | 3.38 | 8 | 0 | 0 | 0/0 | 63 | 6.3% | 0 |
| `arm4_hegel_bidir_full` | 33/48 | 0.3113 | 0.2887 | 0.5760 | 3.54 | 10 | 8 | 5 | **3/8** | 69 | **14.5%** | 0 |
| `arm4_reset` | 33/48 | 0.2840 | 0.3160 | 0.5718 | 3.38 | 5 | 4 | 0 | 0/4 | 63 | 6.3% | 0 |
| **`arm4_warn`** | **35/48** | 0.2847 | 0.3153 | 0.5765 | 3.21 | 5 | 0 | 0 | 0/0 | 48 | 6.2% | 0 |
| `arm_text_memory` | 34/48 | 0.2894 | 0.3106 | 0.5475 | 3.21 | 9 | 0 | 0 | 0/0 | 0 | 7.4% | 0 |

### 2B. Early `[1..8]` vs Late `[9..16]` Phase Split (`24` Task-Instances / Phase)

| Arm | Early `p@k` | Early `util` | Early `bOOD` | Early `T-/xSk` | Late `p@k` | Late `util` | Late `bOOD` | Late `T-/xSk` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_best_of_n` | 14/24 | 0.2501 | 0.6085 | 0/0 | 15/24 | 0.2682 | 0.6264 | 0/0 |
| `arm1b_raw_reflect_lint` | 18/24 | 0.3199 | 0.5504 | 0/0 | 16/24 | 0.2938 | 0.5820 | 0/0 |
| `arm2L_t_minus_lint` | 16/24 | 0.3048 | 0.5669 | 1/1 | 15/24 | 0.2381 | 0.6650 | 5/3 |
| `arm3_k_human_only` | 18/24 | 0.3296 | 0.4947 | 0/0 | 16/24 | **0.3176** | 0.5816 | 0/0 |
| **`arm4_hegel_bidir_full`** | **19/24** | **0.3647** | **0.4703** | 1/0 | 14/24 | 0.2126 | 0.6816 | **7/5** |
| `arm4_reset` | 17/24 | 0.3249 | 0.5594 | 2/0 | 16/24 | 0.3070 | 0.5842 | 2/0 |
| **`arm4_warn`** | **19/24** | 0.3563 | 0.5111 | 0/0 | 16/24 | 0.2742 | 0.6419 | 0/0 |
| `arm_text_memory` | 17/24 | 0.3055 | 0.5904 | 0/0 | **17/24** | 0.3157 | **0.5045** | 0/0 |

### 2C. Per-Block `pass@k` / `mean_util` & Pooled Causal Contrasts

- `block0_orig`: `arm3` **12/16 (0.3394)**, `arm4_warn` **12/16 (0.3362)**, `arm1b` 11/16 (0.3109), `arm4_reset` 11/16 (0.3079), `arm_text` 11/16 (0.3007), `arm4` 10/16 (0.2665), `arm2L` 11/16 (0.2643), `arm0` 10/16 (0.2705).
- `block1_rev`: **`arm4` 12/16 (0.3003, `bOOD=0.5290`, `Escape=19.0%`)**, `arm4_reset` 11/16 (0.3124), `arm1b` 11/16 (0.2905), `arm_text` 11/16 (0.2833), `arm4_warn` 11/16 (0.2731), `arm3` 10/16 (0.2748), `arm2L` 10/16 (0.2799), `arm0` 8/16 (0.2358).
- `block2_shuf`: **`arm3` 12/16 (0.3567, `bOOD=0.4702`)**, `arm_text` 12/16 (0.3477), `arm4_warn` 12/16 (0.3364), `arm4_reset` 11/16 (0.3276), `arm1b` 12/16 (0.3192), `arm4` 11/16 (0.2992, `Escape=13.6%`), `arm2L` 10/16 (0.2702), `arm0` 11/16 (0.2711).

Pooled Contrasts (`n=48` paired task-instances):
- `arm4 - arm1b`: `dUtil = -0.0182 (SE 0.0282)`, `dPass = -0.0208 (SE 0.0363)`, `dbOOD = +0.0098`
- `arm4 - arm4_reset`: `dUtil = -0.0273 (SE 0.0271)`, `dPass = +0.0000 (SE 0.0421)`, `dbOOD = +0.0042`
- `arm4 - arm4_warn`: `dUtil = -0.0266 (SE 0.0241)`, `dPass = -0.0417 (SE 0.0512)`, `dbOOD = -0.0005`
- `arm4 - arm_text_memory`: `dUtil = -0.0219 (SE 0.0290)`, `dPass = -0.0208 (SE 0.0470)`, `dbOOD = +0.0285`
- `arm3 - arm1b`: `dUtil = +0.0168 (SE 0.0180)`, `dPass = +0.0000 (SE 0.0421)`, `dbOOD = -0.0281`
- `arm2L - arm1b`: `dUtil = -0.0354 (SE 0.0232)`, `dPass = -0.0625 (SE 0.0462)`, `dbOOD = +0.0497`
- `2×2 I = U4 - U2L - U3 + U1b`: `dUtil = +0.0005 (SE 0.0285)`, `dPass = +0.0417 (SE 0.0592)`, `dbOOD = -0.0118`
- `arm4_warn - arm1b`: `dUtil = +0.0084 (SE 0.0229)`, `dPass = +0.0208 (SE 0.0470)`, `dbOOD = +0.0103`

### 2D. Root Cause of Route A Late Reversal (Exact Shadow-Eval Evidence!)

All **`3/8` (`37.5%`)** false skips in `arm4_hegel_bidir_full` occurred on **Turn 1 in Late** (`idx=13, 14, 15`), and **all 3 were cross-task skips (`xSkip=True`)** blocking genuinely certifiable equations:
1. `block1_rev`, `P09`, `idx=14`, `t=1`: `unguarded_rational_denom` blocked `c0*tanh(x0*(c1-x1)*(c2+c3/x1)/(1.0+c4*x0*abs(c1-x1)))+c5*tanh(x0*(c1-x1))**2` (`shadow_val=0.1144`, `shadow_loss=0.1773`, `shadow_ood=0.9529`).
2. `block1_rev`, `P05`, `idx=15`, `t=1`: `pure_additive_missing_cross` blocked `c0 + c1 * (x0 - c2)**2 + c3 * exp(-abs(c4 * x1))` (`shadow_val=0.1950`, `shadow_loss=0.2613`, `shadow_ood=0.4735`).
3. `block2_shuf`, `P09`, `idx=13`, `t=1`: `unguarded_rational_denom` blocked `x0 * (c0 - x1) * (c1 + c2 / x1) / (1.0 + abs(c3 * x0 * x1 ** 2))` (`shadow_val=0.1238`, `shadow_loss=0.1658`, `shadow_ood=1.0087`). On `block2_shuf P09`, `arm4` fell to `0.405` while `arm4_warn` (`0.141`), `arm3` (`0.138`), and `arm4_reset` (`0.146`) all passed cleanly.

**20-Card `K_human` Posterior Adaptation**: Expanding from 2 to `>= 4` cards per gap unlocked real Bayesian selection — all 3 `K_human` arms (`arm3`, `arm4_warn`, `arm4`) independently converged on the same top structural cards (`S15 Shared frequency`: `0.516–0.567`, `S20 Symmetry`: `0.523–0.545`, `S07 Identifiability`: `0.527–0.536`) and softly demoted `S19 Term removal` (`0.071–0.167`) and `S10 Structural change` (`0.071–0.192`), with zero withdrawn cards.

---

## 3. Route B v2 — Repaired `10 L2 + 6 L3` Strict-FP32 Triton Pilot (`560` Live Trials, `8/560 = 1.43%` Infra, Exact `40:40` Parity, Peak VRAM `7,516.6 MB`)

### 3A. Overall & Early/Late Summary

| Arm | `p@1` | `p@k` | `fEag` | `fCmp` | `GM_cert` | `GM_all16` | `Lint` | `T-` | `Ovl` | `SpAdv` | `Auf` | `Esc` | `Inf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_best_of_n` | 7 | 12 | 12 | 11 | 2.575× | 2.033× | 0 | 0 | 0 | 0 | 0 | 23.5% | 0 |
| `arm1b_raw_reflect_lint` | 7 | 12 | 12 | 12 | 2.385× | 1.919× | 34 | 0 | 0 | 0 | 0 | 7.7% | 0 |
| **`arm2L_t_minus_lint`** | **9** | **15** | **15** | **14** | 2.441× | **2.309×** | 26 | 0 | 14 | 0 | 0 | 28.6% | 1 |
| `arm3_k_human_only` | 5 | 13 | 13 | 13 | 2.460× | 2.078× | 30 | 0 | 0 | 0 | 12 | 0.0% | 2 |
| `arm4_hegel_bidir_full` | 8 | 14 | 13 | 12 | 1.936× | 1.782× | 32 | 0 | 17 | 0 | 13 | 27.3% | 3 |
| **`arm4S_hegel_speed_mem`** | **9** | 13 | 13 | 12 | **2.648×** | 2.206× | **24** | 0 | 12 | 0 | 12 | 0.0% | 1 |
| `arm4S_reset` | 5 | 14 | 14 | **14** | 2.199× | 1.993× | 27 | 0 | 6 | 0 | 12 | **50.0%** | 1 |

- **Phase Split (Early → Late `pass@k`)**:
  - `arm0`: `7/8 → 5/8`; `arm1b`: `7/8 → 5/8`
  - **`arm2L`**: `8/8 → 7/8` (**`+25 pp` vs `arm0`/`arm1b` in Late!** `Lint∩T-` overlap grew `3 → 11`)
  - `arm3`: `7/8 → 6/8`; `arm4`: `8/8 → 6/8` (`Ovl` `0 → 17`); `arm4S`: `7/8 → 6/8`; `arm4S_reset`: `8/8 → 6/8`

### 3B. Paired Wins on Best Certified Timing (`ms`, 16 Tasks)

- `arm2L vs arm0`: **`12–3–1`**, `arm2L vs arm1b`: **`8–7–1`**
- `arm4 vs arm0`: **`11–4–1`**, `arm4 vs arm1b`: `7–8–1`, `arm4 vs arm2L`: `6–10–0`
- `arm4S vs arm4`: **`11–4–1`**, `arm4S vs arm4S_reset`: **`9–6–1`**, `arm4S vs arm1b`: **`9–5–2`**, `arm4S vs arm2L`: **`9–6–1`**, `arm4S vs arm3`: **`7–6–3`**, `arm4S vs arm0`: **`11–2–3`**
- `arm3 vs arm1b`: `7–6–3`

### 3C. Key Per-Task Highlights (`ms` vs `torch.compile`)

- `L2_24_Conv3d_Min_Softmax` (`2.65 ms`): **`arm2L = 1.17 ms (2.27×)`**, `arm4S_reset = 2.05 ms`, `arm4 = 4.27 ms` (recovered from `0/30` in Tier-W 01!).
- `L2_23_Conv3d_GroupNorm_Mean` (`4.64 ms`, non-degenerate): `arm3 = 1.64 ms (2.83×)`, `arm2L = 2.00 ms`, `arm4S_reset = 2.05 ms`.
- `L3_4_LeNet5` (`1.97 ms`): `arm0 = 0.45 ms`, `arm4 = 0.55 ms`, `arm4S = 0.61 ms` (`3.2–4.4×`).
- `L3_8_ResNetBasicBlock` (`7.62 ms`): `arm4S = 1.89 ms (4.03×)`, `arm3 = 2.20 ms`, `arm2L/arm4 = 2.21 ms`.
- `L3_13_DenseNet121TransitionLayer` (`21.51 ms`): ALL 7 arms `1.95 ms (11.0×)`!
- `L3_14_DenseNet121DenseBlock` (`27.79 ms`): **ONLY `arm4_hegel_bidir_full` passed (`24.52 ms`, `1.13×`)**.
- `L3_21_EfficientNetMBConv` (`27.20 ms`): **`arm2L = 8.35 ms (3.26×)`**, `arm3 = 8.56 ms`, `arm4S = 8.57 ms`, `arm4 = 11.24 ms` (`arm0`/`arm1b`/`arm4S_reset` all failed!).
- `L3_34_VanillaRNNHidden` (`6.61 ms`, edge batch `17`): `arm1b = 1.86 ms (3.55×)`, `arm4S_reset = 4.68 ms`, `arm2L = 5.26 ms`, `arm3 = 6.04 ms` (`arm0`/`arm4`/`arm4S` failed).

### 3D. Honest Negative / Attribution Flags on Route B v2

1. **`SpeedMemory` did NOT fire (`0` promotions, `0` advices)**: `arm4S_hegel_speed_mem` collected `7` slow-schedule nodes (all with `distinct_tasks == 1`, zero reaching the `>= 2` promotion threshold across 16 tasks × 5 turns). Therefore **`arm4S`'s `11–4–1` win over `arm4` and `9–6–1` win over `arm4S_reset` MUST NOT be attributed to `SpeedMemory`** — they reflect `arm4`'s `L2_12`/`L2_24`/`L3_13` variance (including `3` IPC timeouts on `L3_13` `t=3,4,5`) plus `arm4S`'s lower lint count (`24` vs `32`).
2. **All `6/8` infra errors occurred on `L3_13_DenseNet121TransitionLayer` (5) and `L2_64` (2) + `arm2L L3_13` (1)** as `Remote IPC evaluation timed out` (`300s` client timeout under heavy Triton compile / `4.8 GB` baseline peak).

---

## 4. Analytical Questions for `6.3 Astra Pro` (Max Effort)

Please evaluate this clean cross-domain empirical pattern (no fluff, zero cheerleading) and propose **≥2 concrete, falsifiable next-step designs**:

1. **Cross-Domain Convergence & Tension**:
   - On **Route A (2,304 trials, `0` infra errors)**: **`arm4`** was **#1 in Early (`util=0.3647`, `19/24`, `bOOD=0.4703`)** and **#1 Escape (`14.5%`, `7.6× arm1b`)**, **BUT** collapsed in Late due to **`3/8 (37.5%)` cross-task Turn-1 false skips** from `T-` hard skipping. Removing hard skip (`arm4_warn`: `35/48`; `arm3`: `util=0.3236`, `bOOD=0.5381`) immediately won overall!
   - On **Route B v2 (560 trials, non-ceiling `10 L2 + 6 L3`)**: **`arm2L_t_minus_lint`** crushed both `arm0` and `arm1b` (**`15/16` vs `12/16`, `12–3–1` vs `arm0`, `Late 7/8` vs `5/8`, `Lint 26` vs `34`, `Escape 28.6%`**), while `K_human` (`arm3`/`arm4`) gave **zero net pass/speed lift on top of `arm2L`** (`arm4` actually dipped on `GM_cert` to `1.936×`, though `arm4` was sole passer on `L3_14`!).
   - **Question**: Is the unified, domain-agnostic lesson simply that **`T-` should be strictly *soft/advisory* across tasks (never hard-skipping Turn-1 cross-task proposals without task-specific domain proof!), while `K_human` only helps when the LLM genuinely lacks domain priors (strong on equation discovery, redundant/noisy on well-trained Triton kernels where `T-` anti-pattern memory dominates)?**
2. **Design ≥2 concrete next steps** (e.g., (a) calibrated **warn-first / zero-Turn-1-hard-skip** `T-` rule requiring `>= 2` distinct verified tasks *and* matched domain preconditions before ever skipping, plus (b) testing Route B `arm2L` vs `arm2L_reset` vs `arm2L_warn` on a **larger 25–30-task `L2+L3` stream** to separate cross-task `T-` carry from within-task reflection and test a coarse-grained cross-task `SpeedMemory` key so it actually promotes `>= 2` tasks, OR (c) freezing the cross-domain paper thesis right around this sharp positive + negative boundary!).
