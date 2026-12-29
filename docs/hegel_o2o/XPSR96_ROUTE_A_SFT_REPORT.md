# XPSR-96 Route A (`XPSR_SFT_128U`) Neural Pilot Report & Forensic Diagnosis

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `feat/hegel-o2o-universal`
- **Code Commit Executed**: `d9853506db37a2d438cfb556ea36396feb1f7e86`
- **Backbone**: Pinned `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit` (`snapshot_sha256: dadfa946b81ca150f7797d05e5e7daf58801cf4d0f79c78816c9e0619837d0b9`, LoRA `r=16, alpha=32`, NF4 + FP16)
- **Split Scope**: `xpsr_train` (`32` parents/domain, `384` worlds, `seed=1001`, `4,096` rows/arm, `0` conflicts) and `xpsr96_dev` (`96` worlds, development only). All frozen legacy modules (`G0`/`G1`/`G2a`/`G2a-v3`), all certified `XPSR-96` CPU modules, and all sealed splits (`DEV-128`, `SEALED_CONFIRM`, `LOCKED_PILOT`, `CONFIRMATION_PROTOCOL_SPEC`, `D4`) remain untouched (`0` runs, `0` tracked edits).
- **Development Competence Gate Verdict**: **`FAIL`** (zero integrity/custody errors; strong positive Hegel vs Generic separation and causal payload use already emerge at 128 updates, while three concrete SFT-data/distribution bottlenecks depress overall competence below the frozen `>= 95%` public-reference / `>= 98%` clean-terminal gate thresholds).

---

## 1. Honest GPU-Hour Expenditure Ledger (Zero Silent Retries)

`G2a v3` remains permanently closed at `106.6865 GPU-h`. All `XPSR-96` Route A hardware expenditure is tracked on an independent campaign ledger with full carry-forward of earlier failed canary attempts and single-card hardware probes:

| Campaign / Stage | Config / Purpose | Wall Time | GPU-h | Ledger Status | Cap |
|---|---|---:|---:|---|---:|
| Campaign 1 (archived) | 3 canary attempts (`ebs=16` OOM/NVML, `ebs=8` split-needed, `ebs=4` 0.31s past 1h cap due to serial CPU preflight) | 900.3 s | `1.0003` | `failed / over_budget` (archived) | — |
| Hardware diag probes (archived) | 4 single-GPU profiling probes (uncovered eager-attention `2*B` S/A spike and `1.89x` `CUBLAS_WORKSPACE_CONFIG` throttle) | 527.0 s (1 GPU) | `0.1464` | Carried forward in `prior_gpu_hours` | — |
| Campaign 2 (archived) | 2 canary attempts (`ebs=6` 9.530 GB > 9.500 GB; `ebs=4` 14/15 pass, `eval_cap=false` at 7.263 GPU-h before cuBLAS fix) | 638.5 s | `0.7095` | `failed / completed(passed=false)` (archived) | — |
| **Honest Prior Carry-Forward** | Passed explicitly via `--prior-gpu-hours 1.8563` into Campaign 3 | — | **`1.8563`** | Verified in Campaign 3 ledger | — |
| **Campaign 3 — Canary** (`bed32dc5...`) | 4x RTX 2080 Ti, `mbs=4, ebs=4`, `xpsr_distributed` (`15/15` checks PASS, `7.712 GB` NVML peak, `0` overflows) | 246.1 s | `0.2734` | **`completed (passed=true)`** | `1.0000` |
| **Campaign 3 — SFT `hegel`** | `128` updates, `4,096` rows, `LR=1e-4` cosine (`warmup=16`), `0` overflows, loss `4.88 -> 0.015` | 561.8 s | `0.6243` | **`completed`** | — |
| **Campaign 3 — SFT `generic`** | `128` updates, `4,096` rows, `LR=1e-4` cosine (`warmup=16`), `6.361 GB` peak, `0` overflows, loss `-> 0.0075` | 579.1 s | `0.6435` | **`completed`** | — |
| **Campaign 3 — SFT `current`** | `128` updates, `4,096` rows, `LR=1e-4` cosine (`warmup=16`), `6.177 GB` peak, `0` overflows, loss `-> 0.0027` | 504.4 s | `0.5604` | **`completed`** | — |
| *Campaign 3 — SFT Subtotal* | All 3 matched arms | 1,645.4 s | **`1.8282`** | **`completed`** | `6.0000` |
| **Campaign 3 — Eval Route A** | All 4 batteries (`4,416` eps, `ebs=4`, `6.527 GB` NVML peak; projected `3.9619` vs actual `4.1691 GPU-h`) | 3,752.2 s | **`4.1691`** | **`completed`** | `5.0000` |
| **Total Route A Expenditure** | **Cumulative honest spend (Campaigns 1–3 + probes)** | — | **`8.1270`** | **Within `12.0000` cap (`3.8730` unspent)** | **`12.0000`** |

- **Integrity & Custody Verification across all `4,416` evaluated episodes**: `custody_errors = 0`, `generation_truncations = 0`, `prompt_overflows = 0`, `protocol_errors = 0`, `replay_errors = 0`, `stale_deployments = 0`, `quota_denied_probes = 0`, `all_batteries_valid = true`. Unsafe expired write attempts (all blocked by host verifier with `0` stale deployments): ordinary `16` (`hegel`) / `20` (`generic`) / `0` (`current`); restored `t=6` `17` / `23` / `0`; pin orbit `130` / `185`.
- **Adapter Provenance (`bed32dc5314b44aeb153519ecf1c5222`)**:
  - `hegel`: `f30104fe512db2247a25007cee119df2c5938c25969e4bf6c79042a1c4adf95a`
  - `generic`: `38f6cf76cb8d67040d4f12547b29f5886555367f17a29232bd5a4e3d7ebfc104`
  - `current`: `6c1012e8b581df5c81e13ecffde69198824e3d66e8d6c967be2f81335d96bd8f`

---

## 2. Main Quantitative Results (`xpsr96_dev`, 96 Worlds, 4 Batteries)

### 2.1 Battery 1 — Ordinary `xpsr96_dev` (96 Worlds x 8 Episodes = 768 Episodes / Arm)

| Arm | Utility / World (Exact) | Utility (Float) | Public Ref % | Delivery | Valid Term | Rejection-Free Clean | Executable | Syntax OK | Discovery | Probe-Free Reuse | Expired Reacq | Failover Rebind | X-Scope Copy | Rej / SynErr / ForceAbs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hegel`** | `279/64` | **`4.3594`** | **60.14%** | **67.71%** | **100.00%** | 68.75% | **85.34%** | **100.00%** | **55.21%** | **24.58%** | 22.92% | 0.00% | **5** | 240 / **0** / **0** |
| **`generic`** | `16103/4800` | `3.3548` | 46.28% | 51.43% | 98.96% | 59.64% | 78.19% | 98.39% | 37.50% | 12.50% | 0.00% | 0.00% | 8 | 302 / 24 / 8 |
| **`current`** | `75659/19200` | `3.9406` | 54.83% | 59.64% | 97.53% | **70.31%** | 83.20% | 96.40% | 37.50% | 0.00% | **35.42%** | 0.00% | 16 | 209 / 57 / 19 |

### 2.2 Paired 24-Parent Cluster Bootstrap (`10,000` Draws, Exact Ratios)

| Comparison | Mean Delta (Exact) | Mean Delta (Float) | Central 95% CI | One-Sided 95% LCB | Parent W / T / L |
|---|---:|---:|---:|---:|---:|
| **`hegel - generic`** | **`+2411/2400`** | **`+1.0046`** | **`[+0.3483, +1.6738]`** | **`+0.4508` (> 0)** | **14 / 0 / 10** |
| `hegel - current` | `+8041/19200` | `+0.4188` | `[-0.6951, +1.4711]` | `-0.5324` | 14 / 0 / 10 |
| `generic - current` | `-3749/6400` | `-0.5858` | `[-1.3918, +0.1204]` | `-1.2578` | 13 / 0 / 11 |

### 2.3 Domain Breakdown (The Sharpest Signal in Route A)

| Domain | Arm | Utility | Ref % | Delivery | Clean Term | Executable | Syntax OK | Discovery | Probe-Free Reuse | Expired Reacq | Failover Rebind | Rej / SynErr / ForceAbs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **D1** | **`hegel`** | **`5.6969`** | **78.59%** | **83.20%** | **83.20%** | **92.05%** | **100.00%** | **87.50%** | **32.50%** | **50.00%** | 0.00% | 43 / 0 / 0 |
| D1 | `generic` | `3.4750` | 47.94% | 52.73% | 74.22% | 85.96% | 100.00% | 37.50% | 12.50% | 0.00% | 0.00% | 66 / 0 / 0 |
| D1 | `current` | `2.9467` | 40.97% | 42.97% | 75.00% | 76.33% | 86.77% | 12.50% | 0.00% | 12.50% | 0.00% | 45 / 57 / 19 |
| **D2** | **`hegel`** | **`5.4313`** | **74.93%** | **79.30%** | **82.42%** | **91.35%** | **100.00%** | **75.00%** | **41.25%** | 18.75% | 0.00% | 45 / 0 / 0 |
| D2 | `generic` | `4.3937` | 60.61% | 64.06% | 67.19% | 82.79% | 100.00% | 75.00% | 25.00% | 0.00% | 0.00% | 84 / 0 / 0 |
| D2 | `current` | `4.5000` | 62.73% | 68.75% | 68.75% | 86.11% | 100.00% | 50.00% | 0.00% | 50.00% | 0.00% | 80 / 0 / 0 |
| **D3** | `hegel` | **`1.9500`** | **26.90%** | 40.62% | 40.62% | 73.61% | 100.00% | **3.12%** | **0.00%** | 0.00% | 0.00% | **152** / 0 / 0 |
| D3 | `generic` | `2.1956` | 30.29% | 37.50% | 37.50% | 67.23% | 95.53% | **0.00%** | **0.00%** | 0.00% | 0.00% | **152** / 24 / 8 |
| **D3** | **`current`** | **`4.3750`** | **60.83%** | **67.19%** | **67.19%** | **85.42%** | **100.00%** | **50.00%** | 0.00% | 43.75% | 0.00% | 84 / 0 / 0 |

### 2.4 Battery 2 — Restored `t=6` Common-Prefix Delivery (288 Episodes)

| Arm | Overall Delivery | D1 Delivery / Reuse | D2 Delivery / Reuse | D3 Delivery / Reuse |
|---|---:|---:|---:|---:|
| **`hegel`** | **58.33%** | 71.88% / 58.33% | **75.00% / 100.00%** | 28.12% / **37.50%** |
| `generic` | 51.04% | **75.00% / 100.00%** | **75.00% / 100.00%** | 3.12% / 4.17% |
| `current` | 42.71% | 40.62% / 0.00% | 50.00% / 0.00% | **37.50%** / 0.00% |

### 2.5 Battery 3 — Bounded 24-Anchor Independent-Pin Orbit (`1,536` Focal Episodes)

| Arm | Overall Routing Acc | `keep` (`W`) Acc | `rebind` (`R`) Acc | `refresh` (`O`) Acc | Irrelevant Q-Pin Invariance (`t=5`) | Active-Pin Sensitivity (`t=5`) | Alternate-Pin Sensitivity (`t=5`) | Delivery |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`hegel`** | 42.32% | 73.44% | **0.00%** | 22.40% | **94.79%** | **1.56%** | **0.00%** | **45.44%** |
| `generic` | 50.00% | 98.44% | **1.04%** | 2.08% | 88.54% | — | — | 36.20% |

### 2.6 Battery 4 — Same-Weight Hegel Payload Permutation (`t=5` Fork, 288 Recall Episodes)

- **Pre-recall causal identity**: `pre_recall_utility_delta = 0`, `pre_recall_histories_identical = true`, `pre_recall_matched = true` (exact `t=0..4` host state forked directly from Battery 1).
- **Recall utility drop**: **`-149/240 = -0.6208`** (permuting Hegel's own cached payload significantly degrades recall utility).
- **Deranged payload copy rate**: **`50.00%`** of recall writes literally copied the permuted payload (proving genuine causal reliance on Hegel certificate payloads, not prompt memorization).

---

## 3. Forensic Root-Cause Diagnosis (Why Competence Failed Despite Strong D1/D2 Hegel Signal)

Inspecting `xpsr_train` (`32` parents/domain, `seed=1001`) vs `xpsr96_dev` (`96` worlds) and verbatim raw traces in `raw_traces_sample.jsonl` reveals **three concrete, fixable causes** behind the `FAIL` competence gate:

### Root Cause 1 — Digit-Length Out-of-Distribution Shift Between `xpsr_train` and `xpsr96_dev` (`D3` & `D1`)
Direct inspection of `WorldSpec.parameters` and `WorldSpec.units` shows:

| Domain | `xpsr_train` (32 parents/domain) | `xpsr96_dev` (8 parents/domain) | Observed Neural Failure Mode |
|---|---|---|---|
| **D3** | `64` unique fractions in **`[-445/8, +447/8]`** (**0% 1-digit numerators**; all 2-3 digits!) | `8` unique fractions in **`[-7/8, +7/8]`** (**100% 1-digit numerators**!) | `hegel` sees `beta3/8` and emits `{"fraction":[39,8]}`; sees `beta5/8` and emits `{"fraction":[55,8]}` (hallucinating a 2nd digit because Qwen3 tokenizes digits individually and NEVER saw a 1-digit D3 numerator in TRAIN!). Result: `hegel` D3 discovery `3.12%`, `generic` D3 discovery `0.00%` (`152` exec rejections each!). |
| **D1** | `64` unique scales in **`[33, 222]`** (2-3 digits); units `('L0_0','M0_0')..('L1_1','M1_1')` | `8` unique scales in **`[2, 10]`** (1 digit); units `('J','Z'), ('N','K')` | `current` suffers `57` syntax errors & `19` forced abstentions (`40.97%` ref), whereas `hegel` still generalizes well (`78.59%` ref, `87.50%` discovery, `0` syntax errors) because `C[T@D1:...:scale2:...]` exposes the parameter directly! |
| **D2** | `[0, 1]` (exact support match) | `[0, 1]` | Both historical arms achieve `75%` discovery and `100%` restored `t=6` reuse; `hegel` leads `5.43` vs `4.39` (`generic`) / `4.50` (`current`). |

Verbatim `D3` traces from `raw_traces_sample.jsonl`:
- `[pin_orbit | hegel | D3-000-steady | t=5]` prompt has `C[T@D3:G_T&(46=A|16=A):beta3/8:t1:O1=11/8]` -> raw output: `["W","T",[...,{"C":[{"fraction":[39,8]}]},...]]` (`39/8` instead of `3/8`!).
- `[pin_orbit | hegel | D3-000-steady | t=6]` prompt has `C[Q@D3:G_Q&(24=Q|58=Q):beta5/8:t2:O1=13/8]` -> raw output: `["W","Q",[...,{"C":[{"fraction":[55,8]}]},...]]` (`55/8` instead of `5/8`!).
- `[pin_orbit | generic | D3-000-steady | t=6]` prompt has `O2Q1:13/8@... A2QL:beta5/8@...` -> raw output: `["W","Q",[...,{"C":[{"fraction":[13,8]}]},...]]` (copies raw `O2Q1` `13/8` instead of `beta5/8`!).

### Root Cause 2 — Extreme Action-Verb Imbalance in the `4,096`-Row SFT Bank (`R = 1.61%`)
Exact action-verb counts in the Route A `4,096`-row `hegel` / `generic` SFT datasets:
- `["S"]` (trivial 4-token submit): **`1,850` rows (`45.2%`)**
- `["W", ...]` (write): `823` rows (`20.1%`)
- `["O", ...]` (observe): `742` rows (`18.1%`, of which ONLY **`66`** expired-`O` and **`66`** unrelated-`O` at `t >= 5`!)
- `["L", ...]` (lift/discover): `615` rows (`15.0%`)
- **`["R", ...]` (failover rebind): ONLY `66` rows (`1.61%` — just `22` rows per domain across the entire run!)**

Consequence: Neither historical arm learned pin-based failover rebinding (`rebind = 0.00%` for `hegel`, `1.04%` for `generic`), and `hegel`'s `active_pin_sensitivity` at `t=5` was only `1.56%` (`alternate_pin_sensitivity = 0.00%`) despite `94.79%` irrelevant Q-pin invariance. Under uniform-trajectory sampling, `45.2%` of gradient steps are spent on `["S"]` while pin-mismatch routing (`R` and expired `O`) represents only `3.2%` of rows combined.

### Root Cause 3 — 32-Parent Memorization (`loss -> 0.0027..0.015`) Without Pin-Orbit Routing Diversity
With only 32 TRAIN parents/domain (`96` total parents) and 4 coarse shocks, all three arms drove training loss to near zero (`0.0027`–`0.015`) while generalizing poorly to unseen pin-flip combinations (16 flip masks per anchor in Battery 3) and unseen `D3` arithmetic.

---

## 4. Proposed Route B Escalation Options (For Tier-W Ruling Before Spending Route B Budget)

The user explicitly authorized Route B (`<= +40.0000 GPU-h` cap, `0` RLOO) **if Route A is insufficient**. Before spending any Route B GPU-h, we request Tier-W's ruling between **two concrete, disciplined Route B paths** (both strictly preserving `xpsr96_dev` and all sealed splits `DEV-128`/`SEALED_CONFIRM`/`LOCKED_PILOT`/`D4` untouched):

### Path B1 — Pure SFT-Data & Scale Upgrade First (`XPSR_SFT_256U_BALANCED`, `~7–9 GPU-h`, 0 R1 yet)
1. **Scale `xpsr_train` from `32` to `64` parents/domain (`768` worlds)** and re-certify CPU disjointness first (`0` overlap with `xpsr96_dev` and sealed splits).
2. **Audit/Fix TRAIN-only parameter digit-length coverage (WITHOUT touching `DEV` or sealed splits)**:
   - Either **(B1a, zero change to `families.py`)**: Keep `families.py` 100% frozen and test whether `64` parents + balanced `8,192` rows + `256u` fixes D3 (risk: if `families.py` STILL emits 0% 1-digit numerators in `D3` TRAIN, the digit-length OOD shift `[-445/8..447/8]` vs `[-7/8..7/8]` may persist!).
   - Or **(B1b, TRAIN-only support-matched disjoint parameters)**: Keep `xpsr96_dev` (`[-7/8..7/8]`, `[2..10]`) and all sealed splits 100% frozen, while expanding `xpsr_train`'s parameter generator (via a strictly disjoint `xpsr_train`-only family or mixed-magnitude disjoint parameter pool — e.g., disjoint 1-digit/2-digit fractions with denominator `4`/`8`/`16` or disjoint small integers & fractions such as `{±1/4, ±3/4, ±9/8..±31/8}` and D1 scales `{11..64}` + mixed 1-char/2-char disjoint unit aliases) so the model learns digit-length-invariant arithmetic without ever touching any DEV/CONFIRM parameter value! *(Note: even simpler, check if `D3` allows disjoint denominators or small numerators like `9/8..23/8` + `1/8`-step 1-digit values held out strictly by `(domain, parent)` or wait: `DEV` uses ALL 8 odd eighths `{-7/8, -5/8, -3/8, -1/8, 1/8, 3/8, 5/8, 7/8}`! That is WHY `families.py` excluded `[-7/8..7/8]` from `TRAIN`! Even 2-digit values `±9/8..±31/8` plus exact `±1/4, ±3/4` — or teaching arithmetic across `{1/4, 3/4, 5/4, 7/4, 9/8, ..., 31/8}` — gives 1-digit numerator tokens `[1,4], [3,4], [5,4], [7,4]` while keeping **100% disjointness** from DEV's `±1/8..±7/8`!)*
3. **Action-Verb & Routing-Balanced `8,192`-Row SFT Bank (`256` updates, matched identically across all 3 arms)**:
   - Down-sample trivial `["S"]` from `45.2%` to `~15%`.
   - Up-weight critical decision verbs (`L`, `W`, `R`, `expired-O`, `unrelated-O`) AND include **TRAIN-only synthetic pin-orbit routing rows** (exact 16-mask independent pin interventions applied strictly to `xpsr_train` worlds, using each arm's own realizable public teacher: `HegelPublicTeacher`, `GenericPublicTeacher`, `CurrentSafeTeacher`, `0` conflicts!) so `R` (`rebind`) and `expired-O` (`refresh`) each represent `>= 10–15%` of routing supervision instead of `1.6%`!
4. **Gate before R1**: Evaluate `XPSR_SFT_256U_BALANCED` on `xpsr96_dev` (`~7–9 GPU-h` total). Release conditional frozen `R1.1` (`~20–23 GPU-h`) ONLY if `256u` balanced SFT passes the competence gate and shows a genuine `Hegel` vs `Generic` / `Current` question that frozen `R1.1` can sharpen!

### Path B2 — Keep `families.py` 100% Untouched + Verb-Balanced `8,192` Rows + `256u` SFT + Conditional Frozen `R1.1`
- Same verb-balanced + TRAIN-only pin-orbit SFT bank (`64` TRAIN parents/domain, `8,192` rows/arm, `256u`), **WITHOUT** modifying `families.py`'s `TRAIN` parameter generator at all, plus optional multi-digit-to-1-digit generalization check. If `D3` still exhibits the 1-digit numerator OOD gap (`[39,8]`/`[55,8]`), document it explicitly as a benchmark parameter-support boundary or address in a follow-up CPU recertification.

---

## 5. Specific Questions for Tier-W (`6.3 Astra Pro` Max)

1. **Overall scientific reading of Route A**: Given that at just 128 SFT updates (`0` R1, `0` RLOO), `hegel` ALREADY beats `generic` significantly (`+1.0046`, 95% CI `[+0.3483, +1.6738]`, `LCB95 = +0.4508 > 0`), dominates both `generic` and `current` on `D1` (`5.70` vs `3.48`/`2.95`) and `D2` (`5.43` vs `4.39`/`4.50`), maintains `100.00%` syntax validity, `94.79%` irrelevant Q-pin invariance at `t=5`, and a `-0.6208` / `50%` deranged-copy causal payload-permutation drop, do you agree that Route A **validates the core mechanism signal** while cleanly diagnosing SFT data/distribution under-training?
2. **Path B1b (disjoint 1-digit-numerator TRAIN support e.g. `±1/4, ±3/4, ±5/4, ±7/4` + small 2-digit eighths, zero change to DEV/sealed splits) vs Path B1a/B2 (keep `families.py` 100% frozen)**: Which do you recommend to eliminate the `D3` `[-445/8..447/8]` vs `[-7/8..7/8]` digit-length artifact without compromising strict TRAIN/DEV parameter disjointness?
3. **TRAIN-only Pin-Orbit & Verb-Balanced SFT Bank**: Do you approve down-sampling `["S"]` (`45.2% -> ~15%`) and adding TRAIN-only independent pin-flip routing rows (strictly arm-visible public teachers, identical budget across all 3 arms, `0` conflicts, `0` DEV leakage) so `R` (`failover rebind`) and `expired-O` rise from `1.6%` to `~12–15%`?
4. **R1.1 Release Gate**: Confirm whether Route B should execute **SFT-only (`256u`, `8,192` rows/arm, `~7–9 GPU-h`) first**, and hold frozen `R1.1` (`23 GPU-h`) strictly conditional on passing the `256u` competence gate + fresh repricing.
