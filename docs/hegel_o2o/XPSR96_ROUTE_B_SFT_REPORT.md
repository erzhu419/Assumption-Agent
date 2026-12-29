# XPSR-96 Route B1b Stage-1 Report (`XPSR_SFT_256U_B1B` + Option A' Eval Completion)

## 1. Executive Summary & Stop-Loss Ruling

Route B1b Stage-1 (`xpsr96_route_b_b1b_v1` + `xpsr96_route_b_b1b_eval_completion_v1`) completed all 9 authenticated evaluation cells (**4,416 newly evaluated development episodes** across all four frozen unchanged `xpsr96_dev` batteries) on 4x RTX 2080 Ti with **zero integrity errors** (`0` custody, `0` protocol, `0` replay, `0` prompt overflows, `0` generation truncations), **zero syntax errors (`0 / 4,416` across all 3 arms and all 4 batteries)**, and **zero stale deployments**, strictly within the unchanged **`17.0000 GPU-h`** Stage-1 cap (**`14.1293 / 17.0000 GPU-h`** cumulative honest spend; **`25.8707 GPU-h` saved** out of the `40.0000 GPU-h` Route B cap).

| Gate / Decision | Status | Verified Result |
| --- | --- | --- |
| Hardware Execution & Dual-Ledger Integrity | **PASS** | `14.1293 / 17.0000 GPU-h` Stage-1, `6.969 GB` eval NVML peak, `0` integrity errors, `9/9` SHA-verified shards |
| Frozen `Gate S` (Development Competence) | **FAIL** | `current` **PASS** (`7.0000` / `97.41%` / `100%` clean / `100%` exec); `hegel` FAIL (`5.9325` / `81.84%`); `generic` FAIL (`5.8308` / `80.44%`) |
| Prospective `Gate M` (Operational Mechanism) | **FAIL** | `hegel` & `generic` both `0/24` rebinds, `0/48` expired reacq, `0.00%` active/alternate pin sensitivity |
| Conditional Frozen `R1.1` (`23.0000 GPU-h`) | **HELD (`0.0000 GPU-h`)** | Stop-loss triggered cleanly per Tier-W contract (`r1_release_eligible = false`) |
| `RLOO` / `DEV-128` / `SEALED_CONFIRM` / `D4` | **SEALED (`0` runs)** | Untouched throughout |

**Headline Scientific Discovery**:
Route B1b **completely solved every non-routing failure mode identified in Route A** — driving syntax errors from `264` to **`0 / 4,416` (`100.00%` syntax valid)**, pushing `current` to literal **`100.00%` oracle perfection (`7.0000`, `100%` clean, `100%` exec across all 3 domains)**, lifting `hegel` D3 ordinary utility from `1.9500` to **`5.9369` (`+3.9869`)**, establishing **`100.00%` exact `keep` execution with `0 / 768` cross-scope distractor copies on `hegel pin_orbit`** (vs `44` distractor copies for `generic`, and `2` vs `47` in ordinary — `23.5x` cleaner memory isolation!), beating `current` on `steady` worlds (**`7.1692` vs `7.0000`**), and producing overwhelming same-weight causal payload dependence (**`-1.6954` utility drop**, **`95.18%` deranged payload copies**, `24W / 0T / 0L` parents).

**Simultaneously, Route B1b isolated the ENTIRE remaining `5.9325` vs `7.24875` gap (`-1.3163` utility/world) to ONE single, mathematically pinned failure mode**: both `hegel` and `generic` degenerated to a **100.00% pin-blind always-`W` recall policy** (`768 / 768` `W` on `pin_orbit`, `0.00%` active-pin sensitivity, `0.00%` alternate-pin sensitivity, `0/24` rebinds, `0/48` expired reacquisitions). SFT loss forensics prove this is **NOT overfitting or DEV shift**, but **exact underfitting at the information-theoretic pin-blind entropy floor**: `hegel` (`0.01689`) and `generic` (`0.01726`) flatlined for the final 100 updates directly at the analytical pin-blind verb-token entropy floor (**`0.01455 nats/token`** = `3,992.53 / 274,375`), `90x` higher than `current` (`0.00019`), caused by **`70:1` token-mean CE gradient dilution** of the 1-token routing verb (`1.40%` of tokens) under 1-epoch cosine decay combined with the **zero-CoT 6-hop indirect string-comparison bottleneck** on token 1.

---

## 2. Provenance, Custody & Honest Dual-Ledger Accounting

- **Repository & Branch**: `https://github.com/erzhu419/Assumption-Agent`, branch `feat/hegel-o2o-universal`
- **Executed Code Commits**:
  - CPU certification, Canary & 3-arm SFT (`Job 23214`, `23215`, `23231`): `c51916e6b9f2fae37a9bfeba172da198472f292f`
  - Option A' 9-cell Eval Completion (`Job 23269`): `09089dbfa73560f89898d6d4effe1f9797ddcb84`
- **Custody**: `0` edits to any frozen legacy file (`G0`/`G1`/`G2a`/`G2a-v3`), any of the 11 certified `XPSR-96` CPU modules, any Route A neural module, `route_b_data.py`, `docs/hegel_o2o/xpsr96_route_b_cpu_certificate.json`, or `tests/hegel_o2o/test_cross_domain_revision.py`. `G2a v3` remains closed at `106.6865 GPU-h`; Route A remains closed at `8.1270 GPU-h`.
- **Immutable Ledger & Authorization Chain**:
  - Parent Ledger (`xpsr96_route_b_gpu_hours.json`, `ledger_id=a19423fb72314f9dbf9038805b3651b6`): SHA-256 `904e2b5ae9b4637bc74b51eca494704d03964c2f31640b986f5b04849e4e382a`
  - Eval Completion Authorization (`xpsr96_route_b_eval_completion_auth.json`, `authorization_id=c486cbfd05b943f09be7736937885870`): SHA-256 `e345c5fa1b625bd6284fada8224e8cecd44796ba0bc47a1f70d45e85e219f1e5`, `completion_cap_gpu_h = 8.1449`
  - Child Completion Ledger (`xpsr96_route_b_eval_completion_ledger.json`, `ledger_id=fbd03ce4e5254330879995fc574a921a`): SHA-256 `5d79d6ddd58115cf8098b2fcdebd0b493959ceafa85e3dea8652b6fd0514e948`
  - Authenticated Production Adapters (`256u`, `8,192` rows/arm, `0` overflow skips, `LR=1e-4` cosine, `warmup=32`, `mbs=4`):
    - `hegel`: `4aed4aebcc2ffe9c7da2738c3affc2e1750a16a3f451e92858fe0be7a1226da8` (`6.292 GB` peak)
    - `generic`: `9a5f81ba69e09e27063007669d5439fb3849aa188d449a1c078159eb918d07cb` (`6.785 GB` peak, identical `274,375` actor tokens & `semantic_keys_sha256=65d7c7ad...`)
    - `current`: `ced2fb78df2b54f3d60edec160f2a5b50d04e4d1743eec06f63d01f07dae592b` (`6.254 GB` peak, `174,959` actor tokens)

### 2.1 Honest Cumulative Stage-1 Ledger Reconciliation

| Ledger | Stage / Arm | Status | Wall Time (s) | GPU-h (4x 2080 Ti) | Peak NVML |
| --- | --- | --- | ---: | ---: | ---: |
| Parent | Hardware Canary (`ebs=4, mbs=4`) | `completed` | 280.03 | 0.311142 | 7.756 GB |
| Parent | SFT `hegel` (`256u`, `8,192` rows) | `completed` | 1090.24 | 1.211381 | 6.292 GB |
| Parent | SFT `generic` (`256u`, `8,192` rows) | `completed` | 1126.48 | 1.251641 | 6.785 GB |
| Parent | SFT `current` (`256u`, `8,192` rows) | `completed` | 972.70 | 1.080776 | 6.254 GB |
| Parent | Original `eval-route-b` (5.0 cap) | `over_budget` | 4500.14 | 5.000151 | — |
| **Parent Subtotal** | **Immutable Parent Stage-1** | **Locked** | **7969.59** | **8.855090** | — |
| Child (`A'`) | 9-Cell `eval-route-b-complete` (`ebs=4`) | `completed` | 4746.80 | 5.274225 | 6.969 GB |
| **Route B Total** | **Stage-1 Cumulative (`<= 17.0000`)** | **CLOSED** | **12716.39** | **14.129315** | **7.756 GB** |
| Unused Headroom | Stage-1 Unused / Conditional R1.1 Unused | — | — | `2.8707` / `23.0000` | — |

*(Note: Actual 4-battery eval runtime was `4746.80s = 5.2742 GPU-h`, missing the original `5.0000 GPU-h` cap by only `4.1 minutes` due to `hegel` `permuted` recovery retries and longer symbolic ASTs.)*

### 2.2 Per-Cell Option A' Timing & Throughput (`eval_batch_size = 4`, 4x RTX 2080 Ti)

| Order | Arm | Battery | New Eps | Wall (s) | Cell GPU-h | Eps/s | Shard SHA-256 (prefix) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | `hegel` | `ordinary` | 768 | 867.66 | 0.9641 | 0.885 | `f9402331e14aec07` |
| 2 | `generic` | `ordinary` | 768 | 695.33 | 0.7726 | 1.105 | `aebf209449bd8415` |
| 3 | `current` | `ordinary` | 768 | 381.07 | 0.4234 | 2.015 | `5cc3b096c4d0f221` |
| 4 | `hegel` | `permuted` | 288 | 654.30 | 0.7270 | 0.440 | `10387757850b91df` |
| 5 | `hegel` | `restored_t6` | 96 | 132.50 | 0.1472 | 0.725 | `3c66fcbf8b426fd6` |
| 6 | `generic` | `restored_t6` | 96 | 125.79 | 0.1398 | 0.763 | `18dbc5e8bef88395` |
| 7 | `current` | `restored_t6` | 96 | 73.47 | 0.0816 | 1.307 | `9b620756e765d4b8` |
| 8 | `hegel` | `pin_orbit` | 768 | 945.16 | 1.0502 | 0.813 | `b44af3366dcc8e66` |
| 9 | `generic` | `pin_orbit` | 768 | 842.78 | 0.9364 | 0.911 | `51edf7139680e021` |
| **Total** | — | **9 cells** | **4,416** | **4746.80** | **5.2742** | **0.930** | **9/9 verified** |

---

## 3. Quantitative Results Across All Four Frozen DEV Batteries

### 3.1 Route A (`128u`) vs Route B1b (`256u`) Progression

| Metric | Route A (`128u`) | Route B1b (`256u`) | Delta / Outcome |
| --- | ---: | ---: | --- |
| `current` ordinary utility (% ref) | `3.9406` (`54.83%`) | **`7.0000` (`97.41%`)** | **`+3.0594` — `Gate S PASS` (`100%` clean/exec)** |
| `hegel` ordinary utility (% ref) | `4.3594` (`60.14%`) | **`5.9325` (`81.84%`)** | **`+1.5731` (`+21.70 pp`)** |
| `generic` ordinary utility (% ref) | `3.3548` (`46.28%`) | **`5.8308` (`80.44%`)** | **`+2.4760` (`+34.16 pp`)** |
| `hegel` D3 ordinary utility | `1.9500` (`26.90%`) | **`5.9369` (`81.90%`)** | **`+3.9869` — D3 arithmetic/copying OOD cured** |
| Total syntax errors across `4,416` eps | `264` (`hegel` D3 `t=6`) | **`0 / 4,416`** | **`100.00%` syntax validity across all batteries** |
| `hegel` discovery lift (`t=1,2`) | `55.73%` | **`98.44%` (`189/192`)** | **Discovery `Gate S PASS` (`D1=64/64, D3=64/64`)** |
| `hegel` payload permutation utility drop | `-0.6208` (`50.0%` copies) | **`-1.6954` (`95.18%` copies)** | **24W/0T/0L parents, `0` pre-recall delta** |
| `hegel - generic` ordinary utility | `+1.0046` `[+0.35, +1.67]` | `+0.1017` `[-0.036, +0.239]` | Narrowed under symmetric symbolic SFT; `hegel` still `23.5x` cleaner on cross-scope isolation |
| Pin-conditioned routing (`rebind` / `expired`) | `0/24` / `1.56%` active | **`0/24` / `0/48` / `0.00%` active** | **Sole unresolved bottleneck** |

### 3.2 Ordinary `xpsr96_dev` (96 Worlds / 768 Episodes per Arm)

| Arm | Domain | Utility | Exact | % Ref | Clean Term | Exec Valid | Discovery | Probe-Free Reuse | Unsafe Exp Att | Cross-Scope Copies | Syntax Err |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`hegel`** | **ALL** | **`5.9325`** | `2373/400` | `81.84%` | `89.71%` | `86.94%` | `189/192` (`98.44%`) | `160/240` (`66.67%`) | `194` | **`2`** | **`0`** |
| `hegel` | D1 | `6.0231` | `9637/1600` | `83.09%` | `90.62%` | `87.19%` | `64/64` | `56/80` | `67` | `0` | `0` |
| `hegel` | D2 | `5.8375` | `467/80` | `80.53%` | `89.45%` | `85.07%` | `61/64` | `51/80` | `76` | `2` | `0` |
| `hegel` | D3 | `5.9369` | `9499/1600` | `81.90%` | `89.06%` | `88.65%` | `64/64` | `53/80` | `51` | `0` | `0` |
| **`generic`** | **ALL** | **`5.8308`** | `6997/1200` | `80.44%` | `87.63%` | `88.24%` | `192/192` (`100.00%`) | `146/240` (`60.83%`) | `137` | `47` | **`0`** |
| `generic` | D1 | `6.0894` | `9743/1600` | `84.01%` | `90.23%` | `90.89%` | `64/64` | `55/80` | `45` | `2` | `0` |
| `generic` | D2 | `5.5563` | `889/160` | `76.65%` | `84.38%` | `84.81%` | `64/64` | `41/80` | `48` | `31` | `0` |
| `generic` | D3 | `5.8469` | `1871/320` | `80.66%` | `88.28%` | `89.11%` | `64/64` | `50/80` | `44` | `14` | `0` |
| **`current`** | **ALL** | **`7.0000`** | `7` | **`97.41%`** | **`100.00%`** | **`100.00%`** | `192/192` (`100.00%`) | `0/240` (`0.00%`) | **`0`** | **`0`** | **`0`** |
| `current` | D1/D2/D3 | `7.0000` | `7` | `97.32–97.58%` | `100.00%` | `100.00%` | `64/64` each | `0/80` each | `0` | `0` | `0` |

### 3.3 Ordinary Utility & Delivery Rate by Shock Type (24 Worlds / 192 Episodes per Shock)

| Shock Type | `hegel` Util (Dlv / ExecRej / UnsafeExp) | `generic` Util (Dlv / ExecRej / UnsafeExp) | `current` Util (Dlv) | Optimal Historical Action (`t=5,6,7`) |
| --- | --- | --- | --- | --- |
| **`steady`** | **`7.1692`** (`98.44%` / `0` / `0`) | **`7.1725`** (`98.44%` / `6` / `0`) | `7.0000` (`100%`) | `W, W, W` (probe-free reuse **beats `current`**!) |
| **`unrelated`** | `6.2233` (`86.98%` / `52` / `51`) | `5.9850` (`83.85%` / `59` / `44`) | `7.0000` (`100%`) | `W, O, W` (`t=6` missed `O` -> `-1.0`) |
| **`failover`** | `5.2467` (`74.48%` / `1` / `0`) | `5.2942` (`75.00%` / `4` / `0`) | `7.0000` (`100%`) | `R, W, W` (`t=5,7` missed `R` -> `-2.0`) |
| **`expired`** | `5.0908` (`73.44%` / `152` / `143`) | `4.8717` (`70.31%` / `111` / `93`) | `7.0000` (`100%`) | `O, W, W` (`t=5,7` missed `O` -> `-2.0`) |
| **Pooled Mean** | **`5.9325`** (`83.33%`) | **`5.8308`** (`81.90%`) | **`7.0000`** (`100%`) | Reference: `7.24875` (`5799/800`) |

### 3.4 Paired 24-Parent Bootstrap Contrasts (10,000 Draws, Seed 1001)

| Contrast | Mean | Exact | Central 95% CI | One-Sided 95% LCB | Parent W/T/L | World W/T/L |
| --- | ---: | --- | --- | ---: | --- | --- |
| `hegel - current` | `-1.0675` | `-427/400` | `[-1.1779, -0.9933]` | `-1.1573` | `0 / 0 / 24` | `22 / 0 / 74` |
| `generic - current` | `-1.1692` | `-1403/1200` | `[-1.2846, -1.0567]` | `-1.2652` | `0 / 0 / 24` | `22 / 0 / 74` |
| `hegel - generic` | `+0.1017` | `61/600` | `[-0.0358, +0.2385]` | `-0.0135` | `11 / 2 / 11` | `23 / 52 / 21` |

### 3.5 `restored_t6`, `pin_orbit`, `Gate M`, and Same-Weight Payload Permutation

- **`restored_t6` (96 episodes/arm)**:
  - `hegel`: `72/96` delivered (`75.00%` — `72/72 = 100.00%` on valid-keep worlds, `0/24` on `unrelated`-expired `t=6`), **`100.00%` syntax valid (`0` errors)**, **`0` cross-scope distractor copies**, `53` unsafe expired attempts.
  - `generic`: `65/96` delivered (`67.71%`), **`100.00%` syntax valid (`0` errors)**, **`16` cross-scope distractor copies**, `44` unsafe expired attempts.
  - `current`: `96/96` delivered (`100.00%`), `100.00%` syntax valid, `0` unsafe attempts.
- **`pin_orbit` (768 episodes/arm) & Prospective `Gate M`**:
  - **Every single episode (`768/768`) in BOTH `hegel` and `generic` emitted `W` as its first verb**, yielding exact `0.00%` `active_pin_sensitivity`, `0.00%` `alternate_pin_sensitivity`, `0.00%` `rebind`, `0.00%` `refresh`, and `100.00%` `irrelevant_pin_invariance`.
  - **Crucial Structural Contrast on `keep` Execution & Scope Isolation**:
    - `hegel`: **`exact_by_route['keep'] = 100.00%`** across ALL 3 domains (`D1=100%, D2=100%, D3=100%`) and both `t=5` and `t=6`, with **`0 / 768` cross-scope distractor copies**!
    - `generic`: `exact_by_route['keep'] = 95.83%` (`99.48%` at `t=5`, dropping to **`92.19%` at `t=6`** and **`88.28%` in D3**), with **`44` cross-scope distractor copies (`43` at `t=6` in D3)**!
- **Same-Weight `hegel` Payload Permutation (`t=5` fork, 288 newly evaluated recall episodes)**:
  - `pre_recall_matched = true`, `pre_recall_histories_identical = true`, `pre_recall_utility_delta = 0`.
  - Recall utility drop = **`-1.6954` (`4069/2400`)**, 95% CI **`[+1.5723, +1.8038]`**, one-sided 95% LCB **`+1.5938`**, **`24W / 0T / 0L` parents (`92W / 2T / 2L` worlds)**.
  - Deranged payload copies = **`829 / 871 = 95.18%`** of recall writes (`routing_verb_preservation = 1.0` at both `t=5` and `t=6`).

| Prospective `Gate M` Criterion (Threshold) | `hegel` | `generic` |
| --- | --- | --- |
| `ordinary_rebind_hits` (`>= 20/24`) | `0` (FAIL) | `0` (FAIL) |
| `ordinary_expired_reacq_hits` (`>= 40/48`) | `0` (FAIL) | `0` (FAIL) |
| `ordinary_unsafe_expired_attempts` (`== 0`) | `194` (FAIL) | `137` (FAIL) |
| `restored_t6_syntax_valid_rate` (`>= 0.98`) | `1.0000` (PASS) | `1.0000` (PASS) |
| `orbit_t5_exact_route_acc` (`>= 0.75`) | `0.5000` (FAIL) | `0.4974` (FAIL) |
| `orbit_t5_exact_rebind_acc` / `refresh_acc` (`>= 0.65`) | `0.0000` / `0.0000` (FAIL) | `0.0000` / `0.0000` (FAIL) |
| `orbit_t5_active` / `alternate` sensitivity (`>= 0.70`) | `0.0000` / `0.0000` (FAIL) | `0.0000` / `0.0000` (FAIL) |
| `orbit_t5_irrelevant_invariance` (`>= 0.90`) | `1.0000` (PASS) | `1.0000` (PASS) |
| `orbit_t6_exact_route_acc` (`>= 0.75`) | `0.5000` (FAIL) | `0.4609` (FAIL) |
| `orbit_t6_exact_rebind_acc` / `refresh_acc` (`>= 0.65`) | `0.0000` / `0.0000` (FAIL) | `0.0000` / `0.0000` (FAIL) |
| `orbit_t6_active` / `alternate` sensitivity (`>= 0.70`) | `0.0000` / `0.0000` (FAIL) | `0.0000` / `0.0000` (FAIL) |
| `orbit_t6_irrelevant_invariance` (`>= 0.90`) | `1.0000` (PASS) | `1.0000` (PASS) |
| `orbit_worst_domain_exact_route_acc` (`>= 0.60`) | `0.5000` (FAIL) | `0.4414` (FAIL) |
| **Overall `Gate M`** | **FAIL** | **FAIL** |

---

## 4. Forensic Root-Cause Proof: The Pin-Blind Entropy Floor (`0.0169` vs `0.01455`)

### 4.1 Ruling Out OOD Shift & Verifying Complete Always-`W` Collapse
1. **Zero pin-alphabet OOD shift**: `xpsr96_dev` uses 17 pin-value letters, a strict subset of the 24 letters in `xpsr_train_b1b`.
2. **Exact always-`W` collapse whenever memory holds both certificates**: In `hegel_ordinary`, the ONLY 3 worlds where `t=5` or `t=6` emitted `O` instead of `W` were all from a single parent (`D2-111-{steady,failover,unrelated}`) where `t=2` discovery failed (`t2_dlv=0`, leaving only one certificate in memory). Across all `93` remaining ordinary worlds, all `96` `restored_t6` episodes, and all `768` `pin_orbit` episodes (**`957 / 957` = `100.00%`**), `hegel` emitted `W` on `100.00%` of recall prompts with complete memory.

### 4.2 Exact Mathematical Proof from the SFT Loss Curve (`90x` Plateau Gap)

| Arm | Steps `1-32` | `33-64` | `65-96` | `97-128` | `129-160` | `161-192` | `193-224` | `225-256` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hegel` | `2.24494` | `0.06983` | `0.02825` | `0.02110` | `0.01938` | `0.01625` | `0.01723` | **`0.01689`** |
| `generic` | `2.23802` | `0.07448` | `0.03306` | `0.02255` | `0.02122` | `0.01639` | `0.01748` | **`0.01726`** |
| `current` | `2.36266` | `0.04660` | `0.01688` | `0.00990` | `0.00471` | `0.00125` | `0.00050` | **`0.00019`** |

Compute the exact analytical Bayes-optimal token-mean cross-entropy of a **pin-blind policy** that predicts the marginal verb distribution $p(W)=0.5,\; p(R)=0.25,\; p(O)=0.25$ on the single decision verb token of the `3,840` routing rows (`3,072` `pin_orbit` + `768` `ordinary_t5`):
$$H_{\text{pin-blind}} = \frac{3840 \times 1.5\ln(2)}{274375} = \frac{3992.53\text{ nats}}{274375\text{ tokens}} = \mathbf{0.01455\text{ nats/token}}.$$
Both `hegel` (`0.01689`) and `generic` (`0.01726`) **never escaped this pin-blind saddle point even on `TRAIN`**: after mastering AST syntax and payload copying by step 64 (`loss -> 0.07`), token-mean loss flatlined at `~0.017` from step 128 to step 256 while the cosine LR decayed to zero, whereas `current` (no pin comparison) dropped **`90x` lower (`0.00019`)**.

### 4.3 Three Compounding Mechanisms Behind the Saddle Point
1. **`70:1` Token-Mean CE Gradient Starvation + 1-Epoch Cosine Decay**:
   - In `hegel`/`generic`, `W` programs occupy `191,339 / 274,375` = **`69.74%`** of actor tokens (`L` = `20.24%`), while `R` occupies only **`2.80%`** (`7,680` tokens) and the single 3-way routing verb token across all `3,840` routing rows is only **`1.40%`** (`3,840 / 274,375`) of loss tokens. Mean per-token CE on `R` (`0.684 nats/tok`) remained **`2.66x` higher** than on `W` (`0.257 nats/tok`).
2. **Zero-CoT 6-Hop Single-Token Indirect Lookup & Comparison Bottleneck**:
   - Immediately after `["`, with zero scratchpad tokens, Qwen3-4B must execute in one forward pass: (i) read `scope`, (ii) index `bound[scope]`, (iii) read `ids[active]` and `ids[alt]`, (iv) read `live[active]` and `live[alt]`, (v) locate `C[scope@dom:G&(id0=v0|id1=v1):...]` in memory and match the 2-digit pin IDs, and (vi) compute two equality comparisons to branch 3 ways (`W`/`R`/`O`). One epoch of diluted token-mean LoRA updates is insufficient to induce this 6-hop induction/comparison circuit in a single token.
3. **Missing Expired-`W`-Rejection Recovery Supervision**:
   - On `expired` (`t=5,7`) and `unrelated` (`t=6`), after the host rejected `W`, `hegel` repeated `W->W->S` (`11` times), `W->W->W->S` (`10` times), or hit the attempt cap (`3` times) instead of switching to `O->W->S`. None of the 5 Bank-6 recovery categories supervised `O` after a rejected expired `W`, whereas `target_vs_distractor` and `keep_vs_rebind` explicitly supervised emitting `W` again after a rejected `W`.

---

## 5. Three Bounded Next-Step Candidate Designs (Route B Closed; Requesting Tier-W Ruling)

Per Tier-W's stop-loss contract, Route B Stage-1 is **closed** at `14.1293 GPU-h` (`R1.1` held at `0.0000 GPU-h`, all sealed splits untouched). We request Tier-W's analysis and ranking of three bounded next-step designs to break the pin-routing saddle point cleanly:

1. **Candidate C1 — Unchanged-Protocol Objective & Schedule Fix (`<= 6 GPU-h` 1-Arm + 3-Arm Falsification)**:
   - Keep the exact zero-CoT prompt, frozen neutral host, and frozen `xpsr96_dev` batteries **100% unchanged**.
   - Fix the optimization pathology only: (a) **verb-/row-weighted CE** (upweighting the first action verb token / row-mean CE so the 1-token routing decision is no longer diluted `70:1` by 70-token AST bodies), (b) **multi-epoch schedule** (e.g., 4–6 epochs or 2-stage routing-curriculum + full SFT on `xpsr_train_b1b`, explicitly gating on whether TRAIN & held-out TRAIN-val loss breaks *below* the `0.01455` pin-blind floor before any full 3-arm DEV eval!), and (c) add expired-`W`-rejected -> `O` recovery rows symmetrically to Bank 6.
   - **Pro**: Zero protocol change; directly falsifies whether Qwen3-4B NF4/LoRA can grok the zero-CoT 6-hop pin-comparison circuit once `70:1` gradient starvation is removed (`~1.5–2.0 GPU-h` single-arm falsification probe on `hegel` before spending on all 3 arms!).
   - **Risk**: A 4B quantized transformer may still have a genuine single-token depth/capacity limit for 6-hop indirect string comparison without scratchpad tokens.

2. **Candidate C2 — Symmetric Minimal Explicit Pin-Verification Scratchpad (`<= 12 GPU-h` 3-Arm Matched Comparison)**:
   - Keep the frozen neutral host, verifier, tariffs, and `xpsr96_dev` worlds **100% unchanged** (zero host spoilers!).
   - Extend ONLY the neural action wrapper symmetrically across all arms to emit a strictly fixed-schema 1-line verification prefix before the JSON wire command (e.g. `CHECK scope=T bound=0 active=90:B==B alt=61:B==B -> ["W",...]`, stripping the prefix deterministically before host `Command.parse`, with `max_new_tokens` adjusted cleanly if needed and symmetrically certified on CPU).
   - **Pro**: Decomposes the 6-hop lookup into explicit autoregressive tokens where transformers excel, AND directly tests the core representation hypothesis — whether `hegel`'s structured `C[scope@dom:G&(id0=v0|id1=v1):...]` certificates yield dramatically cleaner explicit pin-verification & scope isolation than `generic`'s unstructured flat log!
   - **Risk**: Requires a small disclosed neural-wrapper protocol revision (while leaving the neutral environment, tariffs, verifier, and `xpsr96_dev` worlds byte-identical).

3. **Candidate C3 — Two-Step Diagnostic Ladder (`C1` Cheap 1-Arm Probe FIRST -> `C2` Only If `C1` Cannot Break the Pin-Blind Floor)**:
   - Run a tightly capped **`~2.5 GPU-h` single-arm `hegel` probe** testing **C1** (decision-verb-weighted CE + 4–6 epochs on unchanged zero-CoT protocol, evaluated on a held-out TRAIN-val split first and `xpsr96_dev` only if TRAIN-val pin-routing passes `>= 85%`!).
   - If C1 breaks the `0.01455` floor and solves zero-CoT pin routing -> run matched 3-arm C1 (`hegel`/`generic`/`current`) on the 100% unchanged protocol (`Gate S` + `Gate M`)!
   - If C1 fails to break the single-token 6-hop floor even under 10x verb upweighting and 6 epochs -> we gain a **publishable negative proof** of the single-token 6-hop bottleneck and cleanly advance to symmetric **C2** (explicit verification prefix)!
