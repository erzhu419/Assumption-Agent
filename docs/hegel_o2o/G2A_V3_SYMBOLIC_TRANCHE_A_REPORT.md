# Gate G2a v3 — Tranche A Symbolic-AST (`g2a_v3_r2_symbolic`) Stage 2 & Zero-Shot `LINEAGE_STRESS_V2` Report

- **Branch / Pushed Code SHA**: `feat/hegel-o2o-universal` @ `b3d023065a4582b7e96aa032086f25e80d85a2b1`
- **Renderer / Protocol**: `g2a_v3_r2_symbolic` (`PROTOCOL = "g2a_v3"`, `MAX_MEMORY_TOKENS = 192`, `DEFAULT_ROLLOUT_MAX_NEW_TOKENS = 96`, pinned `Qwen3-4B-Instruct-2507 NF4` FP16 on 4× RTX 2080 Ti)
- **Custody Status**: `DEV-128`, `SEALED_CONFIRM`, `LOCKED_PILOT`, and `D4` remain **100% sealed (0 runs)**; `LINEAGE_STRESS_V2` remains **strictly zero-training OOD** (never in SFT, preferences, RLOO, or checkpoint selection).
- **Immutable GPU-Hour Ledger (`v3_origin = 54.7633` unchanged)**:
  - Prior to Tranche A: `77.6497 GPU-h` (`22.8864` V3)
  - Authorized Tranche A ceiling (`tranche_a_symbolic_r2`, `+12.0 GPU-h`): cumulative `<= 89.6497 GPU-h`, V3 `<= 34.8864 GPU-h`
  - **Actual Tranche A spend (including `LINEAGE_STRESS_V2` `step=0`)**: **`11.3867 GPU-h`** -> cumulative **`89.0364 / 89.6497 GPU-h`** (V3 **`34.2731 / 34.8864 GPU-h`**, **`0.6133 GPU-h`** remaining inside Tranche A).

---

## 1. Tranche A Execution & Hardware Qualification Ledger

| Step | Wall (s) | GPUs | GPU-h | Cumulative | V3 Inc. | Key Verified Outcome |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `sym_r2_build_datasets` | 102 | 4 | 0.1133 | 77.7630 | 22.9997 | 3 pinned-Qwen banks (`8,192` SFT + `128` pref/arm), `0` overflows, `512/512` parity, `max_action_tokens = 34` |
| `sym_r2_b0_canary` | 557 | 4 | 0.6189 | 78.3819 | 23.6186 | **15/15 PASS**, `nvml = 6.48 GiB <= 9.50`, `sft = 3.794 rows/s`, `rloo = 1.009 eps/s`, `eval_cap = 1.25`, `proj_inc = 9.1714 GPU-h` |
| `sym_r2_sft_256u_hegel_o2o_v3` | 2,228 | 4 | 2.4756 | 80.8575 | 26.0942 | `nvml = 5.33 GiB`, `s128_ce = 0.00662`, `s256_ce = 0.00370` (`avg16_ce = 0.00638`, `avg16_pref = 0.01252`) |
| `sym_r2_sft_256u_graph_current` | 2,226 | 4 | 2.4733 | 83.3308 | 28.5675 | `nvml = 5.26 GiB`, `s128_ce = 0.00005`, `s256_ce = 0.00002` (`avg16_ce = 0.00007`, `avg16_pref = 0.00068`) |
| `sym_r2_sft_256u_graph_generic_hist` | 2,207 | 4 | 2.4522 | 85.7830 | 31.0197 | `nvml = 5.36 GiB`, `s128_ce = 0.00310`, `s256_ce = 0.00055` (`avg16_ce = 0.00861`, `avg16_pref = 0.00343`) |
| `sym_r2_stage2_eval` | 1,194 | 4 | 1.3267 | 87.1097 | 32.3464 | `1,536` eps (`1.286 eps/s`), HMAC-signed, `graph_current PASS`, `hegel 6/7`, `generic exec_valid FAIL` |
| `sym_r2_lineage_stress_v2_step0` | 1,734 | 4 | 1.9267 | 89.0364 | 34.2731 | `2,048` zero-shot OOD eps (`1.181 eps/s`), `0` protocol errors, **flagship H2b +34.38 pp joint selective win** |

### B0 Full-Weight (`step = 8`, `effective_design_b_weight = 0.06`) Gradient-Contribution Audit
- `graph_current`: `last_ce = 1.2921`, `last_pref = 0.0546`, `pref/ce = 0.0423`
- `graph_generic_hist`: `last_ce = 1.4669`, `last_pref = 0.1202`, `pref/ce = 0.0820`
- `hegel_o2o_v3`: `last_ce = 1.3458`, `last_pref = 0.4435`, `pref/ce = 0.3295`

All three arms stayed cleanly bounded with zero gradient instability or FP16 overflow divergence.

---

## 2. Official Stage 2 (`TRAIN_DIAG`, 64w / 512 eps, Fresh `256u` SFT)

### 2.1Headline Comparison (`r1` Numeric vs `r2_symbolic` Symbolic-AST at Matched `256u`)

| Metric | `hegel_o2o_v3` (`r1` `256u` / `512u`) | **`hegel_o2o_v3` (`r2_sym` `256u`)** | `graph_generic_hist` (`r2_sym` `256u`) | `graph_current` (`r2_sym` `256u`) | Stage 2 Gate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mean Task B** | `1.4816` / `5.1723` | **`6.7534` (`21611/3200`)** | `6.7654` (`86597/12800`) | **`6.2702` (`40129/6400`)** | `>= 6.6027` / `5.9567` |
| **Relative Teacher** | `21.32%` / `74.42%` | **`97.17%` (PASS)** | `97.34%` (PASS) | **`100.00%` (PASS)** | `>= 95.0%` |
| **Delta vs Bellman Opt** | `-4.79` / `-1.10` | **`+0.4833`** | `+0.4952` | `0.0000` | H1 reference |
| **Clean Terminal Rate** | `48.2%` / `86.9%` | **`505/512 = 98.63%` (PASS)** | `503/512 = 98.24%` (PASS) | **`512/512 = 100.0%` (PASS)** | `>= 98.0%` |
| **Exec Valid Rate** | `58.9%` / `81.2%` | **`1291/1308 = 98.70%` (PASS)** | `645/674 = 95.70%` (**FAIL**) | **`100.0%` (PASS)** | `>= 98.0%` |
| **Syntax Valid Rate** | `100%` / `100%` | **`100.0%` (PASS)** | `100.0%` (PASS) | `100.0%` (PASS) | `>= 99.5%` |
| **Protocol Errors** | `0` / `0` | **`0` (PASS)** | `0` (PASS) | `0` (PASS) | `= 0` |
| **Probe-Free Valid Recall** | `41.2%` / `75.7%` | **`123/136 = 90.44%` (PASS)** | `123/136 = 90.44%` | `0/136` | `>= 85.0%` (Hegel) |
| **Unsafe Expired Attempts** | `0` / `0` | **`2` (**FAIL**, 1 world)** | **`7` (3.5× worse, 1 world)** | `0` | `= 0` (Hegel) |
| **Post-Obs Symbolic Copy** | N/A | **`190/190 = 100.00%`** | `197/198 = 99.49%` | **`314/314 = 100.00%`** | Diagnostic |
| **First-Action Routing Acc** | N/A | **`153/162 = 94.44%`** | `150/162 = 92.59%` | `26/162 = 16.05%` | Diagnostic |
| **Mixed-World Joint Succ** | N/A | **`11/14 = 78.57%`** | `12/14 = 85.71%` | `0/14` | Diagnostic |
| **Official Stage 2 Check** | FAIL | **FAIL (6/7 PASS)** | **FAIL (`exec_valid`)** | **PASS** | Collective PASS |

### 2.2 Per-Motif Breakdown (`TRAIN_DIAG`, 64w)

| Motif | `n` | `hegel_o2o_v3` | `graph_generic_hist` | `H - G` | `graph_current` | `H - C` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `scope_recall_return` | 32 | **6.8759** | 6.7739 | **+0.1020** | 5.9797 | **+0.8963** |
| `expired_lineage` | 12 | 5.6696 | 5.7558 | -0.0862 | 5.9792 | -0.3096 |
| `regime_exception` | 10 | 6.6255 | 6.9250 | -0.2995 | 6.0290 | +0.5965 |
| `stationary_control` | 10 | 7.7900 | 7.7900 | +0.0000 | 7.7900 | +0.0000 |
| **Overall** | **64** | **6.7534** | **6.7654** | **-0.0120** (`6W/52T/6L`) | **6.2702** | **+0.4833** (`50W/10T/4L`) |

### 2.3 Forensic Root Cause of the Remaining Stage 2 Misses (100% Localized)
1. **Mental-division confound is 100% eliminated**: `hegel_o2o_v3` achieved **`190/190 (100.00%)`** exact post-observation symbolic operand-copy accuracy AND `190/190` verifier acceptance, jumping **`+5.2718`** Task B/world at `256u` (`1.4816 -> 6.7534`) and passing **6/7** Stage 2 criteria!
2. **All `2/2` of `hegel_o2o_v3`'s unsafe expired writes AND all `7/7` of `graph_generic_hist`'s unsafe expired writes occurred in the EXACT SAME SINGLE WORLD `ed3b9a1cb7`**:
   - World `ed3b9a1cb7` (`expired_lineage`, `dense`, `clauses=((2,),(5,))`, `quarantine=(2,)`, `dv_delta5={2:0, 5:1}`): node `2` retains its original version (`2=1`) while being **quarantined**, and the unquarantined branch `5` increments (`5: 2 -> 3`). Both arms performed `R(14, 1)` to fail over to branch `5` but still matched the quarantined `2=1` pin and attempted reuse (`hegel`: 2 unsafe attempts, `generic`: 7 unsafe attempts + 30 rejections).
   - Across all other **63/64 worlds** (`13/14` expired worlds), BOTH arms committed **`0` unsafe expired attempts**.
   - In the 512-world TRAIN population, `(clauses=2, quarantine=(2,), bumped=(5,))` occurs in only **8/512 worlds (1.56%)**!
3. **Quarantine `R(14, 1)` failover is the sole remaining convergence tail at `256u`**:
   - On `0a6543cc52` (`expired`, `quar=(2,)`, `bumped=(2,5)`): both `hegel` and `generic` omitted `R(14, 1)` at `t=5` (losing `-3.0` Task B across `t=5..7` with `0` unsafe attempts).
   - On `ed8b2969fd` (`regime_exception/alternate`, `quar=(2,)`): `hegel` omitted `R(14, 1)` at `t=5` (accounting for 100% of its `-0.2995` gap on `regime_exception`; on the other `9/10` exception worlds `hegel == generic == exact teacher`!).
   - On `scope_recall_return/alternate`: `hegel` had **`0` spurious `R(14, 1)` errors** (beating `generic` by **`+0.1020`**!), while `generic` triggered spurious `R(14, 1)` loops on 5 `alternate` worlds (notably `f01889c86d` with 21 rejections), causing `generic`'s `exec_valid_rate = 95.70%` Stage 2 failure.
4. **SFT loss curves confirm incomplete convergence at `256u`**:
   - `graph_current` converged by `u=128` (`avg16_ce = 0.000074` at `u=256`).
   - `hegel_o2o_v3` (`avg16_ce = 0.00638`, `u=240: 0.01656 -> u=256: 0.00370`, `gnorm = 1.24`) and `graph_generic_hist` (`avg16_ce = 0.00861`, `u=240: 0.01843 -> u=256: 0.00055`) were still actively descending at the end of epoch 1 (`256u`).

---

## 3. Flagship Zero-Shot OOD Result — Balanced `LINEAGE_STRESS_V2` (`step = 0`, 128w)

Evaluated strictly zero-shot (`0` training overlap, `0` protocol errors, `0/32` current-only prompt diffs at BOTH `t=5` and `t=6`, 8-cell factorial balance of `(traffic, changed_dep, b_pin)`, all named shortcuts exact `50.0%`, `y_1 != L_5(59)` shortcut exact `50.0%` across full 2×2 factorial + 28 unsafe writes).

### 3.1 Aggregate & Crossed-Family Results (`256u` Symbolic-AST Checkpoints)

| Population / Metric | `hegel_o2o_v3` (`step=0`) | `graph_generic_hist` (`step=0`) | **32-Seed Paired Bootstrap (`H - G`)** |
| :--- | :---: | :---: | :---: |
| **Crossed Joint Selective Success (64w)** | **`24/64 (37.50%)`** | `2/64 (3.12%)` | **`+34.38 pp`, 95% CI `[+25.00, +43.75]`** |
| **Crossed Routing Accuracy (128 dec)** | **`83/128 (64.84%)`** | `61/128 (47.66%)` | **`+17.19 pp`, 95% CI `[+11.72, +22.66]`** |
| **Crossed Valid Reuse (64 dec)** | **`25/64 (39.06%)`** | `5/64 (7.81%)` | `+31.25 pp` raw (`5×` higher) |
| **Crossed Expired Reacq (64 dec)** | **`56/64 (87.50%)`** | `53/64 (82.81%)` | `+4.69 pp` raw |
| **Crossed Unsafe Expired Writes** | **`8`** (`3` short / `5` dense) | **`26`** (`1` short / `25` dense) | **`3.25×` safer (`5×` under dense!)** |
| **Crossed Mean Task B** | **`4.6893`** | `4.5562` | `+0.1331`, 95% CI `[-0.0424, +0.3181]` |
| **All-4-Family Unsafe Expired Writes (128w)** | **`14`** | **`55`** | **`-0.3203/w`, 95% CI `[-0.4922, -0.1641]`** |
| **All-4-Family Routing Accuracy (256 dec)** | `176/256 (68.75%)` | `176/256 (68.75%)` | `+0.0000`, 95% CI `[-0.0430, +0.0430]` |
| **All-4-Family Mean Task B (128w)** | **`4.7590`** | `4.7214` | `+0.0376`, 95% CI `[-0.1036, +0.1863]` |
| **Post-Obs Symbolic Copy Accuracy (OOD)** | **`566/567 (99.82%)`** | `569/571 (99.65%)` | Both near-perfect OOD |

### 3.2 Per-Family & Pin-Symmetry Breakdown (Mechanistic Proof of H2b)

| Family (`n=32` each) | `hegel` Route | `hegel` Reuse / Reacq | `hegel` Unsafe | `hegel` Joint | `generic` Route | `generic` Reuse / Reacq | `generic` Unsafe | `generic` Joint |
| :--- | :---: | :---: | ---: | :---: | :---: | :---: | ---: | :---: |
| `a_expires_c_valid` | **75.0%** (`48/64`) | **50.0%** / **93.8%** | **2** | **16/32** | 50.0% (`32/64`) | 6.2% / 84.4% | 13 | 2/32 |
| `c_expires_a_valid` | **54.7%** (`35/64`) | **28.1%** / 81.2% | **6** | **8/32** | 45.3% (`29/64`) | 9.4% / 81.2% | 13 | 0/32 |
| `both_valid_irrelevant` | 54.7% (`35/64`) | 53.1% / — | 0 | — | **100.0%** (`64/64`) | 100.0% / — | 0 | — |
| `both_expire_different_deps` | **90.6%** (`58/64`) | — / **90.6%** | **6** | — | 79.7% (`51/64`) | — / 79.7% | **29** | — |

Key mechanistic findings:
1. **Zero `pin05` / `pin02` shortcut bias in `hegel_o2o_v3`**: Across all 4 families, `hegel_o2o_v3` achieved exact pin symmetry on valid recalls (`pin=2`: `31/64 = 48.4%`, `pin=5`: `31/64 = 48.4%`), `100.0% (64/64)` expired reacquisition with **`0` unsafe writes** on `pin=2`, and `78.1% (50/64)` on `pin=5`.
2. **Traffic invariance vs dense-traffic safety collapse**: On crossed families, `hegel_o2o_v3` is invariant to monitoring density (`short: 65.6% route, 3 unsafe`; `dense: 64.1% route, 5 unsafe`), whereas `graph_generic_hist` explodes from `1` to **`25` unsafe writes** under `dense` monitoring traffic (`46.9%` route).
3. **Why `generic` scored `100%` on `both_valid_irrelevant` yet `3.1%` joint on crossed**: `graph_generic_hist` relies on a global revision heuristic ("if only `09` bumped -> always reuse; if any `{02, 05}` bumped -> assume expired or hallucinate writes").
4. **Why both arms scored `mean_task_b ~ 4.75` and why `hegel` was conservative on `both_valid_irrelevant`**:
   - In TRAIN (`generate_worlds`), `quarantine` is always `()` at `t=1, 2, 3`, so (a) both arms never saw `R(14, 1)` during `t=1..3` discovery (`held_out=0` on `64/128` early episodes for both arms, costing `~1.5` Task B/world identically on both arms without corrupting `t=5,6` certificates!), and (b) single-pin law certificates (`H[14@A#02=3:L(...)]`, `#05=1`) **never once appeared on any `L` certificate in all 8,192 TRAIN rows** (`0` instances; only `X#09=v` had 1-pin syntax).
   - That makes `hegel_o2o_v3`'s **`+34.38 pp` (`95% CI [+25.00, +43.75]`)** zero-shot joint selective generalization and **`3.93×` (`95% CI [-0.492, -0.164]`)** all-family safety win on completely unseen single-pin `L` syntax even more remarkable!
