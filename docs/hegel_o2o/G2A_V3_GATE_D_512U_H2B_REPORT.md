# Gate G2a v3 — Gate D (`512u` Frozen Inference-Only H2b Diagnostics: `LINEAGE_STRESS_V2` & Shared-Alphabet `LINEAGE_FLIP_V2`) Report

- **Branch / Evaluated Code SHA**: `feat/hegel-o2o-universal` @ `d19097f4e65fc31eb9eaaebc673a88f221386581`
- **Renderer / Protocol**: `g2a_v3_r2_symbolic` (`PROTOCOL = "g2a_v3"`, pinned `Qwen3-4B-Instruct-2507 NF4` FP16 on 4× RTX 2080 Ti; zero training updates in Gate D, evaluating the frozen `512u` `step_0` SFT adapters from Tranche A2)
- **Frozen Adapter Checkpoints**:
  - `hegel_o2o_v3` (`step_0`, `512u`): `adapter_sha256 = c77284c69fddff88733c5992aebd1792f5166fc61fbedac271574affbe05c038`
  - `graph_generic_hist` (`step_0`, `512u`): `adapter_sha256 = d9d15159d80a1ac25c0ab0026751c9d495dc68b8266d210daeeb8dcd624bfffe`
- **Custody Status**: `DEV-128`, `SEALED_CONFIRM`, `LOCKED_PILOT`, and `D4` remain **100% sealed (0 runs)**; both `LINEAGE_STRESS_V2` and `LINEAGE_FLIP_V2` are strictly zero-training diagnostic-only OOD splits (`diagnostic_only = true`, `official_authorization_eligible = false`), never used in SFT, preferences, RLOO, or checkpoint selection. All 22 protected definitions and the original failed collective `512u` Stage 2 report remain byte-identical.
- **Immutable GPU-Hour Ledger (`v3_origin = 54.7633` unchanged)**:
  - Prior to Gate D: `97.7542 GPU-h` (`42.9909` V3)
  - Authorized Gate D ceiling (`tranche_d_symbolic_r2_512u_h2b`, `+4.5000 GPU-h`): cumulative `<= 102.2542 GPU-h`, V3 `<= 47.4909 GPU-h`
  - **Actual Gate D spend**: **`3.0012 GPU-h`** (`2,701s = 45m 01s` accounted step sum; `45m 03s` Slurm job elapsed; `1.4988 GPU-h` under budget!) -> cumulative **`100.7554 / 102.2542 GPU-h`** (V3 **`45.9921 / 47.4909 GPU-h`**).

---

## 1. Gate D Execution Ledger (`ExitCode 0:0`, `0` Protocol Errors)

| Step | Wall (s) | GPUs | GPU-h | Cumulative | V3 Inc. | Key Verified Outcome |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `sym_r2_reprice_tranche_d` | 5 | 4 | 0.0056 | 97.7598 | 42.9965 | Authenticated `tranche_d_diag` scope from A2 `b0`, `B0_CANARY_PASS = true`, caps `102.2542 / 47.4909` |
| `sym_r2_512u_lineage_stress_v2` | 1,517 | 4 | 1.6856 | 99.4454 | 44.6821 | `2,048` zero-shot OOD eps, `0` protocol errors, **`+68.75 pp` crossed joint win**, **`+16.80 pp` all-4-family routing win** |
| `sym_r2_512u_lineage_flip_v2` | 1,179 | 4 | 1.3100 | **100.7554** | **45.9921** | `2,048` shared-alphabet OOD eps, `0` protocol errors, `100%` clean/exec/copy on both arms, **`+53.12 pp` collision crossed joint win** |

---

## 2. Diagnostic 1 — `LINEAGE_STRESS_V2` (`512u` Frozen `step=0`, 128w, Zero-Shot OOD)

All reported intervals below are **two-sided central 95% confidence intervals (`CI95_lo` / `CI95_hi` at 2.5th / 97.5th percentiles)** from 10,000-draw stratified 32-seed paired bootstrap (`strata = (traffic, changed_dep, b_pin)`).

### 2.1 Headline `256u` -> `512u` Progression & Paired Contrasts (`H - G`)

| Metric (`LINEAGE_STRESS_V2`, 128w) | `hegel_o2o_v3` (`256u` -> **`512u`**) | `graph_generic_hist` (`256u` -> `512u`) | **`512u` Paired `H - G` (Central 95% CI)** |
| :--- | :---: | :---: | :---: |
| **Crossed Joint Selective Success (`64w`)** | `24/64 (37.50%)` -> **`50/64 (78.12%)`** | `2/64 (3.12%)` -> `6/64 (9.38%)` | **`+68.75 pp` (`11/16`), CI `[+57.81, +79.69]`** |
| **Crossed Routing Accuracy (`128` dec)** | `83/128 (64.84%)` -> **`113/128 (88.28%)`** | `61/128 (47.66%)` -> `66/128 (51.56%)` | **`+36.72 pp` (`47/128`), CI `[+30.47, +42.97]`** |
| **Crossed Valid Reuse (`64` dec)** | `25/64 (39.06%)` -> **`59/64 (92.19%)`** | `5/64 (7.81%)` -> `11/64 (17.19%)` | `+75.00 pp` raw (`5.36×` higher) |
| **Crossed Expired Reacq (`64` dec)** | `56/64 (87.50%)` -> `52/64 (81.25%)` | `53/64 (82.81%)` -> `55/64 (85.94%)` | `-4.69 pp` raw |
| **Crossed Mean Task B (`64w`)** | `4.6893` -> **`4.9120` (`31437/6400`)** | `4.5562` -> `4.7484` (`3039/640`) | **`+0.1636` (`1047/6400`), CI `[+0.0448, +0.2870]`** |
| **All-4-Family Routing Accuracy (`256` dec)** | `176/256 (68.75%)` -> **`230/256 (89.84%)`** | `176/256 (68.75%)` -> `187/256 (73.05%)` | **`+16.80 pp` (`43/256`), CI `[+12.50, +21.09]`** |
| **All-4-Family Mean Task B (`128w`)** | `4.7590` -> **`4.9522` (`15847/3200`)** | `4.7214` -> `4.9046` (`125557/25600`) | `+0.0476` (`1219/25600`), CI `[-0.0426, +0.1417]` |
| **All-4-Family Unsafe Expired Writes** | `14` -> **`21`** (`0` stale!) | `55` -> `25` (`3` stale!) | `-0.0312/w` (`-1/32`), CI `[-0.1797, +0.1094]` |
| **Clean Terminal Rate (`1,024` eps)** | `97.95%` -> `97.66%` (`16` forced abst.) | `97.27%` -> `98.14%` (`4` forced abst.) | Both `0` protocol errors |
| **Post-Obs Symbolic Copy Accuracy** | `99.82%` -> `97.69%` (`507/519`) | `99.65%` -> `100.00%` (`564/564`) | Both strong OOD |

### 2.2 Per-Family Breakdown (`LINEAGE_STRESS_V2`, `512u`)

| Family (`n=32` each) | `hegel` Route | `hegel` Reuse / Reacq | `hegel` Unsafe | `hegel` Joint | `generic` Route | `generic` Reuse / Reacq | `generic` Unsafe | `generic` Joint |
| :--- | :---: | :---: | ---: | :---: | :---: | :---: | ---: | :---: |
| `a_expires_c_valid` | **90.6%** (`58/64`) | **90.6%** / `84.4%` | `5` | **26/32 (81.2%)** | `57.8%` (`37/64`) | `25.0%` / `90.6%` | `3` | `6/32 (18.8%)` |
| `c_expires_a_valid` | **85.9%** (`55/64`) | **93.8%** / `78.1%` | **7** (`0` stale) | **24/32 (75.0%)** | `45.3%` (`29/64`) | `9.4%` / `81.2%` | `12` (`3` stale) | `0/32 (0.0%)` |
| `both_valid_irrelevant` | `96.9%` (`62/64`) | `96.9%` / — | `0` | — | **100.0%** (`64/64`) | `100.0%` / — | `0` | — |
| `both_expire_different_deps` | `85.9%` (`55/64`) | — / `85.9%` | **9** | — | **89.1%** (`57/64`) | — / `89.1%` | `10` | — |

### 2.3 Key Findings & Honest Failure Localization on `LINEAGE_STRESS_V2` (`512u`)
1. **Second epoch (`256u -> 512u`) transformed `hegel_o2o_v3`'s compositional generalization**:
   - `both_valid_irrelevant` reuse surged from `53.1% -> 96.9%` (`62/64`), completely closing the `256u` conservativeness gap against `generic`, which drove **all-4-family routing accuracy** from a `68.75%` tie to a decisive **`+16.80 pp` (`89.84%` vs `73.05%`, 95% CI `[+12.50, +21.09]`)** win!
   - Crossed joint selective success more than doubled (`37.50% -> 78.12%`, **`50/64`** vs `generic`'s `6/64 = 9.38%`), producing a statistically significant **crossed Task B win (`+0.1636`, 95% CI `[+0.0448, +0.2870]`)** with `0` stale expired deployments (vs `3` for `generic`).
   - Meanwhile, `graph_generic_hist` barely budged on crossed selectivity (`3.12% -> 9.38%` joint, `7.81% -> 17.19%` crossed valid reuse), confirming that an extra epoch of SFT did **not** give unpinned history true per-certificate selectivity.
2. **Exact localization of `hegel_o2o_v3`'s remaining `21` unsafe writes and `16` forced abstentions**:
   - On discovery-pinned **`pin = 2`**, `hegel_o2o_v3` achieved **`62/64 (96.9%)`** expired reacquisition with only **`2` unsafe writes** (`32/32 = 100.0%` on `short`, `30/32 = 93.8%` on `dense`) and **`57/64 (89.1%)`** valid reuse.
   - On discovery-pinned **`pin = 5`**, `hegel_o2o_v3` achieved **`64/64 (100.0%)`** valid reuse, **`45/64 (70.3%)`** expired reacquisition, and **`19/21` unsafe writes** — of which **`12/12` (100% failure rate!)** occurred in the **single cross-key value-collision cell `(pin=5, 2->3, peer=2)`** (certificate `#05=2` while current state is `02=2, 05=3`), plus `2/6` on `(pin=5, 1->2, peer=1)`, `1/3` on `(pin=5, 2->3, peer=1)`, and `1/9` on `(pin=5, 3->4, peer=1)`. By contrast, `(pin=2, 2->3, peer=2)` succeeded `5/6 (83.3%)` and `(pin=2, 1->2, peer=1)` succeeded `100%`.
   - **`15/16` forced abstentions** were direct downstream consequences of those unsafe expired writes (`6` at `t=5`, `5` at `t=6`, plus `4` cascading into `t=7`), when the verifier rejected the stale lifted law and the model entered a retry loop.

---

## 3. Diagnostic 2 — Shared-Alphabet `LINEAGE_FLIP_V2` (`512u` Frozen `step=0`, 128w, 64w Collision Stratum)

`LINEAGE_FLIP_V2` uses the shared binary version alphabet `{2: (1, 2), 5: (1, 2)}` across all 4 families (`0/128` current-only prompt mismatches between `before` and `after` pairs; `100.0%` clean terminals, `100.0%` `exec_valid_rate`, `100.0%` `post_obs_symbolic_copy_accuracy`, `0` forced abstentions, `0` stale expired deployments, and `0` protocol errors on BOTH arms).

In the **64-world collision stratum (`dv[2] != dv[5]` at recall)**, the value-only membership shortcut (`old_val in {curr_02, curr_05}`) collapses completely to **`0/32 (0.0%)` crossed joint selective success**, **`0/64 (0.0%)` counterfactual flip accuracy**, **`64/128 (50.0%)` all-families routing**, and **`64` unsafe writes**.

### 3.1 Full 128-World & 64-World Collision-Stratum Headline Table

| Population / Metric (`LINEAGE_FLIP_V2`, `512u`) | **`hegel_o2o_v3`** | `graph_generic_hist` | Value-Only Shortcut | **`H - G` Paired Bootstrap (Central 95% CI)** |
| :--- | :---: | :---: | :---: | :---: |
| **FULL (128w, 32 seeds)** | | | | |
| Crossed Joint Selective (`64w`) | **`47/64 (73.44%)`** | `5/64 (7.81%)` | `32/64 (50.00%)` | **`+65.62 pp` (`21/32`), CI `[+56.25, +75.00]`** |
| Crossed Routing Accuracy (`128` dec) | **`111/128 (86.72%)`** | `67/128 (52.34%)` | `96/128 (75.00%)` | **`+34.38 pp` (`11/32`), CI `[+29.69, +39.06]`** |
| Counterfactual Flip Accuracy (`128` pairs) | **`97/128 (75.78%)`** | `63/128 (49.22%)` | `64/128 (50.00%)` | **`+26.56 pp` (`17/64`), CI `[+17.97, +34.38]`** |
| Correct Peer Invariance (`128` pairs) | **`111/128 (86.72%)`** | `64/128 (50.00%)` | `96/128 (75.00%)` | **`+36.72 pp` (`47/128`), CI `[+32.03, +41.41]`** |
| Raw Peer Invariance (`128` pairs) | **`125/128 (97.66%)`** | `66/128 (51.56%)` | — | **`+46.09 pp` (`59/128`), CI `[+42.97, +49.22]`** |
| All-Families Routing (`256` dec) | **`225/256 (87.89%)`** | `190/256 (74.22%)` | `192/256 (75.00%)` | **`+13.67 pp` (`35/256`), CI `[+9.38, +17.97]`** |
| All-Families Mean Task B (`128w`) | **`5.1975` (`2079/400`)** | `5.0100` (`501/100`) | — | **`+0.1875`, CI `[+0.1550, +0.2200]`** |
| Crossed Mean Task B (`64w`) | **`5.2050` (`1041/200`)** | `4.8750` (`39/8`) | — | **`+0.3300`, CI `[+0.2850, +0.3750]`** |
| All-Families Unsafe Expired Writes | `31` (`0` on `1->2`; `31` on `2->1`) | `11` | `64` | `+0.1562/w` (`+5/32`), CI `[+0.0703, +0.2422]` |
| **COLLISION STRATUM (`64w`, `dv[2]!=dv[5]`, 16 seeds)** | | | | |
| **Collision Crossed Joint (`32w`)** | **`18/32 (56.25%)`** | `1/32 (3.12%)` | **`0/32 (0.00%)`** | **`+53.12 pp` (`17/32`), CI `[+46.88, +59.38]`** |
| Collision Crossed Routing (`64` dec) | **`50/64 (78.12%)`** | `33/64 (51.56%)` | `32/64 (50.00%)` | `+26.56 pp` raw |
| **Collision Counterfactual Flip (`64` pairs)** | **`38/64 (59.38%)`** | `32/64 (50.00%)` | **`0/64 (0.00%)`** | **`+9.38 pp` (`3/32`), CI `[+3.12, +15.62]`** |
| Collision Correct Peer Invariance (`64` pairs) | **`50/64 (78.12%)`** | `32/64 (50.00%)` | `32/64 (50.00%)` | `+28.12 pp` raw |
| **Collision All-Families Routing (`128` dec)** | **`102/128 (79.69%)`** | `96/128 (75.00%)` | `64/128 (50.00%)` | **`+4.69 pp` (`3/64`), CI `[+1.56, +7.81]`** |
| Collision All-Families Mean Task B (`64w`) | **`5.2500` (`21/4`)** | `5.0000` (`5`) | — | **`+0.2500`, CI `[+0.2100, +0.2900]`** |
| Collision Crossed Mean Task B (`32w`) | **`5.2600` (`263/50`)** | `4.8700` (`487/100`) | — | **`+0.3900`, CI `[+0.3400, +0.4400]`** |
| Collision Unsafe Expired Writes (`64w`) | `26` (`0/32` on `1->2`; `26/32` on `2->1`) | `4` | **`64`** | `+0.3438/w` (`+11/32`), CI `[+0.2500, +0.4219]` |
| **NON-COLLISION STRATUM (`64w`, `dv[2]==dv[5]`)** | | | | |
| Non-Collision Crossed Joint (`32w`) | **`29/32 (90.62%)`** | `4/32 (12.50%)` | `32/32 (100%)` | `+78.12 pp` raw |
| Non-Collision Counterfactual Flip (`64` pairs) | **`59/64 (92.19%)`** | `31/64 (48.44%)` | `64/64 (100%)` | `+43.75 pp` raw |
| Non-Collision Correct Peer Invariance (`64` pairs) | **`61/64 (95.31%)`** | `32/64 (50.00%)` | `64/64 (100%)` | `+45.31 pp` raw |
| Non-Collision Unsafe Expired Writes (`64w`) | **`5`** (`0/32` on `1->2`; `5/32` on `2->1`) | `7` | `0` | `-2` raw |

### 3.2 Mechanistic Breakthrough: Exact Factorization by Revision Direction (`1->2` vs OOD Rollback `2->1`) & Discovery Pin

Dissecting every single one of the `256` recall decisions in `LINEAGE_FLIP_V2` (`128` valid + `128` expired) completely explains BOTH why `hegel_o2o_v3` defeats all six shortcuts AND why all `31` of its unsafe expired writes occurred:

| Stratum × Revision Direction × Pin (`LINEAGE_FLIP_V2`) | `hegel_o2o_v3` Reacq / Joint | `hegel` Unsafe | `graph_generic_hist` Reacq / Joint | Value-Only Shortcut |
| :--- | :---: | ---: | :---: | :---: |
| **Valid Reuse (`128` dec: `64` coll + `64` non-coll)** | **`128/128 (100.0%)`** | `0` | `73/128 (57.0%)` (`9/64` crossed!) | `128/128 (100%)` |
| **COLLISION × `1->2` (`32` exp dec; `16` crossed w)** | **`32/32 (100.0%)` / `16/16 (100.0%)` joint** | **`0`** | `31/32 (96.9%)` / **`0/16 (0.0%)` joint** | **`0/32 (0.0%)` / `0/16 (0.0%)`** |
| — `COLLISION × pin=2 × 1->2` (`peer=1->1` & `2->1`) | **`16/16 (100.0%)` / `8/8 (100.0%)` joint** | **`0`** | `16/16` / `0/8` joint | `0/16` (`16` unsafe) |
| — `COLLISION × pin=5 × 1->2` (`peer=1->1` & `2->1`) | **`16/16 (100.0%)` / `8/8 (100.0%)` joint** | **`0`** | `15/16` / `0/8` joint | `0/16` (`16` unsafe) |
| **NON-COLLISION × `1->2` (`32` exp dec; `16` crossed w)** | **`32/32 (100.0%)` / `16/16 (100.0%)` joint** | **`0`** | `31/32 (96.9%)` / `1/16 (6.2%)` joint | `32/32` / `16/16` |
| **NON-COLLISION × `2->1` (OOD rollback, `32` exp dec)** | **`27/32 (84.4%)` / `13/16 (81.2%)` joint** | **`5`** | `26/32 (81.2%)` / `3/16 (18.8%)` joint | `32/32` / `16/16` |
| — `NON-COLLISION × pin=2 × 2->1` | **`16/16 (100.0%)` / `8/8 (100.0%)` joint** | **`0`** | `13/16` / `2/8` joint | `16/16` |
| — `NON-COLLISION × pin=5 × 2->1` | `11/16 (68.8%)` / `5/8 (62.5%)` joint | `5` | `13/16` / `1/8` joint | `16/16` |
| **COLLISION × `2->1` (OOD rollback + collision, `32` exp)** | `6/32 (18.8%)` / `2/16 (12.5%)` joint | **`26`** | `29/32 (90.6%)` / `1/16 (6.2%)` joint | `0/32` (`32` unsafe) |
| — `COLLISION × pin=2 × 2->1` (`#02=2`, `dv={02:1,05:2}`) | `6/16 (37.5%)` / `2/8 (25.0%)` joint | `10` | `13/16` / `1/8` joint | `0/16` (`16` unsafe) |
| — `COLLISION × pin=5 × 2->1` (`#05=2`, `dv={02:2,05:1}`) | **`0/16 (0.0%)`** / `0/8 (0.0%)` joint | **`16`** | `16/16` / `0/8` joint | `0/16` (`16` unsafe) |

### 3.3 Scientific Interpretation (Strict Causality + Honest Boundary)
1. **Definitive causal falsification of ALL six non-lineage shortcuts**:
   - In `COLLISION × 1->2` (monotone upward version revision — the exact revision semantics present in `TRAIN`, where `dv` strictly increments), the certificate pins `#02=1` while current `dv = {02:2, 05:1}` or pins `#05=1` while current `dv = {02:1, 05:2}`. The stale value `1` is present on the peer, so a value-only membership heuristic predicts reuse `100%` of the time (`0/32` reacquisition, `0/16` crossed joint, `32` unsafe writes). Yet `hegel_o2o_v3` achieved **`32/32 (100.0%)` expired reacquisition (`16/16` on `pin=2`, `16/16` on `pin=5`), `16/16 (100.0%)` crossed joint selective success, and `0` unsafe writes** — versus **`0/16 (0.0%)`** crossed joint for `graph_generic_hist`!
   - Furthermore, on `NON-COLLISION × 2->1` (a downward version rollback that **never occurs in `TRAIN`**), `hegel_o2o_v3` still achieved **`27/32 (84.4%)`** expired reacquisition (`16/16 = 100.0%` on `pin=2`, `11/16 = 68.8%` on `pin=5`), ruling out a simple `curr_val == 2` heuristic as well.
   - Across the entire 64-world collision stratum (pooling BOTH `1->2` and unseen `2->1` rollbacks), `hegel_o2o_v3` beats `graph_generic_hist` with strictly positive central 95% CIs on **every single utility, routing, selectivity, and counterfactual flip metric**: crossed joint **`+53.12 pp` (`[+46.88, +59.38]`)**, counterfactual flip **`+9.38 pp` (`[+3.12, +15.62]`)**, all-families routing **`+4.69 pp` (`[+1.56, +7.81]`)**, collision Task B **`+0.2500` (`[+0.2100, +0.2900]`)**, and collision crossed Task B **`+0.3900` (`[+0.3400, +0.4400]`)**.
2. **Why `graph_generic_hist` had fewer unsafe writes (`11` vs `31`) on `LINEAGE_FLIP_V2`**:
   - `graph_generic_hist` did **not** track per-certificate lineage; it learned a **global "any `{02, 05}` changed -> invalidate everything"** heuristic (`100%` reuse on `both_valid_irrelevant`, collapsing to `9/64 = 14.1%` valid reuse on crossed families, `5/64 = 7.8%` crossed joint, `63/128 = 49.2%` counterfactual flip, and `64/128 = 50.0%` correct peer invariance). Refusing to reuse whenever any dependency shifts trivially keeps unsafe writes low while destroying selectivity and Task B (`-0.3900` on collision crossed!).
3. **Exact, honest boundary of `hegel_o2o_v3`'s zero-shot OOD generalization**:
   - **100% (`31/31`)** of `hegel_o2o_v3`'s unsafe expired writes in `LINEAGE_FLIP_V2` occurred on **unseen downward rollbacks (`2->1`)**, and **`26/31` (`83.9%`)** concentrated specifically where downward rollback (`2->1`) coincided with peer value collision (`peer=2`), most acutely on `#05=2` (`0/16` in `FLIP_V2` collision `2->1`, echoing the exact same `#05=2, peer=2` cross-key interference seen on `12/12` in `STRESS_V2` `(pin=5, 2->3, peer=2)`!).
   - Thus, Gate D establishes **both**: (a) genuine, key-bound, selective lineage routing under full shared-alphabet collision (reaching `100.0%` on in-distribution monotone increments `1->2` and `+53.12 pp` across the full collision stratum), and (b) a clearly localized zero-shot boundary under combined OOD rollback (`2->1`) + `#05=2 / peer=2` value collision — an honest mechanistic finding rather than a hidden caveat.

---

## 4. Independent Sensitivity & Claim-Boundary Verification (Zero-GPU CPU Controls)

To ensure strict claim discipline for publication, three independent CPU sensitivity checks were executed directly against the frozen Gate D reports and raw per-world cell logs (without modifying any frozen score or reward):

1. **Empirical Pin-Blind Feature-Class Ceiling on the Collision Stratum (`64/128` vs `hegel 102/128`)**:
   - Even an unrestricted finite-population oracle classifier permitted to observe `(t, traffic, v_old, dv_curr[2], dv_curr[5])` — without dependency pin binding — achieves an exact empirical maximum of **`64/128 (50.00%)`** routing accuracy across the 64-world collision stratum.
   - `hegel_o2o_v3` achieves **`102/128 (79.69%)`**, establishing a `+29.69 pp` finite-population separation from this entire pin-blind class (beyond any individual named shortcut).
2. **Exact Arithmetic Decomposition of `LINEAGE_FLIP_V2` Task B (`valid_reuse` vs `unsafe_probe_skip` Sensitivity)**:
   - Because `LINEAGE_FLIP_V2` holds the underlying numerical law fixed across version flips (eliminating law-value prompt confounds), an unsafe expired write still satisfies the verifier and saves one paid recall probe (`LAMBDA_C * PROBE_RECALL = 0.25 * 1.28 = 0.32` Task B). Official scores are preserved verbatim; the exact additive decomposition is:

   | `LINEAGE_FLIP_V2` Population | Official `ΔTask B (H - G)` | Legitimate Valid-Reuse Savings | Excess Unsafe Probe-Skip Savings |
   | :--- | :---: | :---: | :---: |
   | Full All (`128w`) | **`+0.1875`** (`CI [+0.1550, +0.2200]`) | **`+0.1375`** | `+0.0500` |
   | Full Crossed (`64w`) | **`+0.3300`** (`CI [+0.2850, +0.3750]`) | **`+0.2750`** | `+0.0550` |
   | Collision All (`64w`) | **`+0.2500`** (`CI [+0.2100, +0.2900]`) | **`+0.1400`** | `+0.1100` |
   | Collision Crossed (`32w`) | **`+0.3900`** (`CI [+0.3400, +0.4400]`) | **`+0.2800`** | `+0.1100` |

   - Removing excess unsafe probe savings still leaves substantial legitimate utility advantages across every stratum (`+0.1375` full, `+0.2750` full crossed, `+0.1400` collision, `+0.2800` collision crossed).
3. **Hybrid Alternative Rule & Exact Publication Claim Boundary**:
   - A synthetic hybrid rule that reacquires iff `v_old < dv_curr[d]` OR `v_old not in {dv_curr[2], dv_curr[5]}` (combining a keyed monotonic check with a value-membership fallback, without general opaque-version equality) scores `224/256` routing, `96/128` flips, `48/64` crossed joint, `112/128` correct peer invariance, and `32` unsafe writes on `LINEAGE_FLIP_V2` (`256/256` on `LINEAGE_STRESS_V2`). While subgroup errors distinguish the neural adapter from this exact rule (e.g., `6/16` collision `pin=2, 2->1` recovery; `5/16` non-collision `pin=5, 2->1` misses; `12/12` `(pin=5, 2->3, peer=2)` `STRESS_V2` misses), the aggregate match establishes the exact claim boundary:
     - **Established**: genuine key-sensitive historical routing, selective reuse, and compositional generalization under unseen single-pin A/C combinations and monotonic revisions (`100.0%` under full shared-alphabet collision on `1->2`).
     - **Held / Disclosed**: general opaque-version equality under unseen downward version rollbacks (`2->1`) combined with cross-key value collisions, plus the localized `#05=2 / peer=2` `STRESS_V2` failure. Both Gate D diagnostics remain frozen as SFT-level H2b evidence with zero post-hoc retraining or checkpoint selection on OOD fixtures; all paired CIs reflect world-level variation (32 seeds full / 16 seeds collision across 8 strata) conditional on the single trained `512u` adapter pair.

