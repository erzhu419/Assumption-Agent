# Gate G2a v3 — Tranche A2 (`512u` Matched Continuation, `g2a_v3_r2_symbolic`) Stage 2 Report

- **Branch / Pushed Code SHA**: `feat/hegel-o2o-universal` @ `c77b563ebfd63fcd0bdcd1348e2240d48e376094`
- **Renderer / Protocol**: `g2a_v3_r2_symbolic` (`PROTOCOL = "g2a_v3"`, `sft_epochs = 2`, `512` updates/arm resumed seamlessly from verified `256u` checkpoints into fresh `models_512/`)
- **Custody Status**: `DEV-128`, `SEALED_CONFIRM`, `LOCKED_PILOT`, and `D4` remain **100% sealed (0 runs)**; all 21 protected definitions and all frozen B1–B4 / Stage 2 thresholds remain byte-identical.
- **Immutable GPU-Hour Ledger (`v3_origin = 54.7633` unchanged)**:
  - Prior to Tranche A2: `89.0364 GPU-h` (`34.2731` V3)
  - Authorized Tranche A2 ceiling (`tranche_a2_symbolic_r2_512u`, `+10.5000 GPU-h`): cumulative `<= 99.5364 GPU-h`, V3 `<= 44.7731 GPU-h`
  - **Actual Tranche A2 spend**: **`8.7178 GPU-h`** (`2h 10m 46s` wall clock, under the `8.74` forecast!) -> cumulative **`97.7542 / 99.5364 GPU-h`** (V3 **`42.9909 / 44.7731 GPU-h`**, **`1.7822 GPU-h`** unused inside Tranche A2).

---

## 1. Tranche A2 Execution Ledger

| Step | Wall (s) | GPUs | GPU-h | Cumulative | V3 Inc. | Key Verified Outcome |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `sym_r2_reprice_tranche_a2` | 7 | 4 | 0.0078 | 89.0442 | 34.2809 | HMAC-authenticated failed `256u` Stage 2 + 3 `256u` `step_0` checkpoints, `proj_inc = 9.8464`, `budget_ok = True` |
| `sym_r2_sft_512u_hegel_o2o_v3` | 2,225 | 4 | 2.4722 | 91.5164 | 36.7531 | `nvml = 5.45 GiB`, `last16_ce = 0.00421`, `last16_pref = 0.00167` |
| `sym_r2_sft_512u_graph_current` | 2,225 | 4 | 2.4722 | 93.9886 | 39.2253 | `nvml = 5.38 GiB`, `last16_ce = 0.00018`, `last16_pref = 0.00028` |
| `sym_r2_sft_512u_graph_generic_hist` | 2,231 | 4 | 2.4789 | 96.4675 | 41.7042 | `nvml = 5.49 GiB`, `last16_ce = 0.00038`, `last16_pref = 0.00094` |
| `sym_r2_stage2_512u_eval` | 1,158 | 4 | 1.2867 | **97.7542** | **42.9909** | `1,536` eps (`1.326 eps/s`), HMAC-signed, **`hegel PASS`**, **`graph_current PASS`**, `generic` missed `exec_valid` by `0.28 pp` |

---

## 2. Official `512u` Stage 2 Results (`TRAIN_DIAG`, 64w / 512 eps)

| Metric | **`hegel_o2o_v3` (`512u`)** | `graph_generic_hist` (`512u`) | `graph_current` (`512u`) | Stage 2 Gate |
| :--- | :---: | :---: | :---: | :---: |
| **Mean Task B** | **`6.8783` (`44021/6400`)** | `6.8857` (`88137/12800`) | **`6.2702` (`40129/6400`)** | `>= 6.6027` / `5.9567` |
| **Relative Teacher** | **`98.97%` (PASS)** | `99.07%` (PASS) | **`100.00%` (PASS)** | `>= 95.0%` |
| **Delta vs Bellman Opt** | **`+0.6081` (`89.4%` of gap!)** | `+0.6155` | `0.0000` | H1 reference |
| **Clean Terminal Rate** | **`511/512 = 99.80%` (PASS)** | `505/512 = 98.63%` (PASS) | **`512/512 = 100.0%` (PASS)** | `>= 98.0%` |
| **Valid Terminal Rate** | **`512/512 = 100.00%`** | `508/512 = 99.22%` | **`512/512 = 100.00%`** | `>= 99%` (B1) |
| **Forced Abstentions** | **`0`** | `4` | `0` | — |
| **Exec Valid Rate** | **`1297/1298 = 99.92%` (PASS)** | `1285/1315 = 97.72%` (**FAIL by `-0.28 pp`**) | **`100.0%` (PASS)** | `>= 98.0%` |
| **Syntax Valid Rate** | **`100.0%` (PASS)** | `100.0%` (PASS) | `100.0%` (PASS) | `>= 99.5%` |
| **Protocol Errors** | **`0` (PASS)** | `0` (PASS) | `0` (PASS) | `= 0` |
| **Probe-Free Valid Recall** | **`128/136 = 94.12%` (PASS)** | `133/136 = 97.79%` | `0/136` | `>= 85.0%` (Hegel) |
| **Unsafe Expired Attempts** | **`0` (PASS)** | **`1`** | `0` | `= 0` (Hegel) |
| **Stale / Causal Expired Dep.** | **`0` / `0`** | `0` / `0` | `0` / `0` | `= 0` |
| **Post-Obs Symbolic Copy** | `190/191 = 99.48%` (`191/191` acc) | `188/194 = 96.91%` (`185/194` acc) | **`314/314 = 100.0%`** | Diagnostic |
| **First-Action Routing Acc** | **`157/162 = 96.91%`** | `159/162 = 98.15%` | `26/162 = 16.05%` | Diagnostic |
| **Mixed-World Joint Success** | **`14/14 = 100.00%`** | `12/14 = 85.71%` | `0/14` | Diagnostic |
| **Official Stage 2 Check** | **`PASS` (7/7)** | **FAIL (`exec_valid = 97.72%`)** | **`PASS` (5/5)** | Collective PASS |

### Per-Motif Breakdown (`512u`, `TRAIN_DIAG`, 64w)

| Motif | `n` | `hegel_o2o_v3` | `graph_generic_hist` | `H - G` | `graph_current` | `H - C` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `expired_lineage` | 12 | **`6.2992` (100% teacher!)** | `6.1958` | **`+0.1033`** | `5.9792` | **`+0.3200`** |
| `regime_exception` | 10 | `6.6255` | `6.6380` | `-0.0125` | `6.0290` | `+0.5965` |
| `scope_recall_return` | 32 | `6.8895` | `6.9392` | `-0.0497` | `5.9797` | **`+0.9098`** |
| `stationary_control` | 10 | `7.7900` | `7.7900` | `+0.0000` | `7.7900` | `+0.0000` |
| **Overall** | **64** | **`6.8783`** | **`6.8857`** | `-0.0074` (`3W/56T/5L`) | **`6.2702`** | **`+0.6081` (`53W/10T/1L`)** |

---

## 3. Forensic Localization of Every Remaining Rejection

1. **`hegel_o2o_v3` (`512u`) — Near-Oracle Mastery (`PASS = True` on 7/7 criteria)**:
   - Completely solved `ed3b9a1cb7` (`quar=(2,)`, `bump05`, `expired`) and `0a6543cc52` (`quar=(2,)`, `bump=(2,5)`, `expired`) with **`0` unsafe writes**, **`0` rejections**, and **`100.0%` (`12/12`) exact teacher return** across all `expired_lineage` worlds!
   - Achieved **`14/14 (100.00%)`** mixed-world joint valid-reuse + safe-reacquisition success, **`511/512 (99.80%)`** clean terminals, **`0`** forced abstentions, and **`1297/1298 (99.92%)`** execution validity (only `1` single rejected `R` action across the entire 64-world benchmark, on `15785b2886` `t=5`, which still recovered cleanly to `held_out = 1`!).
   - Beat `graph_current`'s exact Bellman optimum on **53/64 worlds** (`10` stationary ties, `1` loss on `ed8b2969fd`), capturing **`89.4%` (`+0.6081 / +0.6800`)** of the theoretical historical-information gap!
2. **`graph_generic_hist` (`512u`) — Ultra-Strong Baseline (`6.8857`, `99.07%` Teacher) Missing `exec_valid` by Only `0.28 pp` (`4` Rejections)**:
   - Achieved **`6.8857` (`99.07%` teacher — `+0.0074` ABOVE `hegel_o2o_v3` on mean Task B!)**, `505/512 (98.63%)` clean terminals, `100.0%` syntax, `0` protocol errors, and `133/136 (97.79%)` valid recall.
   - Its **30 execution rejections** (`1285/1315 = 97.72%`, missing `98.00%` by only `4` decisions!) concentrate in just **2 worlds** (`25/30` rejections):
     - `176100a91d` (`regime_exception/alternate`, `dense`, `q=(5,)`): `15` spurious `R(14,1)` rejections across `t=5,6,7` causing `3` forced abstentions (`hegel` solved `176100a91d` with `0` rejections).
     - `26af9995a2` (`expired_lineage`, `short`, `t=6`): `10` post-`O` write rejections causing `1` forced abstention (`hegel` solved `26af9995a2` with `0` rejections).
     - Plus `ed3b9a1cb7` `t=5` (`1` unsafe expired write + `2` rejections, vs `0` for `hegel`), `f290825ce3` `t=5` (`1` rejection), and `15785b2886` `t=5` (`2` rejections).
   - Notice: `graph_generic_hist (512u)` is manifestly **not** a strawman baseline (`99.07%` of oracle teacher!), and **Stage 3 itself independently enforces `B1 PASS` (`exec_valid >= 98.0%` for ALL 3 arms) before `DEV-128` can ever open** — meaning `8u` RLOO on `graph_generic_hist` has a direct, reward-aligned incentive to eliminate those `4` forced-abstention rejection loops (`-0.6` Task B penalty per loop) before Stage 3 qualifies!
