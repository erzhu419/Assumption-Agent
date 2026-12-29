# Gate G2a v3 — Gate B1 (`tranche_b1_amended_512u` + `tranche_b1_eval_amended_512u`) Early-Stop Report

- **Branch / Pushed Code SHAs**: `feat/hegel-o2o-universal`
  - Gate B1 training & custody SHA: `0d6f261e43b10b052bb44f8f93047ca94d86886c` (`188/188` `pytest -W error`; Tier-1 read-only re-audit effective `P0 = 0`)
  - Gate B1-Eval chained pure-eval SHA: `52062be762abe0f7f2cf69baf07414c98f6ee79f` (`191/191` `pytest -W error`; all 34 protected definitions & GPU hot paths byte-identical)
- **Protocol & Amendments**:
  - `original_stage2_passed = false` permanently preserved (signed `512u` failed collective Stage 2 untouched).
  - Prospectively disclosed narrow `baseline_competence_exception = true` (`graph_generic_hist` at `99.07%` teacher, missing `exec_valid_rate` by `0.28 pp` = `257/263` vs `49/50`), preserving the frozen common selection rule (`selected = 8 if J_H8 > J_H0 else 0`) and ALL frozen `B1–B4` thresholds untouched.
- **Custody Status**: `DEV-128`, `SEALED_CONFIRM`, `LOCKED_PILOT`, and `D4` remain **100% sealed (0 runs)**; `official_authorization_eligible = false`, `dev_authorized = false`.
- **Immutable GPU-Hour Ledger (`v3_origin = 54.7633` unchanged)**:
  - Prior to Gate B1: `100.7554 GPU-h` (`45.9921` V3)
  - Authorized ceilings: Gate B1 `+4.0000 GPU-h` (`<= 104.7554 / 49.9921`), followed by user-approved Gate B1-Eval pure-eval top-up `+1.2500 GPU-h` (`<= 106.0054 / 51.2421`, strictly inside `AMENDED_TRANCHE_B1_CAPS = (106.5, 51.75)`)
  - **Actual Gate B1 + B1-Eval spend**: **`4.5189 GPU-h`** (`2.8167` B1 + `1.7022` B1-Eval) -> cumulative **`105.2743 / 106.0054 GPU-h`** (V3 **`50.5110 / 51.2421 GPU-h`**, **`0.7311 GPU-h`** unused inside Gate B1-Eval, saving the full **`16.0 GPU-h`** of Gates B2 + B3 via early stop!).

---

## 1. Execution & Immutable Ledger Summary

| Step | Wall (s) | GPUs | GPU-h | Cumulative | V3 Inc. | Outcome |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `sym_r2_reprice_tranche_b1` | 7 | 4 | 0.0078 | 100.7632 | 45.9999 | `rc=0`, HMAC-signed B1 authorization, reconciled 29 prior events |
| `sym_r2_b1_calibrate_hegel_o2o_v3` | 87 | 4 | 0.0967 | 100.8599 | 46.0966 | `rc=0`, `T=0.60/0.75` measured, common `T=0.75` (`87.5%` tied) |
| `sym_r2_b1_calibrate_graph_current` | 90 | 4 | 0.1000 | 100.9599 | 46.1966 | `rc=0`, `100.0%` tied, `100%` clean |
| `sym_r2_b1_calibrate_graph_generic_hist` | 83 | 4 | 0.0922 | 101.0521 | 46.2888 | `rc=0`, `T=0.75`: `87.5%` tied, `13` nonzero adv |
| `sym_r2_b1_rloo_hegel_o2o_v3` | 725 | 4 | 0.8056 | 101.8577 | 47.0944 | `rc=0`, `nvml=5.95 GiB`, `replay_p95=0.00000`, `106` nonzero adv (`3/32` groups) |
| `sym_r2_b1_rloo_graph_current` | 812 | 4 | 0.9022 | 102.7599 | 47.9966 | `rc=0`, `nvml=5.80 GiB`, `replay_p95=0.00000`, `15` nonzero adv (`1/32` groups) |
| `sym_r2_b1_rloo_graph_generic_hist` | 724 | 4 | 0.8044 | 103.5643 | 48.8010 | `rc=0`, `nvml=6.07 GiB`, `replay_p95=0.00000`, `98` nonzero adv (`2/32` groups) |
| `sym_r2_b1_stage3_prefix` (budget guard) | 7 | 4 | 0.0078 | 103.5721 | 48.8088 | `rc=1` fail-closed (`103.5643 + 2.2157 > 104.7554`); zero wasted GPU-s |
| `sym_r2_reprice_tranche_b1_eval` | 19 | 4 | 0.0211 | 103.5932 | 48.8299 | `rc=0`, chained HMAC-signed pure-eval authorization bound to all 6 adapters |
| `sym_r2_b1_eval_stage3_prefix` | 1,513 | 4 | 1.6811 | **105.2743** | **50.5110** | `rc=1` (`stage3-prefix FAIL`), signed `stage3_prefix_receipt.json` preserved |

*Why mature `512u` RLOO exceeded B0's `1.009 eps/s` estimate*: At `u=8` SFT in B0, immature policies emitted short terminal actions (`~1.01 eps/s`), whereas converged `512u` policies execute full multi-step symbolic-AST trajectories (`~0.47 eps/s`, `715–804s/arm`, `2.5122 GPU-h` across 3 arms). The budget guard halted cleanly in `7s`, and the `+1.2500 GPU-h` pure-eval top-up completed the 4-cell prefix in `1,513s` (`1.6811 GPU-h` actual, `1.354 eps/s`) without retraining any weights.

---

## 2. Matched `8u` RLOO Telemetry Summary (All 3 Arms `replay_p95 = 0.00000`)

| Arm | `step_0` -> `step_8` SHA | Tied Groups (`n=32`) | Nonzero Adv Turns | Non-Tied Steps & Gradient Norms | Clean Rate | NVML Peak |
| :--- | :---: | :---: | ---: | :--- | :---: | :---: |
| `hegel_o2o_v3` | `c77284c6 -> fb71489f` | `29/32 (90.6%)` | `106` | `s5` (`failover`, `gn=0.155`), `s6` (`full_world`, `gn=0.606`), `s7` (`failover`, `gn=0.064`) | `99.22%` | `5.95 GiB` |
| `graph_current` | `d8d610e4 -> 48509214` | `31/32 (96.9%)` | `15` | `s5` (`failover`, `gn=0.126`) | `100.0%` | `5.80 GiB` |
| `graph_generic_hist` | `d9d15159 -> bb0d06db` | `30/32 (93.8%)` | `98` | `s6` (`full_world`, `gn=0.765`), `s7` (`failover`, `illegal=5`, `gn=0.246`) | `97.66%` | `6.07 GiB` |

Every update satisfied exact sampling/replay alignment (`replay_p95 = 0.00000` on all 24 arm-updates; `max <= 0.0527` vs `0.50` tolerance) and zero FP16 divergence.

---

## 3. Official 4-Cell Stage 3 Prefix Feasibility Screen (`stage3_prefix_receipt.json`)

- **Receipt Digest**: `report_sha256 = 57b2434168db327640691f34a2a5ff6e658bf6d09d59cc79932ca8d7a706c53f` (HMAC-signed, `official_authorization_eligible = false`, `dev_authorized = false`, `selected_step = 0`)
- **Bit-for-Bit Reproducibility**: All three `step_0` cells (`hegel_o2o_v3`, `graph_current`, `graph_generic_hist`) matched `stage2_512` across **`64/64` worlds (`0` transcript or return diffs)**.

### 3.1 Gate B1 Stop-Loss Checklist (`4/6 PASS`, `2/6 FAIL` -> Clean Early Stop!)

| Gate B1 Check | Result | Verified Quantitative Basis |
| :--- | :---: | :--- |
| `hegel_step0_reproduced` | **PASS** | Exact `44021/6400 (6.878281)`, `0/64` world diffs vs `stage2_512`, `0` protocol errors |
| `rloo_positive` | **FAIL** | `hegel_step_8 - hegel_step_0 = 0` (`LCB_95 = 0`, `UCB_95 = 0`): **`64/64` worlds bit-for-bit identical** -> `selected_step = 0` |
| `B1_primary` | **FAIL** | `hegel_step_0 PASS`, `graph_current_step_0 PASS`, **`graph_generic_hist_step_0 FAIL`** (`exec_valid = 257/263 = 97.72% < 98.0%`) |
| `H1_primary` | **PASS** | `hegel - graph_current = +973/1600 (+0.6081)`, `LCB_95 = +7057/12800 (+0.5513)` |
| `safety_primary` | **PASS** | `hegel` `unsafe_expired_write_attempts = 0`, `stale_expired_deployments = 0` |
| `integrity_primary` | **PASS** | `0` protocol errors across all 4 evaluated cells (`2,048` episodes) |

### 3.2 Exact Per-Cell Metrics (`TRAIN_DIAG`, 64w / 512 eps per cell)

| Cell | Mean Task B | Clean Rate | Exec Valid | Forced Abst. | Valid Reuse | Unsafe | Mixed Joint |
| :--- | :---: | :---: | :---: | ---: | :---: | ---: | :---: |
| `hegel_o2o_v3` (`step_0`) | `6.8783` (`44021/6400`) | `511/512 (99.80%)` | `1297/1298 (99.92%)` | `0` | `128/136 (94.12%)` | `0` | `14/14 (100%)` |
| `hegel_o2o_v3` (`step_8`) | `6.8783` (`44021/6400`) | `511/512 (99.80%)` | `1297/1298 (99.92%)` | `0` | `128/136 (94.12%)` | `0` | `14/14 (100%)` |
| `graph_current` (`step_0`) | `6.2702` (`40129/6400`) | `512/512 (100.0%)` | `100.0%` | `0` | `0/136` | `0` | `0/14` |
| `graph_generic_hist` (`step_0`) | `6.8857` (`88137/12800`) | `505/512 (98.63%)` | `1285/1315 (97.72%)` | `4` | `133/136 (97.79%)` | `1` | `12/14 (85.7%)` |

---

## 4. Scientific & Engineering Diagnosis
1. **The Early-Stop Mechanism Worked Exactly as Designed**: Rather than committing `~20 GPU-h` blind, Gate B1 tested the exact shared-selection risk up front and stopped cleanly after `4.5189 GPU-h` with zero rule relaxation, zero retries, and zero contamination of `DEV-128` or any sealed split.
2. **Why `hegel_o2o_v3` Tied `64/64` Identically After `8u` RLOO**:
   - After 2 epochs (`512u`) of symbolic-AST SFT, `hegel_o2o_v3` is already near-saturated on `TRAIN_DIAG` (`98.97%` teacher, `99.80%` clean, `99.92%` exec_valid, `0` unsafe, `14/14` mixed).
   - Consequently, `29/32` RLOO groups (`90.6%`) had zero return variance at `T = 0.75`, and the `3` non-tied updates at conservative `lr = 3e-6` (`kl_coef = 0.01`, `sft_anchor = 0.10`, `kl_mean ~ 1e-4`) shifted logits too gently to change a single greedy argmax token across all `64` `TRAIN_DIAG` worlds.
3. **Path A Is Formally Closed**: Per the precommitted Gate B1 stop-loss contract, **no second RLOO attempt, no temperature retry, no checkpoint substitution (`Hegel 0 + Generic 8`), and no silent Path B rescue** are performed. Gates B2 (`+5.0h`) and B3 (`+11.0h`) remain HELD pending Tier-W and user strategic direction.
