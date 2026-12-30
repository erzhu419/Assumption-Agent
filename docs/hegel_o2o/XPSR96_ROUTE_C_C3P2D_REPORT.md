# XPSR-96 Route C (`C3-P2d`) 1-Hop `bound` Copy & Complementary Pairing Probe Report

## 1. Executive Summary — `binding_bit` Plateau Shattered (`99.74%–100.00%`), Delayed `active_id` Emergence Exposed at Update `256`

Following Tier-W's `GO_C3P2D_OPTION_A_REVISED` / `APPROVE_CONDITIONAL_C3P2D_3_0000_GPU_H` ruling (`xpsr96_route_c_c3p2d_v1`, executed at pushed commit `233ad2ebedaead3fa75dc8665496c62067a91b74`, `80/80` remote `pytest -W error` PASS, Tier-1 static read-only Codex audit `VERDICT: PASS (P0=0, P1=0)`), we executed the single freshly initialized `C3-P2d` probe on 4x RTX 2080 Ti within the `3.0000 GPU-h` cap (**`1.937574 / 3.0000 GPU-h`** spent; **`1.062426 GPU-h` saved**; `0` errors; `0` AMP overflows; `7.865 GB` NVML peak `<= 9.500 GB`; `0` DEV openings; `0` RLOO; `0` edits to existing tracked files).

**Headline Scientific Discovery**:
1. **The `binding_bit` Near-`ln(2)` Plateau Is Completely Shattered (`+49.8 pp` to `+86.1 pp` Jump Across Held-Out Populations)**:
   - Under free-running greedy decoding (zero teacher forcing, zero host operand intervention), **`selected_binding_accuracy`** jumped from `25.91% / 49.93%` (`C3-P2c`) to **`100.00%` (`384/384`)** on `train_ref`, **`100.00%` (`1,536/1,536`)** on `standard_val`, **`99.74%` (`1,532/1,536`)** on `reordered_val`, and **`100.00%` (`256/256`)** on `recovery_probes`!
   - **48-parent paired layout equivariance `both_correct_binding_bit`** jumped from **`13.67%`** (`C3-P2c`) to **`99.74%`** (`95%` bootstrap CI **`[99.28%, 100.00%]`**)!
   - **Discordant-binding selection (`b_T != b_Q`) passed `>= 85%` on EVERY supported stratum across ALL three banks (`selection_passed = True`)**: `train_ref` (`Q_T1Q0 = 100.00% [112/112]`, `T_T1Q0 = 100.00% [96/96]`), `standard_val` (`Q_T1Q0 = 100.00% [384/384]`, `T_T1Q0 = 100.00% [384/384]`), and `reordered_val` (`Q_T0Q1 = 99.43% [175/176]`, `Q_T1Q0 = 100.00% [176/176]`, `T_T1Q0 = 100.00% [384/384]`).
   - **Free-running binary logit margins (`m = z(1) - z(0)`)** show clean, wide separation on all three positions: `selected_bit_margin` averages `-19.45 / +14.72` on `standard_val` (`100.00%` sign accuracy) and `-15.60 / +13.80` on `reordered_val` (`100.00% / 99.61%` sign accuracy); `copy_t_margin` averages `-10.97 / +10.56` (`100.00%` sign accuracy on all 4 banks); `copy_q_margin` averages `-14.90 / +11.71` (`100.00% / 98.18%` sign accuracy).
   - **`train_ref` hit `100.00%` across ALL 13 `P2-G1` and 4 `P2d` checks (`decision_nll = 0.00000`)**; held-out `first_verb_accuracy` passed `>= 85%` on BOTH **`standard_val` (`92.12%`)** and **`reordered_val` (`91.08%`)** (with `P(verb | exact 7-field tuple) = 100.00%` across all populations!).
2. **Why `P2d-G1` Closed Cleanly Before `exec_eval` (`p2d_g3 = COPY_EXTRACTION_BOTTLENECK`, 1-Prompt Miss on `copy_q` + Unconverged `active_id` Swap Errors)**:
   - **Reason A — 1-Prompt Miss on `reordered_val` `Q1` Copy (`97.92% = 376/384` vs `>= 98.00% = 377/384`)**:
     - `copy_t` passed `>= 98%` on all 3 banks (`100.00%`, `100.00%`, `99.87% / 100.00%`), and `copy_q` hit `100.00%` on every `Q0` cell (`384/384`, `1,536/1,536`, `1,152/1,152`).
     - On `reordered_val` `Q1` (`384` rows), `copy_q` scored `376/384 = 97.92%` — missing the `>= 98%` threshold by **1 prompt**. Of the 8 misses, **7 occurred in a single validation world** (`train-c3p1-val-2002-D3-6-steady`, `t=6`, `bound={"T":1,"Q":1}`, margins `-4.31` to `-0.03`; notably on 4 of those 7 prompts the model still self-corrected `scope_bound` to `Q1`), and the 8th (`train-c3p1-val-2002-D1-4-unrelated`) had a single CHECK syntax omission (`CHECK T0Q1 Q1 67 V 82 Z V`) despite huge correct copy margins (`-8.14`, `+13.97`).
   - **Reason B — Sequential 4-Stage Emergence Delayed `active_id` Grokking Past the Step-192 LR Decay Knee (`237/237` `standard_val`, `57/57` `recovery_probes`, and `245/274` `reordered_val` 7-Field Errors Are Pure `(active_3 <-> alt_3)` Swaps)**:
     - The 256-update log reveals a sharp **4-stage sequential emergence** under the fixed `256`-update budget:
       1. `u=1..61`: `binding_bit_ce` snaps `1.0835 -> 0.0076 -> 0.00001` (`< 0.01` at step `61`).
       2. `u=65..114`: `copy_q_ce` snaps `0.4910 -> 0.4352 -> 0.1164 -> 0.0020` (`< 0.01` at step `114`).
       3. `u=129..147`: `copy_t_ce` snaps `0.7408 -> 0.2087 -> 0.0010` (`< 0.01` at step `147`).
       4. `u=153..256`: **Only after `copy_q` and `copy_t` converged at step `152`** did `active_id_ce` begin descending from its `~0.25–0.29` plateau — finally dropping at `u=185–192` (`0.0675`), **8 updates before cosine LR decay started at step `192`**! In contrast, `C3-P2c` had no copy circuits competing for early updates (and `16.7%` higher per-operand weight `0.04375` vs `0.03646`), so `C3-P2c`'s `active_id_ce` reached `0.0033` by `u=161–192`.
     - At the final 8 updates of `C3-P2d` (`u=249–256`, `lr = 1.00e-5`), **`active_id_ce` was still mid-convergence (`mean = 0.09377`, spiking to `0.4337` at step `253` and `0.2247` at step `256`, `check_grad_norm = 2.6633` at step `256` vs `0.404` in `C3-P2c`)**!
     - Because `active_id` was mid-transition when LR decayed to `1e-5`, **every single error** on `standard_val` (`237/237` — all on `T1`, `128/128` `D1`, `109/128` `D3`, `0/128` `D2`, vs `0/1,152` on `T0`/`Q0`!) and `recovery_probes` (`57/57` — all on `T1`, `27` `D1`, `30` `D3`, `0` `D2`!) and **`89.4%` (`245/274`)** of 7-field errors on `reordered_val` are **pure `(active_3 <-> alt_3)` swaps with `scope_bound` already 100% correct** (plus 15 rows on `D1-13-failover` `reordered_val` selecting the `T1` ID instead of `Q1`).

---

## 2. Provenance, Execution & Honest Ledger Reconciliation (`1.937574 / 3.0000 GPU-h`)

- **Branch & Executed Commit**: `feat/hegel-o2o-universal` @ `233ad2ebedaead3fa75dc8665496c62067a91b74`
- **CPU Certificate**: `docs/hegel_o2o/xpsr96_route_c_c3p2d_cpu_certificate.json` (file SHA-256 `3ed489ae766c50eb08d4ff0f1b3cbeafa5c4babf425e1ba59ec4f5d4830018e0`; `plan_sha256 = d159d4d10ceecda4fcdbf4a277c79e1be753deed7950be527d76eb13f1803688`; `origin_indices_sha256 = 37c0a6df7054488cc6b209cf069d23c4d8d72e5d96cd0bb7652bb854ff518209`; `schedule_order_sha256 = a429f4a3e49725c1f5d54c0f103e13ad2b91b5d604888e4f4e0ba0bffe00a29c`; `total_supervised_actor_tokens = 380,622`; `fast_max_new_tokens = 24`; `max_check_plus_verb_tokens = 20`; `max_action_tokens = 93`; `256/256` balanced updates; `2,048/2,048` balanced microbatches; `1,536/1,536` `T`-focal peer-relabel invariance outside SFT; `7,168/7,168` deliveries; `1,792/1,792` delivered rebindings; 5 frozen eval prompts byte-identical to `C3-P2`; `dev_openings = 0`; `rloo_updates = 0`)
- **Ledger**: `xpsr96_route_c_c3p2d_gpu_hours.json` (`ledger_id = 0eed361b06b248f9b1fdc67cf9982017`, canonical `ledger_sha256 = 2bc6968d6fa99ab86f057a64ff2741d4e48ef71e49b9cba251d971ad7f0ba8c7`, file SHA-256 `5cd803c0f545d7ac13d6a13bfe62e6ec40bc64dde824b98a8ff32104e80d6f27`)
- **Canary Report**: `xpsr96_route_c_c3p2d_canary_report.json` (file SHA-256 `0ca45899117adcd42b66cf66780f51387f654268f8386c2f109ba087c2451ae6`, `repricing_passed = true`, `pre_exec_proj = 2.1302 <= 2.15`, `total_proj = 2.8579 <= 3.00`, `7.248 GB` NVML peak)
- **Trained Adapter**: `models/hegel_c3p2d/adapter.pt` (adapter SHA-256 `a53366121af34bf1b5737b804f867599b83e41d462185e9394664041e0880a57`, checkpoint file SHA-256 `1062d337003bccec899433b8ea6855a767f5b59d93a0114fad8427d45b799589`, canonical `stamp_sha256 = 4806b57d8cd973dd961278d7ba2d757fa17fa4198b270695176eca55cd0c22ca`, `xpsr96_adapter.json` file SHA-256 `698010a623a87120b12c7f741030fad4a3b815bf26286e7a989d25f56f354e42`, `0` AMP overflows, `7.865 GB` NVML peak)
- **HMAC-Signed Diagnostic Receipt**: `xpsr96_route_c_c3p2d_diag_gate_receipt.json` (canonical `receipt_sha256 = 464250125b3df7ba107448492e43deb61bb2fe1059c8424a9c43bb7dab8f5210`, file SHA-256 `c1450e7f844d016ee881713113b5b7ee3d5a24fc057be7f4542715acc9389b01`, `hmac_sha256 = 5e4f981693b47ac9cbba39954369f976e065ab4f67818876a3aa8139a5a02cba`, `p2d_diag_passed = false`, `p2d_g3 = COPY_EXTRACTION_BOTTLENECK`)
- **Eval Report Files**: `xpsr96_route_c_c3p2d_eval_report.json` (file SHA-256 `97a3f77f3b7edebdc19e3098636460d1f411af0b9c864cf161c68858c3a2f8c8`, `7.540 GB` NVML peak) and `.md` (file SHA-256 `56131695ad800c892f4677186f62664a13d85c7c596fa9e0f1ef728889988341`)

| Stage | Status | Wall (s) | GPU-h (4x 2080 Ti) | Prospective Guard | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `P2d-B0` (`canary-c3p2d`) | **`completed`** | `138.35` | `0.153718` | `<= 0.2000` | `repricing_passed=true` (`pre_exec_proj=2.1302 <= 2.15`, `total_proj=2.8579 <= 3.00`) |
| `P2d-B1` (`train-c3p2d`, `256u`) | **`completed`** | `1,142.06` | `1.268961` | `<= 1.3500` | `0` overflows, `7.865 GB` NVML peak, `380,622` actor tokens |
| `P2d-B2` (`diag-eval-c3p2d`, `3,712` prompts) | **`completed`** | `463.41` | `0.514896` | `pre-exec <= 2.1500` | All 4 eval files + signed receipt + eval report persisted atomically |
| `P2d-B3` (`exec-eval-c3p2d`) | **skipped (gated)** | `0.00` | `0.000000` | `reserve >= 0.8500` | Held cleanly per contract (`p2d_diag_passed=false`) |
| **Cumulative `C3-P2d` Total** | **COMPLETED** | **`1,743.82`** | **`1.937574`** | **`<= 3.0000`** | **`1.062426 GPU-h` saved** |

**Cumulative Route B + C Envelope Reconciliation (against `40.0000 GPU-h` cap)**:
- Route B (`14.129315`) + `C3-P1` (`2.338352`) + `C3-P2` (`1.805439`) + `C3-P2b` (`1.809340`) + `C3-P2c` (`1.805257`) + `C3-P2d` (`1.937574`) = **`23.825277 / 40.0000 GPU-h`** -> **`16.174723 GPU-h` remaining**.

---

## 3. Complete Diagnostic, Sequential-Emergence & Error Forensics

### 3.1 Evolution Across `C3-P2 -> C3-P2b -> C3-P2c -> C3-P2d`

| Metric | `C3-P2` (Run 1) | `C3-P2b` (Order-Only) | `C3-P2c` (Counterbalanced) | **`C3-P2d` (1-Hop Copy + Paired)** |
| --- | ---: | ---: | ---: | ---: |
| `train_ref` 7-field exact / verb / NLL | `99.48% / 99.48% / 0.015` | `100% / 100% / 0.000` | `25.0% / 62.5% / 7.89` | **`100.00% / 100.00% / 0.00000`** |
| `standard_val` selected binding (`scope_bound`) | `98.76%` | `99.22%` | `25.91%` | **`100.00%` (1,536/1,536)** |
| `reordered_val` selected binding (`scope_bound`) | `47.53%` | `47.85%` | `49.93%` | **`99.74%` (1,532/1,536)** |
| 48-parent `both_correct_binding_bit` | — | `47.85%` | `13.67%` | **`99.74%` (CI `99.28%–100.00%`)** |
| `standard_val` 7-field exact / verb | `98.63% / 98.96%` | `99.22% / 99.22%` | `25.91% / 62.89%` | **`84.57% / 92.12%`** |
| `reordered_val` 7-field exact / verb | `47.07% / 53.52%` | `46.68% / 55.27%` | `49.87% / 75.65%` | **`82.16% / 91.08%`** |
| `P(verb \| exact 7-field tuple)` | `100.00%` | `100.00%` | `100.00%` | **`100.00%` (all banks)** |
| Final `binding_bit_ce` (`u=225–256`) | `~0.635` | `0.40357` | `0.70096` | **`0.00001`** |
| Final `active_id_ce` (`u=225–256`) | — | `0.0027` | `0.00770` | **`0.02758`** *(final 8u: `0.09377`!)* |

### 3.2 `C3-P2d` Copy, Discordant Selection, Margin & Recovery Summary

| Bank | `T0` / `T1` Copy | `Q0` / `Q1` Copy | Selected Binding | Discordant Selection (`b_T != b_Q`) | 7-Field / 9-Field Exact | Verb / NLL |
| --- | --- | --- | ---: | --- | ---: | ---: |
| `train_ref` (`384`) | `100.0%` / `100.0%` | `100.0%` / Absent | **`100.00%`** | `Q_T1Q0 100.0%` (`112/112`), `T_T1Q0 100.0%` (`96/96`) | `100.00%` / `100.00%` | `100.00%` / `0.00000` |
| `standard_val` (`1,536`) | `100.0%` / `100.0%` | `100.0%` / Absent | **`100.00%`** | `Q_T1Q0 100.0%` (`384/384`), `T_T1Q0 100.0%` (`384/384`) | `84.57%` / `84.57%` | `92.12%` / `1.57345` |
| `reordered_val` (`1,536`) | `99.87%` / `100.0%` | `100.0%` / **`97.92%`** (`376/384`) | **`99.74%`** | `Q_T0Q1 99.43%` (`175/176`), `Q_T1Q0 100.0%` (`176/176`), `T_T1Q0 100.0%` (`384/384`) | `82.16%` / `81.90%` | `91.08%` / `1.76621` |
| `recovery_probes` (`256`) | `100.0%` / `100.0%` | `100.0%` / Absent | **`100.00%`** | — | `48, 50, 50, 51 / 64` (`75.0%–79.7%`) | `91.80%` (`78.1%–100.0%`) |

- **Gate Scorecard**: `train_ref` passed `13/13` `P2-G1` & `4/4` `P2d` checks; `selection_passed = True` across all 3 banks (`100% / 100% / 99.74%`, all discordant strata `>= 99.43%`); `standard_val` passed `10/13` `P2-G1` & `4/4` `P2d` checks (failing only `exact_operand_tuple 84.57% < 90%`, `w_accuracy 92.58% < 95%`, `decision_nll 1.573 > 0.50`); `reordered_val` passed `10/12` `P2-G1` & `3/4` `P2d` checks (failing only `copy_q Q1 97.92% < 98%` by 1 prompt, `exact_operand_tuple 82.16% < 85%`, `decision_nll 1.766 > 0.65`); `recovery_probes` scored `48–51/64` vs `>= 55/64`.

### 3.3 Exact 4-Stage Sequential Circuit Emergence (`C3-P2c` vs `C3-P2d`)

| Updates | `C3-P2c` `bit` | `C3-P2c` `act_id` | `C3-P2d` `copy_t` | `C3-P2d` `copy_q` | `C3-P2d` `bit` | **`C3-P2d` `act_id`** | `C3-P2d` `lr` (end) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1–32` | `1.2856` | `1.1331` | `1.4128` | `0.7892` | `1.0835` | `1.2462` | `5.00e-5` |
| `33–64` | `0.8507` | `0.3575` | `0.7485` | `0.4910` | **`0.2479`** | `0.3915` | `5.00e-5` |
| `65–96` | `0.7611` | `0.2201` | `0.7255` | `0.4352` | **`0.0076`** | `0.3769` | `5.00e-5` |
| `97–128` | `0.7792` | `0.2350` | `0.7408` | **`0.1164`** | `0.0020` | `0.2999` | `5.00e-5` |
| `129–160` | `0.7296` | **`0.0754`** | **`0.2087`** | **`0.0020`** | `0.0006` | `0.2605` | `5.00e-5` |
| `161–192` | `0.7106` | **`0.0033`** | **`0.0010`** | `0.0048` | `0.0005` | `0.1915` *(u185–192: `0.0675`)* | `5.00e-5` |
| `193–224` | `0.7182` | `0.0039` | `0.0003` | `0.0000` | `0.0002` | **`0.0897`** | `3.00e-5` |
| `225–256` | `0.7010` | `0.0077` | `0.0001` | `0.0000` | `0.0000` | **`0.0276`** *(u249–256: `0.0938`!)* | `1.00e-5` |

- **Gradient Norms at Diagnostics Steps (`1, 64, 128, 192, 256`)**: `check_grad_norm = 15.94 -> 2.60 -> 1.96 -> 0.60 -> 2.66` (step `256` spiked to `2.6633` with `active_id_ce = 0.2247`, and step `253` spiked to `active_id_ce = 0.4337`, confirming `active_id` was actively learning and unconverged when cosine LR decay reached `1.00e-5`!).
- **Anatomy of Residual Errors (`SWAP6` Localization)**:
  - **`standard_val` (`237` errors)**: **`237 / 237` (`100.00%`)** are pure `(active_3 <-> alt_3)` swaps with `scope_bound` 100% exact, exclusively on `T1` (`D1: 128/128` on `79/93`, `D3: 109/128` on `87/86`, `D2: 0/128` on `30/33`), while `T0` (`384/384`) and `Q0` (`768/768`) are **`100.00%` error-free**. Note that in `standard_val T1`, `slots = ["T1","T0","Q0","Q1"]` puts `T1` at index `0` (whereas positional `slots[bound]` points to index `1`); in TRAIN `93` was exclusively an active ID (`154/0`), `30` was exclusively active (`162/0`), and `87` was predominantly alternate (`146/290`), matching the residual unconverged ID/positional prior on `T1`.
  - **`recovery_probes` (`57` errors)**: **`57 / 57` (`100.00%`)** are identical pure `(active_3 <-> alt_3)` swaps on `T1` (`D1: 27`, `D3: 30`, `D2: 0`), with `100.00%` `copy_t`/`copy_q`/`selected_binding` accuracy.
  - **`reordered_val` (`274` 7-field errors, `278` 9-field errors)**: **`245 / 274` (`89.4%`)** are pure `(active_3 <-> alt_3)` swaps (`active_id` already beats positional/header/first-slot baselines decisively: `1,267` true vs `840` positional / `774` header-first / `746` vec-first!), plus `15` rows in one world (`D1-13-failover`, `t=6`) extracting `T1` ID `68` instead of `Q1` ID `82`, `7` `copy_q` misses in `D3-6-steady`, and `1` syntax omission in `D1-4-unrelated`.
- **Two Co-Occurring Mechanisms Behind Delayed `active_id` Emergence**:
  1. **Optimization Horizon & Schedule Squeeze**: Learning 3 new sequential operations (`binding_bit` -> `copy_q` -> `copy_t`) consumed updates `1–152` under slightly reduced per-operand weight (`0.03646` vs `0.04375`), delaying `active_id` grokking onset by `~60` steps (`u=129` in `C3-P2c` -> `u=185` in `C3-P2d`, only `8` steps before LR decay began at `u=192`!).
  2. **Same-Microbatch Twin Invariance on `active_id`**: Pairing `(twin_0(Y=0), twin_1(Y=1))` in every microbatch gave a clean contrastive signal for `binding_bit` (which flips across the pair), while keeping `active_id` identical across both twins of the same world/ID pair — temporarily rewarding TRAIN ID-pair memorization (`100.00%` `train_ref`) before the general `slots[i] == scope_bound -> ids[i]` circuit finishes taking over.

---

## 4. Candidate Next Steps for Tier-W Ruling

With `C3-P2d` closed cleanly at `1.937574 / 3.0000 GPU-h` (`16.174723 GPU-h` remaining against the `40.0000` Route B+C envelope; `0` DEV openings; `0` RLOO), we propose three concrete, falsifiable next-step options:

1. **Option A (Recommended — `C3-P2e` Fresh `384`-Update / 3-Pass Schedule on Exact `C3-P2d` Grammar & Paired Curriculum, Constant LR to Step `320`, `<= 3.65 GPU-h`)**:
   - Keep the already-validated `C3-P2d` extended grammar (`CHECK T<b_T>Q<b_Q> <scope><bound> <6 operands>`) and `1/8, 1/8, 1/8, 5/8` loss (or optionally bump `active_id` mildly within `L_six`), initialize fresh from frozen Route B `4aed4aeb...`, and extend the paired training schedule from `256` updates (2 halves, decay at `192`) to **`384` updates** (3 balanced schedule passes with fresh epoch-2/3 permutations, `warmup=16`, `constant_until=320`, cosine to `1e-5`), giving the `slots -> ids` circuit **`~170` post-copy constant-LR updates** (matching `C3-P2c`'s convergence margin) while also finishing `copy_q` on the last `1` prompt (`D3-6-steady`).
   - *Estimated cost*: canary `~0.16` + train (`384u`) `~1.90` + diag `~0.52` = `~2.58` pre-exec + `~0.85` exec reserve = `<= 3.65 GPU-h`.
2. **Option B (Fast Falsification Detour — Single `128`-Update Diagnostic Continuation From Settled `C3-P2d` Adapter `a5336612...`, `<= 1.25 GPU-h` Diag-Only, No Execution)**:
   - Before committing `3.65 GPU-h` to a fresh 384-update run, test our under-training diagnosis directly by resuming `a5336612...` for `128` balanced updates (`lr` `3e-5 -> 1e-5`, diag-only `~0.63 + 0.52 = ~1.15 GPU-h`). If `standard_val` & `reordered_val` `exact_operand_tuple` jump from `84.6% / 82.2%` to `>= 97%` and `copy_q Q1` to `>= 99%`, under-training is causally proven and we either run fresh clean `C3-P2e` or advance directly into matched 3-arm `C2` (`384u` recipe for all arms!).
3. **Option C (Architectural / Curriculum Variation — Unpair `schedule_half=1` OR Decompose `slots->ids` Lookup in Grammar, Fresh `256` or `384` Updates)**:
   - If Tier-W suspects same-microbatch twin invariance on `active_id` (not just step count) slows `slots -> ids` generalization, either: (C1) keep paired twins in updates `1–128` (where `binding_bit` & `copy_q` converge) and switch to cross-anchor balanced batches (different anchors paired by opposite `Y` so `active_id` varies within every microbatch!) in updates `129–384`, OR (C2) test whether the 3-pass fresh schedule already solves `active_id` without complicating the grammar further.
