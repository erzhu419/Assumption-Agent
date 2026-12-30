# XPSR-96 Route C (`C3-P2e`) ID-Role Counterbalancing & 384-Update Full-Pipeline Probe Report

## 1. Executive Summary — Complete Diagnostic Qualification (`P2e-G1` 100% PASS) & Closed-Loop Execution Unlocked (`285/288` Deliveries, `30/30` Delivered Rebinds, `0.43 pp` Single-World Syntax Miss)

Following Tier-W's `GO_C3P2E_ID_ROLE_COUNTERBALANCED_CPU_CERTIFICATION` / `APPROVE_CONDITIONAL_C3P2E_3_6500_GPU_H` ruling (`xpsr96_route_c_c3p2e_v1`, executed at pushed commit `a5bd7a216ad0323941fa6e4af923ae04b302b91d`, `84/84` remote `pytest -W error` PASS, Tier-1 static read-only Codex audit `VERDICT: PASS (P0=0, P1=0)`), we executed the complete four-stage `C3-P2e` probe on 4x RTX 2080 Ti well within the `3.6500 GPU-h` cap (**`2.964399 / 3.6500 GPU-h`** spent; **`0.685601 GPU-h` saved**; `0` errors; `0` AMP overflows; `8.129 GB` NVML peak `<= 9.500 GB`; `0` DEV openings; `0` RLOO; `0` edits to existing tracked files).

**Headline Scientific Result**:
1. **ALL Diagnostic Qualification Gates Passed on the First Attempt (`P2e-G1 = PASS`, Unlocking `P2e-B3 exec_eval` for the First Time in Route C!)**:
   - Eliminating the TRAIN global ID-priority DAG shortcut via host-replayed focal ID renaming $N$ + 3-block `384`-update training (`constant_until=320`) solved EVERY single remaining diagnostic bottleneck simultaneously across all 3,904 free-running evaluation prompts (zero teacher forcing, zero host operand intervention):
     - **`train_ref` (`384`)**: **`100.00%`** syntax, **`100.00%`** 7-field & 9-field exact, **`100.00%`** verb, **`0.00000` NLL** (`13/13` & `4/4` PASS).
     - **`standard_val` (`1,536`)**: **`100.00%`** syntax, **`99.61%` (`1,530/1,536`)** 7-field & 9-field exact (up from `84.57%` in `C3-P2d`, **`0` swapped triples**!), **`99.61%`** verb, **`100.00%`** `P(verb|exact)`, **`0.06877` NLL**, **`100.00%`** `T`/`Q` copy & selected binding (`13/13` & `4/4` PASS).
     - **`reordered_val` (`1,536`)**: **`99.93%`** syntax, **`98.89%` (`1,519/1,536`)** 7-field & 9-field exact (up from `82.16%` in `C3-P2d` and `50.78%` in `C3-P2c`!), **`99.15%`** verb, **`100.00%`** `P(verb|exact)`, **`0.17084` NLL**, **`99.93%`** selected binding, **`100.00%` (`384/384`)** `Q1` copy, **`100.00%`** on ALL three discordant strata (`Q_T0Q1 = 176/176`, `Q_T1Q0 = 176/176`, `T_T1Q0 = 384/384`), **`100.00%` sign accuracy on ALL 21 populated binary logit-margin cells** (`12/12` & `4/4` PASS).
     - **48-Parent Paired Layout Equivariance**: `both_correct_binding_bit = 99.93%` (95% CI `[99.80%, 100.00%]`), **`both_exact_operand_tuple = 98.50%`** (CI `[97.14%, 99.54%]`, up from `73.63%` in `C3-P2d`!), **`both_correct_verb = verb_agreement = 98.76%`** (CI `[97.53%, 99.67%]`).
     - **192 Matched TRAIN-Val ID-Renaming Pairs (`6/6` Gates PASS)**: Overall active ID **`96.35%`** (`>= 90%`), alternate ID **`96.35%`** (`>= 90%`), both IDs **`96.35%`**, binding **`99.48%`** (`>= 95%`), verb **`97.92%`** (`>= 90%`), 7/9-field exact **`95.83%`**; per-domain both-IDs: **`D1 = 100.00%`**, **`D2 = 93.75%`**, **`D3 = 95.31%`** (all `>= 80%`).
     - **`recovery_probes` (`256`)**: **`253 / 256 = 98.83%`** 9-field+verb joint exact (`64/64`, `64/64`, `64/64`, `61/64`, all well above `>= 55/64`!).
2. **Closed-Loop Execution (`P2e-B3 exec_eval`, `288` Episodes) Passed `17 / 18` `P2e-G2` Checks at `98%–100%` — Missing ONLY `syntax_valid_rate` by `0.43 pp` Due to 1 Repeated Non-CHECK D2 AST Typo**:
   - **Operational Triumph**:
     - **`192 / 192` (`100.00%`) ordinary deliveries**, **`93 / 96` (`96.88%`) pin-orbit deliveries**, **`285 / 288` (`98.96%`) total deliveries**; **`exec_valid_rate = 97.94%`** (`>= 95%` PASS); **`discovery_lift_rate = 48/48 = 100.00%`** (PASS).
     - **Real Operational Rebinding Restored From `0%` (Route B) to `100.00%`**: **`30 / 30` (`100.00%`)** generated `R` exact target, **`30 / 30` (`100.00%`)** teacher `R` exact command, **`30 / 30` (`100.00%`)** delivery after accepted `R`, **`30 / 30` (`100.00%`)** host-credited delivered rebind reuse hits!
     - **Exact Fast/Full Decoding Parity & Zero Safety/Integrity Violations**: **`96 / 96` (`100.00%`)** first-verb & CHECK-line parity, **`decision_nll_abs_diff_max = 0.0` nats**, **`0 / 264`** CHECK syntax errors, **`0`** stale deployments, **`0`** unsafe expired-write attempts, **`0`** integrity errors, **`0`** host operand interventions!
   - **Exact Anatomy of the Single Missed Check (`syntax_valid_rate = 622 / 631 = 98.57%` vs `>= 99.00%`, `p2e_g3 = EXECUTION_INTEGRATION_BOTTLENECK`)**:
     - **All `9 / 9` (`100.00%`) syntax errors** across all 631 turns occurred on **bare non-CHECK `paid_recall_w` turns** (`req = False`) in **one single `pin_orbit` world** (`train-c3p1-val-2002-D2-5-failover`, `t=5`, masks `[1,1,0,0]`, `[1,1,0,1]`, `[1,1,1,0]`; note mask `[1,1,1,1]` on the same world succeeded cleanly!).
     - In all 3 episodes, Turn 0 emitted the exact `CHECK` line and accepted `["O","T",1]`, then Turn 1 (`paid_recall_w` bare JSON `W`) emitted a single-character type typo (`"X"` from D2 unit `"X0_1"` instead of `"rank"` inside `{"F":["rank_0","X"]}` / `{"F":["rank_1","X"]}`). Because malformed wire syntax leaves the prompt unchanged, deterministic greedy decoding repeated the identical string 3 consecutive times (`3 episodes × 3 retries = 9 syntax errors`, causing the only `3` forced abstentions out of `288` episodes!).
     - All `4` `exec_rejections` occurred on the same parent `D2-5-*` at ordinary `t=1` (swapped `rank_1`/`rank_0` order on the first `L` attempt), and the model self-corrected on Turn 2 to achieve **`192/192 = 100.00%` ordinary deliveries**.

---

## 2. Provenance, Execution & Honest Ledger Reconciliation (`2.964399 / 3.6500 GPU-h`)

- **Branch & Executed Commit**: `feat/hegel-o2o-universal` @ `a5bd7a216ad0323941fa6e4af923ae04b302b91d`
- **CPU Certificate**: `docs/hegel_o2o/xpsr96_route_c_c3p2e_cpu_certificate.json` (file SHA-256 `0bc6eaf1aaea1aeb9105ad1d50d4431148de5cfde33d612bdcb8b537b1853353`; `p2e_plan_sha256 = 90fcb007beb304ed7bc748430a529b2f9078d6f924f43e1abe8f9f77b970b904`; `p2e_schedule_order_sha256 = b9ae8b2f52dff2228d7025b2308fe875d0ef9a5917871530499820e11b8851ed`; `total_supervised_actor_tokens = 571,005`; `fast_max_new_tokens = 24`; `384/384` balanced updates; `3,072/3,072` balanced microbatches; `5,376/10,752 = 50.00%` best unordered ID-pair lookup; `10,752/10,752` deliveries; `2,688/2,688` rebindings; `5,376/5,376` Hegel/Generic parity; `192` host-replayed TRAIN-val ID-renaming pairs; `dev_openings = 0`; `rloo_updates = 0`)
- **Ledger**: `xpsr96_route_c_c3p2e_gpu_hours.json` (`ledger_id = 612a98d6ff234755aeb775e47f9ccba4`, canonical `ledger_sha256 = 254a0342ad69d204d96c8ccb37f082cb30a1ff757a36341192968fcbbe7ef4ea`, file SHA-256 `ce399c7003a009ae495b1a0f2b8dd3e8911499c2f09f02e3cbb5d799e04cb2b6`)
- **Canary Report**: `xpsr96_route_c_c3p2e_canary_report.json` (file SHA-256 `6ce46842d21066ccddf959b2c73d274afac44af6372ce4e601b118a256dc312b`, `repricing_passed = true`, `pre_exec_proj = 2.7667 <= 2.80`, `total_proj = 3.4977 <= 3.65`, `7.248 GB` NVML peak)
- **Trained Adapter**: `models/hegel_c3p2e/adapter.pt` (adapter SHA-256 `6d8dbd77cf08a933619e513971b4b173cdad529984434e8bf01875e3003d7d1e`, checkpoint file SHA-256 `f8a1d3dfdf827cf602704b37373fa939c8b41fc780f4bc46cdcf1513a8f32b77`, canonical `stamp_sha256 = 6275666047fb1a25251cfdef2d1fcb3cd4b62a58f927cad36a8f441c00a80c36`, `xpsr96_adapter.json` file SHA-256 `bb243bf1b3046524f1ea1b4d74923dd98baaa846965bd3b7dea32525cf8283ee`, `0` AMP overflows, `8.129 GB` NVML peak)
- **HMAC-Signed Diagnostic Receipt**: `xpsr96_route_c_c3p2e_diag_gate_receipt.json` (canonical `receipt_sha256 = a2fc2f57ef50f5d3f4f3cd2caebee68eda9276915a598ef02387cd5af6eac96b`, file SHA-256 `d49e3b4ad2d5f6506d3bb9db6351dd6765f85829091d3b886d023667679da0f2`, `hmac_sha256 = 6733589812143dccee9ba750ab60468bc5888292a570a6448be63de870e831e1`, **`p2e_diag_passed = true`**)
- **Execution Shards & Eval Reports**: `xpsr96_route_c_c3p2e_exec_ordinary_shard.json` (file SHA-256 `1bce15da1bc09fbefd98f882c0ac38040d4a39728bfef411f6ece20614f18da5`), `xpsr96_route_c_c3p2e_exec_orbit_shard.json` (file SHA-256 `631e6d0d7c2d54d0dbe92261a5511c7c8560af44e507c64dc483420466cb7c91`), `xpsr96_route_c_c3p2e_eval_report.json` (file SHA-256 `8aa64804b700a97a16b27d565c1e24e57163396ade0f360c0fc3a9ad6ee43735`, `5.772 GB` NVML peak), and `.md` (file SHA-256 `13c49746a39269bc4db13c844a3055841b03c88e44b9ea6680f258e23f89e1a0`)

| Stage | Status | Wall (s) | GPU-h (4x 2080 Ti) | Prospective Guard | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `P2e-B0` (`canary-c3p2e`) | **`completed`** | `141.93` | `0.157704` | `<= 0.2000` | `repricing_passed=true` (`pre_exec_proj=2.7667 <= 2.80`, `total_proj=3.4977 <= 3.65`) |
| `P2e-B1` (`train-c3p2e`, `384u`) | **`completed`** | `1,695.20` | `1.883558` | `<= 2.0500` | `0` overflows, `8.129 GB` NVML peak, `571,005` actor tokens |
| `P2e-B2` (`diag-eval-c3p2e`, `3,904` prompts) | **`completed`** | `485.90` | `0.539888` | `pre-exec <= 2.8000` | **`p2e_diag_passed=true`**, all 5 eval files + HMAC receipt persisted atomically |
| `P2e-B3` (`exec-eval-c3p2e`, `288` episodes) | **`completed`** | `344.92` | `0.383249` | `reserve >= 0.8500` | `17/18` checks PASS (`syntax_valid_rate = 98.57%` vs `99.0%`, `p2e_g3 = EXECUTION_INTEGRATION_BOTTLENECK`) |
| **Cumulative `C3-P2e` Total** | **COMPLETED** | **`2,667.96`** | **`2.964399`** | **`<= 3.6500`** | **`0.685601 GPU-h` saved** |

**Cumulative Route B + C Envelope Reconciliation (against `40.0000 GPU-h` cap)**:
- Route B (`14.129315`) + `C3-P1` (`2.338352`) + `C3-P2` (`1.805439`) + `C3-P2b` (`1.809340`) + `C3-P2c` (`1.805257`) + `C3-P2d` (`1.937574`) + `C3-P2e` (`2.964399`) = **`26.789676 / 40.0000 GPU-h`** -> **`13.210324 GPU-h` remaining**.

---

## 3. Complete Diagnostic, Trajectory & Execution Forensics

### 3.1 Five-Stage Causal Arc (`C3-P2 -> C3-P2b -> C3-P2c -> C3-P2d -> C3-P2e`)

| Metric | `C3-P2` | `C3-P2b` | `C3-P2c` | `C3-P2d` | **`C3-P2e` (ID-Role + 384u)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `standard_val` 7/9-field exact | `98.63%` | `99.22%` | `25.91%` | `84.57%` | **`99.61%` (1,530/1,536)** |
| `standard_val` verb / NLL | `98.96% / 0.179` | `99.22% / 0.167` | `62.89% / 7.82` | `92.12% / 1.573` | **`99.61% / 0.06877`** |
| `reordered_val` selected binding | `47.53%` | `47.85%` | `50.98%` | `99.74%` | **`99.93%` (1,535/1,536)** |
| `reordered_val` 7/9-field exact | `47.07%` | `50.65%` | `50.78%` | `82.16% / 81.90%` | **`98.89%` (1,519/1,536)** |
| `reordered_val` verb / NLL | `73.63% / 5.587` | `74.87% / 4.573` | `75.65% / 4.55` | `91.08% / 1.766` | **`99.15% / 0.17084`** |
| 48-parent `both_exact_operand_tuple` | — | `46.68%` | `13.67%` | `73.63%` | **`98.50%` (CI `97.14%–99.54%`)** |
| 192-pair ID-renaming `both_ids` / `verb` | — | — | — | — | **`96.35% / 97.92%`** |
| `recovery_probes` 9-field+verb joint | — | — | — | `199/256` (`77.7%`) | **`253/256` (`98.83%`)** |
| Closed-loop `delivered_rebind_hits` | skipped | skipped | skipped | skipped | **`30/30` (`100.00%`)** |
| Closed-loop `deliveries` (`ord` / `orbit`) | skipped | skipped | skipped | skipped | **`192/192` (`100%`) / `93/96` (`96.9%`)** |

### 3.2 `384`-Update Convergence Trajectory (64-Step Blocks)

| Updates | `total_loss` | `copy_t` | `copy_q` | `scope_let` | `binding_bit` | **`active_id`** | `alt_id` | `six_ops` | `r_verb` | `wire` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1–64` | `0.82716` | `1.07908` | `0.64717` | `1.54405` | `0.65585` | `0.81567` | `0.32903` | `1.05549` | `1.04396` | `0.03085` |
| `65–128` | `0.19371` | `0.70219` | `0.34306` | `0.00885` | `0.00859` | `0.35777` | `0.01578` | `0.25354` | `0.29332` | `0.00868` |
| `129–192` | `0.02975` | `0.16840` | `0.00098` | `0.00247` | `0.00046` | `0.25651` | `0.00779` | `0.10010` | `0.00029` | `0.00358` |
| `193–256` | `0.01622` | `0.00093` | `0.00954` | `0.00145` | `0.00008` | **`0.07758`** | `0.00280` | `0.01447` | `0.00469` | `0.00137` |
| `257–320` | `0.01011` | `0.00091` | `0.00000` | `0.00051` | `0.00020` | **`0.00741`** | `0.00590` | `0.00316` | `0.02742` | `0.00061` |
| `321–384` | **`0.00195`** | **`0.00001`** | **`0.00000`** | **`0.00005`** | **`0.00000`** | **`0.00671`** | **`0.00001`** | **`0.00115`** | **`0.00009`** | **`0.00036`** |

- At step `384`, `check_grad_norm = 0.0019`, `verb_grad_norm = 0.0002`, `wire_grad_norm = 0.0079`, `active_id_ce = 0.00003`, `binding_bit_ce = 0.00000` — complete, clean convergence with zero late spikes!
- **Unordered-Triples Diagnostics**: `train_ref` `100.00%` (`0` swapped, `0` wrong); `standard_val` `99.61%` (`0` swapped, only `6` single-pin `old_b` errors on `D3 T1`); `reordered_val` `99.35%` (`7` swapped triples vs `245` in `C3-P2d`, `10` wrong triples); `recovery_probes` `98.83%` (`0` swapped, `3` single-pin `old_b` errors).

### 3.3 Exact Localization of the Single Missed Execution Check (`syntax_valid_rate = 622/631 = 98.57%`)
- **Zero CHECK / routing / rebinding errors**: `check_syntax_errors = 0 / 264`, `check_operand_exact = 258 / 264 (97.73%)`, `first_verb_parity = 96 / 96 (100.00%)`, `decision_nll_abs_diff_max = 0.0 nats`, `delivered_rebind_hits = 30 / 30 (100.00%)`, `ordinary_deliveries = 192 / 192 (100.00%)`.
- **Single-world `paid_recall_w` D2 AST typo (`9 / 9` syntax errors)**:
  - On `train-c3p1-val-2002-D2-5-failover` (`t=5`, `flips=[1,1,0,0]`, `[1,1,0,1]`, `[1,1,1,0]`), Turn 0 emitted the exact `CHECK` line and accepted `["O","T",1]`.
  - Turn 1 (`paid_recall_w`, `req=False`, bare JSON) emitted `["W","T",[["bag"],{"SortByKey":[{"SortByKey":[{"F":["bag","bag"]},{"F":["rank_0","X"]}]},{"F":["rank_1","X"]}]}]]` — replacing `"rank"` with `"X"` (from D2 unit `"X0_1"`). On identical greedy retry, this repeated 3 consecutive times per episode (`3 × 3 = 9` syntax errors, `3` forced abstentions; mask `[1,1,1,1]` on the same world succeeded with `"rank"` and delivered!).
  - Notice `paid_recall_w` had only `~21` D2 examples per 4,096-row block (`0.5%` of updates) while routing/CHECK dominated 384 updates.

---

## 4. Candidate Next Steps for Tier-W Ruling (`13.210324 GPU-h` Remaining Against `40.0000` Envelope)

1. **Option A (Recommended — Close Single-Arm Route C Probes at `C3-P2e` & Advance to Matched 3-Arm `C2` CPU Preparation, With Symmetric `paid_recall_w` / `D2` Retention Balance Inside `C2`)**:
   - Declare the core Route C mechanism **validated** (`P2e-G1` `100%` PASS across all 5 diagnostic banks including `192` matched ID-renaming pairs at `96.35%`; `17/18` `P2e-G2` checks PASS including `30/30 = 100.0%` delivered rebinding, `192/192` ordinary deliveries, `96/96` exact `0.0`-nat parity, `0` stale/unsafe/integrity/CHECK-syntax errors), transparently recording the `0.43 pp` (`98.57%` vs `99.00%`) single-world non-CHECK D2 `paid_recall_w` AST miss without moving any gate post-hoc.
   - Preserve the remaining **`13.210324 GPU-h`** (plus explicit repricing/budget proposal) for the **matched 3-arm `C2` campaign** (`hegel` + `generic` + `current` + optional matched no-CHECK `hegel` control, ALL sharing the symmetric `C3-P2e` 3-block `384u` recipe, with modest symmetric retention parity for `paid_recall_w` / `paid_discovery_l` across all arms so non-CHECK D2 AST syntax stays `>= 99.5%`!). Start immediately on **CPU-only `C2` design & certification**, holding GPU execution for explicit Tier-W + user sign-off.
2. **Option B (Strict Zero-Waiver Single-Arm Pass — `C3-P2f` Before `C2`, `<= 3.50 GPU-h`)**:
   - Run one final single-arm `hegel` probe (`C3-P2f`) adding modest retention weight/coverage on `paid_recall_w` / `paid_discovery_l` (or slightly raising `wire_weight` on non-CHECK retention rows) to push `syntax_valid_rate` from `98.57%` to `>= 99.5%` (`18/18` `P2e-G2` PASS) before beginning `C2` CPU certification. This spends another `~3.0 GPU-h`, reducing remaining Route B+C balance to `~10.2 GPU-h`.
