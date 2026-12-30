# XPSR-96 Route C (`C3-P2b`) Order-Only Interleaved `CHECK` Probe Report

## 1. Executive Summary — Clean Order-Only Falsification + Sub-Token Proof That `binding_bit` Distributional Bias Is the Sole Remaining Bottleneck

Following Tier-W's `APPROVE_C3P2B_PATH_A_REVISED` / `GO_C3P2B_ORDER_ONLY_CPU_RECERTIFICATION` ruling (`xpsr96_route_c_c3p2b_v1`, executed at pushed commit `26a315fc646fd73bf39c8d2ad563120326cee73c`, `83/83` remote `pytest -W error` PASS, Tier-1 static audit `VERDICT: PASS (P0=0, P1=0)`), we executed the strictly order-only `C3-P2b` experiment on 4x RTX 2080 Ti within the `3.0000 GPU-h` cap (**`1.809340 / 3.0000 GPU-h`** spent; **`1.190660 GPU-h` saved**; `0` errors; `0` AMP overflows; `6.462 GB` NVML peak; `0` DEV openings; `0` RLOO; `0` edits to frozen legacy / Route A / Route B / `C3-P1` / `C3-P2` files).

**Headline Scientific Outcome**:
1. **Standard-Layout Mastery Strengthened Further (Zero Regression, `P(verb | exact tuple) = 100.00%`)**:
   - **`train_ref` (384 prompts)**: **`100.00%`** syntax, **`100.00%` (`384/384`)** exact 7-operand tuple, **`100.00%`** first-verb, **`100.0% / 100.0%`** active/alt sensitivity, **`0.00001`** decision NLL -> **`PASS (13/13)`**.
   - **Fresh Disjoint `standard_val` (1,536 unseen prompts)**: **`100.00%`** syntax, **`99.22%` (`1,524/1,536`)** exact 7-operand tuple (up from `98.63%` in Run 1; all `12/12` errors came from a single `D3 t=5` symmetric-swap pin pattern `87:B->J / 86:J->B`), **`99.22%`** first-verb (`W=100.0%`, `R=100.0%`, `O=96.88%`, worst cell `95.31%`), **`98.44% / 96.88%`** active/alt sensitivity, **`100.00%`** peer invariance, **`0.16650`** decision NLL -> **`PASS (13/13)`**.
   - **Held-Out Balanced 4-Class `recovery_probes` (256 unseen prompts)**: **`100.00%`** syntax, **`96.09%` (`246/256`)** joint operand+verb (`rejected_wrong_payload -> W`: `100.00%`, `rejected_expired -> O`: `95.31%`, `accepted_bare_w_alt -> R`: `95.31%`, `accepted_w_active -> S`: `93.75%`), **`97.27%` (`249/256`)** verb-only (`100.00% / 95.31% / 95.31% / 98.44%`) — all 4 classes well above `85%`.
   - **Perfect Conditional Routing Across ALL Populations**: **`P(correct verb | exact operand tuple) = 2,932 / 2,932 (100.0000%)`** (`train_ref 384/384`, `standard_val 1,524/1,524`, `reordered_val 778/778`, `recovery_probes 246/246`).
2. **Decisive Falsification of the Order-Only Hypothesis — Confirming Tier-W's Distributional Shortcut Prediction (`p2_g3 = POSITIONAL_DEPENDENCE_PERSISTS`)**:
   - Interleaving layouts from Update 1 (`order_sha256 = 5f1787e4...`, preserving all `8,192` presentations and `351,950` supervised actor tokens) moved `reordered_val` only slightly (`47.07% -> 50.65%` exact 7-op tuple; `73.63% -> 74.87%` first-verb; `5.5867 -> 4.5726` NLL), failing `P2-G1` and cleanly skipping `P2b-B3 exec_eval` (`0.0000 GPU-h`).
   - **New Sub-Token Split-CE Proof**: Our new non-optimizing `scope_letter_ce` vs `binding_bit_ce` logger isolated the failure to **ONE SINGLE TOKEN OUT OF THE ENTIRE COMMAND**: at updates `225-256`, **`scope_letter_ce = 0.000471`**, `active_id = 0.002695`, `old_a = 0.0000`, `live_a = 0.0019`, `alt_id = 0.0009`, `old_b = 0.0000`, `live_b = 0.0000`, and `routing_only_verb_ce = 0.000002` — whereas **`binding_bit_ce` alone stalled flat at `0.403570`** from update 97 through update 256!
   - **Shortcut Attribution on `reordered_val`**: `94.20%` (`714/758`) of all `reordered_val` tuple errors were **pure binding flips with exact reoriented 6-operand extraction** (`98.28%` involved any wrong binding; `97.14%` = `1,492/1,536` achieved correct ID-keyed extraction up to active/alternate exchange; 48-parent paired equivariance `both_id_keyed_up_to_exchange = 96.35%`, 95% CI `[93.88%, 98.50%]`).
     - On `T`, interleaving reduced first-slot matching from `93.23%` (Run 1) to **`71.02%`** (`544/766`) vs true `bound["T"]` **`57.96%`** (`444/766`), yet a **`36-47 pp` cliff** remained between `first_agrees` (`T0: 84.62%`, `T1: 72.41%`) and `first_conflicts` (`T0: 37.50%`, `T1: 36.54%`) — directly reflecting the **`76.79%`** (`5,504/7,168`) first-slot correlation in the preserved TRAIN multiset.
     - On `Q`, the model predicted constant **`Q0` `88.17%`** (`671/761`), leaving **`Q1` at `5.73%`** (`22/384`: `9.72%` when `first_agrees`, `3.43%` when `first_conflicts`) — directly reflecting the **`81.94%`** (`2,832/3,456`) `Q0` majority bias (`0` `Q1` in canonical Epoch 1 and `0` `Q1` across all `1,024` recovery presentations).

---

## 2. Provenance, Execution & Honest Ledger Reconciliation (`1.809340 / 3.0000 GPU-h`)

- **Branch & Executed Commit**: `feat/hegel-o2o-universal` @ `26a315fc646fd73bf39c8d2ad563120326cee73c`
- **CPU Certificate**: `docs/hegel_o2o/xpsr96_route_c_c3p2b_cpu_certificate.json` (SHA-256 `c5d01f66d6d78623d6feb6ecce4bc274f046abce74934bb93b8ddcfa592a1c9a`; frozen `C3-P2` cert SHA-256 `cb23ff516b3b0ec7c7ec3cecb84cbddb649ab4b78a2a7e3c42eba33138a40285`; all 7 bank digests unchanged; `order_sha256 = 5f1787e4ae9c85f16d7bc4b73ec1fda93999d2b1604e53d4d499f4aaf398050f`; `total_supervised_actor_tokens = 351950`; `11,048/11,048` 2-token `scope_bound`; `dev_openings = 0`; `rloo_updates = 0`)
- **Ledger**: `xpsr96_route_c_c3p2b_gpu_hours.json` (`ledger_id = 77c5508dd5c1459d9f3a35071ce856b4`, canonical `ledger_sha256 = 3154fc05db1a6ea4ee5f21e27ec7e191b11c6356f7accda4f578c853f12b9b4a`, file SHA-256 `c97f4e112f3c68de3d6358e830287dfab3bbb58728032baf57cc2a85c3969038`)
- **Trained Adapter**: `models/hegel_c3p2b/adapter.pt` (adapter SHA-256 `066b7314d9e05c1b96ac46729eca288f951a239b4bede769856d1bb75f5ec9da`, file SHA-256 `511604b0e084250ae98d724427db9ba70a2007169cecdbef32fd258367d49304`, `xpsr96_adapter.json` file SHA-256 `63c96ae3c28ae68906643663fc7e2bc290f570faf0b5fc61a9fe5f087142876d`, `0` AMP overflows, `6.4617 GB` NVML peak)
- **HMAC-Signed Diagnostic Receipt**: `xpsr96_route_c_c3p2b_diag_gate_receipt.json` (canonical `receipt_sha256 = 19665e9d9ad6ba9c96f78591bd4518b1d880e121225d0a153d39365cbea1cbd8`, file SHA-256 `c99713196fa99ff0665d9aa85ef7c1d76c89b6e2cda03cf0dc879999cd673d07`, `hmac_sha256 = 05dba5b07c60821b046b447ccdeab1fdee79ae7ffa2cbb7a110b9a8294c0d8c6`, `p2_g1_passed = false`, `p2_g3 = POSITIONAL_DEPENDENCE_PERSISTS`)
- **Eval Report Files**: `xpsr96_route_c_c3p2b_eval_report.json` (SHA-256 `77c572b622c1cfc1742600937fa70838920175d63043bd78ff8050960dacfac0`) and `.md` (SHA-256 `7fc0fd088d2a3d02c532cb6da3c5ab53fa3ea30440208a37e161511cdb8ceeaa`)

| Stage | Status | Wall (s) | GPU-h (4x 2080 Ti) | Prospective Guard | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `P2b-B0` (`canary-c3p2b`) | **`completed`** | `122.60` | `0.136225` | `<= 0.2000` | `repricing_passed=true` (`total_proj=2.6455 <= 3.00`, pre-exec `1.9195 <= 2.05`) |
| `P2b-B1` (`train-c3p2b`, `256u`) | **`completed`** | `1,108.63` | `1.231812` | `<= 1.3500` | `0` overflows, `6.462 GB` NVML peak |
| `P2b-B2` (`diag-eval-c3p2b`, `3,712` prompts) | **`completed`** | `397.17` | `0.441303` | `pre-exec <= 2.0500` | All 4 eval files + signed receipt + eval report persisted atomically |
| `P2b-B3` (`exec-eval-c3p2b`) | **skipped (gated)** | `0.00` | `0.000000` | `reserve >= 0.9500` | Held cleanly per contract (`p2_g1_passed=false`) |
| **Cumulative `C3-P2b` Total** | **COMPLETED** | **`1,628.41`** | **`1.809340`** | **`<= 3.0000`** | **`1.190660 GPU-h` saved** (`19.9176 GPU-h` unused in Route B envelope) |

---

## 3. Complete Diagnostic & Sub-Token Training Forensics

### 3.1 Prospective `P2-G1` & Recovery Probe Results (`C3-P2b` vs `C3-P2` Run 1)

| Metric | `train_ref` (384) | `standard_val` (1,536) | `reordered_val` (1,536) | `recovery_probes` (256) | `P2-G1` Target (`tr/std/reo`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `CHECK` syntax validity | **`100.00%`** | **`100.00%`** | **`99.41%`** | **`100.00%`** | `>= 99%` |
| Exact 7-operand tuple | **`100.00%`** | **`99.22%`** *(Run 1: 98.63%)* | `50.65%` *(Run 1: 47.07%)* | **`96.09%`** joint | `>= 95 / 90 / 85%` |
| **ID-keyed 6-op up to exchange** | **`100.00%`** | **`99.22%`** | **`97.14%`** (`1,492/1,536`) | **`96.09%`** | *(diagnostic)* |
| **`P(verb \| exact operand tuple)`** | **`100.00%`** | **`100.00%`** | **`100.00%`** (`778/778`) | **`100.00%`** (`246/246`) | `>= 95%` (`tr/std`) |
| First-verb accuracy | **`100.00%`** | **`99.22%`** | `74.87%` | **`97.27%`** verb-only | `>= 85 / 85 / 75%` |
| `W` / `R` / `O` accuracy | **`100 / 100 / 100%`** | **`100 / 100 / 96.9%`** | `75.1 / 51.3 / 97.9%` | `W:100 R:95.3 O:95.3 S:93.8%` *(joint)* | `>= 95/75/75` (`90/65/65`) |
| `Active` / `Alternate` pin sensitivity | **`100.0 / 100.0%`** | **`98.44 / 96.88%`** | `50.78 / 50.78%` | — | `>= 70 / 70%` |
| Irrelevant-peer invariance | **`100.00%`** | **`100.00%`** | **`92.97%`** | — | `>= 90%` |
| Worst `(domain x role)` cell | **`100.00%`** | **`95.31%`** | `67.97%` | — | `>= 75 / 75 / 65%` |
| Decision NLL | **`0.00001`** | **`0.16650`** | `4.57264` | `0.57867` | `<= 0.50 / 0.50 / 0.65` |
| **Gate Status** | **PASS (13/13)** | **PASS (13/13)** | **FAIL (`binding_bit`)** | **PASS (4/4 >= 85%)** | `p2_g1_passed=false` |

### 3.2 Sub-Token Split-CE Training Trajectory (`xpsr96_adapter.json`)

| Updates | `scope_letter_ce` | **`binding_bit_ce`** | `active_id` | `old_a` | `live_a` | `alt_id` | `old_b` | `live_b` | `routing_verb_ce` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1-32` | `2.097460` | `1.259774` | `1.052138` | `1.5542` | `3.7584` | `0.4887` | `0.5953` | `2.9031` | `1.094455` |
| `33-64` | `0.015731` | `0.730278` | `0.357343` | `0.0262` | `1.1687` | `0.0253` | `0.0187` | `1.0789` | `0.932529` |
| `65-96` | `0.019229` | `0.548503` | `0.242066` | `0.0185` | `0.6849` | `0.0014` | `0.0007` | `0.6758` | `0.416462` |
| `97-128` | `0.003076` | `0.469357` | `0.204765` | `0.0099` | `0.4953` | `0.0014` | `0.0025` | `0.3755` | `0.013403` |
| `129-160` | `0.006445` | `0.513956` | `0.139816` | `0.0035` | `0.2152` | `0.0109` | `0.0045` | `0.0525` | `0.000088` |
| `161-192` | `0.001359` | `0.398036` | `0.223414` | `0.0074` | `0.0902` | `0.0047` | `0.0003` | `0.0694` | `0.000394` |
| `193-224` | `0.028417` | `0.451090` | `0.034391` | `0.0034` | `0.0070` | `0.0083` | `0.0000` | `0.0117` | `0.000029` |
| **`225-256`** | **`0.000471`** | **`0.403570`** | **`0.002695`** | **`0.0000`** | **`0.0019`** | **`0.0009`** | **`0.0000`** | **`0.0000`** | **`0.000002`** |

### 3.3 `reordered_val` Binding-Bit & Shortcut Forensics (Incl. 48-Parent Paired Equivariance)

| True `scope_bound` | Scope Letter Acc | Binding Bit Acc | `first_agrees` Acc | `first_conflicts` Acc | Exact 7-Op | Pure Flip (`reoriented`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `T0` (384) | `100.00%` | `63.02%` | `84.62%` (`176/208`) | `37.50%` (`66/176`) | `62.76%` | `35.68%` |
| `T1` (384) | `99.48%` | `52.60%` | `72.41%` (`126/174`) | `36.54%` (`76/208`) | `52.60%` | `46.35%` |
| `Q0` (384) | `100.00%` | `82.29%` | `92.31%` (`192/208`) | `70.45%` (`124/176`) | `81.51%` | `15.89%` |
| `Q1` (384) | `98.18%` | **`5.73%`** | `9.72%` (`14/144`) | `3.43%` (`8/233`) | `5.73%` | `88.02%` |

- **Shortcut correlations**: `T` matched `first_displayed_focal_slot` `71.02%` vs true `bound["T"]` `57.96%`; `Q` emitted constant `Q0` `88.17%` (`671/761`) vs true `bound["Q"]` `44.42%`. Across all 96 `reordered_val` cubes, `41` were `16/16` right, `41` were `0/16` right, and `14` were mixed.
- **48-parent clustered paired equivariance (`1,536` pairs, `2,000` bootstrap resamples)**: `both_exact_operand_tuple = 50.39%` (95% CI `[41.93%, 59.05%]`), `both_correct_binding_bit = 50.91%` (`[42.32%, 59.77%]`), `both_correct_verb = 74.09%` (`[69.53%, 78.65%]`), **`both_id_keyed_up_to_exchange = 96.35%` (`[93.88%, 98.50%]`)**.

---

## 4. Proposed Next Step (`C3-P2c` — Fully Counterbalanced Binding Curriculum, Per Tier-W Section 8)

`C3-P2b` cleanly ruled out ordering alone while proving that every other operation (`scope_letter`, all 6 ID-keyed operand lookups, and conditional routing comparison) already converges to `97-100%`. Following Tier-W's pre-specified Section 8 design, we request authorization to close `C3-P2b` at `1.809340 GPU-h` and prepare **`C3-P2c` (`<= 3.0000 GPU-h` fresh from frozen Route B `4aed4aeb...`, same 256u, same `CHECK` grammar, same frozen `train_ref`/`standard_val`/`reordered_val`/`val_recovery_probes`/`val_exec_subset` evaluation banks, same `P2-G1`/`P2-G2` gates, `0` DEV, `0` RLOO)**:

- **Core Counterbalancing Intervention (Applied to BOTH Routing Bank A and Recovery Bank B)**:
  - Keep the exact same 192 TRAIN routing anchors, exact same 512 recovery examples per epoch, and exact same 512 retention rows (`8,192` presentations total), applying deterministic host-replayed physical slot-relabeling + vector permutation so that across BOTH epochs and BOTH Bank A and Bank B:
    1. Exact **`P(bound[s] == 1 | s) = 1/2`** for both `s = T` and `s = Q` (destroying the `81.94%` `Q -> Q0` shortcut to exact `50.00%`).
    2. Exact **`P(first_displayed_focal_slot == bound[s] | s, bound) = 1/2`** (destroying the `76.79%` first-slot shortcut to exact `50.00%`).
    3. Exact **`P(bound[s] == world.b | s) = 1/2`** and **`P(bound[T] == bound[Q]) = 1/2`** (destroying all `world.b` / `units` / peer-bound shortcuts to exact `50.00%`, leaving `"bound":{scope: bit}` as the **unique** predictive feature with entropy `ln 2` for every shortcut!).
  - Maintain a clean **canonical-anchor subset** (e.g. `25%` of canonical-order rows where `first_slot == bound` and `bound[s] == 0` for `Q` / `b` for `T`, or balanced across the 4×2 layout cells) so `standard_val` (`100%` canonical) remains strictly in-distribution alongside `reordered_val`!
- **Specific Sub-Design Questions for Tier-W Ruling**:
  1. **Option C1 (Pure Counterbalancing, Equal `1/7` `CHECK` Field Weights — `binding_bit` = `2.19%` global loss share)** vs **Option C2 (Counterbalancing + Split 8-Field Equal Weights `scope_letter` & `binding_bit` = `1/8` each, or `2x` `binding_bit` inside `L_CHECK` -> `~4.38%` global loss share)**: given `binding_bit` currently gets only `0.35 * 0.875 / 7 / 2 = 2.19%` of total loss, should `C3-P2c` keep strictly equal `1/7` field weights (single-factor isolation) or promote `binding_bit` to its own equal semantic field (`1/8` of `L_CHECK`, raising it from `2.19% -> 3.83%`)?
  2. Confirm whether `C3-P2c` passing `P2-G1` + `P2-G2` directly authorizes CPU preparation of the matched 3-arm `C2` campaign (`hegel`, `generic`, `current` + matched no-CHECK control, planning envelope `<= 18.0000 GPU-h`, separate GPU sign-off before execution).
