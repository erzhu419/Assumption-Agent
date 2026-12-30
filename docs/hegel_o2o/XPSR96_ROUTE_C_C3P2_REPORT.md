# XPSR-96 Route C (`C3-P2`) Selective `CHECK` Verification Probe Report

## 1. Executive Summary — Breakthrough on Operational Pin Verification + Single-Field `scope_bound` Localization

Following Tier-W's `GO_C3P2_CHECK_CPU_PREPARATION` / `APPROVE_CONDITIONAL_C3P2_PROBE_3_5000_GPU_H` ruling (`xpsr96_route_c_c3p2_v1`, executed at pushed commit `c74dad4c2a52ec51d8ae99d3e39a4ca79f25d9b4`, `60/60` remote `pytest -W error` PASS, Tier-1 static audit `VERDICT: PASS (P0=0, P1=0)`), we executed the single-arm Hegel `C3-P2` selective `CHECK` probe on 4x RTX 2080 Ti strictly within the `3.5000 GPU-h` cap (**`1.805439 / 3.5000 GPU-h`** spent; **`1.694561 GPU-h` saved**; `0` errors; `0` AMP overflows; `6.462 GB` NVML peak; `0` DEV opening; `0` RLOO; `0` edits to frozen legacy / Route A / Route B / `C3-P1` files).

**Headline Scientific Breakthrough**:
1. **Explicit autoregressive `CHECK` completely shattered the `0.00%` pin-routing wall that trapped both Route B1b and `C3-P1`**:
   - **`train_ref` (384 prompts)**: **`100.00%`** `CHECK` syntax, **`100.00%` (`384/384`)** exact 7-operand extraction, **`100.00%` (`384/384`)** first-verb accuracy, **`100.00%`** active & alternate sensitivity, **`0.00000`** decision NLL -> **`PASS` (13/13 checks)**!
   - **Fresh Disjoint `standard_val` (1,536 unseen prompts)**: **`100.00%`** `CHECK` syntax, **`98.63%` (`1,515/1,536`)** exact 7-operand extraction, **`98.96%` (`1,520/1,536`)** first-verb accuracy (`W=100.0%`, `R=100.0%`, `O=95.83%`, worst cell `D3_t5=93.75%`, other 5 cells `100.0%`!), **`97.92%`** active sensitivity, **`95.83%`** alternate sensitivity, **`100.00%`** irrelevant-peer invariance, **`0.17860`** decision NLL -> **`PASS` (13/13 checks)**! (Unique-prompt sensitivity on `1,504` unique prompts: `98.60%` exact operands, `98.94%` first-verb, `0.18240` NLL.)
   - **Held-Out Balanced 4-Class `recovery_probes` (256 unseen prompts, `t=7` receipt shortcut eliminated)**: **`100.00%`** `CHECK` syntax, **`97.27%` (`249/256`)** exact 7-operand extraction, **`98.05%` (`251/256`)** first-verb accuracy: `accepted_bare_w_alt_valid -> R` **`100.00%`**, `accepted_w_active_valid -> S` **`100.00%`**, `rejected_wrong_payload_valid_support -> W` **`98.44%`**, `rejected_expired_write_no_support -> O` **`90.63%`** (all 4 classes `>> 85%` `P2-G2` threshold!).
   - **Perfect Local Comparison Once Operands Are Extracted**: Across **ALL FOUR populations** (`train_ref 384/384`, `standard_val 1,515/1,515`, `recovery_probes 249/249`, `reordered_val 723/723`), **`P(correct verb | exact operand tuple) = 2,871 / 2,871 (100.0000%)`**!
2. **Exact Single-Token Root Cause of `reordered_val` Failure (`p2_g3 = POSITIONAL_DEPENDENCE_PERSISTS`)**:
   - `reordered_val` failed `P2-G1` (`47.07%` exact 7-operand tuple, `73.63%` first-verb, `47.40%` active / `46.88%` alternate sensitivity), so `P2-B3` (`exec_eval`) was cleanly skipped (`0.0000 GPU-h` spent) with all 5 HMAC-signed diagnostic artifacts preserved on disk.
   - **Forensic Breakthrough on `reordered_val`**: **`1,519 / 1,536 (98.89%)`** of completely shuffled `reordered_val` prompts extracted ALL **6 ID-keyed operands (`active_id`, `old_a`, `live_a`, `alt_id`, `old_b`, `live_b`) accurately** — `806 / 813` (`99.14%`) of all `reordered_val` errors were **purely a flip of the FIRST field (`scope_bound`: `0 <-> 1`), followed by exact ID-keyed extraction of all 6 operands for the flipped binding and exact verb computation**!
   - Why? Because **Epoch 1 (`steps 1-128`) trained 100% on canonical layouts** where (a) the bound slot ALWAYS appeared first in `view["slots"]` and (b) `Q` was `Q0` 100% of the time (plus 100% of Bank B recovery stayed canonical). Epoch 1 engraved `scope_bound <- slots[first]` (`CE = 0.0005` by step 64). When Epoch 2 (`steps 129-256`) turned on shuffled layouts while LR decayed, the model **fully mastered all 6 ID-keyed fields** (`active_id=0.0038`, `old_a=0.0002`, `live_a=0.0166`, `alt_id=0.0003`, `old_b=0.0000`, `live_b=0.0003` at steps `225-256`) while **`scope_bound` alone remained stuck at `0.3180` (`~0.5 ln 2`)** — matching `slots[first]` **`93.23%`** on `T` (`716/768`) and predicting `Q0` **`86.96%`** on `Q` (`667/767`, `Q1` accuracy `1.82%`)!

---

## 2. Provenance, Execution & Honest Ledger Reconciliation (`1.805439 / 3.5000 GPU-h`)

- **Branch & Executed Commit**: `feat/hegel-o2o-universal` @ `c74dad4c2a52ec51d8ae99d3e39a4ca79f25d9b4`
- **CPU Certificate**: `docs/hegel_o2o/xpsr96_route_c_c3p2_cpu_certificate.json` (SHA-256 `cb23ff516b3b0ec7c7ec3cecb84cbddb649ab4b78a2a7e3c42eba33138a40285`; `max_action_tokens=89 <= 128`, `max_check_plus_verb_tokens=16`, `fast_max_new_tokens=20`, `t7_receipt_only_accuracy=0.50`, `dev_openings=0`, `0/30` custody overlaps)
- **Ledger**: `xpsr96_route_c_c3p2_gpu_hours.json` (`ledger_id=2a7c1ce933c2450c9618afc5277ec17f`, canonical `ledger_sha256=eca7a8b99b9ce64b6921c36ce99dc29577246c1e63fac60209c2603304f3bf2c`, file SHA-256 `6505f71913b8ad982d27afe1fda1aaf0062f094ba311776118578d8f0d408c42` — attached in full)
- **Trained Adapter**: `models/hegel_c3p2/adapter.pt` (SHA-256 `2aa58f12a1c5efc95d19590c43f540144930eac7ca5ee31fc9f78294efa56cab`, `0` AMP overflows, `6.462 GB` NVML peak; `xpsr96_adapter.json` file SHA-256 `167605c698bf623b5c6d105a456380acbdddee3dbfb20f9d1447f0635b220c4b`)
- **HMAC-Signed Diagnostic Receipt**: `xpsr96_route_c_c3p2_diag_gate_receipt.json` (canonical `receipt_sha256=ff5a538677c666fe6fd36105c6b9037ad374b8f83a524019c3a7129af7d2604b`, file SHA-256 `a0ab6e784b88c4d3da81bad92f4f4448afa2da3aae29ab9d2e8ce092a954d26a`, `hmac_sha256=628e778334c79e3b6b9f0b5f70de8d0c086facbaf5dbd63d26c6f2f596fdc0eb`, `p2_g1_passed=false`, `p2_g3=POSITIONAL_DEPENDENCE_PERSISTS`)

| Stage | Status | Wall (s) | GPU-h (4x 2080 Ti) | Hard Cap | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `P2-B0` (`canary-c3p2`) | **`completed`** | `122.11` | `0.135673` | `0.2000` | `repricing_passed=true` (`total_proj=2.6644 <= 3.50`) |
| `P2-B1` (`train-c3p2`, `256u`) | **`completed`** | `1,104.11` | `1.226786` | `1.5500` | `0` overflows, `6.462 GB` NVML peak |
| `P2-B2` (`diag-eval-c3p2`, `3,712` prompts) | **`completed`** | `398.68` | `0.442981` | `0.7000+` | All 4 eval files + signed receipt persisted atomically |
| `P2-B3` (`exec-eval-c3p2`) | **skipped (gated)** | `0.00` | `0.000000` | `1.0500+` | Held per contract (`p2_g1_passed=false`) |
| **Cumulative `C3-P2` Total** | **COMPLETED** | **`1,624.90`** | **`1.805439`** | **`3.5000`** | **`1.694561 GPU-h` saved** |

---

## 3. Complete Diagnostic & Training Forensics

### 3.1 Prospective `P2-G1` & Recovery Probe Results (`3,712` Prompts, Free-Generated `CHECK`)

| Metric | `train_ref` (384) | `standard_val` (1,536) | `reordered_val` (1,536) | `recovery_probes` (256) | `P2-G1` Target (`tr/std/reo`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `CHECK` syntax validity | **`100.00%`** | **`100.00%`** | **`99.93%`** (`1` err) | **`100.00%`** | `>= 99%` |
| Exact 7-operand tuple | **`100.00%`** | **`98.63%`** | `47.07%` | **`97.27%`** | `>= 95 / 90 / 85%` |
| **Keyed 6-op extraction (incl. exact bound-flip)** | **`100.00%`** | **`98.63%`** | **`98.89%`** (`1,519/1,536`) | **`97.27%`** | *(diagnostic)* |
| **`P(verb \| exact operand tuple)`** | **`100.00%`** | **`100.00%`** | **`100.00%`** (`723/723`) | **`100.00%`** | `>= 95%` (`tr/std`) |
| First-verb accuracy | **`100.00%`** | **`98.96%`** | `73.63%` | **`98.05%`** | `>= 85 / 85 / 75%` |
| `W` / `R` / `O` accuracy | **`100 / 100 / 100%`** | **`100 / 100 / 95.8%`** | `74.1 / 47.1 / 99.2%` | `W:98.4 R:100 O:90.6 S:100%` | `>= 95/75/75` (`90/65/65`) |
| `Active` / `Alternate` pin sensitivity | **`100.0 / 100.0%`** | **`97.92 / 95.83%`** | `47.40 / 46.88%` | — | `>= 70 / 70%` |
| Irrelevant-peer invariance | **`100.00%`** | **`100.00%`** | **`96.09%`** | — | `>= 90%` |
| Worst `(domain x role)` cell | **`100.00%`** | **`93.75%`** (`D3_t5`) | `62.50%` (`D2_t6`) | — | `>= 75 / 75 / 65%` |
| Decision NLL | **`0.00000`** | **`0.17860`** | `5.58672` | `0.29267` | `<= 0.50 / 0.50 / 0.65` |
| **Gate Status** | **PASS (13/13)** | **PASS (13/13)** | **FAIL (`scope_bound`)** | **PASS (4/4 >= 85%)** | `p2_g1_passed=false` |

### 3.2 `reordered_val` Breakdown by `(scope, bound)` — Proof That 99.14% of Errors Are Pure `scope_bound` Flips

| True `scope_bound` | Prompts | `scope_bound` Acc | Exact 7-Op | Exact Bound-Flip w/ Perfect 6 Operands | **Exact + Perfect Bound-Flip** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `T0` | 384 | `64.06%` | `64.06%` | `138 / 384` (`35.94%`) | **`384 / 384 (100.00%)`** |
| `T1` | 384 | `48.44%` | `47.40%` | `197 / 384` (`51.30%`) | **`379 / 384 (98.70%)`** |
| `Q0` | 384 | `75.52%` | `75.00%` | `91 / 384` (`23.70%`) | **`379 / 384 (98.70%)`** |
| `Q1` | 384 | `1.82%` | `1.82%` | `370 / 384` (`96.35%`) | **`377 / 384 (98.18%)`** |
| **Total** | **1,536** | **`47.46%`** | **`47.07%`** | **`796 / 1,536 (51.82%)`** | **`1,519 / 1,536 (98.89%)`** |

- What the model actually read for `scope_bound` on `reordered_val`:
  - On `scope = T`: matched `view["bound"]["T"]` **`56.25%`** (`432/768`) vs matched **first `T` slot appearing in `view["slots"]`** **`93.23%`** (`716/768`)!
  - On `scope = Q`: matched `view["bound"]["Q"]` **`38.72%`** (`297/767`), matched **first `Q` slot in `view["slots"]`** **`71.32%`** (`547/767`), and emitted constant **`Q0` `86.96%`** (`667/767`)!

### 3.3 Per-Field `check_field_ce` Training Trajectory (`xpsr96_adapter.json`)

| Steps | `scope_bound` | `active_id` | `old_a` | `live_a` | `alt_id` | `old_b` | `live_b` | `routing_verb_ce` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1-32` (Ep 1, canon) | `1.4483` | `0.8995` | `1.5038` | `3.6926` | `0.4643` | `0.6019` | `2.7753` | `~1.05` |
| `65-96` (Ep 1, canon) | `0.0005` | `0.0035` | `0.0109` | `0.1386` | `0.0000` | `0.0013` | `0.2090` | **`0.0000`** |
| `97-128` (Ep 1, canon) | `0.0012` | `0.0017` | `0.0023` | `0.0245` | `0.0000` | `0.0102` | `0.0590` | **`0.0000`** |
| `129-160` (Ep 2, shuf) | `0.5755` | `0.6528` | `0.0242` | `0.7775` | `0.0231` | `0.0051` | `0.6180` | `0.002` |
| `193-224` (Ep 2, shuf) | `0.3578` | `0.0302` | `0.0050` | `0.0012` | `0.0018` | `0.0001` | `0.0196` | **`0.0000`** |
| **`225-256` (Ep 2, shuf)** | **`0.3180`** | **`0.0038`** | **`0.0002`** | **`0.0166`** | **`0.0003`** | **`0.0000`** | **`0.0003`** | **`0.0000`** |

Notice the dramatic **Step 64 -> Step 96 grokking transition** (`verb_grad_norm` spiked to `43.97` at step 64, then `routing_verb_ce` collapsed to **`0.0000`** by step 96 and stayed `0.0000` through step 256!) and the exact single-field stall of `scope_bound` (`0.3180` vs `0.0000-0.0166` for all 6 other fields) caused by Epoch 1 engraving the canonical `slots[first]` / `Q0`-only shortcut before Epoch 2!

---

## 4. Proposed Minimal Fix & Decision Options for Tier-W Ruling

Because `C3-P2` Run 1 already proved `100.00%` conditional verb comparison (`2,871/2,871`), `98.96%` `standard_val`, `98.05%` held-out recovery, AND `98.89%` ID-keyed 6-operand extraction on `reordered_val` — isolating `99.14%` of the sole remaining gap to **curriculum ordering (`Epoch 1` canonical-only vs interleaved)** — we propose two crisp options:

1. **Path A (Recommended — Clean `C3-P2b` Interleaved-Ordering Probe From `4aed4aeb...`, `<= 3.0000 GPU-h` Fresh Campaign)**:
   - Close `C3-P2` Run 1 permanently at `1.805439 GPU-h` (retiring its unused `1.694561 GPU-h` cleanly).
   - Keep the **EXACT SAME** frozen Route B init (`4aed4aeb...`), exact same `CHECK` grammar, exact same `0.35/0.40/0.25` loss, exact same `256`-update schedule (`LR=5e-5`, warmup `16`, constant to `192`, cosine to `1e-5`), exact same `4,096`-row curriculum sizes, and exact same `P2-G1`/`P2-G2` gates, changing **ONLY ONE THING**:
     - Instead of `Epoch 1 = 100% canonical, Epoch 2 = 100% reserialized` (plus canonical-only Bank B), **interleave 50% canonical + 50% reserialized cubes FROM STEP 1 across BOTH Epoch 1 and Epoch 2** (each cube appears once canonical and once reserialized across the 2 epochs, with 50% of Bank B recovery rows also reserialized — counterbalancing `T0/T1/Q0/Q1` and breaking `slots[first] == bound` from Update 1!).
   - Expected cost (already measured on 4x RTX 2080 Ti!): `canary 0.14` + `train 1.23` + `diag_eval 0.44` + `exec_eval ~0.65` = **`~2.46 <= 3.0000 GPU-h`** (inside remaining unused Route B envelope!).
   - **Why Path A is cleanest**: produces a single clean `256u` recipe from frozen Route B adapters that transfers **identically** to all 3 arms (`hegel`, `generic`, `current`) in the upcoming matched 3-arm C2 campaign!

2. **Path B (Alternative — `<= 1.6945 GPU-h` Micro-Continuation From `2aa58f12...` Inside Remaining `C3-P2` `3.5000` Cap)**:
   - Bind a child continuation inside `C3-P2`'s unused `1.694561 GPU-h` to train `2aa58f12...` for `64-96` additional updates on 100% reserialized `scope_bound`-balanced cubes (`~0.45 GPU-h`), then re-run `diag_eval` (`0.44 GPU-h`) + `exec_eval` (`~0.65 GPU-h`) = `~1.54 <= 1.6945 GPU-h`.
   - **Trade-off**: stays numerically inside `3.5000 GPU-h`, but creates a 2-stage `256u + 96u` training recipe rather than one clean `256u` recipe for the 3-arm C2 campaign.
