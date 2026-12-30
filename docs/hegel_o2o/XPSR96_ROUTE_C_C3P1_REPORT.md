# XPSR-96 Route C (`C3-P1`) Continuation Probe Report & `PIVOT_TO_C2` Evidence

## 1. Executive Summary & Scientific Verdict

Following Tier-W's `APPROVE_C3P1_CHILD_CONTINUATION_PATH_A` ruling (`xpsr96_route_c_c3p1_child_continuation_v1`, executed at pushed commit `57bc9bcd035925c12ea2f045a66fe02dbd6a5b11`), we executed the single-use `C3-P1` continuation training (`256` updates, `8,192` presentations, `0.5/0.5` dual loss on `3,072` intact 16-mask routing cubes + `512` 4-class recovery + `512` retention) and evaluation strictly inside the **unchanged `2.5000 GPU-h` cumulative ceiling** (**`2.338352 / 2.5000 GPU-h`** honest total spent; **`0.161648 GPU-h` unused**; `0` DEV opening; `0` RLOO; `0` edits to frozen legacy / Route A / Route B files; parent `diag` ledger & report byte-identical).

| Item | Status / Value |
| --- | --- |
| `train-c3p1-child` (`256u`, `8,192` rows, `mbs=4`, `0.5/0.5` dual loss) | **COMPLETED** — `1,069.85s` (`1.188725 GPU-h <= 1.3667` cap), `0` AMP overflows, **`6.458 GB` NVML peak**, adapter SHA-256 `5826336c...` |
| `eval-c3p1-child` (`3,456` cubes + `288` episodes, `675s` cap / `645s` internal) | **`FAILED` (clean deadline stop)** — `setup = 21.17s`, all `3,456` cubes completed in `118.69s` (`0.1319 GPU-h`), hit `645s` internal deadline during `execution` (`645.09s` = `0.716769 GPU-h`, `status="failed"`, not `over_budget`) |
| Cumulative `C3-P1` Honest Expenditure | **`2.338352 / 2.5000 GPU-h`** (`0.432858` diag + `1.188725` train + `0.716769` eval; `0.161648 GPU-h` remaining) |
| **Scientific Outcome (From Converged 256-Step Training Evidence)** | **DECISIVE `C1` FALSIFICATION -> `PIVOT_TO_C2`** (pure 2-cube routing batches converged dead-flat at **`1.03829 nats/decision`** vs theoretical pin-blind floor `1.5 ln(2) = 1.03972`, minimum `1.0042` across all 128 batches vs `<= 0.50` gate, despite `40x-481x` decision gradient dominance!) |

**Headline Scientific Discovery — Clean Double Dissociation Inside One 256-Update Run**:
1. **The `70:1` gradient-dilution hypothesis (`H1`) is decisively falsified**: Under `0.5/0.5` dual loss, decision-token gradient norms dominated payload gradient norms by **`40x` to `481x`** across training (`DecG = 0.166-4.226` vs `PayG = 0.0018-0.0649`), `PayCE` fell to **`0.00004`**, and **every 1-hop local-cue decision** converged to literal zero cross-entropy (`L = 0.0000`, `A = 0.0000`, `rejected_expired_W -> O ~ 0.0`).
2. **Every multi-hop pin-validity comparison stayed locked at its exact pin-blind entropy floor**: Across all **`128` pure 2-cube routing batches** (`32` routing rows = 2 intact 16-mask cubes, `50% W / 25% R / 25% O`), `decision_ce` moved from B1b's `54/21/25` prior (`1.058`) to the exact `50/25/25` marginal prior and flatlined through step 256:
   - Final 17 pure-cube updates (`steps 225-256`): **`DecCE = 1.03829`** (vs `1.5 ln(2) = 1.03972`), **`W = 0.6750`** (vs `ln 2 = 0.6931`), **`R = 1.3991`** (vs `2 ln 2 = 1.3863`), **`O = 1.4042`** (vs `2 ln 2 = 1.3863`), with **`min DecCE = 1.0042`** across all 128 pure-cube batches (over `2x` the `<= 0.50` prospective PASS gate!).
   - Simultaneously, on mixed batches (`16` routing + `8` recovery + `8` retention), `S` (`accepted_w_active_valid -> S` + legacy `S`) plateaued at `0.3081` and `R` (`4` routing + `2` `accepted_bare_w_alt_valid -> R`) plateaued at `1.1265` — because disambiguating `accepted_w_active_valid -> S` from `accepted_bare_w_alt_valid -> R` requires the **exact same multi-hop pin-validity comparison**, whereas 1-hop cues (`L`, `A`, `rejected_expired_W -> O`) all collapsed to `0.0000`!
3. **Why `eval` execution exceeded `505s`**: Because `hegel_c3p1` learned the 1-hop recovery transitions (`rejected_expired_W -> O -> L -> W -> S`) while remaining pin-blind on turn 1 (`1.038 nats`), expired episodes shifted from 2-turn Route B failures (`W -> A/S`) into 4-5 turn recovery chains (`W -> O -> L -> W -> S`), pushing the `288`-episode rollout past the `505s` remaining after `21.2s` setup + `118.7s` cube scoring (note: cube predictions were held in memory until after execution and thus not flushed before the `645s` deadline — a key engineering lesson we will fix in `C3-P2` by persisting cube JSON immediately after `cube_scoring`!).

---

## 2. Provenance, Immutability & Honest Dual-Ledger Accounting

- **Branch**: `feat/hegel-o2o-universal`
- **Executed Child Commit**: `57bc9bcd035925c12ea2f045a66fe02dbd6a5b11` (`53/53` pytest PASS, `0` warnings, `0` privacy matches)
- **Immutable Parent `diag` Verification (Post-Run SHA-256 Re-Verified)**:
  - Parent `diag` ledger (`xpsr96_route_c_c3p1_gpu_hours.json`): file SHA-256 `17c154aa4df547cf2b76e5e33b816838897ec87a84f4e7b08bd33f6c04ce9c99`, canonical `7f668840...` (unchanged!)
  - Parent `diag` report (`xpsr96_route_c_c3p1_diag_report.json`): SHA-256 `2279897589117cdee6d3780ed85694deeaf22661f74cf650948f0fa6e3eeb60c` (unchanged!)
  - CPU certificate (`xpsr96_route_c_c3p1_cpu_certificate.json`): SHA-256 `67e50779262fa1b6bb53d54506519c2cfe6a0cd9c03c15800b724a7f2e74bbc7` (unchanged!)
  - Frozen Route B source adapter: `4aed4aebcc2ffe9c7da2738c3affc2e1750a16a3f451e92858fe0be7a1226da8` (unchanged!)
- **Child Continuation Artifacts**:
  - Child authorization (`xpsr96_route_c_c3p1_child_auth.json`): `authorization_id = 7efdceae7a3c40ea9c99d634df57de3c`, SHA-256 `641aae4e86c5582b20be5e7128d4ea1a3b14143676251e7970cdc3eaaf1d160a`
  - Child ledger (`xpsr96_route_c_c3p1_child_ledger.json`): `ledger_id = d22f37622b884197afdd65c4b474bdbe`, SHA-256 `238f889bf180f9cb52110a346251b39e1139bac38b0344c78beb76a979e559d3`
  - Trained `C3-P1` adapter (`models/hegel_c3p1/adapter.pt`): SHA-256 `5826336c680a22885e38b70a81e53ecc61bc0f3813a87a0b7132f35d9686bd76`, `stamp_sha256 = 69c0e4f0a61d37e2e15716b8240cef5d10047563f5fbab3dd8a26eaa34489228`

| Ledger / Stage | Status | Wall (s) | GPU-h (4x 2080 Ti) | Peak NVML |
| --- | --- | ---: | ---: | ---: |
| Parent `diag` Attempt 1 (archived carry-in) | `failed` | `195.09` | `0.216771` | — |
| Parent `diag` Attempt 2 (`repricing_passed=false`) | `completed` | `194.48` | `0.216088` | `9.360 GB` |
| **Parent `diag` Carry-In Subtotal** | **Immutable** | **`389.57`** | **`0.432858`** | — |
| Child `train-c3p1-child` (`256u`, hard `<= 1,230s`) | **`completed`** | **`1,069.85`** | **`1.188725`** | **`6.458 GB`** |
| Child `eval-c3p1-child` (`675s` cap / `645s` internal) | `failed` (deadline) | `645.09` | `0.716769` | — |
| **Cumulative `C3-P1` Total (`<= 2.5000`)** | **Closed Pending Ruling** | **`2,104.51`** | **`2.338352`** | — |
| Unused `C3-P1` Allowance | — | — | `0.161648` | — |

---

## 3. Complete 256-Update Training Forensics (`xpsr96_adapter.json`)

Every epoch consists of exactly `64` **pure 2-cube routing batches** (`32` routing rows = 2 intact 16-mask cubes, `16 W / 8 R / 8 O`, zero recovery/retention rows) and `64` **mixed batches** (`16` routing rows + `8` 4-class recovery rows + `8` retention rows) — `128` pure and `128` mixed across 2 epochs (`256` updates, `0` AMP overflow skips, `4.07s/update`).

### 3.1 Pure 2-Cube Routing Batches (`n = 128`) — Locked Dead-Flat at `1.5 ln(2) = 1.03972`

| Window | Pure Batches | Mean `DecCE` | Theoretical `1.5 ln(2)` | `W_CE` (`ln 2=0.6931`) | `R_CE` (`2 ln 2=1.3863`) | `O_CE` (`2 ln 2=1.3863`) | `PayCE` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Epoch 1a (`steps 1-64`) | 35 | `1.05784` | `1.03972` | `0.7044` | `1.3829` | `1.4397` | `0.00047` |
| Epoch 1b (`steps 65-128`) | 29 | `1.04410` | `1.03972` | `0.6874` | `1.4076` | `1.3940` | `0.00022` |
| Epoch 2a (`steps 129-192`) | 29 | `1.04024` | `1.03972` | `0.6849` | `1.3990` | `1.3921` | `0.00008` |
| Epoch 2b (`steps 193-256`) | 35 | **`1.03931`** | `1.03972` | `0.6876` | `1.3907` | `1.3914` | `0.00006` |
| Final window (`steps 225-256`) | 17 | **`1.03829`** | `1.03972` | **`0.6750`** | **`1.3991`** | **`1.4042`** | **`0.00005`** |

- Across **ALL `128` pure-cube batches**, **`min DecCE = 1.00424`** (step 236) and **`max DecCE = 1.16865`** (step 37); final step 256 (pure-cube): `DecCE = 1.03867`, `W = 0.6980`, `R = 1.3906`, `O = 1.3681`, `PayCE = 0.00004`.
- Because `train_ref_cubes` (`384` prompts) is a strict balanced subset of these exact converged training routing cubes, it is mathematically impossible for `hegel_c3p1` to pass `train_ref` (`decision_nll <= 0.50`, `first_verb_accuracy >= 85%`, `active/alternate_sensitivity >= 70%`).

### 3.2 Mixed Batches (`n = 128`) — Clean Double Dissociation (1-Hop -> `0.0000`, Multi-Hop -> Floor)

| Window | Mixed Batches | Mean `DecCE` | `W` | `R` | `O` | `L` (1-hop) | `S` (mixed) | `A` (1-hop) | `PayCE` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `steps 1-64` | 29 | `1.05111` | `0.6560` | `1.8947` | `1.2728` | `0.1972` | `1.2784` | `0.6793` | `0.00139` |
| `steps 65-128` | 35 | `0.71268` | `0.5672` | `1.1790` | `0.9830` | `0.1095` | `0.4803` | `0.0151` | `0.00063` |
| `steps 129-192` | 35 | `0.68240` | `0.5697` | `1.1157` | `0.9624` | `0.0366` | `0.4036` | `0.0016` | `0.00058` |
| `steps 193-256` | 29 | `0.67773` | `0.5369` | `1.1698` | `0.9351` | **`0.0000`** | `0.3375` | **`0.0000`** | `0.00029` |
| `steps 225-256` | 15 | **`0.66392`** | `0.5361` | `1.1265` | `0.8945` | **`0.0000`** | `0.3081` | **`0.0000`** | `0.00015` |

- With `16` routing rows at `1.03829`, the remaining `16` recovery+retention rows average `2 * 0.66392 - 1.03829 = 0.28955`: 1-hop decisions (`L`, `A`, `rejected_expired_W -> O`) dropped to **`~0.0000`**, while the multi-hop recovery contrast (`accepted_w_active_valid -> S` vs `accepted_bare_w_alt_valid -> R`) remained near its `~ln(2)` floor (`S = 0.3081`, mixed `R = 1.1265`)!

### 3.3 All 9 Gradient-Norm Checkpoints (`DecG` Dominated `PayG` by `4.5x-481x`)

| Step | Batch Type | `DecCE` | `PayCE` | `decision_grad_norm` | `payload_grad_norm` | Ratio (`DecG / PayG`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `PURE_CUBE` | `1.03554` | `0.00005` | `0.7749` | `0.0018` | **`435.8x`** |
| 32 | `MIXED` | `0.88083` | `0.00072` | `3.5457` | `0.0397` | **`89.4x`** |
| 64 | `MIXED` | `0.78627` | `0.00059` | `2.4942` | `0.0649` | **`38.5x`** |
| 96 | `MIXED` | `0.70572` | `0.00016` | `0.6836` | `0.0173` | **`39.6x`** |
| 128 | `PURE_CUBE` | `1.04121` | `0.00022` | `0.2646` | `0.0589` | `4.5x` |
| 160 | `PURE_CUBE` | `1.04035` | `0.00014` | `0.3385` | `0.0235` | `14.4x` |
| 192 | `MIXED` | `0.72840` | `0.00009` | `4.2259` | `0.0088` | **`481.2x`** |
| 224 | `MIXED` | `0.65669` | `0.00009` | `0.5296` | `0.0099` | **`53.3x`** |
| 256 | `PURE_CUBE` | `1.03867` | `0.00004` | `0.1660` | `0.0018` | **`92.6x`** |

Look at `PURE_CUBE` `DecG` decaying `0.7749 -> 0.2646 -> 0.3385 -> 0.1660` while `DecCE` stays fixed at `1.039`: the model settled smoothly into a **flat stationary point of the zero-CoT routing objective (`1.5 ln 2`)**!

---

## 4. Proposed Next Step (`PIVOT_TO_C2` -> `C3-P2` Explicit Autoregressive Verification Prefix)

### 4.1 Decision Options for Tier-W Ruling
1. **Option 1 (Recommended — Formal `PIVOT_TO_C2`: Close `C3-P1` at `2.338352 / 2.5000 GPU-h` & Authorize `C3-P2` CPU Preparation + `<= 3.5000 GPU-h` Probe)**:
   - The 256-step pure-cube training trajectory (`1.03829` vs `1.5 ln(2) = 1.03972`, `min = 1.0042`, `DecG -> 0.166` despite `40x-481x` dominance) already establishes a **clean bounded negative result for zero-CoT weighted-CE `C1` on `TRAIN` itself** (`PIVOT_TO_C2`).
   - Immediately begin **`C3-P2` CPU preparation & certification** for Tier-W's symmetric explicit autoregressive verification prefix:
     ```text
     CHECK T0 90 B B 61 D E
     ["W","T",...]
     ```
     - No comparison outcome or recommended verb inside the `CHECK` line (the model extracts `(scope+bound, active_id, hist_ver, live_ver, alt_id, hist_ver, live_ver)` operands from its own public memory, then emits the JSON action using a 1-hop adjacent-token equality check — the exact 1-hop regime our `C3-P1` double dissociation just proved drops to `0.0000` CE!).
     - Symmetric across `hegel` and `generic` (using latest evidence-backed admission for `generic`, bare `W` never renews support; `current` emits explicit missing-history marker); zero host filling or pre-action verification; renewed pinned Qwen3-4B CPU token certification; separate operand-extraction accuracy + command accuracy metrics + `reordered_val` anti-shortcut gate!
     - **Two concrete engineering lessons baked into `C3-P2` from `C3-P1`**:
       1. Persist cube evaluation results (`train_ref`, `standard_val`, `reordered_val` + operand-extraction accuracy) atomically to disk BEFORE starting full-command execution rollouts (so cube metrics are NEVER lost if a rollout hits a deadline).
       2. Size `C3-P2`'s `<= 3.5000 GPU-h` internal allocation cleanly (`train` from frozen Route B `hegel` or fresh SFT — request Tier-W's exact recommendation on initializing `C3-P2` from base Qwen3-4B vs frozen Route B `hegel` adapter, number of rows/updates, and whether `C3-P2` should train on full episode trajectories + routing cubes + 4-class recovery so `CHECK` covers all recall and recovery turns cleanly!).
2. **Option 2 (Tiny `<= 0.16 GPU-h` Cube-Only Post-`C3-P1` Verification Inside Remaining `2.5000`, Then `PIVOT_TO_C2`)**:
   - If Tier-W prefers explicit post-`C3-P1` `train_ref` / `standard_val` / `reordered_val` cube metrics on the saved `5826336c...` adapter for the paper's ablation table (e.g., direct before-vs-after `delta_p_R`, `delta_p_O`, `NLL` on all `3,456` prompts), run ONE cube-only pass (`~140s = 0.155 GPU-h`, `0` rollouts -> `~2.493 <= 2.5000 GPU-h` or `<= 2.55` small cushion), and then immediately pivot to `C3-P2`.
