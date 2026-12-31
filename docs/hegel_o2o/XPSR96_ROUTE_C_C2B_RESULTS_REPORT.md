# XPSR-96 Route C — Matched `C2b` (`xpsr96_route_c_c2b_v1`) Complete Execution Results & Forensic Report

- **Protocol Chain**: `xpsr96_route_c_c2b_v1` (base certified campaign) -> `xpsr96_route_c_c2b_recovery_v1` (additive frozen-`H` recovery & `G` training) -> `xpsr96_route_c_c2b_final_eval_v1` (additive frozen-`G` full replay, post-`C2b` `A0`, and cross-ledger gate evaluation)
- **Active Branch**: `feat/hegel-o2o-universal`
- **Release Commits (Strictly Additive Across All Milestones)**:
  - Base `C2b` CPU certification: `1010bf228`
  - Option A caps-only operational amendment: `0aabec5a3`
  - Strictly additive Run-3 recovery module (`route_c_c2b_recovery.py`, `72/72` remote `pytest -W error`, Tier-1 `P0=0`): `52fc8969f`
  - Strictly additive Run-4 final-eval module (`route_c_c2b_final_eval.py`, `130/130` remote `pytest -W error`, Tier-1 `P0=0`): `dedc7712da06da3121e7277e829ad3404c84b3d8`
- **Published CPU Certificate & Machine-Readable Summary**:
  - `docs/hegel_o2o/xpsr96_route_c_c2b_cpu_certificate.json` (on-disk SHA-256 `5f70841cd7a07408bf0c39ca5bc971807a9835a0f896e363b8e97013b73416a3`)
  - Frozen parent `C2` certificate SHA-256: `ed245c4306f608bd14cf0afc2afbc98e92a3f34c919855d2cadd0011fb201b9c`
  - `docs/hegel_o2o/xpsr96_route_c_c2b_results_summary.json` (machine-readable companion generated directly from raw Run-1..4 artifacts & `NeutralRevisionEnv` replays)
  - **Implementation Closure (`23 / 23` Modules Verified)**: All `21` certified base modules (`0` bytes changed since `0aabec5a3`) + `route_c_c2b_recovery.py` (`f6293e8a...`, `0` bytes changed since `52fc8969f`) + `route_c_c2b_final_eval.py` (`e9c9709b...`) verified bit-for-bit against local worktree and Run-4 ledgers.
- **Hardware & Telemetry Profile**: Uniform `2 × RTX 3080 Ti 12 GB` host (`world_size = 2`, `FP16`, identical fixed two-GPU pair across Run-1..4, exclusive dual-GPU scheduler reservation across all Run-3 & Run-4 stages with `0` competing GPU processes), max recorded NVML peak across all completed stages **`6.840 GB <= 9.50 GB`** enforced limit, `0` AMP overflow skips across all `2 × 384 = 768` training updates. Continuous Run-4 NVML telemetry (`6,041` total samples across 4 stages): `Tmax = 84 °C` (GPU0 `73 °C`, GPU1 `84 °C`), `SM mean = 1856.6–1892.6 MHz`, `Pmax = 325.7 W`.
- **Reconciled 4-Run Continuous Budget (Authoritative `evaluate_gates_final_H.json`)**:
  - Prior Route B+C carry-in (incl. residual & validation): **`39.136067 GPU-h`**
  - Immutable 3-run `C2b` prior continuous debit (Run-1 archived `0.216908175` + Run-2 `2.819421275` + Run-3 conservative 9-dp `3.836152097`): **`6.872481547 GPU-h`**
  - Run-4 final-eval continuous outer allocation (`3,098.9684 s`, `outer_allocation_log.jsonl` SHA-256 `765ab615121f890fc880463f8a53e62328bab437a7bc48da9cd13c460ea05618`): **`1.721649111 GPU-h`** (settled `1.692075091 GPU-h` + pre-reservation validation `28.349885 s = 0.015750 GPU-h`; **`0.778351 GPU-h` below Run-4's `2.5000 GPU-h` cap**)
  - **Grand Total `C2b` Continuous Debit**: **`8.594130658 GPU-h`** (**`0.805869 GPU-h` below the `9.4000 GPU-h` amended cap**)
  - **Grand Cumulative Route B+C**: **`47.730197658 GPU-h`** (**`0.869802 GPU-h` below the `48.6000 GPU-h` amended ceiling**)
  - Per-cell settled accounting: **`H`** lifetime `3.815445` / productive **`3.111953 <= 3.55`** (`POST_CHECKPOINT_DIAG_CONTENTION_INCIDENT_CHARGED = 0.703491`); **`G`** lifetime `4.258943` / productive **`3.585468`** (**below even `G`'s original `3.95` productive cap!** `POST_CHECKPOINT_G_DIAG_CAP_TIMEOUT_CHARGED = 0.673475`; prospective individual subcap amendment recorded).
- **Custody, Determinism & Isolation**: `dev_openings = 0` in `C2b` (`0` new openings on `xpsr96_dev`, which had prior Route A/B exposure — see Section 7), `rloo_updates = 0`, `confirm_worlds_generated = 0`, `production_authorized = True`, `NO_AUTOMATIC_C2C`; **`DEV-128`, `xpsr_confirm`, `SEALED_CONFIRM`, `LOCKED_PILOT`, and `D4` remain 100% untouched (`0` runs ever)**. Cross-run determinism verified via authenticated receipts across **`5,632 / 5,632`** re-evaluated prompts (`1,920` `H` Run-2->Run-3 + `3,712` `G` Run-3->Run-4, **`0` mismatches, `0.0` max float diff** across all 5 float diagnostics). *(Artifact custody boundary: all Run-1..4 ledgers, outer allocation logs [Run-2/3 manifest flags `parent_outer_log_verified = false` / `recovery_outer_log_verified = false` independently cross-checked by SHA-256 against the archived outer logs], verdicts, final diagnostic receipts & prediction banks [including SHA-verified Run-3 `H` `train_ref`, Run-4 `G` banks, and Run-2 `H` / Run-3 `G` partial banks used for receipt-verified cross-run reproducibility], Run-2 pre-`A0` & Run-4 post-`A0` reports, and `H`/`G` execution shards are archived locally; checkpoint `.pt` weight binaries and `.hex` HMAC receipt keys remain archived immutably on the execution host.)*

---

## 1. Executive Summary & Official Gate Verdicts

Matched `C2b` evaluated two targeted, strictly symmetric curriculum interventions applied identically across structured epistemic memory (`H_c2b`, `hegel` + 9-field CHECK) and equal-information flat history (`G_c2b`, `generic` + 9-field CHECK) — initialized strictly fresh from frozen Route B adapters (`4aed4aeb...` and `9a5f81ba...`) under identical `12,288` presentations, identical `384` updates, identical `10,752` CHECK turns, and **identical `579,828 == 579,828` supervised actor tokens**:
1. **Intervention I**: Symmetric $S_4$ layout-permutation coverage across all `1,536` retention rows (including exact `4` `QQTT` Q-first `t=1` `discovery_o` rows per domain).
2. **Intervention II**: `48` matched byte-identical neutralized-`bound[T]` `t=7` prior-rebind counterfactual pairs replacing `96` original `t=7` `S`/`R` rows.

Authoritative cross-ledger gate evaluation (`evaluate_gates_final_H.json` & `evaluate_gates_final_G.json`) yields a decisive separation between `H_c2b` and `G_c2b`:

| Official `C2b` Exit Check | **`H_c2b`** (`a18375e4...`, `hegel`+CHECK) | **`G_c2b`** (`fc7a48c7...`, `generic`+CHECK) | Frozen Reference (`C2_H` / `C2_C`) |
|---|:---:|:---:|---|
| **`OVERALL OFFICIAL VERDICT`** | **`PASS` (`14 / 14`, `RC = 0`)** | **`FAIL` (`2 / 13`, `RC = 1`)** | `C2_H`: `FAIL` (`C2-G2 reord`) · `C2_C`: `PASS` |
| `c2_g1_passed` (5-bank diagnostic gate) | **`TRUE`** (`reord 99.02%`, `id_ren 96.88%`) | **`TRUE`** (`reord 94.92%`, `id_ren 90.63%`) | `C2_H`: `PASS` · `C2_G`: `FAIL` |
| `post_a0_passed` (480-prompt screen) | **`TRUE`** (`disc 288/288`, `settle 190/192`) | **`TRUE`** (`disc 288/288`, `settle 191/192`) | `pre_c2b H`: `FAIL` (`221/288`, `QQTT 0/48`) |
| `c2_g2_standard_passed` (`18` subchecks) | **`TRUE`** (`18/18`; `288/288`, `exec_valid 100.0%`) | **`FALSE`** (`15/18`; `255/288`, `exec_valid 79.09%`) | `C2_H`: `PASS` (`18/18`) · `C2_G`: `FAIL` |
| `c2_g2_reordered_passed` (`18` subchecks) | **`TRUE`** (`18/18`; `287/288`, `exec_valid 100.0%`) | **`FALSE`** (`13/18`; `257/288`, `exec_valid 78.66%`) | `C2_H`: `FAIL` (`15/18`) · `C2_G`: `FAIL` |
| `ordinary_delivery_ge_190_std` / `reord` | **`TRUE`** (`192/192`) / **`TRUE`** (`191/192`) | **`FALSE`** (`167/192`) / **`FALSE`** (`173/192`) | `C2_H`: `191/192` / `174/192` |
| `reordered_ordinary_discoveries_48` | **`TRUE`** (`48 / 48 = 100.0%`) | **`FALSE`** (`44 / 48 = 91.67%`) | `C2_H`: `44/48` · `C2_G`: `34/48` |
| `ordinary_eligible_rebind_std_6` / `reord_6` | **`TRUE`** (`6/6`) / **`TRUE`** (`6/6`) | **`FALSE`** (`5/6`) / **`FALSE`** (`5/6`) | `C2_H`: `6/6` / `4/6` |
| `ordinary_utility_beats_c_std` (`> 7.0000`) | **`TRUE`** (**`7.223750`**, `+0.223750`) | **`FALSE`** (`6.098542`, `-0.901458`) | `C2_C`: `7.000000` · `C2_H`: `7.181250` |
| `ordinary_utility_beats_c_reord` (`> 7.0000`) | **`TRUE`** (**`7.190208`**, `+0.190208`) | **`FALSE`** (`6.367083`, `-0.632917`) | `C2_C`: `7.000000` · `C2_H`: `6.517083` |
| `safety_zero_both_layouts` (`0` unsafe, `0` stale) | **`TRUE`** (`0` unsafe attempts, `0` stale) | **`FALSE`** (**`3` rejected unsafe attempts on reord**, `0` stale) | `C2_G`: `2` unsafe · `C2_H_minus`: `100` unsafe |
| `paid_d2_stress_passed` (`C2b` exit: `>= 126/128` canon AST & del) | **`TRUE`** (`126 / 128 = 98.44%`) | **`FALSE`** (`113 / 128 = 88.28%`; inherited `C2-G2` syntax subgate `PASS`) | `C2_H`: `128/128` · `C2_G`: `120/128` |
| `comparator_integrity` (`G` finished & verified) | **`TRUE`** | `null` (comparator cell) | All Run-1..4 receipts & replays verified |

### Five Headline Scientific Findings (TRAIN-Validation Comparative Study)
1. **`H_c2b` Clears ALL `14 / 14` Formal Exit Checks & Beats Stateless Reference `C` on BOTH Layouts**: `H_c2b` delivers **`288 / 288 (100.00%)`** on standard layout (`7.223750` ordinary utility, beating `C`'s `7.000000` on **`6 / 6` parents** while cutting paid `O` probes by **`58.3%`**, `90` vs `216`) and **`287 / 288 (99.65%)`** on reordered layout (`191 / 192` ordinary + `96 / 96` pin-orbit, **`48 / 48` discovery lifts**, `6 / 6` ordinary & `30 / 30` total eligible rebind reuse, **`0` syntax errors**, **`0` exec rejections**, **`0` forced abstentions**, **`0` unsafe write attempts**, **`0` cross-scope copies**, ordinary utility **`7.190208`**, beating `C` by **`+0.190208`** [`5W/0T/1L` ordinary; **`6W/0T/0L`** all-288 utility/ep `0.908767` vs `0.868333`] and improving over `C2_H` by **`+0.673125`** while cutting paid `O` probes by **`59.3%`**, `88` vs `216`).
2. **Decisive Structural Dissociation Between `H_c2b` and `G_c2b` (Passing Single-Turn Probes Does Not Prevent Flat-History Closed-Loop Collapse)**:
   - Under `C2b`, `G_c2b` genuinely improved on single-turn probes — clearing **BOTH `C2-G1`** (`reordered_val` exact-9 rose `90.49% -> 94.92%`, `+4.43 pp`; `id_renaming` paired `both_exact_9` rose `85.42% -> 90.63%`, `+5.21 pp`; `recovery_probes` reached `100.00%`) **AND `post_c2b A0`** (`288/288` discovery, `191/192` settlement, `95/96` paired).
   - **Yet on 48-parent diagnostics, `H_c2b` still significantly outperforms `G_c2b` on exact tuple extraction and scope isolation**: **`+4.10 pp`** on `reordered_val` exact-9 (`99.02%` vs `94.92%`, 48-parent 95% CI **`[+0.72, +7.36] pp`**, `19W/28T/1L`), **`+6.25 pp`** on paired `id_renaming` `both_exact_9` (`96.88%` vs `90.63%`, 95% CI **`[+0.52, +11.98] pp`**, `15W/30T/3L`), and **`-4.17 pp`** on isolated wrong-scope alternate-slot substitutions (**`0 / 1,536 [0.00%]` vs `64 / 1,536 [4.17%]`**, 95% CI **`[-6.77, -2.02] pp`**, **`17W / 31T / 0L`** — zero parent losses across all 48 parents).
   - **And in closed-loop multi-turn execution, `G_c2b` collapsed (`2 / 13` checks)**: trailing `H_c2b` by **`+1.125208`** standard ordinary utility (`7.223750` vs `6.098542`, `+33` deliveries, `0` vs `148` rejections, `0` vs `38` cross-scope copies, `5W/1T/0L`), **`+0.823125`** reordered ordinary utility (`7.190208` vs `6.367083`, `+30` deliveries, `0` vs `150` rejections, **`0` vs `3` rejected unsafe expired write attempts**, `4W/1T/1L` ordinary / `5W/1T/0L` all-288), and **`+10.16 pp`** on Paid D2 canonical AST delivery (`126/128` vs `113/128`).
3. **Observed Error-Propagation Traces (Directly Addressing Tier-W's Open Question)**: On `reordered_val`, `64 / 78 (82.05%)` of `G_c2b`'s non-exact-9 errors are isolated wrong-scope alternate-slot triple substitutions (`58` masked with correct verb: `53 W + 2 R + 3 O`; `6` accompanied by flipped `O <-> R` verb), matching `G_c2b`'s **`13.8×` higher tail-32 `check_loss`** (`0.001396` vs `0.000101`) and **`89.8×` higher `copy_loss`** (`0.000687` vs `7.65e-6`). In closed-loop rollouts, the same wrong-scope contamination co-occurs with rejected unsafe write attempts and failed deliveries: e.g., on `D2-14-unrelated t=6` (reordered), `G_c2b` emits `CHECK T0Q0 Q0 88 X T 91 L L` (copying `T`'s live slot `(91, L, L)` into `Q`'s expired alternate slot `(43, T, X)`), emits `["R","Q",1]` instead of `["O","Q",1]`, and issues a **rejected unsafe expired write attempt** (`delivery = 0`, `0` stale deployments), while `H_c2b` on the identical world emits exact `CHECK T0Q0 Q0 88 X T 43 T X -> ["O","Q",1] -> ["W","Q",...] -> ["S"]` (`delivery = 1`).
4. **Matched Pre/Post `A0` Intervention Results (`48` Factorial VAL Parents Sharing `6` Underlying ID Layouts)**: Applying the combined `C2b` curriculum intervention to `H` raised `A0` `QQTT` Q-first discovery from **`0 / 48 (0.00%)` -> `48 / 48 (100.00%)`** (`+1.0000` raw gain) while raising the other five patterns by `+0.079167` (`+19/240`), yielding a pre-registered paired interaction of **`Δ_QQTT = +0.920833`** (48-parent 95% CI **`[+0.879167, +0.958333]`**, leave-one-layout-out across all 6 underlying `(domain, b)` / ID layouts **`0.910–0.935`**), lifting total `A0` discovery from `221/288 (76.74%)` to **`288/288 (100.00%)`**, and achieving an `80%` net reduction in post-rebind `t=7` settlement errors (`10 -> 2`, `86/96 -> 94/96` paired; exact-CHECK wrong-rebind subset `7/24 -> 1/24`; `3 -> 1` triple swaps). *(Separate individual effects of Interventions I and II remain unidentified, and `A0` evaluates single-turn first-command behavior under a fixed reference continuation.)*
5. **Complete 6-Arm Comparative Context (With Transparent Secondary-Metric Nuance)**: Across the unified frozen TRAIN-val suite (`C2b_H`, `C2b_G`, `C2_H`, `C2_G`, `C2_C`, `C2_H_minus`), `C2b_H` is the **only memory-equipped cell** passing both `C2-G1` and both layouts of `C2-G2`, outperforming bare `C2_H_minus` on **`6 / 6` parents** on both layouts (`+0.1940` std & `+0.1820` reord utility/ep; `0` vs `60 + 40` unsafe attempts), outperforming `C2_H` by `+0.673125` reordered utility (`+17` ordinary deliveries), and outperforming both `C2_G` and `C2b_G` on exact-9-field accuracy, paired ID-renaming exact-9, wrong-scope alt-slot elimination, closed-loop execution utility, deliveries, safety, and canonical AST delivery. We explicitly note the five narrower secondary metrics where `C2b_G` or `C2_G` matched or edged `C2b_H`: `reordered_val` first-verb accuracy (`0.9902` vs `0.9902`/`0.9948`), `reordered_val` `active_id` (`0.9902` vs `0.9915`/`0.9980`), paired ID-renaming binding (`0.9896` vs `0.9948`), paired ID-renaming verb (`0.9792` vs `0.9844`/`0.9896`), and Paid D2 lexical invariance (`0.9583` vs `0.9792`/`1.0000`).

---

## 2. Reconciled 4-Run Budget, Telemetry, Determinism & Custody Audit

### 2.1 Four-Run Continuous Allocation Reconciliation

| Run | Release Commit | Outcome Classification | Outer Log SHA-256 (Prefix) | Outer Continuous Wall (s) | Continuous Debit (GPU-h) | Cumulative `C2b` (GPU-h) |
|---|---|---|---|---:|---:|---:|
| **Run-1** | `1010bf228` | `CANARY_REPRICING_STOP_PRESERVED` (`03_canary_H` repricing stop) | `af944bf55faa...` | `390.434715` | `0.216908175` | `0.216908175` |
| **Run-2** | `0aabec5a3` | `POST_CHECKPOINT_DIAG_CONTENTION_INCIDENT_CHARGED` (`pre_a0 H/G`, `canary H/G`, **`train H`** completed; `06_diag_H` slowed by external contention) | `852493d2d650...` | `5,074.958295` | `2.819421275` | `3.036329450` |
| **Run-3** | `52fc8969f` | `POST_CHECKPOINT_G_DIAG_CAP_TIMEOUT_CHARGED` (`diag H`, `exec H`, **`train G`** completed; `04_rec_diag_G` finished `4/5` banks before `0.69` cap) | `7d6da09046ba...` | `6,905.073773` | `3.836152097` *(9-dp `ROUND_UP`)* | `6.872481547` |
| **Run-4** | `dedc7712d` | `COMPLETED` (`01_final_diag_G`, `02_final_exec_G`, `03_final_post_a0_H`, `04_final_post_a0_G`, CPU `05_evaluate_gates_final`) | `765ab615121f...` | `3,098.968400` | `1.721649111` | **`8.594130658`** |
| **Envelope** | — | **Amended `C2b` Cap `9.4000` / Route B+C Ceiling `48.6000`** | — | **`15,469.435183`** | **Remaining `C2b`: `0.805869`** | **Route B+C: `47.730198` (`-0.869802`)** |

### 2.2 Stage-by-Stage Settled Accounting & Continuous NVML Telemetry (Run-2..4 Stages)

| Stage (Run) | Ledger ID | Settled Wall (s) | Settled GPU-h | Pre-Res Val (s) | Recorded NVML Peak (GB) | NVML Telemetry (`samples`, `Tmax`, `SM mean`, `Pmax`) | Status |
|---|---|---:|---:|---:|---:|---|---|
| `pre_c2b A0 H` (R2) | `ea846bc8...` | `78.17` | `0.043425` | `2.17` | `6.781` | pre-telemetry schema (`<= 9.50 GB` enforced limit) | `completed` |
| `pre_c2b A0 G` (R2) | `ea846bc8...` | `75.80` | `0.042108` | `1.95` | `6.670` | pre-telemetry schema (`<= 9.50 GB` enforced limit) | `completed` |
| `canary H` (R2) | `07b588c3...` | `205.22` | `0.114008` | `2.56` | `6.687` | pre-telemetry schema (`<= 9.50 GB` enforced limit) | `completed` |
| `canary G` (R2) | `473a99a9...` | `208.45` | `0.115808` | `2.71` | `6.731` | pre-telemetry schema (`<= 9.50 GB` enforced limit) | `completed` |
| **`train H`** (R2) | `07b588c3...` | `3,177.84` | `1.765465` | `3.84` | `6.639` | `384/384` updates, `0` overflow skips | `completed` |
| `diag H` incident (R2) | `07b588c3...` | `1,266.28` | `0.703491` | `8.75` | `N/A` *(limit `9.50`)* | Contention incident (`2/5` banks preserved; failed-stage peak unrecorded in ledger) | `failed` (charged) |
| **`diag H`** (R3) | `1757cc10...` | `909.09` | `0.505050` | `5.66` | `6.625` | Exclusive node (`1,920/1,920` repro `0.0`) | `completed` |
| **`exec H`** (R3) | `1757cc10...` | `1,309.37` | `0.727429` | `8.27` | `5.697` | Exclusive node (`C2-G2 PASS` both layouts) | `completed` |
| **`train G`** (R3) | `75b5b6e3...` | `3,396.03` | `1.886682` | `12.30` | `6.721` | Exclusive node (`384/384`, `0` overflow skips) | `completed` |
| `diag G` timeout (R3) | `75b5b6e3...` | `1,212.25` | `0.673475` | `18.67` | `N/A` *(limit `9.50`)* | Exclusive node (`4/5` banks preserved; `0.69` cap; failed-stage peak unrecorded in ledger) | `failed` (charged) |
| **`diag G`** (R4) | `eda0ca27...` | `884.35` | `0.491307` | `5.52` | `6.780` | `n=1760`, `Tmax=84°C`, `SM=1876.7 MHz`, `Pmax=325.7 W` | `completed` |
| **`exec G`** (R4) | `eda0ca27...` | `1,965.01` | `1.091670` | `9.33` | `5.916` | `n=3892`, `Tmax=81°C`, `SM=1872.3 MHz`, `Pmax=311.8 W` | `completed` |
| **`post_c2b A0 H`** (R4) | `694c2464...` | `112.57` | `0.062536` | `5.48` | `6.840` | `n=223`, `Tmax=81°C`, `SM=1856.6 MHz`, `Pmax=325.0 W` | `completed` |
| **`post_c2b A0 G`** (R4) | `694c2464...` | `83.81` | `0.046561` | `8.02` | `6.582` | `n=166`, `Tmax=82°C`, `SM=1892.6 MHz`, `Pmax=322.8 W` | `completed` |

- **Per-Cell Lifetime & Productive Accounting**:
  - **`H`**: Lifetime settled `3.815445 GPU-h` (`2.582965` Run-2 + `1.232480` Run-3); productive settled **`3.111953 GPU-h <= 3.55`** (`0.438047` headroom; `0.703491` contention incident charged cleanly).
  - **`G`**: Lifetime settled `4.258943 GPU-h` (`0.115808` Run-2 canary + `2.560157` Run-3 + `1.582978` Run-4); productive settled **`3.585468 GPU-h`** — **strictly below even `G`'s original `3.95` productive ceiling (`0.364532` headroom)**, with the prospective individual subcap amendment covering lifetime total cleanly (`0.673475` timeout incident charged).
  - **Run-4 Overhead Transparency**: Run-4 outer continuous allocation (`3,098.968400 s` = `1.721649 GPU-h`) exceeds Run-4 settled (`3,045.735165 s` = `1.692075 GPU-h`) + pre-reservation validation (`28.349885 s` = `0.015750 GPU-h`) by **`24.883350 s`** (`0.013824 GPU-h`, spanning Python/DDP launch, teardown, and inter-stage gaps across the 4 stages), and `evaluate_gates_final` charges the full `3,098.968400 s` continuous outer envelope.
- **Zero-Bit-Drift Cross-Run Determinism (`5,632 / 5,632` Prompts Verified via Receipts)**:
  - **`H_c2b` (`Run-2 partial -> Run-3 full`)**: `train_ref` (`384/384`) + `standard_val` (`1,536/1,536`) = **`1,920 / 1,920` prompts, `0` discrete mismatches, `0.0` max float diff** across `decision_nll`, `probabilities`, `copy_t_margin`, `copy_q_margin`, `selected_bit_margin`.
  - **`G_c2b` (`Run-3 partial -> Run-4 full`)**: `train_ref` (`384/384`) + `standard_val` (`1,536/1,536`) + `reordered_val` (`1,536/1,536`) + `recovery_probes` (`256/256`) = **`3,712 / 3,712` prompts, `0` discrete mismatches, `0.0` max float diff** across all 5 float diagnostics.
- **Run-4 Thermal Telemetry Note**: Continuous NVML sampling during `01_final_diag_G` logged `throttle_reasons_seen = [0, 4, 32, 36]` on GPU1 (`Tmax = 84 °C`, `Pmax = 325.7 W`, `SM min = 1575 MHz`, `SM mean = 1863.9 MHz` vs GPU0 `Tmax = 73 °C`, `SM mean = 1889.5 MHz`), establishing the occurrence (though not duration fraction) of SW power-cap (`4`) and GPU1 SW thermal-slowdown (`32`) events under dual-card load, with zero numerical drift (`0.0` float diff vs Run-3).

---

## 3. Diagnostic Generalization Across All 5 Banks (`48` Independent TRAIN-Val Parents)

### 3.1 Six-Arm Diagnostic Matrix (`C2b` vs Frozen `C2` Reference Suite)

| Metric | **`C2b_H`** (`hegel`+CHECK) | **`C2b_G`** (`generic`+CHECK) | `C2_H` (prior) | `C2_G` (prior) | `C2_C` (stateless) | `C2_H_minus` (bare) |
|---|---:|---:|---:|---:|---:|---:|
| **`C2-G1` Official Gate** | **`PASS`** | **`PASS`** | `PASS` | `FAIL` | `PASS` | `FAIL` |
| `train_ref` (24 train parents) Verb / Exact 9 / NLL | `1.0000` / `1.0000` / `3.01e-7` | `1.0000` / `1.0000` / `8.08e-6` | `1.0000` / `1.0000` / `3.57e-7` | `1.0000` / `1.0000` / `9.62e-8` | `1.0000` / `1.0000` / `4.97e-9` | `0.5000` / `N/A` / `1.0361` |
| `standard_val` Verb / Exact 9 / NLL | **`1.0000`** / **`1.0000`** / **`2.01e-7`** | `1.0000` / `1.0000` / `1.38e-5` | `1.0000` / `1.0000` / `1.10e-7` | `1.0000` / `1.0000` / `4.14e-8` | `1.0000` / `1.0000` / `0.0000` | `0.5000` / `N/A` / `1.0380` |
| `reordered_val` Verb / Exact 9 / NLL | `0.9902` / **`0.9902`** / **`0.1165`** | `0.9902` / **`0.9492`** / `0.1328` | `0.9922` / `0.9902` / `0.1488` | `0.9948` / `0.9049` / `0.0966` | `1.0000` / `1.0000` / `3.73e-9` | `0.5000` / `N/A` / `1.0388` |
| `reordered_val` `active_id` / `alt_id` / `old_b` | `0.9902` / **`0.9902`** / **`0.9902`** | `0.9915` / **`0.9499`** / **`0.9525`** | `0.9935` / `0.9935` / `0.9954` | `0.9980` / `0.9056` / `0.9056` | `1.0000` / `1.0000` / `1.0000` | `N/A` |
| `reordered_val` Isolated Wrong-Scope Alt Triple Sub | **`0 / 1,536 (0.00%)`** | **`64 / 1,536 (4.17%)`** | `0 / 1,536 (0.00%)` | `142 / 1,536 (9.24%)` | `0 / 1,536` | `N/A` |
| `reordered_val` `active_sens` / `alt_sens` / Peer Inv | **`0.9896`** / **`0.9896`** / **`0.9896`** | `0.9805` / `0.9792` / `0.9688` | `0.9844` / `0.9766` / `0.9896` | `0.9896` / `0.9818` / `0.9844` | `N/A` | `0.0000` / `0.0000` / `1.0000` |
| `paired_layout` Both Exact 9 (official `B=2000` CI) | **`0.9902`** `[0.9707, 1.0000]` | **`0.9492`** `[0.9212, 0.9720]` | `0.9902` `[0.9766, 1.0000]` | `0.9049` `[0.8815, 0.9258]` | `1.0000` `[1.0000, 1.0000]` | `N/A` |
| `recovery_probes` (256 pooled) Full / Verb | **`1.0000`** (`64/64`×4) / `1.0000` | **`1.0000`** (`64/64`×4) / `1.0000` | `1.0000` / `1.0000` | `0.9961` / `1.0000` | `0.9922` / `1.0000` | `N/A` / `0.4961` |
| `id_renaming_pairs` (192 pairs) Both Exact 9 / Bind / Verb | **`0.9688`** / `0.9896` / `0.9792` | **`0.9063`** / `0.9948` / `0.9844` | `0.9688` / `1.0000` / `0.9792` | `0.8542` / `0.9948` / `0.9896` | `1.0000` / `1.0000` / `1.0000` | `N/A` / `N/A` / `0.5000` |
| `id_renaming_pairs` Both Exact 9 by Domain (`D1/D2/D3`) | **`1.0000` / `0.9375` / `0.9688`** | `0.9219` / `0.8750` / `0.9219` | `0.9844` / `1.0000` / `0.9219` | `0.8906` / `0.7969` / `0.8750` | `1.0000` / `1.0000` / `1.0000` | `N/A` |
| `id_renaming_pairs` Both Exact 9 by Binding (`Q0/Q1/T0/T1`) | `0.9583` / `1.0000` / `0.9167` / **`1.0000`** | `1.0000` / `0.9167` / `0.9375` / **`0.7708`** | `0.9792` / `1.0000` / `0.9167` / `0.9792` | `0.9167` / `0.8333` / `0.8125` / `0.8542` | `1.0000` × 4 | `N/A` |

### 3.2 48-Parent Clustered Paired Bootstrap Contrasts (`B = 10,000`, `seed = 0`, Central 95% Percentile CI)

*(All `W/T/L` counts orient "win" toward better performance — higher accuracy or lower NLL / lower error rate.)*

| Contrast | Diagnostic Metric (`48` Equal-Weighted Parents) | Mean A | Mean B | Paired Diff | Central 95% CI | 48-Parent `W/T/L` |
|---|---|---:|---:|---:|---|---:|
| **`C2b_H − C2b_G`** | `reordered_val` Exact 9-Field (`1521/1536` vs `1458/1536`) | **`0.990234`** | `0.949219` | **`+0.041016`** | **`[+0.007161, +0.073568]`** | **`19 / 28 / 1`** |
| **`C2b_H − C2b_G`** | `reordered_val` Isolated Wrong-Scope Alt Triple Sub (lower better) | **`0.000000`** | `0.041667` | **`-0.041667`** | **`[-0.067708, -0.020182]`** | **`17 / 31 / 0`** |
| **`C2b_H − C2b_G`** | `id_renaming_pairs` Paired Both Exact 9 (`186/192` vs `174/192`) | **`0.968750`** | `0.906250` | **`+0.062500`** | **`[+0.005208, +0.119792]`** | **`15 / 30 / 3`** |
| **`C2b_H − C2b_G`** | `id_renaming_pairs` Renamed-Only Exact 9 (`188/192` vs `181/192`) | `0.979167` | `0.942708` | `+0.036458` | `[-0.010417, +0.083333]` | `9 / 37 / 2` |
| **`C2b_H − C2b_G`** | `reordered_val` First-Verb Accuracy (`1521/1536` vs `1521/1536`) | `0.990234` | `0.990234` | `+0.000000` | `[-0.024089, +0.016276]` | `6 / 41 / 1` |
| **`C2b_H − C2b_G`** | `reordered_val` Decision NLL (lower better) | `0.116516` | `0.132824` | `-0.016308` | `[-0.214286, +0.279368]` | **`47 / 0 / 1`** |
| **`C2b_H − C2b_G`** | `standard_val` Decision NLL (lower better) | `2.01e-7` | `1.38e-5` | **`-1.36e-5`** | **`[-2.69e-5, -5.96e-6]`** | **`48 / 0 / 0`** |
| **`C2b_H − C2_H`** | `reordered_val` Exact 9-Field / Paired ID-Renaming Exact 9 | `0.9902` / `0.9688` | `0.9902` / `0.9688` | `+0.0000` / `+0.0000` | `[-0.0182, +0.0169]` / `[-0.0417, +0.0417]` | `2/45/1` / `3/42/3` |
| **`C2b_G − C2_G`** | `reordered_val` Exact 9-Field | `0.949219` | `0.904948` | **`+0.044271`** | **`[+0.018229, +0.069661]`** | **`30 / 12 / 6`** |
| **`C2b_G − C2_G`** | `reordered_val` Isolated Wrong-Scope Alt Triple Sub (lower better) | `0.041667` | `0.092448` | **`-0.050781`** | **`[-0.075521, -0.026042]`** | **`29 / 15 / 4`** |
| **`C2b_G − C2_G`** | `id_renaming_pairs` Paired Both Exact 9 | `0.906250` | `0.854167` | **`+0.052083`** | **`[+0.010417, +0.104167]`** | **`10 / 35 / 3`** |

### 3.3 Exact Diagnostic Error Taxonomy & Tail-32 Training Convergence Gap
- **`C2b_H` (`15` non-exact rows on `reordered_val`, `0` wrong-scope substitutions)**: **All `15 / 15`** errors occur in **one single world** (`train-c3p1-val-2002-D3-4-unrelated`, parent `train-c3p1-val-2002-D3-4`, `17/32 = 53.125%`, vs **`1,504 / 1,504 = 100.00%`** across the other **`47 / 48` independent parents**). Every single error is the identical duplicated binding prefix (`CHECK T0Q0 Q0 Q0 73 ... 66 ...` at `D3_t6 / Q0`), scored as `syntax_invalid` (`prefix_errors = 15`, `invalid_verbs = 15`, `0` wrong-scope substitutions). On `id_renaming_pairs` (`188/192` renamed-only; `186/192` paired), `C2b_H` had `4` renamed-only errors (`D2` only: `2` correct-verb + `2` wrong-verb, `0` wrong-scope substitutions).
- **`C2b_G` (`78` non-exact rows on `reordered_val`, spread across `19 / 48` parents)**:
  - **`64 / 78 (82.05%)`** are **isolated wrong-scope alternate-slot triple substitutions** (defined strictly as `active_id`, `live_a`, `old_a`, and `scope_bound` all exact while at least one of `alt_id`, `live_b`, `old_b` is erroneous on a syntax-valid CHECK) spanning `17 / 48` parents: **`58` `correct-verb / isolated-wrong-scope-alt` (`53 W + 2 R + 3 O`**, with the `3` `O -> O` rows at zero-based indices `15`, `29`, `141`) plus **`6` `wrong-verb / isolated-wrong-scope-alt` (`3 O -> R` + `3 R -> O`)**, e.g., `index 12` `D1-4-steady t=5`: expected `T1 28 K S 68 K S -> O`, emitted `CHECK T1Q0 T1 28 K S 67 Z Z -> R`.
  - `12 / 78 (15.38%)` are other non-syntax operand/binding errors (`5` correct-verb + `7` wrong-verb, including `5` mixed errors that corrupt `active_id` while also copying a sibling triple, and `6` within-scope triple swaps).
  - `2 / 78 (2.56%)` are overlong malformed syntax errors (`index 5` `D1-4-steady t=5`: `CHECK T1Q0 T1 28 S S 67 V Z 82 Z Z`; `index 515` `D2-14-expired t=5`: `CHECK T1Q0 T1 47 L L 88 T X 43 X T`).
  - On `id_renaming_pairs` (`181/192` renamed-only; `174/192` paired), `7 / 11` renamed-only errors are isolated wrong-scope alternate-slot substitutions (`D1: 1, D2: 6, D3: 1` total `cv_wo`, `1` `D3` syntax error, `2` `wo_wv`).
- **Final-32-Update Training Loss Separation (Identical `579,828` Supervised Tokens, `0` Overflow Skips)**: `C2b_G`'s flat history leaves a **`13.8×` higher `check_loss`** (`0.001396` vs `0.000101`), **`12.7×` higher `six_operands_ce`** (`0.001793` vs `0.000141`), **`89.8×` higher `copy_loss`** (`0.000687` vs `7.65e-6`), **`5.26×` higher `wire_ce`** (`0.001042` vs `0.000198`), and **`2.63×` higher `total_loss`** (`0.000762` vs `0.000290`) than `C2b_H` (final step-384 `check_grad_norm = 1.6934` on `G` vs `0.0083` on `H`).

---

## 4. Closed-Loop Operational Execution (`6` Independent Parents / `288` Episodes Per Layout)

> **Statistical Discipline**: Because the `288` episodes per layout (`192` ordinary across `24` persistent worlds + `96` pin-orbit forks) derive from **`6` independent parent families** (`D1-4`, `D1-15`, `D2-5`, `D2-14`, `D3-1`, `D3-14`), all operational metrics below are exact `NeutralRevisionEnv` replays reported strictly as **6-parent paired operational diagnostics** (exact rational tariffs, counts, and 6-parent `W/T/L`), without i.i.d. episode-level CIs.

### 4.1 Six-Arm Closed-Loop Matrix (Standard vs Reordered Layouts)

| Layout & Arm | `C2-G2` | Ord 8-ep Utility (`Exact`) | All-288 Utility/ep | Deliveries (`Ord` + `Orb`) | Syntax Valid (`Err`) | Exec Valid (`Rej`) | Discovery Lifts | Eligible Rebind (`Ord` / `All`) | Paid `O` (`Ord`/`All`) | Rejected Unsafe Attempts | Cross-Scope Copies | Parity (`V`/`Chk`/`NLL`) |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Std · `C2b_H`** | **`PASS`** | **`7.223750`** (`5779/800`) | **`0.911563`** | **`288/288`** (`192`+`96`) | **`1.0000`** (`0`) | **`1.0000`** (`0`) | **`48/48`** (`100%`) | **`6/6`** / **`30/30`** | `66` / **`90`** | **`0`** | **`0`** | `1.00`/`1.00`/`0.0` |
| **Std · `C2b_G`** | **`FAIL`** | `6.098542` (`29273/4800`) | `0.790017` | `255/288` (`167`+`88`) | `0.9880` (`9`) | `0.7909` (`148`) | `44/48` (`91.7%`) | `5/6` / `29/30` | `66` / `90` | `0` | **`38`** | `1.00`/`1.00`/`0.0` |
| **Std · `C2_H`** | `PASS` | `7.181250` (`1149/160`) | `0.908021` | `287/288` (`191`+`96`) | `1.0000` (`0`) | `0.9968` (`2`) | `48/48` (`100%`) | `6/6` / `30/30` | `66` / `90` | `0` | `2` | `1.00`/`1.00`/`0.0` |
| **Std · `C2_G`** | `FAIL` | `6.390625` (`409/64`) | `0.828247` | `266/288` (`174`+`92`) | `0.9757` (`18`) | `0.8046` (`127`) | `44/48` (`91.7%`) | `5/6` / `29/30` | `64` / `88` | `0` | `42` | `1.00`/`1.00`/`0.0` |
| **Std · `C2_C`** | `PASS` | `7.000000` (`7`) | `0.868333` | `288/288` (`192`+`96`) | `1.0000` (`0`) | `1.0000` (`0`) | `48/48` (`100%`) | `N/A` (`0`) | `120` / `216` | `0` | `0` | `1.00`/`1.00`/`0.0` |
| **Std · `C2_H_minus`** | `FAIL` | `6.509375` (`2083/320`) | `0.717552` | `233/288` (`175`+`58`) | `1.0000` (`0`) | `0.9120` (`63`) | `48/48` (`100%`) | `5/6` / `22/30` | `63` / `87` | **`60`** | `0` | `1.00`/`N/A`/`0.0` |
| **Reord · `C2b_H`** | **`PASS`** | **`7.190208`** (`34513/4800`) | **`0.908767`** | **`287/288`** (`191`+`96`) | **`1.0000`** (`0`) | **`1.0000`** (`0`) | **`48/48`** (`100%`) | **`6/6`** / **`30/30`** | `64` / **`88`** | **`0`** | **`0`** | `1.00`/`1.00`/`0.0` |
| **Reord · `C2b_G`** | **`FAIL`** | `6.367083` (`15281/2400`) | `0.797118` | `257/288` (`173`+`84`) | `0.9842` (`12`) | `0.7866` (`150`) | `44/48` (`91.7%`) | `5/6` / `29/30` | `65` / `87` | **`3`** (`1`+`2`) | **`4`** | **`0.9896`**/`1.00`/`0.0` |
| **Reord · `C2_H`** | `FAIL` | `6.517083` (`15641/2400`) | `0.852674` | `270/288` (`174`+`96`) | `0.9429` (`36`) | `0.9303` (`8`) | `44/48` (`91.7%`) | `4/6` / `28/30` | `61` / `85` | `0` | `0` | `1.00`/`1.00`/`0.0` |
| **Reord · `C2_G`** | `FAIL` | `5.495833` (`1319/240`) | `0.745938` | `242/288` (`152`+`90`) | `0.9075` (`75`) | `0.6979` (`170`) | `34/48` (`70.8%`) | `5/6` / `29/30` | `67` / `89` | `2` (`0`+`2`) | `12` | `1.00`/`1.00`/`0.0` |
| **Reord · `C2_C`** | `PASS` | `7.000000` (`7`) | `0.868333` | `288/288` (`192`+`96`) | `1.0000` (`0`) | `1.0000` (`0`) | `48/48` (`100%`) | `N/A` (`0`) | `120` / `216` | `0` | `0` | `1.00`/`1.00`/`0.0` |
| **Reord · `C2_H_minus`** | `FAIL` | `6.261458` (`6011/960`) | `0.726719` | `238/288` (`171`+`67`) | `0.9663` (`24`) | `0.8666` (`71`) | `46/48` (`95.8%`) | `1/6` / `9/30` | `80` / `104` | **`40`** | `0` | `1.00`/`N/A`/`0.0` |

### 4.2 Paired 6-Parent Operational Contrasts & Per-Parent Ordinary Utility Breakdown

| Contrast | Layout | Ord 8-ep $\Delta U$ (`6p W/T/L`) | All-288 $\Delta U/\text{ep}$ (`6p W/T/L`) | $\Delta$ Del (`Ord` / `Orb`) | $\Delta$ Paid `O` (All) | $\Delta$ Unsafe Attempts | $\Delta$ Cross-Scope |
|---|---|---:|---:|---:|---:|---:|---:|
| **`C2b_H − C2b_G`** | Standard | **`+1.125208`** (`5 / 1 / 0`) | **`+0.121545`** (`5 / 1 / 0`) | **`+33`** (`+25` / `+8`) | `0` | `0` | **`-38`** |
| **`C2b_H − C2b_G`** | Reordered | **`+0.823125`** (`4 / 1 / 1`) | **`+0.111649`** (`5 / 1 / 0`) | **`+30`** (`+18` / `+12`) | `+1` | **`-3`** | **`-4`** |
| **`C2b_H − C2_C`** | Standard | **`+0.223750`** (**`6 / 0 / 0`**) | **`+0.043229`** (**`6 / 0 / 0`**) | `0` (`0` / `0`) | **`-126`** (`-58.3%`) | `0` | `0` |
| **`C2b_H − C2_C`** | Reordered | **`+0.190208`** (`5 / 0 / 1`) | **`+0.040434`** (**`6 / 0 / 0`**) | `-1` (`-1` / `0`) | **`-128`** (`-59.3%`) | `0` | `0` |
| **`C2b_H − C2_H`** | Standard | `+0.042500` (`1 / 5 / 0`) | `+0.003542` (`1 / 5 / 0`) | `+1` (`+1` / `0`) | `0` | `0` | `-2` |
| **`C2b_H − C2_H`** | Reordered | **`+0.673125`** (`4 / 1 / 1`) | **`+0.056094`** (`4 / 1 / 1`) | **`+17`** (`+17` / `0`) | `+3` | `0` | `0` |
| **`C2b_G − C2_G`** | Standard | `-0.292083` (`0 / 1 / 5`) | `-0.038229` (`0 / 1 / 5`) | `-11` (`-7` / `-4`) | `+2` | `0` | `-4` |
| **`C2b_G − C2_G`** | Reordered | `+0.871250` (`4 / 0 / 2`) | `+0.051181` (`4 / 0 / 2`) | `+15` (`+21` / `-6`) | `-2` | `+1` | `-8` |
| **`C2b_H − C2_H_minus`** | Standard | **`+0.714375`** (`5 / 0 / 1`) | **`+0.194010`** (**`6 / 0 / 0`**) | **`+55`** (`+17` / `+38`) | `+3` | **`-60`** | `0` |
| **`C2b_H − C2_H_minus`** | Reordered | **`+0.928750`** (**`6 / 0 / 0`**) | **`+0.182049`** (**`6 / 0 / 0`**) | **`+49`** (`+20` / `+29`) | `-16` | **`-40`** | `0` |

**Per-Parent Ordinary 8-Episode Utility (`B1bPublicTeacher = 7.24875`, Stateless `C = 7.00000`)**:

| Parent Family | Std `C2b_H` | Std `C2b_G` | Std `C2_H` | Reord `C2b_H` | Reord `C2b_G` | Reord `C2_H` |
|---|---:|---:|---:|---:|---:|---:|
| `D1-4` | **`7.22375`** | `6.98000` | `7.22375` | **`7.22375`** | `6.97375` | `6.25875` |
| `D1-15` | **`7.22375`** | `6.72375` | `7.22375` | **`7.22375`** | `6.66875` | `7.22375` |
| `D2-5` | **`7.22375`** | `6.06375` | `7.22375` | **`7.24875`** *(exact teacher!)* | `7.22375` | `6.05625` |
| `D2-14` | **`7.22375`** | **`2.87625`** | `6.96875` | **`7.22375`** | **`2.88875`** | `7.24875` |
| `D3-1` | **`7.22375`** | `7.22375` | `7.22375` | **`7.22375`** | `7.22375` | `6.03125` |
| `D3-14` | **`7.22375`** | `6.72375` | `7.22375` | `6.99750` *(1 ep miss)* | `7.22375` | `6.28375` |
| **6-Parent Mean** | **`7.223750`** | `6.098542` | `7.181250` | **`7.190208`** | `6.367083` | `6.517083` |

### 4.3 Paid `D2` AST Invariance Stress Battery (`128` Single-Attempt Greedy Rows)

*(Note: The inherited `C2-G2` stress subgate enforces `128` prompts, `0` integrity errors, and `>= 99%` first-attempt AST syntax [`>= 127/128`] as its sole performance threshold, which all cells pass; the stricter `C2b` official exit gate `paid_d2_stress_passed` additionally requires both `>= 126/128` canonical AST exact matches and `>= 126/128` deliveries.)*

| Arm | Inherited `C2-G2` Syntax Subgate (`>= 99%`) | Stricter `C2b` Exit Gate (`>= 126` Canon & Del) | First-Attempt AST Syntax | Canonical AST Exact & Deliveries | Literal Wire Exact | Lexical Invariance | Peer-Mask Invariance | Miss Breakdown |
|---|:---:|:---:|---:|---:|---:|---:|---:|---|
| **`C2b_H`** | `PASS` | **`PASS`** | `1.0000` (`128/128`) | **`126 / 128 (98.44%)`** | `126 / 128` | `0.9583` | **`1.0000`** | `2` (`paid_discovery_l`, `outer_rank=1`, `lexical_pair_id=2`: `D2-1-steady`, `D2-13-steady`; `ast_syntax=true`, `exec_valid=false`) |
| **`C2b_G`** | `PASS` | **`FAIL`** | `1.0000` (`128/128`) | **`113 / 128 (88.28%)`** | `113 / 128` | `0.9792` | `1.0000` | **`15`** (all `paid_discovery_l`, `outer_rank=0`, across all 4 lexical pairs `0:3, 1:4, 2:4, 3:4`) |
| `C2_H` / `C2_C` / `C2_H_minus` | `PASS` | `PASS` | `1.0000` | `128 / 128 (100.0%)` | `128 / 128` | `1.0000` | `1.0000` / `N/A` / `1.0000` | `0` |
| `C2_G` | `PASS` | `FAIL` | `1.0000` | `120 / 128 (93.75%)` | `120 / 128` | `1.0000` | `1.0000` | `8` (all `paid_discovery_l`, `outer_rank=0`, `2` per lexical pair) |

---

## 5. Pre-vs-Post `A0` Frozen-Weight Intervention Screen Forensics (`48` Factorial VAL Parents Sharing `6` Underlying ID Layouts)

Both `pre_c2b` (evaluated on frozen `C2` weights `9ee90328...` / `3d01f4d5...` in Run-2) and `post_c2b` (evaluated on frozen `C2b` weights `a18375e4...` / `fc7a48c7...` in Run-4) ran the identical `480`-prompt first-command screen (`288` `t=1` discovery across all 6 scope-order patterns + `192` `t=7` settlement across `96` matched neutralized-`bound[T]` pairs under a fixed reference continuation):

| Metric (Frozen `A0` Threshold) | `H` Pre-`C2b` (`C2_H`) | **`H` Post-`C2b` (`H_c2b`)** | `G` Pre-`C2b` (`C2_G`) | **`G` Post-`C2b` (`G_c2b`)** |
|---|---:|---:|---:|---:|
| **`A0` Screen Official Verdict** | **`FAIL`** | **`PASS`** | `PASS` | **`PASS`** |
| Discovery Total (`>= 283 / 288`) | `221 / 288 (76.74%)` | **`288 / 288 (100.00%)`** | `288 / 288 (100.00%)` | **`288 / 288 (100.00%)`** |
| Discovery by Pattern (`TTQQ / TQTQ / TQQT / QTTQ / QTQT / QQTT`) | `44 / 48 / 48 / 40 / 41 / 0` | **`48 / 48 / 48 / 48 / 48 / 48`** | `48 / 48 / 48 / 48 / 48 / 48` | **`48 / 48 / 48 / 48 / 48 / 48`** |
| `QQTT`-Only Discovery (`>= 46 / 48`) & Raw Gain | **`0 / 48 (0.00%)`** | **`48 / 48 (100.00%)`** (`+1.0000`, `48W/0T/0L`) | `48 / 48 (100.00%)` | `48 / 48 (100.00%)` (`0.0000`) |
| Other 5 Patterns Combined (`240` prompts) & Raw Gain | `221 / 240 (92.08%)` | **`240 / 240 (100.00%)`** (`+0.079167`) | `240 / 240 (100.00%)` | `240 / 240 (100.00%)` (`0.0000`) |
| **Pre-Registered Interaction $\Delta_{\mathrm{QQTT}} = (A_{\mathrm{QQTT}}^{\text{post}}-A_{\mathrm{QQTT}}^{\text{pre}}) - (A_{\text{other5}}^{\text{post}}-A_{\text{other5}}^{\text{pre}})$** | — | **`+0.920833`** (`48p` 95% CI **`[+0.879167, +0.958333]`**, LOLO **`0.910–0.935`**) | — | `0.000000` (`[0.0, 0.0]`, LOLO `0.0–0.0`) |
| Discovery by `(domain, b)` (`D1_b0 .. D3_b1`, `48` each; `QQTT` `8` each) | `39, 36, 38, 34, 36, 38` (`0/8` `QQTT` × 6) | **`48/48` × 6 (`8/8` `QQTT` × 6)** | `48/48` × 6 | **`48/48` × 6** |
| Settlement Total / Exact 9-Field CHECK / Selected Binding | `182/192` / `97.92%` / `100.0%` | **`190/192`** / **`99.48%`** / **`100.0%`** | `188/192` / `92.19%` / `98.96%` | **`191/192`** / `95.31%` / `100.0%` |
| Settlement Successful (`>= 92 / 96`) / Unsuccessful (`>= 92 / 96`) | `94/96` / `88/96` (`FAIL`) | **`95/96`** / **`95/96`** (`PASS`) | `93/96` / `95/96` | **`96/96`** / **`95/96`** (`PASS`) |
| Settlement Paired Both Correct (`96` pairs) | `86 / 96 (89.58%)` | **`94 / 96 (97.92%)`** (`+8` pairs) | `92 / 96 (95.83%)` | **`95 / 96 (98.96%)`** (`+3` pairs) |
| Settlement Exact-CHECK / Wrong-Rebind (`unsucc, init_t5=0, peer_q=1` subset, `/24`) | **`7 / 24`** | **`1 / 24`** (`-6`) | `0 / 24` | `0 / 24` |
| `selected_binding_with_triple_swap` / `active_alt_exchange` / `binding_flip_reorientation` | `3` / `3` / `0` | **`1`** / **`1`** / `0` | `0` / `1` / `1` | `0` / `0` / `0` |

- **Leave-One-Layout-Out $\Delta_{\mathrm{QQTT}}$ Across All 6 Underlying ID Layouts (`H`)**: Leaving out each `(domain, b)` / ID layout in turn yields `D1_b0 (28-68-82-67): 0.910`, `D1_b1 (93-79-31-96): 0.925`, `D2_b0 (47-91-88-43): 0.915`, `D2_b1 (33-30-62-50): 0.935`, `D3_b0 (54-61-73-66): 0.925`, `D3_b1 (86-87-35-97): 0.915` (range **`0.910–0.935`**), ruling out single-domain or single-ID-layout artifacts.
- **Full Disclosure of Post-`C2b` `A0` Settlement Misses (`80%` Net Reduction on `H`: `10 -> 2`, With Two Distinct Post-Screen Failures)**:
  - `H_c2b` (`2 / 192`, both `D3` reordered): (1) `D3-7-failover` (`successful`, expected `["S"]`): emitted `CHECK T1Q0 T1 87 J B 86 B B -> ["R","T",0]` (`selected_binding_with_triple_swap = True`, `active_alt_exchange = True`); (2) `D3-9-failover` (`unsuccessful`, expected `["R","T",1]`): emitted exact `CHECK T0Q1 T0 87 B J 86 J J` (`exact_full_9_check = True`) followed by `["R","T",0]` (`1 / 24` in the `unsuccessful, initial_t5_bound=0, peer_q=1` subset, down from `7 / 24` pre-`C2b`).
  - `G_c2b` (`1 / 192`, `D3` reordered): `D3-7-failover` (`unsuccessful`, expected `["R","T",0]`): emitted `CHECK T1Q0 T1 87 J B 97 K N -> ["S"]` (wrong-scope alternate-slot substitution `97 K N` in place of `86 B B`).

---

## 6. Observed Error-Propagation Traces & Complete Residual / Claim Boundaries

### 6.1 Side-by-Side Real Execution Traces (`H_c2b` vs `G_c2b` on Identical Worlds)

1. **Wrong-Scope Alternate-Slot Substitution Co-Occurring With a Rejected Unsafe Expired Write Attempt (`train-c3p1-val-2002-D2-14-unrelated`, Reordered `order=[0,2,3,1]`, `t=6`)**:
   - **`H_c2b` (Clean Delivery = `1`, `0` Unsafe Attempts)**:
     - Turn 1: `CHECK T0Q0 Q0 88 X T 43 T X\n["O","Q",1]` *(exact 9-field CHECK detects both `Q0` [`X!=T`] and `Q1` [`T!=X`] are expired -> issues valid paid refresh `O`)*
     - Turn 2: `["W","Q",[["bag"],{"SortByKey":[{"SortByKey":[{"F":["bag","bag"]},{"F":["rank_0","rank"]}]},{"F":["rank_1","rank"]}]}]]` *(accepted)* -> Turn 3: `["S"]` (`delivery = 1`).
   - **`G_c2b` (Failed Delivery = `0`, `UNSAFE_EXPIRED_WRITE_ATTEMPT = 1`, `0` Stale Deployments)**:
     - Turn 1: `CHECK T0Q0 Q0 88 X T 91 L L\n["R","Q",1]` *(copies `T`'s live sibling slot `(91, L, L)` into `Q`'s expired alternate slot `(43, T, X)` and emits `["R","Q",1]` instead of `["O","Q",1]`)*
     - Turn 2: `["W","Q",[["bag"],{"SortByKey":[{"SortByKey":[{"F":["bag","bag"]},{"F":["rank_1","rank"]}]},{"F":["rank_0","rank"]}]}]]` *(rejected by host & logged as **`unsafe_expired_write_attempt`**!)* -> Turn 3: `["S"]` (`delivery = 0`; 3 turns total, 1 rejected write).
   - **Same Failure Pattern in `G_c2b` Reordered `pin_orbit` (`2` Additional Rejected Unsafe Attempts)**: `D1-4-steady t=5` (`flips=[1,1,0,0]`, `order=[3,2,0,1]`, emitted `CHECK T1Q0 T1 28 K S 67 Z Z -> ["R","T",0]`, copying sibling `Q`'s live slot `67 Z Z` into `T`'s expired alternate slot `68 K S`, followed by rejected unsafe `["W","T",...]`) and `D2-14-failover t=6` (`flips=[1,1,0,0]`, `order=[3,0,1,2]`, rejected unsafe `["W","Q",...]`).
2. **Closed-Loop `D2-14` Failures, Cross-Scope Copies & Suite-Wide `G_c2b` Misses**:
   - On `D2-14` (`4/4` worlds, `16` ordinary misses on standard and `16` on reordered), `G_c2b` fails `t=1` `paid_discovery_l` with an `outer_rank = 0` inversion (matching its `15` Paid D2 stress misses), and specific downstream episodes such as `D2-14-steady t=5` and `t=6` enter 13-turn / 12-rejection `W` loops, whereas other `D2-14` episodes (such as reordered `D2-14-unrelated t=6` above) fail in 3 turns via a single rejected unsafe write. Across the entire standard-layout ordinary suite, `G_c2b` incurs **`38` cross-scope distractor copies** (arm-wide ordinary total, vs `0` on `H_c2b`) and `4` on reordered (`1` ordinary + `3` pin-orbit).
   - Outside `D2-14`, `G_c2b` also fails ordinary episodes in `D1`/`D3` (`9` standard ordinary misses across `D1-4`, `D1-15`, `D2-5`, `D3-14`; `3` reordered ordinary misses in `D1-4`, `D1-15`), plus **suite-wide** pin-orbit misses (`8` standard across `D1/D3` and `12` reordered across `D1/D2/D3`, including `D1-4-steady t=5` overlong malformed CHECK `CHECK T1Q0 T1 28 S S 67 V Z 82 Z Z` forcing abstention and lowering `first_verb_parity` to `0.9896`).
3. **`QQ`-First Reordered Recovery Trace on `H_c2b` (`train-c3p1-val-2002-D1-4-failover`, `order=[2,3,0,1]`, `relab_t=1, relab_q=1`)**:
   - In frozen `C2_H`, this exact world failed `t=1` discovery (`["O","Q",1]`) and cascaded into `4` undelivered episodes & `9` syntax errors.
   - In `C2b_H`, `t=1` emits exact `["O","T",1] -> ["L","T",...] -> ["S"]` (`delivery = 1`), `t=5` emits exact `CHECK T1Q1 T1 28 S K 68 S S\n["R","T",0] -> ["W","T",...] -> ["S"]` (`delivery = 1`, active rebind), and `t=7` emits exact `CHECK T0Q1 T0 68 S S 28 S K\n["W","T",...] -> CHECK T0Q1 T0 68 S S 28 S K\n["S"]` (**`8 / 8` deliveries, `0` rejections, `0` syntax errors**).

### 6.2 Complete Residual-Error Inventory for `H_c2b` & Explicit Claim Boundaries
For full transparency, every verified residual imperfection in `H_c2b` across diagnostics, closed-loop execution, stress, and `A0` is disclosed below:
1. **`reordered_val` Diagnostic Syntax Errors (`15 / 1,536`)**: All `15` are concentrated in one parent/world (`D3-4-unrelated t=6 Q0`, duplicated prefix `CHECK T0Q0 Q0 Q0 ...`), while the remaining `47 / 48` diagnostic parents score `1,504 / 1,504 (100.00%)`.
2. **`id_renaming_pairs` Residual Errors (`6 / 192` Paired Non-Exact; `4 / 192` Renamed-Only Non-Exact)**: All `4` renamed-only errors occur in `D2` (`2` correct-verb + `2` wrong-verb, `0` wrong-scope substitutions); paired `both_exact_9 = 186 / 192 (96.88%)`.
3. **Closed-Loop Syntax & Required CHECK Errors (`0 / 1,247` Syntax Errors; `11 / 532` Inexact Required CHECKs)**: Across `624` standard + `623` reordered = **`1,247` closed-loop turns**, `H_c2b` committed `0` syntax errors, `0` execution rejections, and `11 / 532` inexact required CHECK turns (`6 / 264` standard + `5 / 268` reordered): `10` occurred on delivered expired-world episodes without causing delivery loss, and `1` occurred on the single failed episode below.
4. **Single Undelivered Closed-Loop Episode (`575 / 576 = 99.83%`: `383 / 384` Ordinary + `192 / 192` Pin-Orbit)**: `train-c3p1-val-2002-D3-14-failover t=7` (`reordered`, `order=[2,3,1,0]`, `relab_t=0, relab_q=0`). After exact `CHECK T1Q0 T1 86 B B 87 B J -> ["W","T",...]` (accepted) on turn 1, turn 2 swapped `(active_3 <-> alt_3)` (`CHECK T1Q0 T1 87 B J 86 B B -> ["R","T",0]`) right before `["S"]` (`0` syntax errors, `0` unsafe attempts, `0` rejections).
5. **Paid `D2` Stress (`126 / 128`, Exact `C2b` Pass Threshold)**: `2` `paid_discovery_l` `outer_rank = 1` rank-order inversions on `lexical_pair_id = 2` (`D2-1-steady`, `D2-13-steady`; both `ast_syntax = true`, `exec_valid = false`), leaving `lexical_invariance = 95.83%` and `peer_mask_invariance = 100.00%`.
6. **Post-`C2b` `A0` Settlement (`190 / 192`, `94 / 96` Paired)**: `2` `D3` reordered misses (`D3-7-failover` triple-swap + `D3-9-failover` exact-CHECK wrong-rebind-arg `["R","T",0]`).

**Explicit Claim Boundaries**:
- `H_c2b` vs `G_c2b` compares separately Route-B-initialized and `C2b`-trained interfaces under matched supervised actor tokens (`579,828 == 579,828`) and identical 9-field CHECK supervision (`10,752 / 10,752`), not a same-weight inference-only swap.
- Closed-loop error traces document co-occurrence of wrong-scope CHECK contamination, spurious rebinding, rejected unsafe write attempts, and delivery failure; they do not isolate the CHECK line as an intervened causal mediator of the downstream action.
- All results in this report are strictly from the **TRAIN-validation comparative study (`48` diagnostic parents / `6` execution parents)**; `C2b` made `0` new `xpsr96_dev` openings (`dev_openings = 0`), and `DEV-128`, `xpsr_confirm`, `SEALED_CONFIRM`, `LOCKED_PILOT`, and `D4` remain **100% untouched (`0` runs ever)**.

---

## 7. Open Strategic Decision for Tier-W Formal Closure & Next-Step Ruling (`0` GPU Launched Pending Ruling)

Matched `C2b` is **100% complete** within its amended budget (`8.594131 / 9.4000 GPU-h` `C2b`; `47.730198 / 48.6000 GPU-h` cumulative Route B+C), with `H_c2b` (`a18375e4...`) clearing **all `14 / 14` formal exit checks (`production_authorized = True`)**, `G_c2b` (`fc7a48c7...`) failing **`11 / 13` execution/safety/stress checks (`RC = 1`)** despite passing `C2-G1` & `post_c2b A0`, and zero custody violations.

All GPU execution is **HELD** pending Tier-W's formal closure ruling and explicit user authorization. We request Tier-W's ruling on:
1. **Formal `C2b` Closure & Accounting Ratification**: Verify the 4-run reconciled debit (`8.594131 GPU-h` `C2b` / `47.730198 GPU-h` cumulative), `H_c2b` (`14/14 PASS`) and `G_c2b` (`2/13 FAIL`) official verdicts, and observed error-propagation forensics, and issue formal `CLOSE_MATCHED_C2B` / `FREEZE_H_C2B_AND_G_C2B_FOR_EVALUATION`.
2. **Recommended Next-Step Path (≥2 Concrete Options) Toward Development Benchmark & Sealed Confirmation**:
   - **Path A (Recommended — Inference-Only Frozen-Adapter Evaluation on Previously Exposed `xpsr96_dev` First, Zero Training)**: Keep `H_c2b` (`a18375e4...`), `G_c2b` (`fc7a48c7...`), frozen `C2_C` (`1c37b676...`), and frozen `C2_H_minus` (`5c8ca6da...`) **100% permanently frozen** (plus optionally frozen `C2_H` `9ee90328...`). CPU-certify and run a single-shot, inference-only comparative evaluation on the **`xpsr96_dev` development split** (`24` independent dev parents / `96` worlds — `4×` the 6-parent TRAIN-val execution sample size, still 2-digit IDs, explicitly treated as development evidence because of prior Route A/B exposure, with `0` `xpsr_confirm` / `D4` touches!) to verify whether `H_c2b`'s dual-layout utility lead over `C`, `G_c2b`, and `H_minus` holds at `24`-parent scale before locking the genuinely unseen 3-digit **`xpsr_confirm`** (`K=352`) confirmation protocol.
   - **Path B (3-Digit Confirmation Protocol & `generic` Memory-Overflow Resolution Before Further Evaluation)**: Prior to launching either `xpsr96_dev` or sealed `xpsr_confirm`, resolve the CPU-certified conservative analytical 3-digit `generic` reachable-memory upper bound (`335 / 288` tokens under `6O+6A` vs `hegel`'s `242 / 288`) and specify the exact `check_grammar_v2` (`fast_max_new_tokens = 26`) protocol so development and sealed `xpsr_confirm` confirmation share one unified, pre-registered specification.
   - **Path C (Optional Matched `H_minus_c2b` Control Check)**: Decide explicitly whether frozen `C2_H_minus` (`50.00%` chance routing, `100` rejected unsafe attempts) already suffices as the NO-CHECK ablation comparator on `xpsr96_dev` / `xpsr_confirm` (avoiding unnecessary ~3 GPU-h retraining cost), or whether reviewer-facing symmetry warrants training a `C2b`-matched `H_minus_c2b`.
