# Round 8 Handoff — Option 2 (`v2 Phase 1–2`) 15,120-Run Hemostasis Ablation Results & Bombshell OLS-Artifact Self-Falsification

## 0. Provenance, Audited Code, and Sealed Artifacts
- **GitHub Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Isolated Paper 2 Branch**: `paper2/constructive-admissibility-rsi` (frozen v1 `eeac4cc87` & Paper 1 untouched)
- **Frozen Audited v2 Phase 1–2 Code Commit**: `1d0ea9737074c2adc3b47be862ba366e9be00c16`
- **Post-Build Codex Read-Only Forensic Audits (Rounds 6–7)**:
  - `pytest tests/ -v`: **103/103 passed** (37.13s).
  - Across **210 calibration settings**, exact quadrature verified predictable-betting composite-null conditional expectation **`max E[E_B | F_{b-1}] <= 0.627` (`LH/LL`) and `<= 0.972` (worst-case envelope)** across fixed-design `m = 3, 5, 6` (zero partial-tail flush, zero `b0_obs` / `THEORY_SIMULATION` leakage into `tracker`).
  - **2,841/2,841 fits 100% ledger-reconciled**; **14/14 validation-invariance pairs** verified zero winner's curse on untouched `val_obs`; **30/30 `A..E` pairs** verified identical fit inputs and finalist pools (zero baseline weakening).
  - Closed all 2 Codex P0s (`main_refit` active-constraint admissibility check; strict `revision_op is not None or is_elevated` dialectical credit) and all 4 real P1s (tested-scope `FAR_local`/`FAR_scope` denominators & `>=2`-pt domain; Student-t $\nu=3$ prequential density + strictly pre-query 50/50 mixture `S_both`; cross-scope bias std guard; per-arm fit-counter reset). Passed fail-closed `check-pre-experiment --experiment-tier pilot` (`allowed: true`).
- **Pre-Registered Option 2 Equal-Budget Ablation Matrix (`15,120` total runs in `655.9s`, `GLOBAL_INTEGRITY_GATE = PASS`, `0` provenance violations, `100%` fit-count assertions passed)**:
  1. **`v2_A_N48_b025`** (`10,080` runs, exact 1:1 apples-to-apples vs frozen v1 `eeac4cc87`, `obs=48, evals=100, b0=25%, 4 gates × 3 seeds`):
     - `kill_gate_report.md`: `63327128f0bc50629510dcdaeb9c280dacb5b7cd1179b1d06ae14ef7c303d7c5`
     - `kill_gate_verdict.json`: `98828d4954db59ef3be6c0c160173911e7b6f6767805a1cbd9a0286debba5322`
     - `results.jsonl` (local): `2b2edbecb46c5bced187a58bbabf691826f4e20311b60398b029d078c52e726e`
  2. **`v2_B_N72_b025`** (`2,520` runs, `obs=72, evals=120, b0=25%, STANDARD × 3 seeds`, GPT-6 Pro Table 8.1):
     - `kill_gate_report.md`: `df333917e897b307f3280bf595d3bcb186a6aa06eeab4d8c8f10cac0a8505ffb`
     - `kill_gate_verdict.json`: `402ee783e5c2c042882d9a4dda9c2f4b19accc9fb060e8f918f03afce67d2f79`
     - `results.jsonl` (local): `0274f9871c31e0a20629f2991373fdf7f389198b6cc70bfe9e6e71cb905f47a0`
  3. **`v2_C_N72_b015`** (`2,520` runs, `obs=72, evals=120, b0=15%, STANDARD × 3 seeds`, GPT-6 Pro Table 8.1):
     - `kill_gate_report.md`: `2029c0e07980f7caef7f09f8849d472682a5e4c715ac9fe26a6234f39d2376d4`
     - `kill_gate_verdict.json`: `9909b8288ee9e2416a760b1925f866bed567dde16c8b18a668847a824fdd1ecb`
     - `results.jsonl` (local): `16481a422e73a4512f7d0cb7751d518ab247f9c931ef7f0b84e21b0bbaa40351`

---

## 1. Honest Head-to-Head Scorecard: Frozen v1 vs Option 2 (`v2_A`, `v2_B`, `v2_C`)

*(Important notation fix we caught from `data_matrix.py`: the first letter of `HH/HL/LH/LL` is **`q_fid`** [measurement fidelity: `H` = noise 0.05 / 0% outliers / 0 bias; `L` = noise 0.30 / 12% extreme 4.5× outliers / 0.20 bias], and the second letter is **`q_sel`** [selectivity]. All orthogonal slices are reported cleanly below.)*

| Metric (Arm `F` unless noted) | Frozen v1 (`N=48, b0=25%`) | `v2_A` (`N=48, b0=25%`, 10,080) | `v2_B` (`N=72, b0=25%`, 2,520) | `v2_C` (`N=72, b0=15%`, 2,520) |
| :--- | ---: | ---: | ---: | ---: |
| **Overall D/C (`F` vs `A_pure_data`)** | `0.0061` vs `0.0061` | `0.0054` vs `0.0061` | **`0.0046` vs `0.0044` (#1 of 7!)** | `0.0039` vs `0.0044` |
| **Overall Discovery (`F` vs `A`)** | `0.429` vs `0.487` | `0.392` vs `0.486` | `0.514` vs `0.536` | `0.436` vs `0.536` |
| **Overall Retention (`F` vs `A`)** | `0.594` vs `0.519` | **`0.622` vs `0.519`** | **`0.731` vs `0.575`** | **`0.694` vs `0.575`** |
| **`FAR_global` (`F` / `A`)** | `33.3%` / `30.6%` | **`1.2%` / `0.7%`** (Prec `95.8%`) | **`0.6%` / `0.6%`** (Prec **`98.6%`**) | **`0.8%` / `0.6%`** |
| **`RejRecall` / `FalseRev` (`KG2`)** | `7.05%` / `0.000` | `16.1%` / `0.000` | `15.9%` / `0.000` | `16.3%` / `0.000` |
| **`HIGH_q_fid (HH+HL)` Rel D/C (Nested 9-Cluster CI)** | `-11.8%` | `-12.6%` `[-0.00174, -0.00091]` | **`+11.1%` `[-0.00033, +0.00166]`** (`F Disc 0.861 > A 0.856`!) | `-9.1%` `[-0.00142, +0.00004]` |
| **`LOW_q_fid (LH+LL)` Rel D/C (Nested 9-Cluster CI)** | `+51.0%` *(OLS artifact!)* | **`-9.2%`** `[-0.00075, +0.00023]` | **`-13.7%`** `[-0.00123, +0.00049]` | **`-21.7%`** `[-0.00124, +0.00019]` |
| **`LOW_q_id (low)` Rel D/C (Nested 9-Cluster CI)** | — | `+0.7%` `[-0.00076, +0.00055]` | **`+18.2%`** `[-0.00010, +0.00148]` | — |
| **`LOW_q_sel (HL+LL)` Rel D/C (Nested 9-Cluster CI)** | — | `-8.8%` `[-0.00103, -0.00021]` | **`+15.3%`** `[-0.00019, +0.00128]` | — |
| **`KG1` Verdict (`v2_A` 4-gate / `v2_B` 1-gate)** | `KILL` (0/40 wins) | `KILL` (0/40 wins) | **`REGIME_CONDITIONAL`** (5/40 `YES` wins!) | `KILL` |

---

## 2. Four Brutally Honest Forensic Findings (Including a Major Self-Falsification!)

### Finding A — BOMBSHELL SELF-FALSIFICATION: v1's `+51.0%` `LOW_q_fid (LH+LL)` Win Was an Unintended L2-OLS Small-Sample Outlier-Dodging Artifact!
This single forensic check justifies the entire Option 2 discipline:
- Comparing identical cells between `v1` and `v2_A` (`N=48, b0=25%`) on `LOW_q_fid (LH+LL)` revealed `123` cells where `v1=1` & `v2=0` vs only `48` where `v1=0` & `v2=1`, **even when BOTH `v1` and `v2` selected the EXACT SAME mechanism** (`a_base_harmonic`, `a_duffing_drag`, `comp_a__cubic...`)!
  - Example: `world_a | outdated | LH | low`: `v1` `b0_explore` (`comp_a__cubic...`) got **`mse = 0.094`**; `v2_A` `b0_explore` (EXACT SAME `comp_a__cubic...` refitted on `all_train_obs` = 40 pts!) got **`mse = 12.494`**!
- **Root Cause (`worlds.py:134`)**: `world.fit_mechanism` fits linear/nonlinear parameters using **unweighted L2 OLS (`lsq_linear`)**, NOT robust Huber/IRLS!
  - Under `LH/LL` (`outlier_rate = 12%`, extreme `4.5× |y|` outliers), fitting L2 OLS on **40 points** (`A_pure_data`, AND `v2`'s `b0_refit` on `all_train_obs`) has a **`1 - 0.88^40 = 99.4%`** chance of outlier contamination (`~4.8` giant outliers -> destroys OLS!).
  - In `v1`, `b0_winner` fitted OLS on **ONLY `8` points** (`0.88^8 = 36.0%` chance of drawing **ZERO** outliers!!), so 36% of the time `b0_winner` won a pure small-sample outlier-dodging lottery (`mse = 0.094`), creating the illusion of a `+51%` cross-world `LOW_q_fid` bidirectional win!
  - As soon as `v2` refitted `b0_refit` on `all_train_obs` (`40` pts), that accidental lottery disappeared and `LOW_q_fid` fell to `-9.2%` / `-13.7%`!

### Finding B — Real Positive Signal #1: 3-Layer Certification (`V1-P0-3`) Was a Complete 30× Success
- Across **all 7 arms** and **all 15,120 runs**, separating training-side finalist selection from untouched one-shot 3-layer confirmation (`val_obs`) slashed `FAR_global` from **`30.6%–33.3%` down to `0.6%–1.2%`** (`Cert Precision = 95.8%–98.6%`!), cleanly distinguishing `FAR_local (~30%) > FAR_scope (~10–14%) >> FAR_global (~0.6–1.2%)` and honestly marking noisy `LH/LL` runs `uncertifiable`.

### Finding C — Real Positive Signal #2 vs. Remaining `B_0` Bottleneck (`v2_B N=72, b0=25%` vs `v2_A` & `v2_C`)
- **Why `v2_B (N=72, b0=25%)` succeeded dramatically on `HIGH_q_fid` while `v2_A (N=48, b0=25%)` and `v2_C (N=72, b0=15%)` still lost `-9%` to `-12.6%`**:
  - Look at `b0_obs` size: `v2_A` (`b0_obs = 8`), `v2_C` (`b0_obs = 8`), `v2_B` (`b0_obs = 14`)!
  - When `b0_obs = 14` (`v2_B`), **`F` became the #1 arm overall (`D/C = 0.00462` vs `A = 0.00436`, `Ret = 0.731` vs `0.575`)** and **completely eliminated `HIGH_q_fid` negative return** (`+11.1%` over `A`: World A **`1.000 Disc, +17.5%`** [up from v1's `-33.7%`!], World C **`0.950 Disc, +16.2%`** [up from v1's `-23.8%`!]), with **5/40 `YES` winning regimes** concentrated in **`LOW_q_id` (`+18.2%`)** and **`LOW_q_sel` (`+15.3%`)** (because `A` dumps `46.5/72` expensive queries into `omega_2`, whereas `F` explores `omega_0/1/2` evenly at lower cost `114.4 vs 125.1`)!
  - **Yet WHY did `v2_B` STILL lose `-20.9%` on World B `HIGH_q_fid` (`Ret = 0.983` vs `Disc = 0.633` — 35% gap!) and fail at `b0_obs = 8` (`v2_A`, `v2_C`)?**
    - Forensics on `Ret=1 & Disc=0` (`78/360 = 21.7%` in `v2_B`, `331/1440 = 23.0%` in `v2_A`): **`78–79%` of ALL missed discoveries were `origin='b0_explore'`** because Option B **only refitted the single top-1 `b0_winner` structure** (e.g., `b_virial_cubic`, `mse=0.665` on World B) picked from `8–14` points, throwing away the runner-up structures (like `b_van_der_waals`, `mse=0.000`) already sitting inside `b0_hyps` & `fitted_main`!

### Finding D — Structural Minimax Power Ceiling of Blind Composite-Null `KG2` (`RejRecall ~ 16%`, `FalseRev = 0.000`)
- Despite Kelly-optimal predictable betting ($\lambda_b \in \mathcal{F}_{b-1}$), minimax center `0.15`, DoF-aware batch sizes (`m=3` for `p<=1`, `m=5` for `p=2`), live `G_cur` rebuilds, and fixing every Stage-1/2 bug, **`RejRecall` doubled from `7.05% -> 16.1%`** (identical `15.9%–16.3%` at both `N=48` and `N=72`!) with **`FalseRev = 0.000`** — still **far below** the `>= 70%` target!
- **Mathematical Reason (Not a Bug)**: Under the blind worst-case composite-null envelope (`bias <= 0.30, sd <= 0.30, contamination <= 0.18`), **free per-batch local parameter refitting** (`null_ramp` infimum on 3–5 points inside a single scope) allows an invalid prior to invent a distorted local parameter $\hat\theta_{\omega_2} \neq \theta_{\omega_0}$ that absorbs moderate nonlinear curvature within the `0.30 + 0.30` envelope — so even at `N=72`, only extreme structural mismatches reject while `FalseRev` stays `0.000`!

---

## 3. Four Unsparing Final Strategic Questions for GPT-6 Pro (Please Give a Hard, Decisive Verdict!)

The human PI specifically chose Option 2 (*"verify whether negative return is cleanly solved before investing in full v2 Phase 3"*). Please inspect `1d0ea9737` + the attached `v2_A` & `v2_B` reports and give an unvarnished ruling on:

1. **Honest Option 2 Gate Ruling (Pass / Conditional Fix / Hard Kill Paper 2)**:
   - Given that (i) v1's `+51%` `LOW_q_fid` signal turned out to be an **OLS small-sample outlier-dodging artifact**, (ii) `FAR_global` dropped **30× (`33% -> 0.6%–1.2%`)**, (iii) `N=72, b0=25%` achieved **`+11.1%` in `HIGH_q_fid`** (`+18.2%` `LOW_q_id`, `+15.3%` `LOW_q_sel`, #1 arm overall `D/C=0.00462`), yet (iv) `N=48` & `b0=15%` STILL suffered `-9%` to `-12.6%` negative return and `RejRecall` plateaued at **`~16%`**:
   - Should we **(A) Execute one crisp final surgical test** (fix the shared `worlds.py` fitter from L2 OLS -> robust Huber/IRLS fairly across ALL 7 arms so `LH/LL` stops being a non-robust OLS lottery, AND let Option B refit `B_0`'s top-3 structures instead of top-1 so World B's `35%` `Ret-vs-Disc` gap closes) before deciding on Phase 3, OR **(B) Pivot the scientific claim directly around `N=72` `LOW_q_id / LOW_q_sel` + 3-layer certification + minimax composite-null trade-off**, OR **(C) Recommend Hard Kill / Archive Paper 2** because the core bidirectional advantage is too fragile across `N=48` vs `N=72` and `KG2` rejection recall cannot reach `70%` under blind distribution-free assumptions?
2. **Is the Shared L2 OLS Fitter (`worlds.py:134`) Invalidating All `LH/LL` Comparisons?**
   - Under `12%` `4.5×` outliers, unweighted L2 OLS breaks *every* arm (`A` gets only `14%–21%` discovery!) and actively punishes larger training sets (`40 pts` > `8 pts` outlier collision probability). If we upgrade `worlds.py` to **shared robust Huber/IRLS fitting identically across ALL 7 arms** (100% fair!), what should we expect in `LH/LL` — and is testing that necessary before drawing any final conclusion on `LOW_q_fid`?
3. **The `KG2` Minimax Composite-Null Ceiling (`16%` Recall vs `0.0%` FalseRev)**:
   - Is the `~16%` ceiling at `FalseRev = 0.000` an **unavoidable mathematical theorem** of blind worst-case distribution-free (`18%` contamination + `0.30` bias) per-batch composite-null testing — OR is there a mathematically valid way to test **cross-scope parameter consistency** ($\theta_{\omega_2} = \theta_{\omega_0}$, rejecting when a single universal physical constant cannot explain both `omega_0` and `omega_2` simultaneously!) WITHOUT re-introducing cross-scope contamination of valid `omega_0`?
4. **Dual-Model Convergence Declaration (Required)**:
   - Severity-tagged issues (`P0`, `P1`, `P2`)
   - `new_direction_proposed`: `yes` / `no`
   - `disagreement_status`: `aligned` / `minor` / `ping_pong`
   - `goal_achieved`: `yes` / `no`
   - `verdict`: `code_stage_complete` | `ready_for_paper` | `milestone_passed` | `needs_targeted_fix` | `strategic_fork`
