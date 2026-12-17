# Hegel Machine 2D — Milestone M2c Zero-LLM Architectural Breakthrough & Gate-0 Integrity Dossier

- **Branch**: `feat/hegel-2d-hybrid` (base frozen V1: `exp/hegel-u4-perf-t2400 @ b65fbfdc6`)
- **Commit Range (M2c)**: `c2cecadec..HEAD` (`e83097397`, `90a69e595`, `5b7aff183`, `88b4504e7`, `d740a3195`, `2078c3ada` + dossier commit)
- **Live LLM Spend**: **`0` calls (`$0.00`)** across all of M2a + M2b + M2c
- **Frozen V1 / Paper / Archived Stage-1 Edits**: **`0` files touched** (`ZERO_FROZEN_EDITS_OK`)
- **Offline Verification (`-W error`, `OPENBLAS_NUM_THREADS=1`)**: **`256` M13 + `138` frozen V1 M11 = `394` tests passing, 0 warnings** (202 core/Stage0/Stage1/M2a/M2c + 54 sweep/hidden/M2b benchmark tests; in clean public checkouts without local Run-2 Stage-1 proposal cache, 255 passed + 1 skipped)

---

## 1. Executive Summary — What Changed in M2c

Following the independent ChatGPT Web `6.3 Astra Pro` (max) audit of M2a+M2b (`c2cecadec`), Milestone M2c executed a focused two-batch zero-LLM sprint plus two independent Tier-L `read-only` Codex `gpt-6.3-astra @ ultra` forensic audit/reconfirm cycles. M2c closed **every single reproduced core defect** (`P0-E`, `P0-F`, `P0-G-A`, `P0-G-B`, `P0-Depth2`, `P0-C`, `P0-G-D`, and Tier-L residual edge cases `P0-01..P0-13`) and established the **structural architectural advantage of Hegel Machine 2D against optimized indexed incremental flat tables (`F_inc`)**:

1. **Flagship Theorem C Breakthrough (`G_11_margin_cert` vs Optimized Versioned Flat Table `F_01_inc_coarse` [`F_inc`]) — Independently Audited `PASS`**:
   - First confirmed transparently that on a simple 9-cell 1-hop coarse-version workload, an ordinary keyed dictionary + 9-cell versioned sufficient-statistic table + incremental GLS (`F_01_inc_laplacian`) matches `G_11` identically (`0.000000` payoff gap, `4,488` ops, `1,923` rebuilds each).
   - Then evaluated **Upgrade 3 (`DecisionMarginCertificate` + `IncrementalRecertificationIndex`: $M_j > 2B_j + \rho_j$ scalar renewal + priority queue ordered by $\frac{P(\text{change})\cdot \text{regret}_j}{\text{cost}_j}$)** on an **Overlapping Multi-Premise Dependency & Compute-Frontier Benchmark** ($M_{\text{certs}} \in \{16, 32, 64\}$, $b \in \{4, 8, 12, 16, 24, 32, \infty\}$, 24 paired streams/scale, shared incremental GLS updates):
     - **12/12 intermediate-budget comparisons (`M ∈ {16,32,64} × b ∈ {8,12,16,24}`) achieved strict Pareto dominance ($\Delta U > 0, \Delta C < 0, \Delta G > 0$) over `F_01_inc_coarse`** with **`0` unsafe certified deployments**, scaling monotonically from **`+1.3210`** (`M=16, b=8`) up to **`+5.2183` net payoff/round** (`M=64, b=24`).
     - **72/72 exact utility ties** at unlimited budget ($b = \infty$) while cutting full recertifications by **89%** (`302 vs 2,880`, `623 vs 5,760`, `1,288 vs 11,520`) and verification ops by **64%**.
     - Across the full frontier, **margin renewal saved `91,326` full reconstructions** (`G_11_margin_cert`: `13,562` rebuilds vs `F_01_inc_coarse`: `73,464` rebuilds, `G = 91,918.93` vs `62,411.58`), while the `F_01_inc_stale_ignore` control suffered **`21,220` stale action flips** (`G_11_margin_cert`: `0`).
     - *Honest compute disclosure*: In Python micro-loops, object overhead gives `4.61x` CPU time for `G_11_margin_cert` vs coarse array checks; the economic advantage applies whenever recertification carries genuine experimental/revalidation/LLM synthesis cost.

2. **Hidden-Fault Recovery & Upgrade 2 (`G_11_mech_evsi` via `MechanismUncertaintyFilter`) + 300-Stream Clean Calibration**:
   - Removed the hardcoded `F_01_scan` fallback confound, implemented coupled 3-way exogenous world forks (`clean`, `unannounced`, `announced`), atomic logical revocation + resumable repair queue (**`0` crashes / `0` lost receipts across `6,336` cap-grid stress executions including `cap=2`**), full `M0..M4` ablation + matched-alarm replay, and deferred-availability exact EVSI (`t+2` boundary verified on `182/182` deferred diagnostics and `13,260` analytical checks).
   - **`G_11_mech_evsi` led ALL arms on the 72 fault streams (2,592 rounds)**:
     - Total Net Payoff `G = 1953.44` (vs `M4 / F_01_inc_laplacian = 1942.27`, `F_01_inc_local = 1940.33`, `M3_full_wipe = 1921.58`, `M0_no_monitor = 1822.35`).
     - Lowest mean detection lag (**`4.09`** rounds), lowest restricted mean detection time (**`4.40`**), highest successful installation rate (**`90.28%`**, **`0.00%`** recurrence, **`100%`** attribution on 72 conclusive diagnoses), lowest full-window stale regret (**`44.00`** vs `54.57` `F_01_inc_local` / `164.96` `M0` [`-73.3%`]), and lowest empirical cost of hiddenness (**`0.6208`** vs `0.7222` `F_01_inc_local` / `2.1048` `M0`).
     - Coupled fault-specific DID: `M4 - M0 = +1.6881` (`p = 2.86e-6`), `M4 - M3 = +0.2875` (`p = 2.44e-4`), `EVSI - F_01_inc_local = +0.1457` (`95% bootstrap CI [+0.0027, +0.3123]`).
   - **Independent 300-Stream Clean Calibration (10,800 clean rounds)** (threshold `POLICY_ODDS = 300` reproducibly selected on disjoint `clean_dev/0..59` worlds):
     - `G_11_mech_evsi`: **`0/300` (`0.000%`, exact one-sided 95% Clopper-Pearson upper bound `0.994%`)** false-repair streams, `285` alarm rounds, `172/300` flagged streams.
     - `M4_targeted_repair`: **`1/300` (`0.333%`, 95% upper bound `1.571%`)** false-repair streams, `94.44%` fault detection.

3. **Theorem B Precision Phase-Boundary (`s_T / s_X in {1.0, 0.75, 0.58, 0.50, 0.25}`) & Multi-Step `H=3` Family C Traffic**:
   - Wired **Upgrade 1 (`TwoStageBayesianExperimentPlanner`)** using 7-point Gauss-Hermite rollout with analytical Gaussian polarity-payoff moments.
   - Verified exact analytical GLS variance ratio `3 r^2` crossing `1.0` at $r = 1/\sqrt{3} \approx 0.577350$ (`3.0000, 1.6875, 1.0092, 0.7500, 0.1875`). All 5 online mean differences vs `F_01_inc_local` were positive (`+0.00036` to `+0.00185`/round) and vs `F_00_inc` were `~+0.101`/round; honestly disclosed that all 5 online CIs against `F_01_inc_local` include zero at `N=36` streams.
   - Multi-step `H=3` Family C traffic subset achieved **`+0.052444` net payoff/episode** (`1.335778` vs `1.283333`) across 90 trajectories with `540/540` flow-conservation checks passing.

4. **M2b Historical Tail-Risk & Prospective C-MAPSS Redesign (15 Historical Arms, 7 Prospective Policies)**:
   - **Suite B1-3A (418 probes, 5,227 rows, 100% full-coverage, 0/5,044 projection violations)**: Added `F_always_fallback`, `G_always_fallback`, de-confounded `G1_matched_blend`, and cross-fitted uncertainty-weighted controls. De-confounding consensus weight at 25% (`G1_matched_blend`) achieved the **lowest composite catastrophe count of all 15 arms (`46` vs `G_always_fallback_matched = 56`, `G0 = 63`)** and **cured the historical C-MAPSS regression (`32 -> 31`)**. Confirmed honestly that `G_always_fallback` retains slightly lower pooled `CVaR90` (`2.7278 vs G1 = 2.7626`), while selective routing reduces mean NRMSE (`0.9171 vs 1.0194`) and composite catastrophes (`50 vs 57`).
   - **Suite B1-3B (Prospective FD003, landmark `t0=80, H=20`, 0/1,400 future-perturbation changes)**: Added `Fixed_1_Sensor`, `Fixed_2_Sensor`, `F_01_inc_prospective`, Risk-Aware 2-Step Optimal Stopping DP, and dev-only 2-component conditional Gaussian mixture (producing **25 distinct adaptive sensor paths across 3 first sensors** at tariff `0.005`, curing premature stopping completely). Beat Passive and AcquireAll strongly (and beat both Fixed-1 and Fixed-2 at tariff `0.030`), while honestly reporting that fixed purchases edge out adaptive stopping on 3/4 tariffs (all 95% CIs vs Fixed-1/2 include zero) across the 50-engine cohort, 21 online-unseen subset, and 13 L2-unseen subset (explicitly disclosing prior M2b scoring at `c2cecadec`).

---

## 2. Core Integrity & Gate-0 Closure Matrix

| Defect ID | Summary | Status at HEAD |
|---|---|---|
| `P0-E` | Continuation option value double-subtraction (`+0.02` vs `-0.04`) | **CLOSED** (`m13_observation_design.py`) |
| `P0-F` + `P0-01..03, P0-08..11` | Scale-invariant singular PSD rank (`rank(R Sigma R^T)` without leaf roundoff promotion or huge-variance masking), noiseless `Inst_A` conflict rejection, exact normal-CDF deterministic-numerator regret, hex content-addressed `posterior_id`, component & correlated-repeat dependency revocation, implicit-ID `invalidate_posterior` | **CLOSED** (`m13_calibration_graph.py`, `m13_transport.py`) |
| `P0-G-B` + `P0-04, P0-12` | Transaction rollback retains adverse refutations/bounds/counts monotonically even across staged `DORMANT`, and NEVER retains uncommitted `PROVISIONAL -> CERTIFIED` promotions | **CLOSED** (`m13_hybrid_engine.py`) |
| `P0-G-A` + `P0-05, P0-13` | Separate `V_instrument / V_decoder / V_policy` checking expanded interior reference grid + channel consistency (defeats constant-0 and adversarial threshold decoders) | **CLOSED** (`m13_pilot_arms.py`) |
| `P0-Depth2` | Dynamic `read_cost` & epoch propagation across `{0.015, 0.03, 0.06}` + noisy `Inst_C` joint Bayesian posterior `UNRESOLVED` | **CLOSED** (`m13_investigation.py`, `run_m13_m2a_sweeps.py`) |
| `P0-06` | Fail-closed `margin = 0.0` on bare Boolean recertification in `IncrementalRecertificationIndex` | **CLOSED** (`m13_calibration_graph.py`) |
| `P0-C` / `P0-G-D` / `P0-07` | Removed forced `F_01_scan` fallback, atomic logical revocation + resumable repair queue (`cap=2` verified), deferred EVSI `t+2` availability boundary, failed-reference-only recalibration, disjoint `clean_dev/0..59` provenance | **CLOSED** (`run_m13_unannounced_fault_benchmark.py`) |

---

## 3. Ready Artifacts & Evidence Links
- `Hegel Machine/docs/evidence/m13_m2a_zero_llm_sweeps/m2a_zero_llm_sweep_report.md` & `m2a_zero_llm_sweep_summary.json` (SHA-256 `8c5c69e6...`)
- `Hegel Machine/docs/evidence/m13_m2a_unannounced_faults/m2a_unannounced_fault_report.md` & `m2a_unannounced_fault_summary.json` (SHA-256 `b9ca612d...`)
- `Hegel Machine/docs/evidence/m13_m2b_real_science_guard/m2b_real_science_guard_report.md` & `m2b_real_science_guard_summary.json` (SHA-256 `7e0b9ddb...`)
- `Hegel Machine/tests/test_m13_m2c_core_integrity.py` (Gate-0 integrity regression suite)
