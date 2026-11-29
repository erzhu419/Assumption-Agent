# Hegel Machine M11.4A — Bidirectional Theory–Program Closed-Loop Pilot Report

- **Evidence Regime**: `Regime_I_Controlled_Development_Pilot` (`0` paid LLM tokens; hermetic `python -I` subprocess verification; scope-extension mediation pilot)
- **Calibration Worlds Evaluated**: `N = 8` (`base_seed = 20261129`)
- **IR Complexity Penalty**: `heuristic_complexity_surrogate` (`structural_overhead + 2.25 * param_count`)
- **Total Hermetic Subprocess Executions**: `144` (`4747.72 ms`)

## 1. Unseen Instance `P4` Counterfactual & Baseline Comparison (`C03` + `C04` + `C05`)

| Arm / Control | `P1` & `P2` Retained | `P3` Counterexample Passed | Unseen `P4` Pass Rate | Unseen `P4` Mean RMSE |
| --- | :---: | :---: | :---: | :---: |
| **Revised `T1` (`FullHegel` Shared-Theory Loop)** | `1.000` | `1.000` | **`1.000`** | **`0.004566`** |
| `Frozen-T0` (Identical Frozen Instantiator) | `1.000` | `0.000` | `0.000` | `0.247112` |
| `M10-Local-Patch` (`P3` Patched Locally Only) | `1.000` | `1.000` | `0.000` | `0.247112` |
| `Wrong-Theory` (Same `4K-1` Params, Wrong Coupling) | `1.000` | `0.000` | `0.000` | `0.407821` |

- **Shared-Theory Propagation Gain `Delta_propagation = RMSE(P4 | T0) - RMSE(P4 | T1)`**: mean **`+0.242546`** (`95% CI [+0.181970, +0.304527]`, `8W/0L`, exact two-sided sign test `p = 0.0078125`).

## 2. Empirical Execution Gates (Separated from Architectural Design Invariants `C01, C02, C05`)

| Empirical Execution Gate | Pass Rate (`N = 8`) |
| --- | :---: |
| `C03_counterexample_mediation_vs_m10_local` | `1.000` |
| `C04_frozen_instantiator_version_counterfactual` | `1.000` |
| `C06_unrelated_zero_drift` | `1.000` |
| `C06_false_commonality_rejected` | `1.000` |
| `impl_bug_attribution_isolated` | `1.000` |
| `R3_03_adapter_obligations_populated` | `1.000` |

## 3. Per-World Trace (`N = 8`)

| World ID | `K` | Mode | `T1` Chosen IR | `Delta_theory` | `P3` RMSE (`T0 -> T1`) | Unseen `P4` RMSE (`T0 -> T1`) | `Delta_prop` |
| --- | :---: | :---: | --- | :---: | :---: | :---: | :---: |
| `m11_4a_cal_world_00` | `3` | `scope_extension` | `coupled_rank1_calibration` | `+0.3776` | `0.3827 -> 0.0051` | `0.3615 -> 0.0055` | `+0.3561` |
| `m11_4a_cal_world_01` | `4` | `scope_extension` | `coupled_rank1_calibration` | `+0.2019` | `0.2060 -> 0.0041` | `0.2941 -> 0.0054` | `+0.2887` |
| `m11_4a_cal_world_02` | `5` | `scope_extension` | `coupled_rank1_calibration` | `+0.2671` | `0.2716 -> 0.0045` | `0.1999 -> 0.0038` | `+0.1961` |
| `m11_4a_cal_world_03` | `3` | `scope_extension` | `coupled_rank1_calibration` | `+0.2271` | `0.2312 -> 0.0041` | `0.2913 -> 0.0053` | `+0.2860` |
| `m11_4a_cal_world_04` | `4` | `scope_extension` | `coupled_rank1_calibration` | `+0.1725` | `0.1766 -> 0.0041` | `0.1687 -> 0.0034` | `+0.1653` |
| `m11_4a_cal_world_05` | `5` | `scope_extension` | `coupled_rank1_calibration` | `+0.1832` | `0.1884 -> 0.0051` | `0.1408 -> 0.0040` | `+0.1368` |
| `m11_4a_cal_world_06` | `4` | `scope_extension` | `coupled_rank1_calibration` | `+0.2835` | `0.2885 -> 0.0050` | `0.1429 -> 0.0031` | `+0.1398` |
| `m11_4a_cal_world_07` | `3` | `scope_extension` | `coupled_rank1_calibration` | `+0.3628` | `0.3661 -> 0.0034` | `0.3777 -> 0.0061` | `+0.3716` |
