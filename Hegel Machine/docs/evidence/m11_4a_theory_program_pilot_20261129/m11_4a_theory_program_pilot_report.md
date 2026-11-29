# Hegel Machine M11.4A — Bidirectional Theory–Program Closed-Loop Pilot Report

- **Evidence Regime**: `Regime_I_Controlled_Development_Pilot` (`0` paid LLM tokens; hermetic `python -I` subprocess verification)
- **Calibration Worlds Evaluated**: `N = 8` (`base_seed = 20261129`)
- **Total Hermetic Subprocess Executions**: `144` (`2974.76 ms`)

## 1. Unseen Instance `P4` Counterfactual & Baseline Comparison (`C03` + `C04` + `C05`)

| Arm / Control | `P1` & `P2` Retained | `P3` Counterexample Passed | Unseen `P4` Pass Rate | Unseen `P4` Mean RMSE |
| --- | :---: | :---: | :---: | :---: |
| **Revised `T1` (`FullHegel` Shared-Theory Loop)** | `1.000` | `1.000` | **`1.000`** | **`0.004310`** |
| `Frozen-T0` (Identical Frozen Instantiator) | `1.000` | `0.000` | `0.000` | `0.231773` |
| `M10-Local-Patch` (`P3` Patched Locally Only) | `1.000` | `1.000` | `0.000` | `0.231773` |
| `Wrong-Theory` (Same `4K-1` Params, Wrong Coupling) | `1.000` | `0.000` | `0.000` | `0.391424` |

- **Shared-Theory Propagation Gain `Delta_propagation = RMSE(P4 | T0) - RMSE(P4 | T1)`**: mean **`+0.227463`** (`95% CI [+0.156857, +0.299531]`, `8W/0L`, exact two-sided sign test `p = 0.0078125`).

## 2. Anti-Cheating & Layered Attribution Gates (`C01–C06`)

| Gate / Control | Pass Rate (`N = 8`) |
| --- | :---: |
| `C01_independent_ir_semantics` | `1.000` |
| `C02_source_isolated_instantiation` | `1.000` |
| `C03_counterexample_mediation_vs_m10_local` | `1.000` |
| `C04_frozen_instantiator_version_counterfactual` | `1.000` |
| `C05_unseen_p4_zero_exposure` | `1.000` |
| `C06_unrelated_zero_drift` | `1.000` |
| `C06_false_commonality_rejected` | `1.000` |
| `impl_bug_attribution_isolated` | `1.000` |

## 3. Per-World Trace (`N = 8`)

| World ID | `K` | Task Mix (`P1..P4`) | `T1` Chosen IR | `P3` RMSE (`T0 -> T1`) | Unseen `P4` RMSE (`T0 -> T1`) | `Delta_propagation` |
| --- | :---: | --- | --- | :---: | :---: | :---: |
| `m11_4a_cal_world_00` | `3` | `estimator/optimizer/controller/monitor` | `coupled_rank1_calibration` | `0.3066 -> 0.0048` | `0.3825 -> 0.0055` | `+0.3770` |
| `m11_4a_cal_world_01` | `4` | `optimizer/controller/monitor/estimator` | `coupled_rank1_calibration` | `0.1945 -> 0.0041` | `0.3183 -> 0.0054` | `+0.3129` |
| `m11_4a_cal_world_02` | `5` | `controller/monitor/estimator/optimizer` | `coupled_rank1_calibration` | `0.1906 -> 0.0044` | `0.1241 -> 0.0024` | `+0.1217` |
| `m11_4a_cal_world_03` | `3` | `monitor/estimator/optimizer/controller` | `coupled_rank1_calibration` | `0.1277 -> 0.0022` | `0.2532 -> 0.0055` | `+0.2477` |
| `m11_4a_cal_world_04` | `4` | `estimator/optimizer/controller/monitor` | `coupled_rank1_calibration` | `0.2090 -> 0.0039` | `0.1620 -> 0.0034` | `+0.1586` |
| `m11_4a_cal_world_05` | `5` | `optimizer/controller/monitor/estimator` | `coupled_rank1_calibration` | `0.1497 -> 0.0047` | `0.1749 -> 0.0048` | `+0.1701` |
| `m11_4a_cal_world_06` | `4` | `controller/monitor/estimator/optimizer` | `coupled_rank1_calibration` | `0.2676 -> 0.0049` | `0.0829 -> 0.0016` | `+0.0813` |
| `m11_4a_cal_world_07` | `3` | `monitor/estimator/optimizer/controller` | `coupled_rank1_calibration` | `0.1665 -> 0.0018` | `0.3563 -> 0.0059` | `+0.3504` |
