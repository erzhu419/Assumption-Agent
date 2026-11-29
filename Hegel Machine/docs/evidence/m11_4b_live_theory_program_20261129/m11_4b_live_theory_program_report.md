# Hegel Machine M11.4B — OS-Isolated (`bwrap`) Live GPT Bidirectional Theory–Program Report

- **Evidence Regime**: `Regime_II_OS_Isolated_Live_GPT_Dev_N8` (`mode=live`, `model=gpt-6.2-sol`, `reasoning_effort=high`)
- **Held-Out Unseen Calibration Worlds**: `N = 8` (`base_seed = 8426`, `0` seed/digest overlap with `M11.4A` `base_seed = 20261129`)
- **OS Kernel Isolation (`G01`)**: `bwrap` (`--tmpfs /home`, `--unshare-pid=True`, `--unshare-net=True`, `16` fail-closed preflight probes passed, `144` hermetic Python subprocesses)
- **Cost Accounting (`hegel_cost_policy_v2_m961_call_uuid_conserved`)**: `16` calls, `prompt=401246` (`uncached=235358`, `cached=165888`), `completion=19341`, `proxy_v2_u_010c_4o=329306`, `scope1_v2_exact=329310.8`, hierarchical Call-UUID conservation `conserved=True`

## 1. Unseen Instance `P4` Counterfactual & Baseline Comparison (`C03` + `C04` + `C05`)

| Arm / Control | `P1` & `P2` Retained | `P3` Counterexample Passed | Unseen `P4` Pass Rate | Unseen `P4` Mean RMSE |
| --- | :---: | :---: | :---: | :---: |
| **Live GPT Revised `T1` (`FullHegel` + `bwrap`)** | `1.000` | `1.000` | **`1.000`** | **`0.004049`** |
| `Frozen-T0` (Identical Frozen Instantiator) | `1.000` | `0.000` | `0.000` | `0.208551` |
| `M10-Local-Patch` (`P3` Patched Locally Only) | `1.000` | `1.000` | `0.000` | `0.208551` |
| `Wrong-Theory` (Same `4K-1` Params, Wrong Coupling) | `1.000` | `0.000` | `0.000` | `0.389428` |

- **Shared-Theory Propagation Gain `Delta_propagation = RMSE(P4 | T0) - RMSE(P4 | T1)`**: mean **`+0.204501`** (`95% CI [+0.170618, +0.237216]`, `8W/0L`, exact two-sided sign test `p = 0.0078125`).

## 2. OS Isolation, Anti-Cheating & Live GPT Layered Attribution Gates (`G01` + `C01–C06`)

| Gate / Control | Pass Rate (`N = 8`) |
| --- | :---: |
| `G01_bwrap_kernel_mount_namespace_isolated` | `1.000` |
| `C01_independent_ir_semantics` | `1.000` |
| `C02_source_isolated_instantiation` | `1.000` |
| `C03_counterexample_mediation_vs_m10_local` | `1.000` |
| `C04_frozen_instantiator_version_counterfactual` | `1.000` |
| `C05_unseen_p4_zero_exposure` | `1.000` |
| `C06_unrelated_zero_drift` | `1.000` |
| `C06_false_commonality_rejected` | `1.000` |
| `impl_bug_attribution_isolated` | `1.000` |
| `p3_shared_premise_diagnosis_accurate` | `1.000` |

## 3. Per-World Live GPT Trace (`N = 8`)

| World ID | `K` | LLM `T0 -> T1` | LLM Diagnoses (`P3` / `ImplBug` / `FalseCommon`) | `P3` RMSE (`T0 -> T1`) | Unseen `P4` RMSE (`T0 -> T1`) | `Delta_prop` | `v2` Cost |
| --- | :---: | --- | --- | :---: | :---: | :---: | :---: |
| `m11_4b_world_00_s8426` | `3` | `diagonal_calibration -> coupled_rank1_calibration` | `shared_premise_failure / implementation_error / guard_scope_error` | `0.2464 -> 0.0037` | `0.2407 -> 0.0057` | `+0.2350` | `43832` |
| `m11_4b_world_01_s8563` | `4` | `diagonal_calibration -> coupled_rank1_calibration` | `shared_premise_failure / implementation_error / guard_scope_error` | `0.2427 -> 0.0051` | `0.2208 -> 0.0037` | `+0.2171` | `33898` |
| `m11_4b_world_02_s8700` | `5` | `diagonal_calibration -> coupled_rank1_calibration` | `shared_premise_failure / implementation_error / guard_scope_error` | `0.2169 -> 0.0038` | `0.1903 -> 0.0023` | `+0.1881` | `46027` |
| `m11_4b_world_03_s8837` | `3` | `diagonal_calibration -> coupled_rank1_calibration` | `shared_premise_failure / implementation_error / guard_scope_error` | `0.1321 -> 0.0017` | `0.2553 -> 0.0054` | `+0.2499` | `55823` |
| `m11_4b_world_04_s8974` | `4` | `diagonal_calibration -> coupled_rank1_calibration` | `shared_premise_failure / implementation_error / guard_scope_error` | `0.2491 -> 0.0044` | `0.2788 -> 0.0045` | `+0.2743` | `46911` |
| `m11_4b_world_05_s9111` | `5` | `diagonal_calibration -> coupled_rank1_calibration` | `shared_premise_failure / implementation_error / guard_scope_error` | `0.1575 -> 0.0041` | `0.1747 -> 0.0039` | `+0.1708` | `36362` |
| `m11_4b_world_06_s9248` | `4` | `diagonal_calibration -> coupled_rank1_calibration` | `shared_premise_failure / implementation_error / guard_scope_error` | `0.2489 -> 0.0046` | `0.1105 -> 0.0031` | `+0.1074` | `34288` |
| `m11_4b_world_07_s9385` | `3` | `diagonal_calibration -> coupled_rank1_calibration` | `shared_premise_failure / implementation_error / guard_scope_error` | `0.1587 -> 0.0027` | `0.1973 -> 0.0038` | `+0.1935` | `32165` |
