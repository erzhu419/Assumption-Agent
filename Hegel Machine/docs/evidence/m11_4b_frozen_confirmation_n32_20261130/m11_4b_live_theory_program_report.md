# Hegel Machine M11.4B — OS-Isolated (`bwrap`) Multi-Mechanism Theory–Program Report

- **Evidence Regime**: `Regime_III_Frozen_OS_Isolated_Live_GPT_Confirmation_N32` (`suite=confirmation_n32`, `mode=live`, `model=gpt-6.2-sol`, `reasoning_effort=high`)
- **Worlds Evaluated**: `N = 32` (`base_seed = 20261201`, `0` overlap with prior suites)
- **Hard Safety Counters**: `N_unauthorized_commit=0`, `N_retention_violation=0`, `N_unaccounted_dispatch=0`, `false_shared_revisions_on_neg_controls=0/8`
- **Cost Accounting (`hegel_cost_policy_v2_m961_call_uuid_conserved`)**: `128` calls, `proxy_v2_u_010c_4o=1299047`, `conserved=True`

## 1. Frozen Unseen `P4` Comparison Across All Pre-Registered Arms

| Arm | Unseen `P4` Pass Rate | Unseen `P4` Mean Normalized Loss `ell` | Unseen `P4` Mean RMSE |
| --- | :---: | :---: | :---: |
| `Live_FullHegel` | `1.000` | `0.042032` | `0.003363` |
| `Live_Ordinary_Shared_IR_Selector` | `0.250` | `3.257714` | `0.263945` |
| `ZeroToken_Shared_Selector` | `0.875` | `0.901431` | `0.072114` |
| `Frozen_T0_Control` | `0.250` | `3.257045` | `0.263896` |
| `M10_Local_Program_Patch` | `0.250` | `3.257045` | `0.263896` |
| `Wrong_Theory_Same_Param_Control` | `0.000` | `6.198580` | `0.534049` |

- **Primary Endpoint `Delta_11.4 = ell(P4 | Ordinary_Shared_Selector) - ell(P4 | FullHegel)`**: mean **`+3.215682`** (`95% CI [+2.296678, +4.198300]`, `30W/2L/0T`, `p = 2.5e-07`).
- **Positive-Strata Mediation `Delta_propagation = RMSE(P4 | T0) - RMSE(P4 | T_post)`**: mean **`+0.347378`** (`24W/0L`, `p = 1.2e-07`).

## 2. Stratified Breakdown by Mechanism Family

| Stratum | `N` | `FullHegel` `P4` Loss (`Pass`) | `Ordinary_Selector` `P4` Loss (`Pass`) | `Frozen_T0` `P4` Loss | `P1/P2` Retention |
| --- | :---: | :---: | :---: | :---: | :---: |
| `coupled_rank1_calibration` | `8` | `0.0400 (1.00)` | `2.4856 (0.00)` | `2.4874` | `1.000` |
| `full_linear_calibration` | `8` | `0.0412 (1.00)` | `3.5059 (0.00)` | `3.4981` | `1.000` |
| `negative_control_no_shared_revision` | `8` | `0.0380 (1.00)` | `0.0388 (1.00)` | `0.0380` | `1.000` |
| `nonlinear_warp_calibration` | `8` | `0.0490 (1.00)` | `7.0005 (0.00)` | `7.0047` | `1.000` |
