# Hegel Machine M12.2 (Round 3 Hardened) — Revision Policy Report (`split=dev`)

- **Evaluation Split**: `dev` (`N = 12` primary held-out worlds)
- **Training Provenance**: `blind(base_seed=7026, N=12)` + `S1..S5(base_seed=7526, N=5)` (`86` snapshots, `424` unique replay transitions, `0` key conflicts)
- **Train/Test Disjointness**: `world_id` overlap = `0`, `observation_digest` overlap = `0`
- **Canonical Weights SHA-256**: `ee5bbeb30616f759d4b9fe5dcda8d8b1035af817a88e18e0a497305b297f3fed`
- **Weights JSON File Bytes SHA-256**: `886312a6aefef8f3fc17a26a78d70b756be4876c2eba232a044203be16ef8915`
- **Shared Guided Search Budget**: `guided_family_budget = 2` (with identical fail-safe fallback & `max_candidate_evals_per_step = 24`)

## 1. Primary Held-Out Suite Summary (`split = dev`)

| Arm | `explain_obligation` (`V`) | `candidate_eval` | `rejected_work` | Policy CPU (`ms`) | Fit/Eval CPU (`ms`) | Wall (`ms`) | Retention | Novel OOD Pass | MDL Bits |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Exhaustive_FullHegel` | `123.25` | `33.50` | `17.92` | `0.000` | `913.31` | `946.55` | `1.000` | `1.000` | `45.83` |
| `Random_Order_Budgeted` | `70.83` | `19.20` | `4.95` | `0.403` | `685.47` | `805.58` | `1.000` | `0.972` | `86.61` |
| `Static_TrainOnly_Prior` | `72.25` | `18.92` | `3.33` | `0.012` | `425.25` | `524.93` | `1.000` | `1.000` | `49.37` |
| `M12_LearnedPolicy_Guided` | `70.92` | `15.58` | `0.00` | `1.598` | `403.34` | `504.35` | `1.000` | `1.000` | `46.88` |

## 2. Primary Pre-Registered Endpoint (`Delta_12`) & Non-Inferiority Gate

- **Primary Comparator (`Learned vs Random_Order_Budgeted`, 5-seed world-internal mean)**: `Delta_12 = -0.0375` (95% bootstrap CI `[-0.1701, +0.0859]`, sign test `5W/7L/0T` `p = 0.77441406`, Wilcoxon `p = 0.73339844`).
- **Quality Non-Inferiority Gate (`Q_Learned - Q_Random >= -0.05`)**: mean delta `+0.0278`, one-sided 95% CI lower bound `+0.0111`, retention violations `0` -> **`passed = True`**.
- **Secondary Comparator (`Learned vs Static_TrainOnly_Prior`)**: `Delta_12 = +0.0138` (95% CI `[-0.0312, +0.0551]`, Wilcoxon `p = 0.51953125`).
- **Exhaustive Reference (`Learned vs Exhaustive_FullHegel`)**: `Delta_12 = +0.4022` (95% CI `[+0.3309, +0.4765]`, Wilcoxon `p = 0.00048828`).

## 3. Amortized Offline Training Cost (`C_amortized(n) = C_online + C_train / n`)

- **Offline Training Cost (`C_train`)**: `3129` `explain_obligation` calls (`40915.3 ms` wall-clock); break-even horizon vs `Exhaustive_FullHegel` = `59.79` worlds.

| Horizon `n` Worlds | Learned Amortized `V` | Random Online `V` | Exhaustive Online `V` | Learned Amortized Wall (`ms`) | Exhaustive Online Wall (`ms`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `12` | `331.67` | `70.83` | `123.25` | `3913.96` | `946.55` |
| `24` | `201.29` | `70.83` | `123.25` | `2209.16` | `946.55` |
| `50` | `133.50` | `70.83` | `123.25` | `1322.66` | `946.55` |
| `100` | `102.21` | `70.83` | `123.25` | `913.51` | `946.55` |
| `250` | `83.43` | `70.83` | `123.25` | `668.01` | `946.55` |
| `500` | `77.17` | `70.83` | `123.25` | `586.18` | `946.55` |

## 4. Non-Peeking Logged-Support & Transition Consistency Check (`P1-07`)

- **On Recorded Training Branching Trees**: `18` verified exact transitions (coverage `0.196`), `0` SHA mismatches, `0` decision-state mismatches, `drift_status = verified_zero_drift` (`zero_drift_verified = True`).
- **On Unseen Held-Out Test Worlds**: `0` exact hits, `4` `unknown_unrecorded` truncations, `drift_status = not_evaluated` (`zero_drift_verified = None`).

## 5. Frozen `N = 24` Confirmation Builder Dry-Run Audit (`0` Policy Exposure)

- **Confirmation Worlds Built**: `24` (`strata = {'same_family_medium': 6, 'same_family_deep_coupled': 6, 'structural_and_mechanism_holdout_medium': 6, 'structural_and_mechanism_holdout_deep_coupled': 6}`)
- **Overlap With Train/Dev**: `world_id = 0`, `observation_digest = 0`
- **Learned Policy Evaluated on Confirmation Worlds**: `False`
