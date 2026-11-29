# Hegel Machine M12.2 — Learned Dialectical Revision Policy Report

- **Training Seeds**: `blind(base_seed=7026, N=12)` + `S1..S5(base_seed=7526, N=5)` (`86` counterfactual snapshots, `342` exact M12.0–M12.1 transitions)
- **Held-Out Unseen Test Seeds**: `blind(base_seed=9026, N=12)` + `coupled_scaling(seeds=9826,9926; n=4,8)`
- **Train/Test Observation Digest Overlap**: `0` (`100%` disjoint)
- **Policy Weights SHA-256**: `b8e5d8f69c3ef4b83477f014486e45ea14fa043a654b4106e8a3d40571f2e3c7`

## 1. Held-Out Unseen `N = 12` Multi-Domain Suite (`base_seed = 9026`)

| Arm | `candidate_eval` | `explain_obligation` | `rejected_work` | Wall-Clock (`ms`) | Historical Retention | Novel OOD Pass Rate | Novel OOD RMSE (capped `50.0`) | AST MDL Bits |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Exhaustive_FullHegel` | `33.50` | `123.25` | `17.92` | `960.68` | `1.000` | `1.000` | `0.0144` | `45.83` |
| `Random_Order_Budgeted` | `19.75` | `80.08` | `4.17` | `531.90` | `1.000` | `1.000` | `0.0174` | `46.63` |
| `Static_Heuristic_Budgeted` | `28.08` | `129.67` | `16.42` | `1564.68` | `1.000` | `0.794` | `0.4300` | `80.41` |
| `M12_LearnedPolicy_Guided` | `18.33` | `78.33` | `2.75` | `495.53` | `1.000` | `1.000` | `0.0144` | `46.01` |

## 2. Key Paired Nonparametric Findings (`N = 12` Unseen Worlds)

- **Verification Cost Reduction (`M12_LearnedPolicy_Guided` vs `Exhaustive_FullHegel`)**: `explain_obligation` calls reduced by **`36.4%`** (`78.33` vs `123.25`, mean delta `-44.92`, Wilcoxon `p = 0.00048828`), `rejected_candidate_work` mean delta `-15.17` (Wilcoxon `p = 0.00048828`), wall-clock speedup **`1.94x`** (`495.53 ms` vs `960.68 ms`), with **zero quality loss** (Historical Retention `1.000`, Novel OOD Pass `1.000` vs `1.000`).
- **Quality & Efficiency Gain vs `Static_Heuristic_Budgeted` (Same `top_k=2` Budget)**: Novel OOD Pass delta **`+0.2056`** (Wilcoxon `p = 0.015625`), `explain_obligation` delta **`-51.33`** (Wilcoxon `p = 0.19677734`), AST MDL Bits delta **`-34.40`**.
- **Quality & Efficiency Gain vs `Random_Order_Budgeted` (Same `top_k=2` Budget)**: Novel OOD Pass delta **`+0.0000`** (Wilcoxon `p = 1.0`), `explain_obligation` delta **`-1.75`** (Wilcoxon `p = 0.58984375`).

## 3. Offline Counterfactual Policy Evaluation (`ExactCounterfactualReplayKernel`)

- **On Recorded Training Branching Trees**: `18` exact cache hits, `0` SHA-256 mismatches, max RMSE drift `0.0e+00` (`zero_drift_verified = True`).
- **On Unseen Held-Out `9026` Test Worlds (Unrecorded)**: `0` cache hits, `4` properly flagged `unknown_unrecorded` (`0` fabricated rewards).

## 4. Secondary Held-Out Coupled-Blanket Scaling Streams (`n=4` @ `seed=9826`, `n=8` @ `seed=9926`)

| Suite | Arm | `explain_obligation` | `rejected_work` | Historical Retention | Novel OOD Pass | AST MDL Bits |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `Unseen Coupled Scaling n=4` | `Exhaustive_FullHegel` | `261.00` | `25.00` | `1.000` | `1.000` | `43.05` |
| `Unseen Coupled Scaling n=4` | `Random_Order_Budgeted` | `378.00` | `37.00` | `1.000` | `1.000` | `64.05` |
| `Unseen Coupled Scaling n=4` | `Static_Heuristic_Budgeted` | `378.00` | `46.00` | `1.000` | `1.000` | `66.15` |
| `Unseen Coupled Scaling n=4` | `M12_LearnedPolicy_Guided` | `192.00` | `7.00` | `1.000` | `1.000` | `43.05` |
| `Unseen Coupled Scaling n=8` | `Exhaustive_FullHegel` | `333.00` | `27.00` | `1.000` | `1.000` | `107.92` |
| `Unseen Coupled Scaling n=8` | `Random_Order_Budgeted` | `422.00` | `21.00` | `1.000` | `1.000` | `153.90` |
| `Unseen Coupled Scaling n=8` | `Static_Heuristic_Budgeted` | `345.00` | `33.00` | `1.000` | `1.000` | `153.90` |
| `Unseen Coupled Scaling n=8` | `M12_LearnedPolicy_Guided` | `280.00` | `10.00` | `1.000` | `1.000` | `114.92` |
