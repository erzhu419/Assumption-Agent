# Hegel Machine M12.2 (Round 3 Hardened) — Revision Policy Report (`split=confirmation_n24`)

- **Evaluation Split**: `confirmation_n24` (`N = 24` primary held-out worlds)
- **Training Provenance**: `blind(base_seed=7026, N=12)` + `S1..S5(base_seed=7526, N=5)` (`86` snapshots, `424` unique replay transitions, `0` key conflicts)
- **Train/Test Disjointness**: `world_id` overlap = `0`, `observation_digest` overlap = `0`
- **Canonical Weights SHA-256**: `ee5bbeb30616f759d4b9fe5dcda8d8b1035af817a88e18e0a497305b297f3fed`
- **Weights JSON File Bytes SHA-256**: `886312a6aefef8f3fc17a26a78d70b756be4876c2eba232a044203be16ef8915`
- **Shared Guided Search Budget**: `guided_family_budget = 2` (with identical fail-safe fallback & `max_candidate_evals_per_step = 24`)

## 1. Primary Held-Out Suite Summary (`split = confirmation_n24`)

| Arm | `explain_obligation` (`V`) | `candidate_eval` | `rejected_work` | Policy CPU (`ms`) | Fit/Eval CPU (`ms`) | Wall (`ms`) | Retention | Novel OOD Pass | MDL Bits |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Exhaustive_FullHegel` | `144.00` | `36.83` | `21.04` | `0.000` | `1097.62` | `1138.93` | `1.000` | `0.986` | `82.36` |
| `Random_Order_Budgeted` | `83.47` | `18.66` | `3.45` | `0.613` | `549.36` | `690.50` | `1.000` | `0.849` | `125.03` |
| `Static_TrainOnly_Prior` | `88.46` | `20.12` | `4.33` | `0.021` | `482.56` | `630.54` | `1.000` | `0.826` | `101.14` |
| `M12_LearnedPolicy_Guided` | `90.62` | `16.96` | `1.17` | `2.631` | `541.06` | `674.22` | `1.000` | `0.934` | `96.73` |

## 2. Primary Pre-Registered Endpoint (`Delta_12`) & Non-Inferiority Gate

- **Primary Comparator (`Learned vs Random_Order_Budgeted`, 5-seed world-internal mean)**: `Delta_12 = -0.1472` (95% bootstrap CI `[-0.2460, -0.0603]`, sign test `7W/17L/0T` `p = 0.06391466`, Wilcoxon `p = 0.00247908`).
- **Quality Non-Inferiority Gate (`Q_Learned - Q_Random >= -0.05`)**: mean delta `+0.0847`, one-sided 95% CI lower bound `+0.0514`, retention violations `0` -> **`passed = True`**.
- **Secondary Comparator (`Learned vs Static_TrainOnly_Prior`)**: `Delta_12 = -0.0811` (95% CI `[-0.1411, -0.0196]`, Wilcoxon `p = 0.02638698`).
- **Exhaustive Reference (`Learned vs Exhaustive_FullHegel`)**: `Delta_12 = +0.3360` (95% CI `[+0.2981, +0.3749]`, Wilcoxon `p = 1.2e-07`).

## 3. Amortized Offline Training Cost (`C_amortized(n) = C_online + C_train / n`)

- **Offline Training Cost (`C_train`)**: `3129` `explain_obligation` calls (`44441.7 ms` wall-clock); break-even horizon vs `Exhaustive_FullHegel` = `58.62` worlds.

| Horizon `n` Worlds | Learned Amortized `V` | Random Online `V` | Exhaustive Online `V` | Learned Amortized Wall (`ms`) | Exhaustive Online Wall (`ms`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `12` | `351.38` | `83.47` | `144.00` | `4377.69` | `1138.93` |
| `24` | `221.00` | `83.47` | `144.00` | `2525.96` | `1138.93` |
| `50` | `153.21` | `83.47` | `144.00` | `1563.05` | `1138.93` |
| `100` | `121.92` | `83.47` | `144.00` | `1118.64` | `1138.93` |
| `250` | `103.14` | `83.47` | `144.00` | `851.99` | `1138.93` |
| `500` | `96.88` | `83.47` | `144.00` | `763.10` | `1138.93` |

## 4. Non-Peeking Logged-Support & Transition Consistency Check (`P1-07`)

- **On Recorded Training Branching Trees**: `18` verified exact transitions (coverage `0.196`), `0` SHA mismatches, `0` decision-state mismatches, `drift_status = verified_zero_drift` (`zero_drift_verified = True`).
- **On Unseen Held-Out Test Worlds**: `0` exact hits, `4` `unknown_unrecorded` truncations, `drift_status = not_evaluated` (`zero_drift_verified = None`).
