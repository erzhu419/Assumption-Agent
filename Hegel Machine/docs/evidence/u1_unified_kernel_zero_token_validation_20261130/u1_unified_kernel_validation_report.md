# Stage U1 Zero-Token Validation Report — Unified Wormhole–Dialectical Kernel & Epistemic Cost Cure

- **Generated At (UTC)**: `2026-11-30T04:11:42.469000+00:00`
- **Live Paid LLM Calls**: `0` (`100%` deterministic zero-token validation)
- **Historical Retention Across All FullHegel & Policy Arms**: `1.0000` (`100.0%` retention, `0` retention violations)

## 1. Track U1-A (`N = 40` Fresh Worlds, `5` Strata × `8` Worlds, Equal Grammar/History/Budget)

| Arm | Historical Retention | Novel OOD Pass Rate | Normalized Probe Loss | Capped OOD RMSE | Mean `explain_obligation` `V` | Active Queries Used | Validated Wormholes |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Strong_WormholeDAG` | `1.0000` | **`0.5417`** | `3.3327` | `1.6578` | `19.18` | `0` | `15` |
| `Legacy_M11_FullHegel` | `1.0000` | **`0.6250`** | `3.4174` | `1.1030` | `26.80` | `0` | `10` |
| `Unified_Hegel_U1_Passive` | `1.0000` | **`0.7833`** | `2.1362` | `1.0118` | `34.33` | `0` | `26` |
| `Unified_Hegel_U1_Active` | `1.0000` | **`0.9583`** | `0.4067` | `0.2273` | `39.20` | `13` | `26` |

### Track U1-A Per-Stratum Novel OOD Pass Rate (`N = 8` per Stratum)

| Stratum | `Strong_WormholeDAG` | `Legacy_M11_FullHegel` | `Unified_Hegel_U1_Passive` | `Unified_Hegel_U1_Active` |
| --- | :---: | :---: | :---: | :---: |
| `sparse_transfer` | `0.8125` | `0.5625` | `1.0000` | **`1.0000`** |
| `shared_premise_revision` | `0.3333` | `1.0000` | `0.9167` | **`0.9167`** |
| `chained_wormhole_transfer` | `0.6250` | `0.5625` | `1.0000` | **`1.0000`** |
| `underdetermined_active_falsification` | `0.1250` | `0.0000` | `0.0000` | **`0.8750`** |
| `negative_controls` | `0.8125` | `1.0000` | `1.0000` | **`1.0000`** |

## 2. Track U1-B (`N = 24` Held-Out Worlds, Disjoint Training Worlds — Epistemic Cost Cure)

- **Strict Disjointness**: `19` train worlds vs `24` held-out worlds (`0` overlapping IDs, `0` overlapping observation digests).
- **Train-Only Inner CV Calibration (`U1_CostNormalized_Learned`)**: `{'cv_folds': 5, 'max_cv_utility': 0.905572, 'selected_beta': 1.15, 'selected_stop_margin': 0.06, 'selected_cv_mean_delta_12': 0.243496, 'selected_cv_mean_utility': 0.889071}`

| Arm | Historical Retention | Novel OOD Pass Rate | Capped OOD RMSE | Mean Real `V` (`explain_obligation`) | World-Weighted `Delta_12` vs `Random` | Rejected Candidate Work | Mean Wall-Clock (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Random_Order_Budgeted` | `1.0000` | **`0.8386`** | `0.2946` | **`90.042`** | — | `4.092` | `884.78` |
| `Legacy_M12_Learned` | `1.0000` | **`0.9639`** | `0.0293` | **`98.917`** | `-0.137763` (`[-0.229824, -0.054965]`) | `1.125` | `703.63` |
| `U1_CostNormalized_Learned` | `1.0000` | **`0.9097`** | `0.0600` | **`63.125`** | **`+0.247762`** (`[+0.174005, +0.320079]`) | `1.125` | `722.92` |
| `Exhaustive_FullHegel` | `1.0000` | **`0.9639`** | `0.0300` | **`139.833`** | — | `20.833` | `1213.51` |

### `U1_CostNormalized_Learned` vs `Random_Order_Budgeted` Paired Inference (`N = 24`)
- **Primary Verifier-Call Saving `Delta_12`**: `+0.247762` (`95% CI [+0.174005, +0.320079]`), exact sign `p = 0.000036` (`22W/2L/0T`), Wilcoxon `p = 0.000007`.
- **Novel OOD Quality Gain vs `Random`**: `+0.071111` (`95% CI [+0.039444, +0.105556]`), one-sided 95% NI lower bound `+0.044444` (`>= -0.05` **PASS**).
