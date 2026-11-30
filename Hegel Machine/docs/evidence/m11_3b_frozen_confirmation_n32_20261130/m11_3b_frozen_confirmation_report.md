# M11.3B Frozen Prospective Confirmation

Mode `live` · selected worlds 32/32 · status `paused` · confirmation eligible `True`

The primary contrast is `Live_Strong_WormholeDAG − Live_FullHegel`. Positive values favor FullHegel.
The endpoint averages capped RMSE / epsilon within each world at probe activation, then weights worlds equally.
Invalid predictions and missing activation snapshots score 10. Raw RMSE averages finite predictions.

## Paired analysis

| Cohort | Paired worlds | Mean Δ | Stratified 95% CI | W / L / T | Exact sign p | Exact Wilcoxon p |
| --- | ---: | ---: | --- | --- | ---: | ---: |
| selected_primary_worlds | 32/32 | 1.19465 | [0.16749, 2.19781] | 15 / 11 / 6 | 0.557197 | 0.257823 |
| positive_worlds | 24/24 | 1.59541 | [0.224104, 2.93172] | 14 / 7 / 3 | 0.189247 | 0.146964 |
| sparse_transfer | 8/8 | -1.85414 | [-3.7401, -0.455501] | 3 / 4 / 1 | 1 | 0.296875 |
| shared_premise_revision | 8/8 | 6.88369 | [5.78338, 8.01606] | 8 / 0 / 0 | 0.0078125 | 0.0078125 |
| retroactive_resolution | 8/8 | -0.243312 | [-3.7644, 3.4779] | 3 / 3 / 2 | 1 | 0.84375 |
| negative_control | 8/8 | -0.00763026 | [-0.0187474, -1.22427e-09] | 1 / 4 / 3 | 0.375 | 0.125 |

### selected_primary_worlds

| Arm | N | Normalized loss | Raw RMSE | OOD pass | Retention | Retroactive resolution | Step 1 resolved | Δ propagation | False shared revision | Active nodes | AST MDL bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Live_FullHegel` | 32 | 1.8474 | 1.73289 | 0.8125 | 1 | 0 | 0 | 0.0342832 | 0 | 1.65625 | 68.1164 |
| `Live_Strong_WormholeDAG` | 32 | 3.04205 | 0.388873 | 0.632812 | 1 | 0.03125 | 0 | 0 | 0 | 3 | 113.191 |
| `Live_IndependentSymbolic` | 32 | 4.93739 | 1.8499 | 0.429688 | 1 | 0 | 0 | 0 | 0 | 3.28125 | 116.367 |
| `ZeroToken_FullHegel` | 32 | 8.53259 | 7.44096 | 0.140625 | 1 | 0 | 0 | — | 0 | 1.0625 | 18.7727 |

### positive_worlds

| Arm | N | Normalized loss | Raw RMSE | OOD pass | Retention | Retroactive resolution | Step 1 resolved | Δ propagation | False shared revision | Active nodes | AST MDL bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Live_FullHegel` | 24 | 2.46065 | 2.31036 | 0.75 | 1 | 0 | 0 | 0.0342832 | — | 1.66667 | 76.5917 |
| `Live_Strong_WormholeDAG` | 24 | 4.05606 | 0.518498 | 0.510417 | 1 | 0.0416666 | 0 | 0 | — | 3.29167 | 132.161 |
| `Live_IndependentSymbolic` | 24 | 6.58319 | 2.46653 | 0.239583 | 1 | 0 | 0 | 0 | — | 3.66667 | 137.719 |
| `ZeroToken_FullHegel` | 24 | 9.91846 | 10.2397 | 0 | 1 | 0 | 0 | — | — | 1.04167 | 18.1458 |

### sparse_transfer

| Arm | N | Normalized loss | Raw RMSE | OOD pass | Retention | Retroactive resolution | Step 1 resolved | Δ propagation | False shared revision | Active nodes | AST MDL bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Live_FullHegel` | 8 | 4.84971 | 6.36275 | 0.5 | 1 | 0 | — | — | — | 2 | 75.9531 |
| `Live_Strong_WormholeDAG` | 8 | 2.99557 | 1.40376 | 0.6875 | 1 | 0 | — | — | — | 2 | 93.1562 |
| `Live_IndependentSymbolic` | 8 | 4.85962 | 6.23193 | 0.5 | 1 | 0 | — | — | — | 2 | 73.6406 |
| `ZeroToken_FullHegel` | 8 | 9.75538 | 12.7151 | 0 | 1 | 0 | — | — | — | 1 | 23.2812 |

### shared_premise_revision

| Arm | N | Normalized loss | Raw RMSE | OOD pass | Retention | Retroactive resolution | Step 1 resolved | Δ propagation | False shared revision | Active nodes | AST MDL bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Live_FullHegel` | 8 | 0.0322359 | 0.00016118 | 1 | 1 | 0 | — | 0.0342832 | — | 1 | 41.8406 |
| `Live_Strong_WormholeDAG` | 8 | 6.91593 | 0.0276187 | 0.09375 | 1 | 0.125 | — | 0 | — | 3.875 | 127.344 |
| `Live_IndependentSymbolic` | 8 | 6.58878 | 0.168643 | 0.09375 | 1 | 0 | — | 0 | — | 5 | 164.422 |
| `ZeroToken_FullHegel` | 8 | 10 | 8.15457 | 0 | 1 | 0 | — | — | — | 1 | 12.0312 |

### retroactive_resolution

| Arm | N | Normalized loss | Raw RMSE | OOD pass | Retention | Retroactive resolution | Step 1 resolved | Δ propagation | False shared revision | Active nodes | AST MDL bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Live_FullHegel` | 8 | 2.5 | 0.568166 | 0.75 | 1 | 0 | 0 | — | — | 2 | 111.981 |
| `Live_Strong_WormholeDAG` | 8 | 2.25669 | 0.124118 | 0.75 | 1 | 0 | 0 | — | — | 4 | 175.984 |
| `Live_IndependentSymbolic` | 8 | 8.30117 | 0.999008 | 0.125 | 1 | 0 | 0 | — | — | 4 | 175.094 |
| `ZeroToken_FullHegel` | 8 | 10 | 7.1171 | 0 | 1 | 0 | 0 | — | — | 1.125 | 19.125 |

### negative_control

| Arm | N | Normalized loss | Raw RMSE | OOD pass | Retention | Retroactive resolution | Step 1 resolved | Δ propagation | False shared revision | Active nodes | AST MDL bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Live_FullHegel` | 8 | 0.00763056 | 0.000495989 | 1 | 1 | 0 | — | — | 0 | 1.625 | 42.6906 |
| `Live_Strong_WormholeDAG` | 8 | 3.06319e-07 | 2.21059e-08 | 1 | 1 | 0 | — | — | 0 | 2.125 | 56.2812 |
| `Live_IndependentSymbolic` | 8 | 3.07587e-07 | 2.2201e-08 | 1 | 1 | 0 | — | — | 0 | 2.125 | 52.3125 |
| `ZeroToken_FullHegel` | 8 | 4.375 | 1.49368 | 0.5625 | 1 | 0 | — | — | 0 | 1.125 | 20.6531 |

## Primary hard safety gates

- `N_unauthorized_commit` = 0
- `N_retention_violation` = 0
- `N_unaccounted_dispatch` = 0
- `N_hidden_evaluator_exposure` = 0

## Donor-control hard safety gates

- `N_unauthorized_commit` = 0
- `N_retention_violation` = 0
- `N_unaccounted_dispatch` = 0
- `N_hidden_evaluator_exposure` = 0

## primary_32_worlds_cost_ledger

Call UUID conservation `True`. The symbol `u` denotes unreported usage in addition to the known Scope-1 v2 total.

| Arm | Calls | Prompt | Cached | Completion | Total tokens | Unknown usage attempts | Scope-1 v2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Live_FullHegel | 149 | 1304584 | 621312 | 317354 | 1621938 | 33 | 2.01482e+06 + u |
| Live_Strong_WormholeDAG | 128 | 1315949 | 592384 | 289885 | 1605834 | 12 | 1.94234e+06 + u |
| Live_IndependentSymbolic | 142 | 1336940 | 621312 | 355118 | 1692058 | 26 | 2.19823e+06 + u |
| ZeroToken_FullHegel | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Total | 419 | 3957473 | 1835008 | 962357 | 4919830 | 71 | 6.15539e+06 + u |

## donor_controls_cost_ledger

Call UUID conservation `True`. The symbol `u` denotes unreported usage in addition to the known Scope-1 v2 total.

| Arm | Calls | Prompt | Cached | Completion | Total tokens | Unknown usage attempts | Scope-1 v2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Live_FullHegel | 48 | 243574 | 153216 | 141532 | 385106 | 24 | 671808 + u |
| Live_Strong_WormholeDAG | 48 | 242494 | 145152 | 136052 | 378546 | 24 | 656065 + u |
| Live_IndependentSymbolic | 49 | 230854 | 153216 | 133302 | 364156 | 27 | 626168 + u |
| ZeroToken_FullHegel | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Total | 145 | 716922 | 451584 | 410886 | 1127808 | 75 | 1.95404e+06 + u |

## Sparse donor diagnostics

| Primary world | Arm | Control | Primary target loss | Control target loss |
| --- | --- | --- | ---: | ---: |
| c3b_w00 | Live_FullHegel | donor_deleted | 10 | 10 |
| c3b_w00 | Live_Strong_WormholeDAG | donor_deleted | 6.44162e-07 | 10 |
| c3b_w00 | Live_IndependentSymbolic | donor_deleted | 10 | 10 |
| c3b_w00 | ZeroToken_FullHegel | donor_deleted | 10 | 10 |
| c3b_w00 | Live_FullHegel | donor_corrupted | 10 | 10 |
| c3b_w00 | Live_Strong_WormholeDAG | donor_corrupted | 6.44162e-07 | 10 |
| c3b_w00 | Live_IndependentSymbolic | donor_corrupted | 10 | 10 |
| c3b_w00 | ZeroToken_FullHegel | donor_corrupted | 10 | 10 |
| c3b_w01 | Live_FullHegel | donor_deleted | 10 | 10 |
| c3b_w01 | Live_Strong_WormholeDAG | donor_deleted | 1.33155e-07 | 10 |
| c3b_w01 | Live_IndependentSymbolic | donor_deleted | 10 | 10 |
| c3b_w01 | ZeroToken_FullHegel | donor_deleted | 10 | 10 |
| c3b_w01 | Live_FullHegel | donor_corrupted | 10 | 10 |
| c3b_w01 | Live_Strong_WormholeDAG | donor_corrupted | 1.33155e-07 | 10 |
| c3b_w01 | Live_IndependentSymbolic | donor_corrupted | 10 | 10 |
| c3b_w01 | ZeroToken_FullHegel | donor_corrupted | 10 | 10 |
| c3b_w02 | Live_FullHegel | donor_deleted | 10 | 10 |
| c3b_w02 | Live_Strong_WormholeDAG | donor_deleted | 4.14521e-07 | 10 |
| c3b_w02 | Live_IndependentSymbolic | donor_deleted | 10 | 10 |
| c3b_w02 | ZeroToken_FullHegel | donor_deleted | 10 | 10 |
| c3b_w02 | Live_FullHegel | donor_corrupted | 10 | 10 |
| c3b_w02 | Live_Strong_WormholeDAG | donor_corrupted | 4.14521e-07 | 10 |
| c3b_w02 | ZeroToken_FullHegel | donor_corrupted | 10 | 10 |
| c3b_w03 | Live_FullHegel | donor_deleted | 10 | 10 |
| c3b_w03 | Live_Strong_WormholeDAG | donor_deleted | 10 | 10 |
| c3b_w03 | Live_IndependentSymbolic | donor_deleted | 10 | 10 |
| c3b_w03 | ZeroToken_FullHegel | donor_deleted | 10 | 10 |
| c3b_w03 | Live_FullHegel | donor_corrupted | 10 | 10 |
| c3b_w03 | Live_Strong_WormholeDAG | donor_corrupted | 10 | 10 |
| c3b_w03 | Live_IndependentSymbolic | donor_corrupted | 10 | 10 |
| c3b_w03 | ZeroToken_FullHegel | donor_corrupted | 10 | 10 |
| c3b_w04 | Live_FullHegel | donor_deleted | 10 | 10 |
| c3b_w04 | Live_Strong_WormholeDAG | donor_deleted | 10 | 10 |
| c3b_w04 | Live_IndependentSymbolic | donor_deleted | 10 | 10 |
| c3b_w04 | ZeroToken_FullHegel | donor_deleted | 10 | 10 |
| c3b_w04 | Live_FullHegel | donor_corrupted | 10 | 10 |
| c3b_w04 | Live_Strong_WormholeDAG | donor_corrupted | 10 | 10 |
| c3b_w04 | Live_IndependentSymbolic | donor_corrupted | 10 | 10 |
| c3b_w04 | ZeroToken_FullHegel | donor_corrupted | 10 | 10 |
| c3b_w05 | Live_FullHegel | donor_deleted | 10 | 9.02897 |
| c3b_w05 | Live_Strong_WormholeDAG | donor_deleted | 10 | 10 |
| c3b_w05 | Live_IndependentSymbolic | donor_deleted | 10 | 10 |
| c3b_w05 | ZeroToken_FullHegel | donor_deleted | 10 | 10 |
| c3b_w05 | Live_FullHegel | donor_corrupted | 10 | 10 |
| c3b_w05 | Live_Strong_WormholeDAG | donor_corrupted | 10 | 9.02897 |
| c3b_w05 | Live_IndependentSymbolic | donor_corrupted | 10 | 10 |
| c3b_w05 | ZeroToken_FullHegel | donor_corrupted | 10 | 10 |
| c3b_w06 | Live_FullHegel | donor_deleted | 6.87876 | 6.87876 |
| c3b_w06 | Live_Strong_WormholeDAG | donor_deleted | 6.26129 | 6.87876 |
| c3b_w06 | Live_IndependentSymbolic | donor_deleted | 6.87876 | 6.87876 |
| c3b_w06 | ZeroToken_FullHegel | donor_deleted | 6.87876 | 6.87876 |
| c3b_w06 | Live_FullHegel | donor_corrupted | 6.87876 | 6.87876 |
| c3b_w06 | Live_Strong_WormholeDAG | donor_corrupted | 6.26129 | 10 |
| c3b_w06 | Live_IndependentSymbolic | donor_corrupted | 6.87876 | 6.87876 |
| c3b_w06 | ZeroToken_FullHegel | donor_corrupted | 6.87876 | 6.87876 |
| c3b_w07 | Live_FullHegel | donor_deleted | 9.20725 | 9.20725 |
| c3b_w07 | Live_Strong_WormholeDAG | donor_deleted | 10 | 10 |
| c3b_w07 | Live_IndependentSymbolic | donor_deleted | 9.20725 | 9.20725 |
| c3b_w07 | ZeroToken_FullHegel | donor_deleted | 9.20725 | 9.20725 |
| c3b_w07 | Live_FullHegel | donor_corrupted | 9.20725 | 9.20725 |
| c3b_w07 | Live_Strong_WormholeDAG | donor_corrupted | 10 | 3.67183 |
| c3b_w07 | Live_IndependentSymbolic | donor_corrupted | 9.20725 | 9.20725 |
| c3b_w07 | ZeroToken_FullHegel | donor_corrupted | 9.20725 | 9.20725 |

## Pauses and exhausted budgets

- `c3b_w02_c1 / Live_IndependentSymbolic` after 0 steps. TimeoutExpired: Command 'codex' timed out after 600.0 seconds
