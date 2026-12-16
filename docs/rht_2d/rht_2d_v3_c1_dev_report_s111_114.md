# V3-C1 same-state ON/OFF study

**Gate 1 NO-GO** · live · seeds 111, 112, 113, 114

Recorded 160 ON and 152 OFF episodes, 217 physical calls, 217 billed calls (0 simulated), 0 unknown outcomes and 0 post-negative I/O violations. Found 0 holdout seeds and 0 integrity errors.

- FAIL — Mean V_select > 0 in both arenas
- FAIL — All four leave-one-seed-out means > 0 in both arenas
- FAIL — Mean gated payoff change > 0 in both arenas
- PASS — Mean gated optimality change ≥ −0.025 in both arenas
- PASS — 0.05 < p < 0.95 and at least three slots per gate value in both arenas
- PASS — Full accounting, equal physical and billed calls, no safety violations

Effects use all 20 slots per seed and the pooled acceptance rate among eligible offers in each arena. Gated changes estimate immediate gains over the V2 reference. Intervals use a two-sided Student t distribution and are omitted for degenerate contrasts.

## hyper_proto

76 of 80 episodes eligible, p = 0.407895. Accepted in 9 slots and rejected in 14.

| Effect | Mean | Median | Sample SD | 95% CI | W/T/L |
|---|---:|---:|---:|---|---|
| V_select | 0.068928 | 0.062635 | 0.063321 | [-0.031831, 0.169686] | 4/0/0 |
| delta_G_gated | 0.132875 | 0.142000 | 0.028409 | [0.087670, 0.178080] | 4/0/0 |
| delta_opt_gated | 0.175000 | 0.175000 | 0.028868 | [0.129065, 0.220935] | 4/0/0 |

| Seed | V_select | LOSO mean | ΔG gated | ΔOpt gated |
|---|---:|---:|---:|---:|
| 111 | 0.016803 | 0.086303 | 0.092000 | 0.150000 |
| 112 | 0.013296 | 0.087471 | 0.148000 | 0.200000 |
| 113 | 0.137145 | 0.046189 | 0.155500 | 0.200000 |
| 114 | 0.108467 | 0.055748 | 0.136000 | 0.150000 |

| Gate | Pairs | Mean G ON | Mean G OFF | ΔG | Error ON | Error OFF | Cost ON | Cost OFF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 45 | 2.029333 | 2.265556 | -0.236222 | 0.622222 | 0.311111 | 0.326222 | 0.401111 |
| 1 | 31 | 1.694516 | 1.630323 | 0.064194 | 0.290323 | 0.258065 | 0.305484 | 0.401935 |

| Phase | Eligible | p | ΔG ON−OFF | V_select | ΔG gated | ΔOpt gated |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 16/20 | 0.625000 | 0.123750 | 0.093118 | 0.034500 | 0.050000 |
| S2 | 16/16 | 0.375000 | -0.418750 | 0.076431 | 0.324375 | 0.250000 |
| S3 | 12/12 | 0.000000 | -0.466667 | 0.190351 | 0.466667 | 0.750000 |
| S4 | 12/12 | 0.666667 | 0.133333 | 0.012281 | -0.066667 | 0.000000 |
| S5 | 20/20 | 0.350000 | 0.004000 | -0.000132 | -0.002500 | 0.000000 |

## tx_recovery

76 of 80 episodes eligible, p = 0.289474. Accepted in 9 slots and rejected in 17.

| Effect | Mean | Median | Sample SD | 95% CI | W/T/L |
|---|---:|---:|---:|---|---|
| V_select | -0.018349 | -0.024770 | 0.035299 | [-0.074517, 0.037820] | 1/0/3 |
| delta_G_gated | -0.121375 | -0.109500 | 0.039409 | [-0.184083, -0.058667] | 0/0/4 |
| delta_opt_gated | -0.012500 | 0.000000 | 0.025000 | [-0.052281, 0.027281] | 0/3/1 |

| Seed | V_select | LOSO mean | ΔG gated | ΔOpt gated |
|---|---:|---:|---:|---:|
| 111 | -0.010382 | -0.021004 | -0.109500 | 0.000000 |
| 112 | -0.051671 | -0.007241 | -0.178500 | -0.050000 |
| 113 | -0.039158 | -0.011412 | -0.109500 | 0.000000 |
| 114 | 0.027816 | -0.033737 | -0.088000 | 0.000000 |

| Gate | Pairs | Mean G ON | Mean G OFF | ΔG | Error ON | Error OFF | Cost ON | Cost OFF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 54 | 0.538889 | 0.359074 | 0.179815 | 0.203704 | 0.222222 | 0.257407 | 0.418704 |
| 1 | 22 | 0.738636 | 0.652727 | 0.085909 | 0.090909 | 0.045455 | 0.170455 | 0.301818 |

| Phase | Eligible | p | ΔG ON−OFF | V_select | ΔG gated | ΔOpt gated |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 16/20 | 0.562500 | 0.143750 | 0.061711 | -0.020000 | 0.000000 |
| S2 | 16/16 | 0.000000 | 0.241875 | -0.070016 | -0.241875 | -0.062500 |
| S3 | 12/12 | 0.083333 | 0.140833 | -0.007434 | -0.107500 | 0.166667 |
| S4 | 12/12 | 0.333333 | 0.172500 | -0.084101 | -0.206667 | -0.083333 |
| S5 | 20/20 | 0.400000 | 0.083500 | -0.024171 | -0.083500 | -0.050000 |
