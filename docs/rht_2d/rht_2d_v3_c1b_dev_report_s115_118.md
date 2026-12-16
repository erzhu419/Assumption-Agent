# V3-C1b same-state ON/OFF study

**Gate 1b NO-GO** · live · seeds 115, 116, 117, 118

Recorded 160 ON and 152 OFF episodes, 242 physical calls, 242 billed calls (0 simulated), 0 unknown outcomes and 0 post-negative I/O violations. Found 0 holdout seeds and 0 integrity errors.

Regime A is hyper_proto and regime B is tx_recovery.

| Gate 1b criterion | Result |
|---|---|
| A · Mean V_select and all four LOSO means > 0 | PASS |
| A · Mean ΔG gated > 0 and mean ΔOpt gated ≥ 0 | PASS |
| A · 0.05 < p < 0.95 and at least three slots per gate value | PASS |
| p(B) − p(A) > 0.20 | FAIL |
| B · Mean ΔG gated ≥ −0.025 and mean ΔOpt gated ≥ −0.015 | FAIL |
| B · Mean gain over V3-C1 > 0.05 and all four gains > 0 | FAIL |
| Pooled mean ΔG gated > 0.03, all four gains > 0 and mean ΔOpt gated > 0 | FAIL |
| Full accounting, equal physical and billed calls, no safety violations, domain-agnostic sources and shuffle invariance | PASS |

## Pooled effects and paired gains over V3-C1

Pooled effects use 40 episodes per matched seed. Each gain compares V3-C1b with the V3-C1 shadow on the same 20 episodes in one arena.

| Seed | Pooled ΔG gated | Pooled ΔOpt gated | hyper_proto ΔG vs V3-C1 | tx_recovery ΔG vs V3-C1 |
|---|---:|---:|---:|---:|
| 115 | -0.046000 | 0.075000 | 0.000000 | 0.069500 |
| 116 | -0.015250 | 0.075000 | 0.000000 | -0.035000 |
| 117 | -0.016500 | 0.050000 | 0.000000 | 0.085000 |
| 118 | -0.012000 | 0.050000 | 0.000000 | 0.055500 |
| Mean | -0.022437 | 0.062500 | 0.000000 | 0.043750 |

## Legacy Gate 1 NO-GO

- PASS — Mean V_select > 0 in both arenas
- FAIL — All four leave-one-seed-out means > 0 in both arenas
- FAIL — Mean gated payoff change > 0 in both arenas
- PASS — Mean gated optimality change ≥ −0.025 in both arenas
- PASS — 0.05 < p < 0.95 and at least three slots per gate value in both arenas
- PASS — Full accounting, equal physical and billed calls, no safety violations

Effects use all 20 slots per seed and the pooled acceptance rate among eligible offers in each arena. Gated changes estimate immediate gains over the V2 reference. Intervals use a two-sided Student t distribution and are omitted for degenerate contrasts.

## hyper_proto

76 of 80 episodes eligible, p = 0.421053. Accepted in 9 slots and rejected in 12.

| Effect | Mean | Median | Sample SD | 95% CI | W/T/L |
|---|---:|---:|---:|---|---|
| V_select | 0.029776 | 0.029605 | 0.019781 | [-0.001700, 0.061253] | 4/0/0 |
| delta_G_gated | 0.011250 | -0.000500 | 0.061333 | [-0.086345, 0.108845] | 2/0/2 |
| delta_opt_gated | 0.100000 | 0.100000 | 0.040825 | [0.035039, 0.164961] | 4/0/0 |

| Seed | V_select | LOSO mean | ΔG gated | ΔOpt gated |
|---|---:|---:|---:|---:|
| 115 | 0.050947 | 0.022719 | -0.049500 | 0.050000 |
| 116 | 0.008947 | 0.036719 | 0.095500 | 0.150000 |
| 117 | 0.041684 | 0.025807 | -0.011000 | 0.100000 |
| 118 | 0.017526 | 0.033860 | 0.010000 | 0.100000 |

| Gate | Pairs | Mean G ON | Mean G OFF | ΔG | Error ON | Error OFF | Cost ON | Cost OFF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 44 | 2.347045 | 2.367500 | -0.020455 | 0.454545 | 0.272727 | 0.312045 | 0.450682 |
| 1 | 32 | 1.939062 | 1.830938 | 0.108125 | 0.187500 | 0.125000 | 0.279687 | 0.450313 |

| Phase | Eligible | p | ΔG ON−OFF | V_select | ΔG gated | ΔOpt gated |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 16/20 | 0.750000 | 0.494375 | 0.124474 | -0.104500 | -0.050000 |
| S2 | 16/16 | 0.500000 | -0.526875 | -0.003783 | 0.301250 | 0.250000 |
| S3 | 12/12 | 0.000000 | 0.166667 | -0.070175 | -0.166667 | 0.333333 |
| S4 | 12/12 | 0.583333 | 0.230000 | 0.004825 | -0.128333 | 0.000000 |
| S5 | 20/20 | 0.250000 | -0.084000 | 0.036868 | 0.085500 | 0.050000 |

## tx_recovery

76 of 80 episodes eligible, p = 0.552632. Accepted in 18 slots and rejected in 15.

| Effect | Mean | Median | Sample SD | 95% CI | W/T/L |
|---|---:|---:|---:|---|---|
| V_select | 0.002984 | 0.021211 | 0.066220 | [-0.102388, 0.108355] | 3/0/1 |
| delta_G_gated | -0.056125 | -0.038250 | 0.047336 | [-0.131448, 0.019198] | 0/0/4 |
| delta_opt_gated | 0.025000 | 0.000000 | 0.050000 | [-0.054561, 0.104561] | 1/3/0 |

| Seed | V_select | LOSO mean | ΔG gated | ΔOpt gated |
|---|---:|---:|---:|---:|
| 115 | 0.016553 | -0.001539 | -0.042500 | 0.100000 |
| 116 | -0.092000 | 0.034645 | -0.126000 | 0.000000 |
| 117 | 0.025868 | -0.004645 | -0.022000 | 0.000000 |
| 118 | 0.061513 | -0.016526 | -0.034000 | 0.000000 |

| Gate | Pairs | Mean G ON | Mean G OFF | ΔG | Error ON | Error OFF | Cost ON | Cost OFF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 34 | 0.413824 | 0.281765 | 0.132059 | 0.352941 | 0.294118 | 0.233235 | 0.424118 |
| 1 | 42 | 0.492381 | 0.347619 | 0.144762 | 0.238095 | 0.238095 | 0.269524 | 0.414286 |

| Phase | Eligible | p | ΔG ON−OFF | V_select | ΔG gated | ΔOpt gated |
|---|---:|---:|---:|---:|---:|---:|
| S1 | 16/20 | 0.812500 | 0.243125 | 0.072013 | -0.015000 | 0.000000 |
| S2 | 16/16 | 0.437500 | 0.096875 | 0.038964 | -0.004375 | 0.125000 |
| S3 | 12/12 | 0.333333 | 0.207500 | -0.105504 | -0.198333 | 0.000000 |
| S4 | 12/12 | 0.333333 | -0.030000 | -0.008421 | 0.005000 | 0.166667 |
| S5 | 20/20 | 0.700000 | 0.150000 | -0.022895 | -0.090000 | -0.100000 |
