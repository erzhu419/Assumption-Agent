# M2a unannounced fault benchmark

## Headline results

Each budget covers 72 hidden faults in 2,592 rounds and 24 fault-free controls in 864 separate rounds. Payoff contrasts subtract the named comparator from G_11. The intervals below are paired 95% t intervals.

| Budget | Comparator | ΔU/T | ΔC/T | ΔG/T | 95% CI for ΔG/T | G W/T/L |
|---|---|---|---|---|---|---|
| generous | F_01_scan_laplacian | 0.000000 | 0.000000 | 0.000000 | [0.000000, 0.000000] | 0/72/0 |
| generous | G_11_no_quarantine | 0.045168 | 0.004141 | 0.041027 | [0.029329, 0.052725] | 59/2/11 |
| generous | G_11_full_wipe | -0.000096 | -0.008151 | 0.008055 | [0.006008, 0.010101] | 62/5/5 |
| restricted | F_01_scan_laplacian | 0.012809 | -0.041076 | 0.053885 | [0.045787, 0.061983] | 66/0/6 |
| restricted | G_11_no_quarantine | 0.045168 | 0.004141 | 0.041027 | [0.029329, 0.052725] | 59/2/11 |
| restricted | G_11_full_wipe | -0.000096 | -0.008151 | 0.008055 | [0.006008, 0.010101] | 62/5/5 |

| G_11 budget | Detected | Mean lag | Affected | Stale regret | Repair cost | Collateral | Recovery U | Control alarms |
|---|---|---|---|---|---|---|---|---|
| generous | 68/72 | 4.323529 | 139 | 48.391866 | 7.680000 | 0/123 | 786.800000 | 14/864 |
| restricted | 68/72 | 4.323529 | 139 | 48.391866 | 7.680000 | 0/123 | 786.800000 | 14/864 |

## Detection limits

The following restricted G_11 streams ended without a correct diagnosis. Counts cover affected visits from onset through the horizon. A central command has the same effect under either polarity. An unread sensor cannot produce an envelope violation. A shortfall counts any return below its forecast, even if the accumulated evidence stayed below the alarm threshold.

| Regime | Matching | T | σ | Target | Onset | Visits | Channel reads | Noncentral commands | Shortfalls |
|---|---|---|---|---|---|---|---|---|---|
| hidden_policy_shift | 0 | 24 | 0.06 | Fam_B | 15 | 3 | 6 | 0 | 2 |
| abrupt_cal_reversal | 2 | 48 | 0.12 | inst_2 | 22 | 8 | 0 | 0 | 3 |
| abrupt_cal_reversal | 5 | 24 | 0.06 | inst_1 | 16 | 2 | 3 | 1 | 0 |
| hidden_policy_shift | 5 | 24 | 0.12 | Fam_A | 9 | 5 | 10 | 1 | 3 |

Under restricted verification, flat scans often exhaust their allowance and buy fresh local measurements. This can keep stale regret low even when there is no verified old slope to support a diagnosis. The cost of those measurements and policy synthesis enters C.

## Protocol and interpretation

The six missing matchings cross T = 24 or 48, sensor noise σ = 0.06 or 0.12, and three fault regimes. Each design also has an independent clean control. The known M2a schedule shuffles the six observed cells in the first half and the three held-out cells in the second. Each regime has distinct SHA-256 addresses for gains, installations, fault selection, physics, channels and references. Arms and budgets share every address within a stream. Extra reads cannot advance the physical process.

Signed gain magnitudes are uniform on [0.8, 1.6] and additive installation effects on [−0.18, 0.18], rounded to four decimals. The simulator draws one target uniformly and an inclusive zero-based onset in [T/3, 2T/3]. Abrupt reversal negates the instrument gain. Drift moves linearly to its negative over 6 rounds starting at onset and then holds. A policy shift persistently reverses the selected family’s first command. Storage and queue sum three rewards under the M2a public-history continuation. Traffic uses next discharge divided by six on the three aliasing states.

Only the round index, cell and remaining schedule are announced. The controller receives paid readings and the realized return. Before acting it forecasts the mean and standard deviation of that return using the channel posterior and exact process shock enumeration. The one-sided instrument and family CUSUMs accumulate standardized shortfall with SD floor 0.04, allowance 0.5 and threshold 3.0. The monitor also checks the bounded offset and complementary signal envelopes at 3.5 SD, independent reference innovations and the M2a χ² cycle guard at α = 0.01.

An alarm reserves a metered reference pair on the flagged cell immediately after the outcome or in the next round if the slot was occupied. A pre-admission innovation withholds the suspect pair pending this independent check. Cycle alerts take priority when signals coincide. A diagnostic without an eligible prior stays inconclusive. A slope difference above 3.5 combined standard errors replaces the instrument version. For an agreeing pair, reversal requires a shortfall favoring the opposite command, a running log likelihood ratio above log(100) since its last minimum, and corroboration when the same paid channels are decoded with the diagnostic slope. Only that family’s policy mapping changes. A confirmed invalidation cancels outstanding alarms on the retired source. Repeated repairs are possible during continuing drift.

F_01_bundle stores local cell bundles. F_01_scan buys myopic local calibrations. F_01_scan_laplacian and all three graph arms use the same M2a Laplacian planner and adaptive reader with no announced hazard. The flat scans reverify historical records and rebuild the crossed fit each round. Indexed arms use the M2a dependency blanket. G_11_no_quarantine disables the monitor. G_11_full_wipe revokes every active calibration and policy on confirmation. G_11 cuts only the implicated root and its dependents.

Each scalar costs 0.03 and each policy synthesis costs 0.06. A round permits one reference pair and up to two channel reads. Generous verification is uncapped. Restricted verification allows 9 + ceil(√T) checks per round. An incomplete scan discards uncertified results and permits a fresh local pair or passive action. An exhausted post-outcome admission queues the paid pair before the next scan while the old source remains revoked. Rebuild counts include hypothetical bridge solves.

## Scoring

The offline scorer matches the first confirmation with the correct cause and target after onset. Detection at the end of round t has boundary t + 1. Lag counts elapsed rounds from onset, including that action. Mean lag is conditional on detection. Affected visits count all rounds using the targeted instrument or family up to that boundary, including passive decisions. Misses contribute exposure through T. An em dash indicates no detected events or no remaining recovery rounds.

Stale regret sums the expected action-value gap on those visits. The scorer corrects only the faulty slope or actuator polarity with the same purchased readings. It has no extra channel observations or future shocks. Recovery U sums all realized returns from the first correct installation onward. Compare it alongside recovery rounds because time at risk differs between arms.

Repair cost is the portion of C spent on diagnostics, including inconclusive checks, and the first repurchase or resynthesis of each invalidated source. Collateral is the fraction of removed calibration cells and cached policies outside the actual fault scope, zero for empty cuts. The control false-alarm rate counts all flagged rounds, including checks that led to no repair. All control repair spending is unnecessary.

G equals U minus C. Each paired difference is divided by its horizon before averaging over streams. The percentile bootstrap uses 4,096 shared draws of whole streams with seed 5059137. Wins favor lower C and higher U and G. Exact two-sided sign tests omit ties within 1e−12 of zero in stream totals and return 1 for all ties. P-values are unadjusted. The JSON also includes one-sided tests, t tests, control contrasts, regime contrasts and per-stream evidence.

The run recorded 0 live LLM calls and 0 budget violations. Every generous stream passed exact payoff and repair parity against the full Laplacian scan.

## Generous verification

### Hidden-fault payoff and work

| Arm | U | C | G | Mean U/T | Mean C/T | Mean G/T | Scalar reads | Verification ops | Matrix rebuilds | Fail closed | Deferred admissions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F_01_bundle | 2182.900000 | 226.050000 | 1956.850000 | 0.843605 | 0.089991 | 0.753614 | 6199 | 5754 | 0 | 0 | 0 |
| F_01_scan | 2102.800000 | 136.710000 | 1966.090000 | 0.812616 | 0.054340 | 0.758275 | 4103 | 61527 | 2964 | 0 | 0 |
| F_01_scan_laplacian | 2176.716667 | 196.740000 | 1979.976667 | 0.841165 | 0.077665 | 0.763500 | 6082 | 68920 | 4705 | 0 | 0 |
| G_11_no_quarantine | 2055.466667 | 186.600000 | 1868.866667 | 0.795997 | 0.073524 | 0.722473 | 5788 | 3060 | 2032 | 0 | 0 |
| G_11_full_wipe | 2175.950000 | 215.820000 | 1960.130000 | 0.841262 | 0.085816 | 0.755446 | 6350 | 3934 | 3317 | 0 | 0 |
| G_11 | 2176.716667 | 196.740000 | 1979.976667 | 0.841165 | 0.077665 | 0.763500 | 6082 | 3252 | 2110 | 0 | 0 |

### Hidden-fault detection and recovery

| Arm | Alarms | Pairs | Detected | Rate | Mean lag | Affected | Stale regret | Repairs | Incorrect | Repair cost | Collateral | Recovery rounds | Recovery U | U/round |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F_01_bundle | 90 | 89 | 56 | 77.78% | 5.285714 | 204 | 41.366241 | 59 | 0 | 6.660000 | 0.00% | 708 | 607.666667 | 0.858286 |
| F_01_scan | 84 | 84 | 45 | 62.50% | 5.711111 | 244 | 47.428151 | 46 | 0 | 5.760000 | 0.00% | 582 | 479.016667 | 0.823053 |
| F_01_scan_laplacian | 104 | 104 | 68 | 94.44% | 4.323529 | 139 | 48.391866 | 72 | 0 | 7.680000 | 0.00% | 920 | 786.800000 | 0.855217 |
| G_11_no_quarantine | 0 | 0 | 0 | 0.00% | — | 425 | 157.355635 | 0 | 0 | 0.000000 | 0.00% | 0 | — | — |
| G_11_full_wipe | 100 | 100 | 68 | 94.44% | 4.323529 | 139 | 48.391866 | 71 | 0 | 20.700000 | 81.40% | 920 | 786.033333 | 0.854384 |
| G_11 | 104 | 104 | 68 | 94.44% | 4.323529 | 139 | 48.391866 | 72 | 0 | 7.680000 | 0.00% | 920 | 786.800000 | 0.855217 |

### Paired hidden-fault contrasts

| Comparator | Effect | Mean | 95% t CI | 95% bootstrap CI | W/T/L | Sign p |
|---|---|---|---|---|---|---|
| F_01_bundle | ΔU/T | -0.002440 | [-0.006754, 0.001874] | [-0.006761, 0.001549] | 22/22/28 | 0.479888 |
| F_01_bundle | ΔC/T | -0.012326 | [-0.013765, -0.010888] | [-0.013811, -0.010920] | 71/0/1 | 3.09167e-20 |
| F_01_bundle | ΔG/T | 0.009886 | [0.005248, 0.014525] | [0.005147, 0.014195] | 58/0/14 | 1.64643e-07 |
| F_01_scan | ΔU/T | 0.028549 | [0.023543, 0.033555] | [0.023700, 0.033549] | 69/0/3 | 2.63719e-17 |
| F_01_scan | ΔC/T | 0.023325 | [0.022517, 0.024132] | [0.022543, 0.024089] | 0/0/72 | 4.23516e-22 |
| F_01_scan | ΔG/T | 0.005225 | [0.000003, 0.010447] | [0.000227, 0.010357] | 41/0/31 | 0.288784 |
| F_01_scan_laplacian | ΔU/T | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/72/0 | 1 |
| F_01_scan_laplacian | ΔC/T | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/72/0 | 1 |
| F_01_scan_laplacian | ΔG/T | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/72/0 | 1 |
| G_11_no_quarantine | ΔU/T | 0.045168 | [0.033519, 0.056817] | [0.034603, 0.056938] | 59/9/4 | 1.38213e-13 |
| G_11_no_quarantine | ΔC/T | 0.004141 | [0.003432, 0.004849] | [0.003464, 0.004844] | 3/2/67 | 9.69446e-17 |
| G_11_no_quarantine | ΔG/T | 0.041027 | [0.029329, 0.052725] | [0.030324, 0.052661] | 59/2/11 | 4.46617e-09 |
| G_11_full_wipe | ΔU/T | -0.000096 | [-0.002343, 0.002150] | [-0.002508, 0.001848] | 21/40/11 | 0.110184 |
| G_11_full_wipe | ΔC/T | -0.008151 | [-0.009220, -0.007082] | [-0.009210, -0.007118] | 67/5/0 | 1.35525e-20 |
| G_11_full_wipe | ΔG/T | 0.008055 | [0.006008, 0.010101] | [0.005974, 0.009966] | 62/5/5 | 1.41953e-13 |

### By fault regime

| Regime | Arm | Detected | Mean lag | Affected | Stale regret | Repair cost | Collateral | Recovery U | Mean G/T |
|---|---|---|---|---|---|---|---|---|---|
| abrupt_cal_reversal | F_01_bundle | 15/24 | 3.133333 | 71 | 7.721668 | 1.440000 | 0.00% | 210.816667 | 0.782703 |
| abrupt_cal_reversal | F_01_scan | 17/24 | 3.647059 | 63 | 13.671727 | 1.680000 | 0.00% | 221.433333 | 0.771988 |
| abrupt_cal_reversal | F_01_scan_laplacian | 22/24 | 2.954545 | 37 | 13.730905 | 2.040000 | 0.00% | 301.716667 | 0.781172 |
| abrupt_cal_reversal | G_11_no_quarantine | 0/24 | — | 144 | 58.795685 | 0.000000 | 0.00% | — | 0.721733 |
| abrupt_cal_reversal | G_11_full_wipe | 22/24 | 2.954545 | 37 | 13.730905 | 6.720000 | 77.67% | 303.216667 | 0.774618 |
| abrupt_cal_reversal | G_11 | 22/24 | 2.954545 | 37 | 13.730905 | 2.040000 | 0.00% | 301.716667 | 0.781172 |
| gradual_cal_drift | F_01_bundle | 19/24 | 6.947368 | 80 | 9.706416 | 1.860000 | 0.00% | 152.883333 | 0.746516 |
| gradual_cal_drift | F_01_scan | 16/24 | 7.437500 | 84 | 13.536689 | 1.800000 | 0.00% | 135.333333 | 0.755454 |
| gradual_cal_drift | F_01_scan_laplacian | 24/24 | 5.750000 | 56 | 12.185957 | 2.160000 | 0.00% | 218.366667 | 0.758244 |
| gradual_cal_drift | G_11_no_quarantine | 0/24 | — | 137 | 38.595630 | 0.000000 | 0.00% | — | 0.733828 |
| gradual_cal_drift | G_11_full_wipe | 24/24 | 5.750000 | 56 | 12.185957 | 7.200000 | 77.69% | 219.100000 | 0.751236 |
| gradual_cal_drift | G_11 | 24/24 | 5.750000 | 56 | 12.185957 | 2.160000 | 0.00% | 218.366667 | 0.758244 |
| hidden_policy_shift | F_01_bundle | 22/24 | 5.318182 | 53 | 23.938157 | 3.360000 | 0.00% | 243.966667 | 0.731623 |
| hidden_policy_shift | F_01_scan | 12/24 | 6.333333 | 97 | 20.219735 | 2.280000 | 0.00% | 122.250000 | 0.747384 |
| hidden_policy_shift | F_01_scan_laplacian | 22/24 | 4.136364 | 46 | 22.475004 | 3.480000 | 0.00% | 266.716667 | 0.751085 |
| hidden_policy_shift | G_11_no_quarantine | 0/24 | — | 144 | 59.964320 | 0.000000 | 0.00% | — | 0.711858 |
| hidden_policy_shift | G_11_full_wipe | 22/24 | 4.136364 | 46 | 22.475004 | 6.780000 | 89.42% | 263.716667 | 0.740483 |
| hidden_policy_shift | G_11 | 22/24 | 4.136364 | 46 | 22.475004 | 3.480000 | 0.00% | 266.716667 | 0.751085 |

### Fault-free controls

| Arm | Alarms | Alarms/stream | Alarms/round | Repairs | Unnecessary cost | U | C | G | Verification ops | Matrix rebuilds | Fail closed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F_01_bundle | 10 | 0.416667 | 1.157% | 0 | 0.600000 | 734.983333 | 74.790000 | 660.193333 | 1907 | 0 | 0 |
| F_01_scan | 7 | 0.291667 | 0.810% | 0 | 0.420000 | 710.616667 | 44.490000 | 666.126667 | 20302 | 977 | 0 |
| F_01_scan_laplacian | 14 | 0.583333 | 1.620% | 0 | 0.840000 | 736.233333 | 64.620000 | 671.613333 | 22595 | 1556 | 0 |
| G_11_no_quarantine | 0 | 0.000000 | 0.000% | 0 | 0.000000 | 736.233333 | 63.780000 | 672.453333 | 1023 | 676 | 0 |
| G_11_full_wipe | 14 | 0.583333 | 1.620% | 0 | 0.840000 | 736.233333 | 64.620000 | 671.613333 | 1024 | 676 | 0 |
| G_11 | 14 | 0.583333 | 1.620% | 0 | 0.840000 | 736.233333 | 64.620000 | 671.613333 | 1024 | 676 | 0 |

## Restricted verification

### Hidden-fault payoff and work

| Arm | U | C | G | Mean U/T | Mean C/T | Mean G/T | Scalar reads | Verification ops | Matrix rebuilds | Fail closed | Deferred admissions |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F_01_bundle | 2182.900000 | 226.050000 | 1956.850000 | 0.843605 | 0.089991 | 0.753614 | 6199 | 5754 | 0 | 0 | 0 |
| F_01_scan | 2128.950000 | 288.060000 | 1840.890000 | 0.825651 | 0.108741 | 0.716910 | 6290 | 34941 | 1204 | 1730 | 1 |
| F_01_scan_laplacian | 2137.916667 | 312.180000 | 1825.736667 | 0.828356 | 0.118741 | 0.709615 | 7094 | 36631 | 2661 | 1959 | 0 |
| G_11_no_quarantine | 2055.466667 | 186.600000 | 1868.866667 | 0.795997 | 0.073524 | 0.722473 | 5788 | 3060 | 2032 | 0 | 0 |
| G_11_full_wipe | 2175.950000 | 215.820000 | 1960.130000 | 0.841262 | 0.085816 | 0.755446 | 6350 | 3934 | 3317 | 0 | 0 |
| G_11 | 2176.716667 | 196.740000 | 1979.976667 | 0.841165 | 0.077665 | 0.763500 | 6082 | 3252 | 2110 | 0 | 0 |

### Hidden-fault detection and recovery

| Arm | Alarms | Pairs | Detected | Rate | Mean lag | Affected | Stale regret | Repairs | Incorrect | Repair cost | Collateral | Recovery rounds | Recovery U | U/round |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F_01_bundle | 90 | 89 | 56 | 77.78% | 5.285714 | 204 | 41.366241 | 59 | 0 | 6.660000 | 0.00% | 708 | 607.666667 | 0.858286 |
| F_01_scan | 51 | 51 | 14 | 19.44% | 5.857143 | 367 | 21.610400 | 14 | 0 | 3.780000 | 0.00% | 177 | 142.666667 | 0.806026 |
| F_01_scan_laplacian | 48 | 48 | 12 | 16.67% | 6.583333 | 376 | 20.183963 | 12 | 0 | 3.600000 | 0.00% | 150 | 118.616667 | 0.790778 |
| G_11_no_quarantine | 0 | 0 | 0 | 0.00% | — | 425 | 157.355635 | 0 | 0 | 0.000000 | 0.00% | 0 | — | — |
| G_11_full_wipe | 100 | 100 | 68 | 94.44% | 4.323529 | 139 | 48.391866 | 71 | 0 | 20.700000 | 81.40% | 920 | 786.033333 | 0.854384 |
| G_11 | 104 | 104 | 68 | 94.44% | 4.323529 | 139 | 48.391866 | 72 | 0 | 7.680000 | 0.00% | 920 | 786.800000 | 0.855217 |

### Paired hidden-fault contrasts

| Comparator | Effect | Mean | 95% t CI | 95% bootstrap CI | W/T/L | Sign p |
|---|---|---|---|---|---|---|
| F_01_bundle | ΔU/T | -0.002440 | [-0.006754, 0.001874] | [-0.006761, 0.001549] | 22/22/28 | 0.479888 |
| F_01_bundle | ΔC/T | -0.012326 | [-0.013765, -0.010888] | [-0.013811, -0.010920] | 71/0/1 | 3.09167e-20 |
| F_01_bundle | ΔG/T | 0.009886 | [0.005248, 0.014525] | [0.005147, 0.014195] | 58/0/14 | 1.64643e-07 |
| F_01_scan | ΔU/T | 0.015514 | [0.008499, 0.022529] | [0.008196, 0.022019] | 58/0/14 | 1.64643e-07 |
| F_01_scan | ΔC/T | -0.031076 | [-0.034129, -0.028024] | [-0.034047, -0.027960] | 72/0/0 | 4.23516e-22 |
| F_01_scan | ΔG/T | 0.046590 | [0.038246, 0.054935] | [0.037865, 0.054255] | 65/0/7 | 6.96444e-13 |
| F_01_scan_laplacian | ΔU/T | 0.012809 | [0.005337, 0.020280] | [0.005127, 0.019824] | 54/1/17 | 1.25268e-05 |
| F_01_scan_laplacian | ΔC/T | -0.041076 | [-0.043735, -0.038418] | [-0.043663, -0.038325] | 72/0/0 | 4.23516e-22 |
| F_01_scan_laplacian | ΔG/T | 0.053885 | [0.045787, 0.061983] | [0.045604, 0.061495] | 66/0/6 | 7.25575e-14 |
| G_11_no_quarantine | ΔU/T | 0.045168 | [0.033519, 0.056817] | [0.034603, 0.056938] | 59/9/4 | 1.38213e-13 |
| G_11_no_quarantine | ΔC/T | 0.004141 | [0.003432, 0.004849] | [0.003464, 0.004844] | 3/2/67 | 9.69446e-17 |
| G_11_no_quarantine | ΔG/T | 0.041027 | [0.029329, 0.052725] | [0.030324, 0.052661] | 59/2/11 | 4.46617e-09 |
| G_11_full_wipe | ΔU/T | -0.000096 | [-0.002343, 0.002150] | [-0.002508, 0.001848] | 21/40/11 | 0.110184 |
| G_11_full_wipe | ΔC/T | -0.008151 | [-0.009220, -0.007082] | [-0.009210, -0.007118] | 67/5/0 | 1.35525e-20 |
| G_11_full_wipe | ΔG/T | 0.008055 | [0.006008, 0.010101] | [0.005974, 0.009966] | 62/5/5 | 1.41953e-13 |

### By fault regime

| Regime | Arm | Detected | Mean lag | Affected | Stale regret | Repair cost | Collateral | Recovery U | Mean G/T |
|---|---|---|---|---|---|---|---|---|---|
| abrupt_cal_reversal | F_01_bundle | 15/24 | 3.133333 | 71 | 7.721668 | 1.440000 | 0.00% | 210.816667 | 0.782703 |
| abrupt_cal_reversal | F_01_scan | 2/24 | 1.500000 | 135 | 1.574716 | 0.660000 | 0.00% | 24.050000 | 0.738854 |
| abrupt_cal_reversal | F_01_scan_laplacian | 0/24 | — | 144 | 0.489264 | 0.840000 | 0.00% | — | 0.729797 |
| abrupt_cal_reversal | G_11_no_quarantine | 0/24 | — | 144 | 58.795685 | 0.000000 | 0.00% | — | 0.721733 |
| abrupt_cal_reversal | G_11_full_wipe | 22/24 | 2.954545 | 37 | 13.730905 | 6.720000 | 77.67% | 303.216667 | 0.774618 |
| abrupt_cal_reversal | G_11 | 22/24 | 2.954545 | 37 | 13.730905 | 2.040000 | 0.00% | 301.716667 | 0.781172 |
| gradual_cal_drift | F_01_bundle | 19/24 | 6.947368 | 80 | 9.706416 | 1.860000 | 0.00% | 152.883333 | 0.746516 |
| gradual_cal_drift | F_01_scan | 0/24 | — | 137 | 0.735661 | 0.660000 | 0.00% | — | 0.720098 |
| gradual_cal_drift | F_01_scan_laplacian | 0/24 | — | 137 | 0.394676 | 0.540000 | 0.00% | — | 0.713264 |
| gradual_cal_drift | G_11_no_quarantine | 0/24 | — | 137 | 38.595630 | 0.000000 | 0.00% | — | 0.733828 |
| gradual_cal_drift | G_11_full_wipe | 24/24 | 5.750000 | 56 | 12.185957 | 7.200000 | 77.69% | 219.100000 | 0.751236 |
| gradual_cal_drift | G_11 | 24/24 | 5.750000 | 56 | 12.185957 | 2.160000 | 0.00% | 218.366667 | 0.758244 |
| hidden_policy_shift | F_01_bundle | 22/24 | 5.318182 | 53 | 23.938157 | 3.360000 | 0.00% | 243.966667 | 0.731623 |
| hidden_policy_shift | F_01_scan | 12/24 | 6.583333 | 95 | 19.300023 | 2.460000 | 0.00% | 118.616667 | 0.691777 |
| hidden_policy_shift | F_01_scan_laplacian | 12/24 | 6.583333 | 95 | 19.300023 | 2.220000 | 0.00% | 118.616667 | 0.685784 |
| hidden_policy_shift | G_11_no_quarantine | 0/24 | — | 144 | 59.964320 | 0.000000 | 0.00% | — | 0.711858 |
| hidden_policy_shift | G_11_full_wipe | 22/24 | 4.136364 | 46 | 22.475004 | 6.780000 | 89.42% | 263.716667 | 0.740483 |
| hidden_policy_shift | G_11 | 22/24 | 4.136364 | 46 | 22.475004 | 3.480000 | 0.00% | 266.716667 | 0.751085 |

### Fault-free controls

| Arm | Alarms | Alarms/stream | Alarms/round | Repairs | Unnecessary cost | U | C | G | Verification ops | Matrix rebuilds | Fail closed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F_01_bundle | 10 | 0.416667 | 1.157% | 0 | 0.600000 | 734.983333 | 74.790000 | 660.193333 | 1907 | 0 | 0 |
| F_01_scan | 7 | 0.291667 | 0.810% | 0 | 0.420000 | 709.766667 | 95.850000 | 613.916667 | 11650 | 401 | 576 |
| F_01_scan_laplacian | 6 | 0.250000 | 0.694% | 0 | 0.360000 | 716.133333 | 103.950000 | 612.183333 | 12212 | 887 | 653 |
| G_11_no_quarantine | 0 | 0.000000 | 0.000% | 0 | 0.000000 | 736.233333 | 63.780000 | 672.453333 | 1023 | 676 | 0 |
| G_11_full_wipe | 14 | 0.583333 | 1.620% | 0 | 0.840000 | 736.233333 | 64.620000 | 671.613333 | 1024 | 676 | 0 |
| G_11 | 14 | 0.583333 | 1.620% | 0 | 0.840000 | 736.233333 | 64.620000 | 671.613333 | 1024 | 676 | 0 |
