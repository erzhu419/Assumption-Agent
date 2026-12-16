# M2c paired hidden faults

Each budget covers 72 unannounced faults, 72 announced counterparts and 24 distinct clean controls. The three regimes share each of 24 roots. M4 is G_11. G is realized utility U minus paid cost C. Higher G is better.

## Clean development

This replay selects POLICY_ODDS = 300 on 60 separate roots (clean_dev/0..59). Each has 36 rounds under restricted verification, with 5 roots per matching and noise level. We take the lowest candidate for which both arms install a false repair on at most 2.00% of streams. All other thresholds stay fixed. The replay runs before evaluation and does not establish how the threshold was chosen in earlier runs.

### Development false repairs

| Policy odds | Arm | Streams repaired | Repair/stream |
| --- | --- | --- | --- |
| 100 | M4_targeted_repair | 2/60 | 3.33% |
| 100 | G_11_mech_evsi | 1/60 | 1.67% |
| 300 | M4_targeted_repair | 1/60 | 1.67% |
| 300 | G_11_mech_evsi | 1/60 | 1.67% |

## Clean calibration

The stress run uses independent counter roots clean_cal/0 through clean_cal/299, 36 rounds each, restricted verification, and 25 roots per matching and noise level. All 10,800 rounds enter the round rates. Each stream counts once for the stream rates even when a repair recurs. The upper limit is the exact one-sided 95% Clopper–Pearson bound on the probability of at least one false installation.

### 300 fresh clean streams

| Arm | Alarm rounds | Alarm/round | Streams flagged | Alarm/stream | Repair rounds | Repair/round | Streams repaired | Repair/stream | 95% upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M4_targeted_repair | 139 | 1.29% | 103 | 34.33% | 1 | 0.01% | 1 | 0.33% | 1.57% |
| G_11_mech_evsi | 285 | 2.64% | 172 | 57.33% | 0 | 0.00% | 0 | 0.00% | 0.99% |

## Generous verification

### Payoff and work over hidden faults

| Arm | U | C | G | Mean G/T | Reads | Verification ops | Max/round | Matrix rebuilds | Failed closed | Deferred |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F_01_bundle | 2149.50000 | 226.80000 | 1922.70000 | 0.73836 | 6228 | 5784 | 3 | 0 | 0 | 0 |
| F_01_scan | 2132.03333 | 191.70000 | 1940.33333 | 0.74663 | 5912 | 67725 | 58 | 3218 | 0 | 0 |
| F_01_scan_laplacian | 2138.38333 | 196.11000 | 1942.27333 | 0.74767 | 6059 | 69082 | 59 | 4869 | 0 | 0 |
| F_01_inc_local | 2132.03333 | 191.70000 | 1940.33333 | 0.74663 | 5912 | 3122 | 2 | 663 | 0 | 0 |
| F_01_inc_laplacian | 2138.38333 | 196.11000 | 1942.27333 | 0.74767 | 6059 | 3153 | 2 | 2273 | 0 | 0 |
| M0_no_monitor | 2007.63333 | 185.28000 | 1822.35333 | 0.70785 | 5744 | 3060 | 2 | 2195 | 0 | 0 |
| M1_diagnose_only | 2002.18333 | 202.38000 | 1799.80333 | 0.70000 | 6314 | 3058 | 2 | 2193 | 0 | 0 |
| M2_targeted_invalidate_only | 2129.20000 | 190.59000 | 1938.61000 | 0.74652 | 5921 | 3227 | 4 | 2378 | 0 | 0 |
| M3_full_wipe | 2136.46667 | 214.89000 | 1921.57667 | 0.73930 | 6313 | 3978 | 13 | 3391 | 0 | 0 |
| M4_targeted_repair | 2138.38333 | 196.11000 | 1942.27333 | 0.74767 | 6059 | 3272 | 5 | 2273 | 0 | 0 |
| G_11_mech_evsi | 2151.08333 | 197.64000 | 1953.44333 | 0.75234 | 6112 | 3273 | 5 | 2305 | 0 | 0 |

### Detection

| Arm | Alarms | EVSI triggers | Pairs | Detected | Rate | Conditional lag | Restricted mean time | Correct diagnoses | Attribution |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F_01_bundle | 85 | 0 | 85 | 57/72 | 79.17% | 4.82456 | 7.13889 | 59/59 | 100.00% |
| F_01_scan | 100 | 0 | 100 | 68/72 | 94.44% | 4.79412 | 4.98611 | 72/72 | 100.00% |
| F_01_scan_laplacian | 101 | 0 | 100 | 68/72 | 94.44% | 4.55882 | 4.76389 | 72/72 | 100.00% |
| F_01_inc_local | 100 | 0 | 100 | 68/72 | 94.44% | 4.79412 | 4.98611 | 72/72 | 100.00% |
| F_01_inc_laplacian | 101 | 0 | 100 | 68/72 | 94.44% | 4.55882 | 4.76389 | 72/72 | 100.00% |
| M0_no_monitor | 0 | 0 | 0 | 0/72 | 0.00% | — | 18.45833 | 0/0 | — |
| M1_diagnose_only | 286 | 0 | 286 | 68/72 | 94.44% | 4.55882 | 4.76389 | 263/263 | 100.00% |
| M2_targeted_invalidate_only | 91 | 0 | 90 | 68/72 | 94.44% | 4.55882 | 4.76389 | 68/68 | 100.00% |
| M3_full_wipe | 92 | 0 | 91 | 68/72 | 94.44% | 4.55882 | 4.76389 | 71/72 | 98.61% |
| M4_targeted_repair | 101 | 0 | 100 | 68/72 | 94.44% | 4.55882 | 4.76389 | 72/72 | 100.00% |
| G_11_mech_evsi | 149 | 149 | 148 | 67/72 | 93.06% | 4.08955 | 4.40278 | 72/72 | 100.00% |

### Recovery

| Arm | Successful streams | Valid installs | Recurrence | Regret before | Full regret | Retention | Collateral | Repair spend | Recovery U | Recovery rounds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F_01_bundle | 72.22% | 53/59 | 1.75% | 43.25129 | 44.11180 | 100.00% | 0.00% | 6.42000 | 582.45000 | 695 |
| F_01_scan | 87.50% | 64/72 | 1.47% | 51.00675 | 54.56936 | 100.00% | 0.00% | 7.62000 | 716.80000 | 858 |
| F_01_scan_laplacian | 87.50% | 64/72 | 1.47% | 48.99485 | 53.14899 | 100.00% | 0.00% | 7.62000 | 731.08333 | 875 |
| F_01_inc_local | 87.50% | 64/72 | 1.47% | 51.00675 | 54.56936 | 100.00% | 0.00% | 7.62000 | 716.80000 | 858 |
| F_01_inc_laplacian | 87.50% | 64/72 | 1.47% | 48.99485 | 53.14899 | 100.00% | 0.00% | 7.62000 | 731.08333 | 875 |
| M0_no_monitor | 0.00% | 0/0 | — | 164.95566 | 164.95566 | 100.00% | 0.00% | 0.00000 | 0.00000 | 0 |
| M1_diagnose_only | 0.00% | 0/0 | 0.00% | 48.99485 | 172.31919 | 100.00% | 0.00% | 17.16000 | 0.00000 | 0 |
| M2_targeted_invalidate_only | 0.00% | 0/0 | 0.00% | 48.99485 | 49.73070 | 100.00% | 0.00% | 5.82000 | 0.00000 | 0 |
| M3_full_wipe | 86.11% | 63/72 | 1.47% | 48.99485 | 51.05484 | 0.00% | 81.90% | 22.02000 | 710.01667 | 853 |
| M4_targeted_repair | 87.50% | 64/72 | 1.47% | 48.99485 | 53.14899 | 100.00% | 0.00% | 7.62000 | 731.08333 | 875 |
| G_11_mech_evsi | 90.28% | 67/72 | 0.00% | 41.87454 | 43.99749 | 100.00% | 0.00% | 10.44000 | 818.96667 | 976 |

### Fault-specific difference in differences

| Arm A − arm B | Mean ΔG | 95% t CI | 95% bootstrap CI | W/T/L | One-sided sign p |
| --- | --- | --- | --- | --- | --- |
| M4_targeted_repair - M0_no_monitor | 1.68806 | [0.72539, 2.65072] | [0.86318, 2.61447] | 53/4/15 | 2.861e-06 |
| M4_targeted_repair - M3_full_wipe | 0.28745 | [0.12437, 0.45054] | [0.13761, 0.44598] | 55/7/10 | 0.00024414 |
| M4_targeted_repair - F_01_inc_local | 0.00181 | [-0.11373, 0.11734] | [-0.08813, 0.11870] | 15/36/21 | 0.86841 |
| G_11_mech_evsi - F_01_inc_local | 0.14569 | [-0.01990, 0.31129] | [0.00266, 0.31226] | 26/30/16 | 0.14314 |
| M4_targeted_repair - F_01_inc_laplacian | 0.00000 | [0.00000, 0.00000] | [0.00000, 0.00000] | 0/72/0 | 1 |

### Cost of hiddenness, announced minus hidden

| Arm | Mean ΔG | 95% t CI | 95% bootstrap CI | W/T/L | One-sided sign p |
| --- | --- | --- | --- | --- | --- |
| F_01_bundle | 0.63255 | [0.45638, 0.80871] | [0.47319, 0.79303] | 54/7/11 | 1.4901e-06 |
| F_01_scan | 0.72218 | [0.45705, 0.98731] | [0.51282, 0.99855] | 57/2/13 | 5.9605e-08 |
| F_01_scan_laplacian | 0.70611 | [0.50923, 0.90300] | [0.53488, 0.90394] | 58/2/12 | 5.9605e-08 |
| F_01_inc_local | 0.72218 | [0.45705, 0.98731] | [0.51282, 0.99855] | 57/2/13 | 5.9605e-08 |
| F_01_inc_laplacian | 0.70611 | [0.50923, 0.90300] | [0.53488, 0.90394] | 58/2/12 | 5.9605e-08 |
| M0_no_monitor | 2.10481 | [1.30886, 2.90077] | [1.41575, 2.86174] | 64/1/7 | 5.9605e-08 |
| M1_diagnose_only | 2.35690 | [1.54859, 3.16521] | [1.64982, 3.13091] | 65/0/7 | 5.9605e-08 |
| M2_targeted_invalidate_only | 0.74556 | [0.55071, 0.94040] | [0.57116, 0.93634] | 57/1/14 | 5.9605e-08 |
| M3_full_wipe | 0.64111 | [0.41754, 0.86468] | [0.44954, 0.86429] | 54/1/17 | 1.4901e-06 |
| M4_targeted_repair | 0.70611 | [0.50923, 0.90300] | [0.53488, 0.90394] | 58/2/12 | 5.9605e-08 |
| G_11_mech_evsi | 0.62083 | [0.43088, 0.81078] | [0.46030, 0.80855] | 55/3/14 | 1.4901e-06 |

### Replay of M4 alarm and diagnosis times

| Arm | Alarms | Pairs | Detected | G | M4 − arm per stream | Full regret | Retention | Collateral |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2_targeted_invalidate_only | 101 | 100 | 68 | 1937.52667 | 0.06593 | 49.73070 | 100.00% | 0.00% |
| M3_full_wipe | 101 | 100 | 68 | 1920.77667 | 0.29856 | 51.05484 | 0.00% | 81.87% |
| M4_targeted_repair | 101 | 100 | 68 | 1942.27333 | 0.00000 | 53.14899 | 100.00% | 0.00% |

### Hidden faults by regime

| Regime | Arm | G | EVSI triggers | Detected | Lag | Restricted mean time | Attribution | Successful streams | Full regret |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abrupt_cal_reversal | F_01_bundle | 645.79667 | 0 | 19/24 | 3.10526 | 5.91667 | 100.00% | 79.17% | 8.48705 |
| abrupt_cal_reversal | F_01_scan | 652.30333 | 0 | 22/24 | 3.50000 | 3.91667 | 100.00% | 91.67% | 12.14277 |
| abrupt_cal_reversal | F_01_scan_laplacian | 654.06000 | 0 | 22/24 | 3.04545 | 3.50000 | 100.00% | 91.67% | 10.28313 |
| abrupt_cal_reversal | F_01_inc_local | 652.30333 | 0 | 22/24 | 3.50000 | 3.91667 | 100.00% | 91.67% | 12.14277 |
| abrupt_cal_reversal | F_01_inc_laplacian | 654.06000 | 0 | 22/24 | 3.04545 | 3.50000 | 100.00% | 91.67% | 10.28313 |
| abrupt_cal_reversal | M0_no_monitor | 604.23667 | 0 | 0/24 | — | 18.45833 | — | 0.00% | 51.42727 |
| abrupt_cal_reversal | M1_diagnose_only | 594.81667 | 0 | 22/24 | 3.04545 | 3.50000 | 100.00% | 0.00% | 55.35194 |
| abrupt_cal_reversal | M2_targeted_invalidate_only | 654.01667 | 0 | 22/24 | 3.04545 | 3.50000 | 100.00% | 0.00% | 10.02634 |
| abrupt_cal_reversal | M3_full_wipe | 647.97000 | 0 | 22/24 | 3.04545 | 3.50000 | 100.00% | 91.67% | 10.02634 |
| abrupt_cal_reversal | M4_targeted_repair | 654.06000 | 0 | 22/24 | 3.04545 | 3.50000 | 100.00% | 91.67% | 10.28313 |
| abrupt_cal_reversal | G_11_mech_evsi | 660.84000 | 44 | 22/24 | 2.27273 | 2.79167 | 100.00% | 91.67% | 4.02102 |
| gradual_cal_drift | F_01_bundle | 645.34000 | 0 | 16/24 | 5.31250 | 9.37500 | 100.00% | 45.83% | 9.78909 |
| gradual_cal_drift | F_01_scan | 645.96000 | 0 | 23/24 | 5.00000 | 5.12500 | 100.00% | 75.00% | 16.46210 |
| gradual_cal_drift | F_01_scan_laplacian | 645.93333 | 0 | 23/24 | 4.95652 | 5.08333 | 100.00% | 75.00% | 15.95107 |
| gradual_cal_drift | F_01_inc_local | 645.96000 | 0 | 23/24 | 5.00000 | 5.12500 | 100.00% | 75.00% | 16.46210 |
| gradual_cal_drift | F_01_inc_laplacian | 645.93333 | 0 | 23/24 | 4.95652 | 5.08333 | 100.00% | 75.00% | 15.95107 |
| gradual_cal_drift | M0_no_monitor | 609.43667 | 0 | 0/24 | — | 18.45833 | — | 0.00% | 47.55558 |
| gradual_cal_drift | M1_diagnose_only | 601.10667 | 0 | 23/24 | 4.95652 | 5.08333 | 100.00% | 0.00% | 50.99439 |
| gradual_cal_drift | M2_targeted_invalidate_only | 649.44333 | 0 | 23/24 | 4.95652 | 5.08333 | 100.00% | 0.00% | 12.78957 |
| gradual_cal_drift | M3_full_wipe | 641.74667 | 0 | 23/24 | 4.95652 | 5.08333 | 96.30% | 70.83% | 14.11371 |
| gradual_cal_drift | M4_targeted_repair | 645.93333 | 0 | 23/24 | 4.95652 | 5.08333 | 100.00% | 75.00% | 15.95107 |
| gradual_cal_drift | G_11_mech_evsi | 651.36333 | 57 | 23/24 | 4.56522 | 4.70833 | 100.00% | 87.50% | 11.67366 |
| hidden_policy_shift | F_01_bundle | 631.56333 | 0 | 22/24 | 5.95455 | 6.12500 | 100.00% | 91.67% | 25.83566 |
| hidden_policy_shift | F_01_scan | 642.07000 | 0 | 23/24 | 5.82609 | 5.91667 | 100.00% | 95.83% | 25.96449 |
| hidden_policy_shift | F_01_scan_laplacian | 642.28000 | 0 | 23/24 | 5.60870 | 5.70833 | 100.00% | 95.83% | 26.91479 |
| hidden_policy_shift | F_01_inc_local | 642.07000 | 0 | 23/24 | 5.82609 | 5.91667 | 100.00% | 95.83% | 25.96449 |
| hidden_policy_shift | F_01_inc_laplacian | 642.28000 | 0 | 23/24 | 5.60870 | 5.70833 | 100.00% | 95.83% | 26.91479 |
| hidden_policy_shift | M0_no_monitor | 608.68000 | 0 | 0/24 | — | 18.45833 | — | 0.00% | 65.97281 |
| hidden_policy_shift | M1_diagnose_only | 603.88000 | 0 | 23/24 | 5.60870 | 5.70833 | 100.00% | 0.00% | 65.97285 |
| hidden_policy_shift | M2_targeted_invalidate_only | 635.15000 | 0 | 23/24 | 5.60870 | 5.70833 | 100.00% | 0.00% | 26.91479 |
| hidden_policy_shift | M3_full_wipe | 631.86000 | 0 | 23/24 | 5.60870 | 5.70833 | 100.00% | 95.83% | 26.91479 |
| hidden_policy_shift | M4_targeted_repair | 642.28000 | 0 | 23/24 | 5.60870 | 5.70833 | 100.00% | 95.83% | 26.91479 |
| hidden_policy_shift | G_11_mech_evsi | 641.24000 | 48 | 22/24 | 5.40909 | 5.70833 | 100.00% | 91.67% | 28.30281 |

### Interactions by regime

| Regime and contrast | Mean ΔG | 95% t CI | 95% bootstrap CI | W/T/L | One-sided sign p |
| --- | --- | --- | --- | --- | --- |
| abrupt_cal_reversal M4_targeted_repair - M0_no_monitor | 2.09847 | [0.84433, 3.35261] | [1.00653, 3.27773] | 19/2/3 | 0.00042772 |
| abrupt_cal_reversal M4_targeted_repair - M3_full_wipe | 0.25375 | [0.09978, 0.40772] | [0.11470, 0.40328] | 17/3/4 | 0.0035987 |
| abrupt_cal_reversal M4_targeted_repair - F_01_inc_local | 0.04806 | [-0.28811, 0.38422] | [-0.18795, 0.39865] | 6/8/10 | 0.89494 |
| abrupt_cal_reversal G_11_mech_evsi - F_01_inc_local | 0.31931 | [-0.08325, 0.72186] | [-0.01583, 0.73641] | 12/5/7 | 0.17964 |
| abrupt_cal_reversal M4_targeted_repair - F_01_inc_laplacian | 0.00000 | [0.00000, 0.00000] | [0.00000, 0.00000] | 0/24/0 | 1 |
| gradual_cal_drift M4_targeted_repair - M0_no_monitor | 1.54319 | [0.49883, 2.58756] | [0.62406, 2.53679] | 17/1/6 | 0.017345 |
| gradual_cal_drift M4_targeted_repair - M3_full_wipe | 0.17444 | [-0.04274, 0.39163] | [-0.04300, 0.37118] | 16/3/5 | 0.013302 |
| gradual_cal_drift M4_targeted_repair - F_01_inc_local | -0.02625 | [-0.12888, 0.07638] | [-0.12036, 0.06953] | 9/6/9 | 0.59274 |
| gradual_cal_drift G_11_mech_evsi - F_01_inc_local | 0.18875 | [-0.05321, 0.43071] | [-0.01531, 0.42833] | 14/4/6 | 0.057659 |
| gradual_cal_drift M4_targeted_repair - F_01_inc_laplacian | 0.00000 | [0.00000, 0.00000] | [0.00000, 0.00000] | 0/24/0 | 1 |
| hidden_policy_shift M4_targeted_repair - M0_no_monitor | 1.42250 | [0.70518, 2.13982] | [0.80144, 2.11521] | 17/1/6 | 0.017345 |
| hidden_policy_shift M4_targeted_repair - M3_full_wipe | 0.43417 | [0.18786, 0.68047] | [0.23877, 0.68740] | 22/1/1 | 2.861e-06 |
| hidden_policy_shift M4_targeted_repair - F_01_inc_local | -0.01639 | [-0.04536, 0.01258] | [-0.04667, 0.00000] | 0/22/2 | 1 |
| hidden_policy_shift G_11_mech_evsi - F_01_inc_local | -0.07097 | [-0.17658, 0.03464] | [-0.18403, 0.00000] | 0/21/3 | 1 |
| hidden_policy_shift M4_targeted_repair - F_01_inc_laplacian | 0.00000 | [0.00000, 0.00000] | [0.00000, 0.00000] | 0/24/0 | 1 |

### 24 coupled clean controls, 864 rounds

| Arm | Alarm rounds | Alarm/round | Streams flagged | Alarm/stream | Repair rounds | Repair/round | Streams repaired | Repair/stream | 95% upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F_01_bundle | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| F_01_scan | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| F_01_scan_laplacian | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| F_01_inc_local | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| F_01_inc_laplacian | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| M0_no_monitor | 0 | 0.00% | 0 | 0.00% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| M1_diagnose_only | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| M2_targeted_invalidate_only | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| M3_full_wipe | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| M4_targeted_repair | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| G_11_mech_evsi | 22 | 2.55% | 12 | 50.00% | 0 | 0.00% | 0 | 0.00% | 11.73% |

## Restricted verification

### Payoff and work over hidden faults

| Arm | U | C | G | Mean G/T | Reads | Verification ops | Max/round | Matrix rebuilds | Failed closed | Deferred |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F_01_bundle | 2149.50000 | 226.80000 | 1922.70000 | 0.73836 | 6228 | 5784 | 3 | 0 | 0 | 0 |
| F_01_scan | 2117.08333 | 305.61000 | 1811.47333 | 0.70270 | 6873 | 36101 | 16 | 1247 | 1831 | 14 |
| F_01_scan_laplacian | 2109.13333 | 308.97000 | 1800.16333 | 0.69737 | 6985 | 36456 | 16 | 2841 | 1938 | 16 |
| F_01_inc_local | 2132.03333 | 191.70000 | 1940.33333 | 0.74663 | 5912 | 3122 | 2 | 663 | 0 | 0 |
| F_01_inc_laplacian | 2138.38333 | 196.11000 | 1942.27333 | 0.74767 | 6059 | 3153 | 2 | 2273 | 0 | 0 |
| M0_no_monitor | 2007.63333 | 185.28000 | 1822.35333 | 0.70785 | 5744 | 3060 | 2 | 2195 | 0 | 0 |
| M1_diagnose_only | 2002.18333 | 202.38000 | 1799.80333 | 0.70000 | 6314 | 3058 | 2 | 2193 | 0 | 0 |
| M2_targeted_invalidate_only | 2129.20000 | 190.59000 | 1938.61000 | 0.74652 | 5921 | 3227 | 4 | 2378 | 0 | 0 |
| M3_full_wipe | 2136.46667 | 214.89000 | 1921.57667 | 0.73930 | 6313 | 3978 | 13 | 3391 | 0 | 0 |
| M4_targeted_repair | 2138.38333 | 196.11000 | 1942.27333 | 0.74767 | 6059 | 3272 | 5 | 2273 | 0 | 0 |
| G_11_mech_evsi | 2151.08333 | 197.64000 | 1953.44333 | 0.75234 | 6112 | 3273 | 5 | 2305 | 0 | 0 |

### Detection

| Arm | Alarms | EVSI triggers | Pairs | Detected | Rate | Conditional lag | Restricted mean time | Correct diagnoses | Attribution |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F_01_bundle | 85 | 0 | 85 | 57/72 | 79.17% | 4.82456 | 7.13889 | 59/59 | 100.00% |
| F_01_scan | 40 | 0 | 38 | 16/72 | 22.22% | 6.81250 | 15.90278 | 16/16 | 100.00% |
| F_01_scan_laplacian | 37 | 0 | 35 | 16/72 | 22.22% | 6.81250 | 15.90278 | 16/16 | 100.00% |
| F_01_inc_local | 100 | 0 | 100 | 68/72 | 94.44% | 4.79412 | 4.98611 | 72/72 | 100.00% |
| F_01_inc_laplacian | 101 | 0 | 100 | 68/72 | 94.44% | 4.55882 | 4.76389 | 72/72 | 100.00% |
| M0_no_monitor | 0 | 0 | 0 | 0/72 | 0.00% | — | 18.45833 | 0/0 | — |
| M1_diagnose_only | 286 | 0 | 286 | 68/72 | 94.44% | 4.55882 | 4.76389 | 263/263 | 100.00% |
| M2_targeted_invalidate_only | 91 | 0 | 90 | 68/72 | 94.44% | 4.55882 | 4.76389 | 68/68 | 100.00% |
| M3_full_wipe | 92 | 0 | 91 | 68/72 | 94.44% | 4.55882 | 4.76389 | 71/72 | 98.61% |
| M4_targeted_repair | 101 | 0 | 100 | 68/72 | 94.44% | 4.55882 | 4.76389 | 72/72 | 100.00% |
| G_11_mech_evsi | 149 | 149 | 148 | 67/72 | 93.06% | 4.08955 | 4.40278 | 72/72 | 100.00% |

### Recovery

| Arm | Successful streams | Valid installs | Recurrence | Regret before | Full regret | Retention | Collateral | Repair spend | Recovery U | Recovery rounds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F_01_bundle | 72.22% | 53/59 | 1.75% | 43.25129 | 44.11180 | 100.00% | 0.00% | 6.42000 | 582.45000 | 695 |
| F_01_scan | 22.22% | 16/16 | 0.00% | 23.89418 | 23.89418 | 100.00% | 0.00% | 3.18000 | 146.51667 | 184 |
| F_01_scan_laplacian | 22.22% | 16/16 | 0.00% | 23.66037 | 23.66037 | 100.00% | 0.00% | 3.00000 | 146.51667 | 184 |
| F_01_inc_local | 87.50% | 64/72 | 1.47% | 51.00675 | 54.56936 | 100.00% | 0.00% | 7.62000 | 716.80000 | 858 |
| F_01_inc_laplacian | 87.50% | 64/72 | 1.47% | 48.99485 | 53.14899 | 100.00% | 0.00% | 7.62000 | 731.08333 | 875 |
| M0_no_monitor | 0.00% | 0/0 | — | 164.95566 | 164.95566 | 100.00% | 0.00% | 0.00000 | 0.00000 | 0 |
| M1_diagnose_only | 0.00% | 0/0 | 0.00% | 48.99485 | 172.31919 | 100.00% | 0.00% | 17.16000 | 0.00000 | 0 |
| M2_targeted_invalidate_only | 0.00% | 0/0 | 0.00% | 48.99485 | 49.73070 | 100.00% | 0.00% | 5.82000 | 0.00000 | 0 |
| M3_full_wipe | 86.11% | 63/72 | 1.47% | 48.99485 | 51.05484 | 0.00% | 81.90% | 22.02000 | 710.01667 | 853 |
| M4_targeted_repair | 87.50% | 64/72 | 1.47% | 48.99485 | 53.14899 | 100.00% | 0.00% | 7.62000 | 731.08333 | 875 |
| G_11_mech_evsi | 90.28% | 67/72 | 0.00% | 41.87454 | 43.99749 | 100.00% | 0.00% | 10.44000 | 818.96667 | 976 |

### Fault-specific difference in differences

| Arm A − arm B | Mean ΔG | 95% t CI | 95% bootstrap CI | W/T/L | One-sided sign p |
| --- | --- | --- | --- | --- | --- |
| M4_targeted_repair - M0_no_monitor | 1.68806 | [0.72539, 2.65072] | [0.86318, 2.61447] | 53/4/15 | 2.861e-06 |
| M4_targeted_repair - M3_full_wipe | 0.28745 | [0.12437, 0.45054] | [0.13761, 0.44598] | 55/7/10 | 0.00024414 |
| M4_targeted_repair - F_01_inc_local | 0.00181 | [-0.11373, 0.11734] | [-0.08813, 0.11870] | 15/36/21 | 0.86841 |
| G_11_mech_evsi - F_01_inc_local | 0.14569 | [-0.01990, 0.31129] | [0.00266, 0.31226] | 26/30/16 | 0.14314 |
| M4_targeted_repair - F_01_inc_laplacian | 0.00000 | [0.00000, 0.00000] | [0.00000, 0.00000] | 0/72/0 | 1 |

### Cost of hiddenness, announced minus hidden

| Arm | Mean ΔG | 95% t CI | 95% bootstrap CI | W/T/L | One-sided sign p |
| --- | --- | --- | --- | --- | --- |
| F_01_bundle | 0.63255 | [0.45638, 0.80871] | [0.47319, 0.79303] | 54/7/11 | 1.4901e-06 |
| F_01_scan | 0.37093 | [0.23598, 0.50587] | [0.24936, 0.49740] | 21/49/2 | 0.00013733 |
| F_01_scan_laplacian | 0.36690 | [0.23246, 0.50134] | [0.24496, 0.49140] | 20/51/1 | 7.6294e-06 |
| F_01_inc_local | 0.72218 | [0.45705, 0.98731] | [0.51282, 0.99855] | 57/2/13 | 5.9605e-08 |
| F_01_inc_laplacian | 0.70611 | [0.50923, 0.90300] | [0.53488, 0.90394] | 58/2/12 | 5.9605e-08 |
| M0_no_monitor | 2.10481 | [1.30886, 2.90077] | [1.41575, 2.86174] | 64/1/7 | 5.9605e-08 |
| M1_diagnose_only | 2.35690 | [1.54859, 3.16521] | [1.64982, 3.13091] | 65/0/7 | 5.9605e-08 |
| M2_targeted_invalidate_only | 0.74556 | [0.55071, 0.94040] | [0.57116, 0.93634] | 57/1/14 | 5.9605e-08 |
| M3_full_wipe | 0.64111 | [0.41754, 0.86468] | [0.44954, 0.86429] | 54/1/17 | 1.4901e-06 |
| M4_targeted_repair | 0.70611 | [0.50923, 0.90300] | [0.53488, 0.90394] | 58/2/12 | 5.9605e-08 |
| G_11_mech_evsi | 0.62083 | [0.43088, 0.81078] | [0.46030, 0.80855] | 55/3/14 | 1.4901e-06 |

### Replay of M4 alarm and diagnosis times

| Arm | Alarms | Pairs | Detected | G | M4 − arm per stream | Full regret | Retention | Collateral |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2_targeted_invalidate_only | 101 | 100 | 68 | 1937.52667 | 0.06593 | 49.73070 | 100.00% | 0.00% |
| M3_full_wipe | 101 | 100 | 68 | 1920.77667 | 0.29856 | 51.05484 | 0.00% | 81.87% |
| M4_targeted_repair | 101 | 100 | 68 | 1942.27333 | 0.00000 | 53.14899 | 100.00% | 0.00% |

### Hidden faults by regime

| Regime | Arm | G | EVSI triggers | Detected | Lag | Restricted mean time | Attribution | Successful streams | Full regret |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| abrupt_cal_reversal | F_01_bundle | 645.79667 | 0 | 19/24 | 3.10526 | 5.91667 | 100.00% | 79.17% | 8.48705 |
| abrupt_cal_reversal | F_01_scan | 613.52667 | 0 | 1/24 | 1.00000 | 17.83333 | 100.00% | 4.17% | 0.30186 |
| abrupt_cal_reversal | F_01_scan_laplacian | 609.68000 | 0 | 1/24 | 1.00000 | 17.83333 | 100.00% | 4.17% | 0.30186 |
| abrupt_cal_reversal | F_01_inc_local | 652.30333 | 0 | 22/24 | 3.50000 | 3.91667 | 100.00% | 91.67% | 12.14277 |
| abrupt_cal_reversal | F_01_inc_laplacian | 654.06000 | 0 | 22/24 | 3.04545 | 3.50000 | 100.00% | 91.67% | 10.28313 |
| abrupt_cal_reversal | M0_no_monitor | 604.23667 | 0 | 0/24 | — | 18.45833 | — | 0.00% | 51.42727 |
| abrupt_cal_reversal | M1_diagnose_only | 594.81667 | 0 | 22/24 | 3.04545 | 3.50000 | 100.00% | 0.00% | 55.35194 |
| abrupt_cal_reversal | M2_targeted_invalidate_only | 654.01667 | 0 | 22/24 | 3.04545 | 3.50000 | 100.00% | 0.00% | 10.02634 |
| abrupt_cal_reversal | M3_full_wipe | 647.97000 | 0 | 22/24 | 3.04545 | 3.50000 | 100.00% | 91.67% | 10.02634 |
| abrupt_cal_reversal | M4_targeted_repair | 654.06000 | 0 | 22/24 | 3.04545 | 3.50000 | 100.00% | 91.67% | 10.28313 |
| abrupt_cal_reversal | G_11_mech_evsi | 660.84000 | 44 | 22/24 | 2.27273 | 2.79167 | 100.00% | 91.67% | 4.02102 |
| gradual_cal_drift | F_01_bundle | 645.34000 | 0 | 16/24 | 5.31250 | 9.37500 | 100.00% | 45.83% | 9.78909 |
| gradual_cal_drift | F_01_scan | 610.67667 | 0 | 0/24 | — | 18.45833 | — | 0.00% | 0.51988 |
| gradual_cal_drift | F_01_scan_laplacian | 607.12000 | 0 | 0/24 | — | 18.45833 | — | 0.00% | 0.28669 |
| gradual_cal_drift | F_01_inc_local | 645.96000 | 0 | 23/24 | 5.00000 | 5.12500 | 100.00% | 75.00% | 16.46210 |
| gradual_cal_drift | F_01_inc_laplacian | 645.93333 | 0 | 23/24 | 4.95652 | 5.08333 | 100.00% | 75.00% | 15.95107 |
| gradual_cal_drift | M0_no_monitor | 609.43667 | 0 | 0/24 | — | 18.45833 | — | 0.00% | 47.55558 |
| gradual_cal_drift | M1_diagnose_only | 601.10667 | 0 | 23/24 | 4.95652 | 5.08333 | 100.00% | 0.00% | 50.99439 |
| gradual_cal_drift | M2_targeted_invalidate_only | 649.44333 | 0 | 23/24 | 4.95652 | 5.08333 | 100.00% | 0.00% | 12.78957 |
| gradual_cal_drift | M3_full_wipe | 641.74667 | 0 | 23/24 | 4.95652 | 5.08333 | 96.30% | 70.83% | 14.11371 |
| gradual_cal_drift | M4_targeted_repair | 645.93333 | 0 | 23/24 | 4.95652 | 5.08333 | 100.00% | 75.00% | 15.95107 |
| gradual_cal_drift | G_11_mech_evsi | 651.36333 | 57 | 23/24 | 4.56522 | 4.70833 | 100.00% | 87.50% | 11.67366 |
| hidden_policy_shift | F_01_bundle | 631.56333 | 0 | 22/24 | 5.95455 | 6.12500 | 100.00% | 91.67% | 25.83566 |
| hidden_policy_shift | F_01_scan | 587.27000 | 0 | 15/24 | 7.20000 | 11.41667 | 100.00% | 62.50% | 23.07244 |
| hidden_policy_shift | F_01_scan_laplacian | 583.36333 | 0 | 15/24 | 7.20000 | 11.41667 | 100.00% | 62.50% | 23.07182 |
| hidden_policy_shift | F_01_inc_local | 642.07000 | 0 | 23/24 | 5.82609 | 5.91667 | 100.00% | 95.83% | 25.96449 |
| hidden_policy_shift | F_01_inc_laplacian | 642.28000 | 0 | 23/24 | 5.60870 | 5.70833 | 100.00% | 95.83% | 26.91479 |
| hidden_policy_shift | M0_no_monitor | 608.68000 | 0 | 0/24 | — | 18.45833 | — | 0.00% | 65.97281 |
| hidden_policy_shift | M1_diagnose_only | 603.88000 | 0 | 23/24 | 5.60870 | 5.70833 | 100.00% | 0.00% | 65.97285 |
| hidden_policy_shift | M2_targeted_invalidate_only | 635.15000 | 0 | 23/24 | 5.60870 | 5.70833 | 100.00% | 0.00% | 26.91479 |
| hidden_policy_shift | M3_full_wipe | 631.86000 | 0 | 23/24 | 5.60870 | 5.70833 | 100.00% | 95.83% | 26.91479 |
| hidden_policy_shift | M4_targeted_repair | 642.28000 | 0 | 23/24 | 5.60870 | 5.70833 | 100.00% | 95.83% | 26.91479 |
| hidden_policy_shift | G_11_mech_evsi | 641.24000 | 48 | 22/24 | 5.40909 | 5.70833 | 100.00% | 91.67% | 28.30281 |

### Interactions by regime

| Regime and contrast | Mean ΔG | 95% t CI | 95% bootstrap CI | W/T/L | One-sided sign p |
| --- | --- | --- | --- | --- | --- |
| abrupt_cal_reversal M4_targeted_repair - M0_no_monitor | 2.09847 | [0.84433, 3.35261] | [1.00653, 3.27773] | 19/2/3 | 0.00042772 |
| abrupt_cal_reversal M4_targeted_repair - M3_full_wipe | 0.25375 | [0.09978, 0.40772] | [0.11470, 0.40328] | 17/3/4 | 0.0035987 |
| abrupt_cal_reversal M4_targeted_repair - F_01_inc_local | 0.04806 | [-0.28811, 0.38422] | [-0.18795, 0.39865] | 6/8/10 | 0.89494 |
| abrupt_cal_reversal G_11_mech_evsi - F_01_inc_local | 0.31931 | [-0.08325, 0.72186] | [-0.01583, 0.73641] | 12/5/7 | 0.17964 |
| abrupt_cal_reversal M4_targeted_repair - F_01_inc_laplacian | 0.00000 | [0.00000, 0.00000] | [0.00000, 0.00000] | 0/24/0 | 1 |
| gradual_cal_drift M4_targeted_repair - M0_no_monitor | 1.54319 | [0.49883, 2.58756] | [0.62406, 2.53679] | 17/1/6 | 0.017345 |
| gradual_cal_drift M4_targeted_repair - M3_full_wipe | 0.17444 | [-0.04274, 0.39163] | [-0.04300, 0.37118] | 16/3/5 | 0.013302 |
| gradual_cal_drift M4_targeted_repair - F_01_inc_local | -0.02625 | [-0.12888, 0.07638] | [-0.12036, 0.06953] | 9/6/9 | 0.59274 |
| gradual_cal_drift G_11_mech_evsi - F_01_inc_local | 0.18875 | [-0.05321, 0.43071] | [-0.01531, 0.42833] | 14/4/6 | 0.057659 |
| gradual_cal_drift M4_targeted_repair - F_01_inc_laplacian | 0.00000 | [0.00000, 0.00000] | [0.00000, 0.00000] | 0/24/0 | 1 |
| hidden_policy_shift M4_targeted_repair - M0_no_monitor | 1.42250 | [0.70518, 2.13982] | [0.80144, 2.11521] | 17/1/6 | 0.017345 |
| hidden_policy_shift M4_targeted_repair - M3_full_wipe | 0.43417 | [0.18786, 0.68047] | [0.23877, 0.68740] | 22/1/1 | 2.861e-06 |
| hidden_policy_shift M4_targeted_repair - F_01_inc_local | -0.01639 | [-0.04536, 0.01258] | [-0.04667, 0.00000] | 0/22/2 | 1 |
| hidden_policy_shift G_11_mech_evsi - F_01_inc_local | -0.07097 | [-0.17658, 0.03464] | [-0.18403, 0.00000] | 0/21/3 | 1 |
| hidden_policy_shift M4_targeted_repair - F_01_inc_laplacian | 0.00000 | [0.00000, 0.00000] | [0.00000, 0.00000] | 0/24/0 | 1 |

### 24 coupled clean controls, 864 rounds

| Arm | Alarm rounds | Alarm/round | Streams flagged | Alarm/stream | Repair rounds | Repair/round | Streams repaired | Repair/stream | 95% upper |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F_01_bundle | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| F_01_scan | 9 | 1.04% | 9 | 37.50% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| F_01_scan_laplacian | 8 | 0.93% | 8 | 33.33% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| F_01_inc_local | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| F_01_inc_laplacian | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| M0_no_monitor | 0 | 0.00% | 0 | 0.00% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| M1_diagnose_only | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| M2_targeted_invalidate_only | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| M3_full_wipe | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| M4_targeted_repair | 9 | 1.04% | 7 | 29.17% | 0 | 0.00% | 0 | 0.00% | 11.73% |
| G_11_mech_evsi | 22 | 2.55% | 12 | 50.00% | 0 | 0.00% | 0 | 0.00% | 11.73% |

## Design and interpretation

Each root unannounced/{matching}/{T}/{sigma} fixes the schedule, signed gains, installation offsets, onset, target draw, physics, channels and reference noise. The six matchings cross T of 24 or 48 with σ of 0.06 or 0.12. Each first half shuffles six observed cells, each second half three held-out cells. The three clean trajectories must agree exactly. The selected coordinate is an instrument for calibration and a family for policy. The clean fork leaves the latent intervention inactive. Onset is uniform from T/3 to 2T/3 inclusive. Reversal negates the gain immediately. Drift reaches its negative over six rounds. A policy shift reverses the first command. Only the announced fork supplies a validity notice at onset, before planning. All arms can then retire the affected calibration and buy a new one or switch to the other binary command mapping. The notice contains no slope. Hidden and clean rounds expose time, cell and remaining schedule, plus paid readings and the realized return.

Scalar reads cost 0.03 and synthesis costs 0.06. The per-round limit is one reference pair and two channel reads. Restricted verification allows 9 + ceil(√T) checks per round. Generous verification is uncapped. The bundle caches per cell. Both local flat planners count future visits, with acquisition confined to the current cell. Laplacian planning also prices off-cell experiments. The raw scans recheck history. The incremental flat arms use a keyed policy cache and nine versioned GLS statistics without a dependency blanket. Every generous trajectory checks M4 payoff and repair parity with both Laplacian flat arms. Equal outcomes give no evidence of a payoff advantage over that comparator.

M0 has no monitor. M1 pays for diagnosis alone. M2 retires the implicated source and permits ordinary reacquisition or a passive neutral command for unknown polarity. M3 wipes all sources before repair. M4 repairs the implicated source. Revocation changes epoch or policy generation immediately. The blanket blocks descendants while checks and admission resume under subsequent budgets. The matched experiment reserves M4’s diagnostic slots and replays its alarms, cells, diagnoses and proposals, including inconclusive checks. Each arm repays the same physical pair and controls its own recovery. M4 self-replay must reproduce all scores.

The public CUSUM uses standardized return shortfall with SD floor 0.04, allowance 0.5 and limit 3.0. The channel envelope and independent reference cutoffs are 3.5 and 3.5 SD. The crossed cycle guard uses α = 0.01. Policy repair requires cumulative opposite-command odds above 300 and a corroborating return after re-decoding with the fresh pair. A deferred alarm gets the next reference slot unless superseded by revocation.

Mechanism EVSI tracks stable, measurement, decision and structural states per cell. Each update retains 80% of the previous distribution and mixes in 20% of the prior (0.97, 0.012, 0.012, 0.006). Working likelihoods combine shortfall, public command likelihood, accumulated evidence, envelope and cycle consistency. The binary reference test uses a Gaussian null tail and assumed powers 0.8 for measurement change and 0.1 for structural discrepancy. Only a failed reference allows recalibration. An agreeing reference allows policy reversal with corroboration. Expected decision losses use the public mean regret of reversing the best command over visits that can benefit from the result. After action t, these begin at t + 1 for an immediate diagnostic and t + 2 for a queued pair read after action t + 1. Positive EVSI after paying 0.06 triggers a request. An envelope violation can trigger before acting, when the current decision can still benefit. A confirmed repair also requires posterior mass above 0.5 on the proposed cause. These are working assumptions. The pre-action EVSI design was refined during benchmark development, so fault-stream comparisons are exploratory.

The private scorer uses the first correct post-onset diagnosis. Before-action checks have boundary t, after-action checks t + 1. Misses contribute T − onset to restricted mean time. Attribution divides correct diagnoses by all conclusive diagnoses. Success requires the last installed target parameter to be correct at its first usable boundary (capped at T − 1), divided by all fault streams. Polarity must be reversed. A calibrated slope must match the sign of gain plus installation offset and be within 3√2 σ. Recurrence counts detected streams with a subsequent wrong flip on that target. A dash marks an empty denominator.

Regret uses the same paid observations with only the faulty slope or command mapping corrected. The full window includes every affected visit from onset through T − 1, even after detection. Retention counts unaffected calibration cells and policy sources surviving each cut divided by those available just before it. Empty cuts retain all. Collateral divides unaffected removals by all removals, with zero for no removals. Repair spend includes diagnostics and first replacement purchases. Recovery utility starts at the first truth-valid installation.

The interaction is (G_A − G_B) hidden minus (G_A − G_B) clean. Cost of hiddenness is G announced minus G hidden. Tables report mean stream totals, with G/T results also in JSON. W/T/L counts paired streams at tolerance 1e−12. Inference uses 24 independent root averages to account for shared controls. The t intervals and percentile bootstrap intervals use 95% coverage, with 4,096 whole-root resamples and seed 5059139. The unadjusted one-sided exact sign test favors positive effects, omits tied roots and returns 1 for all ties.

Safety checks found 0 live LLM calls, 0 budget violations and 0 lost physical receipts.
