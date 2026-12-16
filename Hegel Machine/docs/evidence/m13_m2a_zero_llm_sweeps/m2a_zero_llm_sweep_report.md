# M2a crossed continual sweeps

The full run used 12 workers and took 21.873343 s through simulation, aggregation and JSON archival. Process startup and Markdown output are excluded. Only this report contains timing observations. The JSON contains deterministic estimates.

The audit recorded 0 live LLM calls and 0 budget violations. Every generous-budget stream passed the 1e−12 U, C and G parity checks against the full Laplacian scan. An exhausted verification allowance counts as a safe fallback, separately from violations.

## Main findings

| Design | Budget | ΔU/T | ΔC/T | ΔG/T | I_HV(G)/T | Interaction 95% t CI |
|---|---|---|---|---|---|---|
| primary | generous | 0.000000 | 0.000000 | 0.000000 | -0.000057 | [-0.001119, 0.001006] |
| primary | restricted | 0.014879 | -0.027425 | 0.042304 | 0.021382 | [0.018087, 0.024677] |
| quarter_span | generous | 0.000000 | 0.000000 | 0.000000 | 0.001248 | [-0.000072, 0.002568] |
| quarter_span | restricted | 0.017120 | -0.028339 | 0.045459 | 0.023832 | [0.019954, 0.027711] |

The Δ columns compare G_11 to F_01_scan_laplacian. The four-world interaction uses the myopic F_01_scan. All entries are stream means per opportunity.

### Primary interaction by noise

| Sensor σ | Generous I_HV(G)/T | Restricted I_HV(G)/T |
|---|---|---|
| 0.0 | 0.000555556 | 0.024577546 |
| 0.06 | -0.001057099 | 0.023831019 |
| 0.12 | 0.000331790 | 0.015736883 |

The primary factorial uses unit-span references everywhere. The generous interaction changes sign across noise levels. The quarter-span follow-up was added during development after a negative generous result. It shortens the available reference interval on held-out cells to [0, 0.25] for every arm, multiplying the local slope variance by 16. Both generous interaction intervals include zero. The acquisition results are exploratory and do not establish an unconditional benefit from planning. The restricted comparison also includes the cost of rebuilding policies after incomplete scans.

## Protocol

Each missing matching selects three targets. The first half of T consists of shuffled passes over the other six cells and the second half visits only the targets. The schedule is known. Calibration can reach the six training cells before the cut and all nine thereafter. Each origin uses independent SHA-256 addresses for physical resets, process shocks, channels and reference pairs. Signed gain magnitudes are uniform on [0.8, 1.6] and installation effects on [−0.18, 0.18], rounded to four places. Actions can change trajectories. Buying extra reads cannot change exogenous draws.

Storage and queue utility is the realized sum of three rewards. Exact finite-state tables enumerate all shocks. Only the first decision uses paid information. Subsequent actions use pooled public totals and rewards. Traffic samples the three equiprobable demand, capacity and spillback states with identical public N and D. The external dual-channel detector measures q0/6 and its complement. Traffic utility is next discharge divided by six, with zero arrivals in this one-step witness.

After one baseline episode, the stated fault probability is split equally between a persistent instrument sign change and a one-episode actuator reversal. Epoch stamps and actuator schemas announce these changes before action. Detection lag and prior exposure therefore equal zero by design. This measures version handling and return to original or repaired assets, without testing hidden change-point detection.

C charges 0.06 per newly compiled public control policy and the listed tariff per scalar receipt. Policies are reusable across instruments with a matching action schema except in bundle arms. Each round allows one calibration and at most two channel reads. The local nonlinear protocol adds a third calibration scalar. The restricted allowance is 9 + ceil(√T) verification operations per round. One operation checks a binding certificate, a calibration record or an affected obligation. Scans include partially completed passes. An incomplete pass discards unverified results and allows a fresh local pair or passive action. The same synthesis price applies if a policy cannot be verified.

The planner prices Gaussian slope uncertainty with the better of two binned policies using channel zero or a channel difference. The lookup rounds gain magnitude to 0.001 and variance to 1e−8. Unknown gains use the prior mean magnitude 1.2 for planning. The reader uses the fitted posterior and continuous conditional VOI for the actual second-read decision. The forecast weights scheduled visits by survival to the next calibration break, allows a later local pair and discounts coverage overlapping the best deferred graph experiment. This is an approximate continuation model. The graph uses a 1e−14 planning variance for noiseless offers and exact zero in inference.

Matrix counts include hypothetical bridge solves. Each arm starts with the same static control tables and an empty protocol cache. Worker timings include simulated control and concurrent scheduling overhead. Their sum can exceed elapsed time.

## Primary factorial with generous verification

G_11 completed the full observed cycle before handoff in 23 of 108 streams and purchased 49 off-cell pairs. Other fits may be trees or disconnected. The design balances visits, while actual calibration sample sizes depend on ENVOI and revocations.

The schedule contained 359 gain changes and 361 actuator reversals. G_11 returned to 537 unchanged cells after intervening faults, visited a changed instrument 323 times after a new reference purchase and resumed the original actuator schema 275 times after reversals.

### 108 streams and 3024 opportunities

| Arm | Total U | Total C | Total G | Mean U/T | Mean C/T | Mean G/T |
|---|---|---|---|---|---|---|
| F_00_bundle | 2069.066667 | 72.900000 | 1996.166667 | 0.683880 | 0.030428 | 0.653452 |
| F_01_bundle | 2586.233333 | 298.890000 | 2287.343333 | 0.856420 | 0.106649 | 0.749771 |
| F_00_scan | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| F_01_scan | 2579.650000 | 244.170000 | 2335.480000 | 0.853736 | 0.084178 | 0.769558 |
| F_01_scan_laplacian | 2583.150000 | 248.610000 | 2334.540000 | 0.855543 | 0.086042 | 0.769501 |
| H_10 | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| G_11 | 2583.150000 | 248.610000 | 2334.540000 | 0.855543 | 0.086042 | 0.769501 |

### Paired effects

Each contrast subtracts the named arm from G_11. Interaction is G_11 − H_10 − F_01_scan + F_00_scan on net payoff. The mean and both 95% intervals weight streams equally after dividing by T. The percentile bootstrap uses 4,096 shared stream resamples with seed 5059137. Wins and one-sided tests favor lower C and higher U, G and interaction. The exact sign test drops ties within 1e−12 of zero in stream totals (p = 1 for all ties). Constant samples have undefined t-test p-values. All p-values are unadjusted.

| Comparator | Effect | Total | Mean | t CI | Bootstrap CI | W/T/L | t p (two) | t p (one) | Sign p (two) | Sign p (one) |
|---|---|---|---|---|---|---|---|---|---|---|
| F_01_scan_laplacian | U | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_scan_laplacian | C | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_scan_laplacian | G | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_scan | U | 3.500000 | 0.001807 | [0.000518, 0.003096] | [0.000633, 0.003125] | 19/80/9 | 0.0064387 | 0.0032194 | 0.087159 | 0.043579 |
| F_01_scan | C | 4.440000 | 0.001863 | [0.001230, 0.002497] | [0.001267, 0.002492] | 5/63/40 | 5.9352e-08 | 1 | 7.8784e-08 | 1 |
| F_01_scan | G | -0.940000 | -0.000057 | [-0.001119, 0.001006] | [-0.001082, 0.001017] | 21/60/27 | 0.91612 | 0.54194 | 0.47088 | 0.84384 |
| F_01_bundle | U | -3.083333 | -0.000878 | [-0.003126, 0.001371] | [-0.003281, 0.001266] | 20/66/22 | 0.44077 | 0.77961 | 0.87761 | 0.67802 |
| F_01_bundle | C | -50.280000 | -0.020608 | [-0.022382, -0.018834] | [-0.022432, -0.018848] | 108/0/0 | 2.9062e-43 | 1.4531e-43 | 6.163e-33 | 3.0815e-33 |
| F_01_bundle | G | 47.196667 | 0.019730 | [0.016988, 0.022472] | [0.016919, 0.022497] | 100/0/8 | 1.6919e-26 | 8.4596e-27 | 2.3539e-21 | 1.1769e-21 |
| Interaction | I_HV(G) | -0.940000 | -0.000057 | [-0.001119, 0.001006] | [-0.001082, 0.001017] | 21/60/27 | 0.91612 | 0.54194 | 0.47088 | 0.84384 |

### Work and decisions

Wall times are summed worker milliseconds and vary between runs. Lag is the sum of delays over detected faults.

| Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Fail closed |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 3024 | 0 | 0 | 0 | 3024 | 488.58 | 0 |
| F_01_bundle | 6864 | 0 | 0 | 0 | 6864 | 6064.77 | 0 |
| F_00_scan | 52920 | 0 | 3024 | 52920 | 52920 | 739.63 | 0 |
| F_01_scan | 78414 | 4415 | 6956 | 52920 | 52920 | 7468.28 | 0 |
| F_01_scan_laplacian | 79525 | 8071 | 6984 | 52920 | 52920 | 9126.95 | 0 |
| H_10 | 3024 | 0 | 0 | 0 | 3024 | 500.40 | 0 |
| G_11 | 4439 | 5453 | 0 | 0 | 3503 | 8709.71 | 0 |

| Arm | Reads | Calibration only | Early stops | Faults detected | Lag | Affected before detection | Abstain |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_bundle | 7533 | 2 | 137 | 720 | 0 | 0 | 293 |
| F_00_scan | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_scan | 7129 | 2 | 133 | 720 | 0 | 0 | 299 |
| F_01_scan_laplacian | 7277 | 13 | 135 | 720 | 0 | 0 | 241 |
| H_10 | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| G_11 | 7277 | 13 | 135 | 720 | 0 | 0 | 241 |

### Work by horizon

Savings compare G_11 with F_01_scan_laplacian at the same horizon.

| T | Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Ops saved | Rebuilds saved |
|---|---|---|---|---|---|---|---|---|---|
| 12 | F_01_scan_laplacian | 4741 | 1980 | 1067 | 2376 | 2376 | 1389.61 | — | — |
| 12 | G_11 | 691 | 1625 | 0 | 0 | 488 | 1326.13 | 85.43% | 17.93% |
| 24 | F_01_scan_laplacian | 16228 | 2413 | 2011 | 9936 | 9936 | 2825.43 | — | — |
| 24 | G_11 | 1271 | 1665 | 0 | 0 | 988 | 2561.00 | 92.17% | 31.00% |
| 48 | F_01_scan_laplacian | 58556 | 3678 | 3906 | 40608 | 40608 | 4911.90 | — | — |
| 48 | G_11 | 2477 | 2163 | 0 | 0 | 2027 | 4822.57 | 95.77% | 41.19% |

### Cumulative outcomes by stratum

Each arm column reports U / C / G. Each axis partitions the same opportunities.

| Axis | Level | Opportunities | F_00_bundle | F_01_bundle | F_00_scan | F_01_scan | F_01_scan_laplacian | H_10 | G_11 | I_HV(G) |
|---|---|---|---|---|---|---|---|---|---|---|
| T | 12 | 432 | 293.0667 / 20.1000 / 272.9667 | 369.7667 / 54.5100 / 315.2567 | 293.0667 / 8.7000 / 284.3667 | 368.0667 / 40.2300 / 327.8367 | 369.2333 / 41.2500 / 327.9833 | 293.0667 / 8.7000 / 284.3667 | 369.2333 / 41.2500 / 327.9833 | 0.1467 |
| T | 24 | 864 | 596.9667 / 24.5400 / 572.4267 | 744.1500 / 90.4500 / 653.7000 | 596.9667 / 10.4400 / 586.5267 | 741.9167 / 71.5200 / 670.3967 | 744.2833 / 73.6800 / 670.6033 | 596.9667 / 10.4400 / 586.5267 | 744.2833 / 73.6800 / 670.6033 | 0.2067 |
| T | 48 | 1728 | 1179.0333 / 28.2600 / 1150.7733 | 1472.3167 / 153.9300 / 1318.3867 | 1179.0333 / 11.1600 / 1167.8733 | 1469.6667 / 132.4200 / 1337.2467 | 1469.6333 / 133.6800 / 1335.9533 | 1179.0333 / 11.1600 / 1167.8733 | 1469.6333 / 133.6800 / 1335.9533 | -1.2933 |
| sigma | 0.0 | 1008 | 678.4667 / 23.9400 / 654.5267 | 865.5500 / 104.1900 / 761.3600 | 678.4667 / 9.8400 / 668.6267 | 865.5500 / 85.6500 / 779.9000 | 866.0500 / 86.3100 / 779.7400 | 678.4667 / 9.8400 / 668.6267 | 866.0500 / 86.3100 / 779.7400 | -0.1600 |
| sigma | 0.06 | 1008 | 697.6667 / 24.6600 / 673.0067 | 880.9667 / 103.3800 / 777.5867 | 697.6667 / 10.3800 / 687.2867 | 880.0000 / 84.5700 / 795.4300 | 880.6333 / 86.2800 / 794.3533 | 697.6667 / 10.3800 / 687.2867 | 880.6333 / 86.2800 / 794.3533 | -1.0767 |
| sigma | 0.12 | 1008 | 692.9333 / 24.3000 / 668.6333 | 839.7167 / 91.3200 / 748.3967 | 692.9333 / 10.0800 / 682.8533 | 834.1000 / 73.9500 / 760.1500 | 836.4667 / 76.0200 / 760.4467 | 692.9333 / 10.0800 / 682.8533 | 836.4667 / 76.0200 / 760.4467 | 0.2967 |
| p_fault | 0.1 | 1512 | 1019.2167 / 32.5800 / 986.6367 | 1293.8000 / 144.5700 / 1149.2300 | 1019.2167 / 13.0200 / 1006.1967 | 1288.7333 / 116.8800 / 1171.8533 | 1290.2333 / 119.0700 / 1171.1633 | 1019.2167 / 13.0200 / 1006.1967 | 1290.2333 / 119.0700 / 1171.1633 | -0.6900 |
| p_fault | 0.4 | 1512 | 1049.8500 / 40.3200 / 1009.5300 | 1292.4333 / 154.3200 / 1138.1133 | 1049.8500 / 17.2800 / 1032.5700 | 1290.9167 / 127.2900 / 1163.6267 | 1292.9167 / 129.5400 / 1163.3767 | 1049.8500 / 17.2800 / 1032.5700 | 1292.9167 / 129.5400 / 1163.3767 | -0.2500 |
| family | Fam_A | 1008 | 881.4000 / 24.1800 / 857.2200 | 1108.2500 / 109.5600 / 998.6900 | 881.4000 / 10.2000 / 871.2000 | 1107.4500 / 91.0500 / 1016.4000 | 1107.1000 / 90.9900 / 1016.1100 | 881.4000 / 10.2000 / 871.2000 | 1107.1000 / 90.9900 / 1016.1100 | -0.2900 |
| family | Fam_B | 1008 | 577.5000 / 24.7200 / 552.7800 | 792.6500 / 110.2500 / 682.4000 | 577.5000 / 10.2000 / 567.3000 | 788.2000 / 91.4100 / 696.7900 | 789.0500 / 91.5000 / 697.5500 | 577.5000 / 10.2000 / 567.3000 | 789.0500 / 91.5000 / 697.5500 | 0.7600 |
| family | Fam_C | 1008 | 610.1667 / 24.0000 / 586.1667 | 685.3333 / 79.0800 / 606.2533 | 610.1667 / 9.9000 / 600.2667 | 684.0000 / 61.7100 / 622.2900 | 687.0000 / 66.1200 / 620.8800 | 610.1667 / 9.9000 / 600.2667 | 687.0000 / 66.1200 / 620.8800 | -1.4100 |

## Primary factorial with restricted verification

G_11 completed the full observed cycle before handoff in 23 of 108 streams and purchased 49 off-cell pairs. Other fits may be trees or disconnected. The design balances visits, while actual calibration sample sizes depend on ENVOI and revocations.

The schedule contained 359 gain changes and 361 actuator reversals. G_11 returned to 537 unchanged cells after intervening faults, visited a changed instrument 323 times after a new reference purchase and resumed the original actuator schema 275 times after reversals.

### 108 streams and 3024 opportunities

| Arm | Total U | Total C | Total G | Mean U/T | Mean C/T | Mean G/T |
|---|---|---|---|---|---|---|
| F_00_bundle | 2069.066667 | 72.900000 | 1996.166667 | 0.683880 | 0.030428 | 0.653452 |
| F_01_bundle | 2586.233333 | 298.890000 | 2287.343333 | 0.856420 | 0.106649 | 0.749771 |
| F_00_scan | 2069.066667 | 114.120000 | 1954.946667 | 0.683880 | 0.032593 | 0.651287 |
| F_01_scan | 2530.533333 | 356.160000 | 2174.373333 | 0.840394 | 0.111973 | 0.728420 |
| F_01_scan_laplacian | 2531.083333 | 359.400000 | 2171.683333 | 0.840664 | 0.113466 | 0.727197 |
| H_10 | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| G_11 | 2583.150000 | 248.610000 | 2334.540000 | 0.855543 | 0.086042 | 0.769501 |

### Paired effects

Each contrast subtracts the named arm from G_11. Interaction is G_11 − H_10 − F_01_scan + F_00_scan on net payoff. The mean and both 95% intervals weight streams equally after dividing by T. The percentile bootstrap uses 4,096 shared stream resamples with seed 5059137. Wins and one-sided tests favor lower C and higher U, G and interaction. The exact sign test drops ties within 1e−12 of zero in stream totals (p = 1 for all ties). Constant samples have undefined t-test p-values. All p-values are unadjusted.

| Comparator | Effect | Total | Mean | t CI | Bootstrap CI | W/T/L | t p (two) | t p (one) | Sign p (two) | Sign p (one) |
|---|---|---|---|---|---|---|---|---|---|---|
| F_01_scan_laplacian | U | 52.066667 | 0.014879 | [0.011546, 0.018212] | [0.011581, 0.018142] | 80/22/6 | 2.0195e-14 | 1.0098e-14 | 1.3111e-17 | 6.5555e-18 |
| F_01_scan_laplacian | C | -110.790000 | -0.027425 | [-0.031048, -0.023802] | [-0.031041, -0.023827] | 96/10/2 | 4.4245e-28 | 2.2122e-28 | 3.062e-26 | 1.531e-26 |
| F_01_scan_laplacian | G | 162.856667 | 0.042304 | [0.036869, 0.047739] | [0.036978, 0.047659] | 99/6/3 | 5.7241e-29 | 2.8621e-29 | 6.9796e-26 | 3.4898e-26 |
| F_01_scan | U | 52.616667 | 0.015149 | [0.011941, 0.018357] | [0.011941, 0.018203] | 84/17/7 | 1.4267e-15 | 7.1333e-16 | 7.1165e-18 | 3.5583e-18 |
| F_01_scan | C | -107.550000 | -0.025932 | [-0.029705, -0.022159] | [-0.029716, -0.022182] | 90/10/8 | 4.0434e-25 | 2.0217e-25 | 1.0875e-18 | 5.4376e-19 |
| F_01_scan | G | 160.166667 | 0.041081 | [0.035703, 0.046459] | [0.035799, 0.046511] | 98/5/5 | 2.2789e-28 | 1.1394e-28 | 1.8172e-23 | 9.0862e-24 |
| F_01_bundle | U | -3.083333 | -0.000878 | [-0.003126, 0.001371] | [-0.003281, 0.001266] | 20/66/22 | 0.44077 | 0.77961 | 0.87761 | 0.67802 |
| F_01_bundle | C | -50.280000 | -0.020608 | [-0.022382, -0.018834] | [-0.022432, -0.018848] | 108/0/0 | 2.9062e-43 | 1.4531e-43 | 6.163e-33 | 3.0815e-33 |
| F_01_bundle | G | 47.196667 | 0.019730 | [0.016988, 0.022472] | [0.016919, 0.022497] | 100/0/8 | 1.6919e-26 | 8.4596e-27 | 2.3539e-21 | 1.1769e-21 |
| Interaction | I_HV(G) | 76.346667 | 0.021382 | [0.018087, 0.024677] | [0.018129, 0.024568] | 97/5/6 | 1.8868e-23 | 9.4341e-24 | 3.0016e-22 | 1.5008e-22 |

### Work and decisions

Wall times are summed worker milliseconds and vary between runs. Lag is the sum of delays over detected faults.

| Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Fail closed |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 3024 | 0 | 0 | 0 | 3024 | 499.29 | 0 |
| F_01_bundle | 6864 | 0 | 0 | 0 | 6864 | 6044.81 | 0 |
| F_00_scan | 33444 | 0 | 3024 | 33444 | 33444 | 712.28 | 1440 |
| F_01_scan | 40155 | 1744 | 5180 | 33444 | 33444 | 6149.70 | 2044 |
| F_01_scan_laplacian | 40363 | 4624 | 5201 | 33444 | 33444 | 7186.13 | 2085 |
| H_10 | 3024 | 0 | 0 | 0 | 3024 | 518.58 | 0 |
| G_11 | 4439 | 5453 | 0 | 0 | 3503 | 8829.69 | 0 |

| Arm | Reads | Calibration only | Early stops | Faults detected | Lag | Affected before detection | Abstain |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_bundle | 7533 | 2 | 137 | 720 | 0 | 0 | 293 |
| F_00_scan | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_scan | 8068 | 2 | 98 | 720 | 0 | 0 | 819 |
| F_01_scan_laplacian | 8176 | 24 | 98 | 720 | 0 | 0 | 780 |
| H_10 | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| G_11 | 7277 | 13 | 135 | 720 | 0 | 0 | 241 |

### Work by horizon

Savings compare G_11 with F_01_scan_laplacian at the same horizon.

| T | Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Ops saved | Rebuilds saved |
|---|---|---|---|---|---|---|---|---|---|
| 12 | F_01_scan_laplacian | 4184 | 1664 | 1045 | 2376 | 2376 | 1236.67 | — | — |
| 12 | G_11 | 691 | 1625 | 0 | 0 | 488 | 1292.29 | 83.48% | 2.34% |
| 24 | F_01_scan_laplacian | 10560 | 1470 | 1597 | 8316 | 8316 | 2284.18 | — | — |
| 24 | G_11 | 1271 | 1665 | 0 | 0 | 988 | 2657.94 | 87.96% | -13.27% |
| 48 | F_01_scan_laplacian | 25619 | 1490 | 2559 | 22752 | 22752 | 3665.29 | — | — |
| 48 | G_11 | 2477 | 2163 | 0 | 0 | 2027 | 4879.46 | 90.33% | -45.17% |

### Cumulative outcomes by stratum

Each arm column reports U / C / G. Each axis partitions the same opportunities.

| Axis | Level | Opportunities | F_00_bundle | F_01_bundle | F_00_scan | F_01_scan | F_01_scan_laplacian | H_10 | G_11 | I_HV(G) |
|---|---|---|---|---|---|---|---|---|---|---|
| T | 12 | 432 | 293.0667 / 20.1000 / 272.9667 | 369.7667 / 54.5100 / 315.2567 | 293.0667 / 8.7000 / 284.3667 | 366.0500 / 42.3300 / 323.7200 | 366.0333 / 43.0500 / 322.9833 | 293.0667 / 8.7000 / 284.3667 | 369.2333 / 41.2500 / 327.9833 | 4.2633 |
| T | 24 | 864 | 596.9667 / 24.5400 / 572.4267 | 744.1500 / 90.4500 / 653.7000 | 596.9667 / 28.7400 / 568.2267 | 727.9167 / 97.3200 / 630.5967 | 728.8167 / 99.6600 / 629.1567 | 596.9667 / 10.4400 / 586.5267 | 744.2833 / 73.6800 / 670.6033 | 21.7067 |
| T | 48 | 1728 | 1179.0333 / 28.2600 / 1150.7733 | 1472.3167 / 153.9300 / 1318.3867 | 1179.0333 / 76.6800 / 1102.3533 | 1436.5667 / 216.5100 / 1220.0567 | 1436.2333 / 216.6900 / 1219.5433 | 1179.0333 / 11.1600 / 1167.8733 | 1469.6333 / 133.6800 / 1335.9533 | 50.3767 |
| sigma | 0.0 | 1008 | 678.4667 / 23.9400 / 654.5267 | 865.5500 / 104.1900 / 761.3600 | 678.4667 / 37.7400 / 640.7267 | 844.7167 / 121.2000 / 723.5167 | 843.8667 / 121.2600 / 722.6067 | 678.4667 / 9.8400 / 668.6267 | 866.0500 / 86.3100 / 779.7400 | 28.3233 |
| sigma | 0.06 | 1008 | 697.6667 / 24.6600 / 673.0067 | 880.9667 / 103.3800 / 777.5867 | 697.6667 / 38.3400 / 659.3267 | 860.1167 / 120.9600 / 739.1567 | 861.1167 / 122.2800 / 738.8367 | 697.6667 / 10.3800 / 687.2867 | 880.6333 / 86.2800 / 794.3533 | 27.2367 |
| sigma | 0.12 | 1008 | 692.9333 / 24.3000 / 668.6333 | 839.7167 / 91.3200 / 748.3967 | 692.9333 / 38.0400 / 654.8933 | 825.7000 / 114.0000 / 711.7000 | 826.1000 / 115.8600 / 710.2400 | 692.9333 / 10.0800 / 682.8533 | 836.4667 / 76.0200 / 760.4467 | 20.7867 |
| p_fault | 0.1 | 1512 | 1019.2167 / 32.5800 / 986.6367 | 1293.8000 / 144.5700 / 1149.2300 | 1019.2167 / 55.0200 / 964.1967 | 1261.1833 / 176.2800 / 1084.9033 | 1261.2500 / 178.1400 / 1083.1100 | 1019.2167 / 13.0200 / 1006.1967 | 1290.2333 / 119.0700 / 1171.1633 | 44.2600 |
| p_fault | 0.4 | 1512 | 1049.8500 / 40.3200 / 1009.5300 | 1292.4333 / 154.3200 / 1138.1133 | 1049.8500 / 59.1000 / 990.7500 | 1269.3500 / 179.8800 / 1089.4700 | 1269.8333 / 181.2600 / 1088.5733 | 1049.8500 / 17.2800 / 1032.5700 | 1292.9167 / 129.5400 / 1163.3767 | 32.0867 |
| family | Fam_A | 1008 | 881.4000 / 24.1800 / 857.2200 | 1108.2500 / 109.5600 / 998.6900 | 881.4000 / 38.1000 / 843.3000 | 1107.3000 / 150.2700 / 957.0300 | 1107.2000 / 150.3900 / 956.8100 | 881.4000 / 10.2000 / 871.2000 | 1107.1000 / 90.9900 / 1016.1100 | 31.1800 |
| family | Fam_B | 1008 | 577.5000 / 24.7200 / 552.7800 | 792.6500 / 110.2500 / 682.4000 | 577.5000 / 38.1600 / 539.3400 | 790.9000 / 150.4800 / 640.4200 | 790.0500 / 150.7500 / 639.3000 | 577.5000 / 10.2000 / 567.3000 | 789.0500 / 91.5000 / 697.5500 | 29.1700 |
| family | Fam_C | 1008 | 610.1667 / 24.0000 / 586.1667 | 685.3333 / 79.0800 / 606.2533 | 610.1667 / 37.8600 / 572.3067 | 632.3333 / 55.4100 / 576.9233 | 633.8333 / 58.2600 / 575.5733 | 610.1667 / 9.9000 / 600.2667 | 687.0000 / 66.1200 / 620.8800 | 15.9967 |

## Sensitivity slices

Each level reruns the policy on the same 36 streams at σ = 0.12, crossing all six matchings, three horizons and two fault probabilities under generous verification. Identical baseline cells are shared across slices. Tables show cumulative values. Abstention means no purchase. The JSON includes work and economic totals for every arm.

| Axis | Level | G_11 U | C | G | Reads | Abstentions | Calibration only | Early stops | Guard flags | Direct pools | Quarantined cells | Depth-2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tariff | 0.015 | 852.683333 | 51.330000 | 801.353333 | 2750 | 4 | 1 | 26 | 0 | 0 | 194 | 0 |
| tariff | 0.03 | 836.466667 | 76.020000 | 760.446667 | 2198 | 174 | 5 | 30 | 0 | 0 | 144 | 0 |
| tariff | 0.06 | 782.983333 | 82.920000 | 700.063333 | 1214 | 529 | 1 | 22 | 0 | 0 | 64 | 0 |
| misspec | exact | 836.466667 | 76.020000 | 760.446667 | 2198 | 174 | 5 | 30 | 0 | 0 | 144 | 0 |
| misspec | moderate | 833.283333 | 75.840000 | 757.443333 | 2192 | 178 | 5 | 28 | 0 | 0 | 144 | 0 |
| misspec | severe | 824.650000 | 74.970000 | 749.680000 | 2163 | 198 | 20 | 35 | 230 | 0 | 149 | 0 |
| sensor | Inst_A | 850.283333 | 76.650000 | 773.633333 | 2219 | 84 | 2 | 33 | 0 | 926 | 106 | 0 |
| sensor | Inst_B | 836.466667 | 76.020000 | 760.446667 | 2198 | 174 | 5 | 30 | 0 | 0 | 144 | 0 |
| sensor | Inst_C | 823.866667 | 78.420000 | 745.446667 | 2282 | 296 | 0 | 27 | 0 | 0 | 170 | 295 |

Inst_A pools direct instrument references. Inst_C adds an abrupt change at handoff and a symmetric piecewise-linear response. Two endpoint references leave the interior shape ambiguous. A reserved child buys a quarter-level reference and the parent uses its nearest shape in the channel likelihood. Every active arm has the same option. Counts refer to actual child probes.

### Theorem B and negative transfer

One observed edge has a slope perturbation of twice the listed absolute target bias. The online guard count above includes flagged posterior queries and local overrides, excluding stale-version denials. An unseen-only defect cannot be detected before a local check. An incomplete cycle also limits protection.

The separate balanced audit uses fresh, metered unit-span references in the initial epoch. Each stream buys n = 3 independent pairs per observed edge and m = 1 per target. None enter online decisions. At τ² = 2σ² = 0.0288, crossed variance is 3τ²/(2n) = 0.0144 and the MSE tie occurs at absolute bias 0.12. The analytic ratio divides crossed MSE by local MSE. Empirical errors average all three targets. The guarded estimate uses the paid local reference when the cycle test rejects at α = 0.01.

| Regime | Bias | Analytic ratio | Rejected / 36 | Crossed MSE | Local MSE | Guarded MSE | Reads | C |
|---|---|---|---|---|---|---|---|---|
| exact | 0.00 | 0.50 | 0 | 0.014087 | 0.027162 | 0.014087 | 1512 | 45.36 |
| moderate | 0.12 | 1.00 | 5 | 0.025708 | 0.027162 | 0.025249 | 1512 | 45.36 |
| severe | 0.72 | 18.50 | 36 | 0.515816 | 0.027162 | 0.027162 | 1512 | 45.36 |

## Frozen-prefix interventions

Each of the 36 restricted streams forks after its training half. Selection uses a reachable held-out contrast where possible and the observed source with greatest predicted variance reduction. The binding cut blocks one decoder-policy pair until local repair. The evidence cut removes one source block. The calibration cut removes the target instrument’s frozen calibration blocks. The policy cut permits recompilation. The dependency cut expunges the index and requires a fresh scan each round.

Δ subtracts the intervened suffix from the factual suffix. Changes count first actions and acquisition protocols separately. Variance and reads subtract factual from intervened. Variance is the sum of decision-time posterior variances, using the planner prior of 2 when no safe estimate exists. Negative extra reads can reflect abstention. All totals preserve the same verification cap and the original prefix payments.

| Cut | ΔU_tr | ΔC_tr | ΔG_tr | Actions changed | Protocols changed | Variance increase | Extra reads | Fallbacks |
|---|---|---|---|---|---|---|---|---|
| binding_deletion | -1.750000 | -1.470000 | -0.280000 | 8 | 29 | -0.905600 | 49 | 0 |
| evidence_deletion | -1.150000 | -1.680000 | 0.530000 | 17 | 36 | -2.488800 | 56 | 0 |
| dependency_deletion | 7.833333 | -32.130000 | 39.963333 | 89 | 338 | 193.693600 | 297 | 467 |
| calibration_deletion | -2.483333 | -2.190000 | -0.293333 | 25 | 51 | 5.473600 | 73 | 0 |
| policy_deletion | 0.000000 | -2.040000 | 2.040000 | 0 | 0 | 0.000000 | 0 | 0 |

## Exploratory quarter-span factorial with generous verification

### 108 streams and 3024 opportunities

| Arm | Total U | Total C | Total G | Mean U/T | Mean C/T | Mean G/T |
|---|---|---|---|---|---|---|
| F_00_bundle | 2069.066667 | 72.900000 | 1996.166667 | 0.683880 | 0.030428 | 0.653452 |
| F_01_bundle | 2541.700000 | 282.360000 | 2259.340000 | 0.841168 | 0.101215 | 0.739953 |
| F_00_scan | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| F_01_scan | 2553.250000 | 231.750000 | 2321.500000 | 0.845001 | 0.080035 | 0.764966 |
| F_01_scan_laplacian | 2563.250000 | 239.850000 | 2323.400000 | 0.849958 | 0.083744 | 0.766214 |
| H_10 | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| G_11 | 2563.250000 | 239.850000 | 2323.400000 | 0.849958 | 0.083744 | 0.766214 |

### Paired effects

Each contrast subtracts the named arm from G_11. Interaction is G_11 − H_10 − F_01_scan + F_00_scan on net payoff. The mean and both 95% intervals weight streams equally after dividing by T. The percentile bootstrap uses 4,096 shared stream resamples with seed 5059137. Wins and one-sided tests favor lower C and higher U, G and interaction. The exact sign test drops ties within 1e−12 of zero in stream totals (p = 1 for all ties). Constant samples have undefined t-test p-values. All p-values are unadjusted.

| Comparator | Effect | Total | Mean | t CI | Bootstrap CI | W/T/L | t p (two) | t p (one) | Sign p (two) | Sign p (one) |
|---|---|---|---|---|---|---|---|---|---|---|
| F_01_scan_laplacian | U | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_scan_laplacian | C | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_scan_laplacian | G | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_scan | U | 10.000000 | 0.004958 | [0.002730, 0.007185] | [0.002909, 0.007320] | 29/69/10 | 2.4497e-05 | 1.2249e-05 | 0.0033778 | 0.0016889 |
| F_01_scan | C | 8.100000 | 0.003709 | [0.002432, 0.004987] | [0.002541, 0.005006] | 7/59/42 | 8.2931e-08 | 1 | 3.6246e-07 | 1 |
| F_01_scan | G | 1.900000 | 0.001248 | [-0.000072, 0.002568] | [-0.000019, 0.002586] | 27/54/27 | 0.063538 | 0.031769 | 1 | 0.55404 |
| F_01_bundle | U | 21.550000 | 0.008790 | [0.004543, 0.013037] | [0.004848, 0.013146] | 40/54/14 | 7.9846e-05 | 3.9923e-05 | 0.00053544 | 0.00026772 |
| F_01_bundle | C | -42.510000 | -0.017471 | [-0.019594, -0.015349] | [-0.019641, -0.015280] | 100/2/6 | 8.4482e-31 | 4.2241e-31 | 4.4679e-23 | 2.234e-23 |
| F_01_bundle | G | 64.060000 | 0.026261 | [0.022143, 0.030379] | [0.022310, 0.030546] | 103/0/5 | 5.831e-23 | 2.9155e-23 | 7.213e-25 | 3.6065e-25 |
| Interaction | I_HV(G) | 1.900000 | 0.001248 | [-0.000072, 0.002568] | [-0.000019, 0.002586] | 27/54/27 | 0.063538 | 0.031769 | 1 | 0.55404 |

### Work and decisions

Wall times are summed worker milliseconds and vary between runs. Lag is the sum of delays over detected faults.

| Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Fail closed |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 3024 | 0 | 0 | 0 | 3024 | 529.87 | 0 |
| F_01_bundle | 6666 | 0 | 0 | 0 | 6666 | 6204.32 | 0 |
| F_00_scan | 52920 | 0 | 3024 | 52920 | 52920 | 894.22 | 0 |
| F_01_scan | 77523 | 4311 | 6916 | 52920 | 52920 | 7773.41 | 0 |
| F_01_scan_laplacian | 78936 | 8250 | 6962 | 52920 | 52920 | 9762.61 | 0 |
| H_10 | 3024 | 0 | 0 | 0 | 3024 | 565.82 | 0 |
| G_11 | 4411 | 5631 | 0 | 0 | 3497 | 9228.39 | 0 |

| Arm | Reads | Calibration only | Early stops | Faults detected | Lag | Affected before detection | Abstain |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_bundle | 6982 | 25 | 108 | 720 | 0 | 0 | 532 |
| F_00_scan | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_scan | 6715 | 14 | 115 | 720 | 0 | 0 | 463 |
| F_01_scan_laplacian | 6985 | 29 | 125 | 720 | 0 | 0 | 354 |
| H_10 | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| G_11 | 6985 | 29 | 125 | 720 | 0 | 0 | 354 |

### Work by horizon

Savings compare G_11 with F_01_scan_laplacian at the same horizon.

| T | Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Ops saved | Rebuilds saved |
|---|---|---|---|---|---|---|---|---|---|
| 12 | F_01_scan_laplacian | 4697 | 1971 | 1063 | 2376 | 2376 | 1514.68 | — | — |
| 12 | G_11 | 687 | 1616 | 0 | 0 | 488 | 1374.22 | 85.37% | 18.01% |
| 24 | F_01_scan_laplacian | 16206 | 2417 | 2009 | 9936 | 9936 | 3037.45 | — | — |
| 24 | G_11 | 1270 | 1669 | 0 | 0 | 989 | 2719.89 | 92.16% | 30.95% |
| 48 | F_01_scan_laplacian | 58033 | 3862 | 3890 | 40608 | 40608 | 5210.48 | — | — |
| 48 | G_11 | 2454 | 2346 | 0 | 0 | 2020 | 5134.28 | 95.77% | 39.25% |

### Cumulative outcomes by stratum

Each arm column reports U / C / G. Each axis partitions the same opportunities.

| Axis | Level | Opportunities | F_00_bundle | F_01_bundle | F_00_scan | F_01_scan | F_01_scan_laplacian | H_10 | G_11 | I_HV(G) |
|---|---|---|---|---|---|---|---|---|---|---|
| T | 12 | 432 | 293.0667 / 20.1000 / 272.9667 | 362.2000 / 52.2000 / 310.0000 | 293.0667 / 8.7000 / 284.3667 | 364.2500 / 38.3100 / 325.9400 | 367.7500 / 40.5900 / 327.1600 | 293.0667 / 8.7000 / 284.3667 | 367.7500 / 40.5900 / 327.1600 | 1.2200 |
| T | 24 | 864 | 596.9667 / 24.5400 / 572.4267 | 732.3167 / 85.7400 / 646.5767 | 596.9667 / 10.4400 / 586.5267 | 734.4833 / 68.2200 / 666.2633 | 739.6833 / 72.5100 / 667.1733 | 596.9667 / 10.4400 / 586.5267 | 739.6833 / 72.5100 / 667.1733 | 0.9100 |
| T | 48 | 1728 | 1179.0333 / 28.2600 / 1150.7733 | 1447.1833 / 144.4200 / 1302.7633 | 1179.0333 / 11.1600 / 1167.8733 | 1454.5167 / 125.2200 / 1329.2967 | 1455.8167 / 126.7500 / 1329.0667 | 1179.0333 / 11.1600 / 1167.8733 | 1455.8167 / 126.7500 / 1329.0667 | -0.2300 |
| sigma | 0.0 | 1008 | 678.4667 / 23.9400 / 654.5267 | 865.5500 / 104.1900 / 761.3600 | 678.4667 / 9.8400 / 668.6267 | 865.5500 / 85.6500 / 779.9000 | 866.0500 / 86.3100 / 779.7400 | 678.4667 / 9.8400 / 668.6267 | 866.0500 / 86.3100 / 779.7400 | -0.1600 |
| sigma | 0.06 | 1008 | 697.6667 / 24.6600 / 673.0067 | 865.3500 / 96.7500 / 768.6000 | 697.6667 / 10.3800 / 687.2867 | 868.6000 / 78.6300 / 789.9700 | 872.9833 / 81.4500 / 791.5333 | 697.6667 / 10.3800 / 687.2867 | 872.9833 / 81.4500 / 791.5333 | 1.5633 |
| sigma | 0.12 | 1008 | 692.9333 / 24.3000 / 668.6333 | 810.8000 / 81.4200 / 729.3800 | 692.9333 / 10.0800 / 682.8533 | 819.1000 / 67.4700 / 751.6300 | 824.2167 / 72.0900 / 752.1267 | 692.9333 / 10.0800 / 682.8533 | 824.2167 / 72.0900 / 752.1267 | 0.4967 |
| p_fault | 0.1 | 1512 | 1019.2167 / 32.5800 / 986.6367 | 1269.5167 / 137.9400 / 1131.5767 | 1019.2167 / 13.0200 / 1006.1967 | 1279.3000 / 112.5300 / 1166.7700 | 1285.5333 / 116.8200 / 1168.7133 | 1019.2167 / 13.0200 / 1006.1967 | 1285.5333 / 116.8200 / 1168.7133 | 1.9433 |
| p_fault | 0.4 | 1512 | 1049.8500 / 40.3200 / 1009.5300 | 1272.1833 / 144.4200 / 1127.7633 | 1049.8500 / 17.2800 / 1032.5700 | 1273.9500 / 119.2200 / 1154.7300 | 1277.7167 / 123.0300 / 1154.6867 | 1049.8500 / 17.2800 / 1032.5700 | 1277.7167 / 123.0300 / 1154.6867 | -0.0433 |
| family | Fam_A | 1008 | 881.4000 / 24.1800 / 857.2200 | 1095.0500 / 108.4800 / 986.5700 | 881.4000 / 10.2000 / 871.2000 | 1100.7500 / 90.1500 / 1010.6000 | 1101.4000 / 90.2400 / 1011.1600 | 881.4000 / 10.2000 / 871.2000 | 1101.4000 / 90.2400 / 1011.1600 | 0.5600 |
| family | Fam_B | 1008 | 577.5000 / 24.7200 / 552.7800 | 782.1500 / 109.0500 / 673.1000 | 577.5000 / 10.2000 / 567.3000 | 783.5000 / 90.9300 / 692.5700 | 784.3500 / 90.8700 / 693.4800 | 577.5000 / 10.2000 / 567.3000 | 784.3500 / 90.8700 / 693.4800 | 0.9100 |
| family | Fam_C | 1008 | 610.1667 / 24.0000 / 586.1667 | 664.5000 / 64.8300 / 599.6700 | 610.1667 / 9.9000 / 600.2667 | 669.0000 / 50.6700 / 618.3300 | 677.5000 / 58.7400 / 618.7600 | 610.1667 / 9.9000 / 600.2667 | 677.5000 / 58.7400 / 618.7600 | 0.4300 |

## Exploratory quarter-span factorial with restricted verification

### 108 streams and 3024 opportunities

| Arm | Total U | Total C | Total G | Mean U/T | Mean C/T | Mean G/T |
|---|---|---|---|---|---|---|
| F_00_bundle | 2069.066667 | 72.900000 | 1996.166667 | 0.683880 | 0.030428 | 0.653452 |
| F_01_bundle | 2541.700000 | 282.360000 | 2259.340000 | 0.841168 | 0.101215 | 0.739953 |
| F_00_scan | 2069.066667 | 114.120000 | 1954.946667 | 0.683880 | 0.032593 | 0.651287 |
| F_01_scan | 2508.750000 | 351.270000 | 2157.480000 | 0.832382 | 0.109699 | 0.722683 |
| F_01_scan_laplacian | 2509.333333 | 355.680000 | 2153.653333 | 0.832838 | 0.112083 | 0.720755 |
| H_10 | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| G_11 | 2563.250000 | 239.850000 | 2323.400000 | 0.849958 | 0.083744 | 0.766214 |

### Paired effects

Each contrast subtracts the named arm from G_11. Interaction is G_11 − H_10 − F_01_scan + F_00_scan on net payoff. The mean and both 95% intervals weight streams equally after dividing by T. The percentile bootstrap uses 4,096 shared stream resamples with seed 5059137. Wins and one-sided tests favor lower C and higher U, G and interaction. The exact sign test drops ties within 1e−12 of zero in stream totals (p = 1 for all ties). Constant samples have undefined t-test p-values. All p-values are unadjusted.

| Comparator | Effect | Total | Mean | t CI | Bootstrap CI | W/T/L | t p (two) | t p (one) | Sign p (two) | Sign p (one) |
|---|---|---|---|---|---|---|---|---|---|---|
| F_01_scan_laplacian | U | 53.916667 | 0.017120 | [0.013055, 0.021185] | [0.013308, 0.021015] | 76/23/9 | 2.6745e-13 | 1.3372e-13 | 2.4054e-14 | 1.2027e-14 |
| F_01_scan_laplacian | C | -115.830000 | -0.028339 | [-0.032205, -0.024473] | [-0.032160, -0.024495] | 95/10/3 | 4.5224e-27 | 2.2612e-27 | 9.9048e-25 | 4.9524e-25 |
| F_01_scan_laplacian | G | 169.746667 | 0.045459 | [0.039690, 0.051228] | [0.039611, 0.051196] | 100/5/3 | 2.2978e-29 | 1.1489e-29 | 3.5934e-26 | 1.7967e-26 |
| F_01_scan | U | 54.500000 | 0.017577 | [0.013678, 0.021475] | [0.013923, 0.021352] | 77/21/10 | 1.278e-14 | 6.3899e-15 | 5.9176e-14 | 2.9588e-14 |
| F_01_scan | C | -111.420000 | -0.025955 | [-0.030237, -0.021673] | [-0.030212, -0.021651] | 88/7/13 | 1.4421e-21 | 7.2107e-22 | 7.5206e-15 | 3.7603e-15 |
| F_01_scan | G | 165.920000 | 0.043531 | [0.037833, 0.049230] | [0.037875, 0.049262] | 99/5/4 | 2.2714e-28 | 1.1357e-28 | 9.0788e-25 | 4.5394e-25 |
| F_01_bundle | U | 21.550000 | 0.008790 | [0.004543, 0.013037] | [0.004848, 0.013146] | 40/54/14 | 7.9846e-05 | 3.9923e-05 | 0.00053544 | 0.00026772 |
| F_01_bundle | C | -42.510000 | -0.017471 | [-0.019594, -0.015349] | [-0.019641, -0.015280] | 100/2/6 | 8.4482e-31 | 4.2241e-31 | 4.4679e-23 | 2.234e-23 |
| F_01_bundle | G | 64.060000 | 0.026261 | [0.022143, 0.030379] | [0.022310, 0.030546] | 103/0/5 | 5.831e-23 | 2.9155e-23 | 7.213e-25 | 3.6065e-25 |
| Interaction | I_HV(G) | 82.100000 | 0.023832 | [0.019954, 0.027711] | [0.020100, 0.027623] | 95/5/8 | 6.1447e-22 | 3.0723e-22 | 5.1098e-20 | 2.5549e-20 |

### Work and decisions

Wall times are summed worker milliseconds and vary between runs. Lag is the sum of delays over detected faults.

| Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Fail closed |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 3024 | 0 | 0 | 0 | 3024 | 535.26 | 0 |
| F_01_bundle | 6666 | 0 | 0 | 0 | 6666 | 6357.17 | 0 |
| F_00_scan | 33444 | 0 | 3024 | 33444 | 33444 | 805.47 | 1440 |
| F_01_scan | 40115 | 1754 | 5170 | 33444 | 33444 | 6692.78 | 2023 |
| F_01_scan_laplacian | 40379 | 4627 | 5198 | 33444 | 33444 | 7581.89 | 2081 |
| H_10 | 3024 | 0 | 0 | 0 | 3024 | 568.30 | 0 |
| G_11 | 4411 | 5631 | 0 | 0 | 3497 | 9387.83 | 0 |

| Arm | Reads | Calibration only | Early stops | Faults detected | Lag | Affected before detection | Abstain |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_bundle | 6982 | 25 | 108 | 720 | 0 | 0 | 532 |
| F_00_scan | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_scan | 7905 | 60 | 81 | 720 | 0 | 0 | 831 |
| F_01_scan_laplacian | 8052 | 89 | 82 | 720 | 0 | 0 | 780 |
| H_10 | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| G_11 | 6985 | 29 | 125 | 720 | 0 | 0 | 354 |

### Work by horizon

Savings compare G_11 with F_01_scan_laplacian at the same horizon.

| T | Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Ops saved | Rebuilds saved |
|---|---|---|---|---|---|---|---|---|---|
| 12 | F_01_scan_laplacian | 4182 | 1676 | 1041 | 2376 | 2376 | 1426.83 | — | — |
| 12 | G_11 | 687 | 1616 | 0 | 0 | 488 | 1455.73 | 83.57% | 3.58% |
| 24 | F_01_scan_laplacian | 10567 | 1463 | 1598 | 8316 | 8316 | 2415.06 | — | — |
| 24 | G_11 | 1270 | 1669 | 0 | 0 | 989 | 2845.55 | 87.98% | -14.08% |
| 48 | F_01_scan_laplacian | 25630 | 1488 | 2559 | 22752 | 22752 | 3740.00 | — | — |
| 48 | G_11 | 2454 | 2346 | 0 | 0 | 2020 | 5086.56 | 90.43% | -57.66% |

### Cumulative outcomes by stratum

Each arm column reports U / C / G. Each axis partitions the same opportunities.

| Axis | Level | Opportunities | F_00_bundle | F_01_bundle | F_00_scan | F_01_scan | F_01_scan_laplacian | H_10 | G_11 | I_HV(G) |
|---|---|---|---|---|---|---|---|---|---|---|
| T | 12 | 432 | 293.0667 / 20.1000 / 272.9667 | 362.2000 / 52.2000 / 310.0000 | 293.0667 / 8.7000 / 284.3667 | 362.2167 / 40.2900 / 321.9267 | 362.5667 / 42.1200 / 320.4467 | 293.0667 / 8.7000 / 284.3667 | 367.7500 / 40.5900 / 327.1600 | 5.2333 |
| T | 24 | 864 | 596.9667 / 24.5400 / 572.4267 | 732.3167 / 85.7400 / 646.5767 | 596.9667 / 28.7400 / 568.2267 | 719.6667 / 96.5400 / 623.1267 | 720.4000 / 99.0000 / 621.4000 | 596.9667 / 10.4400 / 586.5267 | 739.6833 / 72.5100 / 667.1733 | 25.7467 |
| T | 48 | 1728 | 1179.0333 / 28.2600 / 1150.7733 | 1447.1833 / 144.4200 / 1302.7633 | 1179.0333 / 76.6800 / 1102.3533 | 1426.8667 / 214.4400 / 1212.4267 | 1426.3667 / 214.5600 / 1211.8067 | 1179.0333 / 11.1600 / 1167.8733 | 1455.8167 / 126.7500 / 1329.0667 | 51.1200 |
| sigma | 0.0 | 1008 | 678.4667 / 23.9400 / 654.5267 | 865.5500 / 104.1900 / 761.3600 | 678.4667 / 37.7400 / 640.7267 | 844.7167 / 121.2000 / 723.5167 | 843.8667 / 121.2600 / 722.6067 | 678.4667 / 9.8400 / 668.6267 | 866.0500 / 86.3100 / 779.7400 | 28.3233 |
| sigma | 0.06 | 1008 | 697.6667 / 24.6600 / 673.0067 | 865.3500 / 96.7500 / 768.6000 | 697.6667 / 38.3400 / 659.3267 | 854.0333 / 119.2500 / 734.7833 | 855.0667 / 121.5600 / 733.5067 | 697.6667 / 10.3800 / 687.2867 | 872.9833 / 81.4500 / 791.5333 | 28.7900 |
| sigma | 0.12 | 1008 | 692.9333 / 24.3000 / 668.6333 | 810.8000 / 81.4200 / 729.3800 | 692.9333 / 38.0400 / 654.8933 | 810.0000 / 110.8200 / 699.1800 | 810.4000 / 112.8600 / 697.5400 | 692.9333 / 10.0800 / 682.8533 | 824.2167 / 72.0900 / 752.1267 | 24.9867 |
| p_fault | 0.1 | 1512 | 1019.2167 / 32.5800 / 986.6367 | 1269.5167 / 137.9400 / 1131.5767 | 1019.2167 / 55.0200 / 964.1967 | 1249.0500 / 174.0000 / 1075.0500 | 1249.7833 / 176.7300 / 1073.0533 | 1019.2167 / 13.0200 / 1006.1967 | 1285.5333 / 116.8200 / 1168.7133 | 51.6633 |
| p_fault | 0.4 | 1512 | 1049.8500 / 40.3200 / 1009.5300 | 1272.1833 / 144.4200 / 1127.7633 | 1049.8500 / 59.1000 / 990.7500 | 1259.7000 / 177.2700 / 1082.4300 | 1259.5500 / 178.9500 / 1080.6000 | 1049.8500 / 17.2800 / 1032.5700 | 1277.7167 / 123.0300 / 1154.6867 | 30.4367 |
| family | Fam_A | 1008 | 881.4000 / 24.1800 / 857.2200 | 1095.0500 / 108.4800 / 986.5700 | 881.4000 / 38.1000 / 843.3000 | 1093.9500 / 148.2900 / 945.6600 | 1093.8500 / 148.5900 / 945.2600 | 881.4000 / 10.2000 / 871.2000 | 1101.4000 / 90.2400 / 1011.1600 | 37.6000 |
| family | Fam_B | 1008 | 577.5000 / 24.7200 / 552.7800 | 782.1500 / 109.0500 / 673.1000 | 577.5000 / 38.1600 / 539.3400 | 784.3000 / 148.9500 / 635.3500 | 782.6500 / 149.2200 / 633.4300 | 577.5000 / 10.2000 / 567.3000 | 784.3500 / 90.8700 / 693.4800 | 30.1700 |
| family | Fam_C | 1008 | 610.1667 / 24.0000 / 586.1667 | 664.5000 / 64.8300 / 599.6700 | 610.1667 / 37.8600 / 572.3067 | 630.5000 / 54.0300 / 576.4700 | 632.8333 / 57.8700 / 574.9633 | 610.1667 / 9.9000 / 600.2667 | 677.5000 / 58.7400 / 618.7600 | 14.3300 |
