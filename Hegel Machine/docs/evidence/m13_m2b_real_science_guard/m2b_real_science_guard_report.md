# M2b real-science guard and sensor acquisition

## B1-3A results across eight frozen lineages

All 15 arms scored all 418 terminal probes (5,227 rows), including each retrospective probe exactly once. This offline study fits numerical models on the frozen V1 splits with zero LLM calls. Mean through Worst summarize uncapped probe RMSE divided by public tolerance (NRMSE). Direct and fallback are fractions of probes. The last three columns count probes. Composite is the union of the two failure conditions.

| Arm | Probes | Direct | Fallback | Mean | Median | P90 | CVaR90 | Worst | Worst R² | Median R² | Pooled R² | R² < 0 | NRMSE > 5 | Composite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | 418 | 100.00% | 0.00% | 6.8156 | 0.6627 | 2.7087 | 61.7115 | 480.0192 | -140173.7928 | 0.8671 | -42.5692 | 68 | 32 | 75 |
| F_clip | 418 | 100.00% | 0.00% | 1.4051 | 0.6627 | 3.9969 | 7.6402 | 19.4293 | -43.0714 | 0.8272 | 0.8586 | 78 | 38 | 83 |
| F_always_fallback | 418 | 0.00% | 100.00% | 1.0947 | 0.7682 | 2.0206 | 4.1965 | 9.1938 | -9.9957 | 0.7689 | 0.9082 | 65 | 11 | 67 |
| F1 | 418 | 40.43% | 59.57% | 1.0329 | 0.6782 | 1.8161 | 4.3109 | 9.1938 | -9.9228 | 0.8682 | 0.9074 | 53 | 13 | 57 |
| F_always_fallback_crossfit | 418 | 0.00% | 100.00% | 1.2350 | 0.8784 | 1.9796 | 4.3430 | 10.2925 | -3.1104 | 0.7433 | 0.8601 | 61 | 12 | 64 |
| F1_crossfit | 418 | 40.43% | 59.57% | 1.1378 | 0.7286 | 1.9796 | 4.4569 | 10.2925 | -3.1337 | 0.8757 | 0.8613 | 57 | 14 | 62 |
| G0 | 418 | 100.00% | 0.00% | 5.4082 | 0.6575 | 2.3642 | 47.7260 | 359.7801 | -78744.7279 | 0.8754 | -23.9231 | 54 | 28 | 63 |
| G_clip | 418 | 100.00% | 0.00% | 1.3793 | 0.6582 | 3.9619 | 7.3588 | 15.0728 | -38.5899 | 0.8102 | 0.8656 | 68 | 38 | 75 |
| G_always_fallback | 418 | 0.00% | 100.00% | 1.0194 | 0.8336 | 1.8184 | 2.7278 | 7.9565 | -7.0690 | 0.7870 | 0.9257 | 56 | 2 | 57 |
| G1 | 418 | 38.28% | 61.72% | 0.9171 | 0.7071 | 1.7926 | 2.7626 | 8.0639 | -7.0562 | 0.8821 | 0.9275 | 48 | 3 | 50 |
| G0_matched_blend | 418 | 100.00% | 0.00% | 5.4082 | 0.6575 | 2.3642 | 47.7260 | 359.7801 | -78744.7279 | 0.8754 | -23.9231 | 54 | 28 | 63 |
| G_always_fallback_matched | 418 | 0.00% | 100.00% | 1.0399 | 0.7828 | 1.9301 | 3.5931 | 8.3729 | -5.4558 | 0.7565 | 0.9216 | 52 | 7 | 56 |
| G1_matched_blend | 418 | 38.28% | 61.72% | 0.9713 | 0.6787 | 1.8244 | 3.6506 | 8.4357 | -5.4073 | 0.8739 | 0.9218 | 41 | 8 | 46 |
| G_always_fallback_crossfit | 418 | 0.00% | 100.00% | 1.1029 | 0.8142 | 1.8887 | 3.6356 | 9.0418 | -4.2225 | 0.7566 | 0.8901 | 59 | 10 | 62 |
| G1_crossfit | 418 | 38.28% | 61.72% | 1.0236 | 0.7019 | 1.8634 | 3.6876 | 8.9933 | -3.6190 | 0.8774 | 0.8915 | 50 | 11 | 54 |

### What selective routing contributes

F1 and G1 each improve mean NRMSE and composite counts over their always-fallback controls while increasing CVaR90. For G1 versus G_always_fallback, mean NRMSE is 0.9171 versus 1.0194, composites are 50 versus 57, and CVaR90 is 2.7626 versus 2.7278. The tail improvement over raw predictions therefore owes much to the fallback estimator.

Holding consensus at 25%, selective routing lowers mean NRMSE and composite count versus G_always_fallback_matched, with slightly higher CVaR90 and worst error. Raising fallback consensus to 75% in G1 improves mean and tail loss versus G1_matched_blend while adding 4 composite failures. The original G0 and G0_matched_blend share a direct prediction.

F1_crossfit and G1_crossfit each have higher mean, CVaR90 and worst NRMSE than both their original selective and original always-fallback controls. Their composite counts fall between those controls. Against their own cross-fitted always-fallback arms, selective routing improves the mean and composite count in both families and increases CVaR90. These comparisons are descriptive because variants and suites share observations.

On historical C-MAPSS, G0 to G1 changes negative R² from 30 to 38, NRMSE above 5 from 7 to 2, and their union from 32 to 39. Among 80 probes with target standard deviation below tolerance, composites rise from 26 to 33. This accounts for the full net increase. Small target spread makes R² sensitive to modest errors. The split is a scoring diagnostic only.

## B1-3B prospective FD003 results

The 50 confirmation engines were **held out from prospective fitting and previously scored in the M2b ledger at c2cecadec**. Across both frozen L2 variants, 29/50 appear online. Including nested calibration raises L2 overlap to 37/50. Historical training IDs include cycle 100 for engines 6, 25, 95, 97. The audit uses unit and cycle identifiers only after all decisions are committed. It matches public training cycle sets to separate online domains from nested records. Both subset analyses reuse the original confirmation forecasts.

Higher mean G is better. The two fixed purchases are s15, then s14. On the full cohort, Fixed_2_Sensor leads at 0.005 and Fixed_1_Sensor leads at 0.015 and 0.060. The three adaptive arms tie for first at 0.030. Every full-cohort paired interval against the one- and two-sensor controls includes zero. The small subsets share engines with the full cohort, so their estimates are dependent and imprecise.

The cached flat and graph policies use the same index and guarded decision rule by design. Their identical predictions, payoff and verification counts provide no evidence of a graph advantage. The scan diagnostic rebuilds the index from 50 rows per engine. Comparisons with unconditional controls combine purchase timing, sensor choice and guard shrinkage.

### How the adaptive policy spent its budget

| Tariff | Reads/engine | Zero reads | Bought despite passive clearance | First sensors purchased | Distinct paths |
| --- | --- | --- | --- | --- | --- |
| 0.005 | 3.46 | 0 | 21 | s14 (16), s15 (33), s3 (1) | 25 |
| 0.015 | 2.04 | 0 | 21 | s14 (15), s15 (34), s3 (1) | 9 |
| 0.030 | 1.10 | 0 | 21 | s14 (1), s15 (49) | 3 |
| 0.060 | 0.58 | 21 | 10 | s15 (29) | 2 |

Paths count distinct ordered sequences including the empty sequence. First and First two count distinct prefixes among engines buying at least one and two sensors respectively. At 0.060 the variation is entirely between stopping immediately and buying s15. At lower tariffs the identity of the first sensor also varies.

RMSE and CVaR90 of absolute error are in pps/psi. A rescue means the guard permitted a final prediction after refusing the passive one. Paired tables give mean per-engine G for G_11_prospective minus each comparator with unadjusted two-sided 95% Student t intervals using n − 1 degrees of freedom. A positive difference favors G_11_prospective.

### Full confirmation cohort (50 engines)

| Tariff | Policy | RMSE | CVaR90 | R² | Reads/engine | Total cost | Mean G | Paths | First | First two | Rescues | Fallbacks | Verification ops |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | Passive | 0.5507 | 1.1785 | 0.2430 | 0.00 | 0.000 | -0.891149 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.005 | AcquireAll | 0.4890 | 1.0160 | 0.4032 | 7.00 | 1.750 | -0.737582 | 1 | 1 | 1 | 0 | 0 | 350 |
| 0.005 | Fixed_1_Sensor | 0.4952 | 1.0054 | 0.3878 | 1.00 | 0.250 | -0.725694 | 1 | 1 | 0 | 0 | 0 | 50 |
| 0.005 | Fixed_2_Sensor | 0.4908 | 1.0336 | 0.3986 | 2.00 | 0.500 | -0.717994 | 1 | 1 | 1 | 0 | 0 | 100 |
| 0.005 | F_01_scan_prospective | 0.4997 | 1.0219 | 0.3767 | 3.46 | 0.865 | -0.751066 | 25 | 3 | 9 | 27 | 2 | 541589 |
| 0.005 | F_01_inc_prospective | 0.4997 | 1.0219 | 0.3767 | 3.46 | 0.865 | -0.751066 | 25 | 3 | 9 | 27 | 2 | 539089 |
| 0.005 | G_11_prospective | 0.4997 | 1.0219 | 0.3767 | 3.46 | 0.865 | -0.751066 | 25 | 3 | 9 | 27 | 2 | 539089 |
| 0.015 | Passive | 0.5507 | 1.1785 | 0.2430 | 0.00 | 0.000 | -0.891149 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.015 | AcquireAll | 0.4890 | 1.0160 | 0.4032 | 7.00 | 5.250 | -0.807582 | 1 | 1 | 1 | 0 | 0 | 350 |
| 0.015 | Fixed_1_Sensor | 0.4952 | 1.0054 | 0.3878 | 1.00 | 0.750 | -0.735694 | 1 | 1 | 0 | 0 | 0 | 50 |
| 0.015 | Fixed_2_Sensor | 0.4908 | 1.0336 | 0.3986 | 2.00 | 1.500 | -0.737994 | 1 | 1 | 1 | 0 | 0 | 100 |
| 0.015 | F_01_scan_prospective | 0.4977 | 1.0361 | 0.3818 | 2.04 | 1.530 | -0.758396 | 9 | 3 | 5 | 26 | 3 | 468256 |
| 0.015 | F_01_inc_prospective | 0.4977 | 1.0361 | 0.3818 | 2.04 | 1.530 | -0.758396 | 9 | 3 | 5 | 26 | 3 | 465756 |
| 0.015 | G_11_prospective | 0.4977 | 1.0361 | 0.3818 | 2.04 | 1.530 | -0.758396 | 9 | 3 | 5 | 26 | 3 | 465756 |
| 0.030 | Passive | 0.5507 | 1.1785 | 0.2430 | 0.00 | 0.000 | -0.891149 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.030 | AcquireAll | 0.4890 | 1.0160 | 0.4032 | 7.00 | 10.500 | -0.912582 | 1 | 1 | 1 | 0 | 0 | 350 |
| 0.030 | Fixed_1_Sensor | 0.4952 | 1.0054 | 0.3878 | 1.00 | 1.500 | -0.750694 | 1 | 1 | 0 | 0 | 0 | 50 |
| 0.030 | Fixed_2_Sensor | 0.4908 | 1.0336 | 0.3986 | 2.00 | 3.000 | -0.767994 | 1 | 1 | 1 | 0 | 0 | 100 |
| 0.030 | F_01_scan_prospective | 0.4926 | 1.0210 | 0.3942 | 1.10 | 1.650 | -0.746165 | 3 | 2 | 2 | 25 | 4 | 379465 |
| 0.030 | F_01_inc_prospective | 0.4926 | 1.0210 | 0.3942 | 1.10 | 1.650 | -0.746165 | 3 | 2 | 2 | 25 | 4 | 376965 |
| 0.030 | G_11_prospective | 0.4926 | 1.0210 | 0.3942 | 1.10 | 1.650 | -0.746165 | 3 | 2 | 2 | 25 | 4 | 376965 |
| 0.060 | Passive | 0.5507 | 1.1785 | 0.2430 | 0.00 | 0.000 | -0.891149 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.060 | AcquireAll | 0.4890 | 1.0160 | 0.4032 | 7.00 | 21.000 | -1.122582 | 1 | 1 | 1 | 0 | 0 | 350 |
| 0.060 | Fixed_1_Sensor | 0.4952 | 1.0054 | 0.3878 | 1.00 | 3.000 | -0.780694 | 1 | 1 | 0 | 0 | 0 | 50 |
| 0.060 | Fixed_2_Sensor | 0.4908 | 1.0336 | 0.3986 | 2.00 | 6.000 | -0.827994 | 1 | 1 | 1 | 0 | 0 | 100 |
| 0.060 | F_01_scan_prospective | 0.5245 | 1.0957 | 0.3132 | 0.58 | 1.740 | -0.843344 | 2 | 1 | 0 | 18 | 11 | 304877 |
| 0.060 | F_01_inc_prospective | 0.5245 | 1.0957 | 0.3132 | 0.58 | 1.740 | -0.843344 | 2 | 1 | 0 | 18 | 11 | 302377 |
| 0.060 | G_11_prospective | 0.5245 | 1.0957 | 0.3132 | 0.58 | 1.740 | -0.843344 | 2 | 1 | 0 | 18 | 11 | 302377 |

#### Paired differences in mean G

| Tariff | Passive | AcquireAll | Fixed_1_Sensor | Fixed_2_Sensor | F_01_inc_prospective |
| --- | --- | --- | --- | --- | --- |
| 0.005 | +0.14008 [-0.03193, +0.31210] | -0.01348 [-0.06537, +0.03840] | -0.02537 [-0.09745, +0.04670] | -0.03307 [-0.10911, +0.04297] | +0.00000 [+0.00000, +0.00000] |
| 0.015 | +0.13275 [-0.04139, +0.30689] | +0.04919 [-0.03526, +0.13363] | -0.02270 [-0.09501, +0.04961] | -0.02040 [-0.09543, +0.05462] | +0.00000 [+0.00000, +0.00000] |
| 0.030 | +0.14498 [+0.00075, +0.28922] | +0.16642 [+0.06388, +0.26895] | +0.00453 [-0.02320, +0.03226] | +0.02183 [-0.04425, +0.08791] | +0.00000 [+0.00000, +0.00000] |
| 0.060 | +0.04781 [-0.05021, +0.14582] | +0.27924 [+0.13194, +0.42653] | -0.06265 [-0.15347, +0.02817] | -0.01535 [-0.14263, +0.11193] | +0.00000 [+0.00000, +0.00000] |

### Unseen in historical online splits (21 engines)

Engine IDs in confirmation order are 7, 71, 92, 14, 34, 72, 99, 48, 82, 77, 100, 87, 24, 69, 57, 89, 2, 32, 31, 74, 76.

| Tariff | Policy | RMSE | CVaR90 | R² | Reads/engine | Total cost | Mean G | Paths | First | First two | Rescues | Fallbacks | Verification ops |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | Passive | 0.5279 | 1.0460 | 0.3007 | 0.00 | 0.000 | -0.818861 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.005 | AcquireAll | 0.4584 | 0.9386 | 0.4727 | 7.00 | 0.735 | -0.652402 | 1 | 1 | 1 | 0 | 0 | 147 |
| 0.005 | Fixed_1_Sensor | 0.4656 | 0.9103 | 0.4560 | 1.00 | 0.105 | -0.641992 | 1 | 1 | 0 | 0 | 0 | 21 |
| 0.005 | Fixed_2_Sensor | 0.4335 | 0.8646 | 0.5284 | 2.00 | 0.210 | -0.562265 | 1 | 1 | 1 | 0 | 0 | 42 |
| 0.005 | F_01_scan_prospective | 0.4529 | 0.9035 | 0.4853 | 3.48 | 0.365 | -0.620055 | 15 | 2 | 7 | 10 | 2 | 227530 |
| 0.005 | F_01_inc_prospective | 0.4529 | 0.9035 | 0.4853 | 3.48 | 0.365 | -0.620055 | 15 | 2 | 7 | 10 | 2 | 226480 |
| 0.005 | G_11_prospective | 0.4529 | 0.9035 | 0.4853 | 3.48 | 0.365 | -0.620055 | 15 | 2 | 7 | 10 | 2 | 226480 |
| 0.015 | Passive | 0.5279 | 1.0460 | 0.3007 | 0.00 | 0.000 | -0.818861 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.015 | AcquireAll | 0.4584 | 0.9386 | 0.4727 | 7.00 | 2.205 | -0.722402 | 1 | 1 | 1 | 0 | 0 | 147 |
| 0.015 | Fixed_1_Sensor | 0.4656 | 0.9103 | 0.4560 | 1.00 | 0.315 | -0.651992 | 1 | 1 | 0 | 0 | 0 | 21 |
| 0.015 | Fixed_2_Sensor | 0.4335 | 0.8646 | 0.5284 | 2.00 | 0.630 | -0.582265 | 1 | 1 | 1 | 0 | 0 | 42 |
| 0.015 | F_01_scan_prospective | 0.4497 | 0.8647 | 0.4925 | 1.95 | 0.615 | -0.623578 | 5 | 2 | 4 | 11 | 1 | 193894 |
| 0.015 | F_01_inc_prospective | 0.4497 | 0.8647 | 0.4925 | 1.95 | 0.615 | -0.623578 | 5 | 2 | 4 | 11 | 1 | 192844 |
| 0.015 | G_11_prospective | 0.4497 | 0.8647 | 0.4925 | 1.95 | 0.615 | -0.623578 | 5 | 2 | 4 | 11 | 1 | 192844 |
| 0.030 | Passive | 0.5279 | 1.0460 | 0.3007 | 0.00 | 0.000 | -0.818861 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.030 | AcquireAll | 0.4584 | 0.9386 | 0.4727 | 7.00 | 4.410 | -0.827402 | 1 | 1 | 1 | 0 | 0 | 147 |
| 0.030 | Fixed_1_Sensor | 0.4656 | 0.9103 | 0.4560 | 1.00 | 0.630 | -0.666992 | 1 | 1 | 0 | 0 | 0 | 21 |
| 0.030 | Fixed_2_Sensor | 0.4335 | 0.8646 | 0.5284 | 2.00 | 1.260 | -0.612265 | 1 | 1 | 1 | 0 | 0 | 42 |
| 0.030 | F_01_scan_prospective | 0.4592 | 0.9103 | 0.4708 | 1.05 | 0.660 | -0.651066 | 2 | 1 | 1 | 10 | 2 | 157117 |
| 0.030 | F_01_inc_prospective | 0.4592 | 0.9103 | 0.4708 | 1.05 | 0.660 | -0.651066 | 2 | 1 | 1 | 10 | 2 | 156067 |
| 0.030 | G_11_prospective | 0.4592 | 0.9103 | 0.4708 | 1.05 | 0.660 | -0.651066 | 2 | 1 | 1 | 10 | 2 | 156067 |
| 0.060 | Passive | 0.5279 | 1.0460 | 0.3007 | 0.00 | 0.000 | -0.818861 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.060 | AcquireAll | 0.4584 | 0.9386 | 0.4727 | 7.00 | 8.820 | -1.037402 | 1 | 1 | 1 | 0 | 0 | 147 |
| 0.060 | Fixed_1_Sensor | 0.4656 | 0.9103 | 0.4560 | 1.00 | 1.260 | -0.696992 | 1 | 1 | 0 | 0 | 0 | 21 |
| 0.060 | Fixed_2_Sensor | 0.4335 | 0.8646 | 0.5284 | 2.00 | 2.520 | -0.672265 | 1 | 1 | 1 | 0 | 0 | 42 |
| 0.060 | F_01_scan_prospective | 0.4777 | 0.9461 | 0.4273 | 0.67 | 0.840 | -0.710601 | 2 | 1 | 0 | 8 | 4 | 133623 |
| 0.060 | F_01_inc_prospective | 0.4777 | 0.9461 | 0.4273 | 0.67 | 0.840 | -0.710601 | 2 | 1 | 0 | 8 | 4 | 132573 |
| 0.060 | G_11_prospective | 0.4777 | 0.9461 | 0.4273 | 0.67 | 0.840 | -0.710601 | 2 | 1 | 0 | 8 | 4 | 132573 |

#### Paired differences in mean G

| Tariff | Passive | AcquireAll | Fixed_1_Sensor | Fixed_2_Sensor | F_01_inc_prospective |
| --- | --- | --- | --- | --- | --- |
| 0.005 | +0.19881 [-0.06926, +0.46687] | +0.03235 [-0.01990, +0.08460] | +0.02194 [-0.09634, +0.14021] | -0.05779 [-0.13962, +0.02404] | +0.00000 [+0.00000, +0.00000] |
| 0.015 | +0.19528 [-0.08609, +0.47666] | +0.09882 [-0.01717, +0.21482] | +0.02841 [-0.08162, +0.13845] | -0.04131 [-0.08505, +0.00242] | +0.00000 [+0.00000, +0.00000] |
| 0.030 | +0.16779 [-0.03633, +0.37192] | +0.17634 [+0.03845, +0.31422] | +0.01593 [-0.01580, +0.04765] | -0.03880 [-0.14786, +0.07026] | +0.00000 [+0.00000, +0.00000] |
| 0.060 | +0.10826 [-0.06767, +0.28419] | +0.32680 [+0.16771, +0.48589] | -0.01361 [-0.08283, +0.05561] | -0.03834 [-0.17500, +0.09833] | +0.00000 [+0.00000, +0.00000] |

### L2-unseen subset (excluded from all historical L2 records; note all 50 confirmation engines were previously scored in the M2b ledger at c2cecadec) (13 engines)

Engine IDs in confirmation order are 7, 92, 34, 99, 48, 82, 100, 24, 69, 57, 89, 31, 76.

| Tariff | Policy | RMSE | CVaR90 | R² | Reads/engine | Total cost | Mean G | Paths | First | First two | Rescues | Fallbacks | Verification ops |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | Passive | 0.4194 | 0.7414 | 0.5915 | 0.00 | 0.000 | -0.516793 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.005 | AcquireAll | 0.3702 | 0.6712 | 0.6817 | 7.00 | 0.455 | -0.437629 | 1 | 1 | 1 | 0 | 0 | 91 |
| 0.005 | Fixed_1_Sensor | 0.3828 | 0.6451 | 0.6597 | 1.00 | 0.065 | -0.435566 | 1 | 1 | 0 | 0 | 0 | 13 |
| 0.005 | Fixed_2_Sensor | 0.3681 | 0.6562 | 0.6852 | 2.00 | 0.130 | -0.408232 | 1 | 1 | 1 | 0 | 0 | 26 |
| 0.005 | F_01_scan_prospective | 0.3756 | 0.6496 | 0.6723 | 3.31 | 0.215 | -0.431071 | 9 | 2 | 5 | 6 | 0 | 139322 |
| 0.005 | F_01_inc_prospective | 0.3756 | 0.6496 | 0.6723 | 3.31 | 0.215 | -0.431071 | 9 | 2 | 5 | 6 | 0 | 138672 |
| 0.005 | G_11_prospective | 0.3756 | 0.6496 | 0.6723 | 3.31 | 0.215 | -0.431071 | 9 | 2 | 5 | 6 | 0 | 138672 |
| 0.015 | Passive | 0.4194 | 0.7414 | 0.5915 | 0.00 | 0.000 | -0.516793 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.015 | AcquireAll | 0.3702 | 0.6712 | 0.6817 | 7.00 | 1.365 | -0.507629 | 1 | 1 | 1 | 0 | 0 | 91 |
| 0.015 | Fixed_1_Sensor | 0.3828 | 0.6451 | 0.6597 | 1.00 | 0.195 | -0.445566 | 1 | 1 | 0 | 0 | 0 | 13 |
| 0.015 | Fixed_2_Sensor | 0.3681 | 0.6562 | 0.6852 | 2.00 | 0.390 | -0.428232 | 1 | 1 | 1 | 0 | 0 | 26 |
| 0.015 | F_01_scan_prospective | 0.3818 | 0.6564 | 0.6614 | 1.85 | 0.360 | -0.456089 | 4 | 2 | 3 | 6 | 0 | 118575 |
| 0.015 | F_01_inc_prospective | 0.3818 | 0.6564 | 0.6614 | 1.85 | 0.360 | -0.456089 | 4 | 2 | 3 | 6 | 0 | 117925 |
| 0.015 | G_11_prospective | 0.3818 | 0.6564 | 0.6614 | 1.85 | 0.360 | -0.456089 | 4 | 2 | 3 | 6 | 0 | 117925 |
| 0.030 | Passive | 0.4194 | 0.7414 | 0.5915 | 0.00 | 0.000 | -0.516793 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.030 | AcquireAll | 0.3702 | 0.6712 | 0.6817 | 7.00 | 2.730 | -0.612629 | 1 | 1 | 1 | 0 | 0 | 91 |
| 0.030 | Fixed_1_Sensor | 0.3828 | 0.6451 | 0.6597 | 1.00 | 0.390 | -0.460566 | 1 | 1 | 0 | 0 | 0 | 13 |
| 0.030 | Fixed_2_Sensor | 0.3681 | 0.6562 | 0.6852 | 2.00 | 0.780 | -0.458232 | 1 | 1 | 1 | 0 | 0 | 26 |
| 0.030 | F_01_scan_prospective | 0.3828 | 0.6451 | 0.6597 | 1.00 | 0.390 | -0.460566 | 1 | 1 | 0 | 6 | 0 | 95992 |
| 0.030 | F_01_inc_prospective | 0.3828 | 0.6451 | 0.6597 | 1.00 | 0.390 | -0.460566 | 1 | 1 | 0 | 6 | 0 | 95342 |
| 0.030 | G_11_prospective | 0.3828 | 0.6451 | 0.6597 | 1.00 | 0.390 | -0.460566 | 1 | 1 | 0 | 6 | 0 | 95342 |
| 0.060 | Passive | 0.4194 | 0.7414 | 0.5915 | 0.00 | 0.000 | -0.516793 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.060 | AcquireAll | 0.3702 | 0.6712 | 0.6817 | 7.00 | 5.460 | -0.822629 | 1 | 1 | 1 | 0 | 0 | 91 |
| 0.060 | Fixed_1_Sensor | 0.3828 | 0.6451 | 0.6597 | 1.00 | 0.780 | -0.490566 | 1 | 1 | 0 | 0 | 0 | 13 |
| 0.060 | Fixed_2_Sensor | 0.3681 | 0.6562 | 0.6852 | 2.00 | 1.560 | -0.518232 | 1 | 1 | 1 | 0 | 0 | 26 |
| 0.060 | F_01_scan_prospective | 0.3954 | 0.6988 | 0.6369 | 0.62 | 0.480 | -0.496347 | 2 | 1 | 0 | 4 | 2 | 80677 |
| 0.060 | F_01_inc_prospective | 0.3954 | 0.6988 | 0.6369 | 0.62 | 0.480 | -0.496347 | 2 | 1 | 0 | 4 | 2 | 80027 |
| 0.060 | G_11_prospective | 0.3954 | 0.6988 | 0.6369 | 0.62 | 0.480 | -0.496347 | 2 | 1 | 0 | 4 | 2 | 80027 |

#### Paired differences in mean G

| Tariff | Passive | AcquireAll | Fixed_1_Sensor | Fixed_2_Sensor | F_01_inc_prospective |
| --- | --- | --- | --- | --- | --- |
| 0.005 | +0.08572 [-0.18475, +0.35620] | +0.00656 [-0.05453, +0.06765] | +0.00449 [-0.10513, +0.11412] | -0.02284 [-0.12401, +0.07833] | +0.00000 [+0.00000, +0.00000] |
| 0.015 | +0.06070 [-0.25236, +0.37377] | +0.05154 [-0.05921, +0.16229] | -0.01052 [-0.16091, +0.13986] | -0.02786 [-0.08769, +0.03198] | +0.00000 [+0.00000, +0.00000] |
| 0.030 | +0.05623 [-0.12045, +0.23290] | +0.15206 [+0.02196, +0.28217] | +0.00000 [+0.00000, +0.00000] | -0.00233 [-0.15901, +0.15434] | +0.00000 [+0.00000, +0.00000] |
| 0.060 | +0.02045 [-0.13181, +0.17270] | +0.32628 [+0.17357, +0.47899] | -0.00578 [-0.09089, +0.07933] | +0.02188 [-0.16788, +0.21165] | +0.00000 [+0.00000, +0.00000] |

## Historical comparisons and scope

### Two archived FullHegel failures

The [Stage F audit bundle](../u5_stage_f4_v1_replication_9d739bdaf/STAGE_F_COMBINED_58RUN_AUDIT_BUNDLE.json) supplies the archived values. Each new row covers one probe, so mean, CVaR90 and worst all equal its NRMSE.

**l3_long_01_term_d_26_hi** had archived R² -150.451706 and NRMSE 23.702838 with gpt-6.2-sol.

| Arm | Direct | Fallback | Mean = CVaR90 = Worst | Pooled R² | R² < 0 | NRMSE > 5 | Composite |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | 100% | 0% | 326.2365 | -28689.5267 | 1 | 1 | 1 |
| F_clip | 100% | 0% | 6.9541 | -12.0364 | 1 | 1 | 1 |
| F_always_fallback | 0% | 100% | 1.7500 | 0.1744 | 0 | 0 | 0 |
| F1 | 0% | 100% | 1.7500 | 0.1744 | 0 | 0 | 0 |
| F_always_fallback_crossfit | 0% | 100% | 1.8034 | 0.1233 | 0 | 0 | 0 |
| F1_crossfit | 0% | 100% | 1.8034 | 0.1233 | 0 | 0 | 0 |
| G0 | 100% | 0% | 244.4387 | -16105.9520 | 1 | 1 | 1 |
| G_clip | 100% | 0% | 6.9382 | -11.9768 | 1 | 1 | 1 |
| G_always_fallback | 0% | 100% | 1.9117 | 0.0148 | 0 | 0 | 0 |
| G1 | 0% | 100% | 1.9117 | 0.0148 | 0 | 0 | 0 |
| G0_matched_blend | 100% | 0% | 244.4387 | -16105.9520 | 1 | 1 | 1 |
| G_always_fallback_matched | 0% | 100% | 1.7750 | 0.1507 | 0 | 0 | 0 |
| G1_matched_blend | 0% | 100% | 1.7750 | 0.1507 | 0 | 0 | 0 |
| G_always_fallback_crossfit | 0% | 100% | 1.8362 | 0.0911 | 0 | 0 | 0 |
| G1_crossfit | 0% | 100% | 1.8362 | 0.0911 | 0 | 0 | 0 |

**l2_long_01_term_d_28_hi** had archived R² -1625.612820 and NRMSE 43.790927 with gpt-6.1-terra.

| Arm | Direct | Fallback | Mean = CVaR90 = Worst | Pooled R² | R² < 0 | NRMSE > 5 | Composite |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | 100% | 0% | 0.9136 | 0.2920 | 0 | 0 | 0 |
| F_clip | 100% | 0% | 0.9136 | 0.2920 | 0 | 0 | 0 |
| F_always_fallback | 0% | 100% | 0.8809 | 0.3418 | 0 | 0 | 0 |
| F1 | 0% | 100% | 0.8809 | 0.3418 | 0 | 0 | 0 |
| F_always_fallback_crossfit | 0% | 100% | 1.2120 | -0.2460 | 1 | 0 | 1 |
| F1_crossfit | 0% | 100% | 1.2120 | -0.2460 | 1 | 0 | 1 |
| G0 | 100% | 0% | 0.9796 | 0.1860 | 0 | 0 | 0 |
| G_clip | 100% | 0% | 0.9796 | 0.1860 | 0 | 0 | 0 |
| G_always_fallback | 0% | 100% | 1.1198 | -0.0636 | 1 | 0 | 1 |
| G1 | 0% | 100% | 1.1198 | -0.0636 | 1 | 0 | 1 |
| G0_matched_blend | 100% | 0% | 0.9796 | 0.1860 | 0 | 0 | 0 |
| G_always_fallback_matched | 0% | 100% | 0.9525 | 0.2304 | 0 | 0 | 0 |
| G1_matched_blend | 0% | 100% | 0.9525 | 0.2304 | 0 | 0 | 0 |
| G_always_fallback_crossfit | 0% | 100% | 1.1966 | -0.2145 | 1 | 0 | 1 |
| G1_crossfit | 0% | 100% | 1.1966 | -0.2145 | 1 | 0 | 1 |

Each variant starts with an empty library. Only public training observations are added, and scheduled replays carry no extra weight. Terminal scoring excludes online and nested calibration tasks. Yacht includes Froude 0.350 and 0.425, and Airfoil includes angles above 5.5 degrees. The historical fleet builder uses final lifetime in its eligibility and split. Only B1-3B makes a prospective claim.

The private scorer passes immutable requests with opaque keys, neutral domains, feature names, coordinates, tolerance and empty metadata. It commits predictions before accessing test responses. Within each family, the raw, clipped and guarded arms share the same candidate predictions.

### Training and guard calibration

Flat fits use centered, scaled polynomial bases of degrees 1–3 including interactions, and a basis with signed log and rational terms. Generalized cross-validation selects the basis and ridge penalty (0.0001 or 0.25). The regularized challengers supply disagreement. The guard checks nearest Mahalanobis distance against √(dimension + 1), leverage against 1, and spread against the larger of three tolerances and twice the fallback model’s leave-one-out training RMSE. It checks the actual denominators and log arguments. These static observations have zero calibration age and a single regression action.

On rejection the local fallback uses support-anchored ridge regression. In one dimension leave-one-out error selects a quadratic or linear spline. A ridge tangent with curvature shrunk by training prediction error extends the boundary. Multivariate fits use linear and inverse hyperbolic sine terms with bounded coordinates and a linear continuation in two dimensions.

The graph uses the latest public observations for each domain. A prototype must beat the leave-one-out constant predictor and pass a residual scale check. Edges use only equal dimensionality and offset-adjusted training residuals that improve on a constant and stay within the larger of one tolerance and half a training standard deviation. Up to five compatible prototypes vote by median within their observed boxes. The local fit supplies missing support. With edges, G0 puts 25% weight on this consensus and G1 raises that share to 75% on fallback. The JSON records training evidence IDs and dependencies.

The matched arms keep the consensus weight at 25% on both paths wherever edges exist. With no edges the direct fit is flat and the fallback is local. Always-fallback arms apply the stated backup on every row. The selective arms reuse the same row decisions within each family so the fallback estimators can be compared at identical coverage.

### Cross-fitted fallback

Each domain supplies up to five out-of-fold blocks of public training rows. C-MAPSS and NOAA use contiguous time blocks. Tabular folds use a shuffled split with seed 132001. Each fold refits scaling, regression, parent selection and offsets without the validation rows. Flat experts are a Gaussian kernel mean with bandwidth set by the ⌈√n⌉th neighbor, the local support-anchored model, a linear trend and a rational/log ridge. Both ridge experts use 0.25. G adds the supported consensus. Prediction uses experts refitted on the full public domain.

The five risk features are linear leverage, nearest standardized distance, expert range, local residual scale and effective sample size. Local variance is the kernel-weighted mean of squared leave-one-out trend residuals, floored at the larger of 10% of training response variance and one quarter of squared tolerance. The floor only affects internal weighting. Evaluation uses the original R² and tolerance definitions.

Risk values relative to their out-of-fold medians (inverted for effective size) are capped at eight. A constant and the five values are normalized to mix six learned simplex vectors. The loss is squared out-of-fold error divided by local variance. The fit minimizes mean loss plus 0.25 times its CVaR90 plus 0.10 times the mean squared Euclidean distance of conditional weights from uniform. The best of 128 deterministic projected subgradient iterates is retained. The JSON records fold membership, weight matrices and objectives.

### Coverage and projection

A direct probe uses no fallback rows. All rows, including fallback predictions, enter the scores. The JSON also gives direct row coverage. V1 marks an unevaluated probe, a negative six-decimal probe R² or an unrounded RMSE/tolerance above 5 as catastrophic. Missing predictions stop publication. Summaries use V1’s six-decimal uncapped ratios. Pooled R² combines all benchmark-scale rows. CVaR90 averages the largest ⌈n/10⌉ losses.

The independent training envelope extends each domain’s observed response range on both sides by the larger of that range and four public tolerances. The scorer checks exact projection and the absolute-error inequality point by point whenever the target is inside. Outside the envelope clipping can increase error.

| Family | Inside | Changed inside | Violations inside | Outside | Worse outside |
| --- | --- | --- | --- | --- | --- |
| F | 5044 | 137 | 0 | 183 | 67 |
| G | 5044 | 131 | 0 | 183 | 89 |

## Historical results by suite

### l2_cmapss_fleet

| Arm | Probes | Direct | Fallback | Mean | Median | P90 | CVaR90 | Worst | Worst R² | Median R² | Pooled R² | R² < 0 | NRMSE > 5 | Composite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | 144 | 100.00% | 0.00% | 1.2048 | 0.6734 | 1.9046 | 5.7231 | 10.4447 | -123.8143 | 0.4384 | 0.8410 | 35 | 9 | 38 |
| F_clip | 144 | 100.00% | 0.00% | 1.1861 | 0.6734 | 1.9286 | 5.5417 | 9.0371 | -43.0714 | 0.4152 | 0.8683 | 38 | 11 | 40 |
| F_always_fallback | 144 | 0.00% | 100.00% | 1.0236 | 0.6448 | 1.7096 | 4.3206 | 8.5812 | -9.9957 | 0.4968 | 0.9076 | 37 | 6 | 37 |
| F1 | 144 | 47.22% | 52.78% | 1.0481 | 0.6720 | 1.6573 | 4.3357 | 8.6654 | -9.9228 | 0.4443 | 0.9054 | 37 | 6 | 37 |
| F_always_fallback_crossfit | 144 | 0.00% | 100.00% | 1.2881 | 0.7717 | 1.5980 | 5.3870 | 9.0952 | -3.1104 | 0.3476 | 0.8528 | 45 | 9 | 47 |
| F1_crossfit | 144 | 47.22% | 52.78% | 1.2868 | 0.7946 | 1.6102 | 5.3954 | 9.0813 | -3.1337 | 0.3559 | 0.8530 | 49 | 9 | 51 |
| G0 | 144 | 100.00% | 0.00% | 1.1445 | 0.6750 | 1.6713 | 5.0328 | 10.4447 | -69.8450 | 0.4700 | 0.8733 | 30 | 7 | 32 |
| G_clip | 144 | 100.00% | 0.00% | 1.1825 | 0.6750 | 1.9208 | 5.3851 | 8.7147 | -38.5899 | 0.4508 | 0.8751 | 32 | 11 | 36 |
| G_always_fallback | 144 | 0.00% | 100.00% | 1.0878 | 0.7223 | 2.0799 | 3.5450 | 7.9565 | -7.0690 | 0.4623 | 0.9253 | 36 | 2 | 37 |
| G1 | 144 | 47.22% | 52.78% | 1.0753 | 0.7144 | 1.9949 | 3.5545 | 8.0639 | -7.0562 | 0.4508 | 0.9257 | 38 | 2 | 39 |
| G0_matched_blend | 144 | 100.00% | 0.00% | 1.1445 | 0.6750 | 1.6713 | 5.0328 | 10.4447 | -69.8450 | 0.4700 | 0.8733 | 30 | 7 | 32 |
| G_always_fallback_matched | 144 | 0.00% | 100.00% | 0.9991 | 0.6544 | 1.5720 | 3.8473 | 8.3729 | -5.4558 | 0.4979 | 0.9215 | 30 | 4 | 31 |
| G1_matched_blend | 144 | 47.22% | 52.78% | 1.0125 | 0.6700 | 1.5429 | 3.8565 | 8.4357 | -5.4073 | 0.4732 | 0.9204 | 30 | 4 | 31 |
| G_always_fallback_crossfit | 144 | 0.00% | 100.00% | 1.1748 | 0.7194 | 1.7747 | 4.5811 | 9.0418 | -4.2225 | 0.4316 | 0.8856 | 43 | 7 | 43 |
| G1_crossfit | 144 | 47.22% | 52.78% | 1.1706 | 0.7119 | 1.7843 | 4.5852 | 8.9933 | -3.6190 | 0.4319 | 0.8858 | 43 | 7 | 43 |

### l3_multiphysics_56ep

| Arm | Probes | Direct | Fallback | Mean | Median | P90 | CVaR90 | Worst | Worst R² | Median R² | Pooled R² | R² < 0 | NRMSE > 5 | Composite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | 162 | 100.00% | 0.00% | 8.0197 | 0.6554 | 3.8541 | 70.6266 | 335.3433 | -56173.3042 | 0.9675 | -198.1758 | 21 | 15 | 24 |
| F_clip | 162 | 100.00% | 0.00% | 1.4499 | 0.6554 | 3.7366 | 7.8866 | 19.4293 | -23.5701 | 0.9675 | 0.8154 | 22 | 14 | 24 |
| F_always_fallback | 162 | 0.00% | 100.00% | 1.1835 | 0.8859 | 2.1065 | 4.1116 | 6.8692 | -1.4975 | 0.9301 | 0.9251 | 13 | 3 | 14 |
| F1 | 162 | 31.48% | 68.52% | 1.0721 | 0.7028 | 2.0748 | 4.3978 | 6.8692 | -1.4975 | 0.9621 | 0.9347 | 8 | 5 | 11 |
| F_always_fallback_crossfit | 162 | 0.00% | 100.00% | 1.2066 | 0.9027 | 2.2554 | 3.5321 | 9.6240 | -2.0959 | 0.9340 | 0.9363 | 9 | 1 | 9 |
| F1_crossfit | 162 | 31.48% | 68.52% | 1.0748 | 0.6981 | 2.1775 | 3.8134 | 9.6240 | -2.0959 | 0.9574 | 0.9448 | 5 | 3 | 7 |
| G0 | 162 | 100.00% | 0.00% | 6.4514 | 0.6121 | 3.1815 | 55.7873 | 251.1981 | -31519.3392 | 0.9690 | -117.0451 | 16 | 13 | 19 |
| G_clip | 162 | 100.00% | 0.00% | 1.3946 | 0.6121 | 3.6762 | 7.3709 | 15.0728 | -23.5701 | 0.9662 | 0.8265 | 19 | 14 | 21 |
| G_always_fallback | 162 | 0.00% | 100.00% | 1.0264 | 0.9357 | 1.8142 | 2.2359 | 3.2845 | -0.8836 | 0.9392 | 0.9448 | 7 | 0 | 7 |
| G1 | 162 | 29.01% | 70.99% | 0.8580 | 0.7249 | 1.7725 | 2.3339 | 5.3517 | -0.8836 | 0.9663 | 0.9583 | 3 | 1 | 4 |
| G0_matched_blend | 162 | 100.00% | 0.00% | 6.4514 | 0.6121 | 3.1815 | 55.7873 | 251.1981 | -31519.3392 | 0.9690 | -117.0451 | 16 | 13 | 19 |
| G_always_fallback_matched | 162 | 0.00% | 100.00% | 1.1083 | 0.8820 | 2.1748 | 3.3888 | 5.6572 | -1.0042 | 0.9314 | 0.9351 | 8 | 1 | 9 |
| G1_matched_blend | 162 | 29.01% | 70.99% | 0.9866 | 0.7354 | 1.9914 | 3.5518 | 5.6572 | -1.0042 | 0.9643 | 0.9466 | 4 | 2 | 6 |
| G_always_fallback_crossfit | 162 | 0.00% | 100.00% | 1.0931 | 0.9233 | 2.0602 | 2.9637 | 7.7767 | -1.1229 | 0.9337 | 0.9432 | 8 | 1 | 9 |
| G1_crossfit | 162 | 29.01% | 70.99% | 0.9705 | 0.7109 | 1.9731 | 3.1068 | 7.7767 | -1.1229 | 0.9658 | 0.9538 | 4 | 2 | 6 |

### r1_yacht

| Arm | Probes | Direct | Fallback | Mean | Median | P90 | CVaR90 | Worst | Worst R² | Median R² | Pooled R² | R² < 0 | NRMSE > 5 | Composite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | 64 | 100.00% | 0.00% | 1.2523 | 0.4915 | 2.9412 | 6.7315 | 10.3638 | -0.3455 | 0.9902 | 0.9728 | 3 | 4 | 4 |
| F_clip | 64 | 100.00% | 0.00% | 1.8908 | 0.4915 | 8.1261 | 9.9907 | 13.0340 | -0.9775 | 0.9894 | 0.9384 | 9 | 10 | 10 |
| F_always_fallback | 64 | 0.00% | 100.00% | 0.9886 | 0.4684 | 1.7133 | 4.7405 | 9.1938 | -0.3249 | 0.9907 | 0.9842 | 1 | 2 | 2 |
| F1 | 64 | 45.31% | 54.69% | 1.0061 | 0.4915 | 1.7133 | 4.7405 | 9.1938 | -0.3249 | 0.9907 | 0.9842 | 1 | 2 | 2 |
| F_always_fallback_crossfit | 64 | 0.00% | 100.00% | 1.2963 | 0.7716 | 2.2198 | 4.7881 | 10.2925 | -0.2331 | 0.9808 | 0.9814 | 1 | 2 | 2 |
| F1_crossfit | 64 | 45.31% | 54.69% | 1.1995 | 0.5075 | 2.2198 | 4.7881 | 10.2925 | -0.2331 | 0.9887 | 0.9821 | 1 | 2 | 2 |
| G0 | 64 | 100.00% | 0.00% | 1.0854 | 0.4752 | 2.5249 | 5.3024 | 8.1678 | 0.2234 | 0.9911 | 0.9825 | 0 | 4 | 4 |
| G_clip | 64 | 100.00% | 0.00% | 1.8789 | 0.4752 | 8.0837 | 9.9488 | 12.8762 | -0.9299 | 0.9908 | 0.9390 | 9 | 10 | 10 |
| G_always_fallback | 64 | 0.00% | 100.00% | 0.7581 | 0.4945 | 1.5938 | 2.1572 | 3.4903 | 0.8582 | 0.9907 | 0.9956 | 0 | 0 | 0 |
| G1 | 64 | 37.50% | 62.50% | 0.7296 | 0.4775 | 1.5938 | 2.1026 | 3.4903 | 0.8582 | 0.9921 | 0.9958 | 0 | 0 | 0 |
| G0_matched_blend | 64 | 100.00% | 0.00% | 1.0854 | 0.4752 | 2.5249 | 5.3024 | 8.1678 | 0.2234 | 0.9911 | 0.9825 | 0 | 4 | 4 |
| G_always_fallback_matched | 64 | 0.00% | 100.00% | 0.8831 | 0.4567 | 1.5796 | 3.7821 | 7.2897 | 0.3040 | 0.9917 | 0.9897 | 0 | 2 | 2 |
| G1_matched_blend | 64 | 37.50% | 62.50% | 0.8986 | 0.4684 | 1.5631 | 3.7787 | 7.2897 | 0.3040 | 0.9913 | 0.9897 | 0 | 2 | 2 |
| G_always_fallback_crossfit | 64 | 0.00% | 100.00% | 0.9695 | 0.4872 | 1.9748 | 3.7564 | 7.5766 | 0.3318 | 0.9911 | 0.9888 | 0 | 2 | 2 |
| G1_crossfit | 64 | 37.50% | 62.50% | 0.9622 | 0.4775 | 1.9034 | 3.7564 | 7.5766 | 0.3318 | 0.9904 | 0.9890 | 0 | 2 | 2 |

### r2_airfoil

| Arm | Probes | Direct | Fallback | Mean | Median | P90 | CVaR90 | Worst | Worst R² | Median R² | Pooled R² | R² < 0 | NRMSE > 5 | Composite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | 48 | 100.00% | 0.00% | 27.0020 | 0.7943 | 2.4374 | 252.1899 | 480.0192 | -140173.7928 | 0.6932 | -6273.2569 | 9 | 4 | 9 |
| F_clip | 48 | 100.00% | 0.00% | 1.2632 | 0.7943 | 2.4374 | 5.1258 | 6.6527 | -25.9248 | 0.6932 | -0.9895 | 9 | 3 | 9 |
| F_always_fallback | 48 | 0.00% | 100.00% | 1.1501 | 0.9818 | 1.8088 | 2.3140 | 2.7130 | -1.2105 | 0.4176 | 0.3539 | 14 | 0 | 14 |
| F1 | 48 | 43.75% | 56.25% | 0.8908 | 0.7638 | 1.8088 | 2.3140 | 2.7130 | -1.1800 | 0.6930 | 0.4581 | 7 | 0 | 7 |
| F_always_fallback_crossfit | 48 | 0.00% | 100.00% | 1.0899 | 1.0227 | 1.5843 | 2.0109 | 2.4462 | -0.5430 | 0.4376 | 0.4751 | 6 | 0 | 6 |
| F1_crossfit | 48 | 43.75% | 56.25% | 0.8216 | 0.7399 | 1.2815 | 1.9406 | 2.4462 | -0.5294 | 0.6960 | 0.5881 | 2 | 0 | 2 |
| G0 | 48 | 100.00% | 0.00% | 20.4427 | 0.7920 | 2.2567 | 189.3331 | 359.7801 | -78744.7279 | 0.7047 | -3521.2749 | 8 | 4 | 8 |
| G_clip | 48 | 100.00% | 0.00% | 1.2521 | 0.7920 | 2.2567 | 5.1041 | 6.6527 | -25.9248 | 0.7047 | -0.9439 | 8 | 3 | 8 |
| G_always_fallback | 48 | 0.00% | 100.00% | 1.1388 | 0.9706 | 1.8159 | 2.2173 | 2.6479 | -1.2105 | 0.3991 | 0.3786 | 13 | 0 | 13 |
| G1 | 48 | 43.75% | 56.25% | 0.8923 | 0.7710 | 1.8159 | 2.2173 | 2.6479 | -1.0189 | 0.6986 | 0.4805 | 7 | 0 | 7 |
| G0_matched_blend | 48 | 100.00% | 0.00% | 20.4427 | 0.7920 | 2.2567 | 189.3331 | 359.7801 | -78744.7279 | 0.7047 | -3521.2749 | 8 | 4 | 8 |
| G_always_fallback_matched | 48 | 0.00% | 100.00% | 1.1403 | 0.9750 | 1.7856 | 2.2649 | 2.6807 | -1.2105 | 0.4051 | 0.3701 | 14 | 0 | 14 |
| G1_matched_blend | 48 | 43.75% | 56.25% | 0.8933 | 0.7687 | 1.7856 | 2.2649 | 2.6807 | -1.0942 | 0.7025 | 0.4715 | 7 | 0 | 7 |
| G_always_fallback_crossfit | 48 | 0.00% | 100.00% | 1.0981 | 1.0021 | 1.5733 | 2.0304 | 2.4199 | -0.5739 | 0.4317 | 0.4568 | 8 | 0 | 8 |
| G1_crossfit | 48 | 43.75% | 56.25% | 0.8436 | 0.7512 | 1.4655 | 1.9967 | 2.4199 | -0.4967 | 0.7033 | 0.5656 | 3 | 0 | 3 |

### Historical C-MAPSS by target spread

These strata use the population standard deviation of the scored responses within each probe. The evaluator forms them after committing all predictions and routing decisions.

#### Target standard deviation below tolerance

| Arm | Probes | Direct | Fallback | Mean | Median | P90 | CVaR90 | Worst | Worst R² | Median R² | Pooled R² | R² < 0 | NRMSE > 5 | Composite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | 80 | 100.00% | 0.00% | 0.8823 | 0.5824 | 0.8777 | 3.6439 | 10.0666 | -123.8143 | 0.1328 | 0.1017 | 30 | 2 | 30 |
| F_clip | 80 | 100.00% | 0.00% | 0.7806 | 0.5824 | 0.8777 | 2.6274 | 5.9817 | -43.0714 | 0.1328 | 0.5891 | 30 | 2 | 30 |
| F_always_fallback | 80 | 0.00% | 100.00% | 0.6666 | 0.5656 | 0.8784 | 1.6492 | 2.9879 | -9.9957 | 0.1992 | 0.8205 | 30 | 0 | 30 |
| F1 | 80 | 68.75% | 31.25% | 0.6814 | 0.5761 | 0.8846 | 1.6939 | 2.9779 | -9.9228 | 0.1570 | 0.8143 | 30 | 0 | 30 |
| F_always_fallback_crossfit | 80 | 0.00% | 100.00% | 0.7252 | 0.5972 | 1.2149 | 1.5459 | 1.7934 | -3.1104 | 0.0903 | 0.8103 | 36 | 0 | 36 |
| F1_crossfit | 80 | 68.75% | 31.25% | 0.7226 | 0.5824 | 1.1923 | 1.5630 | 1.8017 | -3.1337 | 0.0126 | 0.8104 | 39 | 0 | 39 |
| G0 | 80 | 100.00% | 0.00% | 0.8071 | 0.5682 | 0.8737 | 3.0159 | 7.6121 | -69.8450 | 0.1990 | 0.4243 | 26 | 2 | 26 |
| G_clip | 80 | 100.00% | 0.00% | 0.7565 | 0.5682 | 0.8737 | 2.5102 | 5.6695 | -38.5899 | 0.1990 | 0.6250 | 26 | 2 | 26 |
| G_always_fallback | 80 | 0.00% | 100.00% | 0.6763 | 0.5559 | 1.1243 | 1.4877 | 2.5896 | -7.0690 | 0.0869 | 0.8286 | 30 | 0 | 30 |
| G1 | 80 | 68.75% | 31.25% | 0.6732 | 0.5627 | 1.0426 | 1.4780 | 2.5876 | -7.0562 | 0.0982 | 0.8312 | 33 | 0 | 33 |
| G0_matched_blend | 80 | 100.00% | 0.00% | 0.8071 | 0.5682 | 0.8737 | 3.0159 | 7.6121 | -69.8450 | 0.1990 | 0.4243 | 26 | 2 | 26 |
| G_always_fallback_matched | 80 | 0.00% | 100.00% | 0.6526 | 0.5624 | 0.8514 | 1.5357 | 2.2894 | -5.4558 | 0.1967 | 0.8372 | 26 | 0 | 26 |
| G1_matched_blend | 80 | 68.75% | 31.25% | 0.6599 | 0.5627 | 0.8746 | 1.5625 | 2.2808 | -5.4073 | 0.1990 | 0.8340 | 26 | 0 | 26 |
| G_always_fallback_crossfit | 80 | 0.00% | 100.00% | 0.6756 | 0.5611 | 1.0676 | 1.4694 | 1.7826 | -4.2225 | 0.0920 | 0.8359 | 32 | 0 | 32 |
| G1_crossfit | 80 | 68.75% | 31.25% | 0.6690 | 0.5627 | 1.0432 | 1.4768 | 1.7872 | -3.6190 | 0.1099 | 0.8387 | 32 | 0 | 32 |

#### Target standard deviation at least as large as tolerance

| Arm | Probes | Direct | Fallback | Mean | Median | P90 | CVaR90 | Worst | Worst R² | Median R² | Pooled R² | R² < 0 | NRMSE > 5 | Composite |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | 64 | 100.00% | 0.00% | 1.6081 | 0.8235 | 4.7697 | 7.1377 | 10.4447 | -1.7328 | 0.7646 | 0.8489 | 5 | 7 | 8 |
| F_clip | 64 | 100.00% | 0.00% | 1.6929 | 0.8235 | 5.1830 | 6.7553 | 9.0371 | -1.4760 | 0.7559 | 0.8454 | 8 | 9 | 10 |
| F_always_fallback | 64 | 0.00% | 100.00% | 1.4697 | 0.7416 | 4.0875 | 6.2670 | 8.5812 | -1.2325 | 0.8052 | 0.8819 | 7 | 6 | 7 |
| F1 | 64 | 20.31% | 79.69% | 1.5064 | 0.7961 | 4.0881 | 6.3156 | 8.6654 | -1.2765 | 0.7646 | 0.8792 | 7 | 6 | 7 |
| F_always_fallback_crossfit | 64 | 0.00% | 100.00% | 1.9918 | 1.1007 | 6.2450 | 7.7724 | 9.0952 | -1.5079 | 0.7630 | 0.8034 | 9 | 9 | 11 |
| F1_crossfit | 64 | 20.31% | 79.69% | 1.9919 | 1.1070 | 6.2517 | 7.7693 | 9.0813 | -1.5002 | 0.7559 | 0.8035 | 10 | 9 | 12 |
| G0 | 64 | 100.00% | 0.00% | 1.5662 | 0.8458 | 3.4764 | 6.4591 | 10.4447 | -1.7328 | 0.7591 | 0.8673 | 4 | 5 | 6 |
| G_clip | 64 | 100.00% | 0.00% | 1.7150 | 0.8458 | 5.0681 | 6.4901 | 8.7147 | -1.3024 | 0.7435 | 0.8520 | 6 | 9 | 10 |
| G_always_fallback | 64 | 0.00% | 100.00% | 1.6021 | 1.1061 | 3.2575 | 4.7670 | 7.9565 | -0.9632 | 0.8227 | 0.9068 | 6 | 2 | 7 |
| G1 | 64 | 20.31% | 79.69% | 1.5779 | 0.9931 | 3.2553 | 4.8041 | 8.0639 | -0.9714 | 0.7834 | 0.9072 | 5 | 2 | 6 |
| G0_matched_blend | 64 | 100.00% | 0.00% | 1.5662 | 0.8458 | 3.4764 | 6.4591 | 10.4447 | -1.7328 | 0.7591 | 0.8673 | 4 | 5 | 6 |
| G_always_fallback_matched | 64 | 0.00% | 100.00% | 1.4322 | 0.8281 | 3.6939 | 5.5292 | 8.3729 | -1.1254 | 0.7821 | 0.9006 | 4 | 4 | 5 |
| G1_matched_blend | 64 | 20.31% | 79.69% | 1.4532 | 0.8443 | 3.6953 | 5.5542 | 8.4357 | -1.1574 | 0.7549 | 0.8992 | 4 | 4 | 5 |
| G_always_fallback_crossfit | 64 | 0.00% | 100.00% | 1.7987 | 1.0621 | 5.1870 | 6.9879 | 9.0418 | -1.4785 | 0.7963 | 0.8486 | 11 | 7 | 11 |
| G1_crossfit | 64 | 20.31% | 79.69% | 1.7975 | 0.9688 | 5.2196 | 6.9993 | 8.9933 | -1.4520 | 0.7555 | 0.8486 | 11 | 7 | 11 |

## Prospective protocol

All 100 FD003 engines observed at cycle 80 were eligible. SHA-256 ordering of decimal unit IDs assigned the first 50 to development and the rest to confirmation. All had a cycle 100 observation. Endpoint availability is checked for scoring only. No lifetime or remaining-life feature enters the split or policy. The target is s12(100) − s12(80), a 20-cycle change.

Free inputs are the three settings at cycle 80, current s12, its change since cycle 60 and its mean and standard deviation over cycles 60–80. Current s12 is centered on the retained window mean. Constant op3 has unit scale. Each purchase reveals one channel’s mean over cycles 61–80 minus its mean over 1–20. The evaluator sends only the requested scalar through the immutable public boundary. All policies and tariffs commit before confirmation scoring.

### Shared predictive model

The development archive standardizes the free and paid coordinates. Its response is the centered correction to the rolling-mean anchor, divided by the development target standard deviation. A split at the development median of passive s12 variability defines two training groups. Each Gaussian uses its group mean, 35% pooled covariance, 65% group covariance and diagonal ridges of 0.10 for features and 10⁻⁶ for the standardized response. The positive definite components start with group-frequency priors. Passive likelihoods give soft posterior probabilities. Each paid scalar updates the probabilities by its conditional density and the component means and covariances by Gaussian conditioning. Predictive variance includes within- and between-component variation.

All seven arms use this same model. Passive, AcquireAll and the two fixed schedules emit the posterior mean. Fixed purchases follow greedy reductions in the pooled development conditional variance after each earlier purchase. The ranking is s15 → s14 → s3 → s2 → s7 → s11 → s4. The adaptive arms have the same access to the posterior, guard and two-step search. The scan arm rebuilds the development covariance index, while both indexed arms reuse it.

### Risk-aware stopping

Each remaining sensor is feasible once. Passive clearance and permission to buy are separate. The guard checks nearest Mahalanobis distance against three times the square root of passive rank, leverage against one and width (two posterior standard deviations) against its development passive median. A width-only refusal scales the correction by the limit divided by width. Other refusals use the rolling-mean anchor. Simulated outcomes use the same checks.

For history h, stopping loss is [Var(Y given h) + (a(h) − E[Y given h])²] divided by development target variance. The action a(h) includes any required shrinkage. With V₀ equal to stopping loss, V₁ and V₂ each minimize between stopping and buying any remaining j at its tariff plus expected next value at the preceding depth. Five-point Gauss–Hermite quadrature per component integrates each reading. The second decision is optimized separately at each first-reading outcome. The policy buys only if the best two-step cost is strictly below stopping loss and acquisition is allowed. It replans after each real purchase, so a path can exceed two reads.

Per-engine G is minus squared error divided by development target variance (0.340293), minus tariff times reads. Total cost sums purchases. Verification counts sum archive rows rescanned, simulated quadrature outcomes, real Schur updates and guard assessments on observed states. They count events of different costs and exclude shared model fitting. They do not estimate wall time.

## Development results on 50 training engines

These in-sample scores describe the fit. Only the confirmation cohort and its subsets measure held-out predictive performance.

| Tariff | Policy | RMSE | CVaR90 | R² | Reads/engine | Total cost | Mean G | Paths | First | First two | Rescues | Fallbacks | Verification ops |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | Passive | 0.3256 | 0.5597 | 0.6884 | 0.00 | 0.000 | -0.311575 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.005 | AcquireAll | 0.2493 | 0.4804 | 0.8173 | 7.00 | 1.750 | -0.217667 | 1 | 1 | 1 | 0 | 0 | 350 |
| 0.005 | Fixed_1_Sensor | 0.2955 | 0.5580 | 0.7433 | 1.00 | 0.250 | -0.261675 | 1 | 1 | 0 | 0 | 0 | 50 |
| 0.005 | Fixed_2_Sensor | 0.2817 | 0.5095 | 0.7668 | 2.00 | 0.500 | -0.243153 | 1 | 1 | 1 | 0 | 0 | 100 |
| 0.005 | F_01_scan_prospective | 0.2614 | 0.4925 | 0.7991 | 3.38 | 0.845 | -0.217762 | 22 | 2 | 5 | 24 | 1 | 542547 |
| 0.005 | F_01_inc_prospective | 0.2614 | 0.4925 | 0.7991 | 3.38 | 0.845 | -0.217762 | 22 | 2 | 5 | 24 | 1 | 540047 |
| 0.005 | G_11_prospective | 0.2614 | 0.4925 | 0.7991 | 3.38 | 0.845 | -0.217762 | 22 | 2 | 5 | 24 | 1 | 540047 |
| 0.015 | Passive | 0.3256 | 0.5597 | 0.6884 | 0.00 | 0.000 | -0.311575 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.015 | AcquireAll | 0.2493 | 0.4804 | 0.8173 | 7.00 | 5.250 | -0.287667 | 1 | 1 | 1 | 0 | 0 | 350 |
| 0.015 | Fixed_1_Sensor | 0.2955 | 0.5580 | 0.7433 | 1.00 | 0.750 | -0.271675 | 1 | 1 | 0 | 0 | 0 | 50 |
| 0.015 | Fixed_2_Sensor | 0.2817 | 0.5095 | 0.7668 | 2.00 | 1.500 | -0.263153 | 1 | 1 | 1 | 0 | 0 | 100 |
| 0.015 | F_01_scan_prospective | 0.2698 | 0.4984 | 0.7861 | 2.04 | 1.530 | -0.244479 | 8 | 2 | 3 | 24 | 1 | 472716 |
| 0.015 | F_01_inc_prospective | 0.2698 | 0.4984 | 0.7861 | 2.04 | 1.530 | -0.244479 | 8 | 2 | 3 | 24 | 1 | 470216 |
| 0.015 | G_11_prospective | 0.2698 | 0.4984 | 0.7861 | 2.04 | 1.530 | -0.244479 | 8 | 2 | 3 | 24 | 1 | 470216 |
| 0.030 | Passive | 0.3256 | 0.5597 | 0.6884 | 0.00 | 0.000 | -0.311575 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.030 | AcquireAll | 0.2493 | 0.4804 | 0.8173 | 7.00 | 10.500 | -0.392667 | 1 | 1 | 1 | 0 | 0 | 350 |
| 0.030 | Fixed_1_Sensor | 0.2955 | 0.5580 | 0.7433 | 1.00 | 1.500 | -0.286675 | 1 | 1 | 0 | 0 | 0 | 50 |
| 0.030 | Fixed_2_Sensor | 0.2817 | 0.5095 | 0.7668 | 2.00 | 3.000 | -0.293153 | 1 | 1 | 1 | 0 | 0 | 100 |
| 0.030 | F_01_scan_prospective | 0.2959 | 0.5580 | 0.7427 | 1.04 | 1.560 | -0.288469 | 2 | 1 | 1 | 24 | 1 | 373306 |
| 0.030 | F_01_inc_prospective | 0.2959 | 0.5580 | 0.7427 | 1.04 | 1.560 | -0.288469 | 2 | 1 | 1 | 24 | 1 | 370806 |
| 0.030 | G_11_prospective | 0.2959 | 0.5580 | 0.7427 | 1.04 | 1.560 | -0.288469 | 2 | 1 | 1 | 24 | 1 | 370806 |
| 0.060 | Passive | 0.3256 | 0.5597 | 0.6884 | 0.00 | 0.000 | -0.311575 | 1 | 0 | 0 | 0 | 0 | 0 |
| 0.060 | AcquireAll | 0.2493 | 0.4804 | 0.8173 | 7.00 | 21.000 | -0.602667 | 1 | 1 | 1 | 0 | 0 | 350 |
| 0.060 | Fixed_1_Sensor | 0.2955 | 0.5580 | 0.7433 | 1.00 | 3.000 | -0.316675 | 1 | 1 | 0 | 0 | 0 | 50 |
| 0.060 | Fixed_2_Sensor | 0.2817 | 0.5095 | 0.7668 | 2.00 | 6.000 | -0.353153 | 1 | 1 | 1 | 0 | 0 | 100 |
| 0.060 | F_01_scan_prospective | 0.3176 | 0.5556 | 0.7035 | 0.48 | 1.440 | -0.325310 | 2 | 1 | 0 | 14 | 11 | 289562 |
| 0.060 | F_01_inc_prospective | 0.3176 | 0.5556 | 0.7035 | 0.48 | 1.440 | -0.325310 | 2 | 1 | 0 | 14 | 11 | 287062 |
| 0.060 | G_11_prospective | 0.3176 | 0.5556 | 0.7035 | 0.48 | 1.440 | -0.325310 | 2 | 1 | 0 | 14 | 11 | 287062 |

The [companion JSON](m2b_real_science_guard_summary.json) includes lineage and probe scores, calibration, cohort IDs, decision costs for both horizons, engine-level purchases, deployment permissions, errors, payoffs and operation counts.
