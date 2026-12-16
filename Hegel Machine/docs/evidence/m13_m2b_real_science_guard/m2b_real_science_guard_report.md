# M2b real-science guard and sensor acquisition

## B1-3A headline results across eight frozen lineages

This deterministic zero-LLM evaluation uses the exact historical V1 splits. It fits new numerical models. No archived model weights were re-executed. All six arms scored every terminal probe, including the retrospective subset exactly once. Mean through Worst are uncapped probe RMSE divided by public tolerance.

| Arm | Probes | Direct | Fallback | Mean | Median | P90 | CVaR90 | Worst | Worst R² | Median R² | Pooled R² | Catastrophes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | 418 | 100.00% | 0.00% | 6.8156 | 0.6627 | 2.7087 | 61.7115 | 480.0192 | -140173.7928 | 0.8671 | -42.5692 | 75 (17.94%) |
| F_clip | 418 | 100.00% | 0.00% | 1.4051 | 0.6627 | 3.9969 | 7.6402 | 19.4293 | -43.0714 | 0.8272 | 0.8586 | 83 (19.86%) |
| F1 | 418 | 40.43% | 59.57% | 1.0329 | 0.6782 | 1.8161 | 4.3109 | 9.1938 | -9.9228 | 0.8682 | 0.9074 | 57 (13.64%) |
| G0 | 418 | 100.00% | 0.00% | 5.4082 | 0.6575 | 2.3642 | 47.7260 | 359.7801 | -78744.7279 | 0.8754 | -23.9231 | 63 (15.07%) |
| G_clip | 418 | 100.00% | 0.00% | 1.3793 | 0.6582 | 3.9619 | 7.3588 | 15.0728 | -38.5899 | 0.8102 | 0.8656 | 75 (17.94%) |
| G1 | 418 | 38.28% | 61.72% | 0.9171 | 0.7071 | 1.7926 | 2.7626 | 8.0639 | -7.0562 | 0.8821 | 0.9275 | 50 (11.96%) |

F1 reduced pooled CVaR90 by 93.0%, worst RMSE/tolerance by 98.1% and the catastrophe rate by 24.0% relative to F0. Median R² changed by +0.0012. The guard used fallback on 1,704 of 5,227 rows.

G1 reduced pooled CVaR90 by 94.2%, worst RMSE/tolerance by 97.8% and the catastrophe rate by 20.6% relative to G0. Median R² changed by +0.0068. The guard used fallback on 1,785 of 5,227 rows.

The pooled improvements vary by suite. On historical C-MAPSS the graph guard reduced tail error but increased catastrophes from 32 to 39. Both pooled median RMSE/tolerance values rose slightly. Variants and suites share source observations, so the comparisons are descriptive.

## B1-3B headline results on 50 confirmation engines

NASA C-MAPSS FD003 contains simulated engineering degradation trajectories. RMSE and upper-tail absolute error are in pps/psi. Higher mean G is better.

| Tariff | Policy | RMSE | CVaR90 | R² | Reads/engine | Total cost | Mean G | Rescues | Fallbacks | Verification ops |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | Passive | 0.5456 | 1.1617 | 0.2568 | 0.00 | 0.000 | -0.874875 | 0 | 0 | 0 |
| 0.005 | AcquireAll | 0.4929 | 1.0312 | 0.3936 | 7.00 | 1.750 | -0.748890 | 0 | 0 | 350 |
| 0.005 | F_01_scan_prospective | 0.4904 | 1.0527 | 0.3996 | 1.26 | 0.315 | -0.713134 | 25 | 10 | 3180 |
| 0.005 | G_11_prospective | 0.4904 | 1.0527 | 0.3996 | 1.26 | 0.315 | -0.713134 | 25 | 10 | 680 |
| 0.015 | Passive | 0.5456 | 1.1617 | 0.2568 | 0.00 | 0.000 | -0.874875 | 0 | 0 | 0 |
| 0.015 | AcquireAll | 0.4929 | 1.0312 | 0.3936 | 7.00 | 5.250 | -0.818890 | 0 | 0 | 350 |
| 0.015 | F_01_scan_prospective | 0.4926 | 1.0662 | 0.3942 | 1.02 | 0.765 | -0.728452 | 23 | 12 | 3104 |
| 0.015 | G_11_prospective | 0.4926 | 1.0662 | 0.3942 | 1.02 | 0.765 | -0.728452 | 23 | 12 | 604 |
| 0.030 | Passive | 0.5456 | 1.1617 | 0.2568 | 0.00 | 0.000 | -0.874875 | 0 | 0 | 0 |
| 0.030 | AcquireAll | 0.4929 | 1.0312 | 0.3936 | 7.00 | 10.500 | -0.923890 | 0 | 0 | 350 |
| 0.030 | F_01_scan_prospective | 0.5005 | 1.0696 | 0.3746 | 0.78 | 1.170 | -0.759652 | 19 | 16 | 3028 |
| 0.030 | G_11_prospective | 0.5005 | 1.0696 | 0.3746 | 0.78 | 1.170 | -0.759652 | 19 | 16 | 528 |
| 0.060 | Passive | 0.5456 | 1.1617 | 0.2568 | 0.00 | 0.000 | -0.874875 | 0 | 0 | 0 |
| 0.060 | AcquireAll | 0.4929 | 1.0312 | 0.3936 | 7.00 | 21.000 | -1.133890 | 0 | 0 | 350 |
| 0.060 | F_01_scan_prospective | 0.5156 | 1.0691 | 0.3363 | 0.46 | 1.380 | -0.808883 | 8 | 27 | 2954 |
| 0.060 | G_11_prospective | 0.5156 | 1.0691 | 0.3363 | 0.46 | 1.380 | -0.808883 | 8 | 27 | 454 |

Both policies bought fewer readings at every increase in tariff and outperformed both fixed policies at the two intermediate tariffs. The indexed and scan implementations made identical decisions. Indexing saved covariance work without changing payoff. A rescue means deployment became permissible after a paid reading. It makes no claim about the realized error for that engine.

## Historical comparisons and scope

The frozen [Stage F audit bundle](../u5_stage_f4_v1_replication_9d739bdaf/STAGE_F_COMBINED_58RUN_AUDIT_BUNDLE.json) records the following FullHegel failures. The last six columns give new RMSE/tolerance values on those exact probes.

| Archived model | Probe | Archived R² | Archived RMSE/tol | F0 | F_clip | F1 | G0 | G_clip | G1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-6.2-Sol | l3_long_01_term_d_26_hi | -150.451706 | 23.702838 | 326.2365 | 6.9541 | 1.7500 | 244.4387 | 6.9382 | 1.9117 |
| GPT-6.1-Terra | l2_long_01_term_d_28_hi | -1625.612820 | 43.790927 | 0.9136 | 0.9136 | 0.8809 | 0.9796 | 0.9796 | 1.1198 |

Each variant starts with an empty library. Only public training observations are added, and scheduled replays carry no extra weight. Terminal scoring excludes online and nested calibration tasks. Yacht includes Froude 0.350 and 0.425, and Airfoil includes angles above 5.5 degrees. The historical fleet builder uses final lifetime in its eligibility and split. Only B1-3B makes a prospective claim.

The private scorer passes immutable requests with opaque keys, neutral domains, feature names, coordinates, tolerance and empty metadata. It commits predictions before accessing test responses. Within each family, the raw, clipped and guarded arms share the same candidate predictions.

### Training and guard calibration

Flat fits use centered, scaled polynomial bases of degrees 1–3 including interactions, and a basis with signed log and rational terms. Generalized cross-validation selects the basis and ridge penalty (0.0001 or 0.25). The regularized challengers supply disagreement. The guard checks nearest Mahalanobis distance against √(dimension + 1), leverage against 1, and spread against the larger of three tolerances and twice the fallback model’s leave-one-out training RMSE. It checks the actual denominators and log arguments. These static observations have zero calibration age and a single regression action.

On rejection the local fallback uses support-anchored ridge regression. In one dimension leave-one-out error selects a quadratic or linear spline. A ridge tangent with curvature shrunk by training prediction error extends the boundary. Multivariate fits use linear and inverse hyperbolic sine terms with bounded coordinates and a linear continuation in two dimensions. The initial fallback showed higher pooled catastrophe counts during development. The revision used training residuals to adapt to curvature. Historical results are exploratory.

The graph updates training prototypes on new evidence. A prototype must beat the leave-one-out constant predictor and pass a residual scale check. Edges use only equal dimensionality and offset-adjusted training residuals that improve on a constant and stay within the larger of one tolerance and half a training standard deviation. Up to five compatible prototypes vote by median within their observed boxes. The local fit supplies missing support. With edges, G0 puts 25% weight on this consensus and G1 raises that share to 75% on fallback. The JSON records training evidence IDs and dependencies.

### Coverage and projection

A direct probe uses no fallback rows. All rows, including fallback predictions, enter the scores. The JSON also gives direct row coverage. V1 marks an unevaluated probe, a negative six-decimal probe R² or an unrounded RMSE/tolerance above 5 as catastrophic. Missing predictions stop publication. Summaries use V1’s six-decimal uncapped ratios. Pooled R² combines all benchmark-scale rows. CVaR90 averages the largest ⌈n/10⌉ losses.

The independent training envelope extends each domain’s observed response range on both sides by the larger of that range and four public tolerances. The scorer checks exact projection and the absolute-error inequality point by point whenever the target is inside. Outside the envelope clipping can increase error.

| Family | Inside | Changed inside | Violations inside | Outside | Worse outside |
| --- | --- | --- | --- | --- | --- |
| F | 5044 | 137 | 0 | 183 | 67 |
| G | 5044 | 131 | 0 | 183 | 89 |

## Historical results by suite

### r1_yacht

| Arm | Probes | Direct | Fallback | Mean | Median | P90 | CVaR90 | Worst | Worst R² | Median R² | Pooled R² | Catastrophes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | 64 | 100.00% | 0.00% | 1.2523 | 0.4915 | 2.9412 | 6.7315 | 10.3638 | -0.3455 | 0.9902 | 0.9728 | 4 (6.25%) |
| F_clip | 64 | 100.00% | 0.00% | 1.8908 | 0.4915 | 8.1261 | 9.9907 | 13.0340 | -0.9775 | 0.9894 | 0.9384 | 10 (15.62%) |
| F1 | 64 | 45.31% | 54.69% | 1.0061 | 0.4915 | 1.7133 | 4.7405 | 9.1938 | -0.3249 | 0.9907 | 0.9842 | 2 (3.12%) |
| G0 | 64 | 100.00% | 0.00% | 1.0854 | 0.4752 | 2.5249 | 5.3024 | 8.1678 | 0.2234 | 0.9911 | 0.9825 | 4 (6.25%) |
| G_clip | 64 | 100.00% | 0.00% | 1.8789 | 0.4752 | 8.0837 | 9.9488 | 12.8762 | -0.9299 | 0.9908 | 0.9390 | 10 (15.62%) |
| G1 | 64 | 37.50% | 62.50% | 0.7296 | 0.4775 | 1.5938 | 2.1026 | 3.4903 | 0.8582 | 0.9921 | 0.9958 | 0 (0.00%) |

### r2_airfoil

| Arm | Probes | Direct | Fallback | Mean | Median | P90 | CVaR90 | Worst | Worst R² | Median R² | Pooled R² | Catastrophes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | 48 | 100.00% | 0.00% | 27.0020 | 0.7943 | 2.4374 | 252.1899 | 480.0192 | -140173.7928 | 0.6932 | -6273.2569 | 9 (18.75%) |
| F_clip | 48 | 100.00% | 0.00% | 1.2632 | 0.7943 | 2.4374 | 5.1258 | 6.6527 | -25.9248 | 0.6932 | -0.9895 | 9 (18.75%) |
| F1 | 48 | 43.75% | 56.25% | 0.8908 | 0.7638 | 1.8088 | 2.3140 | 2.7130 | -1.1800 | 0.6930 | 0.4581 | 7 (14.58%) |
| G0 | 48 | 100.00% | 0.00% | 20.4427 | 0.7920 | 2.2567 | 189.3331 | 359.7801 | -78744.7279 | 0.7047 | -3521.2749 | 8 (16.67%) |
| G_clip | 48 | 100.00% | 0.00% | 1.2521 | 0.7920 | 2.2567 | 5.1041 | 6.6527 | -25.9248 | 0.7047 | -0.9439 | 8 (16.67%) |
| G1 | 48 | 43.75% | 56.25% | 0.8923 | 0.7710 | 1.8159 | 2.2173 | 2.6479 | -1.0189 | 0.6986 | 0.4805 | 7 (14.58%) |

### l3_multiphysics_56ep

| Arm | Probes | Direct | Fallback | Mean | Median | P90 | CVaR90 | Worst | Worst R² | Median R² | Pooled R² | Catastrophes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | 162 | 100.00% | 0.00% | 8.0197 | 0.6554 | 3.8541 | 70.6266 | 335.3433 | -56173.3042 | 0.9675 | -198.1758 | 24 (14.81%) |
| F_clip | 162 | 100.00% | 0.00% | 1.4499 | 0.6554 | 3.7366 | 7.8866 | 19.4293 | -23.5701 | 0.9675 | 0.8154 | 24 (14.81%) |
| F1 | 162 | 31.48% | 68.52% | 1.0721 | 0.7028 | 2.0748 | 4.3978 | 6.8692 | -1.4975 | 0.9621 | 0.9347 | 11 (6.79%) |
| G0 | 162 | 100.00% | 0.00% | 6.4514 | 0.6121 | 3.1815 | 55.7873 | 251.1981 | -31519.3392 | 0.9690 | -117.0451 | 19 (11.73%) |
| G_clip | 162 | 100.00% | 0.00% | 1.3946 | 0.6121 | 3.6762 | 7.3709 | 15.0728 | -23.5701 | 0.9662 | 0.8265 | 21 (12.96%) |
| G1 | 162 | 29.01% | 70.99% | 0.8580 | 0.7249 | 1.7725 | 2.3339 | 5.3517 | -0.8836 | 0.9663 | 0.9583 | 4 (2.47%) |

### l2_cmapss_fleet

| Arm | Probes | Direct | Fallback | Mean | Median | P90 | CVaR90 | Worst | Worst R² | Median R² | Pooled R² | Catastrophes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F0 | 144 | 100.00% | 0.00% | 1.2048 | 0.6734 | 1.9046 | 5.7231 | 10.4447 | -123.8143 | 0.4384 | 0.8410 | 38 (26.39%) |
| F_clip | 144 | 100.00% | 0.00% | 1.1861 | 0.6734 | 1.9286 | 5.5417 | 9.0371 | -43.0714 | 0.4152 | 0.8683 | 40 (27.78%) |
| F1 | 144 | 47.22% | 52.78% | 1.0481 | 0.6720 | 1.6573 | 4.3357 | 8.6654 | -9.9228 | 0.4443 | 0.9054 | 37 (25.69%) |
| G0 | 144 | 100.00% | 0.00% | 1.1445 | 0.6750 | 1.6713 | 5.0328 | 10.4447 | -69.8450 | 0.4700 | 0.8733 | 32 (22.22%) |
| G_clip | 144 | 100.00% | 0.00% | 1.1825 | 0.6750 | 1.9208 | 5.3851 | 8.7147 | -38.5899 | 0.4508 | 0.8751 | 36 (25.00%) |
| G1 | 144 | 47.22% | 52.78% | 1.0753 | 0.7144 | 1.9949 | 3.5545 | 8.0639 | -7.0562 | 0.4508 | 0.9257 | 39 (27.08%) |

## Prospective protocol

All 100 engines observed at cycle 80 were eligible. SHA-256 ordering of decimal engine IDs assigned the first 50 to development and the rest to confirmation. Every engine had a cycle 100 observation. Endpoint availability is checked for scoring only. There is no lifetime threshold, RUL feature or future sensor input. The target is s12(100) − s12(80), a 20-cycle change.

Free inputs are the three settings at cycle 80, current s12, its change since cycle 60 and its mean and standard deviation over cycles 60–80. Current s12 is centered on the retained window mean. Constant op3 has unit scale. Each purchase reveals one sensor’s mean over cycles 61–80 minus its mean over 1–20. The seven auxiliary columns (s2, s3, s4, s7, s11, s14, s15) add seven independent dimensions on development engines. The policy receives only paid summaries.

All scaling, covariance, regression and risk calibration use development data alone. A ridge model predicts a correction to the rolling-mean forecast with feature penalty 0.10 on standardized covariances. A Student t model with eight degrees of freedom rescales conditional uncertainty by observed Mahalanobis distance. Each one-step expected normalized squared-error reduction is the scaled squared sensor–response covariance divided by sensor variance. The best strictly positive net value wins. Both policies update after each read and stop at the first safe deployment.

Passive deployment, acquisition feasibility and post-measurement deployment are separate permissions. Each listed sensor is feasible once. The guard checks the posterior interval width of two standard deviations against median passive width on development engines, leverage against 1 and distance against three times the square root of passive rank. A rejected forecast with no profitable read falls back to the rolling mean, retaining a proportionally shrunk correction for excess width alone. Passive and AcquireAll are unconditional controls.

Per-engine G is minus squared error divided by development target variance (0.340293), minus tariff times reads. Total cost sums purchases. Verification ops count development rows rescanned for covariance, options evaluated, Schur updates and guard assessments. The indexed policy reuses a 50-row index built once at training. Both policies still use support rows inside guard assessments. These counts measure work events, not elapsed time.

## Development results on 50 training engines

These in-sample scores describe the fitted models. Only the confirmation cohort measures out-of-sample performance.

| Tariff | Policy | RMSE | CVaR90 | R² | Reads/engine | Total cost | Mean G | Rescues | Fallbacks | Verification ops |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | Passive | 0.3307 | 0.5896 | 0.6786 | 0.00 | 0.000 | -0.321366 | 0 | 0 | 0 |
| 0.005 | AcquireAll | 0.2806 | 0.5425 | 0.7686 | 7.00 | 1.750 | -0.266448 | 0 | 0 | 350 |
| 0.005 | F_01_scan_prospective | 0.3108 | 0.5740 | 0.7162 | 0.90 | 0.225 | -0.288310 | 18 | 7 | 2999 |
| 0.005 | G_11_prospective | 0.3108 | 0.5740 | 0.7162 | 0.90 | 0.225 | -0.288310 | 18 | 7 | 499 |
| 0.015 | Passive | 0.3307 | 0.5896 | 0.6786 | 0.00 | 0.000 | -0.321366 | 0 | 0 | 0 |
| 0.015 | AcquireAll | 0.2806 | 0.5425 | 0.7686 | 7.00 | 5.250 | -0.336448 | 0 | 0 | 350 |
| 0.015 | F_01_scan_prospective | 0.3125 | 0.5854 | 0.7130 | 0.72 | 0.540 | -0.297820 | 16 | 9 | 2944 |
| 0.015 | G_11_prospective | 0.3125 | 0.5854 | 0.7130 | 0.72 | 0.540 | -0.297820 | 16 | 9 | 444 |
| 0.030 | Passive | 0.3307 | 0.5896 | 0.6786 | 0.00 | 0.000 | -0.321366 | 0 | 0 | 0 |
| 0.030 | AcquireAll | 0.2806 | 0.5425 | 0.7686 | 7.00 | 10.500 | -0.441448 | 0 | 0 | 350 |
| 0.030 | F_01_scan_prospective | 0.3162 | 0.5854 | 0.7062 | 0.56 | 0.840 | -0.310572 | 14 | 11 | 2890 |
| 0.030 | G_11_prospective | 0.3162 | 0.5854 | 0.7062 | 0.56 | 0.840 | -0.310572 | 14 | 11 | 390 |
| 0.060 | Passive | 0.3307 | 0.5896 | 0.6786 | 0.00 | 0.000 | -0.321366 | 0 | 0 | 0 |
| 0.060 | AcquireAll | 0.2806 | 0.5425 | 0.7686 | 7.00 | 21.000 | -0.651448 | 0 | 0 | 350 |
| 0.060 | F_01_scan_prospective | 0.3271 | 0.6036 | 0.6857 | 0.30 | 0.900 | -0.332335 | 5 | 20 | 2830 |
| 0.060 | G_11_prospective | 0.3271 | 0.6036 | 0.6857 | 0.30 | 0.900 | -0.332335 | 5 | 20 | 330 |

The companion JSON includes lineage and probe scores, calibration, cohort IDs, engine-level purchases, expected net values, deployment permissions, errors, payoffs and operation counts.
