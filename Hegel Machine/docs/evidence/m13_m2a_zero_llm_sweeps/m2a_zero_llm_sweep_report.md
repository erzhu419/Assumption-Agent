# M2c · Continual calibration and decision verification

The full run used 16 workers and took 44.202 s through simulation, aggregation and JSON archival. Process startup and Markdown output are excluded. The JSON contains deterministic estimates. Timing measurements appear only here.

The audit recorded 0 live LLM calls and 0 budget violations. An exhausted allowance counts as a safe fallback, separately from violations.

## Nine-cell comparator hierarchy

The primary interaction is I_HV_inc = G_11 − H_10 − F_01_inc_laplacian + F_00_inc. The archival diagnostic is I_HV_scan = G_11 − H_10 − F_01_scan_laplacian + F_00_scan. Both use net payoff. All differences below are paired stream means per round.

| Design | Budget | ΔG vs optimized flat | ΔG vs scan | I_HV_inc | I_HV_scan | Scan 95% t CI | Ops G / flat | Rebuilds G / flat |
|---|---|---|---|---|---|---|---|---|
| primary | generous | 0.000000 | 0.000000 | 0.000000 | 0.000000 | [0.000000, 0.000000] | 4488 / 4488 | 1923 / 1923 |
| primary | restricted | 0.000000 | 0.044316 | 0.000000 | 0.024617 | [0.021214, 0.028021] | 4488 / 4488 | 1923 / 1923 |
| quarter_span | generous | 0.000000 | 0.000000 | 0.000000 | 0.000000 | [0.000000, 0.000000] | 4506 / 4506 | 1837 / 1837 |
| quarter_span | restricted | 0.000000 | 0.050024 | 0.000000 | 0.030325 | [0.026195, 0.034454] | 4506 / 4506 | 1837 / 1837 |

G_11 and F_01_inc_laplacian matched exactly on every nine-cell stream in U, C, G, verification operations and matrix rebuilds. Coarse version invalidation already suffices here. Savings against archival scans cannot isolate the value of explicit dependencies. Theorem C tests that question with many overlapping decisions sharing the same estimates.

The primary design has unit spans. The exploratory quarter-span replication shortens target references to [0, 0.25], increasing local slope variance 16-fold. All generous-budget runs also matched the full Laplacian scan within 1e−12.

| Level | Arms | Reuse and estimation |
|---|---|---|
| 1 | F_00_bundle, F_01_bundle | Bundle-local policy and calibration |
| 2 | F_00_scan, F_01_scan, F_01_scan_laplacian | Full policy and calibration archive scans |
| 3 | F_01_key | Policy dictionary with raw calibration scans |
| 4 | F_01_suff | Policy dictionary and once-per-round cell table verification with dense GLS |
| 5 | F_00_inc, F_01_inc_local, F_01_inc_laplacian | Policy dictionary, versioned cell statistics and incremental GLS |
| 6 | H_10, G_11 | Explicit dependency graph and incremental GLS |

## Theorem B · Equal-budget precision boundary

At each target span the sweep crosses six matchings, two noise levels (0.06 and 0.12) and 3 independent replicates. Paired arms share each 24-round stream with fault probability 0.10 and generous verification. Each ratio reuses the same physical seeds. Only the available target reference span changes.

The fixed-design audit spends six pairs (0.36) per design on separate initial-epoch draws. One unit-span pair per source gives crossed target variance 3σ² by GLS. Two pairs per target give local variance σ²/r² at r = s_T/s_X. Their ratio is 3r². The tie is at 1/√3 = 0.577350, just below 0.58. The crossed design loses precision at 1.00, 0.75 and 0.58 and gains precision at 0.50 and 0.25. The empirical MSE uses all targets including rejected cycles.

| r | Streams | 3r² | GLS ratio | Crossed MSE | Local MSE | Online off-cell pairs |
|---|---|---|---|---|---|---|
| 1.00 | 36 | 3.000000 | 3.000000 | 0.024493 | 0.010990 | 40 |
| 0.75 | 36 | 1.687500 | 1.687500 | 0.024493 | 0.019538 | 40 |
| 0.58 | 36 | 1.009200 | 1.009200 | 0.024493 | 0.032669 | 47 |
| 0.50 | 36 | 0.750000 | 0.750000 | 0.024493 | 0.043959 | 66 |
| 0.25 | 36 | 0.187500 | 0.187500 | 0.024493 | 0.175838 | 67 |

The MSE columns are finite-sample estimates. At 0.58, sampling variation can outweigh the 0.92% population variance difference.

Online arms choose when to spend under a common verification allowance and tariff. Both active arms can use crossed evidence. Only G_11 can buy off-cell references. The precision boundary alone does not determine realized payoff. The following effects subtract each comparator from G_11, per round. Wins and one-sided paired t tests favor lower costs and higher utility and net payoff. Intervals are two-sided 95% paired t intervals. Tests are unadjusted.

| r | Comparator | Effect | Mean | 95% CI | W/T/L | One-sided p |
|---|---|---|---|---|---|---|
| 1.00 | F_01_inc_local | ΔU/T | 0.000309 | [-0.003127, 0.003744] | 6/19/11 | 0.42816 |
| 1.00 | F_01_inc_local | ΔC/T | -0.001076 | [-0.002194, 0.000041] | 11/21/4 | 0.029267 |
| 1.00 | F_01_inc_local | ΔG/T | 0.001385 | [-0.001989, 0.004759] | 8/18/10 | 0.20517 |
| 1.00 | F_00_inc | ΔU/T | 0.173032 | [0.150912, 0.195153] | 36/0/0 | 7.1753e-18 |
| 1.00 | F_00_inc | ΔC/T | 0.072083 | [0.070447, 0.073720] | 0/0/36 | 1 |
| 1.00 | F_00_inc | ΔG/T | 0.100949 | [0.078653, 0.123245] | 36/0/0 | 3.6692e-11 |
| 0.75 | F_01_inc_local | ΔU/T | -0.000077 | [-0.003950, 0.003795] | 6/18/12 | 0.51602 |
| 0.75 | F_01_inc_local | ΔC/T | -0.001076 | [-0.002194, 0.000041] | 11/21/4 | 0.029267 |
| 0.75 | F_01_inc_local | ΔG/T | 0.000999 | [-0.002832, 0.004831] | 8/17/11 | 0.29993 |
| 0.75 | F_00_inc | ΔU/T | 0.172454 | [0.150373, 0.194535] | 36/0/0 | 7.5341e-18 |
| 0.75 | F_00_inc | ΔC/T | 0.072014 | [0.070392, 0.073636] | 0/0/36 | 1 |
| 0.75 | F_00_inc | ΔG/T | 0.100440 | [0.078202, 0.122678] | 36/0/0 | 3.8999e-11 |
| 0.58 | F_01_inc_local | ΔU/T | 0.000772 | [-0.003204, 0.004747] | 8/16/12 | 0.34798 |
| 0.58 | F_01_inc_local | ΔC/T | -0.001076 | [-0.002348, 0.000195] | 12/19/5 | 0.047255 |
| 0.58 | F_01_inc_local | ΔG/T | 0.001848 | [-0.002138, 0.005834] | 9/15/12 | 0.17655 |
| 0.58 | F_00_inc | ΔU/T | 0.173515 | [0.151542, 0.195488] | 36/0/0 | 5.3558e-18 |
| 0.58 | F_00_inc | ΔC/T | 0.071528 | [0.069716, 0.073339] | 0/0/36 | 1 |
| 0.58 | F_00_inc | ΔG/T | 0.101987 | [0.080048, 0.123925] | 36/0/0 | 1.8859e-11 |
| 0.50 | F_01_inc_local | ΔU/T | -0.000367 | [-0.004071, 0.003338] | 8/16/12 | 0.57902 |
| 0.50 | F_01_inc_local | ΔC/T | -0.000729 | [-0.002233, 0.000775] | 11/18/7 | 0.16592 |
| 0.50 | F_01_inc_local | ΔG/T | 0.000363 | [-0.003350, 0.004075] | 10/14/12 | 0.42197 |
| 0.50 | F_00_inc | ΔU/T | 0.172126 | [0.149976, 0.194275] | 36/0/0 | 8.7849e-18 |
| 0.50 | F_00_inc | ΔC/T | 0.071493 | [0.069616, 0.073370] | 0/0/36 | 1 |
| 0.50 | F_00_inc | ΔG/T | 0.100633 | [0.078521, 0.122744] | 36/0/0 | 3.2212e-11 |
| 0.25 | F_01_inc_local | ΔU/T | 0.000579 | [-0.002741, 0.003898] | 9/17/10 | 0.36276 |
| 0.25 | F_01_inc_local | ΔC/T | -0.000278 | [-0.001715, 0.001160] | 11/17/8 | 0.34859 |
| 0.25 | F_01_inc_local | ΔG/T | 0.000856 | [-0.002692, 0.004405] | 12/14/10 | 0.3136 |
| 0.25 | F_00_inc | ΔU/T | 0.172126 | [0.149976, 0.194275] | 36/0/0 | 8.7849e-18 |
| 0.25 | F_00_inc | ΔC/T | 0.071563 | [0.069665, 0.073460] | 0/0/36 | 1 |
| 0.25 | F_00_inc | ΔG/T | 0.100563 | [0.078433, 0.122694] | 36/0/0 | 3.3495e-11 |

Against local-forward planning the mean net difference was positive at 5/5 ratios. The 95% interval excluded zero on the positive side at 0/5 ratios.

## Theorem C · Overlapping decisions under a verification cap

Each M uses 24 independent paired streams of 36 rounds. Seeds vary independently across sizes. Twelve disjoint calibration edges feed one incremental GLS fit shared by all arms. Each random permutation of the twelve premises includes one local epoch change (shift to ±0.25) and eleven same-epoch refinements. Independent uniform noise spans ±0.12. Every admission changes its premise posterior ID.

Each decision uses one of two hubs and one or two peripheral premises. Half the decisions are queried uniformly after each update. For GLS changes x from the initial fit, the action gap is g = a + Σ(wᵢxᵢ + qxᵢ²). Initial |a| is uniform on [0.002, 0.03] with probability ¼ and [0.5, 1.4] otherwise. Signs are random, |wᵢ| is uniform on [0.5, 1.2] and half the tasks are linear (q = 0). The rest draw q uniformly on [0.01, 0.04]. Payoffs are ±g/2 and passive fallback earns zero. This scores decisions against the current posterior, so it isolates compute from estimation error.

The flat comparator invalidates adjacent decisions in arrival order, coalescing repeated updates. Both passive arms retain unaffected initial actions and fall back after revocation. The scan verifies one raw record per op before rebuilding all policies. The stale control ignores same-epoch changes. Both active graph arms prioritize estimated flip probability times |g| divided by price, using a Gaussian mixture with scales 0.06 and 0.25. Only the full arm checks M > 2B + ρ, with B = 0.001 and ρ = (|wᵢ| + q)|Δxᵢ| + qΔxᵢ². This uses the exact linear sensitivity for q = 0 and the worst-case absolute derivative on |xᵢ| ≤ 0.5 otherwise. Checks cost 1 op, reconstructions cost 4 ops and 0.04. Unchecked policies lose eligibility immediately.

The full arm improved U, C and G over coarse with positive I_HV_inc in 12/12 cells at b ∈ {8, 12, 16, 24}. Unlimited-budget utility ties covered 72/72 pairs. Certified stale deployments across the grid totaled 0. The stale control can earn more by deploying unchecked actions. Its flips count deployments that chose the wrong action. Each costs the full absolute gap in utility. Across all budget replays these mistakes cost the stale control 894.068 utility units relative to choosing correctly on those same deployments.

Entries are paired differences per round, full minus comparator. Triples show ΔU, ΔC and ΔG. Brackets give the 95% paired t interval on ΔG against coarse. I_HV_inc subtracts H_10_dep and F_01_inc_coarse from full and adds F_00_inc_dep, all on G.

| M | b | Coarse ΔU | ΔC | ΔG [95% CI] | Stale ΔU / ΔC / ΔG | No renewal ΔU / ΔC / ΔG | I_HV_inc |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 4 | 0.8509 | -0.0356 | 0.8865 [0.7684, 1.0047] | -1.0439 / -0.0064 / -1.0375 | 1.3116 / -0.0356 / 1.3472 | 0.8865 |
| 16 | 8 | 1.2538 | -0.0673 | 1.3210 [1.2185, 1.4236] | 0.0610 / 0.0016 / 0.0594 | 1.7116 / -0.0673 / 1.7789 | 1.3210 |
| 16 | 12 | 0.4745 | -0.1008 | 0.5752 [0.5226, 0.6279] | 0.0442 / 0.0026 / 0.0416 | 0.7693 / -0.1010 / 0.8702 | 0.5752 |
| 16 | 16 | 0.2031 | -0.1114 | 0.3146 [0.2857, 0.3435] | 0.0341 / 0.0027 / 0.0313 | 0.3316 / -0.1116 / 0.4432 | 0.3146 |
| 16 | 24 | 0.0703 | -0.1170 | 0.1873 [0.1751, 0.1995] | 0.0295 / 0.0027 / 0.0268 | 0.1105 / -0.1170 / 0.2275 | 0.1873 |
| 16 | 32 | 0.0000 | -0.1194 | 0.1194 [0.1170, 0.1217] | 0.0209 / 0.0027 / 0.0182 | 0.0000 / -0.1194 / 0.1194 | 0.1194 |
| 16 | inf | 0.0000 | -0.1194 | 0.1194 [0.1170, 0.1217] | 0.0209 / 0.0027 / 0.0182 | 0.0000 / -0.1194 / 0.1194 | 0.1194 |
| 32 | 4 | 0.9318 | -0.0351 | 0.9669 [0.8016, 1.1322] | -3.3907 / -0.0117 / -3.3790 | 1.5498 / -0.0351 / 1.5850 | 0.9669 |
| 32 | 8 | 1.7246 | -0.0504 | 1.7750 [1.6010, 1.9491] | -2.0634 / 0.0111 / -2.0744 | 2.6801 / -0.0504 / 2.7305 | 1.7750 |
| 32 | 12 | 2.6122 | -0.0755 | 2.6877 [2.4902, 2.8852] | -0.4598 / 0.0252 / -0.4850 | 3.7187 / -0.0755 / 3.7942 | 2.6877 |
| 32 | 16 | 2.4194 | -0.1323 | 2.5517 [2.4070, 2.6964] | 0.0861 / 0.0081 / 0.0779 | 3.4458 / -0.1323 / 3.5782 | 2.5517 |
| 32 | 24 | 0.9800 | -0.2015 | 1.1815 [1.1174, 1.2457] | 0.0637 / 0.0087 / 0.0549 | 1.4588 / -0.2005 / 1.6593 | 1.1815 |
| 32 | 32 | 0.4138 | -0.2246 | 0.6383 [0.5978, 0.6789] | 0.0558 / 0.0090 / 0.0468 | 0.6460 / -0.2236 / 0.8696 | 0.6383 |
| 32 | inf | 0.0000 | -0.2378 | 0.2378 [0.2328, 0.2428] | 0.0441 / 0.0091 / 0.0350 | 0.0000 / -0.2378 / 0.2378 | 0.2378 |
| 64 | 4 | 1.1336 | -0.0352 | 1.1688 [1.0004, 1.3371] | -6.8713 / -0.0248 / -6.8464 | 1.7467 / -0.0352 / 1.7819 | 1.1688 |
| 64 | 8 | 2.0370 | -0.0544 | 2.0914 [1.8347, 2.3481] | -5.9757 / -0.0143 / -5.9614 | 3.3281 / -0.0544 / 3.3825 | 2.0914 |
| 64 | 12 | 2.9914 | -0.0762 | 3.0675 [2.8623, 3.2727] | -4.8243 / 0.0006 / -4.8249 | 4.5834 / -0.0762 / 4.6595 | 3.0675 |
| 64 | 16 | 3.5799 | -0.0945 | 3.6744 [3.4691, 3.8797] | -3.7087 / 0.0216 / -3.7303 | 5.5054 / -0.0945 / 5.5998 | 3.6744 |
| 64 | 24 | 5.0698 | -0.1485 | 5.2183 [4.9659, 5.4707] | -0.8048 / 0.0469 / -0.8517 | 7.3668 / -0.1485 / 7.5153 | 5.2183 |
| 64 | 32 | 4.6328 | -0.2627 | 4.8955 [4.6986, 5.0923] | 0.2092 / 0.0123 / 0.1969 | 6.7303 / -0.2627 / 6.9930 | 4.8955 |
| 64 | inf | 0.0000 | -0.4737 | 0.4737 [0.4677, 0.4797] | 0.0829 / 0.0141 / 0.0688 | 0.0000 / -0.4737 / 0.4737 | 0.4737 |

Work totals pair the full arm with coarse in that order. Checks and renewals are for the full arm alone. CPU and wall seconds sum process and elapsed times per arm, including setup and scoring, excluding the common GLS and task generation. The op schedule prices verification work separately from Python execution time. Under these prices a scalar check costs one quarter of a policy rebuild. The measured CPU times include the Python overhead of immutable certificate and heap updates.

| M | b | Checks | Renewals | Rebuilds | Fallbacks | Ops | Stale control flips | CPU s | Wall s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 4 | 1489 | 1379 | 94 / 864 | 3179 / 4705 | 1865 / 3456 | 435 | 0.0783 / 0.0151 | 0.1223 / 0.0200 |
| 16 | 8 | 2834 | 2554 | 275 / 1728 | 140 / 2910 | 3934 / 6912 | 435 | 0.0962 / 0.0189 | 0.1564 / 0.0234 |
| 16 | 12 | 2874 | 2575 | 299 / 2476 | 22 / 1092 | 4070 / 9904 | 435 | 0.0984 / 0.0236 | 0.1535 / 0.0320 |
| 16 | 16 | 2878 | 2576 | 302 / 2709 | 8 / 465 | 4086 / 10836 | 435 | 0.1041 / 0.0270 | 0.1531 / 0.0351 |
| 16 | 24 | 2880 | 2578 | 302 / 2830 | 0 / 156 | 4088 / 11320 | 435 | 0.1063 / 0.0286 | 0.1449 / 0.0456 |
| 16 | 32 | 2880 | 2578 | 302 / 2880 | 0 / 0 | 4088 / 11520 | 435 | 0.1029 / 0.0302 | 0.1456 / 0.0567 |
| 16 | inf | 2880 | 2578 | 302 / 2880 | 0 / 0 | 4088 / 11520 | 435 | 0.0980 / 0.0266 | 0.1275 / 0.0372 |
| 32 | 4 | 1705 | 1551 | 105 / 864 | 9269 / 11067 | 2125 / 3456 | 854 | 0.1517 / 0.0276 | 0.2458 / 0.0403 |
| 32 | 8 | 3371 | 3016 | 639 / 1728 | 5058 / 9386 | 5927 / 6912 | 854 | 0.1827 / 0.0323 | 0.2869 / 0.0440 |
| 32 | 12 | 4822 | 4323 | 962 / 2592 | 1387 / 7701 | 8670 / 10368 | 854 | 0.2102 / 0.0363 | 0.2931 / 0.0676 |
| 32 | 16 | 5698 | 5098 | 598 / 3456 | 215 / 5764 | 8090 / 13824 | 857 | 0.1857 / 0.0412 | 0.2369 / 0.0650 |
| 32 | 24 | 5745 | 5129 | 616 / 4968 | 55 / 2353 | 8209 / 19872 | 857 | 0.1928 / 0.0479 | 0.2405 / 0.0593 |
| 32 | 32 | 5756 | 5134 | 622 / 5473 | 17 / 986 | 8244 / 21892 | 857 | 0.1821 / 0.0510 | 0.2412 / 0.0661 |
| 32 | inf | 5760 | 5137 | 623 / 5760 | 0 / 0 | 8252 / 23040 | 857 | 0.1958 / 0.0508 | 0.2504 / 0.0617 |
| 64 | 4 | 1827 | 1652 | 104 / 864 | 21641 / 23656 | 2243 / 3456 | 1725 | 0.2677 / 0.0462 | 0.3882 / 0.0901 |
| 64 | 8 | 3824 | 3415 | 553 / 1728 | 17121 / 21697 | 6036 / 6912 | 1735 | 0.2608 / 0.0488 | 0.3639 / 0.0672 |
| 64 | 12 | 5479 | 4883 | 947 / 2592 | 13126 / 20382 | 9267 / 10368 | 1745 | 0.2482 / 0.0468 | 0.3287 / 0.0719 |
| 64 | 16 | 6899 | 6140 | 1415 / 3456 | 9436 / 18659 | 12559 / 13824 | 1745 | 0.2536 / 0.0461 | 0.3616 / 0.0631 |
| 64 | 24 | 9709 | 8643 | 1976 / 5184 | 2632 / 14929 | 17613 / 20736 | 1745 | 0.2742 / 0.0501 | 0.3791 / 0.0608 |
| 64 | 32 | 11403 | 10155 | 1238 / 6912 | 389 / 11275 | 16355 / 27648 | 1745 | 0.2507 / 0.0556 | 0.3384 / 0.0575 |
| 64 | inf | 11520 | 10232 | 1288 / 11520 | 0 / 0 | 16672 / 46080 | 1745 | 0.2448 / 0.0718 | 0.3016 / 0.1012 |

Totals below count every budget replay. The JSON separates each grid cell.

| Arm | U | C | G | Checks | Renewals | Rebuilds | Fallbacks | Flips | Ops | CPU s | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F_00_inc_dep | 9330.193 | 0.000 | 9330.193 | 0 | 0 | 0 | 311710 | 0 | 0 | 0.5036 | 0.8235 |
| F_scan_dep | 18045.510 | 4020.480 | 14025.030 | 0 | 0 | 100512 | 288442 | 0 | 711072 | 0.8602 | 1.2331 |
| F_01_inc_coarse | 65350.144 | 2938.560 | 62411.584 | 0 | 0 | 73464 | 157183 | 0 | 293856 | 0.8219 | 1.1659 |
| F_01_inc_stale_ignore | 116990.516 | 434.760 | 116555.756 | 0 | 0 | 10869 | 11490 | 21220 | 43476 | 0.6921 | 1.0388 |
| H_10_dep | 9330.193 | 0.000 | 9330.193 | 0 | 0 | 0 | 311710 | 0 | 0 | 0.4740 | 0.7155 |
| G_11_no_margin_renewal | 51858.135 | 2937.120 | 48921.015 | 0 | 0 | 73428 | 154779 | 0 | 293712 | 5.9732 | 8.3543 |
| G_11_margin_cert | 92461.414 | 542.480 | 91918.934 | 102233 | 91326 | 13562 | 83695 | 0 | 156481 | 3.7852 | 5.2597 |

Across these replays the full arm used 53.3% of the coarse arm’s charged verification operations and 4.61 times its measured CPU time. The economic results depend on the specified price of reconstruction.

## Family C traffic

The exact one-step witness gives passive 11/18 and revealed 13/18. Actions [3, 2, 1] after the queue and zero-reference reads yield gross information value 1/9 and net 23/450.

The H=3 subset covers 90 equally weighted trajectories. Three initial queue splits cross two demand traces, normal flow or either orientation of a capacity limit or spillback, and detector gain increments −¼, 0 or +¼ from 1. Both policies optimize summed discharge divided by six using public feedback. The active policy may buy one noiseless q0 reading per step for 0.03. All 540 simulated transitions conserve vehicles.

| Policy | Mean U | Mean C | Mean G | Reads by step |
|---|---|---|---|---|
| passive | 1.283333 | 0.000000 | 1.283333 | [0, 0, 0] |
| active | 1.377778 | 0.042000 | 1.335778 | [90, 30, 6] |

Mean net gain per episode is 0.052444.


## Protocol

Each missing matching selects three targets. The first half of T consists of shuffled passes over the other six cells and the second half visits only the targets. The schedule is known. Calibration can reach the six training cells before the cut and all nine thereafter. Each origin uses independent SHA-256 addresses for physical resets, process shocks, channels and reference pairs. Signed gain magnitudes are uniform on [0.8, 1.6] and installation effects on [−0.18, 0.18], rounded to four places. Actions can change trajectories. Buying extra reads cannot change exogenous draws.

Storage and queue utility is the realized sum of three rewards. Exact finite-state tables enumerate all shocks. Only the first decision uses paid information. Subsequent actions use pooled public totals and rewards. Traffic samples the three equiprobable demand, capacity and spillback states with identical public N and D. The external dual-channel detector measures q0/6 and its complement. Traffic utility is next discharge divided by six, with zero arrivals in this one-step witness.

After one baseline episode, the stated fault probability is split equally between a persistent instrument sign change and a one-episode actuator reversal. Epoch stamps and actuator schemas announce these changes before action. Detection lag and prior exposure therefore equal zero by design. This measures version handling and return to original or repaired assets, without testing hidden change-point detection.

C charges 0.06 per newly compiled public control policy and the listed tariff per scalar receipt. Policies are reusable across instruments with a matching action schema except in bundle arms. Each round allows one calibration and at most two channel reads. The local nonlinear protocol adds a third calibration scalar. The restricted allowance is 9 + ceil(√T) verification operations per round. One operation checks a binding certificate, a calibration record or an affected obligation. Scans include partially completed passes. An incomplete pass discards unverified results and allows a fresh local pair or passive action. The same synthesis price applies if a policy cannot be verified.

The planner prices Gaussian slope uncertainty with the better of two binned policies using channel zero or a channel difference. The lookup rounds gain magnitude to 0.001 and variance to 1e−8. Unknown gains use the prior mean magnitude 1.2 for planning. The reader uses the fitted posterior and continuous conditional VOI for the actual second-read decision. The adaptive reader and actual environment determine scored returns.

For each additive crossed plan, GLS gives a joint Gaussian over cell slopes. Independent component offsets of variance 1 give a proper prior for disconnected contrasts. Deployment requires a verified path. The planner screens the top two edges by Laplacian variance reduction, retaining the scheduled local edge and abstention at each stage. The optimized local arm uses the same timing with only the scheduled local edge and abstention. Flagged cycles use local evidence.

The continuation task chooses a positive or negative decoder or abstains. Correct polarity earns the nominal binned benefit at gain 1.2, reversed polarity loses the reversed-control regret plus two read fees, and abstention pays zero. Normal sign probabilities give exact payoff moments for this planning model. The current-round increment uses the protocol benefit at updated variance. Future visits are weighted by survival to the next calibration break. Two-stage Bayesian rollout uses seven-point Gauss–Hermite integration per predictive reading. The second offer is chosen after observing the first. Waiting retains the same second-stage menu. This is a two-stage forecast, with an approximate decoder model for later tasks.

Matrix counts track actual GLS rebuilds. Each arm starts with the same static control tables and an empty protocol cache. Worker timings include simulated control and concurrent scheduling overhead. Their sum can exceed elapsed time.

## Primary factorial with generous verification

G_11 completed the full observed cycle before handoff in 7 of 108 streams and purchased 187 off-cell pairs. Other fits may be trees or disconnected. The design balances visits, while actual calibration sample sizes depend on ENVOI and revocations.

The schedule contained 359 gain changes and 361 actuator reversals. G_11 returned to 537 unchanged cells after intervening faults, visited a changed instrument 321 times after a new reference purchase and resumed the original actuator schema 275 times after reversals.

### 108 streams and 3024 opportunities

| Arm | Total U | Total C | Total G | Mean U/T | Mean C/T | Mean G/T |
|---|---|---|---|---|---|---|
| F_00_bundle | 2069.066667 | 72.900000 | 1996.166667 | 0.683880 | 0.030428 | 0.653452 |
| F_01_bundle | 2586.233333 | 298.890000 | 2287.343333 | 0.856420 | 0.106649 | 0.749771 |
| F_00_scan | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| F_01_scan | 2579.650000 | 244.170000 | 2335.480000 | 0.853736 | 0.084178 | 0.769558 |
| F_01_scan_laplacian | 2585.550000 | 253.650000 | 2331.900000 | 0.858292 | 0.089525 | 0.768766 |
| F_01_key | 2585.550000 | 253.650000 | 2331.900000 | 0.858292 | 0.089525 | 0.768766 |
| F_01_suff | 2585.550000 | 253.650000 | 2331.900000 | 0.858292 | 0.089525 | 0.768766 |
| F_00_inc | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| F_01_inc_local | 2590.400000 | 257.250000 | 2333.150000 | 0.859938 | 0.091117 | 0.768821 |
| F_01_inc_laplacian | 2585.550000 | 253.650000 | 2331.900000 | 0.858292 | 0.089525 | 0.768766 |
| H_10 | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| G_11 | 2585.550000 | 253.650000 | 2331.900000 | 0.858292 | 0.089525 | 0.768766 |

### Paired effects

Each contrast subtracts the named arm from G_11. Both interactions use the corresponding Laplacian arm and its passive control. The mean and both 95% intervals weight streams equally after dividing by T. The percentile bootstrap uses 4,096 shared stream resamples with seed 5059137. Wins and one-sided tests favor lower C and higher U, G and interaction. The exact sign test drops ties within 1e−12 of zero in stream totals (p = 1 for all ties). Constant samples have undefined t-test p-values. All p-values are unadjusted.

| Comparator | Effect | Total | Mean | t CI | Bootstrap CI | W/T/L | t p (two) | t p (one) | Sign p (two) | Sign p (one) |
|---|---|---|---|---|---|---|---|---|---|---|
| F_01_inc_laplacian | U | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_inc_laplacian | C | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_inc_laplacian | G | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_inc_local | U | -4.850000 | -0.001646 | [-0.003855, 0.000563] | [-0.003871, 0.000529] | 16/59/33 | 0.14256 | 0.92872 | 0.021294 | 0.9953 |
| F_01_inc_local | C | -3.600000 | -0.001591 | [-0.002372, -0.000811] | [-0.002373, -0.000828] | 45/51/12 | 9.9597e-05 | 4.9798e-05 | 1.3127e-05 | 6.5637e-06 |
| F_01_inc_local | G | -1.250000 | -0.000055 | [-0.002218, 0.002108] | [-0.002120, 0.002117] | 25/44/39 | 0.96014 | 0.51993 | 0.10342 | 0.97003 |
| F_01_suff | U | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_suff | C | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_suff | G | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_key | U | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_key | C | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_key | G | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_scan_laplacian | U | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_scan_laplacian | C | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_scan_laplacian | G | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_scan | U | 5.900000 | 0.004556 | [0.002042, 0.007070] | [0.002061, 0.007011] | 44/39/25 | 0.00049688 | 0.00024844 | 0.029493 | 0.014747 |
| F_01_scan | C | 9.480000 | 0.005347 | [0.003959, 0.006736] | [0.004028, 0.006699] | 25/18/65 | 9.9951e-12 | 1 | 2.9665e-05 | 0.99999 |
| F_01_scan | G | -3.580000 | -0.000792 | [-0.002872, 0.001289] | [-0.002870, 0.001144] | 42/14/52 | 0.45245 | 0.77378 | 0.35333 | 0.87178 |
| F_01_bundle | U | -0.683333 | 0.001871 | [-0.000894, 0.004636] | [-0.000897, 0.004571] | 38/38/32 | 0.18263 | 0.091313 | 0.55041 | 0.27521 |
| F_01_bundle | C | -45.240000 | -0.017124 | [-0.018692, -0.015556] | [-0.018721, -0.015590] | 106/0/2 | 6.8499e-41 | 3.4249e-41 | 3.6281e-29 | 1.8141e-29 |
| F_01_bundle | G | 44.556667 | 0.018995 | [0.015790, 0.022200] | [0.015699, 0.022126] | 95/0/13 | 5.687e-21 | 2.8435e-21 | 1.4649e-16 | 7.3246e-17 |
| Interaction | I_HV_inc | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| Interaction | I_HV_scan | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |

### Work and decisions

Wall times are summed worker milliseconds and vary between runs. Lag is the sum of delays over detected faults.

| Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Fail closed |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 3024 | 0 | 0 | 0 | 3024 | 466.19 | 0 |
| F_01_bundle | 6864 | 0 | 0 | 0 | 6864 | 5800.34 | 0 |
| F_00_scan | 52920 | 0 | 3024 | 52920 | 52920 | 730.67 | 0 |
| F_01_scan | 78414 | 4415 | 6956 | 52920 | 52920 | 7481.64 | 0 |
| F_01_scan_laplacian | 80071 | 4514 | 7011 | 52920 | 52920 | 10362.86 | 0 |
| F_01_key | 30175 | 4514 | 3987 | 0 | 3024 | 10011.15 | 0 |
| F_01_suff | 19708 | 4514 | 0 | 0 | 3024 | 10295.55 | 0 |
| F_00_inc | 3024 | 0 | 0 | 0 | 3024 | 492.77 | 0 |
| F_01_inc_local | 4486 | 1920 | 0 | 0 | 3522 | 8332.48 | 0 |
| F_01_inc_laplacian | 4488 | 1923 | 0 | 0 | 3525 | 9323.69 | 0 |
| H_10 | 3024 | 0 | 0 | 0 | 3024 | 485.38 | 0 |
| G_11 | 4488 | 1923 | 0 | 0 | 3525 | 9618.90 | 0 |

| Arm | Reads | Calibration only | Early stops | Faults detected | Lag | Affected before detection | Abstain |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_bundle | 7533 | 2 | 137 | 720 | 0 | 0 | 293 |
| F_00_scan | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_scan | 7129 | 2 | 133 | 720 | 0 | 0 | 299 |
| F_01_scan_laplacian | 7445 | 58 | 139 | 720 | 0 | 0 | 137 |
| F_01_key | 7445 | 58 | 139 | 720 | 0 | 0 | 137 |
| F_01_suff | 7445 | 58 | 139 | 720 | 0 | 0 | 137 |
| F_00_inc | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_inc_local | 7565 | 6 | 143 | 720 | 0 | 0 | 128 |
| F_01_inc_laplacian | 7445 | 58 | 139 | 720 | 0 | 0 | 137 |
| H_10 | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| G_11 | 7445 | 58 | 139 | 720 | 0 | 0 | 137 |

First visits count target cells. Prefix holdout requires no prefix pair. Pre-calibration counts any earlier target purchase, including stale ones. These flags can overlap. A target pair on the visit itself counts as local even if one was bought earlier. Genuine transfer requires a measured action without any target pair through that decision. Abstaining on an uncalibrated target earns no transfer credit.

| Arm | Held out at prefix | Pre-calibrated | First-visit local | Zero-target-reference transfer | Two-stage plans | Off-cell pairs |
|---|---|---|---|---|---|---|
| F_01_bundle | 324 | 0 | 302 | 0 | 0 | 0 |
| F_01_scan | 324 | 0 | 106 | 195 | 0 | 0 |
| F_01_scan_laplacian | 324 | 3 | 56 | 251 | 2798 | 187 |
| F_01_key | 324 | 3 | 56 | 251 | 2798 | 187 |
| F_01_suff | 324 | 3 | 56 | 251 | 2798 | 187 |
| F_01_inc_local | 324 | 0 | 70 | 243 | 2752 | 0 |
| F_01_inc_laplacian | 324 | 3 | 56 | 251 | 2798 | 187 |
| G_11 | 324 | 3 | 56 | 251 | 2798 | 187 |

### Work by horizon

Savings compare G_11 with F_01_scan_laplacian at the same horizon.

| T | Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Ops saved | Rebuilds saved |
|---|---|---|---|---|---|---|---|---|---|
| 12 | F_01_scan_laplacian | 5191 | 749 | 1089 | 2376 | 2376 | 1528.33 | — | — |
| 12 | F_01_inc_laplacian | 724 | 399 | 0 | 0 | 499 | 1507.13 | — | — |
| 12 | G_11 | 724 | 399 | 0 | 0 | 499 | 1484.48 | 86.05% | 46.73% |
| 24 | F_01_scan_laplacian | 16561 | 1294 | 2020 | 9936 | 9936 | 2892.94 | — | — |
| 24 | F_01_inc_laplacian | 1291 | 554 | 0 | 0 | 999 | 2766.29 | — | — |
| 24 | G_11 | 1291 | 554 | 0 | 0 | 999 | 2853.28 | 92.20% | 57.19% |
| 48 | F_01_scan_laplacian | 58319 | 2471 | 3902 | 40608 | 40608 | 5941.59 | — | — |
| 48 | F_01_inc_laplacian | 2473 | 970 | 0 | 0 | 2027 | 5050.28 | — | — |
| 48 | G_11 | 2473 | 970 | 0 | 0 | 2027 | 5281.14 | 95.76% | 60.74% |

### Cumulative outcomes by stratum

Each arm column reports U / C / G. Each axis partitions the same opportunities.

| Axis | Level | Opportunities | F_00_bundle | F_01_bundle | F_00_scan | F_01_scan | F_01_scan_laplacian | F_01_key | F_01_suff | F_00_inc | F_01_inc_local | F_01_inc_laplacian | H_10 | G_11 | I_HV_inc | I_HV_scan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T | 12 | 432 | 293.0667 / 20.1000 / 272.9667 | 369.7667 / 54.5100 / 315.2567 | 293.0667 / 8.7000 / 284.3667 | 368.0667 / 40.2300 / 327.8367 | 373.0833 / 45.1200 / 327.9633 | 373.0833 / 45.1200 / 327.9633 | 373.0833 / 45.1200 / 327.9633 | 293.0667 / 8.7000 / 284.3667 | 374.4167 / 46.3200 / 328.0967 | 373.0833 / 45.1200 / 327.9633 | 293.0667 / 8.7000 / 284.3667 | 373.0833 / 45.1200 / 327.9633 | 0.0000 | 0.0000 |
| T | 24 | 864 | 596.9667 / 24.5400 / 572.4267 | 744.1500 / 90.4500 / 653.7000 | 596.9667 / 10.4400 / 586.5267 | 741.9167 / 71.5200 / 670.3967 | 744.5833 / 75.0900 / 669.4933 | 744.5833 / 75.0900 / 669.4933 | 744.5833 / 75.0900 / 669.4933 | 596.9667 / 10.4400 / 586.5267 | 744.2667 / 76.1400 / 668.1267 | 744.5833 / 75.0900 / 669.4933 | 596.9667 / 10.4400 / 586.5267 | 744.5833 / 75.0900 / 669.4933 | 0.0000 | 0.0000 |
| T | 48 | 1728 | 1179.0333 / 28.2600 / 1150.7733 | 1472.3167 / 153.9300 / 1318.3867 | 1179.0333 / 11.1600 / 1167.8733 | 1469.6667 / 132.4200 / 1337.2467 | 1467.8833 / 133.4400 / 1334.4433 | 1467.8833 / 133.4400 / 1334.4433 | 1467.8833 / 133.4400 / 1334.4433 | 1179.0333 / 11.1600 / 1167.8733 | 1471.7167 / 134.7900 / 1336.9267 | 1467.8833 / 133.4400 / 1334.4433 | 1179.0333 / 11.1600 / 1167.8733 | 1467.8833 / 133.4400 / 1334.4433 | 0.0000 | 0.0000 |
| sigma | 0.0 | 1008 | 678.4667 / 23.9400 / 654.5267 | 865.5500 / 104.1900 / 761.3600 | 678.4667 / 9.8400 / 668.6267 | 865.5500 / 85.6500 / 779.9000 | 864.4500 / 87.3600 / 777.0900 | 864.4500 / 87.3600 / 777.0900 | 864.4500 / 87.3600 / 777.0900 | 678.4667 / 9.8400 / 668.6267 | 867.7167 / 87.8100 / 779.9067 | 864.4500 / 87.3600 / 777.0900 | 678.4667 / 9.8400 / 668.6267 | 864.4500 / 87.3600 / 777.0900 | 0.0000 | 0.0000 |
| sigma | 0.06 | 1008 | 697.6667 / 24.6600 / 673.0067 | 880.9667 / 103.3800 / 777.5867 | 697.6667 / 10.3800 / 687.2867 | 880.0000 / 84.5700 / 795.4300 | 880.4000 / 86.4600 / 793.9400 | 880.4000 / 86.4600 / 793.9400 | 880.4000 / 86.4600 / 793.9400 | 697.6667 / 10.3800 / 687.2867 | 882.1833 / 87.4500 / 794.7333 | 880.4000 / 86.4600 / 793.9400 | 697.6667 / 10.3800 / 687.2867 | 880.4000 / 86.4600 / 793.9400 | 0.0000 | 0.0000 |
| sigma | 0.12 | 1008 | 692.9333 / 24.3000 / 668.6333 | 839.7167 / 91.3200 / 748.3967 | 692.9333 / 10.0800 / 682.8533 | 834.1000 / 73.9500 / 760.1500 | 840.7000 / 79.8300 / 760.8700 | 840.7000 / 79.8300 / 760.8700 | 840.7000 / 79.8300 / 760.8700 | 692.9333 / 10.0800 / 682.8533 | 840.5000 / 81.9900 / 758.5100 | 840.7000 / 79.8300 / 760.8700 | 692.9333 / 10.0800 / 682.8533 | 840.7000 / 79.8300 / 760.8700 | 0.0000 | 0.0000 |
| p_fault | 0.1 | 1512 | 1019.2167 / 32.5800 / 986.6367 | 1293.8000 / 144.5700 / 1149.2300 | 1019.2167 / 13.0200 / 1006.1967 | 1288.7333 / 116.8800 / 1171.8533 | 1288.1167 / 118.6200 / 1169.4967 | 1288.1167 / 118.6200 / 1169.4967 | 1288.1167 / 118.6200 / 1169.4967 | 1019.2167 / 13.0200 / 1006.1967 | 1291.9167 / 121.2600 / 1170.6567 | 1288.1167 / 118.6200 / 1169.4967 | 1019.2167 / 13.0200 / 1006.1967 | 1288.1167 / 118.6200 / 1169.4967 | 0.0000 | 0.0000 |
| p_fault | 0.4 | 1512 | 1049.8500 / 40.3200 / 1009.5300 | 1292.4333 / 154.3200 / 1138.1133 | 1049.8500 / 17.2800 / 1032.5700 | 1290.9167 / 127.2900 / 1163.6267 | 1297.4333 / 135.0300 / 1162.4033 | 1297.4333 / 135.0300 / 1162.4033 | 1297.4333 / 135.0300 / 1162.4033 | 1049.8500 / 17.2800 / 1032.5700 | 1298.4833 / 135.9900 / 1162.4933 | 1297.4333 / 135.0300 / 1162.4033 | 1049.8500 / 17.2800 / 1032.5700 | 1297.4333 / 135.0300 / 1162.4033 | 0.0000 | 0.0000 |
| family | Fam_A | 1008 | 881.4000 / 24.1800 / 857.2200 | 1108.2500 / 109.5600 / 998.6900 | 881.4000 / 10.2000 / 871.2000 | 1107.4500 / 91.0500 / 1016.4000 | 1107.4500 / 90.0600 / 1017.3900 | 1107.4500 / 90.0600 / 1017.3900 | 1107.4500 / 90.0600 / 1017.3900 | 881.4000 / 10.2000 / 871.2000 | 1106.6000 / 90.3300 / 1016.2700 | 1107.4500 / 90.0600 / 1017.3900 | 881.4000 / 10.2000 / 871.2000 | 1107.4500 / 90.0600 / 1017.3900 | 0.0000 | 0.0000 |
| family | Fam_B | 1008 | 577.5000 / 24.7200 / 552.7800 | 792.6500 / 110.2500 / 682.4000 | 577.5000 / 10.2000 / 567.3000 | 788.2000 / 91.4100 / 696.7900 | 787.6000 / 90.1200 / 697.4800 | 787.6000 / 90.1200 / 697.4800 | 787.6000 / 90.1200 / 697.4800 | 577.5000 / 10.2000 / 567.3000 | 787.8000 / 90.5700 / 697.2300 | 787.6000 / 90.1200 / 697.4800 | 577.5000 / 10.2000 / 567.3000 | 787.6000 / 90.1200 / 697.4800 | 0.0000 | 0.0000 |
| family | Fam_C | 1008 | 610.1667 / 24.0000 / 586.1667 | 685.3333 / 79.0800 / 606.2533 | 610.1667 / 9.9000 / 600.2667 | 684.0000 / 61.7100 / 622.2900 | 690.5000 / 73.4700 / 617.0300 | 690.5000 / 73.4700 / 617.0300 | 690.5000 / 73.4700 / 617.0300 | 610.1667 / 9.9000 / 600.2667 | 696.0000 / 76.3500 / 619.6500 | 690.5000 / 73.4700 / 617.0300 | 610.1667 / 9.9000 / 600.2667 | 690.5000 / 73.4700 / 617.0300 | 0.0000 | 0.0000 |

## Primary factorial with restricted verification

G_11 completed the full observed cycle before handoff in 7 of 108 streams and purchased 187 off-cell pairs. Other fits may be trees or disconnected. The design balances visits, while actual calibration sample sizes depend on ENVOI and revocations.

The schedule contained 359 gain changes and 361 actuator reversals. G_11 returned to 537 unchanged cells after intervening faults, visited a changed instrument 321 times after a new reference purchase and resumed the original actuator schema 275 times after reversals.

### 108 streams and 3024 opportunities

| Arm | Total U | Total C | Total G | Mean U/T | Mean C/T | Mean G/T |
|---|---|---|---|---|---|---|
| F_00_bundle | 2069.066667 | 72.900000 | 1996.166667 | 0.683880 | 0.030428 | 0.653452 |
| F_01_bundle | 2586.233333 | 298.890000 | 2287.343333 | 0.856420 | 0.106649 | 0.749771 |
| F_00_scan | 2069.066667 | 114.120000 | 1954.946667 | 0.683880 | 0.032593 | 0.651287 |
| F_01_scan | 2530.533333 | 356.160000 | 2174.373333 | 0.840394 | 0.111973 | 0.728420 |
| F_01_scan_laplacian | 2529.933333 | 363.420000 | 2166.513333 | 0.840763 | 0.116314 | 0.724450 |
| F_01_key | 2568.933333 | 252.360000 | 2316.573333 | 0.852045 | 0.088796 | 0.763248 |
| F_01_suff | 2585.550000 | 253.650000 | 2331.900000 | 0.858292 | 0.089525 | 0.768766 |
| F_00_inc | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| F_01_inc_local | 2590.400000 | 257.250000 | 2333.150000 | 0.859938 | 0.091117 | 0.768821 |
| F_01_inc_laplacian | 2585.550000 | 253.650000 | 2331.900000 | 0.858292 | 0.089525 | 0.768766 |
| H_10 | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| G_11 | 2585.550000 | 253.650000 | 2331.900000 | 0.858292 | 0.089525 | 0.768766 |

### Paired effects

Each contrast subtracts the named arm from G_11. Both interactions use the corresponding Laplacian arm and its passive control. The mean and both 95% intervals weight streams equally after dividing by T. The percentile bootstrap uses 4,096 shared stream resamples with seed 5059137. Wins and one-sided tests favor lower C and higher U, G and interaction. The exact sign test drops ties within 1e−12 of zero in stream totals (p = 1 for all ties). Constant samples have undefined t-test p-values. All p-values are unadjusted.

| Comparator | Effect | Total | Mean | t CI | Bootstrap CI | W/T/L | t p (two) | t p (one) | Sign p (two) | Sign p (one) |
|---|---|---|---|---|---|---|---|---|---|---|
| F_01_inc_laplacian | U | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_inc_laplacian | C | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_inc_laplacian | G | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_inc_local | U | -4.850000 | -0.001646 | [-0.003855, 0.000563] | [-0.003871, 0.000529] | 16/59/33 | 0.14256 | 0.92872 | 0.021294 | 0.9953 |
| F_01_inc_local | C | -3.600000 | -0.001591 | [-0.002372, -0.000811] | [-0.002373, -0.000828] | 45/51/12 | 9.9597e-05 | 4.9798e-05 | 1.3127e-05 | 6.5637e-06 |
| F_01_inc_local | G | -1.250000 | -0.000055 | [-0.002218, 0.002108] | [-0.002120, 0.002117] | 25/44/39 | 0.96014 | 0.51993 | 0.10342 | 0.97003 |
| F_01_suff | U | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_suff | C | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_suff | G | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_key | U | 16.616667 | 0.006247 | [0.003094, 0.009400] | [0.003383, 0.009565] | 26/81/1 | 0.00015213 | 7.6065e-05 | 4.1723e-07 | 2.0862e-07 |
| F_01_key | C | 1.290000 | 0.000729 | [0.000215, 0.001244] | [0.000231, 0.001238] | 7/73/28 | 0.0059041 | 0.99705 | 0.00050826 | 0.99994 |
| F_01_key | G | 15.326667 | 0.005518 | [0.002638, 0.008397] | [0.002913, 0.008489] | 30/73/5 | 0.00024159 | 0.0001208 | 2.2362e-05 | 1.1181e-05 |
| F_01_scan_laplacian | U | 55.616667 | 0.017528 | [0.013969, 0.021088] | [0.014021, 0.020993] | 88/15/5 | 1.7641e-16 | 8.8204e-17 | 1.1112e-20 | 5.5561e-21 |
| F_01_scan_laplacian | C | -109.770000 | -0.026788 | [-0.030568, -0.023009] | [-0.030542, -0.022998] | 95/8/5 | 4.8213e-26 | 2.4107e-26 | 1.2523e-22 | 6.2616e-23 |
| F_01_scan_laplacian | G | 165.386667 | 0.044316 | [0.039207, 0.049426] | [0.039106, 0.049540] | 104/2/2 | 1.4403e-32 | 7.2016e-33 | 1.3983e-28 | 6.9913e-29 |
| F_01_scan | U | 55.016667 | 0.017898 | [0.015024, 0.020772] | [0.015088, 0.020711] | 94/7/7 | 2.6271e-22 | 1.3136e-22 | 1.4634e-20 | 7.3168e-21 |
| F_01_scan | C | -102.510000 | -0.022448 | [-0.026949, -0.017947] | [-0.026946, -0.017936] | 73/7/28 | 9.1902e-17 | 4.5951e-17 | 8.6358e-06 | 4.3179e-06 |
| F_01_scan | G | 157.526667 | 0.040346 | [0.034889, 0.045802] | [0.034967, 0.045864] | 97/1/10 | 2.4206e-27 | 1.2103e-27 | 4.8166e-19 | 2.4083e-19 |
| F_01_bundle | U | -0.683333 | 0.001871 | [-0.000894, 0.004636] | [-0.000897, 0.004571] | 38/38/32 | 0.18263 | 0.091313 | 0.55041 | 0.27521 |
| F_01_bundle | C | -45.240000 | -0.017124 | [-0.018692, -0.015556] | [-0.018721, -0.015590] | 106/0/2 | 6.8499e-41 | 3.4249e-41 | 3.6281e-29 | 1.8141e-29 |
| F_01_bundle | G | 44.556667 | 0.018995 | [0.015790, 0.022200] | [0.015699, 0.022126] | 95/0/13 | 5.687e-21 | 2.8435e-21 | 1.4649e-16 | 7.3246e-17 |
| Interaction | I_HV_inc | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| Interaction | I_HV_scan | 81.566667 | 0.024617 | [0.021214, 0.028021] | [0.021313, 0.027981] | 103/2/3 | 1.1592e-26 | 5.7958e-27 | 4.8957e-27 | 2.4478e-27 |

### Work and decisions

Wall times are summed worker milliseconds and vary between runs. Lag is the sum of delays over detected faults.

| Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Fail closed |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 3024 | 0 | 0 | 0 | 3024 | 488.78 | 0 |
| F_01_bundle | 6864 | 0 | 0 | 0 | 6864 | 5753.88 | 0 |
| F_00_scan | 33444 | 0 | 3024 | 33444 | 33444 | 611.24 | 1440 |
| F_01_scan | 40155 | 1744 | 5180 | 33444 | 33444 | 5748.07 | 2044 |
| F_01_scan_laplacian | 40836 | 1762 | 5219 | 33444 | 33444 | 7035.18 | 2110 |
| F_01_key | 27758 | 4074 | 3955 | 0 | 3024 | 9713.60 | 354 |
| F_01_suff | 19708 | 4514 | 0 | 0 | 3024 | 10167.08 | 0 |
| F_00_inc | 3024 | 0 | 0 | 0 | 3024 | 468.28 | 0 |
| F_01_inc_local | 4486 | 1920 | 0 | 0 | 3522 | 8101.18 | 0 |
| F_01_inc_laplacian | 4488 | 1923 | 0 | 0 | 3525 | 9393.38 | 0 |
| H_10 | 3024 | 0 | 0 | 0 | 3024 | 510.58 | 0 |
| G_11 | 4488 | 1923 | 0 | 0 | 3525 | 9827.02 | 0 |

| Arm | Reads | Calibration only | Early stops | Faults detected | Lag | Affected before detection | Abstain |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_bundle | 7533 | 2 | 137 | 720 | 0 | 0 | 293 |
| F_00_scan | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_scan | 8068 | 2 | 98 | 720 | 0 | 0 | 819 |
| F_01_scan_laplacian | 8310 | 90 | 98 | 720 | 0 | 0 | 685 |
| F_01_key | 7402 | 123 | 138 | 720 | 0 | 0 | 141 |
| F_01_suff | 7445 | 58 | 139 | 720 | 0 | 0 | 137 |
| F_00_inc | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_inc_local | 7565 | 6 | 143 | 720 | 0 | 0 | 128 |
| F_01_inc_laplacian | 7445 | 58 | 139 | 720 | 0 | 0 | 137 |
| H_10 | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| G_11 | 7445 | 58 | 139 | 720 | 0 | 0 | 137 |

First visits count target cells. Prefix holdout requires no prefix pair. Pre-calibration counts any earlier target purchase, including stale ones. These flags can overlap. A target pair on the visit itself counts as local even if one was bought earlier. Genuine transfer requires a measured action without any target pair through that decision. Abstaining on an uncalibrated target earns no transfer credit.

| Arm | Held out at prefix | Pre-calibrated | First-visit local | Zero-target-reference transfer | Two-stage plans | Off-cell pairs |
|---|---|---|---|---|---|---|
| F_01_bundle | 324 | 0 | 302 | 0 | 0 | 0 |
| F_01_scan | 324 | 0 | 190 | 49 | 0 | 0 |
| F_01_scan_laplacian | 324 | 1 | 168 | 70 | 1000 | 128 |
| F_01_key | 324 | 3 | 56 | 241 | 2767 | 194 |
| F_01_suff | 324 | 3 | 56 | 251 | 2798 | 187 |
| F_01_inc_local | 324 | 0 | 70 | 243 | 2752 | 0 |
| F_01_inc_laplacian | 324 | 3 | 56 | 251 | 2798 | 187 |
| G_11 | 324 | 3 | 56 | 251 | 2798 | 187 |

### Work by horizon

Savings compare G_11 with F_01_scan_laplacian at the same horizon.

| T | Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Ops saved | Rebuilds saved |
|---|---|---|---|---|---|---|---|---|---|
| 12 | F_01_scan_laplacian | 4482 | 516 | 1059 | 2376 | 2376 | 1348.79 | — | — |
| 12 | F_01_inc_laplacian | 724 | 399 | 0 | 0 | 499 | 1482.04 | — | — |
| 12 | G_11 | 724 | 399 | 0 | 0 | 499 | 1514.86 | 83.85% | 22.67% |
| 24 | F_01_scan_laplacian | 10711 | 592 | 1604 | 8316 | 8316 | 2072.98 | — | — |
| 24 | F_01_inc_laplacian | 1291 | 554 | 0 | 0 | 999 | 2677.44 | — | — |
| 24 | G_11 | 1291 | 554 | 0 | 0 | 999 | 2992.73 | 87.95% | 6.42% |
| 48 | F_01_scan_laplacian | 25643 | 654 | 2556 | 22752 | 22752 | 3613.41 | — | — |
| 48 | F_01_inc_laplacian | 2473 | 970 | 0 | 0 | 2027 | 5233.90 | — | — |
| 48 | G_11 | 2473 | 970 | 0 | 0 | 2027 | 5319.43 | 90.36% | -48.32% |

### Cumulative outcomes by stratum

Each arm column reports U / C / G. Each axis partitions the same opportunities.

| Axis | Level | Opportunities | F_00_bundle | F_01_bundle | F_00_scan | F_01_scan | F_01_scan_laplacian | F_01_key | F_01_suff | F_00_inc | F_01_inc_local | F_01_inc_laplacian | H_10 | G_11 | I_HV_inc | I_HV_scan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T | 12 | 432 | 293.0667 / 20.1000 / 272.9667 | 369.7667 / 54.5100 / 315.2567 | 293.0667 / 8.7000 / 284.3667 | 366.0500 / 42.3300 / 323.7200 | 366.7167 / 46.3200 / 320.3967 | 369.6667 / 44.6400 / 325.0267 | 373.0833 / 45.1200 / 327.9633 | 293.0667 / 8.7000 / 284.3667 | 374.4167 / 46.3200 / 328.0967 | 373.0833 / 45.1200 / 327.9633 | 293.0667 / 8.7000 / 284.3667 | 373.0833 / 45.1200 / 327.9633 | 0.0000 | 7.5667 |
| T | 24 | 864 | 596.9667 / 24.5400 / 572.4267 | 744.1500 / 90.4500 / 653.7000 | 596.9667 / 28.7400 / 568.2267 | 727.9167 / 97.3200 / 630.5967 | 728.4333 / 100.5900 / 627.8433 | 739.0667 / 74.0400 / 665.0267 | 744.5833 / 75.0900 / 669.4933 | 596.9667 / 10.4400 / 586.5267 | 744.2667 / 76.1400 / 668.1267 | 744.5833 / 75.0900 / 669.4933 | 596.9667 / 10.4400 / 586.5267 | 744.5833 / 75.0900 / 669.4933 | 0.0000 | 23.3500 |
| T | 48 | 1728 | 1179.0333 / 28.2600 / 1150.7733 | 1472.3167 / 153.9300 / 1318.3867 | 1179.0333 / 76.6800 / 1102.3533 | 1436.5667 / 216.5100 / 1220.0567 | 1434.7833 / 216.5100 / 1218.2733 | 1460.2000 / 133.6800 / 1326.5200 | 1467.8833 / 133.4400 / 1334.4433 | 1179.0333 / 11.1600 / 1167.8733 | 1471.7167 / 134.7900 / 1336.9267 | 1467.8833 / 133.4400 / 1334.4433 | 1179.0333 / 11.1600 / 1167.8733 | 1467.8833 / 133.4400 / 1334.4433 | 0.0000 | 50.6500 |
| sigma | 0.0 | 1008 | 678.4667 / 23.9400 / 654.5267 | 865.5500 / 104.1900 / 761.3600 | 678.4667 / 37.7400 / 640.7267 | 844.7167 / 121.2000 / 723.5167 | 840.8833 / 121.6200 / 719.2633 | 853.0667 / 85.7100 / 767.3567 | 864.4500 / 87.3600 / 777.0900 | 678.4667 / 9.8400 / 668.6267 | 867.7167 / 87.8100 / 779.9067 | 864.4500 / 87.3600 / 777.0900 | 678.4667 / 9.8400 / 668.6267 | 864.4500 / 87.3600 / 777.0900 | 0.0000 | 29.9267 |
| sigma | 0.06 | 1008 | 697.6667 / 24.6600 / 673.0067 | 880.9667 / 103.3800 / 777.5867 | 697.6667 / 38.3400 / 659.3267 | 860.1167 / 120.9600 / 739.1567 | 858.9500 / 122.3100 / 736.6400 | 878.7167 / 87.1200 / 791.5967 | 880.4000 / 86.4600 / 793.9400 | 697.6667 / 10.3800 / 687.2867 | 882.1833 / 87.4500 / 794.7333 | 880.4000 / 86.4600 / 793.9400 | 697.6667 / 10.3800 / 687.2867 | 880.4000 / 86.4600 / 793.9400 | 0.0000 | 29.3400 |
| sigma | 0.12 | 1008 | 692.9333 / 24.3000 / 668.6333 | 839.7167 / 91.3200 / 748.3967 | 692.9333 / 38.0400 / 654.8933 | 825.7000 / 114.0000 / 711.7000 | 830.1000 / 119.4900 / 710.6100 | 837.1500 / 79.5300 / 757.6200 | 840.7000 / 79.8300 / 760.8700 | 692.9333 / 10.0800 / 682.8533 | 840.5000 / 81.9900 / 758.5100 | 840.7000 / 79.8300 / 760.8700 | 692.9333 / 10.0800 / 682.8533 | 840.7000 / 79.8300 / 760.8700 | 0.0000 | 22.3000 |
| p_fault | 0.1 | 1512 | 1019.2167 / 32.5800 / 986.6367 | 1293.8000 / 144.5700 / 1149.2300 | 1019.2167 / 55.0200 / 964.1967 | 1261.1833 / 176.2800 / 1084.9033 | 1259.4667 / 178.5000 / 1080.9667 | 1285.9333 / 117.9000 / 1168.0333 | 1288.1167 / 118.6200 / 1169.4967 | 1019.2167 / 13.0200 / 1006.1967 | 1291.9167 / 121.2600 / 1170.6567 | 1288.1167 / 118.6200 / 1169.4967 | 1019.2167 / 13.0200 / 1006.1967 | 1288.1167 / 118.6200 / 1169.4967 | 0.0000 | 46.5300 |
| p_fault | 0.4 | 1512 | 1049.8500 / 40.3200 / 1009.5300 | 1292.4333 / 154.3200 / 1138.1133 | 1049.8500 / 59.1000 / 990.7500 | 1269.3500 / 179.8800 / 1089.4700 | 1270.4667 / 184.9200 / 1085.5467 | 1283.0000 / 134.4600 / 1148.5400 | 1297.4333 / 135.0300 / 1162.4033 | 1049.8500 / 17.2800 / 1032.5700 | 1298.4833 / 135.9900 / 1162.4933 | 1297.4333 / 135.0300 / 1162.4033 | 1049.8500 / 17.2800 / 1032.5700 | 1297.4333 / 135.0300 / 1162.4033 | 0.0000 | 35.0367 |
| family | Fam_A | 1008 | 881.4000 / 24.1800 / 857.2200 | 1108.2500 / 109.5600 / 998.6900 | 881.4000 / 38.1000 / 843.3000 | 1107.3000 / 150.2700 / 957.0300 | 1105.0500 / 149.5500 / 955.5000 | 1103.4000 / 90.3000 / 1013.1000 | 1107.4500 / 90.0600 / 1017.3900 | 881.4000 / 10.2000 / 871.2000 | 1106.6000 / 90.3300 / 1016.2700 | 1107.4500 / 90.0600 / 1017.3900 | 881.4000 / 10.2000 / 871.2000 | 1107.4500 / 90.0600 / 1017.3900 | 0.0000 | 33.9900 |
| family | Fam_B | 1008 | 577.5000 / 24.7200 / 552.7800 | 792.6500 / 110.2500 / 682.4000 | 577.5000 / 38.1600 / 539.3400 | 790.9000 / 150.4800 / 640.4200 | 788.0500 / 148.9800 / 639.0700 | 777.2000 / 89.5800 / 687.6200 | 787.6000 / 90.1200 / 697.4800 | 577.5000 / 10.2000 / 567.3000 | 787.8000 / 90.5700 / 697.2300 | 787.6000 / 90.1200 / 697.4800 | 577.5000 / 10.2000 / 567.3000 | 787.6000 / 90.1200 / 697.4800 | 0.0000 | 30.4500 |
| family | Fam_C | 1008 | 610.1667 / 24.0000 / 586.1667 | 685.3333 / 79.0800 / 606.2533 | 610.1667 / 37.8600 / 572.3067 | 632.3333 / 55.4100 / 576.9233 | 636.8333 / 64.8900 / 571.9433 | 688.3333 / 72.4800 / 615.8533 | 690.5000 / 73.4700 / 617.0300 | 610.1667 / 9.9000 / 600.2667 | 696.0000 / 76.3500 / 619.6500 | 690.5000 / 73.4700 / 617.0300 | 610.1667 / 9.9000 / 600.2667 | 690.5000 / 73.4700 / 617.0300 | 0.0000 | 17.1267 |

## Sensitivity slices

Each level reruns the policy on the same 36 streams at σ = 0.12, crossing all six matchings, three horizons and two fault probabilities under generous verification. Identical baseline cells are shared across slices. Tables show cumulative values. Abstention means no purchase. The JSON includes work and economic totals for every arm.

| Axis | Level | G_11 U | C | G | Reads | Abstentions | Calibration only | Early stops | Guard flags | Direct pools | Quarantined cells | Depth-2 | Unresolved Inst_C | Exhausted Inst_C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tariff | 0.015 | 851.516667 | 49.470000 | 802.046667 | 2626 | 5 | 16 | 20 | 0 | 0 | 171 | 0 | 0 | 0 |
| tariff | 0.03 | 840.700000 | 79.830000 | 760.870000 | 2325 | 103 | 28 | 35 | 0 | 0 | 155 | 0 | 0 | 0 |
| tariff | 0.06 | 776.883333 | 76.200000 | 700.683333 | 1102 | 561 | 9 | 20 | 0 | 0 | 56 | 0 | 0 | 0 |
| misspec | exact | 840.700000 | 79.830000 | 760.870000 | 2325 | 103 | 28 | 35 | 0 | 0 | 155 | 0 | 0 | 0 |
| misspec | moderate | 839.150000 | 79.650000 | 759.500000 | 2319 | 108 | 28 | 33 | 0 | 0 | 156 | 0 | 0 | 0 |
| misspec | severe | 808.183333 | 78.240000 | 729.943333 | 2272 | 129 | 40 | 54 | 181 | 0 | 165 | 0 | 0 | 0 |
| sensor | Inst_A | 850.283333 | 76.650000 | 773.633333 | 2219 | 84 | 2 | 33 | 0 | 926 | 106 | 0 | 0 | 0 |
| sensor | Inst_B | 840.700000 | 79.830000 | 760.870000 | 2325 | 103 | 28 | 35 | 0 | 0 | 155 | 0 | 0 | 0 |
| sensor | Inst_C | 802.066667 | 77.490000 | 724.576667 | 2251 | 296 | 127 | 23 | 0 | 0 | 134 | 368 | 127 | 0 |

Inst_A pools direct instrument references. Inst_C adds an abrupt change at handoff and a symmetric piecewise-linear response. Two endpoint references leave the interior shape ambiguous. A reserved child buys a quarter-level reference and the joint gain and shape posterior must resolve the shape at ≤10% Bayes error. An unresolved or exhausted investigation retains its charges and takes the passive action without admitting a decoder. Depth counts refer to actual child probes.

### Theorem B and negative transfer

One observed edge has a slope perturbation of twice the listed absolute target bias. The online guard count above includes flagged posterior queries and local overrides, excluding stale-version denials. An unseen-only defect cannot be detected before a local check. An incomplete cycle also limits protection.

The separate balanced audit uses fresh, metered unit-span references in the initial epoch. Each stream buys n = 3 independent pairs per observed edge and m = 1 per target. None enter online decisions. At τ² = 2σ² = 0.0288, crossed variance is 3τ²/(2n) = 0.0144 and the MSE tie occurs at absolute bias 0.12. The analytic ratio divides crossed MSE by local MSE. Empirical errors average all three targets. The guarded estimate uses the paid local reference when the cycle test rejects at α = 0.01.

| Regime | Bias | Analytic ratio | Rejected / 36 | Crossed MSE | Local MSE | Guarded MSE | Reads | C |
|---|---|---|---|---|---|---|---|---|
| exact | 0.00 | 0.50 | 0 | 0.014087 | 0.027162 | 0.014087 | 1512 | 45.36 |
| moderate | 0.12 | 1.00 | 5 | 0.025708 | 0.027162 | 0.025249 | 1512 | 45.36 |
| severe | 0.72 | 18.50 | 36 | 0.515816 | 0.027162 | 0.027162 | 1512 | 45.36 |

## Frozen-prefix interventions

Each of the 36 restricted streams forks after its training half. Selection uses a reachable held-out contrast where possible and the observed source with greatest predicted variance reduction. The binding cut blocks one decoder-policy pair until local repair. The evidence cut removes one source block. The calibration cut removes the target instrument’s frozen calibration blocks. The policy cut permits recompilation. The legacy dependency cut removes indexes and falls back to a raw scan. The incremental cut removes graph dependencies but retains the policy dictionary, versioned table and incremental GLS of F_01_inc_laplacian.

Δ subtracts the intervened suffix from the factual suffix. Changes count first actions and acquisition protocols separately. Variance and reads subtract factual from intervened. Variance is the sum of decision-time posterior variances, using the planner prior of 2 when no safe estimate exists. Negative extra reads can reflect abstention. All totals preserve the same verification cap and the original prefix payments.

| Cut | ΔU_tr | ΔC_tr | ΔG_tr | Actions changed | Protocols changed | Variance increase | Extra reads | Fallbacks |
|---|---|---|---|---|---|---|---|---|
| binding_deletion | -2.233333 | -0.810000 | -1.423333 | 25 | 62 | 33.777600 | 27 | 0 |
| evidence_deletion | -3.266667 | -2.340000 | -0.926667 | 46 | 84 | 11.305600 | 78 | 0 |
| dependency_deletion | 7.200000 | -31.980000 | 39.180000 | 94 | 396 | 236.979200 | 292 | 474 |
| dependency_deletion_inc | 0.000000 | 0.000000 | 0.000000 | 0 | 0 | 0.000000 | 0 | 0 |
| calibration_deletion | -6.016667 | -3.060000 | -2.956667 | 54 | 111 | 18.208000 | 102 | 0 |
| policy_deletion | 0.000000 | -2.040000 | 2.040000 | 0 | 0 | 0.000000 | 0 | 0 |

## Exploratory quarter-span factorial with generous verification

### 108 streams and 3024 opportunities

| Arm | Total U | Total C | Total G | Mean U/T | Mean C/T | Mean G/T |
|---|---|---|---|---|---|---|
| F_00_bundle | 2069.066667 | 72.900000 | 1996.166667 | 0.683880 | 0.030428 | 0.653452 |
| F_01_bundle | 2541.700000 | 282.360000 | 2259.340000 | 0.841168 | 0.101215 | 0.739953 |
| F_00_scan | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| F_01_scan | 2553.250000 | 231.750000 | 2321.500000 | 0.845001 | 0.080035 | 0.764966 |
| F_01_scan_laplacian | 2581.233333 | 252.330000 | 2328.903333 | 0.857369 | 0.089248 | 0.768121 |
| F_01_key | 2581.233333 | 252.330000 | 2328.903333 | 0.857369 | 0.089248 | 0.768121 |
| F_01_suff | 2581.233333 | 252.330000 | 2328.903333 | 0.857369 | 0.089248 | 0.768121 |
| F_00_inc | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| F_01_inc_local | 2570.400000 | 249.150000 | 2321.250000 | 0.854450 | 0.089103 | 0.765347 |
| F_01_inc_laplacian | 2581.233333 | 252.330000 | 2328.903333 | 0.857369 | 0.089248 | 0.768121 |
| H_10 | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| G_11 | 2581.233333 | 252.330000 | 2328.903333 | 0.857369 | 0.089248 | 0.768121 |

### Paired effects

Each contrast subtracts the named arm from G_11. Both interactions use the corresponding Laplacian arm and its passive control. The mean and both 95% intervals weight streams equally after dividing by T. The percentile bootstrap uses 4,096 shared stream resamples with seed 5059137. Wins and one-sided tests favor lower C and higher U, G and interaction. The exact sign test drops ties within 1e−12 of zero in stream totals (p = 1 for all ties). Constant samples have undefined t-test p-values. All p-values are unadjusted.

| Comparator | Effect | Total | Mean | t CI | Bootstrap CI | W/T/L | t p (two) | t p (one) | Sign p (two) | Sign p (one) |
|---|---|---|---|---|---|---|---|---|---|---|
| F_01_inc_laplacian | U | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_inc_laplacian | C | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_inc_laplacian | G | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_inc_local | U | 10.833333 | 0.002919 | [-0.000258, 0.006096] | [-0.000180, 0.006077] | 31/50/27 | 0.071308 | 0.035654 | 0.694 | 0.347 |
| F_01_inc_local | C | 3.180000 | 0.000145 | [-0.001031, 0.001321] | [-0.000987, 0.001265] | 40/40/28 | 0.80781 | 0.59609 | 0.18181 | 0.090905 |
| F_01_inc_local | G | 7.653333 | 0.002775 | [-0.000095, 0.005644] | [-0.000001, 0.005687] | 34/34/40 | 0.057914 | 0.028957 | 0.56138 | 0.79201 |
| F_01_suff | U | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_suff | C | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_suff | G | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_key | U | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_key | C | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_key | G | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_scan_laplacian | U | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_scan_laplacian | C | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_scan_laplacian | G | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_scan | U | 27.983333 | 0.012368 | [0.008655, 0.016082] | [0.008755, 0.016082] | 61/29/18 | 1.6073e-09 | 8.0367e-10 | 1.2697e-06 | 6.3485e-07 |
| F_01_scan | C | 20.580000 | 0.009213 | [0.007353, 0.011073] | [0.007419, 0.011057] | 17/15/76 | 1.297e-16 | 1 | 4.4463e-10 | 1 |
| F_01_scan | G | 7.403333 | 0.003155 | [0.000425, 0.005885] | [0.000529, 0.005866] | 56/11/41 | 0.023924 | 0.011962 | 0.15482 | 0.077408 |
| F_01_bundle | U | 39.533333 | 0.016200 | [0.011361, 0.021040] | [0.011561, 0.021111] | 66/21/21 | 1.3638e-09 | 6.8189e-10 | 1.4101e-06 | 7.0504e-07 |
| F_01_bundle | C | -30.030000 | -0.011968 | [-0.014127, -0.009808] | [-0.014078, -0.009769] | 89/2/17 | 2.9907e-19 | 1.4954e-19 | 5.9121e-13 | 2.956e-13 |
| F_01_bundle | G | 69.563333 | 0.028168 | [0.023572, 0.032764] | [0.023637, 0.032883] | 100/0/8 | 7.1922e-22 | 3.5961e-22 | 2.3539e-21 | 1.1769e-21 |
| Interaction | I_HV_inc | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| Interaction | I_HV_scan | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |

### Work and decisions

Wall times are summed worker milliseconds and vary between runs. Lag is the sum of delays over detected faults.

| Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Fail closed |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 3024 | 0 | 0 | 0 | 3024 | 706.53 | 0 |
| F_01_bundle | 6666 | 0 | 0 | 0 | 6666 | 7681.10 | 0 |
| F_00_scan | 52920 | 0 | 3024 | 52920 | 52920 | 1082.97 | 0 |
| F_01_scan | 77523 | 4311 | 6916 | 52920 | 52920 | 10360.42 | 0 |
| F_01_scan_laplacian | 80407 | 4430 | 7028 | 52920 | 52920 | 16315.63 | 0 |
| F_01_key | 30511 | 4430 | 4004 | 0 | 3024 | 15857.47 | 0 |
| F_01_suff | 18878 | 4430 | 0 | 0 | 3024 | 15812.36 | 0 |
| F_00_inc | 3024 | 0 | 0 | 0 | 3024 | 713.84 | 0 |
| F_01_inc_local | 4469 | 1856 | 0 | 0 | 3519 | 11726.93 | 0 |
| F_01_inc_laplacian | 4506 | 1837 | 0 | 0 | 3526 | 15197.02 | 0 |
| H_10 | 3024 | 0 | 0 | 0 | 3024 | 778.89 | 0 |
| G_11 | 4506 | 1837 | 0 | 0 | 3526 | 15680.00 | 0 |

| Arm | Reads | Calibration only | Early stops | Faults detected | Lag | Affected before detection | Abstain |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_bundle | 6982 | 25 | 108 | 720 | 0 | 0 | 532 |
| F_00_scan | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_scan | 6715 | 14 | 115 | 720 | 0 | 0 | 463 |
| F_01_scan_laplacian | 7401 | 67 | 137 | 720 | 0 | 0 | 168 |
| F_01_key | 7401 | 67 | 137 | 720 | 0 | 0 | 168 |
| F_01_suff | 7401 | 67 | 137 | 720 | 0 | 0 | 168 |
| F_00_inc | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_inc_local | 7295 | 26 | 131 | 720 | 0 | 0 | 235 |
| F_01_inc_laplacian | 7401 | 67 | 137 | 720 | 0 | 0 | 168 |
| H_10 | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| G_11 | 7401 | 67 | 137 | 720 | 0 | 0 | 168 |

First visits count target cells. Prefix holdout requires no prefix pair. Pre-calibration counts any earlier target purchase, including stale ones. These flags can overlap. A target pair on the visit itself counts as local even if one was bought earlier. Genuine transfer requires a measured action without any target pair through that decision. Abstaining on an uncalibrated target earns no transfer credit.

| Arm | Held out at prefix | Pre-calibrated | First-visit local | Zero-target-reference transfer | Two-stage plans | Off-cell pairs |
|---|---|---|---|---|---|---|
| F_01_bundle | 324 | 0 | 264 | 0 | 0 | 0 |
| F_01_scan | 324 | 0 | 76 | 197 | 0 | 0 |
| F_01_scan_laplacian | 324 | 2 | 22 | 285 | 2848 | 326 |
| F_01_key | 324 | 2 | 22 | 285 | 2848 | 326 |
| F_01_suff | 324 | 2 | 22 | 285 | 2848 | 326 |
| F_01_inc_local | 324 | 0 | 67 | 240 | 2755 | 0 |
| F_01_inc_laplacian | 324 | 2 | 22 | 285 | 2848 | 326 |
| G_11 | 324 | 2 | 22 | 285 | 2848 | 326 |

### Work by horizon

Savings compare G_11 with F_01_scan_laplacian at the same horizon.

| T | Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Ops saved | Rebuilds saved |
|---|---|---|---|---|---|---|---|---|---|
| 12 | F_01_scan_laplacian | 5187 | 743 | 1089 | 2376 | 2376 | 2306.60 | — | — |
| 12 | F_01_inc_laplacian | 725 | 393 | 0 | 0 | 500 | 2135.80 | — | — |
| 12 | G_11 | 725 | 393 | 0 | 0 | 500 | 2182.34 | 86.02% | 47.11% |
| 24 | F_01_scan_laplacian | 16667 | 1290 | 2026 | 9936 | 9936 | 4482.10 | — | — |
| 24 | F_01_inc_laplacian | 1297 | 550 | 0 | 0 | 999 | 4435.27 | — | — |
| 24 | G_11 | 1297 | 550 | 0 | 0 | 999 | 4540.04 | 92.22% | 57.36% |
| 48 | F_01_scan_laplacian | 58553 | 2397 | 3913 | 40608 | 40608 | 9526.93 | — | — |
| 48 | F_01_inc_laplacian | 2484 | 894 | 0 | 0 | 2027 | 8625.95 | — | — |
| 48 | G_11 | 2484 | 894 | 0 | 0 | 2027 | 8957.62 | 95.76% | 62.70% |

### Cumulative outcomes by stratum

Each arm column reports U / C / G. Each axis partitions the same opportunities.

| Axis | Level | Opportunities | F_00_bundle | F_01_bundle | F_00_scan | F_01_scan | F_01_scan_laplacian | F_01_key | F_01_suff | F_00_inc | F_01_inc_local | F_01_inc_laplacian | H_10 | G_11 | I_HV_inc | I_HV_scan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T | 12 | 432 | 293.0667 / 20.1000 / 272.9667 | 362.2000 / 52.2000 / 310.0000 | 293.0667 / 8.7000 / 284.3667 | 364.2500 / 38.3100 / 325.9400 | 372.9167 / 44.9700 / 327.9467 | 372.9167 / 44.9700 / 327.9467 | 372.9167 / 44.9700 / 327.9467 | 293.0667 / 8.7000 / 284.3667 | 373.2667 / 45.9900 / 327.2767 | 372.9167 / 44.9700 / 327.9467 | 293.0667 / 8.7000 / 284.3667 | 372.9167 / 44.9700 / 327.9467 | 0.0000 | 0.0000 |
| T | 24 | 864 | 596.9667 / 24.5400 / 572.4267 | 732.3167 / 85.7400 / 646.5767 | 596.9667 / 10.4400 / 586.5267 | 734.4833 / 68.2200 / 666.2633 | 744.6167 / 75.4200 / 669.1967 | 744.6167 / 75.4200 / 669.1967 | 744.6167 / 75.4200 / 669.1967 | 596.9667 / 10.4400 / 586.5267 | 739.2667 / 74.7900 / 664.4767 | 744.6167 / 75.4200 / 669.1967 | 596.9667 / 10.4400 / 586.5267 | 744.6167 / 75.4200 / 669.1967 | 0.0000 | 0.0000 |
| T | 48 | 1728 | 1179.0333 / 28.2600 / 1150.7733 | 1447.1833 / 144.4200 / 1302.7633 | 1179.0333 / 11.1600 / 1167.8733 | 1454.5167 / 125.2200 / 1329.2967 | 1463.7000 / 131.9400 / 1331.7600 | 1463.7000 / 131.9400 / 1331.7600 | 1463.7000 / 131.9400 / 1331.7600 | 1179.0333 / 11.1600 / 1167.8733 | 1457.8667 / 128.3700 / 1329.4967 | 1463.7000 / 131.9400 / 1331.7600 | 1179.0333 / 11.1600 / 1167.8733 | 1463.7000 / 131.9400 / 1331.7600 | 0.0000 | 0.0000 |
| sigma | 0.0 | 1008 | 678.4667 / 23.9400 / 654.5267 | 865.5500 / 104.1900 / 761.3600 | 678.4667 / 9.8400 / 668.6267 | 865.5500 / 85.6500 / 779.9000 | 864.4500 / 87.3600 / 777.0900 | 864.4500 / 87.3600 / 777.0900 | 864.4500 / 87.3600 / 777.0900 | 678.4667 / 9.8400 / 668.6267 | 867.7167 / 87.8100 / 779.9067 | 864.4500 / 87.3600 / 777.0900 | 678.4667 / 9.8400 / 668.6267 | 864.4500 / 87.3600 / 777.0900 | 0.0000 | 0.0000 |
| sigma | 0.06 | 1008 | 697.6667 / 24.6600 / 673.0067 | 865.3500 / 96.7500 / 768.6000 | 697.6667 / 10.3800 / 687.2867 | 868.6000 / 78.6300 / 789.9700 | 877.2833 / 85.6500 / 791.6333 | 877.2833 / 85.6500 / 791.6333 | 877.2833 / 85.6500 / 791.6333 | 697.6667 / 10.3800 / 687.2867 | 875.4500 / 84.7500 / 790.7000 | 877.2833 / 85.6500 / 791.6333 | 697.6667 / 10.3800 / 687.2867 | 877.2833 / 85.6500 / 791.6333 | 0.0000 | 0.0000 |
| sigma | 0.12 | 1008 | 692.9333 / 24.3000 / 668.6333 | 810.8000 / 81.4200 / 729.3800 | 692.9333 / 10.0800 / 682.8533 | 819.1000 / 67.4700 / 751.6300 | 839.5000 / 79.3200 / 760.1800 | 839.5000 / 79.3200 / 760.1800 | 839.5000 / 79.3200 / 760.1800 | 692.9333 / 10.0800 / 682.8533 | 827.2333 / 76.5900 / 750.6433 | 839.5000 / 79.3200 / 760.1800 | 692.9333 / 10.0800 / 682.8533 | 839.5000 / 79.3200 / 760.1800 | 0.0000 | 0.0000 |
| p_fault | 0.1 | 1512 | 1019.2167 / 32.5800 / 986.6367 | 1269.5167 / 137.9400 / 1131.5767 | 1019.2167 / 13.0200 / 1006.1967 | 1279.3000 / 112.5300 / 1166.7700 | 1288.1167 / 118.0800 / 1170.0367 | 1288.1167 / 118.0800 / 1170.0367 | 1288.1167 / 118.0800 / 1170.0367 | 1019.2167 / 13.0200 / 1006.1967 | 1286.6000 / 119.3700 / 1167.2300 | 1288.1167 / 118.0800 / 1170.0367 | 1019.2167 / 13.0200 / 1006.1967 | 1288.1167 / 118.0800 / 1170.0367 | 0.0000 | 0.0000 |
| p_fault | 0.4 | 1512 | 1049.8500 / 40.3200 / 1009.5300 | 1272.1833 / 144.4200 / 1127.7633 | 1049.8500 / 17.2800 / 1032.5700 | 1273.9500 / 119.2200 / 1154.7300 | 1293.1167 / 134.2500 / 1158.8667 | 1293.1167 / 134.2500 / 1158.8667 | 1293.1167 / 134.2500 / 1158.8667 | 1049.8500 / 17.2800 / 1032.5700 | 1283.8000 / 129.7800 / 1154.0200 | 1293.1167 / 134.2500 / 1158.8667 | 1049.8500 / 17.2800 / 1032.5700 | 1293.1167 / 134.2500 / 1158.8667 | 0.0000 | 0.0000 |
| family | Fam_A | 1008 | 881.4000 / 24.1800 / 857.2200 | 1095.0500 / 108.4800 / 986.5700 | 881.4000 / 10.2000 / 871.2000 | 1100.7500 / 90.1500 / 1010.6000 | 1106.2500 / 90.0600 / 1016.1900 | 1106.2500 / 90.0600 / 1016.1900 | 1106.2500 / 90.0600 / 1016.1900 | 881.4000 / 10.2000 / 871.2000 | 1100.3000 / 89.4600 / 1010.8400 | 1106.2500 / 90.0600 / 1016.1900 | 881.4000 / 10.2000 / 871.2000 | 1106.2500 / 90.0600 / 1016.1900 | 0.0000 | 0.0000 |
| family | Fam_B | 1008 | 577.5000 / 24.7200 / 552.7800 | 782.1500 / 109.0500 / 673.1000 | 577.5000 / 10.2000 / 567.3000 | 783.5000 / 90.9300 / 692.5700 | 787.1500 / 90.4500 / 696.7000 | 787.1500 / 90.4500 / 696.7000 | 787.1500 / 90.4500 / 696.7000 | 577.5000 / 10.2000 / 567.3000 | 783.1000 / 90.1500 / 692.9500 | 787.1500 / 90.4500 / 696.7000 | 577.5000 / 10.2000 / 567.3000 | 787.1500 / 90.4500 / 696.7000 | 0.0000 | 0.0000 |
| family | Fam_C | 1008 | 610.1667 / 24.0000 / 586.1667 | 664.5000 / 64.8300 / 599.6700 | 610.1667 / 9.9000 / 600.2667 | 669.0000 / 50.6700 / 618.3300 | 687.8333 / 71.8200 / 616.0133 | 687.8333 / 71.8200 / 616.0133 | 687.8333 / 71.8200 / 616.0133 | 610.1667 / 9.9000 / 600.2667 | 687.0000 / 69.5400 / 617.4600 | 687.8333 / 71.8200 / 616.0133 | 610.1667 / 9.9000 / 600.2667 | 687.8333 / 71.8200 / 616.0133 | 0.0000 | 0.0000 |

## Exploratory quarter-span factorial with restricted verification

### 108 streams and 3024 opportunities

| Arm | Total U | Total C | Total G | Mean U/T | Mean C/T | Mean G/T |
|---|---|---|---|---|---|---|
| F_00_bundle | 2069.066667 | 72.900000 | 1996.166667 | 0.683880 | 0.030428 | 0.653452 |
| F_01_bundle | 2541.700000 | 282.360000 | 2259.340000 | 0.841168 | 0.101215 | 0.739953 |
| F_00_scan | 2069.066667 | 114.120000 | 1954.946667 | 0.683880 | 0.032593 | 0.651287 |
| F_01_scan | 2508.750000 | 351.270000 | 2157.480000 | 0.832382 | 0.109699 | 0.722683 |
| F_01_scan_laplacian | 2508.733333 | 359.910000 | 2148.823333 | 0.833202 | 0.115104 | 0.718097 |
| F_01_key | 2537.050000 | 243.540000 | 2293.510000 | 0.842982 | 0.086429 | 0.756552 |
| F_01_suff | 2581.233333 | 252.330000 | 2328.903333 | 0.857369 | 0.089248 | 0.768121 |
| F_00_inc | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| F_01_inc_local | 2570.400000 | 249.150000 | 2321.250000 | 0.854450 | 0.089103 | 0.765347 |
| F_01_inc_laplacian | 2581.233333 | 252.330000 | 2328.903333 | 0.857369 | 0.089248 | 0.768121 |
| H_10 | 2069.066667 | 30.300000 | 2038.766667 | 0.683880 | 0.012894 | 0.670986 |
| G_11 | 2581.233333 | 252.330000 | 2328.903333 | 0.857369 | 0.089248 | 0.768121 |

### Paired effects

Each contrast subtracts the named arm from G_11. Both interactions use the corresponding Laplacian arm and its passive control. The mean and both 95% intervals weight streams equally after dividing by T. The percentile bootstrap uses 4,096 shared stream resamples with seed 5059137. Wins and one-sided tests favor lower C and higher U, G and interaction. The exact sign test drops ties within 1e−12 of zero in stream totals (p = 1 for all ties). Constant samples have undefined t-test p-values. All p-values are unadjusted.

| Comparator | Effect | Total | Mean | t CI | Bootstrap CI | W/T/L | t p (two) | t p (one) | Sign p (two) | Sign p (one) |
|---|---|---|---|---|---|---|---|---|---|---|
| F_01_inc_laplacian | U | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_inc_laplacian | C | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_inc_laplacian | G | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_inc_local | U | 10.833333 | 0.002919 | [-0.000258, 0.006096] | [-0.000180, 0.006077] | 31/50/27 | 0.071308 | 0.035654 | 0.694 | 0.347 |
| F_01_inc_local | C | 3.180000 | 0.000145 | [-0.001031, 0.001321] | [-0.000987, 0.001265] | 40/40/28 | 0.80781 | 0.59609 | 0.18181 | 0.090905 |
| F_01_inc_local | G | 7.653333 | 0.002775 | [-0.000095, 0.005644] | [-0.000001, 0.005687] | 34/34/40 | 0.057914 | 0.028957 | 0.56138 | 0.79201 |
| F_01_suff | U | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_suff | C | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_suff | G | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| F_01_key | U | 44.183333 | 0.014387 | [0.009609, 0.019166] | [0.009768, 0.019049] | 48/60/0 | 3.154e-08 | 1.577e-08 | 7.1054e-15 | 3.5527e-15 |
| F_01_key | C | 8.790000 | 0.002818 | [0.001994, 0.003643] | [0.002016, 0.003615] | 1/52/55 | 6.9916e-10 | 1 | 1.5821e-15 | 1 |
| F_01_key | G | 35.393333 | 0.011569 | [0.007311, 0.015826] | [0.007507, 0.015727] | 47/52/9 | 4.2947e-07 | 2.1473e-07 | 2.5716e-07 | 1.2858e-07 |
| F_01_scan_laplacian | U | 72.500000 | 0.024167 | [0.020014, 0.028320] | [0.020110, 0.028423] | 91/13/4 | 1.7129e-20 | 8.5645e-21 | 1.6795e-22 | 8.3973e-23 |
| F_01_scan_laplacian | C | -107.580000 | -0.025856 | [-0.029709, -0.022004] | [-0.029680, -0.022091] | 92/8/8 | 2.0183e-24 | 1.0092e-24 | 3.2086e-19 | 1.6043e-19 |
| F_01_scan_laplacian | G | 180.080000 | 0.050024 | [0.044513, 0.055535] | [0.044337, 0.055583] | 106/1/1 | 3.8655e-34 | 1.9327e-34 | 1.3312e-30 | 6.656e-31 |
| F_01_scan | U | 72.483333 | 0.024987 | [0.021349, 0.028625] | [0.021345, 0.028702] | 98/5/5 | 4.233e-25 | 2.1165e-25 | 1.8172e-23 | 9.0862e-24 |
| F_01_scan | C | -98.940000 | -0.020451 | [-0.025325, -0.015578] | [-0.025305, -0.015624] | 73/3/32 | 3.1124e-13 | 1.5562e-13 | 7.8084e-05 | 3.9042e-05 |
| F_01_scan | G | 171.423333 | 0.045439 | [0.039602, 0.051276] | [0.039686, 0.051349] | 101/0/7 | 5.6735e-29 | 2.8367e-29 | 1.8436e-22 | 9.2179e-23 |
| F_01_bundle | U | 39.533333 | 0.016200 | [0.011361, 0.021040] | [0.011561, 0.021111] | 66/21/21 | 1.3638e-09 | 6.8189e-10 | 1.4101e-06 | 7.0504e-07 |
| F_01_bundle | C | -30.030000 | -0.011968 | [-0.014127, -0.009808] | [-0.014078, -0.009769] | 89/2/17 | 2.9907e-19 | 1.4954e-19 | 5.9121e-13 | 2.956e-13 |
| F_01_bundle | G | 69.563333 | 0.028168 | [0.023572, 0.032764] | [0.023637, 0.032883] | 100/0/8 | 7.1922e-22 | 3.5961e-22 | 2.3539e-21 | 1.1769e-21 |
| Interaction | I_HV_inc | 0.000000 | 0.000000 | [0.000000, 0.000000] | [0.000000, 0.000000] | 0/108/0 | n/a | n/a | 1 | 1 |
| Interaction | I_HV_scan | 96.260000 | 0.030325 | [0.026195, 0.034454] | [0.026347, 0.034504] | 104/1/3 | 3.9528e-27 | 1.9764e-27 | 2.5177e-27 | 1.2589e-27 |

### Work and decisions

Wall times are summed worker milliseconds and vary between runs. Lag is the sum of delays over detected faults.

| Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Fail closed |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 3024 | 0 | 0 | 0 | 3024 | 706.31 | 0 |
| F_01_bundle | 6666 | 0 | 0 | 0 | 6666 | 7770.04 | 0 |
| F_00_scan | 33444 | 0 | 3024 | 33444 | 33444 | 1033.79 | 1440 |
| F_01_scan | 40115 | 1754 | 5170 | 33444 | 33444 | 8431.72 | 2023 |
| F_01_scan_laplacian | 40837 | 1763 | 5218 | 33444 | 33444 | 10146.36 | 2109 |
| F_01_key | 27752 | 4014 | 3962 | 0 | 3024 | 14913.22 | 374 |
| F_01_suff | 18878 | 4430 | 0 | 0 | 3024 | 15772.32 | 0 |
| F_00_inc | 3024 | 0 | 0 | 0 | 3024 | 707.90 | 0 |
| F_01_inc_local | 4469 | 1856 | 0 | 0 | 3519 | 11781.75 | 0 |
| F_01_inc_laplacian | 4506 | 1837 | 0 | 0 | 3526 | 15005.92 | 0 |
| H_10 | 3024 | 0 | 0 | 0 | 3024 | 749.35 | 0 |
| G_11 | 4506 | 1837 | 0 | 0 | 3526 | 15392.69 | 0 |

| Arm | Reads | Calibration only | Early stops | Faults detected | Lag | Affected before detection | Abstain |
|---|---|---|---|---|---|---|---|
| F_00_bundle | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_bundle | 6982 | 25 | 108 | 720 | 0 | 0 | 532 |
| F_00_scan | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_scan | 7905 | 60 | 81 | 720 | 0 | 0 | 831 |
| F_01_scan_laplacian | 8193 | 154 | 83 | 720 | 0 | 0 | 686 |
| F_01_key | 7108 | 254 | 132 | 720 | 0 | 0 | 180 |
| F_01_suff | 7401 | 67 | 137 | 720 | 0 | 0 | 168 |
| F_00_inc | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| F_01_inc_local | 7295 | 26 | 131 | 720 | 0 | 0 | 235 |
| F_01_inc_laplacian | 7401 | 67 | 137 | 720 | 0 | 0 | 168 |
| H_10 | 0 | 0 | 0 | 720 | 0 | 0 | 3024 |
| G_11 | 7401 | 67 | 137 | 720 | 0 | 0 | 168 |

First visits count target cells. Prefix holdout requires no prefix pair. Pre-calibration counts any earlier target purchase, including stale ones. These flags can overlap. A target pair on the visit itself counts as local even if one was bought earlier. Genuine transfer requires a measured action without any target pair through that decision. Abstaining on an uncalibrated target earns no transfer credit.

| Arm | Held out at prefix | Pre-calibrated | First-visit local | Zero-target-reference transfer | Two-stage plans | Off-cell pairs |
|---|---|---|---|---|---|---|
| F_01_bundle | 324 | 0 | 264 | 0 | 0 | 0 |
| F_01_scan | 324 | 0 | 176 | 51 | 0 | 0 |
| F_01_scan_laplacian | 324 | 1 | 161 | 71 | 1001 | 134 |
| F_01_key | 324 | 2 | 22 | 254 | 2842 | 342 |
| F_01_suff | 324 | 2 | 22 | 285 | 2848 | 326 |
| F_01_inc_local | 324 | 0 | 67 | 240 | 2755 | 0 |
| F_01_inc_laplacian | 324 | 2 | 22 | 285 | 2848 | 326 |
| G_11 | 324 | 2 | 22 | 285 | 2848 | 326 |

### Work by horizon

Savings compare G_11 with F_01_scan_laplacian at the same horizon.

| T | Arm | Verification ops | Rebuilds | Scans | Bindings scanned | Obligations reverified | Wall ms | Ops saved | Rebuilds saved |
|---|---|---|---|---|---|---|---|---|---|
| 12 | F_01_scan_laplacian | 4483 | 517 | 1058 | 2376 | 2376 | 1934.89 | — | — |
| 12 | F_01_inc_laplacian | 725 | 393 | 0 | 0 | 500 | 2130.52 | — | — |
| 12 | G_11 | 725 | 393 | 0 | 0 | 500 | 2221.10 | 83.83% | 23.98% |
| 24 | F_01_scan_laplacian | 10711 | 592 | 1604 | 8316 | 8316 | 2903.39 | — | — |
| 24 | F_01_inc_laplacian | 1297 | 550 | 0 | 0 | 999 | 4385.30 | — | — |
| 24 | G_11 | 1297 | 550 | 0 | 0 | 999 | 4420.29 | 87.89% | 7.09% |
| 48 | F_01_scan_laplacian | 25643 | 654 | 2556 | 22752 | 22752 | 5308.09 | — | — |
| 48 | F_01_inc_laplacian | 2484 | 894 | 0 | 0 | 2027 | 8490.10 | — | — |
| 48 | G_11 | 2484 | 894 | 0 | 0 | 2027 | 8751.30 | 90.31% | -36.70% |

### Cumulative outcomes by stratum

Each arm column reports U / C / G. Each axis partitions the same opportunities.

| Axis | Level | Opportunities | F_00_bundle | F_01_bundle | F_00_scan | F_01_scan | F_01_scan_laplacian | F_01_key | F_01_suff | F_00_inc | F_01_inc_local | F_01_inc_laplacian | H_10 | G_11 | I_HV_inc | I_HV_scan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T | 12 | 432 | 293.0667 / 20.1000 / 272.9667 | 362.2000 / 52.2000 / 310.0000 | 293.0667 / 8.7000 / 284.3667 | 362.2167 / 40.2900 / 321.9267 | 363.4667 / 45.6600 / 317.8067 | 367.5000 / 44.1300 / 323.3700 | 372.9167 / 44.9700 / 327.9467 | 293.0667 / 8.7000 / 284.3667 | 373.2667 / 45.9900 / 327.2767 | 372.9167 / 44.9700 / 327.9467 | 293.0667 / 8.7000 / 284.3667 | 372.9167 / 44.9700 / 327.9467 | 0.0000 | 10.1400 |
| T | 24 | 864 | 596.9667 / 24.5400 / 572.4267 | 732.3167 / 85.7400 / 646.5767 | 596.9667 / 28.7400 / 568.2267 | 719.6667 / 96.5400 / 623.1267 | 720.1833 / 99.8100 / 620.3733 | 730.4667 / 72.1200 / 658.3467 | 744.6167 / 75.4200 / 669.1967 | 596.9667 / 10.4400 / 586.5267 | 739.2667 / 74.7900 / 664.4767 | 744.6167 / 75.4200 / 669.1967 | 596.9667 / 10.4400 / 586.5267 | 744.6167 / 75.4200 / 669.1967 | 0.0000 | 30.5233 |
| T | 48 | 1728 | 1179.0333 / 28.2600 / 1150.7733 | 1447.1833 / 144.4200 / 1302.7633 | 1179.0333 / 76.6800 / 1102.3533 | 1426.8667 / 214.4400 / 1212.4267 | 1425.0833 / 214.4400 / 1210.6433 | 1439.0833 / 127.2900 / 1311.7933 | 1463.7000 / 131.9400 / 1331.7600 | 1179.0333 / 11.1600 / 1167.8733 | 1457.8667 / 128.3700 / 1329.4967 | 1463.7000 / 131.9400 / 1331.7600 | 1179.0333 / 11.1600 / 1167.8733 | 1463.7000 / 131.9400 / 1331.7600 | 0.0000 | 55.5967 |
| sigma | 0.0 | 1008 | 678.4667 / 23.9400 / 654.5267 | 865.5500 / 104.1900 / 761.3600 | 678.4667 / 37.7400 / 640.7267 | 844.7167 / 121.2000 / 723.5167 | 840.8833 / 121.6200 / 719.2633 | 853.0667 / 85.7100 / 767.3567 | 864.4500 / 87.3600 / 777.0900 | 678.4667 / 9.8400 / 668.6267 | 867.7167 / 87.8100 / 779.9067 | 864.4500 / 87.3600 / 777.0900 | 678.4667 / 9.8400 / 668.6267 | 864.4500 / 87.3600 / 777.0900 | 0.0000 | 29.9267 |
| sigma | 0.06 | 1008 | 697.6667 / 24.6600 / 673.0067 | 865.3500 / 96.7500 / 768.6000 | 697.6667 / 38.3400 / 659.3267 | 854.0333 / 119.2500 / 734.7833 | 854.3667 / 122.2200 / 732.1467 | 862.9000 / 82.3500 / 780.5500 | 877.2833 / 85.6500 / 791.6333 | 697.6667 / 10.3800 / 687.2867 | 875.4500 / 84.7500 / 790.7000 | 877.2833 / 85.6500 / 791.6333 | 697.6667 / 10.3800 / 687.2867 | 877.2833 / 85.6500 / 791.6333 | 0.0000 | 31.5267 |
| sigma | 0.12 | 1008 | 692.9333 / 24.3000 / 668.6333 | 810.8000 / 81.4200 / 729.3800 | 692.9333 / 38.0400 / 654.8933 | 810.0000 / 110.8200 / 699.1800 | 813.4833 / 116.0700 / 697.4133 | 821.0833 / 75.4800 / 745.6033 | 839.5000 / 79.3200 / 760.1800 | 692.9333 / 10.0800 / 682.8533 | 827.2333 / 76.5900 / 750.6433 | 839.5000 / 79.3200 / 760.1800 | 692.9333 / 10.0800 / 682.8533 | 839.5000 / 79.3200 / 760.1800 | 0.0000 | 34.8067 |
| p_fault | 0.1 | 1512 | 1019.2167 / 32.5800 / 986.6367 | 1269.5167 / 137.9400 / 1131.5767 | 1019.2167 / 55.0200 / 964.1967 | 1249.0500 / 174.0000 / 1075.0500 | 1248.1667 / 177.2100 / 1070.9567 | 1283.7000 / 116.6700 / 1167.0300 | 1288.1167 / 118.0800 / 1170.0367 | 1019.2167 / 13.0200 / 1006.1967 | 1286.6000 / 119.3700 / 1167.2300 | 1288.1167 / 118.0800 / 1170.0367 | 1019.2167 / 13.0200 / 1006.1967 | 1288.1167 / 118.0800 / 1170.0367 | 0.0000 | 57.0800 |
| p_fault | 0.4 | 1512 | 1049.8500 / 40.3200 / 1009.5300 | 1272.1833 / 144.4200 / 1127.7633 | 1049.8500 / 59.1000 / 990.7500 | 1259.7000 / 177.2700 / 1082.4300 | 1260.5667 / 182.7000 / 1077.8667 | 1253.3500 / 126.8700 / 1126.4800 | 1293.1167 / 134.2500 / 1158.8667 | 1049.8500 / 17.2800 / 1032.5700 | 1283.8000 / 129.7800 / 1154.0200 | 1293.1167 / 134.2500 / 1158.8667 | 1049.8500 / 17.2800 / 1032.5700 | 1293.1167 / 134.2500 / 1158.8667 | 0.0000 | 39.1800 |
| family | Fam_A | 1008 | 881.4000 / 24.1800 / 857.2200 | 1095.0500 / 108.4800 / 986.5700 | 881.4000 / 38.1000 / 843.3000 | 1093.9500 / 148.2900 / 945.6600 | 1090.9500 / 147.5700 / 943.3800 | 1089.2500 / 87.6900 / 1001.5600 | 1106.2500 / 90.0600 / 1016.1900 | 881.4000 / 10.2000 / 871.2000 | 1100.3000 / 89.4600 / 1010.8400 | 1106.2500 / 90.0600 / 1016.1900 | 881.4000 / 10.2000 / 871.2000 | 1106.2500 / 90.0600 / 1016.1900 | 0.0000 | 44.9100 |
| family | Fam_B | 1008 | 577.5000 / 24.7200 / 552.7800 | 782.1500 / 109.0500 / 673.1000 | 577.5000 / 38.1600 / 539.3400 | 784.3000 / 148.9500 / 635.3500 | 781.4500 / 147.6300 / 633.8200 | 764.8000 / 87.0900 / 677.7100 | 787.1500 / 90.4500 / 696.7000 | 577.5000 / 10.2000 / 567.3000 | 783.1000 / 90.1500 / 692.9500 | 787.1500 / 90.4500 / 696.7000 | 577.5000 / 10.2000 / 567.3000 | 787.1500 / 90.4500 / 696.7000 | 0.0000 | 34.9200 |
| family | Fam_C | 1008 | 610.1667 / 24.0000 / 586.1667 | 664.5000 / 64.8300 / 599.6700 | 610.1667 / 37.8600 / 572.3067 | 630.5000 / 54.0300 / 576.4700 | 636.3333 / 64.7100 / 571.6233 | 683.0000 / 68.7600 / 614.2400 | 687.8333 / 71.8200 / 616.0133 | 610.1667 / 9.9000 / 600.2667 | 687.0000 / 69.5400 / 617.4600 | 687.8333 / 71.8200 / 616.0133 | 610.1667 / 9.9000 / 600.2667 | 687.8333 / 71.8200 / 616.0133 | 0.0000 | 16.4300 |
