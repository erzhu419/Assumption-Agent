# [SMOKE CHECK — NOT FULL KILL-GATE MATRIX] CAD-RSI Report

> **WARNING**: This artifact is a bounded smoke check covering a subset of seeds=[100, 101, 102, 103, 104], priors=['correct_in_scope', 'correct_out_of_scope', 'wrong_plausible', 'outdated', 'incomplete'], conditions=['HH', 'HL', 'LH', 'LL'], q_id=['low', 'full']. It CANNOT issue a full Kill-Gate `GO` decision.

- **Overall Verdict**: `INCOMPLETE_SMOKE`
- **Generated (UTC)**: `2026-12-05T02:02:16.801366+00:00`
- **Total Runs**: `4800`
- **Elapsed Seconds**: `377.12s`
- **Budget Caps (Equal Across All Arms)**: `obs=48`, `evals=100`, `verifications=12`, `b0_share=0.25`, `fit_loss=huber`, `b0_refit_top_k=3`

## 1. Global Integrity Gate
- **Status**: `PASS`
- **Total Provenance Violations**: `0`

## 2. Four Hard Kill-Gate Verdicts (Holm-Bonferroni Adjusted Before Classification)

| Kill Gate | Status | Primary Stat (Mean Diff / 95% CI) | Raw p | Holm p |
| :--- | :--- | :--- | :---: | :---: |
| `KG1_bidirectional_vs_best_single` | **KILL** | -0.0001 [-0.0006, 0.0003] (n=600, p=0.5435) | 0.5445 | 1.0000 |
| `KG2_bad_prior_rejection_and_recovery` | **GO** | 0.1347 [0.1144, 0.1551] (n=360, p=0.0002) | 0.0002 | 0.0008 |
| `KG3_anti_memorization_grammar_gate_ac` | **INCOMPLETE** | — [—, —] (n=0, p=1.0000) | 1.0000 | 1.0000 |
| `KG4_counterfactual_trajectory_gate_b` | **INCOMPLETE** | — [—, —] (n=0, p=1.0000) | 1.0000 | 1.0000 |

### Decisive Sub-Contrasts (KG2 / KG3 / KG4)
- **KG2 Coverage**: present=['correct_out_of_scope', 'outdated', 'wrong_plausible'] / required=['correct_out_of_scope', 'outdated', 'wrong_plausible']; Recovery F vs C: 0.6472 [0.5944, 0.7000] (n=360, p=0.0002); F Retention=0.8583, F Recovery=0.7000
- **KG3 Gate A (`D vs B`)**: — [—, —] (n=0, p=1.0000) | **Gate A (`D vs A`)**: — [—, —] (n=0, p=1.0000)
- **KG3 Gate C (`D vs A` Disc/Cost)**: — [—, —] (n=0, p=1.0000) | **Gate C (`D vs A` Prim F1)**: — [—, —] (n=0, p=1.0000)
- **KG4 Gate B (`F vs E` CF Adapt)**: — [—, —] (n=0, p=1.0000) | **`F vs F_minus` CF Adapt**: — [—, —] (n=0, p=1.0000)
- **KG4 Gate B Replay & False Revision**: E_replay=—, F_replay=—, FalseRev(F - F_minus)=— [—, —] (n=0, p=1.0000)

## 3. All-Arm Summary Across Four Separate Guarantee Accounts

| Arm | Runs | Retention | Discovery | Disc/Cost | Cert Rate | Cert FAR | Recovery | Rej Recall | Adopt Prec | FalseRev | Hist Pres | CF Adapt | GateC F1 | Avg Obs | Avg Evals | Avg Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_pure_data` | 600 | 0.792 | 0.662 | 0.0084 | 0.377 | 0.008 | 0.592 | 0.000 | 1.000 | 0.000 | 0.689 | — | — | 48.0 | 27.7 | 80.3 |
| `B_formula_rag` | 600 | 0.780 | 0.635 | 0.0079 | 0.392 | 0.013 | 0.597 | 0.000 | 0.467 | 0.000 | 0.690 | — | — | 48.0 | 27.6 | 81.1 |
| `C_static_constraints` | 600 | 0.670 | 0.180 | 0.0024 | 0.115 | 0.008 | 0.053 | 0.000 | 0.467 | 0.000 | 0.732 | — | — | 48.0 | 22.3 | 79.7 |
| `D_expert_grammar` | 600 | 0.785 | 0.632 | 0.0078 | 0.338 | 0.007 | 0.608 | 0.000 | 1.000 | 0.000 | 0.631 | — | — | 48.0 | 27.4 | 81.2 |
| `E_expert_trajectory` | 600 | 0.730 | 0.582 | 0.0073 | 0.343 | 0.022 | 0.503 | 0.908 | 0.867 | 0.213 | 0.694 | — | — | 48.0 | 30.1 | 80.6 |
| `F_full_bidirectional` | 600 | 0.868 | 0.740 | 0.0100 | 0.482 | 0.008 | 0.700 | 0.130 | 0.783 | 0.000 | 0.740 | — | — | 48.0 | 58.9 | 74.0 |
| `F_minus_trajectory` | 600 | 0.868 | 0.742 | 0.0100 | 0.482 | 0.007 | 0.703 | 0.130 | 0.783 | 0.000 | 0.740 | — | — | 48.0 | 58.4 | 74.0 |
| `A_fair_coverage` | 600 | 0.920 | 0.773 | 0.0101 | 0.482 | 0.005 | 0.789 | 0.000 | 1.000 | 0.000 | 0.732 | — | — | 48.0 | 51.0 | 77.1 |

## 3b. Three-Layer Certification & Split Gate B Summary

| Arm | FAR_local | FAR_scope | FAR_global | Uncertifiable | Cert Prec | CF Model Adapt | CF Dialectical Adapt |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_pure_data` | 0.237 | 0.130 | 0.008 | 0.623 | 0.978 | — | — |
| `B_formula_rag` | 0.262 | 0.138 | 0.013 | 0.608 | 0.966 | — | — |
| `C_static_constraints` | 0.362 | 0.037 | 0.008 | 0.885 | 0.927 | — | — |
| `D_expert_grammar` | 0.252 | 0.137 | 0.007 | 0.662 | 0.980 | — | — |
| `E_expert_trajectory` | 0.288 | 0.127 | 0.022 | 0.657 | 0.937 | — | — |
| `F_full_bidirectional` | 0.187 | 0.163 | 0.008 | 0.518 | 0.983 | — | — |
| `F_minus_trajectory` | 0.183 | 0.163 | 0.007 | 0.518 | 0.986 | — | — |
| `A_fair_coverage` | 0.148 | 0.173 | 0.005 | 0.518 | 0.990 | — | — |

## 4. Phase-Regime Breakdown (F vs Best Single-Sided Arm per Regime)

| Regime (`info\|prior\|q_id`) | Compl? | Best Single | Mean Diff | Rel Gain | 95% CI | Raw p | Holm p (All) | Win? |
| :--- | :---: | :--- | ---: | ---: | :--- | :---: | :---: | :---: |
| `HH\|correct_in_scope\|full` | no | `A_fair_coverage` | 0.00020 | 1.5% | [-0.0004, 0.0007] | 0.6175 | 1.0000 | no |
| `HH\|correct_in_scope\|low` | no | `A_fair_coverage` | 0.00036 | 2.8% | [-0.0001, 0.0008] | 0.1356 | 1.0000 | no |
| `HH\|correct_out_of_scope\|full` | yes | `A_fair_coverage` | 0.00021 | 1.7% | [-0.0003, 0.0007] | 0.4105 | 1.0000 | no |
| `HH\|correct_out_of_scope\|low` | yes | `A_fair_coverage` | -0.00002 | -0.2% | [-0.0002, 0.0002] | 1.0000 | 1.0000 | no |
| `HH\|incomplete\|full` | yes | `A_fair_coverage` | 0.00027 | 2.1% | [-0.0004, 0.0007] | 0.3029 | 1.0000 | no |
| `HH\|incomplete\|low` | yes | `A_fair_coverage` | 0.00044 | 3.6% | [-0.0008, 0.0024] | 0.9656 | 1.0000 | no |
| `HH\|outdated\|full` | yes | `E_expert_trajectory` | -0.00033 | -2.4% | [-0.0016, 0.0008] | 1.0000 | 1.0000 | no |
| `HH\|outdated\|low` | yes | `A_fair_coverage` | 0.00040 | 3.4% | [-0.0024, 0.0033] | 0.9548 | 1.0000 | no |
| `HH\|wrong_plausible\|full` | no | `A_fair_coverage` | -0.00144 | -12.3% | [-0.0053, 0.0016] | 1.0000 | 1.0000 | no |
| `HH\|wrong_plausible\|low` | no | `A_fair_coverage` | 0.00020 | 1.6% | [-0.0042, 0.0042] | 0.9218 | 1.0000 | no |
| `HL\|correct_in_scope\|full` | no | `E_expert_trajectory` | 0.00142 | 11.1% | [0.0005, 0.0021] | 0.0106 | 0.4027 | no |
| `HL\|correct_in_scope\|low` | no | `A_fair_coverage` | 0.00117 | 9.1% | [0.0006, 0.0018] | 0.0008 | 0.0312 | no |
| `HL\|correct_out_of_scope\|full` | yes | `A_fair_coverage` | 0.00076 | 6.1% | [0.0004, 0.0011] | 0.0006 | 0.0240 | no |
| `HL\|correct_out_of_scope\|low` | yes | `A_fair_coverage` | 0.00005 | 0.4% | [-0.0024, 0.0018] | 0.9012 | 1.0000 | no |
| `HL\|incomplete\|full` | yes | `A_fair_coverage` | -0.00028 | -2.2% | [-0.0009, 0.0002] | 1.0000 | 1.0000 | no |
| `HL\|incomplete\|low` | yes | `A_fair_coverage` | -0.00034 | -2.6% | [-0.0008, 0.0000] | 1.0000 | 1.0000 | no |
| `HL\|outdated\|full` | yes | `A_fair_coverage` | 0.00031 | 2.4% | [-0.0008, 0.0008] | 0.5347 | 1.0000 | no |
| `HL\|outdated\|low` | yes | `A_fair_coverage` | 0.00010 | 0.8% | [-0.0003, 0.0004] | 0.6107 | 1.0000 | no |
| `HL\|wrong_plausible\|full` | no | `A_fair_coverage` | -0.00312 | -25.3% | [-0.0069, -0.0005] | 1.0000 | 1.0000 | no |
| `HL\|wrong_plausible\|low` | no | `A_fair_coverage` | -0.00596 | -48.4% | [-0.0098, -0.0021] | 1.0000 | 1.0000 | no |
| `LH\|correct_in_scope\|full` | no | `E_expert_trajectory` | -0.00160 | -20.1% | [-0.0059, 0.0001] | 1.0000 | 1.0000 | no |
| `LH\|correct_in_scope\|low` | no | `A_pure_data` | -0.00110 | -12.6% | [-0.0037, 0.0008] | 1.0000 | 1.0000 | no |
| `LH\|correct_out_of_scope\|full` | yes | `B_formula_rag` | -0.00136 | -18.1% | [-0.0051, 0.0011] | 1.0000 | 1.0000 | no |
| `LH\|correct_out_of_scope\|low` | yes | `A_fair_coverage` | -0.00107 | -16.7% | [-0.0055, 0.0018] | 1.0000 | 1.0000 | no |
| `LH\|incomplete\|full` | yes | `E_expert_trajectory` | 0.00051 | 6.3% | [-0.0033, 0.0033] | 0.6431 | 1.0000 | no |
| `LH\|incomplete\|low` | yes | `A_pure_data` | 0.00095 | 13.4% | [-0.0030, 0.0031] | 0.6317 | 1.0000 | no |
| `LH\|outdated\|full` | yes | `E_expert_trajectory` | -0.00264 | -23.6% | [-0.0065, -0.0006] | 1.0000 | 1.0000 | no |
| `LH\|outdated\|low` | yes | `A_fair_coverage` | -0.00235 | -21.9% | [-0.0051, 0.0000] | 1.0000 | 1.0000 | no |
| `LH\|wrong_plausible\|full` | no | `A_fair_coverage` | -0.00128 | -14.7% | [-0.0064, 0.0016] | 1.0000 | 1.0000 | no |
| `LH\|wrong_plausible\|low` | no | `A_fair_coverage` | -0.00120 | -23.7% | [-0.0056, 0.0017] | 1.0000 | 1.0000 | no |
| `LL\|correct_in_scope\|full` | no | `A_pure_data` | -0.00021 | -2.4% | [-0.0034, 0.0016] | 1.0000 | 1.0000 | no |
| `LL\|correct_in_scope\|low` | no | `A_pure_data` | -0.00114 | -11.9% | [-0.0043, 0.0003] | 1.0000 | 1.0000 | no |
| `LL\|correct_out_of_scope\|full` | yes | `A_fair_coverage` | -0.00208 | -22.5% | [-0.0059, 0.0015] | 1.0000 | 1.0000 | no |
| `LL\|correct_out_of_scope\|low` | yes | `A_pure_data` | -0.00178 | -22.4% | [-0.0054, 0.0004] | 1.0000 | 1.0000 | no |
| `LL\|incomplete\|full` | yes | `B_formula_rag` | 0.00018 | 2.2% | [-0.0037, 0.0019] | 0.9536 | 1.0000 | no |
| `LL\|incomplete\|low` | yes | `A_fair_coverage` | 0.00098 | 11.4% | [-0.0033, 0.0036] | 0.4473 | 1.0000 | no |
| `LL\|outdated\|full` | yes | `B_formula_rag` | -0.00109 | -10.0% | [-0.0046, 0.0010] | 1.0000 | 1.0000 | no |
| `LL\|outdated\|low` | yes | `A_fair_coverage` | -0.00076 | -7.2% | [-0.0036, 0.0019] | 1.0000 | 1.0000 | no |
| `LL\|wrong_plausible\|full` | no | `A_pure_data` | 0.00335 | 56.6% | [-0.0024, 0.0048] | 0.1948 | 1.0000 | no |
| `LL\|wrong_plausible\|low` | no | `D_expert_grammar` | -0.00303 | -52.6% | [-0.0081, 0.0002] | 1.0000 | 1.0000 | no |

## 4b. Pre-Registered Orthogonal Phase Summary (Per-World + Nested-Best-Single Cluster Bootstrap)

| Slice | Cells | (W,S) Clusters | Best Single | Obs Diff | Rel Gain | Nested 95% CI (W,S) | IU Max-p (W,S) | Nested 95% CI (W,G,P) |
| :--- | ---: | ---: | :--- | ---: | ---: | :--- | :---: | :--- |
| `LOW_q_fid (LH+LL)` | 300 | 15 | `A_fair_coverage` | -0.00000 | -0.0% | [-0.00062, 0.00063] | 0.9964 | [-0.00106, 0.00082] |
| `HIGH_q_fid (HH+HL)` | 300 | 15 | `A_fair_coverage` | -0.00027 | -2.1% | [-0.00071, 0.00019] | 0.2975 | [-0.00126, 0.00043] |
| `LOW_q_sel (HL+LL)` | 300 | 15 | `A_fair_coverage` | -0.00015 | -1.5% | [-0.00071, 0.00035] | 0.6095 | [-0.00110, 0.00071] |
| `HIGH_q_sel (HH+LH)` | 300 | 15 | `A_fair_coverage` | -0.00012 | -1.2% | [-0.00071, 0.00052] | 0.7303 | [-0.00089, 0.00056] |
| `LOW_q_id (low)` | 300 | 15 | `A_fair_coverage` | -0.00031 | -3.1% | [-0.00080, 0.00016] | 0.2494 | [-0.00109, 0.00040] |
| `FULL_q_id (full)` | 300 | 15 | `A_fair_coverage` | 0.00004 | +0.4% | [-0.00047, 0.00049] | 0.8778 | [-0.00075, 0.00069] |

### Per-World Heterogeneity (`LOW_q_fid` vs `HIGH_q_fid`)

| Slice | World | Cells | F D/C (Disc, Ret) | Best Single | Best D/C (Disc, Ret) | Rel Gain |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: |
| `LOW_q_fid (LH+LL)` | `world_a_dynamics` | 100 | 0.01110 (0.800, 0.970) | `A_fair_coverage` | 0.01055 (0.780, 0.970) | +5.2% |
| `LOW_q_fid (LH+LL)` | `world_b_eos` | 100 | 0.00606 (0.450, 0.680) | `A_fair_coverage` | 0.00553 (0.430, 0.730) | +9.6% |
| `LOW_q_fid (LH+LL)` | `world_c_growth` | 100 | 0.00533 (0.410, 0.680) | `D_expert_grammar` | 0.00649 (0.530, 0.770) | -17.8% |
| `HIGH_q_fid (HH+HL)` | `world_a_dynamics` | 100 | 0.01222 (0.890, 0.960) | `A_fair_coverage` | 0.01322 (0.990, 1.000) | -7.6% |
| `HIGH_q_fid (HH+HL)` | `world_b_eos` | 100 | 0.01295 (0.990, 1.000) | `A_fair_coverage` | 0.01260 (0.970, 1.000) | +2.8% |
| `HIGH_q_fid (HH+HL)` | `world_c_growth` | 100 | 0.01201 (0.900, 0.920) | `A_fair_coverage` | 0.01216 (0.960, 0.980) | -1.2% |

## 4c. Fair Coverage Contrast (`F vs A_fair_coverage` & `F vs best(A..E)`)

| Slice | Cells | (W,S) | F vs A_cov D/C Diff (Rel) | F vs A_cov 95% CI | F vs A_cov p | F vs A_cov Disc Diff | F vs Best(A..E) D/C Diff (Rel) | F vs Best(A..E) 95% CI | F vs Best(A..E) p |
| :--- | ---: | ---: | :--- | :--- | :---: | ---: | :--- | :--- | :---: |
| `overall` | 600 | 15 | -0.00013 (-1.3%) | [-0.00050, 0.00022] | 0.4941 | -0.0333 | 0.00157 (+18.8%) | [0.00097, 0.00208] | 0.0016 |
| `LOW_q_fid (LH+LL)` | 300 | 15 | -0.00000 (-0.0%) | [-0.00066, 0.00066] | 0.9976 | -0.0200 | 0.00114 (+17.8%) | [0.00018, 0.00159] | 0.0450 |
| `HIGH_q_fid (HH+HL)` | 300 | 15 | -0.00027 (-2.1%) | [-0.00073, 0.00020] | 0.2897 | -0.0467 | 0.00201 (+19.4%) | [0.00130, 0.00268] | 0.0004 |
| `LOW_q_sel (HL+LL)` | 300 | 15 | -0.00015 (-1.5%) | [-0.00070, 0.00036] | 0.6099 | -0.0400 | 0.00150 (+17.5%) | [0.00056, 0.00236] | 0.0112 |
| `HIGH_q_sel (HH+LH)` | 300 | 15 | -0.00012 (-1.2%) | [-0.00073, 0.00051] | 0.7261 | -0.0267 | 0.00165 (+20.1%) | [0.00096, 0.00205] | 0.0010 |
| `LOW_q_id (low)` | 300 | 15 | -0.00031 (-3.1%) | [-0.00079, 0.00018] | 0.2517 | -0.0400 | 0.00231 (+31.6%) | [0.00115, 0.00331] | 0.0024 |
| `FULL_q_id (full)` | 300 | 15 | 0.00004 (+0.4%) | [-0.00046, 0.00049] | 0.8696 | -0.0267 | 0.00083 (+8.8%) | [0.00005, 0.00127] | 0.0566 |

