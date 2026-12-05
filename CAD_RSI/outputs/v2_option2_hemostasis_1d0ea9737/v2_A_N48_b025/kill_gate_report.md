# CAD-RSI Minimal Kill-Gate Experimental Report

- **Overall Verdict**: `KILL`
- **Generated (UTC)**: `2026-12-05T00:08:58.815434+00:00`
- **Total Runs**: `10080`
- **Elapsed Seconds**: `377.58s`
- **Budget Caps (Equal Across All Arms)**: `obs=48`, `evals=100`, `verifications=16`, `b0_share=0.25`

## 1. Global Integrity Gate
- **Status**: `PASS`
- **Total Provenance Violations**: `0`

## 2. Four Hard Kill-Gate Verdicts (Holm-Bonferroni Adjusted Before Classification)

| Kill Gate | Status | Primary Stat (Mean Diff / 95% CI) | Raw p | Holm p |
| :--- | :--- | :--- | :---: | :---: |
| `KG1_bidirectional_vs_best_single` | **KILL** | -0.0007 [-0.0010, -0.0003] (n=1440, p=0.0005) | 0.4928 | 1.0000 |
| `KG2_bad_prior_rejection_and_recovery` | **KILL** | 0.1671 [0.1522, 0.1815] (n=864, p=0.0005) | 0.0005 | 0.0020 |
| `KG3_anti_memorization_grammar_gate_ac` | **KILL** | -0.0006 [-0.0012, -0.0000] (n=360, p=0.0470) | 0.4283 | 1.0000 |
| `KG4_counterfactual_trajectory_gate_b` | **KILL** | -0.0052 [-0.0174, 0.0052] (n=288, p=0.5612) | 1.0000 | 1.0000 |

### Decisive Sub-Contrasts (KG2 / KG3 / KG4)
- **KG2 Coverage**: present=['correct_out_of_scope', 'outdated', 'wrong_plausible'] / required=['correct_out_of_scope', 'outdated', 'wrong_plausible']; Recovery F vs C: 0.3102 [0.2778, 0.3426] (n=864, p=0.0005); F Retention=0.5775, F Recovery=0.3495
- **KG3 Gate A (`D vs B`)**: -0.0006 [-0.0012, -0.0000] (n=360, p=0.0470) | **Gate A (`D vs A`)**: -0.0009 [-0.0015, -0.0003] (n=360, p=0.0085)
- **KG3 Gate C (`D vs A` Disc/Cost)**: 0.0002 [-0.0003, 0.0008] (n=360, p=0.4283) | **Gate C (`D vs A` Prim F1)**: -0.0127 [-0.0393, 0.0145] (n=288, p=0.3218)
- **KG4 Gate B (`F vs E` CF Adapt)**: -0.0052 [-0.0174, 0.0052] (n=288, p=0.5612) | **`F vs F_minus` CF Adapt**: 0.0000 [0.0000, 0.0000] (n=288, p=1.0000)
- **KG4 Gate B Replay & False Revision**: E_replay=0.0608, F_replay=0.0231, FalseRev(F - F_minus)=0.0000 [0.0000, 0.0000] (n=288, p=1.0000)

## 3. Seven-Arm Summary Across Four Separate Guarantee Accounts

| Arm | Runs | Retention | Discovery | Disc/Cost | Cert Rate | Cert FAR | Recovery | Rej Recall | Adopt Prec | FalseRev | Hist Pres | CF Adapt | GateC F1 | Avg Obs | Avg Evals | Avg Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_pure_data` | 1440 | 0.519 | 0.486 | 0.0061 | 0.348 | 0.007 | 0.448 | 0.000 | 1.000 | 0.000 | 0.562 | 0.050 | 0.526 | 48.0 | 27.6 | 80.8 |
| `B_formula_rag` | 1440 | 0.497 | 0.460 | 0.0058 | 0.326 | 0.005 | 0.406 | 0.000 | 0.500 | 0.000 | 0.576 | 0.051 | 0.512 | 48.0 | 27.6 | 80.4 |
| `C_static_constraints` | 1440 | 0.396 | 0.144 | 0.0019 | 0.105 | 0.004 | 0.039 | 0.000 | 0.467 | 0.000 | 0.642 | 0.000 | 0.000 | 48.0 | 22.3 | 78.5 |
| `D_expert_grammar` | 1440 | 0.531 | 0.481 | 0.0060 | 0.328 | 0.006 | 0.434 | 0.000 | 1.000 | 0.000 | 0.585 | 0.000 | 0.514 | 48.0 | 27.5 | 80.5 |
| `E_expert_trajectory` | 1440 | 0.492 | 0.431 | 0.0055 | 0.312 | 0.007 | 0.389 | 0.890 | 0.868 | 0.275 | 0.590 | 0.009 | 0.503 | 48.0 | 30.1 | 79.0 |
| `F_full_bidirectional` | 1440 | 0.622 | 0.392 | 0.0054 | 0.279 | 0.012 | 0.349 | 0.161 | 0.822 | 0.000 | 0.508 | 0.004 | 0.418 | 48.0 | 56.2 | 73.1 |
| `F_minus_trajectory` | 1440 | 0.622 | 0.392 | 0.0054 | 0.279 | 0.012 | 0.349 | 0.161 | 0.822 | 0.000 | 0.508 | 0.004 | 0.420 | 48.0 | 55.6 | 73.1 |

## 3b. Three-Layer Certification & Split Gate B Summary

| Arm | FAR_local | FAR_scope | FAR_global | Uncertifiable | Cert Prec | CF Model Adapt | CF Dialectical Adapt |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_pure_data` | 0.281 | 0.142 | 0.007 | 0.652 | 0.980 | 0.351 | 0.050 |
| `B_formula_rag` | 0.295 | 0.112 | 0.005 | 0.674 | 0.985 | 0.349 | 0.051 |
| `C_static_constraints` | 0.319 | 0.034 | 0.004 | 0.895 | 0.967 | 0.000 | 0.000 |
| `D_expert_grammar` | 0.287 | 0.133 | 0.006 | 0.672 | 0.983 | 0.410 | 0.000 |
| `E_expert_trajectory` | 0.319 | 0.110 | 0.007 | 0.688 | 0.978 | 0.394 | 0.009 |
| `F_full_bidirectional` | 0.336 | 0.103 | 0.012 | 0.722 | 0.958 | 0.248 | 0.004 |
| `F_minus_trajectory` | 0.340 | 0.103 | 0.012 | 0.722 | 0.958 | 0.248 | 0.004 |

## 4. Phase-Regime Breakdown (F vs Best Single-Sided Arm per Regime)

| Regime (`info|prior|q_id`) | Compl? | Best Single | Mean Diff | Rel Gain | 95% CI | Win? |
| :--- | :---: | :--- | ---: | ---: | :--- | :---: |
| `HH|correct_in_scope|full` | no | `E_expert_trajectory` | 0.00078 | 6.0% | [0.0002, 0.0014] | no |
| `HH|correct_in_scope|low` | no | `A_pure_data` | 0.00097 | 7.8% | [0.0006, 0.0013] | no |
| `HH|correct_out_of_scope|full` | yes | `E_expert_trajectory` | -0.00259 | -21.8% | [-0.0045, -0.0008] | no |
| `HH|correct_out_of_scope|low` | yes | `D_expert_grammar` | -0.00034 | -3.7% | [-0.0027, 0.0019] | no |
| `HH|incomplete|full` | yes | `E_expert_trajectory` | -0.00706 | -56.0% | [-0.0091, -0.0050] | no |
| `HH|incomplete|low` | yes | `A_pure_data` | -0.00321 | -36.1% | [-0.0055, -0.0009] | no |
| `HH|outdated|full` | yes | `E_expert_trajectory` | -0.00319 | -26.5% | [-0.0055, -0.0011] | no |
| `HH|outdated|low` | yes | `A_pure_data` | -0.00219 | -23.0% | [-0.0043, -0.0002] | no |
| `HH|wrong_plausible|full` | no | `A_pure_data` | -0.00403 | -32.6% | [-0.0064, -0.0017] | no |
| `HH|wrong_plausible|low` | no | `A_pure_data` | -0.00061 | -6.7% | [-0.0035, 0.0024] | no |
| `HL|correct_in_scope|full` | no | `C_static_constraints` | 0.00105 | 8.1% | [0.0005, 0.0016] | no |
| `HL|correct_in_scope|low` | no | `A_pure_data` | 0.00116 | 9.2% | [0.0008, 0.0015] | no |
| `HL|correct_out_of_scope|full` | yes | `D_expert_grammar` | -0.00192 | -16.6% | [-0.0041, 0.0000] | no |
| `HL|correct_out_of_scope|low` | yes | `D_expert_grammar` | -0.00012 | -1.3% | [-0.0025, 0.0022] | no |
| `HL|incomplete|full` | yes | `E_expert_trajectory` | -0.00724 | -57.7% | [-0.0092, -0.0053] | no |
| `HL|incomplete|low` | yes | `E_expert_trajectory` | 0.00052 | 6.7% | [-0.0018, 0.0028] | no |
| `HL|outdated|full` | yes | `E_expert_trajectory` | -0.00485 | -39.6% | [-0.0072, -0.0027] | no |
| `HL|outdated|low` | yes | `A_pure_data` | 0.00098 | 11.9% | [-0.0013, 0.0033] | no |
| `HL|wrong_plausible|full` | no | `B_formula_rag` | -0.00563 | -49.1% | [-0.0082, -0.0032] | no |
| `HL|wrong_plausible|low` | no | `D_expert_grammar` | 0.00065 | 9.5% | [-0.0017, 0.0031] | no |
| `LH|correct_in_scope|full` | no | `B_formula_rag` | -0.00033 | -12.0% | [-0.0028, 0.0021] | no |
| `LH|correct_in_scope|low` | no | `B_formula_rag` | -0.00093 | -22.9% | [-0.0039, 0.0022] | no |
| `LH|correct_out_of_scope|full` | yes | `D_expert_grammar` | -0.00204 | -100.0% | [-0.0037, -0.0007] | no |
| `LH|correct_out_of_scope|low` | yes | `B_formula_rag` | -0.00091 | -54.3% | [-0.0026, 0.0008] | no |
| `LH|incomplete|full` | yes | `A_pure_data` | -0.00170 | -66.0% | [-0.0032, -0.0004] | no |
| `LH|incomplete|low` | yes | `D_expert_grammar` | -0.00148 | -65.1% | [-0.0035, 0.0008] | no |
| `LH|outdated|full` | yes | `E_expert_trajectory` | -0.00126 | -38.8% | [-0.0036, 0.0008] | no |
| `LH|outdated|low` | yes | `A_pure_data` | -0.00115 | -36.5% | [-0.0039, 0.0016] | no |
| `LH|wrong_plausible|full` | no | `D_expert_grammar` | -0.00148 | -54.6% | [-0.0033, 0.0002] | no |
| `LH|wrong_plausible|low` | no | `B_formula_rag` | 0.00111 | 91.4% | [-0.0013, 0.0034] | no |
| `LL|correct_in_scope|full` | no | `D_expert_grammar` | 0.00136 | 31.2% | [-0.0017, 0.0045] | no |
| `LL|correct_in_scope|low` | no | `A_pure_data` | -0.00091 | -20.9% | [-0.0033, 0.0013] | no |
| `LL|correct_out_of_scope|full` | yes | `D_expert_grammar` | -0.00078 | -33.6% | [-0.0030, 0.0016] | no |
| `LL|correct_out_of_scope|low` | yes | `A_pure_data` | -0.00084 | -69.5% | [-0.0024, 0.0007] | no |
| `LL|incomplete|full` | yes | `D_expert_grammar` | -0.00153 | -49.7% | [-0.0037, 0.0007] | no |
| `LL|incomplete|low` | yes | `A_pure_data` | 0.00013 | 9.6% | [-0.0017, 0.0021] | no |
| `LL|outdated|full` | yes | `C_static_constraints` | 0.00055 | 42.0% | [-0.0013, 0.0024] | no |
| `LL|outdated|low` | yes | `A_pure_data` | -0.00156 | -45.4% | [-0.0034, 0.0000] | no |
| `LL|wrong_plausible|full` | no | `B_formula_rag` | -0.00095 | -71.3% | [-0.0024, 0.0005] | no |
| `LL|wrong_plausible|low` | no | `D_expert_grammar` | -0.00061 | -24.0% | [-0.0032, 0.0020] | no |

## 4b. Pre-Registered Orthogonal Phase Summary (Per-World + Nested-Best-Single Cluster Bootstrap)

| Slice | Cells | (W,S) Clusters | Best Single | Obs Diff | Rel Gain | Nested 95% CI (W,S) | IU Max-p (W,S) | Nested 95% CI (W,G,P) |
| :--- | ---: | ---: | :--- | ---: | ---: | :--- | :---: | :--- |
| `LOW_q_fid (LH+LL)` | 720 | 9 | `D_expert_grammar` | -0.00018 | -9.2% | [-0.00075, 0.00023] | 0.9336 | [-0.00081, 0.00025] |
| `HIGH_q_fid (HH+HL)` | 720 | 9 | `A_pure_data` | -0.00129 | -12.6% | [-0.00174, -0.00091] | 0.0469 | [-0.00233, -0.00041] |
| `LOW_q_sel (HL+LL)` | 720 | 9 | `D_expert_grammar` | -0.00053 | -8.8% | [-0.00103, -0.00021] | 0.6836 | [-0.00127, 0.00007] |
| `HIGH_q_sel (HH+LH)` | 720 | 9 | `A_pure_data` | -0.00095 | -15.4% | [-0.00136, -0.00060] | 0.2031 | [-0.00171, -0.00027] |
| `LOW_q_id (low)` | 720 | 9 | `A_pure_data` | 0.00004 | +0.7% | [-0.00076, 0.00055] | 0.9219 | [-0.00069, 0.00073] |
| `FULL_q_id (full)` | 720 | 9 | `D_expert_grammar` | -0.00160 | -23.3% | [-0.00203, -0.00124] | 0.0039 | [-0.00243, -0.00088] |

### Per-World Heterogeneity (`LOW_q_fid` vs `HIGH_q_fid`)

| Slice | World | Cells | F D/C (Disc, Ret) | Best Single | Best D/C (Disc, Ret) | Rel Gain |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: |
| `LOW_q_fid (LH+LL)` | `world_a_dynamics` | 240 | 0.00218 (0.146, 0.467) | `A_pure_data` | 0.00283 (0.208, 0.250) | -23.0% |
| `LOW_q_fid (LH+LL)` | `world_b_eos` | 240 | 0.00160 (0.113, 0.529) | `B_formula_rag` | 0.00269 (0.212, 0.279) | -40.5% |
| `LOW_q_fid (LH+LL)` | `world_c_growth` | 240 | 0.00158 (0.113, 0.300) | `D_expert_grammar` | 0.00101 (0.083, 0.175) | +56.3% |
| `HIGH_q_fid (HH+HL)` | `world_a_dynamics` | 240 | 0.00831 (0.600, 0.708) | `A_pure_data` | 0.01027 (0.804, 0.804) | -19.1% |
| `HIGH_q_fid (HH+HL)` | `world_b_eos` | 240 | 0.00990 (0.742, 0.925) | `A_pure_data` | 0.01069 (0.875, 0.883) | -7.4% |
| `HIGH_q_fid (HH+HL)` | `world_c_growth` | 240 | 0.00869 (0.637, 0.800) | `D_expert_grammar` | 0.01085 (0.892, 0.925) | -19.9% |

