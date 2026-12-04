# CAD-RSI Minimal Kill-Gate Experimental Report

- **Overall Verdict**: `KILL`
- **Generated (UTC)**: `2026-12-04T18:47:17.419289+00:00`
- **Total Runs**: `10080`
- **Elapsed Seconds**: `439.20s`
- **Budget Caps (Equal Across All Arms)**: `obs=48`, `evals=100`, `verifications=16`, `b0_share=0.25`

## 1. Global Integrity Gate
- **Status**: `PASS`
- **Total Provenance Violations**: `0`

## 2. Four Hard Kill-Gate Verdicts (Holm-Bonferroni Adjusted Before Classification)

| Kill Gate | Status | Primary Stat (Mean Diff / 95% CI) | Raw p | Holm p |
| :--- | :--- | :--- | :---: | :---: |
| `KG1_bidirectional_vs_best_single` | **KILL** | 0.0000 [-0.0004, 0.0004] (n=1440, p=0.9640) | 0.9461 | 1.0000 |
| `KG2_bad_prior_rejection_and_recovery` | **KILL** | 0.0743 [0.0637, 0.0855] (n=864, p=0.0010) | 0.0010 | 0.0040 |
| `KG3_anti_memorization_grammar_gate_ac` | **KILL** | -0.0006 [-0.0012, -0.0000] (n=360, p=0.0440) | 0.2368 | 0.7103 |
| `KG4_counterfactual_trajectory_gate_b` | **KILL** | -0.3617 [-0.4109, -0.3154] (n=288, p=0.0010) | 1.0000 | 1.0000 |

### Decisive Sub-Contrasts (KG2 / KG3 / KG4)
- **KG2 Coverage**: present=['correct_out_of_scope', 'outdated', 'wrong_plausible'] / required=['correct_out_of_scope', 'outdated', 'wrong_plausible']; Recovery F vs C: 0.3484 [0.3136, 0.3796] (n=864, p=0.0010); F Retention=0.5463, F Recovery=0.3877
- **KG3 Gate A (`D vs B`)**: -0.0006 [-0.0012, -0.0000] (n=360, p=0.0440) | **Gate A (`D vs A`)**: -0.0006 [-0.0013, -0.0000] (n=360, p=0.0460)
- **KG3 Gate C (`D vs A` Disc/Cost)**: 0.0003 [-0.0002, 0.0009] (n=360, p=0.2368) | **Gate C (`D vs A` Prim F1)**: -0.0195 [-0.0473, 0.0082] (n=288, p=0.1409)
- **KG4 Gate B (`F vs E` CF Adapt)**: -0.3617 [-0.4109, -0.3154] (n=288, p=0.0010) | **`F vs F_minus` CF Adapt**: 0.0000 [0.0000, 0.0000] (n=288, p=1.0000)
- **KG4 Gate B Replay & False Revision**: E_replay=0.0712, F_replay=0.0226, FalseRev(F - F_minus)=0.0000 [0.0000, 0.0000] (n=288, p=1.0000)

## 3. Seven-Arm Summary Across Four Separate Guarantee Accounts

| Arm | Runs | Retention | Discovery | Disc/Cost | Cert Rate | Cert FAR | Recovery | Rej Recall | Adopt Prec | FalseRev | Hist Pres | CF Adapt | GateC F1 | Avg Obs | Avg Evals | Avg Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_pure_data` | 1440 | 0.519 | 0.487 | 0.0061 | 0.781 | 0.306 | 0.449 | 0.000 | 1.000 | 0.000 | 0.592 | 0.371 | 0.528 | 48.0 | 27.6 | 80.8 |
| `B_formula_rag` | 1440 | 0.497 | 0.473 | 0.0059 | 0.768 | 0.311 | 0.425 | 0.000 | 0.500 | 0.000 | 0.605 | 0.381 | 0.517 | 48.0 | 27.6 | 80.4 |
| `C_static_constraints` | 1440 | 0.396 | 0.144 | 0.0019 | 0.460 | 0.319 | 0.039 | 0.000 | 0.467 | 0.000 | 0.642 | 0.000 | 0.000 | 48.0 | 22.3 | 78.5 |
| `D_expert_grammar` | 1440 | 0.531 | 0.490 | 0.0061 | 0.775 | 0.304 | 0.442 | 0.000 | 1.000 | 0.000 | 0.598 | 0.430 | 0.509 | 48.0 | 27.5 | 80.5 |
| `E_expert_trajectory` | 1440 | 0.492 | 0.443 | 0.0057 | 0.759 | 0.329 | 0.394 | 0.875 | 0.852 | 0.290 | 0.612 | 0.385 | 0.500 | 48.0 | 30.1 | 79.0 |
| `F_full_bidirectional` | 1440 | 0.594 | 0.429 | 0.0061 | 0.745 | 0.333 | 0.388 | 0.070 | 0.810 | 0.000 | 0.554 | 0.024 | 0.361 | 48.0 | 52.3 | 72.6 |
| `F_minus_trajectory` | 1440 | 0.594 | 0.429 | 0.0061 | 0.745 | 0.333 | 0.388 | 0.070 | 0.810 | 0.000 | 0.554 | 0.024 | 0.362 | 48.0 | 52.1 | 72.6 |

## 4. Phase-Regime Breakdown (F vs Best Single-Sided Arm per Regime)

| Regime (`info|prior|q_id`) | Compl? | Best Single | Mean Diff | Rel Gain | 95% CI | Win? |
| :--- | :---: | :--- | ---: | ---: | :--- | :---: |
| `HH|correct_in_scope|full` | no | `E_expert_trajectory` | 0.00045 | 3.5% | [-0.0000, 0.0009] | no |
| `HH|correct_in_scope|low` | no | `A_pure_data` | 0.00105 | 8.4% | [0.0007, 0.0014] | no |
| `HH|correct_out_of_scope|full` | yes | `E_expert_trajectory` | -0.00524 | -44.3% | [-0.0076, -0.0028] | no |
| `HH|correct_out_of_scope|low` | yes | `D_expert_grammar` | -0.00192 | -20.8% | [-0.0042, 0.0006] | no |
| `HH|incomplete|full` | yes | `E_expert_trajectory` | -0.00572 | -45.4% | [-0.0083, -0.0031] | no |
| `HH|incomplete|low` | yes | `A_pure_data` | -0.00258 | -29.0% | [-0.0055, 0.0004] | no |
| `HH|outdated|full` | yes | `E_expert_trajectory` | -0.00152 | -12.6% | [-0.0037, 0.0008] | no |
| `HH|outdated|low` | yes | `A_pure_data` | -0.00001 | -0.1% | [-0.0019, 0.0020] | no |
| `HH|wrong_plausible|full` | no | `A_pure_data` | -0.00434 | -35.1% | [-0.0068, -0.0017] | no |
| `HH|wrong_plausible|low` | no | `A_pure_data` | -0.00187 | -20.5% | [-0.0048, 0.0009] | no |
| `HL|correct_in_scope|full` | no | `C_static_constraints` | 0.00103 | 8.0% | [0.0006, 0.0015] | no |
| `HL|correct_in_scope|low` | no | `A_pure_data` | 0.00098 | 7.8% | [0.0007, 0.0013] | no |
| `HL|correct_out_of_scope|full` | yes | `E_expert_trajectory` | -0.00294 | -25.8% | [-0.0055, -0.0001] | no |
| `HL|correct_out_of_scope|low` | yes | `D_expert_grammar` | -0.00275 | -30.8% | [-0.0050, -0.0004] | no |
| `HL|incomplete|full` | yes | `E_expert_trajectory` | -0.00568 | -45.3% | [-0.0078, -0.0032] | no |
| `HL|incomplete|low` | yes | `E_expert_trajectory` | -0.00222 | -28.6% | [-0.0047, 0.0003] | no |
| `HL|outdated|full` | yes | `E_expert_trajectory` | -0.00188 | -15.3% | [-0.0042, 0.0002] | no |
| `HL|outdated|low` | yes | `A_pure_data` | 0.00122 | 14.6% | [-0.0011, 0.0036] | no |
| `HL|wrong_plausible|full` | no | `B_formula_rag` | -0.00418 | -36.4% | [-0.0071, -0.0015] | no |
| `HL|wrong_plausible|low` | no | `D_expert_grammar` | 0.00149 | 19.3% | [-0.0020, 0.0052] | no |
| `LH|correct_in_scope|full` | no | `E_expert_trajectory` | 0.00018 | 5.3% | [-0.0027, 0.0031] | no |
| `LH|correct_in_scope|low` | no | `B_formula_rag` | -0.00030 | -5.8% | [-0.0033, 0.0023] | no |
| `LH|correct_out_of_scope|full` | yes | `D_expert_grammar` | -0.00069 | -29.3% | [-0.0022, 0.0008] | no |
| `LH|correct_out_of_scope|low` | yes | `B_formula_rag` | 0.00050 | 24.3% | [-0.0016, 0.0027] | no |
| `LH|incomplete|full` | yes | `A_pure_data` | 0.00040 | 15.7% | [-0.0014, 0.0022] | no |
| `LH|incomplete|low` | yes | `D_expert_grammar` | 0.00081 | 31.0% | [-0.0017, 0.0033] | no |
| `LH|outdated|full` | yes | `E_expert_trajectory` | -0.00103 | -28.0% | [-0.0039, 0.0019] | no |
| `LH|outdated|low` | yes | `A_pure_data` | 0.00168 | 53.5% | [-0.0009, 0.0042] | no |
| `LH|wrong_plausible|full` | no | `B_formula_rag` | 0.00118 | 41.3% | [-0.0006, 0.0029] | no |
| `LH|wrong_plausible|low` | no | `B_formula_rag` | 0.00240 | 119.4% | [-0.0003, 0.0054] | no |
| `LL|correct_in_scope|full` | no | `D_expert_grammar` | 0.00231 | 53.0% | [-0.0004, 0.0053] | no |
| `LL|correct_in_scope|low` | no | `A_pure_data` | -0.00119 | -25.2% | [-0.0039, 0.0014] | no |
| `LL|correct_out_of_scope|full` | yes | `D_expert_grammar` | -0.00067 | -24.9% | [-0.0027, 0.0013] | no |
| `LL|correct_out_of_scope|low` | yes | `A_pure_data` | 0.00173 | 143.8% | [-0.0001, 0.0036] | no |
| `LL|incomplete|full` | yes | `D_expert_grammar` | -0.00104 | -27.0% | [-0.0037, 0.0019] | no |
| `LL|incomplete|low` | yes | `D_expert_grammar` | -0.00033 | -23.8% | [-0.0021, 0.0015] | no |
| `LL|outdated|full` | yes | `A_pure_data` | -0.00098 | -47.1% | [-0.0029, 0.0007] | no |
| `LL|outdated|low` | yes | `A_pure_data` | 0.00053 | 15.4% | [-0.0024, 0.0034] | no |
| `LL|wrong_plausible|full` | no | `A_pure_data` | 0.00072 | 52.9% | [-0.0010, 0.0026] | no |
| `LL|wrong_plausible|low` | no | `D_expert_grammar` | 0.00006 | 2.3% | [-0.0023, 0.0027] | no |

