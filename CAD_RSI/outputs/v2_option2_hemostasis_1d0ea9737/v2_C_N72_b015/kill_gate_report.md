# [SMOKE CHECK — NOT FULL KILL-GATE MATRIX] CAD-RSI Report

> **WARNING**: This artifact is a bounded smoke check covering a subset of seeds=[0, 1, 2], priors=['correct_in_scope', 'correct_out_of_scope', 'wrong_plausible', 'outdated', 'incomplete'], conditions=['HH', 'HL', 'LH', 'LL'], q_id=['low', 'full']. It CANNOT issue a full Kill-Gate `GO` decision.

- **Overall Verdict**: `INCOMPLETE_SMOKE`
- **Generated (UTC)**: `2026-12-05T00:13:19.651584+00:00`
- **Total Runs**: `2520`
- **Elapsed Seconds**: `143.09s`
- **Budget Caps (Equal Across All Arms)**: `obs=72`, `evals=120`, `verifications=16`, `b0_share=0.15`

## 1. Global Integrity Gate
- **Status**: `PASS`
- **Total Provenance Violations**: `0`

## 2. Four Hard Kill-Gate Verdicts (Holm-Bonferroni Adjusted Before Classification)

| Kill Gate | Status | Primary Stat (Mean Diff / 95% CI) | Raw p | Holm p |
| :--- | :--- | :--- | :---: | :---: |
| `KG1_bidirectional_vs_best_single` | **KILL** | -0.0005 [-0.0010, -0.0000] (n=360, p=0.0385) | 0.6652 | 1.0000 |
| `KG2_bad_prior_rejection_and_recovery` | **KILL** | 0.1667 [0.1389, 0.1937] (n=216, p=0.0005) | 0.0005 | 0.0020 |
| `KG3_anti_memorization_grammar_gate_ac` | **INCOMPLETE** | — [—, —] (n=0, p=1.0000) | 1.0000 | 1.0000 |
| `KG4_counterfactual_trajectory_gate_b` | **INCOMPLETE** | — [—, —] (n=0, p=1.0000) | 1.0000 | 1.0000 |

### Decisive Sub-Contrasts (KG2 / KG3 / KG4)
- **KG2 Coverage**: present=['correct_out_of_scope', 'outdated', 'wrong_plausible'] / required=['correct_out_of_scope', 'outdated', 'wrong_plausible']; Recovery F vs C: 0.3750 [0.3056, 0.4491] (n=216, p=0.0005); F Retention=0.6759, F Recovery=0.4074
- **KG3 Gate A (`D vs B`)**: — [—, —] (n=0, p=1.0000) | **Gate A (`D vs A`)**: — [—, —] (n=0, p=1.0000)
- **KG3 Gate C (`D vs A` Disc/Cost)**: — [—, —] (n=0, p=1.0000) | **Gate C (`D vs A` Prim F1)**: — [—, —] (n=0, p=1.0000)
- **KG4 Gate B (`F vs E` CF Adapt)**: — [—, —] (n=0, p=1.0000) | **`F vs F_minus` CF Adapt**: — [—, —] (n=0, p=1.0000)
- **KG4 Gate B Replay & False Revision**: E_replay=—, F_replay=—, FalseRev(F - F_minus)=— [—, —] (n=0, p=1.0000)

## 3. Seven-Arm Summary Across Four Separate Guarantee Accounts

| Arm | Runs | Retention | Discovery | Disc/Cost | Cert Rate | Cert FAR | Recovery | Rej Recall | Adopt Prec | FalseRev | Hist Pres | CF Adapt | GateC F1 | Avg Obs | Avg Evals | Avg Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_pure_data` | 360 | 0.575 | 0.536 | 0.0044 | 0.378 | 0.006 | 0.486 | 0.000 | 1.000 | 0.000 | 0.616 | — | — | 72.0 | 27.7 | 124.3 |
| `B_formula_rag` | 360 | 0.536 | 0.494 | 0.0040 | 0.350 | 0.006 | 0.421 | 0.000 | 0.467 | 0.000 | 0.635 | — | — | 72.0 | 27.6 | 124.4 |
| `C_static_constraints` | 360 | 0.469 | 0.131 | 0.0011 | 0.108 | 0.003 | 0.032 | 0.000 | 0.467 | 0.000 | 0.661 | — | — | 72.0 | 22.3 | 122.9 |
| `D_expert_grammar` | 360 | 0.544 | 0.469 | 0.0037 | 0.328 | 0.000 | 0.440 | 0.000 | 1.000 | 0.000 | 0.586 | — | — | 72.0 | 27.4 | 125.1 |
| `E_expert_trajectory` | 360 | 0.547 | 0.444 | 0.0036 | 0.319 | 0.006 | 0.389 | 0.892 | 0.865 | 0.249 | 0.635 | — | — | 72.0 | 30.1 | 123.2 |
| `F_full_bidirectional` | 360 | 0.694 | 0.436 | 0.0039 | 0.314 | 0.008 | 0.407 | 0.163 | 0.743 | 0.000 | 0.518 | — | — | 72.0 | 67.8 | 114.4 |
| `F_minus_trajectory` | 360 | 0.694 | 0.439 | 0.0039 | 0.314 | 0.008 | 0.412 | 0.163 | 0.743 | 0.000 | 0.518 | — | — | 72.0 | 67.2 | 114.4 |

## 3b. Three-Layer Certification & Split Gate B Summary

| Arm | FAR_local | FAR_scope | FAR_global | Uncertifiable | Cert Prec | CF Model Adapt | CF Dialectical Adapt |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_pure_data` | 0.281 | 0.136 | 0.006 | 0.622 | 0.985 | — | — |
| `B_formula_rag` | 0.306 | 0.100 | 0.006 | 0.650 | 0.984 | — | — |
| `C_static_constraints` | 0.369 | 0.036 | 0.003 | 0.892 | 0.974 | — | — |
| `D_expert_grammar` | 0.308 | 0.119 | 0.000 | 0.672 | 1.000 | — | — |
| `E_expert_trajectory` | 0.322 | 0.100 | 0.006 | 0.681 | 0.983 | — | — |
| `F_full_bidirectional` | 0.364 | 0.117 | 0.008 | 0.686 | 0.974 | — | — |
| `F_minus_trajectory` | 0.358 | 0.117 | 0.008 | 0.686 | 0.974 | — | — |

## 4. Phase-Regime Breakdown (F vs Best Single-Sided Arm per Regime)

| Regime (`info|prior|q_id`) | Compl? | Best Single | Mean Diff | Rel Gain | 95% CI | Win? |
| :--- | :---: | :--- | ---: | ---: | :--- | :---: |
| `HH|correct_in_scope|full` | no | `A_pure_data` | 0.00093 | 11.0% | [-0.0003, 0.0022] | no |
| `HH|correct_in_scope|low` | no | `A_pure_data` | 0.00047 | 5.9% | [0.0001, 0.0009] | no |
| `HH|correct_out_of_scope|full` | yes | `A_pure_data` | -0.00032 | -4.0% | [-0.0024, 0.0013] | no |
| `HH|correct_out_of_scope|low` | yes | `D_expert_grammar` | 0.00077 | 11.0% | [-0.0019, 0.0033] | no |
| `HH|incomplete|full` | yes | `A_pure_data` | -0.00479 | -59.0% | [-0.0081, -0.0010] | no |
| `HH|incomplete|low` | yes | `A_pure_data` | -0.00265 | -49.8% | [-0.0051, -0.0007] | no |
| `HH|outdated|full` | yes | `E_expert_trajectory` | -0.00234 | -26.2% | [-0.0059, 0.0005] | no |
| `HH|outdated|low` | yes | `A_pure_data` | -0.00140 | -19.9% | [-0.0040, 0.0006] | no |
| `HH|wrong_plausible|full` | no | `A_pure_data` | -0.00386 | -47.9% | [-0.0069, -0.0008] | no |
| `HH|wrong_plausible|low` | no | `A_pure_data` | -0.00027 | -4.8% | [-0.0048, 0.0045] | no |
| `HL|correct_in_scope|full` | no | `C_static_constraints` | 0.00119 | 14.0% | [0.0003, 0.0021] | no |
| `HL|correct_in_scope|low` | no | `A_pure_data` | 0.00067 | 8.4% | [0.0001, 0.0012] | no |
| `HL|correct_out_of_scope|full` | yes | `A_pure_data` | 0.00009 | 1.1% | [-0.0004, 0.0007] | no |
| `HL|correct_out_of_scope|low` | yes | `D_expert_grammar` | 0.00120 | 19.8% | [-0.0001, 0.0034] | no |
| `HL|incomplete|full` | yes | `A_pure_data` | -0.00537 | -66.6% | [-0.0075, -0.0027] | no |
| `HL|incomplete|low` | yes | `E_expert_trajectory` | 0.00081 | 14.8% | [-0.0005, 0.0028] | no |
| `HL|outdated|full` | yes | `E_expert_trajectory` | -0.00227 | -25.9% | [-0.0057, 0.0006] | no |
| `HL|outdated|low` | yes | `A_pure_data` | 0.00132 | 21.2% | [-0.0015, 0.0042] | no |
| `HL|wrong_plausible|full` | no | `B_formula_rag` | -0.00498 | -60.0% | [-0.0076, -0.0017] | no |
| `HL|wrong_plausible|low` | no | `D_expert_grammar` | -0.00015 | -3.3% | [-0.0044, 0.0046] | no |
| `LH|correct_in_scope|full` | no | `B_formula_rag` | -0.00163 | -31.9% | [-0.0058, 0.0027] | no |
| `LH|correct_in_scope|low` | no | `B_formula_rag` | -0.00033 | -9.5% | [-0.0045, 0.0041] | no |
| `LH|correct_out_of_scope|full` | yes | `E_expert_trajectory` | -0.00185 | -100.0% | [-0.0044, 0.0000] | no |
| `LH|correct_out_of_scope|low` | yes | `A_pure_data` | -0.00199 | -68.9% | [-0.0050, 0.0001] | no |
| `LH|incomplete|full` | yes | `A_pure_data` | -0.00292 | -69.7% | [-0.0058, -0.0000] | no |
| `LH|incomplete|low` | yes | `A_pure_data` | -0.00370 | -100.0% | [-0.0064, -0.0008] | no |
| `LH|outdated|full` | yes | `A_pure_data` | 0.00005 | 1.8% | [-0.0043, 0.0045] | no |
| `LH|outdated|low` | yes | `A_pure_data` | -0.00218 | -69.7% | [-0.0052, -0.0001] | no |
| `LH|wrong_plausible|full` | no | `B_formula_rag` | -0.00191 | -100.0% | [-0.0040, 0.0000] | no |
| `LH|wrong_plausible|low` | no | `D_expert_grammar` | -0.00090 | -50.0% | [-0.0037, 0.0018] | no |
| `LL|correct_in_scope|full` | no | `D_expert_grammar` | 0.00243 | 80.7% | [-0.0013, 0.0062] | no |
| `LL|correct_in_scope|low` | no | `B_formula_rag` | -0.00072 | -16.3% | [-0.0048, 0.0033] | no |
| `LL|correct_out_of_scope|full` | yes | `B_formula_rag` | -0.00093 | -50.0% | [-0.0039, 0.0020] | no |
| `LL|correct_out_of_scope|low` | yes | `A_pure_data` | 0.00101 | — | [0.0000, 0.0030] | no |
| `LL|incomplete|full` | yes | `A_pure_data` | -0.00182 | -63.2% | [-0.0054, 0.0021] | no |
| `LL|incomplete|low` | yes | `A_pure_data` | -0.00095 | -100.0% | [-0.0028, 0.0000] | no |
| `LL|outdated|full` | yes | `E_expert_trajectory` | 0.00016 | 9.2% | [-0.0025, 0.0030] | no |
| `LL|outdated|low` | yes | `A_pure_data` | -0.00108 | -51.3% | [-0.0043, 0.0021] | no |
| `LL|wrong_plausible|full` | no | `A_pure_data` | -0.00087 | -100.0% | [-0.0026, 0.0000] | no |
| `LL|wrong_plausible|low` | no | `D_expert_grammar` | -0.00099 | -100.0% | [-0.0030, 0.0000] | no |

## 4b. Pre-Registered Orthogonal Phase Summary (Per-World + Nested-Best-Single Cluster Bootstrap)

| Slice | Cells | (W,S) Clusters | Best Single | Obs Diff | Rel Gain | Nested 95% CI (W,S) | IU Max-p (W,S) | Nested 95% CI (W,G,P) |
| :--- | ---: | ---: | :--- | ---: | ---: | :--- | :---: | :--- |
| `LOW_q_fid (LH+LL)` | 180 | 9 | `A_pure_data` | -0.00039 | -21.7% | [-0.00124, 0.00019] | 0.9531 | [-0.00131, 0.00036] |
| `HIGH_q_fid (HH+HL)` | 180 | 9 | `A_pure_data` | -0.00063 | -9.1% | [-0.00142, 0.00004] | 0.9648 | [-0.00182, 0.00037] |
| `LOW_q_sel (HL+LL)` | 180 | 9 | `A_pure_data` | -0.00007 | -1.7% | [-0.00071, 0.00052] | 0.8516 | [-0.00090, 0.00060] |
| `HIGH_q_sel (HH+LH)` | 180 | 9 | `A_pure_data` | -0.00095 | -20.3% | [-0.00172, -0.00003] | 0.9492 | [-0.00209, 0.00007] |
| `LOW_q_id (low)` | 180 | 9 | `A_pure_data` | -0.00016 | -4.1% | [-0.00099, 0.00059] | 0.7578 | [-0.00108, 0.00057] |
| `FULL_q_id (full)` | 180 | 9 | `B_formula_rag` | -0.00087 | -18.2% | [-0.00212, 0.00017] | 0.5039 | [-0.00218, 0.00027] |

### Per-World Heterogeneity (`LOW_q_fid` vs `HIGH_q_fid`)

| Slice | World | Cells | F D/C (Disc, Ret) | Best Single | Best D/C (Disc, Ret) | Rel Gain |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: |
| `LOW_q_fid (LH+LL)` | `world_a_dynamics` | 60 | 0.00212 (0.217, 0.667) | `A_pure_data` | 0.00321 (0.367, 0.383) | -34.0% |
| `LOW_q_fid (LH+LL)` | `world_b_eos` | 60 | 0.00099 (0.117, 0.450) | `B_formula_rag` | 0.00192 (0.233, 0.250) | -48.6% |
| `LOW_q_fid (LH+LL)` | `world_c_growth` | 60 | 0.00116 (0.133, 0.317) | `D_expert_grammar` | 0.00093 (0.117, 0.217) | +25.4% |
| `HIGH_q_fid (HH+HL)` | `world_a_dynamics` | 60 | 0.00723 (0.800, 0.983) | `A_pure_data` | 0.00787 (0.950, 0.950) | -8.1% |
| `HIGH_q_fid (HH+HL)` | `world_b_eos` | 60 | 0.00472 (0.567, 0.850) | `A_pure_data` | 0.00678 (0.833, 0.833) | -30.3% |
| `HIGH_q_fid (HH+HL)` | `world_c_growth` | 60 | 0.00689 (0.783, 0.900) | `D_expert_grammar` | 0.00724 (0.933, 1.000) | -4.8% |

