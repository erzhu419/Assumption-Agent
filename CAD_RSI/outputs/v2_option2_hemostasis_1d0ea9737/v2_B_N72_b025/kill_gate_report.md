# [SMOKE CHECK — NOT FULL KILL-GATE MATRIX] CAD-RSI Report

> **WARNING**: This artifact is a bounded smoke check covering a subset of seeds=[0, 1, 2], priors=['correct_in_scope', 'correct_out_of_scope', 'wrong_plausible', 'outdated', 'incomplete'], conditions=['HH', 'HL', 'LH', 'LL'], q_id=['low', 'full']. It CANNOT issue a full Kill-Gate `GO` decision.

- **Overall Verdict**: `INCOMPLETE_SMOKE`
- **Generated (UTC)**: `2026-12-05T00:11:02.001369+00:00`
- **Total Runs**: `2520`
- **Elapsed Seconds**: `128.52s`
- **Budget Caps (Equal Across All Arms)**: `obs=72`, `evals=120`, `verifications=16`, `b0_share=0.25`

## 1. Global Integrity Gate
- **Status**: `PASS`
- **Total Provenance Violations**: `0`

## 2. Four Hard Kill-Gate Verdicts (Holm-Bonferroni Adjusted Before Classification)

| Kill Gate | Status | Primary Stat (Mean Diff / 95% CI) | Raw p | Holm p |
| :--- | :--- | :--- | :---: | :---: |
| `KG1_bidirectional_vs_best_single` | **REGIME_CONDITIONAL** | 0.0003 [-0.0002, 0.0008] (n=360, p=0.2764) | 0.2774 | 0.8321 |
| `KG2_bad_prior_rejection_and_recovery` | **KILL** | 0.1651 [0.1373, 0.1929] (n=216, p=0.0005) | 0.0005 | 0.0020 |
| `KG3_anti_memorization_grammar_gate_ac` | **INCOMPLETE** | — [—, —] (n=0, p=1.0000) | 1.0000 | 1.0000 |
| `KG4_counterfactual_trajectory_gate_b` | **INCOMPLETE** | — [—, —] (n=0, p=1.0000) | 1.0000 | 1.0000 |

### Decisive Sub-Contrasts (KG2 / KG3 / KG4)
- **KG2 Coverage**: present=['correct_out_of_scope', 'outdated', 'wrong_plausible'] / required=['correct_out_of_scope', 'outdated', 'wrong_plausible']; Recovery F vs C: 0.4537 [0.3843, 0.5231] (n=216, p=0.0005); F Retention=0.6991, F Recovery=0.4861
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
| `F_full_bidirectional` | 360 | 0.731 | 0.514 | 0.0046 | 0.383 | 0.006 | 0.486 | 0.159 | 0.745 | 0.000 | 0.624 | — | — | 72.0 | 65.2 | 113.4 |
| `F_minus_trajectory` | 360 | 0.731 | 0.514 | 0.0046 | 0.383 | 0.006 | 0.486 | 0.159 | 0.745 | 0.000 | 0.624 | — | — | 72.0 | 64.6 | 113.4 |

## 3b. Three-Layer Certification & Split Gate B Summary

| Arm | FAR_local | FAR_scope | FAR_global | Uncertifiable | Cert Prec | CF Model Adapt | CF Dialectical Adapt |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_pure_data` | 0.281 | 0.136 | 0.006 | 0.622 | 0.985 | — | — |
| `B_formula_rag` | 0.306 | 0.100 | 0.006 | 0.650 | 0.984 | — | — |
| `C_static_constraints` | 0.369 | 0.036 | 0.003 | 0.892 | 0.974 | — | — |
| `D_expert_grammar` | 0.308 | 0.119 | 0.000 | 0.672 | 1.000 | — | — |
| `E_expert_trajectory` | 0.322 | 0.100 | 0.006 | 0.681 | 0.983 | — | — |
| `F_full_bidirectional` | 0.297 | 0.122 | 0.006 | 0.617 | 0.986 | — | — |
| `F_minus_trajectory` | 0.297 | 0.122 | 0.006 | 0.617 | 0.986 | — | — |

## 4. Phase-Regime Breakdown (F vs Best Single-Sided Arm per Regime)

| Regime (`info|prior|q_id`) | Compl? | Best Single | Mean Diff | Rel Gain | 95% CI | Win? |
| :--- | :---: | :--- | ---: | ---: | :--- | :---: |
| `HH|correct_in_scope|full` | no | `A_pure_data` | 0.00085 | 10.0% | [-0.0002, 0.0020] | no |
| `HH|correct_in_scope|low` | no | `A_pure_data` | 0.00061 | 7.6% | [0.0002, 0.0010] | no |
| `HH|correct_out_of_scope|full` | yes | `A_pure_data` | 0.00062 | 7.7% | [-0.0001, 0.0014] | no |
| `HH|correct_out_of_scope|low` | yes | `D_expert_grammar` | 0.00180 | 25.9% | [0.0005, 0.0037] | YES |
| `HH|incomplete|full` | yes | `A_pure_data` | -0.00227 | -27.9% | [-0.0059, 0.0009] | no |
| `HH|incomplete|low` | yes | `A_pure_data` | 0.00098 | 18.5% | [-0.0002, 0.0029] | no |
| `HH|outdated|full` | yes | `E_expert_trajectory` | -0.00228 | -25.5% | [-0.0058, 0.0006] | no |
| `HH|outdated|low` | yes | `A_pure_data` | 0.00051 | 7.3% | [-0.0022, 0.0031] | no |
| `HH|wrong_plausible|full` | no | `A_pure_data` | -0.00253 | -31.3% | [-0.0059, 0.0007] | no |
| `HH|wrong_plausible|low` | no | `A_pure_data` | 0.00272 | 48.6% | [-0.0022, 0.0070] | no |
| `HL|correct_in_scope|full` | no | `C_static_constraints` | 0.00108 | 12.7% | [0.0003, 0.0019] | YES |
| `HL|correct_in_scope|low` | no | `A_pure_data` | 0.00080 | 10.1% | [0.0002, 0.0014] | YES |
| `HL|correct_out_of_scope|full` | yes | `A_pure_data` | 0.00026 | 3.2% | [-0.0002, 0.0008] | no |
| `HL|correct_out_of_scope|low` | yes | `D_expert_grammar` | 0.00239 | 39.4% | [0.0003, 0.0053] | YES |
| `HL|incomplete|full` | yes | `A_pure_data` | -0.00077 | -9.5% | [-0.0029, 0.0006] | no |
| `HL|incomplete|low` | yes | `E_expert_trajectory` | 0.00197 | 36.2% | [-0.0013, 0.0055] | no |
| `HL|outdated|full` | yes | `E_expert_trajectory` | -0.00123 | -14.0% | [-0.0039, 0.0008] | no |
| `HL|outdated|low` | yes | `A_pure_data` | 0.00050 | 8.0% | [-0.0023, 0.0034] | no |
| `HL|wrong_plausible|full` | no | `B_formula_rag` | -0.00252 | -30.4% | [-0.0059, 0.0007] | no |
| `HL|wrong_plausible|low` | no | `D_expert_grammar` | 0.00341 | 74.5% | [0.0012, 0.0062] | YES |
| `LH|correct_in_scope|full` | no | `B_formula_rag` | -0.00046 | -9.0% | [-0.0062, 0.0051] | no |
| `LH|correct_in_scope|low` | no | `B_formula_rag` | -0.00025 | -7.0% | [-0.0044, 0.0043] | no |
| `LH|correct_out_of_scope|full` | yes | `E_expert_trajectory` | -0.00082 | -44.0% | [-0.0038, 0.0023] | no |
| `LH|correct_out_of_scope|low` | yes | `A_pure_data` | -0.00289 | -100.0% | [-0.0058, -0.0008] | no |
| `LH|incomplete|full` | yes | `A_pure_data` | -0.00296 | -70.7% | [-0.0058, -0.0002] | no |
| `LH|incomplete|low` | yes | `A_pure_data` | -0.00370 | -100.0% | [-0.0064, -0.0008] | no |
| `LH|outdated|full` | yes | `A_pure_data` | 0.00012 | 4.4% | [-0.0043, 0.0046] | no |
| `LH|outdated|low` | yes | `A_pure_data` | -0.00110 | -35.2% | [-0.0043, 0.0021] | no |
| `LH|wrong_plausible|full` | no | `B_formula_rag` | -0.00191 | -100.0% | [-0.0040, 0.0000] | no |
| `LH|wrong_plausible|low` | no | `D_expert_grammar` | -0.00087 | -48.5% | [-0.0037, 0.0019] | no |
| `LL|correct_in_scope|full` | no | `D_expert_grammar` | 0.00046 | 15.2% | [-0.0026, 0.0037] | no |
| `LL|correct_in_scope|low` | no | `B_formula_rag` | -0.00153 | -34.4% | [-0.0052, 0.0023] | no |
| `LL|correct_out_of_scope|full` | yes | `B_formula_rag` | -0.00186 | -100.0% | [-0.0045, 0.0000] | no |
| `LL|correct_out_of_scope|low` | yes | `A_pure_data` | 0.00104 | — | [0.0000, 0.0031] | no |
| `LL|incomplete|full` | yes | `A_pure_data` | -0.00288 | -100.0% | [-0.0058, 0.0000] | no |
| `LL|incomplete|low` | yes | `A_pure_data` | -0.00004 | -4.1% | [-0.0028, 0.0027] | no |
| `LL|outdated|full` | yes | `E_expert_trajectory` | 0.00120 | 69.7% | [0.0000, 0.0033] | no |
| `LL|outdated|low` | yes | `A_pure_data` | -0.00107 | -50.8% | [-0.0043, 0.0021] | no |
| `LL|wrong_plausible|full` | no | `A_pure_data` | 0.00009 | 10.4% | [-0.0025, 0.0029] | no |
| `LL|wrong_plausible|low` | no | `D_expert_grammar` | 0.00120 | 120.7% | [-0.0020, 0.0045] | no |

## 4b. Pre-Registered Orthogonal Phase Summary (Per-World + Nested-Best-Single Cluster Bootstrap)

| Slice | Cells | (W,S) Clusters | Best Single | Obs Diff | Rel Gain | Nested 95% CI (W,S) | IU Max-p (W,S) | Nested 95% CI (W,G,P) |
| :--- | ---: | ---: | :--- | ---: | ---: | :--- | :---: | :--- |
| `LOW_q_fid (LH+LL)` | 180 | 9 | `A_pure_data` | -0.00025 | -13.7% | [-0.00123, 0.00049] | 0.6719 | [-0.00123, 0.00050] |
| `HIGH_q_fid (HH+HL)` | 180 | 9 | `A_pure_data` | 0.00077 | +11.1% | [-0.00033, 0.00166] | 0.2305 | [-0.00041, 0.00168] |
| `LOW_q_sel (HL+LL)` | 180 | 9 | `A_pure_data` | 0.00062 | +15.3% | [-0.00019, 0.00128] | 0.1953 | [-0.00009, 0.00108] |
| `HIGH_q_sel (HH+LH)` | 180 | 9 | `A_pure_data` | -0.00010 | -2.1% | [-0.00103, 0.00077] | 0.8438 | [-0.00106, 0.00081] |
| `LOW_q_id (low)` | 180 | 9 | `A_pure_data` | 0.00072 | +18.2% | [-0.00010, 0.00148] | 0.1641 | [-0.00025, 0.00149] |
| `FULL_q_id (full)` | 180 | 9 | `B_formula_rag` | -0.00021 | -4.4% | [-0.00151, 0.00084] | 0.7773 | [-0.00145, 0.00085] |

### Per-World Heterogeneity (`LOW_q_fid` vs `HIGH_q_fid`)

| Slice | World | Cells | F D/C (Disc, Ret) | Best Single | Best D/C (Disc, Ret) | Rel Gain |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: |
| `LOW_q_fid (LH+LL)` | `world_a_dynamics` | 60 | 0.00177 (0.183, 0.550) | `A_pure_data` | 0.00321 (0.367, 0.383) | -44.8% |
| `LOW_q_fid (LH+LL)` | `world_b_eos` | 60 | 0.00138 (0.150, 0.367) | `B_formula_rag` | 0.00192 (0.233, 0.250) | -28.0% |
| `LOW_q_fid (LH+LL)` | `world_c_growth` | 60 | 0.00155 (0.167, 0.500) | `D_expert_grammar` | 0.00093 (0.117, 0.217) | +67.1% |
| `HIGH_q_fid (HH+HL)` | `world_a_dynamics` | 60 | 0.00925 (1.000, 1.000) | `A_pure_data` | 0.00787 (0.950, 0.950) | +17.5% |
| `HIGH_q_fid (HH+HL)` | `world_b_eos` | 60 | 0.00536 (0.633, 0.983) | `A_pure_data` | 0.00678 (0.833, 0.833) | -20.9% |
| `HIGH_q_fid (HH+HL)` | `world_c_growth` | 60 | 0.00842 (0.950, 0.983) | `D_expert_grammar` | 0.00724 (0.933, 1.000) | +16.2% |

