# [SMOKE CHECK — NOT FULL KILL-GATE MATRIX] CAD-RSI Report

> **WARNING**: This artifact is a bounded smoke check covering a subset of seeds=[100, 101, 102, 103, 104], priors=['correct_in_scope', 'correct_out_of_scope', 'wrong_plausible', 'outdated', 'incomplete'], conditions=['HH', 'HL', 'LH', 'LL'], q_id=['low', 'full']. It CANNOT issue a full Kill-Gate `GO` decision.

- **Overall Verdict**: `INCOMPLETE_SMOKE`
- **Generated (UTC)**: `2026-12-05T02:02:14.215691+00:00`
- **Total Runs**: `4800`
- **Elapsed Seconds**: `377.12s`
- **Budget Caps (Equal Across All Arms)**: `obs=72`, `evals=120`, `verifications=12`, `b0_share=0.25`, `fit_loss=huber`, `b0_refit_top_k=3`

## 1. Global Integrity Gate
- **Status**: `PASS`
- **Total Provenance Violations**: `0`

## 2. Four Hard Kill-Gate Verdicts (Holm-Bonferroni Adjusted Before Classification)

| Kill Gate | Status | Primary Stat (Mean Diff / 95% CI) | Raw p | Holm p |
| :--- | :--- | :--- | :---: | :---: |
| `KG1_bidirectional_vs_best_single` | **KILL** | 0.0000 [-0.0002, 0.0003] (n=600, p=0.7848) | 0.7894 | 1.0000 |
| `KG2_bad_prior_rejection_and_recovery` | **GO** | 0.1685 [0.1463, 0.1917] (n=360, p=0.0002) | 0.0002 | 0.0008 |
| `KG3_anti_memorization_grammar_gate_ac` | **INCOMPLETE** | — [—, —] (n=0, p=1.0000) | 1.0000 | 1.0000 |
| `KG4_counterfactual_trajectory_gate_b` | **INCOMPLETE** | — [—, —] (n=0, p=1.0000) | 1.0000 | 1.0000 |

### Decisive Sub-Contrasts (KG2 / KG3 / KG4)
- **KG2 Coverage**: present=['correct_out_of_scope', 'outdated', 'wrong_plausible'] / required=['correct_out_of_scope', 'outdated', 'wrong_plausible']; Recovery F vs C: 0.7806 [0.7333, 0.8250] (n=360, p=0.0002); F Retention=0.9139, F Recovery=0.8333
- **KG3 Gate A (`D vs B`)**: — [—, —] (n=0, p=1.0000) | **Gate A (`D vs A`)**: — [—, —] (n=0, p=1.0000)
- **KG3 Gate C (`D vs A` Disc/Cost)**: — [—, —] (n=0, p=1.0000) | **Gate C (`D vs A` Prim F1)**: — [—, —] (n=0, p=1.0000)
- **KG4 Gate B (`F vs E` CF Adapt)**: — [—, —] (n=0, p=1.0000) | **`F vs F_minus` CF Adapt**: — [—, —] (n=0, p=1.0000)
- **KG4 Gate B Replay & False Revision**: E_replay=—, F_replay=—, FalseRev(F - F_minus)=— [—, —] (n=0, p=1.0000)

## 3. All-Arm Summary Across Four Separate Guarantee Accounts

| Arm | Runs | Retention | Discovery | Disc/Cost | Cert Rate | Cert FAR | Recovery | Rej Recall | Adopt Prec | FalseRev | Hist Pres | CF Adapt | GateC F1 | Avg Obs | Avg Evals | Avg Cost |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_pure_data` | 600 | 0.802 | 0.705 | 0.0058 | 0.398 | 0.008 | 0.644 | 0.000 | 1.000 | 0.000 | 0.715 | — | — | 72.0 | 27.7 | 123.8 |
| `B_formula_rag` | 600 | 0.795 | 0.668 | 0.0054 | 0.402 | 0.015 | 0.614 | 0.000 | 0.467 | 0.000 | 0.714 | — | — | 72.0 | 27.7 | 125.3 |
| `C_static_constraints` | 600 | 0.662 | 0.185 | 0.0016 | 0.108 | 0.005 | 0.053 | 0.000 | 0.467 | 0.000 | 0.751 | — | — | 72.0 | 22.3 | 123.0 |
| `D_expert_grammar` | 600 | 0.793 | 0.665 | 0.0053 | 0.367 | 0.010 | 0.672 | 0.000 | 1.000 | 0.000 | 0.676 | — | — | 72.0 | 27.5 | 125.6 |
| `E_expert_trajectory` | 600 | 0.743 | 0.602 | 0.0049 | 0.347 | 0.017 | 0.519 | 0.903 | 0.856 | 0.217 | 0.708 | — | — | 72.0 | 30.1 | 124.4 |
| `F_full_bidirectional` | 600 | 0.910 | 0.830 | 0.0073 | 0.520 | 0.003 | 0.833 | 0.174 | 0.763 | 0.000 | 0.789 | — | — | 72.0 | 68.1 | 114.4 |
| `F_minus_trajectory` | 600 | 0.910 | 0.830 | 0.0073 | 0.520 | 0.003 | 0.833 | 0.174 | 0.763 | 0.000 | 0.789 | — | — | 72.0 | 67.5 | 114.4 |
| `A_fair_coverage` | 600 | 0.943 | 0.857 | 0.0073 | 0.538 | 0.003 | 0.872 | 0.000 | 1.000 | 0.000 | 0.791 | — | — | 72.0 | 51.1 | 118.8 |

## 3b. Three-Layer Certification & Split Gate B Summary

| Arm | FAR_local | FAR_scope | FAR_global | Uncertifiable | Cert Prec | CF Model Adapt | CF Dialectical Adapt |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_pure_data` | 0.217 | 0.137 | 0.008 | 0.602 | 0.979 | — | — |
| `B_formula_rag` | 0.238 | 0.125 | 0.015 | 0.598 | 0.963 | — | — |
| `C_static_constraints` | 0.355 | 0.035 | 0.005 | 0.892 | 0.954 | — | — |
| `D_expert_grammar` | 0.238 | 0.137 | 0.010 | 0.633 | 0.973 | — | — |
| `E_expert_trajectory` | 0.278 | 0.123 | 0.017 | 0.653 | 0.952 | — | — |
| `F_full_bidirectional` | 0.112 | 0.192 | 0.003 | 0.480 | 0.994 | — | — |
| `F_minus_trajectory` | 0.112 | 0.192 | 0.003 | 0.480 | 0.994 | — | — |
| `A_fair_coverage` | 0.107 | 0.200 | 0.003 | 0.462 | 0.994 | — | — |

## 4. Phase-Regime Breakdown (F vs Best Single-Sided Arm per Regime)

| Regime (`info\|prior\|q_id`) | Compl? | Best Single | Mean Diff | Rel Gain | 95% CI | Raw p | Holm p (All) | Win? |
| :--- | :---: | :--- | ---: | ---: | :--- | :---: | :---: | :---: |
| `HH\|correct_in_scope\|full` | no | `A_fair_coverage` | 0.00036 | 4.3% | [-0.0002, 0.0009] | 0.3183 | 1.0000 | no |
| `HH\|correct_in_scope\|low` | no | `A_fair_coverage` | 0.00025 | 3.0% | [-0.0001, 0.0006] | 0.1774 | 1.0000 | no |
| `HH\|correct_out_of_scope\|full` | yes | `A_fair_coverage` | -0.00001 | -0.1% | [-0.0004, 0.0004] | 1.0000 | 1.0000 | no |
| `HH\|correct_out_of_scope\|low` | yes | `A_fair_coverage` | -0.00014 | -1.6% | [-0.0003, 0.0000] | 1.0000 | 1.0000 | no |
| `HH\|incomplete\|full` | yes | `A_fair_coverage` | 0.00006 | 0.7% | [-0.0005, 0.0004] | 0.7964 | 1.0000 | no |
| `HH\|incomplete\|low` | yes | `A_fair_coverage` | -0.00030 | -3.5% | [-0.0006, 0.0000] | 1.0000 | 1.0000 | no |
| `HH\|outdated\|full` | yes | `E_expert_trajectory` | -0.00043 | -4.8% | [-0.0014, 0.0005] | 1.0000 | 1.0000 | no |
| `HH\|outdated\|low` | yes | `A_fair_coverage` | -0.00028 | -3.3% | [-0.0006, 0.0000] | 1.0000 | 1.0000 | no |
| `HH\|wrong_plausible\|full` | no | `A_fair_coverage` | 0.00099 | 11.9% | [0.0004, 0.0016] | 0.0120 | 0.4559 | no |
| `HH\|wrong_plausible\|low` | no | `A_fair_coverage` | 0.00110 | 13.0% | [-0.0008, 0.0025] | 0.2547 | 1.0000 | no |
| `HL\|correct_in_scope\|full` | no | `C_static_constraints` | 0.00130 | 15.3% | [0.0006, 0.0018] | 0.0032 | 0.1248 | no |
| `HL\|correct_in_scope\|low` | no | `A_fair_coverage` | 0.00102 | 12.4% | [0.0006, 0.0015] | 0.0006 | 0.0240 | YES |
| `HL\|correct_out_of_scope\|full` | yes | `A_fair_coverage` | 0.00036 | 4.3% | [0.0000, 0.0007] | 0.0888 | 1.0000 | no |
| `HL\|correct_out_of_scope\|low` | yes | `A_fair_coverage` | -0.00008 | -0.9% | [-0.0003, 0.0002] | 1.0000 | 1.0000 | no |
| `HL\|incomplete\|full` | yes | `A_fair_coverage` | -0.00034 | -4.0% | [-0.0007, -0.0000] | 1.0000 | 1.0000 | no |
| `HL\|incomplete\|low` | yes | `A_fair_coverage` | -0.00019 | -2.2% | [-0.0005, 0.0001] | 1.0000 | 1.0000 | no |
| `HL\|outdated\|full` | yes | `A_fair_coverage` | -0.00012 | -1.4% | [-0.0008, 0.0003] | 1.0000 | 1.0000 | no |
| `HL\|outdated\|low` | yes | `A_fair_coverage` | 0.00003 | 0.4% | [-0.0002, 0.0003] | 0.8316 | 1.0000 | no |
| `HL\|wrong_plausible\|full` | no | `A_fair_coverage` | 0.00058 | 7.2% | [-0.0012, 0.0026] | 0.5335 | 1.0000 | no |
| `HL\|wrong_plausible\|low` | no | `A_fair_coverage` | -0.00007 | -0.8% | [-0.0020, 0.0015] | 1.0000 | 1.0000 | no |
| `LH\|correct_in_scope\|full` | no | `A_fair_coverage` | -0.00093 | -15.3% | [-0.0024, -0.0000] | 1.0000 | 1.0000 | no |
| `LH\|correct_in_scope\|low` | no | `A_pure_data` | -0.00053 | -9.4% | [-0.0023, 0.0007] | 1.0000 | 1.0000 | no |
| `LH\|correct_out_of_scope\|full` | yes | `D_expert_grammar` | 0.00006 | 1.0% | [-0.0028, 0.0021] | 0.9808 | 1.0000 | no |
| `LH\|correct_out_of_scope\|low` | yes | `D_expert_grammar` | 0.00128 | 32.7% | [-0.0014, 0.0027] | 0.3319 | 1.0000 | no |
| `LH\|incomplete\|full` | yes | `A_fair_coverage` | -0.00069 | -10.2% | [-0.0020, 0.0002] | 1.0000 | 1.0000 | no |
| `LH\|incomplete\|low` | yes | `A_fair_coverage` | 0.00125 | 24.2% | [-0.0009, 0.0022] | 0.2384 | 1.0000 | no |
| `LH\|outdated\|full` | yes | `A_fair_coverage` | -0.00056 | -7.1% | [-0.0021, 0.0002] | 1.0000 | 1.0000 | no |
| `LH\|outdated\|low` | yes | `A_fair_coverage` | -0.00043 | -5.0% | [-0.0016, 0.0003] | 1.0000 | 1.0000 | no |
| `LH\|wrong_plausible\|full` | no | `A_fair_coverage` | -0.00128 | -17.4% | [-0.0037, 0.0004] | 1.0000 | 1.0000 | no |
| `LH\|wrong_plausible\|low` | no | `A_fair_coverage` | 0.00007 | 1.0% | [-0.0020, 0.0020] | 0.9778 | 1.0000 | no |
| `LL\|correct_in_scope\|full` | no | `A_pure_data` | -0.00265 | -38.6% | [-0.0048, -0.0007] | 1.0000 | 1.0000 | no |
| `LL\|correct_in_scope\|low` | no | `B_formula_rag` | -0.00031 | -5.2% | [-0.0028, 0.0008] | 1.0000 | 1.0000 | no |
| `LL\|correct_out_of_scope\|full` | yes | `A_fair_coverage` | -0.00104 | -16.0% | [-0.0030, 0.0005] | 1.0000 | 1.0000 | no |
| `LL\|correct_out_of_scope\|low` | yes | `B_formula_rag` | -0.00019 | -3.6% | [-0.0026, 0.0005] | 1.0000 | 1.0000 | no |
| `LL\|incomplete\|full` | yes | `B_formula_rag` | 0.00073 | 11.4% | [-0.0014, 0.0016] | 0.4993 | 1.0000 | no |
| `LL\|incomplete\|low` | yes | `A_fair_coverage` | -0.00111 | -15.3% | [-0.0028, 0.0001] | 1.0000 | 1.0000 | no |
| `LL\|outdated\|full` | yes | `A_fair_coverage` | -0.00089 | -11.6% | [-0.0032, 0.0009] | 1.0000 | 1.0000 | no |
| `LL\|outdated\|low` | yes | `A_fair_coverage` | -0.00120 | -17.5% | [-0.0033, 0.0006] | 1.0000 | 1.0000 | no |
| `LL\|wrong_plausible\|full` | no | `A_fair_coverage` | -0.00057 | -9.5% | [-0.0030, 0.0013] | 1.0000 | 1.0000 | no |
| `LL\|wrong_plausible\|low` | no | `A_fair_coverage` | -0.00010 | -2.1% | [-0.0025, 0.0021] | 1.0000 | 1.0000 | no |

## 4b. Pre-Registered Orthogonal Phase Summary (Per-World + Nested-Best-Single Cluster Bootstrap)

| Slice | Cells | (W,S) Clusters | Best Single | Obs Diff | Rel Gain | Nested 95% CI (W,S) | IU Max-p (W,S) | Nested 95% CI (W,G,P) |
| :--- | ---: | ---: | :--- | ---: | ---: | :--- | :---: | :--- |
| `LOW_q_fid (LH+LL)` | 300 | 15 | `A_fair_coverage` | -0.00016 | -2.6% | [-0.00063, 0.00029] | 0.5149 | [-0.00067, 0.00037] |
| `HIGH_q_fid (HH+HL)` | 300 | 15 | `A_fair_coverage` | 0.00022 | +2.7% | [0.00004, 0.00040] | 0.0434 | [-0.00002, 0.00049] |
| `LOW_q_sel (HL+LL)` | 300 | 15 | `A_fair_coverage` | -0.00005 | -0.7% | [-0.00042, 0.00030] | 0.7966 | [-0.00040, 0.00027] |
| `HIGH_q_sel (HH+LH)` | 300 | 15 | `A_fair_coverage` | 0.00011 | +1.6% | [-0.00019, 0.00040] | 0.4739 | [-0.00014, 0.00038] |
| `LOW_q_id (low)` | 300 | 15 | `A_fair_coverage` | 0.00020 | +2.8% | [-0.00007, 0.00045] | 0.1640 | [-0.00015, 0.00057] |
| `FULL_q_id (full)` | 300 | 15 | `A_fair_coverage` | -0.00014 | -1.8% | [-0.00061, 0.00032] | 0.5987 | [-0.00058, 0.00032] |

### Per-World Heterogeneity (`LOW_q_fid` vs `HIGH_q_fid`)

| Slice | World | Cells | F D/C (Disc, Ret) | Best Single | Best D/C (Disc, Ret) | Rel Gain |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: |
| `LOW_q_fid (LH+LL)` | `world_a_dynamics` | 100 | 0.00883 (0.960, 1.000) | `A_fair_coverage` | 0.00829 (0.940, 1.000) | +6.5% |
| `LOW_q_fid (LH+LL)` | `world_b_eos` | 100 | 0.00477 (0.560, 0.730) | `A_fair_coverage` | 0.00492 (0.590, 0.810) | -3.1% |
| `LOW_q_fid (LH+LL)` | `world_c_growth` | 100 | 0.00419 (0.500, 0.750) | `A_fair_coverage` | 0.00505 (0.620, 0.850) | -17.1% |
| `HIGH_q_fid (HH+HL)` | `world_a_dynamics` | 100 | 0.00897 (0.980, 1.000) | `A_fair_coverage` | 0.00871 (1.000, 1.000) | +3.0% |
| `HIGH_q_fid (HH+HL)` | `world_b_eos` | 100 | 0.00839 (1.000, 1.000) | `A_fair_coverage` | 0.00844 (1.000, 1.000) | -0.6% |
| `HIGH_q_fid (HH+HL)` | `world_c_growth` | 100 | 0.00860 (0.980, 0.980) | `A_fair_coverage` | 0.00815 (0.990, 1.000) | +5.6% |

## 4c. Fair Coverage Contrast (`F vs A_fair_coverage` & `F vs best(A..E)`)

| Slice | Cells | (W,S) | F vs A_cov D/C Diff (Rel) | F vs A_cov 95% CI | F vs A_cov p | F vs A_cov Disc Diff | F vs Best(A..E) D/C Diff (Rel) | F vs Best(A..E) 95% CI | F vs Best(A..E) p |
| :--- | ---: | ---: | :--- | :--- | :---: | ---: | :--- | :--- | :---: |
| `overall` | 600 | 15 | 0.00003 (+0.5%) | [-0.00020, 0.00027] | 0.7908 | -0.0267 | 0.00148 (+25.4%) | [0.00124, 0.00171] | 0.0004 |
| `LOW_q_fid (LH+LL)` | 300 | 15 | -0.00016 (-2.6%) | [-0.00062, 0.00030] | 0.5235 | -0.0433 | 0.00104 (+21.2%) | [0.00068, 0.00142] | 0.0006 |
| `HIGH_q_fid (HH+HL)` | 300 | 15 | 0.00022 (+2.7%) | [0.00004, 0.00040] | 0.0368 | -0.0100 | 0.00192 (+28.5%) | [0.00149, 0.00226] | 0.0004 |
| `LOW_q_sel (HL+LL)` | 300 | 15 | -0.00005 (-0.7%) | [-0.00043, 0.00030] | 0.8046 | -0.0433 | 0.00118 (+19.9%) | [0.00085, 0.00149] | 0.0004 |
| `HIGH_q_sel (HH+LH)` | 300 | 15 | 0.00011 (+1.6%) | [-0.00019, 0.00039] | 0.4699 | -0.0100 | 0.00177 (+31.2%) | [0.00133, 0.00205] | 0.0004 |
| `LOW_q_id (low)` | 300 | 15 | 0.00020 (+2.8%) | [-0.00006, 0.00045] | 0.1600 | -0.0067 | 0.00223 (+44.5%) | [0.00162, 0.00280] | 0.0004 |
| `FULL_q_id (full)` | 300 | 15 | -0.00014 (-1.8%) | [-0.00060, 0.00030] | 0.5973 | -0.0467 | 0.00073 (+11.0%) | [0.00031, 0.00111] | 0.0066 |

