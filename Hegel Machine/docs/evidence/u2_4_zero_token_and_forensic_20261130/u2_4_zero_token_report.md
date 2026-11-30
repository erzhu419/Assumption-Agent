# Stage U2.4 Zero-Token Validation — Unified NLL/MDL + Retrospective Dialectical Abstraction

- **Generated (UTC)**: `2026-11-30T14:21:38.489676+00:00`
- **Worlds**: `32` neutral-ID worlds; live paid LLM calls: `0`
- **Strata/subcases**: `{"u24_a_sparse_concept_roundtrip::sparse_roundtrip": 8, "u24_b_multitask_higher_order_reuse::multitask_reuse": 8, "u24_c_early_vs_late_identifiable_abstraction::early_identifiable": 4, "u24_c_early_vs_late_identifiable_abstraction::late_identifiable": 4, "u24_d_false_commonality_and_guarded_split::false_commonality": 4, "u24_d_false_commonality_and_guarded_split::legitimate_guarded_split": 4}`

## 1. Overall (all worlds)

| Arm | Retention | OOD Pass | Norm Loss | Concepts | 2nd-Order | Donor Corr. | False Merge | Stale Dep. | Re-expressed Domains |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Corrected_FixedLanguage` | `1.0000` | **`0.1354`** | `7.7412` | `0` | `0` | `0.125` | `0.000` | `0.000` | `0` |
| `B_Corrected_DynamicLibrary` | `1.0000` | **`0.7188`** | `1.9349` | `53` | `16` | `0.000` | `0.000` | `0.000` | `5` |
| `C_Explicit_Cascade` | `1.0000` | **`0.8333`** | `1.7091` | `49` | `16` | `0.000` | `0.000` | `0.000` | `17` |
| `D_Full_Dialectical_Retrospective` | `1.0000` | **`0.9583`** | `0.4615` | `51` | `20` | `0.000` | `0.000` | `0.000` | `27` |

## 2. By stratum / subcase (OOD pass, norm loss)

| Subcase | `A` | `B` | `C` | `D` |
| --- | :---: | :---: | :---: | :---: |
| `u24_a_sparse_concept_roundtrip::sparse_roundtrip` | `0.000` (`10.00`) | `1.000` (`0.01`) | `1.000` (`0.01`) | `1.000` (`0.01`) |
| `u24_b_multitask_higher_order_reuse::multitask_reuse` | `0.000` (`7.96`) | `1.000` (`0.13`) | `1.000` (`0.13`) | `1.000` (`0.13`) |
| `u24_c_early_vs_late_identifiable_abstraction::early_identifiable` | `0.000` (`7.67`) | `0.083` (`1.84`) | `1.000` (`0.03`) | `1.000` (`0.03`) |
| `u24_c_early_vs_late_identifiable_abstraction::late_identifiable` | `0.000` (`10.00`) | `0.000` (`10.00`) | `0.000` (`10.00`) | `1.000` (`0.02`) |
| `u24_d_false_commonality_and_guarded_split::false_commonality` | `0.333` (`6.67`) | `0.667` (`3.34`) | `0.667` (`3.34`) | `0.667` (`3.34`) |
| `u24_d_false_commonality_and_guarded_split::legitimate_guarded_split` | `0.750` (`1.68`) | `1.000` (`0.01`) | `1.000` (`0.01`) | `1.000` (`0.01`) |

## 3. World-paired inference (primary metric: novel OOD pass rate; Holm over 3 comparisons)

- **D_vs_B** (`N = 32`): delta `+0.2396` (95% CI `[+0.1039, +0.3958]`), sign p `0.007812`, Wilcoxon p `0.007812`, Holm p `0.015625`
- **D_vs_C** (`N = 32`): delta `+0.1250` (95% CI `[+0.0312, +0.2500]`), sign p `0.125000`, Wilcoxon p `0.125000`, Holm p `0.125000`
- **D_vs_A** (`N = 32`): delta `+0.8229` (95% CI `[+0.6927, +0.9323]`), sign p `0.000000`, Wilcoxon p `0.000000`, Holm p `0.000000`

### Late-Identifiable `u24_c` subset (retrospective re-expression)

- **D_vs_B** (`N = 4`): delta `+1.0000`, Wilcoxon p `0.125000`
- **D_vs_C** (`N = 4`): delta `+1.0000`, Wilcoxon p `0.125000`
- **D_vs_A** (`N = 4`): delta `+1.0000`, Wilcoxon p `0.125000`

- **Track A engine contract**: `{"missing_kwargs": [], "ready": true, "unified_nll_mdl_accepted": true}`
- **World design revisions** (`4` worlds, `v2_stationary_dgp_coordinator_approved_seq63`): `u24_c` Early-Identifiable worlds use ONE stationary true law for all steps; v1 drew pre- and post-refutation batches from different shape parameters (a ~12 sigma_o non-stationary DGP under fixed-scale evidence coding).

