# Stage U2 Zero-Token Validation Report — Wormhole ⇄ Concept Language Duality (`U2.0–U2.2`)

- **Generated At (UTC)**: `2026-11-30T10:30:24.979428+00:00`
- **Live Paid LLM Calls**: `0` (`100%` deterministic zero-token validation across `N = 32` neutral-ID worlds `u2w_00..u2w_31`)

## 1. Overall Results Across `N = 32` Worlds (`4` Strata × `8` Worlds)

| Arm | Retention | Novel OOD Pass | Norm Probe Loss | Active Concepts (Total) | 2nd-Order `C_2(C_1)` Concepts | Executed Concept Obls | Executed 2nd-Order Probes | Donor Corruptions |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Unified_U1_5_FixedLanguage` | `0.7500` | **`0.2188`** | `7.1034` | `0` | `0` | `0` | `0` | `0` |
| `Dynamic_Library_Baseline` | `1.0000` | **`0.6875`** | `1.4010` | `48` | `17` | `127` | `28` | `0` |
| `Unified_U2_Full` | `1.0000` | **`0.8438`** | `0.8999` | `45` | `14` | `127` | `28` | `0` |

## 2. Per-Stratum Novel OOD Pass Rate & Normalized Loss (`N = 8` per Stratum)

| Stratum | `Unified_U1_5_FixedLanguage` | `Dynamic_Library_Baseline` | `Unified_U2_Full` |
| --- | :---: | :---: | :---: |
| `u2_a_wormhole_to_concept_roundtrip` | `0.0000` (`10.000`) | `1.0000` (`0.007`) | **`1.0000`** (`0.007`) |
| `u2_b_second_order_abstraction` | `0.0000` (`10.000`) | `0.8750` (`1.503`) | **`0.8750`** (`1.503`) |
| `u2_c_concept_refutation_cascade` | `0.0000` (`8.213`) | `0.0000` (`3.891`) | **`0.6250`** (`1.886`) |
| `u2_d_false_commonality_control` | `0.8750` (`0.201`) | `0.8750` (`0.203`) | **`0.8750`** (`0.203`) |

## 3. Paired Statistical Inference
- **`Unified_U2_Full` vs `Unified_U1_5_FixedLanguage` (`N = 32`)**: OOD pass delta = **`+0.625000`** (`95% CI [+0.458333, +0.781250]`), exact sign `p = 0.000001`, Wilcoxon `p = 0.000001`.
- **`Unified_U2_Full` vs `Dynamic_Library_Baseline` (`N = 32`)**: OOD pass delta = **`+0.156250`** (`95% CI [+0.052083, +0.281250]`), exact sign `p = 0.031250`, Wilcoxon `p = 0.031250`.
- **Stratum `u2_c_concept_refutation_cascade` (`N = 8`, `Unified_U2_Full` vs `Dynamic_Library_Baseline`)**: OOD pass delta = **`+0.625000`** (`95% CI [+0.333333, +0.875000]`), exact sign `p = 0.031250`, mean cascade norm-loss reduction = `2.004207`.
