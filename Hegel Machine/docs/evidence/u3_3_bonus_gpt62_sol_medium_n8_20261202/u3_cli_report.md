# Stage U3 Parallel CLI Recursive Co-Evolution (`mode = live`, `workers = 4`)

- **Status**: `completed` (`32` streams, `primary_inference_valid = False`, Call-UUID conservation = `True`)
- **Cell role** `secondary_descriptive`
- **Model**: `gpt-6.2-sol @ medium`; suite `confirmation`; lineages `['u3conf_00', 'u3conf_01', 'u3conf_02', 'u3conf_03', 'u3conf_04', 'u3conf_05', 'u3conf_06', 'u3conf_07']`; generations `[4]`
- **Main 4-Arm Calls / Scope-1 v2**: `401` calls, Scope-1 v2 = `8979955.6` (soft-cap overshoots = `0`)
- **Unified No-Cache `P_total + 4*O`**: `11440282`; **Literal Uncached `P_uncached + 4*O`**: `8706586`

| Arm | Mean Y | Calls | Scope-1 v2 | Unified `P_total+4O` | Literal `P_uncached+4O` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `00_Frozen` | `0.122842` | `102` | `2299074.0` | `2965506` | `2225026` |
| `10_StructureEvolution` | `0.63316` | `99` | `2190070.0` | `2766646` | `2126006` |
| `01_PolicyEvolution` | `0.122842` | `100` | `2317771.6` | `2898610` | `2253234` |
| `11_UnifiedCoEvolution` | `0.663609` | `100` | `2173040.0` | `2809520` | `2102320` |

## Descriptive paired 95% CI for interaction `I = Y11 - Y10 - Y01 + Y00` = **`0.030449`** (status = `valid`, 95% CI `[-0.01607125, 0.08907625]`, N = `8`, missing = `[]`)

- The formal primary decision and 0.05 MCID assessment are reserved for Cell 5 (`gpt-6.2-sol @ high, N=48`).
- Descriptive two-sided p-values are `0.6875` (sign test) and `0.3125` (Wilcoxon signed-rank).

