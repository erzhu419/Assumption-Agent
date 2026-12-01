# Stage U3 Parallel CLI Recursive Co-Evolution (`mode = live`, `workers = 6`)

- **Status**: `completed` (`32` streams, `primary_inference_valid = False`, Call-UUID conservation = `True`)
- **Cell role** `secondary_descriptive`
- **Model**: `gpt-6.1-terra @ high`; suite `confirmation`; lineages `['u3conf_00', 'u3conf_01', 'u3conf_02', 'u3conf_03', 'u3conf_04', 'u3conf_05', 'u3conf_06', 'u3conf_07']`; generations `[4]`
- **Main 4-Arm Calls / Scope-1 v2**: `416` calls, Scope-1 v2 = `6351066.4` (soft-cap overshoots = `0`)
- **Unified No-Cache `P_total + 4*O`**: `9297076`; **Literal Uncached `P_uncached + 4*O`**: `6023732`

| Arm | Mean Y | Calls | Scope-1 v2 | Unified `P_total+4O` | Literal `P_uncached+4O` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `00_Frozen` | `0.122842` | `109` | `1720794.8` | `2496782` | `1634574` |
| `10_StructureEvolution` | `0.64629` | `96` | `1394390.6` | `2076605` | `1318589` |
| `01_PolicyEvolution` | `0.122842` | `111` | `1777696.8` | `2554260` | `1691412` |
| `11_UnifiedCoEvolution` | `0.626192` | `100` | `1458184.2` | `2169429` | `1379157` |

## Descriptive paired 95% CI for interaction `I = Y11 - Y10 - Y01 + Y00` = **`-0.020098`** (status = `valid`, 95% CI `[-0.073551525, 0.040871375]`, N = `8`, missing = `[]`)

- The formal primary decision and 0.05 MCID assessment are reserved for Cell 5 (`gpt-6.2-sol @ high, N=48`).
- Descriptive two-sided p-values are `0.453125` (sign test) and `0.375` (Wilcoxon signed-rank).

