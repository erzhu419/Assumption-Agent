# Stage U3 Parallel CLI Recursive Co-Evolution (`mode = live`, `workers = 6`)

- **Status**: `completed` (`32` streams, `primary_inference_valid = False`, Call-UUID conservation = `True`)
- **Cell role** `secondary_descriptive`
- **Model**: `gpt-6.2-astra @ high`; suite `confirmation`; lineages `['u3conf_00', 'u3conf_01', 'u3conf_02', 'u3conf_03', 'u3conf_04', 'u3conf_05', 'u3conf_06', 'u3conf_07']`; generations `[4]`
- **Main 4-Arm Calls / Scope-1 v2**: `411` calls, Scope-1 v2 = `7401534.0` (soft-cap overshoots = `0`)
- **Unified No-Cache `P_total + 4*O`**: `10013694`; **Literal Uncached `P_uncached + 4*O`**: `7111294`

| Arm | Mean Y | Calls | Scope-1 v2 | Unified `P_total+4O` | Literal `P_uncached+4O` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `00_Frozen` | `0.122842` | `103` | `1861666.6` | `2485129` | `1792393` |
| `10_StructureEvolution` | `0.63457` | `102` | `1856230.8` | `2496282` | `1785114` |
| `01_PolicyEvolution` | `0.122842` | `104` | `1866580.2` | `2543265` | `1791393` |
| `11_UnifiedCoEvolution` | `0.643935` | `102` | `1817056.4` | `2489018` | `1742394` |

## Descriptive paired 95% CI for interaction `I = Y11 - Y10 - Y01 + Y00` = **`0.009365`** (status = `valid`, 95% CI `[-0.041784125, 0.066199096875]`, N = `8`, missing = `[]`)

- The formal primary decision and 0.05 MCID assessment are reserved for Cell 5 (`gpt-6.2-sol @ high, N=48`).
- Descriptive two-sided p-values are `0.453125` (sign test) and `0.9375` (Wilcoxon signed-rank).

