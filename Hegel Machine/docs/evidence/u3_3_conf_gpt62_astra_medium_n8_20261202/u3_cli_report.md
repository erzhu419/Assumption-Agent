# Stage U3 Parallel CLI Recursive Co-Evolution (`mode = live`, `workers = 6`)

- **Status**: `completed` (`32` streams, `primary_inference_valid = False`, Call-UUID conservation = `True`)
- **Cell role** `secondary_descriptive`
- **Model**: `gpt-6.2-astra @ medium`; suite `confirmation`; lineages `['u3conf_00', 'u3conf_01', 'u3conf_02', 'u3conf_03', 'u3conf_04', 'u3conf_05', 'u3conf_06', 'u3conf_07']`; generations `[4]`
- **Main 4-Arm Calls / Scope-1 v2**: `420` calls, Scope-1 v2 = `5800472.4` (soft-cap overshoots = `0`)
- **Unified No-Cache `P_total + 4*O`**: `8446386`; **Literal Uncached `P_uncached + 4*O`**: `5506482`

| Arm | Mean Y | Calls | Scope-1 v2 | Unified `P_total+4O` | Literal `P_uncached+4O` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `00_Frozen` | `0.122842` | `104` | `1440713.6` | `2064176` | `1371440` |
| `10_StructureEvolution` | `0.644964` | `105` | `1487957.0` | `2134229` | `1416149` |
| `01_PolicyEvolution` | `0.122842` | `107` | `1453990.0` | `2138278` | `1377958` |
| `11_UnifiedCoEvolution` | `0.635146` | `104` | `1417811.8` | `2109703` | `1340935` |

## Descriptive paired 95% CI for interaction `I = Y11 - Y10 - Y01 + Y00` = **`-0.009818`** (status = `valid`, 95% CI `[-0.0512865, 0.026951625]`, N = `8`, missing = `[]`)

- The formal primary decision and 0.05 MCID assessment are reserved for Cell 5 (`gpt-6.2-sol @ high, N=48`).
- Descriptive two-sided p-values are `1.0` (sign test) and `0.8125` (Wilcoxon signed-rank).

