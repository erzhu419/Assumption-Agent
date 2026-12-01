# Stage U3 Parallel CLI Recursive Co-Evolution (`mode = live`, `workers = 12`)

- **Status**: `completed` (`32` streams, `primary_inference_valid = False`, Call-UUID conservation = `True`)
- **Cell role** `secondary_descriptive`
- **Model**: `gpt-6.2-astra @ xhigh`; suite `confirmation`; lineages `['u3conf_00', 'u3conf_01', 'u3conf_02', 'u3conf_03', 'u3conf_04', 'u3conf_05', 'u3conf_06', 'u3conf_07']`; generations `[4]`
- **Main 4-Arm Calls / Scope-1 v2**: `395` calls, Scope-1 v2 = `10775065.4` (soft-cap overshoots = `0`)
- **Unified No-Cache `P_total + 4*O`**: `13208435`; **Literal Uncached `P_uncached + 4*O`**: `10504691`

| Arm | Mean Y | Calls | Scope-1 v2 | Unified `P_total+4O` | Literal `P_uncached+4O` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `00_Frozen` | `0.122842` | `106` | `2985632.4` | `3646074` | `2912250` |
| `10_StructureEvolution` | `0.69783` | `93` | `2332279.6` | `2941918` | `2264542` |
| `01_PolicyEvolution` | `0.122842` | `103` | `3086801.6` | `3710264` | `3017528` |
| `11_UnifiedCoEvolution` | `0.704212` | `93` | `2370351.8` | `2910179` | `2310371` |

## Descriptive paired 95% CI for interaction `I = Y11 - Y10 - Y01 + Y00` = **`0.006381`** (status = `valid`, 95% CI `[0.0007225, 0.01413125]`, N = `8`, missing = `[]`)

- The formal primary decision and 0.05 MCID assessment are reserved for Cell 5 (`gpt-6.2-sol @ high, N=48`).
- Descriptive two-sided p-values are `0.375` (sign test) and `0.125` (Wilcoxon signed-rank).

