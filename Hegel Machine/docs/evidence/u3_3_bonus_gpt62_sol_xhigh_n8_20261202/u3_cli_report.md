# Stage U3 Parallel CLI Recursive Co-Evolution (`mode = live`, `workers = 6`)

- **Status**: `completed` (`32` streams, `primary_inference_valid = False`, Call-UUID conservation = `True`)
- **Cell role** `secondary_descriptive`
- **Model**: `gpt-6.2-sol @ xhigh`; suite `confirmation`; lineages `['u3conf_00', 'u3conf_01', 'u3conf_02', 'u3conf_03', 'u3conf_04', 'u3conf_05', 'u3conf_06', 'u3conf_07']`; generations `[4]`
- **Main 4-Arm Calls / Scope-1 v2**: `379` calls, Scope-1 v2 = `14508822.4` (soft-cap overshoots = `1`)
- **Unified No-Cache `P_total + 4*O`**: `16758448`; **Literal Uncached `P_uncached + 4*O`**: `14258864`

| Arm | Mean Y | Calls | Scope-1 v2 | Unified `P_total+4O` | Literal `P_uncached+4O` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `00_Frozen` | `0.122842` | `95` | `3846110.0` | `4420958` | `3782238` |
| `10_StructureEvolution` | `0.656994` | `91` | `3309429.4` | `3855247` | `3248783` |
| `01_PolicyEvolution` | `0.122842` | `99` | `3999861.0` | `4597173` | `3933493` |
| `11_UnifiedCoEvolution` | `0.672538` | `94` | `3353422.0` | `3885070` | `3294350` |

## Descriptive paired 95% CI for interaction `I = Y11 - Y10 - Y01 + Y00` = **`0.015544`** (status = `valid`, 95% CI `[-0.06090588125, 0.08494625625]`, N = `8`, missing = `[]`)

- The formal primary decision and 0.05 MCID assessment are reserved for Cell 5 (`gpt-6.2-sol @ high, N=48`).
- Descriptive two-sided p-values are `1.0` (sign test) and `0.578125` (Wilcoxon signed-rank).

