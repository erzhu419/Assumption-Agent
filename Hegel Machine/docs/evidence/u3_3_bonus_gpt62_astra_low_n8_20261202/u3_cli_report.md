# Stage U3 Parallel CLI Recursive Co-Evolution (`mode = live`, `workers = 6`)

- **Status**: `completed` (`32` streams, `primary_inference_valid = False`, Call-UUID conservation = `True`)
- **Cell role** `secondary_descriptive`
- **Model**: `gpt-6.2-astra @ low`; suite `confirmation`; lineages `['u3conf_00', 'u3conf_01', 'u3conf_02', 'u3conf_03', 'u3conf_04', 'u3conf_05', 'u3conf_06', 'u3conf_07']`; generations `[4]`
- **Main 4-Arm Calls / Scope-1 v2**: `420` calls, Scope-1 v2 = `5495187.4` (soft-cap overshoots = `0`)
- **Unified No-Cache `P_total + 4*O`**: `8141101`; **Literal Uncached `P_uncached + 4*O`**: `5201197`

| Arm | Mean Y | Calls | Scope-1 v2 | Unified `P_total+4O` | Literal `P_uncached+4O` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `00_Frozen` | `0.122842` | `108` | `1413447.2` | `2052116` | `1342484` |
| `10_StructureEvolution` | `0.579234` | `102` | `1418033.6` | `2003480` | `1352984` |
| `01_PolicyEvolution` | `0.122842` | `109` | `1360488.0` | `2082792` | `1280232` |
| `11_UnifiedCoEvolution` | `0.68794` | `101` | `1303218.6` | `2002713` | `1225497` |

## Descriptive paired 95% CI for interaction `I = Y11 - Y10 - Y01 + Y00` = **`0.108705`** (status = `valid`, 95% CI `[0.021496853125, 0.225189]`, N = `8`, missing = `[]`)

- The formal primary decision and 0.05 MCID assessment are reserved for Cell 5 (`gpt-6.2-sol @ high, N=48`).
- Descriptive two-sided p-values are `0.453125` (sign test) and `0.109375` (Wilcoxon signed-rank).

