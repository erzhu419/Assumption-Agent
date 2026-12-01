# Stage U3 Parallel CLI Recursive Co-Evolution (`mode = live`, `workers = 32`)

- **Status**: `completed` (`24` streams, Call-UUID conservation = `True`)
- **Model**: `gpt-6.2-sol @ high`; suite `dev_pilot`; generations `[4]`
- **Total Calls / Scope-1 v2**: `240` calls, Scope-1 v2 = `5594754.0`
- **Unified No-Cache `P_total + 4*O`**: `7227138`; **Literal Uncached `P_uncached + 4*O`**: `5413378`

| Arm | Mean Y | Calls | Scope-1 v2 | Unified `P_total+4O` | Literal `P_uncached+4O` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `00_Frozen` | `0.232484` | `60` | `1243421.0` | `1655261` | `1197661` |
| `10_StructureEvolution` | `0.483931` | `60` | `1576488.0` | `1988328` | `1530728` |
| `01_PolicyEvolution` | `0.232484` | `60` | `1219055.0` | `1630895` | `1173295` |
| `11_UnifiedCoEvolution` | `0.539692` | `60` | `1555790.0` | `1952654` | `1511694` |

## Primary Interaction `I = Y11 - Y10 - Y01 + Y00` = **`0.055761`** (95% CI `[-0.011469, 0.141905]`, N = `6`)

