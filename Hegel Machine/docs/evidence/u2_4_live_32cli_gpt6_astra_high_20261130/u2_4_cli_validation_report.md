# Stage U2.4 Parallel CLI Report (`mode = live`, `workers = 32`)

- **Status**: `completed` (`32` worlds x `4` arms = `128` episodes, Call-UUID conservation = `True`)

| Arm | Done | Retention | OOD Pass | Norm Loss | Concepts | Donor Corr. | Stale Dep. | Calls | Scope-1 v2 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Corrected_FixedLanguage` | `32` | `1.0000` | **`0.5729`** | `2.7994` | `0` | `0.000` | `0.000` | `140` | `1478542.8` |
| `B_Corrected_DynamicLibrary` | `32` | `1.0000` | **`0.5104`** | `4.0985` | `30` | `0.000` | `0.000` | `140` | `1519427.4` |
| `C_Explicit_Cascade` | `32` | `1.0000` | **`0.4792`** | `4.2273` | `29` | `0.031` | `0.000` | `140` | `1506054.8` |
| `D_Full_Dialectical_Retrospective` | `32` | `1.0000` | **`0.5521`** | `3.6831` | `34` | `0.000` | `0.000` | `140` | `1525959.6` |

## World-paired inference (OOD pass; Holm over D vs B / C / A)

- **D_vs_B** (`N = 32`): delta `+0.0417` (95% CI `[+0.0104, +0.0833]`), Wilcoxon p `0.125000`, Holm p `0.250000`
- **D_vs_C** (`N = 32`): delta `+0.0729` (95% CI `[+0.0208, +0.1354]`), Wilcoxon p `0.031250`, Holm p `0.093750`
- **D_vs_A** (`N = 32`): delta `-0.0208` (95% CI `[-0.1771, +0.1250]`), Wilcoxon p `0.495968`, Holm p `0.495968`
