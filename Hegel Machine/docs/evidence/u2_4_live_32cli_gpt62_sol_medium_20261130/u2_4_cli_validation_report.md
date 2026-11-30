# Stage U2.4 Parallel CLI Report (`mode = live`, `workers = 32`)

- **Status**: `completed` (`32` worlds x `4` arms = `128` episodes, Call-UUID conservation = `True`)

| Arm | Done | Retention | OOD Pass | Norm Loss | Concepts | Donor Corr. | Stale Dep. | Calls | Scope-1 v2 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Corrected_FixedLanguage` | `32` | `1.0000` | **`0.6042`** | `2.6665` | `0` | `0.000` | `0.000` | `140` | `1883895.4` |
| `B_Corrected_DynamicLibrary` | `32` | `1.0000` | **`0.6354`** | `2.6184` | `37` | `0.000` | `0.000` | `140` | `1795899.0` |
| `C_Explicit_Cascade` | `32` | `1.0000` | **`0.6667`** | `2.0442` | `39` | `0.000` | `0.000` | `140` | `1815291.0` |
| `D_Full_Dialectical_Retrospective` | `32` | `1.0000` | **`0.7292`** | `1.6119` | `44` | `0.000` | `0.000` | `140` | `1826303.0` |

## World-paired inference (OOD pass; Holm over D vs B / C / A)

- **D_vs_B** (`N = 32`): delta `+0.0938` (95% CI `[+0.0417, +0.1562]`), Wilcoxon p `0.007812`, Holm p `0.023438`
- **D_vs_C** (`N = 32`): delta `+0.0625` (95% CI `[+0.0208, +0.1146]`), Wilcoxon p `0.031250`, Holm p `0.060059`
- **D_vs_A** (`N = 32`): delta `+0.1250` (95% CI `[+0.0521, +0.2083]`), Wilcoxon p `0.030029`, Holm p `0.060059`
