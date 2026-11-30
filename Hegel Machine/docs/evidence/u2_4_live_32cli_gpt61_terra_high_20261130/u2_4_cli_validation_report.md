# Stage U2.4 Parallel CLI Report (`mode = live`, `workers = 32`)

- **Status**: `completed` (`32` worlds x `4` arms = `128` episodes, Call-UUID conservation = `True`)

| Arm | Done | Retention | OOD Pass | Norm Loss | Concepts | Donor Corr. | Stale Dep. | Calls | Scope-1 v2 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Corrected_FixedLanguage` | `32` | `1.0000` | **`0.5208`** | `3.2470` | `0` | `0.000` | `0.000` | `140` | `1252581.8` |
| `B_Corrected_DynamicLibrary` | `32` | `1.0000` | **`0.5104`** | `4.0999` | `30` | `0.000` | `0.000` | `140` | `1296464.6` |
| `C_Explicit_Cascade` | `32` | `1.0000` | **`0.5052`** | `3.5524` | `31` | `0.031` | `0.000` | `140` | `1264051.4` |
| `D_Full_Dialectical_Retrospective` | `32` | `1.0000` | **`0.6562`** | `2.6210` | `37` | `0.000` | `0.000` | `140` | `1259421.8` |

## World-paired inference (OOD pass; Holm over D vs B / C / A)

- **D_vs_B** (`N = 32`): delta `+0.1458` (95% CI `[+0.0521, +0.2604]`), Wilcoxon p `0.015625`, Holm p `0.046875`
- **D_vs_C** (`N = 32`): delta `+0.1510` (95% CI `[+0.0365, +0.2812]`), Wilcoxon p `0.039062`, Holm p `0.078125`
- **D_vs_A** (`N = 32`): delta `+0.1354` (95% CI `[-0.0208, +0.2917]`), Wilcoxon p `0.188660`, Holm p `0.188660`
