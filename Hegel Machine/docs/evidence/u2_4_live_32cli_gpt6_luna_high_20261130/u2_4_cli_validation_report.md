# Stage U2.4 Parallel CLI Report (`mode = live`, `workers = 32`)

- **Status**: `completed` (`32` worlds x `4` arms = `128` episodes, Call-UUID conservation = `True`)

| Arm | Done | Retention | OOD Pass | Norm Loss | Concepts | Donor Corr. | Stale Dep. | Calls | Scope-1 v2 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Corrected_FixedLanguage` | `32` | `1.0000` | **`0.3750`** | `4.8564` | `0` | `0.031` | `0.000` | `141` | `1792447.4` |
| `B_Corrected_DynamicLibrary` | `32` | `1.0000` | **`0.3750`** | `5.2049` | `22` | `0.062` | `0.000` | `142` | `1669540.6` |
| `C_Explicit_Cascade` | `32` | `1.0000` | **`0.3646`** | `4.8867` | `24` | `0.062` | `0.000` | `140` | `1729620.6` |
| `D_Full_Dialectical_Retrospective` | `32` | `1.0000` | **`0.3854`** | `4.7072` | `27` | `0.062` | `0.000` | `141` | `1683758.6` |

## World-paired inference (OOD pass; Holm over D vs B / C / A)

- **D_vs_B** (`N = 32`): delta `+0.0104` (95% CI `[-0.0938, +0.1146]`), Wilcoxon p `0.906250`, Holm p `1.000000`
- **D_vs_C** (`N = 32`): delta `+0.0208` (95% CI `[+0.0000, +0.0521]`), Wilcoxon p `0.500000`, Holm p `1.000000`
- **D_vs_A** (`N = 32`): delta `+0.0104` (95% CI `[-0.0625, +0.0833]`), Wilcoxon p `0.984375`, Holm p `1.000000`
