# Stage U2.4 Parallel CLI Report (`mode = live`, `workers = 32`)

- **Status**: `completed` (`32` worlds x `4` arms = `128` episodes, Call-UUID conservation = `True`)

| Arm | Done | Retention | OOD Pass | Norm Loss | Concepts | Donor Corr. | Stale Dep. | Calls | Scope-1 v2 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Corrected_FixedLanguage` | `32` | `1.0000` | **`0.5938`** | `2.6651` | `0` | `0.000` | `0.000` | `156` | `2154185.2 + 16u` |
| `B_Corrected_DynamicLibrary` | `32` | `1.0000` | **`0.6146`** | `2.4873` | `38` | `0.000` | `0.000` | `157` | `2173014.0 + 17u` |
| `C_Explicit_Cascade` | `32` | `1.0000` | **`0.6771`** | `1.9164` | `40` | `0.000` | `0.000` | `152` | `2214093.0 + 12u` |
| `D_Full_Dialectical_Retrospective` | `32` | `1.0000` | **`0.7188`** | `1.7780` | `43` | `0.000` | `0.000` | `161` | `2187121.0 + 21u` |

## World-paired inference (OOD pass; Holm over D vs B / C / A)

- **D_vs_B** (`N = 32`): delta `+0.1042` (95% CI `[+0.0417, +0.1771]`), Wilcoxon p `0.007812`, Holm p `0.023438`
- **D_vs_C** (`N = 32`): delta `+0.0417` (95% CI `[-0.0208, +0.1042]`), Wilcoxon p `0.185547`, Holm p `0.185547`
- **D_vs_A** (`N = 32`): delta `+0.1250` (95% CI `[+0.0417, +0.2083]`), Wilcoxon p `0.009644`, Holm p `0.023438`
