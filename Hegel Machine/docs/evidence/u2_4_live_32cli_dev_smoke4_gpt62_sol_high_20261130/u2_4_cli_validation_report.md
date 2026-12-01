# Stage U2.4 Parallel CLI Report (`mode = live`, `workers = 32`)

- **Status**: `completed` (`4` worlds x `4` arms = `16` episodes, Call-UUID conservation = `True`)

| Arm | Done | Retention | OOD Pass | Norm Loss | Concepts | Donor Corr. | Stale Dep. | Calls | Scope-1 v2 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Corrected_FixedLanguage` | `4` | `1.0000` | **`0.5833`** | `3.6639` | `0` | `0.000` | `0.000` | `20` | `307331.8 + 3u` |
| `B_Corrected_DynamicLibrary` | `4` | `1.0000` | **`0.7500`** | `2.5833` | `5` | `0.000` | `0.000` | `18` | `329183.0 + 1u` |
| `C_Explicit_Cascade` | `4` | `1.0000` | **`0.7500`** | `2.5831` | `5` | `0.000` | `0.000` | `18` | `317013.0 + 1u` |
| `D_Full_Dialectical_Retrospective` | `4` | `1.0000` | **`1.0000`** | `0.1123` | `6` | `0.000` | `0.000` | `19` | `322460.0 + 2u` |

## World-paired inference (OOD pass; Holm over D vs B / C / A)

- **D_vs_B** (`N = 4`): delta `+0.2500` (95% CI `[+0.0000, +0.7500]`), Wilcoxon p `1.000000`, Holm p `1.000000`
- **D_vs_C** (`N = 4`): delta `+0.2500` (95% CI `[+0.0000, +0.7500]`), Wilcoxon p `1.000000`, Holm p `1.000000`
- **D_vs_A** (`N = 4`): delta `+0.4167` (95% CI `[+0.0833, +0.8333]`), Wilcoxon p `0.250000`, Holm p `0.750000`
