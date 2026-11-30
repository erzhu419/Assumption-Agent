# Stage U2.4 Parallel CLI Report (`mode = live`, `workers = 32`)

- **Status**: `completed` (`32` worlds x `4` arms = `128` episodes, Call-UUID conservation = `True`)

| Arm | Done | Retention | OOD Pass | Norm Loss | Concepts | Donor Corr. | Stale Dep. | Calls | Scope-1 v2 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Corrected_FixedLanguage` | `32` | `1.0000` | **`0.6250`** | `2.4384` | `0` | `0.000` | `0.000` | `146` | `1600484.0 + 6u` |
| `B_Corrected_DynamicLibrary` | `32` | `1.0000` | **`0.6771`** | `2.3677` | `40` | `0.000` | `0.000` | `147` | `1478663.6 + 7u` |
| `C_Explicit_Cascade` | `32` | `1.0000` | **`0.6875`** | `2.1712` | `39` | `0.000` | `0.000` | `148` | `1519384.0 + 8u` |
| `D_Full_Dialectical_Retrospective` | `32` | `1.0000` | **`0.7396`** | `1.6608` | `44` | `0.000` | `0.000` | `148` | `1464411.4 + 8u` |

## World-paired inference (OOD pass; Holm over D vs B / C / A)

- **D_vs_B** (`N = 32`): delta `+0.0625` (95% CI `[+0.0208, +0.1146]`), Wilcoxon p `0.031250`, Holm p `0.093750`
- **D_vs_C** (`N = 32`): delta `+0.0521` (95% CI `[+0.0000, +0.1042]`), Wilcoxon p `0.109375`, Holm p `0.109375`
- **D_vs_A** (`N = 32`): delta `+0.1146` (95% CI `[+0.0208, +0.2083]`), Wilcoxon p `0.032715`, Holm p `0.093750`
