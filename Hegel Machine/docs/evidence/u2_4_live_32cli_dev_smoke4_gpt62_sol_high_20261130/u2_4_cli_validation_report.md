# Stage U2.4 Parallel CLI Report (`mode = live`, `workers = 32`)

- **Status**: `paused` (`4` worlds x `4` arms = `16` episodes, Call-UUID conservation = `True`)

| Arm | Done | Retention | OOD Pass | Norm Loss | Concepts | Donor Corr. | Stale Dep. | Calls | Scope-1 v2 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_Corrected_FixedLanguage` | `1` | `1.0000` | **`0.6667`** | `3.5928` | `0` | `0.000` | `0.000` | `8` | `80802.2 + 3u` |
| `B_Corrected_DynamicLibrary` | `3` | `1.0000` | **`1.0000`** | `0.1111` | `4` | `0.000` | `0.000` | `15` | `247045.0 + 1u` |
| `C_Explicit_Cascade` | `3` | `1.0000` | **`1.0000`** | `0.1109` | `4` | `0.000` | `0.000` | `15` | `243391.0 + 1u` |
| `D_Full_Dialectical_Retrospective` | `2` | `1.0000` | **`1.0000`** | `0.1695` | `3` | `0.000` | `0.000` | `13` | `202981.0 + 2u` |

## World-paired inference (OOD pass; Holm over D vs B / C / A)

- **D_vs_B** (`N = 2`): delta `+0.0000` (95% CI `[+0.0000, +0.0000]`), Wilcoxon p `1.000000`, Holm p `1.000000`
- **D_vs_C** (`N = 2`): delta `+0.0000` (95% CI `[+0.0000, +0.0000]`), Wilcoxon p `1.000000`, Holm p `1.000000`
