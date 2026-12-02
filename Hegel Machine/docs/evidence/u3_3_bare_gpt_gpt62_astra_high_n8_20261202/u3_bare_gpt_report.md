# Stage U3.3 External Zero-Hegel Bare-GPT Baseline (`mode = live`)

- **Status**: `completed` (`16` streams, Call-UUID conservation = `True`)
- **Model**: `gpt-6.2-astra @ high`; suite `confirmation`; lineages `['u3conf_00', 'u3conf_01', 'u3conf_02', 'u3conf_03', 'u3conf_04', 'u3conf_05', 'u3conf_06', 'u3conf_07']`; generations `[4]`
- **U3 Core Source Digest (Untouched)**: `690daef271a2db63ae77b405e06f12ddcf5ef4281bb18f79fbf43d2e21eb2efd`
- **Panel Protocol Digest**: `64801266cc09473e69bb66a618abe8a0a58107f5ceb41b9acc431195234c6f60`
- **Total Calls / Scope-1 v2**: `40` calls, Scope-1 v2 = `1543319.4`

## 1. Arm Summary (`Y_terminal`, Orthogonal Cross-Grid, Historical Retention, Cost)

| Arm | Mean `Y_terminal` | Mean `secondary_cross_grid` | Historical Retention | Explore Train Pass | Forgetting Events | Calls | Scope-1 v2 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Bare_GPT_Direct` | `0.95129` | `0.924416` | `1.0` | `1.0` | `0` | `8` | `527103.8` |
| `Bare_GPT_SelfRefine` | `0.910883` | `0.872662` | `1.0` | `1.0` | `0` | `32` | `1016215.6` |

## 2. Internal Baseline Contrast (`Bare_GPT_SelfRefine - Bare_GPT_Direct`)

- Mean delta = `-0.040407` (95% CI `[-0.085016125, -0.004969]`, sign p = `0.03125`, Wilcoxon p = `0.03125`)

## 3. Paired Contrasts Against Stage U3 (`11_UnifiedCoEvolution`)

- **`11_UnifiedCoEvolution - Bare_GPT_Direct`** (`status = valid`, `N = 8`): mean = **`-0.307355`** (95% CI `[-0.408967375, -0.206340153125]`, MCID>=0.05 = `False`, sign p = `0.0078125`, Wilcoxon p = `0.0078125`)
- **`11_UnifiedCoEvolution - Bare_GPT_SelfRefine`** (`status = valid`, `N = 8`): mean = **`-0.266947`** (95% CI `[-0.374407184375, -0.151283375]`, MCID>=0.05 = `False`, sign p = `0.0703125`, Wilcoxon p = `0.015625`)
