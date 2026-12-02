# Stage U3.3 External Zero-Hegel Bare-GPT Baseline (`mode = live`)

- **Status**: `completed` (`16` streams, Call-UUID conservation = `True`)
- **Model**: `gpt-6.2-astra @ xhigh`; suite `confirmation`; lineages `['u3conf_00', 'u3conf_01', 'u3conf_02', 'u3conf_03', 'u3conf_04', 'u3conf_05', 'u3conf_06', 'u3conf_07']`; generations `[4]`
- **U3 Core Source Digest (Untouched)**: `690daef271a2db63ae77b405e06f12ddcf5ef4281bb18f79fbf43d2e21eb2efd`
- **Panel Protocol Digest**: `64801266cc09473e69bb66a618abe8a0a58107f5ceb41b9acc431195234c6f60`
- **Total Calls / Scope-1 v2**: `40` calls, Scope-1 v2 = `2326735.4`

## 1. Arm Summary (`Y_terminal`, Orthogonal Cross-Grid, Historical Retention, Cost)

| Arm | Mean `Y_terminal` | Mean `secondary_cross_grid` | Historical Retention | Explore Train Pass | Forgetting Events | Calls | Scope-1 v2 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Bare_GPT_Direct` | `0.970995` | `0.964621` | `1.0` | `1.0` | `0` | `8` | `786204.2` |
| `Bare_GPT_SelfRefine` | `0.95126` | `0.922953` | `1.0` | `1.0` | `0` | `32` | `1540531.2` |

## 2. Internal Baseline Contrast (`Bare_GPT_SelfRefine - Bare_GPT_Direct`)

- Mean delta = `-0.019735` (95% CI `[-0.05179375, -0.0018225]`, sign p = `0.0703125`, Wilcoxon p = `0.0390625`)

## 3. Paired Contrasts Against Stage U3 (`11_UnifiedCoEvolution`)

- **`11_UnifiedCoEvolution - Bare_GPT_Direct`** (`status = valid`, `N = 8`): mean = **`-0.266784`** (95% CI `[-0.35284623125, -0.1880785]`, MCID>=0.05 = `False`, sign p = `0.0078125`, Wilcoxon p = `0.0078125`)
- **`11_UnifiedCoEvolution - Bare_GPT_SelfRefine`** (`status = valid`, `N = 8`): mean = **`-0.247048`** (95% CI `[-0.344017221875, -0.146777375]`, MCID>=0.05 = `False`, sign p = `0.0078125`, Wilcoxon p = `0.0078125`)
