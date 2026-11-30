# Stage U2.4 Forensic 2x2 Attribution on Sealed U2.3 Live Logs (zero-token, read-only)

- **Sealed source**: `u2_3_live_32cli_concept_invention_20261130` (SHA256SUMS verified before & after: `True` / `True`, listing unchanged: `True`)
- **Factors**: `T` host fixed templates (0 = deterministic_grammar, 1 = open_dialectical) x `S` scoring (0 = corroboration_aware, 1 = unified_nll_mdl); recorded GPT proposals held fixed.

| World | Arm | Sealed OOD | H00 OOD (fidelity) | H10 OOD | H01 OOD | H11 OOD |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `u2live_02` | `Live_U2_Full` | `0.0` | `0.000` (exact) | `1.000` | `1.000` | `1.000` |
| `u2live_25` | `Live_U2_Full` | `0.333333` | `0.333` (exact) | `0.667` | `0.667` | `0.667` |
| `u2live_27` | `Live_U2_Full` | `0.333333` | `0.333` (exact) | `0.667` | `0.667` | `0.667` |
| `u2live_28` | `Live_U2_Full` | `0.333333` | `0.333` (exact) | `0.667` | `0.667` | `0.667` |
| `u2live_30` | `Live_U2_Full` | `0.333333` | `0.333` (exact) | `0.667` | `0.667` | `0.667` |

## Mean effects across replayed episodes (OOD pass rate)

- **cell_means**: `{'H00': 0.266666, 'H10': 0.733334, 'H01': 0.733334, 'H11': 0.733334}`
- **templates_main_effect**: `+0.2333`
- **scoring_main_effect**: `+0.2333`
- **interaction**: `-0.4667`
