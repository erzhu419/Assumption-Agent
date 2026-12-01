# Stage U3.2.1 Read-Only 4-Arm Symmetric Post-Fix Sensitivity (`u3dev_00..05`)

- **Generated (UTC)**: `2026-12-01T09:35:13.843840+00:00`; **Paid LLM calls**: `0`
- **Source Pilot Bundle (Read-Only)**: `/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-unified-dialectical-system/Hegel Machine/docs/evidence/u3_2_live_pilot_gpt62_sol_high_20261201` (`508` files verified BEFORE and AFTER)
- **Sealed Primary Interaction**: `0.055761` (95% CI `[-0.011469, 0.141905]`)
- **Post-Fix Symmetric 4-Arm Holdout Re-Scoring Interaction**: **`0.117787`** (95% CI `[0.022429, 0.221179]`)

## Lineage-by-Lineage Sealed vs Post-Fix Symmetric Holdout `Y` (`S_4`)

| Lineage | Sealed (`00 / 01 / 10 / 11`, `I`) | Post-Fix Symmetric (`00 / 01 / 10 / 11`, `I`) | Full U3.2.1 Replay Strictly Identified (`00/01/10/11`) |
| --- | --- | --- | --- |
| `u3dev_00` | `0.442621/0.442621/0.573811/0.665132` (`I=+0.091321`) | `0.442621/0.442621/0.573811/0.665132` (`I=+0.091321`) | `diverged/diverged/diverged/diverged` |
| `u3dev_01` | `0.203864/0.203864/0.203864/0.150486` (`I=-0.053378`) | `0.203864/0.203864/0.203864/0.522644` (`I=+0.318780`) | `diverged/diverged/diverged/diverged` |
| `u3dev_02` | `0.205528/0.205528/0.740032/0.783286` (`I=+0.043254`) | `0.205528/0.205528/0.740032/0.783286` (`I=+0.043254`) | `diverged/diverged/diverged/diverged` |
| `u3dev_03` | `0.132422/0.132422/0.132422/0.385791` (`I=+0.253369`) | `0.132422/0.132422/0.132422/0.385791` (`I=+0.253369`) | `diverged/diverged/diverged/diverged` |
| `u3dev_04` | `0.332707/0.332707/0.596789/0.596789` (`I=+0.000000`) | `0.332707/0.332707/0.596789/0.596789` (`I=+0.000000`) | `diverged/diverged/diverged/diverged` |
| `u3dev_05` | `0.077760/0.077760/0.656667/0.656667` (`I=+0.000000`) | `0.077760/0.077760/0.656667/0.656667` (`I=+0.000000`) | `diverged/diverged/diverged/diverged` |

## Key Counterexample Verification (`u3dev_01 / 11_UnifiedCoEvolution`)

- **Sealed `Y_terminal`**: `0.150486` -> **Post-fix local stale-edge containment `Y_terminal`**: **`0.522644`** (`delta = +0.372158`)
- **Per-probe losses**: `{'u3dev_01_ho_a': 0.007428, 'u3dev_01_ho_b': 7.661156, 'u3dev_01_ho_c': 4.21298, 'u3dev_01_ho_d': 10.0, 'u3dev_01_ho_e': 6.757843, 'u3dev_01_ho_f': 0.001932}`
- **Classifications**: `{'u3dev_01_ho_a': 'evaluated_with_local_stale_containment', 'u3dev_01_ho_b': 'evaluated_with_local_stale_containment', 'u3dev_01_ho_c': 'evaluated_with_local_stale_containment', 'u3dev_01_ho_d': 'evaluated_with_local_stale_containment', 'u3dev_01_ho_e': 'evaluated_with_local_stale_containment', 'u3dev_01_ho_f': 'evaluated_with_local_stale_containment'}` (`engine_error_count = 0`)
