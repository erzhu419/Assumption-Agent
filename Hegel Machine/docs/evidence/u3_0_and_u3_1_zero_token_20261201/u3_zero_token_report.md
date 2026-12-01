# Stage U3.0-U3.1 Zero-Token Recursive Co-Evolution (2x2 factorial, unit = lineage)

- **Generated (UTC)**: `2026-12-01T05:34:33.859828+00:00`; paid LLM calls: `0`
- **Lineages**: `4` (`u3z_00, u3z_01, u3z_02, u3z_03`), generations `[3]`
- **Manifest**: commit `6f172aedd095`, source `67255d28b482cd49`, prompt/schema `0a6b128a8cb22c87`, panels `32fd49a3536381ed`

## Terminal holdout utility `Y` at `S_G` (arm means)

| Arm | Mean Y | Holdout curve S_0..S_G (mean) |
| --- | :---: | --- |
| `00_Frozen` | `0.30405` | `[0.30405, 0.30405, 0.30405, 0.30405]` |
| `10_StructureEvolution` | `0.481033` | `[0.30405, 0.385523, 0.462462, 0.481033]` |
| `01_PolicyEvolution` | `0.30405` | `[0.30405, 0.30405, 0.30405, 0.30405]` |
| `11_UnifiedCoEvolution` | `0.481033` | `[0.30405, 0.385523, 0.462462, 0.481033]` |

## Primary estimand: interaction `I = Y11 - Y10 - Y01 + Y00` = **`0.0`** (95% CI `[0.0, 0.0]`, sign p `1.0`, Wilcoxon p `1.0`, N = `4`)

## Secondary contrasts

- `11_minus_00`: mean `0.176983` (95% CI `[0.080909, 0.249953]`), per-lineage `[0.22108, 0.034185, 0.273571, 0.179097]`
- `11_minus_10`: mean `0.0` (95% CI `[0.0, 0.0]`), per-lineage `[0.0, 0.0, 0.0, 0.0]`
- `11_minus_01`: mean `0.176983` (95% CI `[0.080909, 0.249953]`), per-lineage `[0.22108, 0.034185, 0.273571, 0.179097]`
- `10_minus_00`: mean `0.176983` (95% CI `[0.080909, 0.249953]`), per-lineage `[0.22108, 0.034185, 0.273571, 0.179097]`
- `01_minus_00`: mean `0.0` (95% CI `[0.0, 0.0]`), per-lineage `[0.0, 0.0, 0.0, 0.0]`

## Counterfactuals & causal checks

- **One-Shot Batch** (same public data, single generation): `{'u3z_00': {'Y_one_shot': 0.493758, 'Y_11_terminal': 0.493758, 'verification_cost': 116}, 'u3z_01': {'Y_one_shot': 0.416961, 'Y_11_terminal': 0.40938, 'verification_cost': 103}, 'u3z_02': {'Y_one_shot': 0.448999, 'Y_11_terminal': 0.458926, 'verification_cost': 116}, 'u3z_03': {'Y_one_shot': 0.562069, 'Y_11_terminal': 0.562069, 'verification_cost': 104}}`
- **Cross-Gen Concept Withdrawal** (arm 11): `{'u3z_03': {'applicable': True, 'withdrawn_concept': 'c_01', 'introduced_generation': 0, 'Y_with': 0.562069, 'Y_with_full_state': 0.562069, 'Y_without_mechanical': 0.782201, 'Y_without_rediscovery': 0.178178, 'rediscovery_verification_cost': 37, 'rediscovered_concepts': []}, 'u3z_02': {'applicable': True, 'withdrawn_concept': 'c_01', 'introduced_generation': 1, 'Y_with': 0.458926, 'Y_with_full_state': 0.458926, 'Y_without_mechanical': 0.185355, 'Y_without_rediscovery': 0.06521, 'rediscovery_verification_cost': 40, 'rediscovered_concepts': []}, 'u3z_01': {'applicable': True, 'withdrawn_concept': 'c_01', 'introduced_generation': 1, 'Y_with': 0.467748, 'Y_with_full_state': 0.40938, 'Y_without_mechanical': 0.500327, 'Y_without_rediscovery': 0.195085, 'rediscovery_verification_cost': 40, 'rediscovered_concepts': []}, 'u3z_00': {'applicable': True, 'withdrawn_concept': 'c_01', 'introduced_generation': 0, 'Y_with': 0.493758, 'Y_with_full_state': 0.493758, 'Y_without_mechanical': 0.48471, 'Y_without_rediscovery': 0.033812, 'rediscovery_verification_cost': 40, 'rediscovered_concepts': []}}`
- **G5-B** (pi changes executed actions/queries, 01 vs 00): `{'u3z_00': {'n_steps': 7, 'action_changes': 0, 'query_changes': 0, 'verification_cost_delta': 0, 'pi_promotions': 0, '01_vs_00': {'n_steps': 7, 'action_changes': 0, 'query_changes': 0, 'verification_cost_delta': 0, 'pi_promotions': 0}, '11_vs_10': {'n_steps': 7, 'action_changes': 0, 'query_changes': 0, 'verification_cost_delta': -3, 'pi_promotions': 1}}, 'u3z_01': {'n_steps': 7, 'action_changes': 0, 'query_changes': 0, 'verification_cost_delta': 0, 'pi_promotions': 0, '01_vs_00': {'n_steps': 7, 'action_changes': 0, 'query_changes': 0, 'verification_cost_delta': 0, 'pi_promotions': 0}, '11_vs_10': {'n_steps': 7, 'action_changes': 0, 'query_changes': 0, 'verification_cost_delta': -9, 'pi_promotions': 1}}, 'u3z_02': {'n_steps': 7, 'action_changes': 0, 'query_changes': 0, 'verification_cost_delta': 0, 'pi_promotions': 0, '01_vs_00': {'n_steps': 7, 'action_changes': 0, 'query_changes': 0, 'verification_cost_delta': 0, 'pi_promotions': 0}, '11_vs_10': {'n_steps': 7, 'action_changes': 0, 'query_changes': 0, 'verification_cost_delta': -7, 'pi_promotions': 2}}, 'u3z_03': {'n_steps': 7, 'action_changes': 0, 'query_changes': 0, 'verification_cost_delta': 0, 'pi_promotions': 0, '01_vs_00': {'n_steps': 7, 'action_changes': 0, 'query_changes': 0, 'verification_cost_delta': 0, 'pi_promotions': 0}, '11_vs_10': {'n_steps': 7, 'action_changes': 0, 'query_changes': 0, 'verification_cost_delta': -3, 'pi_promotions': 1}}}`
- **G5-C** (holdout label mutation): `{'lineage_id': 'u3z_00', 'arm': '11_UnifiedCoEvolution', 'trajectory_digest_true': '0d1a604862b3ae7fc542917a50cf1ac09e4aa725cab3d1b94d9e3c7e94881e08', 'trajectory_digest_mutated': '0d1a604862b3ae7fc542917a50cf1ac09e4aa725cab3d1b94d9e3c7e94881e08', 'byte_identical': True, 'holdout_utility_true': 0.493758, 'holdout_utility_mutated': 0.289716}`
- **Promotions**: `{'00_Frozen': {'H': 0, 'pi': 0}, '10_StructureEvolution': {'H': 7, 'pi': 0}, '01_PolicyEvolution': {'H': 0, 'pi': 0}, '11_UnifiedCoEvolution': {'H': 7, 'pi': 5}}`
- **Terminal integrity**: `{'00_Frozen': 4, '10_StructureEvolution': 4, '01_PolicyEvolution': 4, '11_UnifiedCoEvolution': 4}`
