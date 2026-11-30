# Stage U1.5 Zero-Token Validation Report — `G1–G8` Contract Closure, Matched Random-Query Control & `U1-Joint`

- **Generated At (UTC)**: `2026-11-30T07:33:51.245428+00:00`
- **Live Paid LLM Calls**: `0` (`100%` deterministic zero-token validation)
- **Sealed Stage U1 (`fe1346454`) Untouched & Checksum-Verified**: `True`

## 1. `G8` Directed End-to-End Contract Smoke

- **Status**: **`PASS`** (`passed = True`)
- **World / Steps**: `g8_w_00` (`4` steps, neutral IDs `dom_0..`, public-only proposer calls audited = `5`)
- **Unified Subsystems Exercised Together**: L3/L4 wormholes (`2` validated, `0` composed chain) + `corroboration_aware` scoring + `predictive_underdetermination` (`1` active query, `1` persistent ledger entry) + `U1_CostNormalized_Learned` ROI policy + `ExactCounterfactualReplayKernel` (`4/4` exact hits, post-replay `theory_sha256` & dynamic context match = `True`, mutated `selective_stop_margin` -> `unknown_unrecorded`, mutated `active_queries_used` -> `unknown_unrecorded`).

## 2. Matched Random-Query Control (`N = 8` Fresh Neutral-ID Underdetermined Worlds `c_00..c_07`)

- **Matched Budget Invariants**: identical active query calls (`True`) & identical active query rows (`True`).

| Arm | Historical Retention | Novel OOD Pass Rate | Normalized Probe Loss | Active Queries Used | Active Query Rows | True `winner_changed` Steps | `incumbent_confirmed_alt_refuted` Steps |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Unified_Hegel_U1_Passive` | `1.0000` | **`0.0000`** | `10.0000` | `0.00` | `0.00` | `0.00` | `0.00` |
| `Unified_Hegel_U1_MatchedRandomQuery` | `1.0000` | **`0.4000`** | `5.2819` | `8.00` | `24.00` | `4.00` | `4.00` |
| `Unified_Hegel_U1_Active` | `1.0000` | **`1.0000`** | `0.1343` | `8.00` | `24.00` | `8.00` | `0.00` |

- **`Active (max_disagreement)` vs `MatchedRandomQuery` (`N = 8`)**: OOD pass delta = **`+0.600000`** (`95% CI [+0.300000, +0.900000]`), exact sign `p = 0.015625`, Wilcoxon `p = 0.015625`.

## 3. Prospective `U1-Joint` Validation (`N = 20` Fresh Neutral-ID Worlds `w_00..w_19`, Unified U1 Engine Across All 4 Arms)

- **Unified Base Engine Config**: `{'epistemic_scoring_mode': 'corroboration_aware', 'dof_penalty_gamma': 0.25, 'active_disambiguation_mode': 'predictive_underdetermination', 'max_active_queries': 1, 'active_query_points_per_call': 3, 'disagreement_tol_multiplier': 3.0}`
- **Strict Disjointness & Neutral Public IDs**: `20` train worlds (`tr_00..tr_19`) vs `20` held-out worlds (`w_00..w_19`), `0` overlapping IDs, `0` overlapping observation digests, `neutral_public_ids_verified = True`.
- **Real Guided-Rollout 5-Fold Inner CV (`Joint-ROI`)**: `{'cv_evaluation_mode': 'real_guided_world_rollout', 'cv_folds': 5, 'grid_configs_evaluated': 10, 'random_cv_ood_pass_rate': 0.911111, 'max_cv_ood_pass_rate': 1.0, 'quality_floor_ood_pass_rate': 0.965, 'selected_beta': 1.0, 'selected_stop_margin': 0.0, 'selected_selective_stop_loss': True, 'selected_cv_mean_delta_12': 0.014579, 'selected_cv_mean_ood_pass_rate': 0.9875, 'cv_explain_obligation_calls': 18514, 'cv_candidate_eval_calls': 4263, 'cv_active_query_calls': 207, 'cv_active_query_rows': 621, 'cv_wall_clock_ms': 221795.604}`

| Arm | Retention | Novel OOD Pass | Norm Probe Loss | Mean Real `V` (`explain_obligation`) | `Delta_12` vs `Joint-Random` | Active Queries / Rows (20w) | Validated / Chained Wormholes | Mean Wall-Clock (ms) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Joint-Random` | `1.0000` | **`0.8460`** | `0.8997` | **`151.670`** | — | `20.0` / `60.0` | `54.2` / `0.4` | `2793.91` |
| `Joint-Legacy` | `1.0000` | **`0.9387`** | `0.6243` | **`155.100`** | `-0.083838` (`[-0.179980, +0.005347]`) | `20.0` / `60.0` | `43.0` / `0.0` | `2019.25` |
| `Joint-ROI` | `1.0000` | **`0.9429`** | `0.4049` | **`148.400`** | **`-0.040155`** (`[-0.127004, +0.038854]`) | `20.0` / `60.0` | `53.0` / `0.0` | `2223.08` |
| `Joint-Exhaustive` | `1.0000` | **`0.9345`** | `0.4213` | **`346.700`** | — | `20.0` / `60.0` | `76.0` / `13.0` | `4295.45` |

### `U1-Joint` Paired Statistical Inference (`N = 20`)
- **`Joint-ROI` vs `Joint-Random`**: `Delta_12 = -0.040155` (`95% CI [-0.127004, +0.038854]`), sign `p = 0.823803` (`11W/9L/0T`), Wilcoxon `p = 0.595819`; OOD pass delta = `+0.096810` (one-sided 95% NI LB `+0.063095`).
- **`Joint-ROI` vs `Joint-Exhaustive`**: `Delta_12 = +0.449125` (`95% CI [+0.374160, +0.531541]`), OOD pass delta = `+0.008333` (one-sided 95% NI LB `-0.033333`).

### `U1-Joint` Per-Stratum Breakdown (`N = 4` Worlds per Stratum)

| Stratum | `Joint-Random` OOD / `V` | `Joint-Legacy` OOD / `V` | `Joint-ROI` OOD / `V` | `Joint-Exhaustive` OOD / `V` |
| --- | :---: | :---: | :---: | :---: |
| `joint_sparse_wormhole_and_coupled_revision` | `0.792` / `224.1` | `0.958` / `195.2` | **`0.958` / `184.5`** | `0.875` / `756.5` |
| `joint_shared_premise_deep_propagation` | `0.725` / `181.2` | `0.917` / `198.5` | **`0.875` / `169.8`** | `0.917` / `266.2` |
| `joint_chained_wormhole_multi_step` | `0.929` / `84.7` | `0.964` / `92.5` | **`0.964` / `90.2`** | `0.964` / `135.0` |
| `joint_underdetermined_active_plus_revision` | `0.950` / `51.6` | `0.938` / `67.2` | **`1.000` / `67.5`** | `1.000` / `101.8` |
| `joint_negative_controls_and_holdout_topology` | `0.835` / `216.8` | `0.917` / `222.0` | **`0.917` / `230.0`** | `0.917` / `474.0` |

## 4. Separated Native-Unit Cost Ledger (`G7` / `P1-06` — Zero Mixed-Unit Summation)

| Lifecycle Stage | `explain_obligation` Calls (`V`) | `candidate_eval` Calls | `active_query` Calls / Rows | CPU / Wall-Clock (ms) | Paid LLM Tokens |
| --- | :---: | :---: | :---: | :---: | :---: |
| `C_collect` (`20` train worlds, `112` snaps) | `5575` | `1239` | `17` / `51` | `73976.2` wall | `0` |
| `C_train` (`Joint-Legacy` closed-form fit) | `0` | `0` | `0` / `0` | `9.13` CPU / `11.07` wall | `0` |
| `C_train` (`Joint-ROI` Quasi-Poisson IRLS fit) | `0` | `0` | `0` / `0` | `120.13` CPU / `31.30` wall | `0` |
| `C_CV` (`Joint-ROI` `5`-fold real rollout CV, `10` configs) | `18514` | `4263` | `207` / `621` | `221795.6` wall | `0` |
| `C_online + C_query` (`Joint-Random`, 20 held-out worlds total) | `3033.4` (`151.67`/w) | `660.4` | `20.0` / `60.0` | `0.21` pol-CPU/w, `55878.1` wall | `0` |
| `C_online + C_query` (`Joint-Legacy`, 20 held-out worlds total) | `3102.0` (`155.10`/w) | `563.0` | `20.0` / `60.0` | `3.96` pol-CPU/w, `40385.0` wall | `0` |
| `C_online + C_query` (`Joint-ROI`, 20 held-out worlds total) | `2968.0` (`148.40`/w) | `603.0` | `20.0` / `60.0` | `4.43` pol-CPU/w, `44461.6` wall | `0` |
| `C_online + C_query` (`Joint-Exhaustive`, 20 held-out worlds total) | `6934.0` (`346.70`/w) | `1326.0` | `20.0` / `60.0` | `0.00` pol-CPU/w, `85909.0` wall | `0` |

- **Single-Unit Verifier Amortization (`explain_obligation` calls only)**: offline `C_collect + C_CV = 24089` calls; online per-world saving = `198.3` vs `Joint-Exhaustive` (break-even `121.48` episodes) and `3.27` vs `Joint-Random` (break-even `7366.67` episodes).

## 5. Honest Errata & Preserved Sealed Stage U1 (`fe1346454`) Disclosure

- **Sealed Evidence Directory**: `docs/evidence/u1_unified_kernel_zero_token_validation_20261130/` (commit `fe1346454665eb53b166b0eae0806e35495469e8`, untouched = `True`).
- G1 (P0-01): Sealed U1 Wormhole role maps could drift on non-canonical dict key ordering; closed in U1.5 via canonical source_variable_roles & target_role_bindings with 100% permutation/JSON invariance.
- G2 (P1-01): Sealed U1 composed wormholes lacked implicit same-name scale normalization, negative-scale guard inequality flipping, component-update cascade, and fail-closed bound_wormhole_id enforcement; all closed in U1.5.
- G3 (P0-03/P2-02): Sealed U1 tracked active_queries_used in-memory after oracle return; closed in U1.5 via pre-call persistent theory.active_query_ledger with cold-resume idempotency and uniform active_query_points_per_call enforcement.
- G4 (P0-02): Sealed U1 m12_replay_config_v4 omitted PolicyGuidedRevisionEngine weights/hyperparameters and dynamic query/RNG context; closed in U1.5 with IEEE-754 exact policy weight binding and atomic dynamic context verification/restoration.
- G5 (P1-02/P2-01): Sealed U1 corroboration MDL depended on proposal.action label and underdetermined competitor pairing had a 0.45 loss-gap cutoff + winner_changed conflated incumbent confirmation; all closed in U1.5 + validated against MatchedRandomQuery control.
- G6 (P1-03/P1-04): Sealed U1 offline training extracted features pre-intake (vs post-intake online), used a +1 step-simulator in inner CV, and fitted log1p cost on V>0 rows only; closed in U1.5 via shared post-intake prepare_revision_context, real guided-rollout 5-fold CV, and unconditional Quasi-Poisson arithmetic-mean E[V_inc | s, a].
- G7 (P1-05/P1-06): Sealed Track U1-B evaluated policy arms on the default legacy_mdl base engine and reported online V only; U1.5 adds prospective U1-Joint (N=20 neutral-ID worlds) with ALL 4 arms trained/calibrated/evaluated on the unified corroboration_aware + predictive_underdetermination engine plus a separated native-unit cost ledger (C_collect, C_train, C_CV, C_online, C_query).
