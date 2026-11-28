# `M10.2.1` Zero-Paid-LLM Audit Closure, 2D Activity×Outcome Ledger, and Protocol/Infra Errata (`V01–V12`)

> **Sealed Errata Directory**: `docs/evidence/m10_2_1_audit_closure_and_errata_20261129/` (`paid_llm_calls = 0`, `SHA256SUMS.txt` verified; `24` confirmation streams / `1,526` external probe receipts and `2` real `M10.2` withdrawal tickets independently verified).

> **Protocol Disclosure & Dual-SHA Provenance Banner (`M10.2.1` Zero-LLM Audit Calibration)**
> - `usage_completeness`: **`partial_unknown_usage`** (`14` / `3,309` confirmation logical calls with unknown usage: `Mono=0, Eager=8, Hegel=6`)
> - `execution_completeness`: **`contains_infrastructure_interruptions`** (`13` UUID-matched external `codex-router` `ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` `NameError` calls + `1` planner call `dcc91322d0494a07aabe6e1fbd0c4863` without preserved `stderr`; `4` episodes affected; `H = 12` is NOT a clean pre-fault checkpoint)
> - `equal_pre_llm_probe_cap_verified`: **`false`** (configured cap `4`, but `Eager` `68` episodes and `Hegel_Selective` `54` episodes executed an uncounted extra pre-LLM health CV probe after `4` counted pre-probes before the first paid LLM call; conservative novel-code-map lower bound `Eager >= 11`, `Selective >= 2`)
> - `primary_quality_claim`: **`observed_pipeline_outcome_with_protocol_deviations`**
> - `reported_original_score_preserved`: **`true`** (original `run_id = m102_confirmation_20261128T145036Z_a032935b`, protocol SHA `bd6cb66f0f505253de8a01b237d801745f051b8e7e0d8b6f422dbbb18289fa43`, summary SHA `dfc0ab5a40e3014e9eaaecf97e91768acee1dce0df65192132e53ad5b9f14172`, and raw scores/ledgers preserved untouched)
> - **Execution Freeze vs Delivery HEAD SHA**: Paid execution commits (`5001ba914` dev & `d8d15a8ab` confirmation, `2,727` `.py` files) shared `source_tree_sha256 = 4a086673a3bbab4b85d403b24a6ec2c439a76246484743f9204f32c134e2a8a9`; post-run delivery anchor `7195c936c` has `source_tree_sha256 = 8bc79da8d20f96c935d73caac8530aa5aff3ccf196470269c8f9eace97d40a3d` (external `codex-router` outside repo tree hash). See companion errata [docs/58b_M10_2_1_Audit_Closure_and_Errata.md](58b_M10_2_1_Audit_Closure_and_Errata.md).

## 1. `V01` (P0) — Extra Pre-LLM Health CV Probe Errata & `conf_m102_b01 / Hegel / S10` Timeline

- **Recomputed Counts**: `Flat_Monolithic` had `0` health probes; `Eager_BoundedDAG` had `79` total health probes, of which **`68` episodes** occurred after `4` pre-probes before the episode's first paid LLM call (conservative strictly novel code-map lower bound with all `4` prior traces present: **`>= 11`**, wide unmatched `33`); `Hegel_Selective` had `63` total health probes, of which **`54` episodes** occurred after `4` pre-probes before the first paid LLM call (conservative lower bound: **`>= 2`**, wide unmatched `24`).
- **Exemplar (`conf_m102_b01 / Hegel_SelectiveBoundedDAG_Online / S10`)**: First paid LLM call `dffb7d8fca274308983d54e8efdb104e` started at `2026-11-28T15:51:18.085485+00:00`, immediately after `5` container CV probes:

| Pre-Call # | `probe_id` | `probe_kind` | `executed_utc` | `dag_id` | `node_code_shas` | `cv_metrics` | Counted in `pre_probes_used`? |
|---:|---|---|---|---|---|---|---|
| `1` | `m102p_45fd069083a84825` | `pre_llm_dag_probe` | `2026-11-28T15:51:06.759084+00:00` | `dag_06` | `{"node_00": "5dc93da6397c1829c962dc50f63d13769284e7153c151d05b4a76fcad5c0e482", "node_01": "fb16ab30b10dc2b8bff66984afc0f44457757bd1acb436bed387ac33dffdb0a6"}` | `{"public_cv_traj_mae": 0.294574, "public_cv_y_mae": 0.261208}` | `True` |
| `2` | `m102p_84c94e6828534bcd` | `pre_llm_compositional_replay_probe` | `2026-11-28T15:51:09.726587+00:00` | `dag_10_r00` | `{"node_00": "238c756c5afbc0ade44fd1a19612367f39ca0e645f1f4b168af6045db7264510", "node_01": "fb16ab30b10dc2b8bff66984afc0f44457757bd1acb436bed387ac33dffdb0a6"}` | `{"public_cv_traj_mae": 0.135915, "public_cv_y_mae": 0.234963}` | `True` |
| `3` | `m102p_4111be5ba2ce415b` | `pre_llm_compositional_replay_probe` | `2026-11-28T15:51:12.478600+00:00` | `dag_10_r01` | `{"node_00": "726f8afa13d8214078d02e9008ac68f0d09a164d65cd64ba0fd1e2bb626b1cab", "node_01": "fb16ab30b10dc2b8bff66984afc0f44457757bd1acb436bed387ac33dffdb0a6"}` | `{"public_cv_traj_mae": 0.122691, "public_cv_y_mae": 0.144474}` | `True` |
| `4` | `m102p_647f33df6bac4504` | `pre_llm_alt_verified_dag_probe` | `2026-11-28T15:51:15.214843+00:00` | `dag_08` | `{"node_00": "fcecaab915da4c1d43bad68fcd67369624fad00f0afe606a60e6f1aebc6506d8"}` | `{"public_cv_traj_mae": 0.245343, "public_cv_y_mae": 0.202545}` | `True` |
| `5` | `m102p_9c338fc4bea046db` | `dag_node_health_probe` | `2026-11-28T15:51:18.084278+00:00` | `dag_10` | `{"node_00": "238c756c5afbc0ade44fd1a19612367f39ca0e645f1f4b168af6045db7264510", "node_01": "8dcdc3f5e73aa7d75f6cda4b3db2105a6350a813731e0a782a62463c79468b7a"}` | `{"public_cv_traj_mae": 0.239054, "public_cv_y_mae": 0.112297}` | `False` |

## 2. `V02` (P0) — All `14` Unknown-Usage Calls, `4` Affected Episodes, & Algebraic Sensitivity Bounds

- **Strict Provenance Distinction**: **`13` calls** are exact-UUID matched in `01_decision_provenance_dag.json` to `name 'ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC' is not defined`; **`1` call** (`dcc91322d0494a07aabe6e1fbd0c4863`, `Eager b02/S11` `edit_plan_call_failed`, `rc=2`) did NOT preserve `stderr` in the sealed episode log.
- **Current Local Router Inspection**: `/home/erzhu419/mine_code/Auto-claude-code-research-in-sleep/mcp-servers/web-md-relay/codex_account_router.py` (SHA-256 `18ad57c17f031aa00f631be4370799a5ab3f645ee674683fe2235a78f700f051`) defines `ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC = 180.0` at line `73` (external router was outside repo tree hash during the confirmation run; historical unknowns remain `x >= 0`).
- **Algebraic Sensitivity Bounds**: `Delta_C_H_M = 1117083 + x_H >= 1,117,083 v2` (never flips sign); `Delta_C_H_E = -1277984 + x_H - x_E`, flipping sign only if `x_H - x_E > 1,277,984` (`U < 212997.33 v2` per H call if `x_E = 0`; max known single-call `116,100 v2` is an empirical reference scenario only). Stratum B `H − M = -437,377 v2` has exact `0` unknown calls.

### 2.1 Complete Table of All `14` Unknown-Usage Attempts

| Global # | `call_uuid` | World / Arm / Step | `call_role` (`original`) | `utc_started_at` | `rc` / `wall_ms` | `stderr` Preserved? | Verified Error Summary |
|---:|---|---|---|---|---|---|---|
| `3192` | `771f93c7d93d400c8a8c54f3179800b0` | `conf_m102_a03` / `Hegel_SelectiveBoundedDAG_Online` / `S14` | `dag_merge_withdrawal_repair` (`orig=None`) | `2026-11-28T16:34:34.139018+00:00` | `2` / `20662.14ms` | `True` | `NameError: ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` |
| `3193` | `82105ab8421d4ef58acc6537e16d20af` | `conf_m102_b02` / `Eager_BoundedDAG_Online` / `S10` | `dag_failed_search` (`orig=dag_compile_and_node_synthesis`) | `2026-11-28T16:34:35.937393+00:00` | `2` / `2232.7ms` | `True` | `NameError: ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` |
| `3194` | `65c17ff1326749239d917b432057c372` | `conf_m102_b02` / `Eager_BoundedDAG_Online` / `S10` | `dag_failed_search` (`orig=dag_compile_and_node_synthesis`) | `2026-11-28T16:34:42.634748+00:00` | `2` / `50.21ms` | `True` | `NameError: ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` |
| `3195` | `4fcd418911234b78a6d231411809033c` | `conf_m102_b02` / `Eager_BoundedDAG_Online` / `S10` | `dag_failed_search` (`orig=dag_compile_and_node_synthesis`) | `2026-11-28T16:34:52.695580+00:00` | `2` / `46.75ms` | `True` | `NameError: ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` |
| `3196` | `02ac475337634bf89dc763f0d2e9d78b` | `conf_m102_a03` / `Hegel_SelectiveBoundedDAG_Online` / `S14` | `dag_merge_withdrawal_repair` (`orig=None`) | `2026-11-28T16:34:59.264058+00:00` | `2` / `47.11ms` | `True` | `NameError: ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` |
| `3197` | `3f3201ca10da4334b6a4944e1ec2dd82` | `conf_m102_b02` / `Eager_BoundedDAG_Online` / `S10` | `dag_merge_withdrawal_repair` (`orig=None`) | `2026-11-28T16:35:01.427291+00:00` | `2` / `47.58ms` | `True` | `NameError: ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` |
| `3198` | `7d4ec37553ec45deaf5c101595d24492` | `conf_m102_b02` / `Eager_BoundedDAG_Online` / `S10` | `dag_merge_withdrawal_repair` (`orig=None`) | `2026-11-28T16:35:06.483214+00:00` | `2` / `46.13ms` | `True` | `NameError: ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` |
| `3199` | `943b95b9fb3345e3a70e88010322aaa1` | `conf_m102_a03` / `Hegel_SelectiveBoundedDAG_Online` / `S14` | `dag_merge_withdrawal_repair` (`orig=None`) | `2026-11-28T16:35:09.323595+00:00` | `2` / `47.15ms` | `True` | `NameError: ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` |
| `3200` | `e6e41fdd39b94570a5954b18cef4f8e0` | `conf_m102_b02` / `Eager_BoundedDAG_Online` / `S10` | `dag_merge_withdrawal_repair` (`orig=None`) | `2026-11-28T16:35:16.003216+00:00` | `2` / `52.33ms` | `True` | `NameError: ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` |
| `3201` | `110bb8a28aa040898cc9d7101f3cb250` | `conf_m102_a03` / `Hegel_SelectiveBoundedDAG_Online` / `S15` | `stream_solve` (`orig=None`) | `2026-11-28T16:35:27.677147+00:00` | `2` / `53.55ms` | `True` | `NameError: ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` |
| `3202` | `dcc91322d0494a07aabe6e1fbd0c4863` | `conf_m102_b02` / `Eager_BoundedDAG_Online` / `S11` | `dag_failed_search` (`orig=dag_structure_proposal`) | `2026-11-28T16:35:31.960787+00:00` | `2` / `52.14ms` | `False` | `stderr not preserved in sealed log (edit_plan_call_failed)` |
| `3203` | `b8ee128a399e484c8e59f4e9383d5cdb` | `conf_m102_a03` / `Hegel_SelectiveBoundedDAG_Online` / `S15` | `stream_solve` (`orig=None`) | `2026-11-28T16:35:32.738467+00:00` | `2` / `50.19ms` | `True` | `NameError: ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` |
| `3204` | `2ebfb295c3334ea78800c2943d69f30b` | `conf_m102_b02` / `Eager_BoundedDAG_Online` / `S11` | `dag_merge_withdrawal_repair` (`orig=None`) | `2026-11-28T16:35:35.899719+00:00` | `2` / `20623.25ms` | `True` | `NameError: ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` |
| `3205` | `192a45c29eea4d6e87a7b72ed08848d3` | `conf_m102_a03` / `Hegel_SelectiveBoundedDAG_Online` / `S15` | `stream_solve` (`orig=None`) | `2026-11-28T16:35:42.797609+00:00` | `2` / `2293.61ms` | `True` | `NameError: ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` |

### 2.2 All `4` Directly Affected Episodes & Stale `execution_mode` Audit

- All-role zero-call **pass** counts (`Mono=38`, `Eager=37`, `Hegel=39`) are computed from UUID call receipts and are uncontaminated by the `3` failed episodes' stale `zero_llm_replay` default label.

| World ID | Arm | Step | Unk / Total Calls | Turns | Candidate Status | Verifier Status | Raw `strict_pass` | Recorded `execution_mode` | Errata Classification |
|---|---|---|---|---:|---|---|---|---|---|
| `conf_m102_b02` | `Eager_BoundedDAG_Online` | `S10` | `6 / 13` | `8` | `no_candidate` | `not_evaluated` | **`False`** | `zero_llm_replay` (`stale_bug=True`) | `infra_interrupted_no_candidate_not_evaluated` |
| `conf_m102_b02` | `Eager_BoundedDAG_Online` | `S11` | `2 / 13` | `10` | `candidate_delivered` | `evaluated` | **`True`** | `llm_merge_fallback` (`stale_bug=False`) | `infra_interrupted_edit_plan_and_fallback_retry_recovered_pass_path_altered` |
| `conf_m102_a03` | `Hegel_SelectiveBoundedDAG_Online` | `S14` | `3 / 18` | `15` | `no_candidate` | `not_evaluated` | **`False`** | `zero_llm_replay` (`stale_bug=True`) | `infra_interrupted_no_candidate_not_evaluated` |
| `conf_m102_a03` | `Hegel_SelectiveBoundedDAG_Online` | `S15` | `3 / 3` | `1` | `no_candidate` | `not_evaluated` | **`False`** | `zero_llm_replay` (`stale_bug=True`) | `infra_interrupted_no_candidate_not_evaluated` |

## 3. `V03` (P1) — Complete 2D `activity_role × outcome` Cost Ledger

| Actual Computation Activity | `Flat_Monolithic` (`v2`) | `Eager_BoundedDAG` (`v2`) | `Hegel_Selective` (`v2`) | `Hegel − Mono` Delta |
|---|---:|---:|---:|---:|
| **All solving / node synthesis / monolithic fallback** (incl. Selective failed node synth `2,019,827`, rewire synth `495,713`, mono fallback `1,905,237`) | `20,624,120` | `21,682,817` | **`19,989,164`** | **`-634,956` (`-3.08%`)** |
| **All structural proposals** (completed `1,276,275` + failed `142,387`; `Eager` incl. `231,936` failed) | `0` | `1,551,704` | **`1,418,662`** | **`+1,418,662`** |
| **Feasible-domain guard induction (`guard_induction`)** | `2,912,128` | `2,696,794` | **`3,245,505`** | **`+333,377`** |
| **Total Known `Scope-1` (Exact Conservation)** | **`23,536,248`** | **`25,931,315`** | **`24,653,331`** | **`+1,117,083` (`+4.75%`)** |

| Arm | Fine `activity_role` | Call/Episode `outcome` | Logical Calls | Unknown Attempts | Known `proxy_v2` |
|---|---|---|---:|---:|---:|
| `Flat_MonolithicArchive_Online` | `guard_induction` | `public_accepted_private_oracle_rejected` | `1` | `0` | **`21,987`** |
| `Flat_MonolithicArchive_Online` | `guard_induction` | `public_and_private_strict_pass` | `76` | `0` | **`2,890,141`** |
| `Flat_MonolithicArchive_Online` | `monolithic_stream_solve` | `episode_aborted_no_public_candidate` | `14` | `0` | **`412,660`** |
| `Flat_MonolithicArchive_Online` | `monolithic_stream_solve` | `public_accepted_private_oracle_rejected` | `14` | `0` | **`316,573`** |
| `Flat_MonolithicArchive_Online` | `monolithic_stream_solve` | `public_and_private_strict_pass` | `915` | `0` | **`19,894,887`** |
| `Eager_BoundedDAG_Online` | `dag_node_code_synthesis` | `infra_interrupted_unknown_usage_attempt` | `3` | `3` | **`0`** |
| `Eager_BoundedDAG_Online` | `dag_node_code_synthesis` | `public_accepted_private_oracle_rejected` | `56` | `0` | **`1,246,266`** |
| `Eager_BoundedDAG_Online` | `dag_node_code_synthesis` | `public_and_private_strict_pass` | `574` | `0` | **`11,945,590`** |
| `Eager_BoundedDAG_Online` | `dag_node_code_synthesis` | `public_gate_scientific_or_schema_rejected` | `138` | `0` | **`3,525,007`** |
| `Eager_BoundedDAG_Online` | `dag_structure_proposal` | `episode_aborted_no_public_candidate` | `1` | `0` | **`18,928`** |
| `Eager_BoundedDAG_Online` | `dag_structure_proposal` | `infra_interrupted_unknown_usage_attempt` | `1` | `1` | **`0`** |
| `Eager_BoundedDAG_Online` | `dag_structure_proposal` | `public_accepted_private_oracle_rejected` | `5` | `0` | **`112,066`** |
| `Eager_BoundedDAG_Online` | `dag_structure_proposal` | `public_and_private_strict_pass` | `70` | `0` | **`1,188,774`** |
| `Eager_BoundedDAG_Online` | `dag_structure_proposal` | `public_gate_scientific_or_schema_rejected` | `13` | `0` | **`231,936`** |
| `Eager_BoundedDAG_Online` | `guard_induction` | `public_accepted_private_oracle_rejected` | `5` | `0` | **`293,353`** |
| `Eager_BoundedDAG_Online` | `guard_induction` | `public_and_private_strict_pass` | `66` | `0` | **`2,403,441`** |
| `Eager_BoundedDAG_Online` | `monolithic_fallback_solve` | `episode_aborted_no_public_candidate` | `112` | `0` | **`3,233,599`** |
| `Eager_BoundedDAG_Online` | `monolithic_fallback_solve` | `infra_interrupted_unknown_usage_attempt` | `4` | `4` | **`0`** |
| `Eager_BoundedDAG_Online` | `monolithic_fallback_solve` | `public_and_private_strict_pass` | `59` | `0` | **`1,463,298`** |
| `Eager_BoundedDAG_Online` | `rewire_or_merge_node_synthesis` | `episode_aborted_no_public_candidate` | `12` | `0` | **`269,057`** |
| `Hegel_SelectiveBoundedDAG_Online` | `dag_node_code_synthesis` | `container_timeout_or_runtime_rejected` | `12` | `0` | **`284,881`** |
| `Hegel_SelectiveBoundedDAG_Online` | `dag_node_code_synthesis` | `public_accepted_private_oracle_rejected` | `35` | `0` | **`744,108`** |
| `Hegel_SelectiveBoundedDAG_Online` | `dag_node_code_synthesis` | `public_and_private_strict_pass` | `504` | `0` | **`10,163,965`** |
| `Hegel_SelectiveBoundedDAG_Online` | `dag_node_code_synthesis` | `public_gate_scientific_or_schema_rejected` | `72` | `0` | **`1,734,946`** |
| `Hegel_SelectiveBoundedDAG_Online` | `dag_structure_proposal` | `container_timeout_or_runtime_rejected` | `1` | `0` | **`18,096`** |
| `Hegel_SelectiveBoundedDAG_Online` | `dag_structure_proposal` | `public_accepted_private_oracle_rejected` | `3` | `0` | **`62,664`** |
| `Hegel_SelectiveBoundedDAG_Online` | `dag_structure_proposal` | `public_and_private_strict_pass` | `62` | `0` | **`1,213,611`** |
| `Hegel_SelectiveBoundedDAG_Online` | `dag_structure_proposal` | `public_gate_scientific_or_schema_rejected` | `6` | `0` | **`124,291`** |
| `Hegel_SelectiveBoundedDAG_Online` | `guard_induction` | `public_accepted_private_oracle_rejected` | `3` | `0` | **`108,460`** |
| `Hegel_SelectiveBoundedDAG_Online` | `guard_induction` | `public_and_private_strict_pass` | `73` | `0` | **`3,137,045`** |
| `Hegel_SelectiveBoundedDAG_Online` | `monolithic_fallback_solve` | `episode_aborted_no_public_candidate` | `2` | `0` | **`12,628`** |
| `Hegel_SelectiveBoundedDAG_Online` | `monolithic_fallback_solve` | `infra_interrupted_unknown_usage_attempt` | `3` | `3` | **`0`** |
| `Hegel_SelectiveBoundedDAG_Online` | `monolithic_fallback_solve` | `public_accepted_private_oracle_rejected` | `14` | `0` | **`391,160`** |
| `Hegel_SelectiveBoundedDAG_Online` | `monolithic_fallback_solve` | `public_and_private_strict_pass` | `63` | `0` | **`1,501,449`** |
| `Hegel_SelectiveBoundedDAG_Online` | `monolithic_stream_solve` | `infra_interrupted_unknown_usage_attempt` | `3` | `3` | **`0`** |
| `Hegel_SelectiveBoundedDAG_Online` | `monolithic_stream_solve` | `public_accepted_private_oracle_rejected` | `14` | `0` | **`340,307`** |
| `Hegel_SelectiveBoundedDAG_Online` | `monolithic_stream_solve` | `public_and_private_strict_pass` | `189` | `0` | **`4,320,007`** |
| `Hegel_SelectiveBoundedDAG_Online` | `rewire_or_merge_node_synthesis` | `public_and_private_strict_pass` | `21` | `0` | **`495,713`** |

## 4. `V04 / V06 / V12` — Compositional Probe Taxonomy, `U02` Scope, & `U09` Residual Disclosure

- **`V04` Compositional Replay Probe Taxonomy**: `Eager` `163` total (`13` accepted, `76` numerical, `74` `schema/interface`, `48` `KeyError: 'train'`); `Hegel_Selective` `142` total (`5` accepted, `42` numerical, `92` `schema/interface`, `3` `DAG invariant` = `95/142` [`66.9%`], incl. `58` `KeyError: 'train'`, exemplified by `dag_05_r00`, `dag_05_r02`).
- **`V06 / U02` Historical Guard Scope**: `86` historical post-overlap unadopted calls (`1,663,837 v2` across `43` steps) vs `10/64` sealed end-of-step snapshots (`10` calls / `249,347 v2`) matching the `M10.2` production skip predicate (step-end != pre-call state; no counterfactual savings claimed).
- **`V12 / U09` Residual & Empirical Risk Gate Disclosure**: `alpha_m100_c03/S1` remains `production_schema_valid = True` in `04_u09_t05_t06_production_gate_regression.json`; the two rejections have `null` values for `errors` and `raw_stdout` in the sealed regression artifact. Wrapper-only local replay produced `alpha_m100_c03/S4` → `ModuleNotFoundError: No module named '_verified_upstream'`, `beta_m100_c04/S5` → `ModuleNotFoundError: No module named '_verified_downstream'`. With the sealed dependencies restored, Alpha S4 passed the public schema. Its sealed pre-LLM scientific gate rejected the earlier candidate for `weights_prediction_handoff_mismatch:0.082552`, `tail_coefficients_handoff_mismatch:0.098786`, `RATE_ERROR:rate_mae_exceeded:0.077360`. Beta S5 was rejected by T06 (`kkt_uncertainty_budget_exceeded:conservative_gap=20.23336388>tol=0.00020000`). The Beta KKT perturbation bound is an empirical risk gate. Cross-milestone context: `M10.0` achieved `-33.32%` vs monolithic (`8/8`, `p = 0.0078125`) and non-significant `-9.94%` (`p = 0.21875`) vs plain modular table; `M10.0.1` scalar AST lifter audit covered `32/32` `lifter_unsupported` archived solvers.

## 5. `V10` (P2) — Legacy Rounded vs Unrounded Full-Precision CIs & Structured `K*` (`0` NI Boolean Flips)

| Comparison | Stratum | Legacy 2-Decimal Rounded Boot CI | **Unrounded Full-Precision Boot 95% CI** | Paired-`t` 95% CI | Boot NI (`t` NI) |
|---|---|---|---|---|---|
| `Hegel_Selective_minus_Flat_Monolithic` | `pooled_all (n=8)` | `[-11pp, +1pp]` | **`[-10.9375pp, +0.78125pp]`** | `[-11.7750pp, +3.9625pp]` | `False` (`t`: `False`) |
| `Hegel_Selective_minus_Eager_BoundedDAG` | `pooled_all (n=8)` | `[-4pp, +16pp]` | **`[-3.90625pp, +15.625pp]`** | `[-7.7246pp, +17.0996pp]` | `True` (`t`: `False`) |
| `Hegel_Selective_minus_Flat_Monolithic` | `stratum_a_seen_topology (n=4)` | `[-19pp, 0pp]` | **`[-18.75pp, 0pp]`** | `[-26.6384pp, +11.0134pp]` | `False` (`t`: `False`) |
| `Hegel_Selective_minus_Eager_BoundedDAG` | `stratum_a_seen_topology (n=4)` | `[-9pp, +6pp]` | **`[-9.375pp, +6.25pp]`** | `[-16.4802pp, +13.3552pp]` | `False` (`t`: `False`) |
| `Hegel_Selective_minus_Flat_Monolithic` | `stratum_b_combined (n=4)` | `[-5pp, +5pp]` | **`[-4.6875pp, +4.6875pp]`** | `[-8.1202pp, +8.1202pp]` | `True` (`t`: `False`) |
| `Hegel_Selective_minus_Eager_BoundedDAG` | `stratum_b_combined (n=4)` | `[0pp, +28pp]` | **`[0pp, +28.125pp]`** | `[-17.6278pp, +39.5028pp]` | `True` (`t`: `False`) |
| `Hegel_Selective_minus_Flat_Monolithic` | `stratum_b1_unseen_static_topology (n=2)` | `[0pp, 0pp]` | **`[0pp, 0pp]`** | `[0pp, 0pp]` | `True` (`t`: `True`) |
| `Hegel_Selective_minus_Eager_BoundedDAG` | `stratum_b1_unseen_static_topology (n=2)` | `[+6pp, +38pp]` | **`[+6.25pp, +37.5pp]`** | `[-176.6594pp, +220.4094pp]` | `True` (`t`: `False`) |
| `Hegel_Selective_minus_Flat_Monolithic` | `stratum_b2_shift_order_and_regime_switch (n=2)` | `[-6pp, +6pp]` | **`[-6.25pp, +6.25pp]`** | `[-79.4138pp, +79.4138pp]` | `False` (`t`: `False`) |
| `Hegel_Selective_minus_Eager_BoundedDAG` | `stratum_b2_shift_order_and_regime_switch (n=2)` | `[0pp, 0pp]` | **`[0pp, 0pp]`** | `[0pp, 0pp]` | `True` (`t`: `True`) |

| Comparison | Scope / Cluster | Quality Met? | Known Cost Crossover | Finite Window Reached? | Usage Completeness | Robust to `x >= 0`? | Legacy `K*` |
|---|---|---|---|---|---|---|---|
| `Hegel_Selective_minus_Flat_Monolithic` | `pooled_all_n8` | `False` | `None` | `False` | `partial_unknown_usage` | `N/A` | `unknown_partial_usage` |
| `Hegel_Selective_minus_Flat_Monolithic` | `conf_m102_a01` | `False` (`15` vs `16`) | `5` | `False` | `complete` | `True` | `not_reached` |
| `Hegel_Selective_minus_Flat_Monolithic` | `conf_m102_a02` | `True` (`15` vs `15`) | `None` | `False` | `complete` | `True` | `not_reached` |
| `Hegel_Selective_minus_Flat_Monolithic` | `conf_m102_a03` | `False` (`11` vs `15`) | `None` | `False` | `partial_unknown_usage_hegel_arm_only` | `True` | `not_reached` |
| `Hegel_Selective_minus_Flat_Monolithic` | `conf_m102_a04` | `True` (`16` vs `16`) | `None` | `False` | `complete` | `True` | `not_reached` |
| `Hegel_Selective_minus_Flat_Monolithic` | `conf_m102_b01` | `True` (`16` vs `16`) | `None` | `False` | `complete` | `True` | `not_reached` |
| `Hegel_Selective_minus_Flat_Monolithic` | `conf_m102_b02` | `True` (`16` vs `16`) | `9` | `True` | `complete` | `True` | `9` |
| `Hegel_Selective_minus_Flat_Monolithic` | `conf_m102_b03` | `True` (`16` vs `15`) | `1` | `True` | `complete` | `True` | `1` |
| `Hegel_Selective_minus_Flat_Monolithic` | `conf_m102_b04` | `False` (`15` vs `16`) | `None` | `False` | `complete` | `True` | `not_reached` |
| `Hegel_Selective_minus_Eager_BoundedDAG` | `pooled_all_n8` | `True` | `5` | `True` | `partial_unknown_usage` | `N/A` | `unknown_partial_usage` |
| `Hegel_Selective_minus_Eager_BoundedDAG` | `conf_m102_a01` | `False` (`15` vs `16`) | `None` | `False` | `complete` | `True` | `not_reached` |
| `Hegel_Selective_minus_Eager_BoundedDAG` | `conf_m102_a02` | `True` (`15` vs `14`) | `1` | `True` | `complete` | `True` | `1` |
| `Hegel_Selective_minus_Eager_BoundedDAG` | `conf_m102_a03` | `False` (`11` vs `13`) | `None` | `False` | `partial_unknown_usage_hegel_arm_only` | `True` | `not_reached` |
| `Hegel_Selective_minus_Eager_BoundedDAG` | `conf_m102_a04` | `True` (`16` vs `15`) | `None` | `False` | `complete` | `True` | `not_reached` |
| `Hegel_Selective_minus_Eager_BoundedDAG` | `conf_m102_b01` | `True` (`16` vs `15`) | `15` | `True` | `complete` | `True` | `15` |
| `Hegel_Selective_minus_Eager_BoundedDAG` | `conf_m102_b02` | `True` (`16` vs `10`) | `5` | `True` | `partial_unknown_usage_baseline_arm_only` | `True` | `5` |
| `Hegel_Selective_minus_Eager_BoundedDAG` | `conf_m102_b03` | `True` (`16` vs `16`) | `None` | `False` | `complete` | `True` | `not_reached` |
| `Hegel_Selective_minus_Eager_BoundedDAG` | `conf_m102_b04` | `True` (`15` vs `15`) | `None` | `False` | `complete` | `True` | `not_reached` |

## 6. Supported Claims vs Narrowed/Withdrawn Claims (`01_Targeted_Closure_Plan_ZH.md` §4I)

| Topic ID | Evidence-Supported Claim Retained | Narrowed or Withdrawn Claim |
|---|---|---|
| `C1_prescribed_interface_m10_0` | Under a prescribed 2-stage interface (`M10.0`), confirmed `-33.32%` Scope-1 cost reduction vs monolithic (`8/8` clusters cheaper, `p = 0.0078125`), while plain-dict substrate parity is `16/16`. | Does NOT prove arbitrary modularization or graph containers beat plain modular tables (`-9.94%`, `p = 0.21875` vs `Flat_PlainModuleRegistry_Online` was not statistically significant). |
| `C2_descaffolding_and_ast_heuristic_v09` | Prompts remove explicit `panel_a/b/c` splitting recipes (`a03/S3` initial request SHA verified), and `M10.2` discovers genuine multi-node DAGs (`K=3,4`, shared fan-out `exec_count==1`) with `5` solver-free compositional passes. | Withdrawn any claim of zero domain priors or formal AST separability proofs: public `study` dicts retain symmetric auxiliary calibration sub-tables, investment-gate `stat_00..stat_17` groups encode domain structure, and `inspect_monolithic_code_ast_separability` is a bounded syntactic heuristic with known dead-code/alias false positives and false negatives. |
| `C3_pooled_unknown_cut_economics_v03` | Against an equal-info monolithic baseline that copies helper functions in-code, known pooled `M10.2` `Scope-1` cost is `+4.75%` (`+1,117,083 v2`, `p = 0.4531`), decomposed by actual activity into `-634,956 v2` (`-3.08%`) all solving/synthesis/fallback + `1,418,662 v2` proposals + `333,377 v2` guards. | Retired conditional pure-solve vs external-shell-tax bucketing (which excluded failed node synthesis and fallback solves); conversely, does NOT claim no unknown-cut method could ever amortize. |
| `C4_selective_vs_eager_and_protocol_deviations_v01_v02` | Observed `Hegel_Selective` (`120/128`) incurred fewer failed-surgery/fallback paths than `Eager_BoundedDAG` (`114/128`, `7` vs `14` failed-search events, `-4.93%` known `Scope-1`). | Withdrawn clean single-factor Equal-4-Probe causal confirmation claim on the sealed run: `Eager` (`68` eps, `>=11` novel) and `Selective` (`54` eps, `>=2` novel) ran an uncounted extra pre-LLM health CV probe (`V01`), external `codex-router` `rc=2` interrupted `4` episodes (`V02`), and `H = 12` is NOT pre-fault. |
| `C5_stratum_b_sublayers_v10_v11` | On held-out Stratum B (`n=4`), `Hegel_Selective` tied `Mono` `63/64` vs `63/64` (unrounded bootstrap 95% CI `[-4.6875, +4.6875]pp`, exact `0` unknown attempts, `-437,377 v2` / `-3.49%`, `p = 0.625`). | Paired-`t(df=3)` 95% CI is `[-8.1202, +8.1202]pp`, `B1` (`n=2`) `[0, 0]` is a degenerate zero-variance sample interval rather than population equivalence, and `B` splits into `B1` (`n=2` static topologies) + `B2` (`n=2` shift order/regime switch). |
| `C6_runtime_access_hydration_and_guards_v05_v06_v07_v08_v12` | `1,526/1,526` external probe receipts and `2/2` real `M10.2` withdrawal tickets (`runtime_interface_healthy`) pass FK checks; `_TrackedPayloadDict` enforces runtime edge-access tracking; `M10.2.1` code closes `V01/V02/V04/V05/V06/V07` wiring gaps. | Runtime key-read + novel-numeric checks verify edge execution/access rather than causal edge necessity (`V08`); original `M10.2` `G4` verified graph/receipt loading + routing parity while full online policy state (`consecutive_failed_dag_searches`, archive) was completed in `M10.2.1` (`V07`); `U02` `86` calls are historical post-overlap waste (`10` step-end skip matches = `249,347 v2`, `0` counterfactual savings claimed, `V06`); `T05/T06` leave `alpha_m100_c03/S1` and dependency-restored `alpha_m100_c03/S4` passing the public schema. Dependency-restored `beta_m100_c04/S5` is rejected by the empirical KKT uncertainty gate (`V12`). |
