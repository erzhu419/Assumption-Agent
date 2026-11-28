# `M10.2.1` 零付费模型审计闭环、二维活动成本账本与协议/故障勘误报告（`V01–V12`）

> **封存证据目录**：`docs/evidence/m10_2_1_audit_closure_and_errata_20261129/`（`paid_llm_calls = 0`，全部 SHA-256 清单核验通过；`24` 条确认流 / `1,526` 份外部探针回执与 `2` 张真实 `M10.2` 撤回票原样验证通过）。

> **协议披露与双哈希溯源横幅（`M10.2.1` 审计校准，零付费模型调用）**
> - `usage_completeness`: **`partial_unknown_usage`**（确认集 `14` / `3,309` 次逻辑调用用量未知：`Mono=0, Eager=8, Hegel=6`）
> - `execution_completeness`: **`contains_infrastructure_interruptions`**（`13` 次逐 UUID 核实外部 `codex-router` `ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC` `NameError` + `1` 次规划调用 `dcc91322d0494a07aabe6e1fbd0c4863` 未保全 `stderr`；波及 `4` 幕，`H = 12` 并非故障前干净截点）
> - `equal_pre_llm_probe_cap_verified`: **`false`**（配置上限为 `4`，但 `Eager` `68` 幕、`Hegel_Selective` `54` 幕在 `4` 次调前探针之后、首次付费调用之前执行了额外健康完整 CV 探针；前 `4` 探针均有轨迹且代码图确定全新的保守下界为 `Eager >= 11`、`Selective >= 2`）
> - `primary_quality_claim`: **`observed_pipeline_outcome_with_protocol_deviations`**
> - `reported_original_score_preserved`: **`true`**（原确认运行 `m102_confirmation_20261128T145036Z_a032935b`、协议 SHA `bd6cb66f0f505253de8a01b237d801745f051b8e7e0d8b6f422dbbb18289fa43`、原汇总 SHA `dfc0ab5a40e3014e9eaaecf97e91768acee1dce0df65192132e53ad5b9f14172` 及原始得分/已知账本未做任何涂改）
> - **源码树冻结区分**：付费执行期（pre-dev `5001ba914` 与确认 `d8d15a8ab`，共 `2,727` 个 `.py` 文件）源码树 SHA-256 均为 `4a086673a3bbab4b85d403b24a6ec2c439a76246484743f9204f32c134e2a8a9`；交付锚点提交 `7195c936c` 因更新报告脚本等变为 `8bc79da8d20f96c935d73caac8530aa5aff3ccf196470269c8f9eace97d40a3d`（外部 `codex-router` 不在仓内源码树哈希范围）。详见配套勘误 [docs/58b_M10_2_1_Audit_Closure_and_Errata_ZH.md](58b_M10_2_1_Audit_Closure_and_Errata_ZH.md)。

## 1. `V01`（P0）— 调前额外健康完整 CV 探针勘误与 `conf_m102_b01 / Hegel / S10` 时间线

- **统计复算**：`Flat_Monolithic` 健康探针总数为 `0`；`Eager_BoundedDAG` 共 `79` 次健康探针，其中 **`68` 幕**发生在 `4` 次调前探针之后、首次付费调用之前（前 `4` 探针均有轨迹且代码图确定不同的保守下界 **`>= 11`**，宽口径未匹配 `33`）；`Hegel_Selective` 共 `63` 次健康探针，其中 **`54` 幕**发生在 `4` 次调前探针之后、首次付费调用之前（保守确定新代码图下界 **`>= 2`**，宽口径 `24`）。
- **典型强例（`conf_m102_b01 / Hegel_SelectiveBoundedDAG_Online / S10`）**：首次付费调用 `dffb7d8fca274308983d54e8efdb104e` 启动于 `2026-11-28T15:51:18.085485+00:00`，此前已完成 `5` 次容器公开 CV：

| 调前序号 | `probe_id` | `probe_kind` | `executed_utc` | `dag_id` | `node_code_shas` | `cv_metrics` | 计入原 `pre_probes_used`? |
|---:|---|---|---|---|---|---|---|
| `1` | `m102p_45fd069083a84825` | `pre_llm_dag_probe` | `2026-11-28T15:51:06.759084+00:00` | `dag_06` | `{"node_00": "5dc93da6397c1829c962dc50f63d13769284e7153c151d05b4a76fcad5c0e482", "node_01": "fb16ab30b10dc2b8bff66984afc0f44457757bd1acb436bed387ac33dffdb0a6"}` | `{"public_cv_traj_mae": 0.294574, "public_cv_y_mae": 0.261208}` | `True` |
| `2` | `m102p_84c94e6828534bcd` | `pre_llm_compositional_replay_probe` | `2026-11-28T15:51:09.726587+00:00` | `dag_10_r00` | `{"node_00": "238c756c5afbc0ade44fd1a19612367f39ca0e645f1f4b168af6045db7264510", "node_01": "fb16ab30b10dc2b8bff66984afc0f44457757bd1acb436bed387ac33dffdb0a6"}` | `{"public_cv_traj_mae": 0.135915, "public_cv_y_mae": 0.234963}` | `True` |
| `3` | `m102p_4111be5ba2ce415b` | `pre_llm_compositional_replay_probe` | `2026-11-28T15:51:12.478600+00:00` | `dag_10_r01` | `{"node_00": "726f8afa13d8214078d02e9008ac68f0d09a164d65cd64ba0fd1e2bb626b1cab", "node_01": "fb16ab30b10dc2b8bff66984afc0f44457757bd1acb436bed387ac33dffdb0a6"}` | `{"public_cv_traj_mae": 0.122691, "public_cv_y_mae": 0.144474}` | `True` |
| `4` | `m102p_647f33df6bac4504` | `pre_llm_alt_verified_dag_probe` | `2026-11-28T15:51:15.214843+00:00` | `dag_08` | `{"node_00": "fcecaab915da4c1d43bad68fcd67369624fad00f0afe606a60e6f1aebc6506d8"}` | `{"public_cv_traj_mae": 0.245343, "public_cv_y_mae": 0.202545}` | `True` |
| `5` | `m102p_9c338fc4bea046db` | `dag_node_health_probe` | `2026-11-28T15:51:18.084278+00:00` | `dag_10` | `{"node_00": "238c756c5afbc0ade44fd1a19612367f39ca0e645f1f4b168af6045db7264510", "node_01": "8dcdc3f5e73aa7d75f6cda4b3db2105a6350a813731e0a782a62463c79468b7a"}` | `{"public_cv_traj_mae": 0.239054, "public_cv_y_mae": 0.112297}` | `False` |

## 2. `V02`（P0）— 全部 `14` 次未知用量调用、受影响 `4` 幕明细与代数敏感性边界

- **严禁过度推断声明**：`14` 次未知用量调用中，**`13` 次**通过 `01_decision_provenance_dag.json` 逐 UUID 核实 `stderr` 为 `name 'ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC' is not defined`；**`1` 次**（`dcc91322d0494a07aabe6e1fbd0c4863`，`Eager b02/S11` `edit_plan_call_failed`，`rc=2`）在封存日志中未保存 `stderr` 正文，本文不宣称全部 `14` 次均已有封存错误正文。
- **本地路由器现行检查**：`/home/erzhu419/mine_code/Auto-claude-code-research-in-sleep/mcp-servers/web-md-relay/codex_account_router.py` 当前文件 SHA-256 为 `18ad57c17f031aa00f631be4370799a5ab3f645ee674683fe2235a78f700f051`，第 `73` 行已定义 `ACCOUNT_SWITCH_QUIET_WINDOW_DEFAULT_SEC = 180.0`（注：外部路由器在原运行期不在仓内源码树冻结哈希中，故历史 `x >= 0` 仍按未知非负用量保留）。
- **代数敏感性边界**：`Delta_C_H_M = 1117083 + x_H >= 1,117,083 v2`（任何非负补账均不可能反转为省算）；`Delta_C_H_E = -1277984 + x_H - x_E`，仅当 `x_H - x_E > 1,277,984` 时符号翻转（若保守取 `x_E = 0` 且每次 H 未知调用存在统一上界 `U`，则 `U < 212997.33 v2` 仍保持负号；最高已知单次 `116,100 v2` 仅作经验参考情景）。B 层 `H − M = -437,377 v2` 两臂未知调用数为 `0`。

### 2.1 全部 `14` 次未知用量调用逐条清单

| 全局序号 | `call_uuid` | 流 / 臂 / 步 | `call_role` (`original`) | `utc_started_at` | 退出码 / 墙钟 | 封存 `stderr`? | 核实诊断摘要 |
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

### 2.2 直接受影响的 `4` 幕与失败幕默认 `execution_mode` 误标说明

- 全角色零调用**通过**计数（`Mono=38`、`Eager=37`、`Hegel=39`）按实际 UUID 独立重算，未受 `3` 幕陈旧 `zero_llm_replay` 标签污染。

| 簇 ID | 实验臂 | 步 | 未知 / 总调用 | 轮数 | 候选状态 | 私判状态 | 保留原 `strict_pass` | 原记录 `execution_mode` | 勘误轨迹分类 |
|---|---|---|---|---:|---|---|---|---|---|
| `conf_m102_b02` | `Eager_BoundedDAG_Online` | `S10` | `6 / 13` | `8` | `no_candidate` | `not_evaluated` | **`False`** | `zero_llm_replay` (`stale_bug=True`) | `infra_interrupted_no_candidate_not_evaluated` |
| `conf_m102_b02` | `Eager_BoundedDAG_Online` | `S11` | `2 / 13` | `10` | `candidate_delivered` | `evaluated` | **`True`** | `llm_merge_fallback` (`stale_bug=False`) | `infra_interrupted_edit_plan_and_fallback_retry_recovered_pass_path_altered` |
| `conf_m102_a03` | `Hegel_SelectiveBoundedDAG_Online` | `S14` | `3 / 18` | `15` | `no_candidate` | `not_evaluated` | **`False`** | `zero_llm_replay` (`stale_bug=True`) | `infra_interrupted_no_candidate_not_evaluated` |
| `conf_m102_a03` | `Hegel_SelectiveBoundedDAG_Online` | `S15` | `3 / 3` | `1` | `no_candidate` | `not_evaluated` | **`False`** | `zero_llm_replay` (`stale_bug=True`) | `infra_interrupted_no_candidate_not_evaluated` |

## 3. `V03`（P1）— 完整 `activity_role × outcome` 二维成本账本

| 实际计算活动类别 | `Flat_Monolithic` (`v2`) | `Eager_BoundedDAG` (`v2`) | `Hegel_Selective` (`v2`) | `Hegel − Mono` 差值 |
|---|---:|---:|---:|---:|
| **全部求解 / 节点合成 / 单体回退**（含失败节点合成 `2,019,827`、重接边合成 `495,713`、单体回退 `1,905,237`） | `20,624,120` | `21,682,817` | **`19,989,164`** | **`-634,956` (`-3.08%`)** |
| **全部结构提议**（采纳/完成提议 `1,276,275` + 失败提议 `142,387`；`Eager` 含 `231,936` 失败提议） | `0` | `1,551,704` | **`1,418,662`** | **`+1,418,662`** |
| **可行域守卫归纳（`guard_induction`）** | `2,912,128` | `2,696,794` | **`3,245,505`** | **`+333,377`** |
| **已知 `Scope-1` 总计（精确守恒）** | **`23,536,248`** | **`25,931,315`** | **`24,653,331`** | **`+1,117,083` (`+4.75%`)** |

| 实验臂 | 细分 `activity_role` | 执行/评估 `outcome` | 逻辑调用数 | 未知尝试数 | 已知 `proxy_v2` |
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

## 4. `V04 / V06 / V12` — 组合探针接口分类、`U02` 历史范围与 `U09` 残差披露

- **`V04` 组合回放探针分类**：`Eager` 共 `163` 次（通过 `13`、数值拒绝 `76`、`schema/interface` 拒绝 `74`、含 `48` 次 `KeyError: 'train'`）；`Hegel_Selective` 共 `142` 次（通过 `5`、数值拒绝 `42`、`schema/interface` 拒绝 `92`、`DAG invariant` 拒绝 `3`，接口/不变量合计 `95/142` = `66.9%`，含 `58` 次 `KeyError: 'train'`，典型实例：`dag_05_r00`, `dag_05_r02`）。
- **`V06 / U02` 历史守卫范围**：`M10.1` 历史重叠后无采纳守卫调用为 `86` 次 / `1,663,837 v2`（跨 `43` 步）；在 `64` 份封存步末快照上评估实际 `M10.2` 生产 skip 谓词，命中 `10` 份快照（对应 `10` 次历史调用 / `249,347 v2`；步末快照非调用前状态，不宣称反事实节省）。
- **`V12 / U09` 残差与经验风险门披露**：`04_u09_t05_t06_production_gate_regression.json` 中 `alpha_m100_c03/S1` 仍为 `production_schema_valid = True`（保留公开门未拦截的私有外推残差样本）；两处拒绝在该封存回归 JSON 中的 `errors` 与 `raw_stdout` 均为 `null`。本地仅复放包装器得到 `alpha_m100_c03/S4` → `ModuleNotFoundError: No module named '_verified_upstream'`, `beta_m100_c04/S5` → `ModuleNotFoundError: No module named '_verified_downstream'`；按封存 SHA 恢复依赖后，Alpha S4 通过公开 schema，其封存调前科学门拒绝原因为 `weights_prediction_handoff_mismatch:0.082552`, `tail_coefficients_handoff_mismatch:0.098786`, `RATE_ERROR:rate_mae_exceeded:0.077360`；Beta S5 则被 T06 拒绝（`kkt_uncertainty_budget_exceeded:conservative_gap=20.23336388>tol=0.00020000`）；Beta KKT 扰动门属于经验风险门而非普适统计覆盖保证。另 `M10.0` 对单体省 `-33.32%`（`8/8` 簇，`p = 0.0078125`），对普通模块表为 `-9.94%`（`p = 0.21875`，未显著）；`M10.0.1` 标量 AST lifter 盘点样本范围为 `32/32` `lifter_unsupported`。

## 5. `V10`（P2）— 旧两位比例舍入 vs 未舍入全精度区间对照与结构化 `K*`（NI 布尔翻转数 = `0`）

| 对比 | 分层 | 原两位比例舍入 Bootstrap CI | **未舍入全精度 Bootstrap 95% CI** | 配对 `t` 95% CI | Boot NI (`t` NI) |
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

| 对比 | 范围 / 簇 | 质量条件满足? | 已知账本回本步 | 有限窗口回本? | 用量完整性 | 对非负未知费稳健? | 原汇总 `K*` |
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

## 6. 论文可支持主张 vs 收窄/撤回主张对照表（`01_Targeted_Closure_Plan_ZH.md` §4I）

| 主题 ID | 证据支持的可保留主张 | 收窄或撤回的主张 |
|---|---|---|
| `C1_prescribed_interface_m10_0` | 给定两阶段接口契约时（`M10.0`），相对单体条件表取得确认省算 `-33.32%`（`8/8` 全簇更省，精确 `p = 0.0078125`），且同特征普通字典路由一致率 `16/16`。 | 不宣称任意模块化或图容器天然优于普通模块表（`M10.0` 相对 `Flat_PlainModuleRegistry_Online` 为 `-9.94%`、`p = 0.21875`，未达统计显著）。 |
| `C2_descaffolding_and_ast_heuristic_v09` | 初始与编辑提示词已移除显式 `panel_a/b/c` 切分配方（`a03/S3` 请求哈希核验一致），并在无切分示例下发现真实多节点图（`K=3,4`、共享扇出 `exec_count==1`）与 `5` 次组合免求解通过。 | 撤回“完全无领域先验”或“AST 数学可分性证明”表述：公共 `study` 对三臂对称保留辅助校准子表，投资门特征分组含统计结构先验，`inspect_monolithic_code_ast_separability` 仅为廉价语法启发式（存在死代码/无关字典假阳性与函数别名假阴性）。 |
| `C3_pooled_unknown_cut_economics_v03` | 面对可跨幕读取归档并内部复制 helper 的强单体基线，本实现总体已知 `Scope-1` 为 `+4.75%`（`+1,117,083 v2`，`p = 0.4531`）；按实际活动对齐为全部求解/合成/回退 `-634,956 v2`（`-3.08%`）+ 全部结构提议 `+1,418,662 v2` + 守卫差 `+333,377 v2`。 | 废止把失败节点合成与单体回退移出求解活动的条件分桶口径；同时不把当前管线未净胜外推为“一切未知切口图皆不可能摊销”。 |
| `C4_selective_vs_eager_and_protocol_deviations_v01_v02` | 在已观测管线结果中，`Hegel_Selective`（`120/128`）相比 `Eager_BoundedDAG`（`114/128`）记录到的失败搜索与回退路径更少（`7` vs `14` 次失败图搜索事件，已知 `Scope-1` `-4.93%`）。 | 撤回将该封存运行称为“无故障严格等 `4` 探针单因子因果确证”：`Eager`（`68` 幕，确定新代码图 `>=11`）与 `Selective`（`54` 幕，`>=2`）存在未计入 `4` 上限的额外调前健康 CV（`V01`），外部 `codex-router` 故障影响 `4` 幕（`V02`），且 `H = 12` 已含故障而非干净截点。 |
| `C5_stratum_b_sublayers_v10_v11` | 在留出 B 层（`n=4`）上，`Hegel_Selective` 与强单体取得 `63/64` vs `63/64`（未舍入簇自举 95% CI `[-4.6875, +4.6875]pp`，两臂 `0` 未知调用，已知精确差 `-437,377 v2` / `-3.49%`，`p = 0.625`）。 | 小样本配对 `t(df=3)` 95% CI 为 `[-8.1202, +8.1202]pp`，`B1`（`n=2`）的 `[0, 0]` 仅为零样本方差退化区间而非总体等价证明，且 B 层须明确区分为 `B1`（`n=2` 静态拓扑留出）与 `B2`（`n=2` 次序/机制切换）。 |
| `C6_runtime_access_hydration_and_guards_v05_v06_v07_v08_v12` | `1,526/1,526` 份外部探针回执与 `2/2` 张真实 `M10.2` 撤回票（`runtime_interface_healthy`）通过外键核验；`_TrackedPayloadDict` 执行运行时边读取/访问检查；`M10.2.1` 代码已完成 `V01/V02/V04/V05/V06/V07` 定点接线。 | 运行时键读取与新数值叶子检查定名为边执行/访问追踪而非因果贡献证明（`V08`）；原 `M10.2` `G4` 验证的是图/回执冷载入与同库路由等价，完整在线策略冷却/档案恢复在 `M10.2.1` 补齐（`V07`）；`U02` `86` 次调用为历史重叠后无采纳支出（步末匹配生产 skip 为 `10` 步/`249,347 v2`，不宣称反事实节省，`V06`）；`T05/T06` 后 `alpha_m100_c03/S1` 与恢复依赖的 `alpha_m100_c03/S4` 通过公开 schema，恢复依赖的 `beta_m100_c04/S5` 被经验 KKT 不确定性门拦截（`V12`）。 |
