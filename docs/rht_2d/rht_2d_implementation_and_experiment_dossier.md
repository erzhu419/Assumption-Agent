# RHT-2D（二维黑格尔机）阶段性工程实现与实测证据卷宗

> **代码仓库**：`https://github.com/erzhu419/Assumption-Agent`
> **分支**：`feat/hegel-rht-2d`（核心实现基线 `cd34464f9`，本卷宗随同推送）
> **架构依据**：[`rht_2d_architecture_design.md`](./rht_2d_architecture_design.md)（V2 蓝图，经 `6.3 Astra Pro` 首次评审 [`20261214_1050_rht_2d_gpt63_astra_pro_review.md`](./reviews/20261214_1050_rht_2d_gpt63_astra_pro_review.md) 后独立裁决修订）与 [`track1_spec_and_build_plan.md`](./track1_spec_and_build_plan.md)
> **本文档定位**：全面、透明、无修饰地汇总 **Phase 1A（共享核心引擎 + Track 1）** 与 **Phase 1B（零内核重写接入 Track 2）** 的完整代码实现、257 项自动化测试、脚本化协同验证、**1,200 回合真实 LLM 在线实测（含高光轨道与诚实暴露的失败模式）**，以及下一步迈向结构异构 Track 2B 与 Phase 2 强平铺基线的核心开放问题，供深度逻辑与建设性评审。

---

## 1. 阶段性总览（Executive Summary）

1. **域无关核心引擎完整落盘（`rht_2d/`，5,882 行纯 Python 标准库）**：
   完整实现了 V2 蓝图的五大核心子系统、一图三投影、三态虫洞（含可证伪桥接命题 $B_w$）、2D 马尔科夫毯（含贝叶斯配偶重排与接口投影截断）、带权限有根 ATMS + 三层反向反例树（含 `SUSPENDED` 暂挂与四向撤回凭证）、$\rho(C)$ 决策可辨识性与 5 步反例区分后缀编译、以及统一外生收益锚 $\pi_0$ 的 2×2 双轴信用分配账本。
2. **自动化测试全绿（`257 / 257 pytest`，3,735 行测试代码，0 失败 / 0 警告）**：
   覆盖有根最小不动点防循环自证、非传递误差界与非交换方图四态、权限不泄漏截断、防“提垃圾再证伪”刷分、互补双探针多步 Option、精确分组 Shapley、四向撤回、Track 1/Track 2 域不变量（含 33,750 次生产批次随机核验）、24 路多账号 CLI 并发池，以及**零公式剧透提示词单元测试**。
3. **双赛道零内核重写移植（Phase 1A + Phase 1B）**：
   - **Track 1（`rht_2d/arenas/hyper_proto.py`）**：动态匿名依赖超图与交互协议世界（`R1_CONJUNCTIVE → R2_THRESHOLD → R3_CONFLICT_LOCK + 迁移桥 B_w 失效 → R1 回归 → Beta 家族全量重命名扩大规模`）。
   - **Track 2（`rht_2d/arenas/stateful_service.py`，469 行）**：可执行的 `ingress → middleware → storage` 多层有状态微服务部署与回滚模拟器（含 Staging 副本、`multi_tenant_prod` 共享资源池争用导致的 $B_w$ 漂移、`org_alpha → org_beta` 跨组织补丁/遥测通道全量重命名），**接入 `RHT2DEngine` 实现 0 行引擎代码改动**。
4. **高可靠 24 并发 Live CLI 基础设施**：
   新增 3 账号 × 8 CLI（24 并发）`CodexAccountPool` 与原生 `codex exec --output-schema` Draft-7 严格结构化输出约束，将真实 CLI JSON 解析失败率从早期 **`19.82%`（151/767）压降至 `0.06%`（1/1,540）**。
5. **真实 LLM 在线闭环实测（3 组配置共 1,200 回合，全量如实汇报）**：
   - **所有核心 RHT-2D 机制均已在零领域公式剧透的真实 LLM 上有机触发**：包括自主编写可执行探针与关系谓词、post-commit `representation_refinement`、漂移期 `conservative_lift` / `generalization_lift`、`B_w` `bridge_exclusion`、旧工况 `limiting_case` 零 LLM 回归、跨家族 `diagonal_transfer`（`S5` 阶段实测 $\Delta\kappa > 0$ 在 V6 全部 4/4 个种子上成立），以及 Track 2 `seed=42 full_no_diag` 上零剧透 `cal_ready=3` 且净收益 `G_tau=35.80` 全面超越其余 4 臂（vs `flat_base=17.00`、`horizontal_only=29.80`、`vertical_only=20.45`）。
   - **同时诚实暴露了两大关键真实发现**：① **2D 坏缓存锁死（Bad-Cache Lock-In）**：在低强度零剧透 `gpt-6.2-sol @ low` 上，若早期缓存了在后续漂移中抛出 `solve:execution_error` 的求解器，当前引擎未对其实施自动驱逐/热修复，导致部分种子连续 5–9 回合 `Abstain`，拉低均值使平均 $I_{VH}$ 转负；② **V5 提示词泄题诊断对照**：我们在自审中抓出 V5 提示词中意外残留的领域公式线索（尽管它让 `gpt-6-luna @ low` 跑出 `G_tau=47.35/48.25` 超越 `flat_base`，但也短路了 `ep_05` 扬弃使 `rev=[]`），因此在 V6（`cd34464f9`）彻底剥离全部领域公式并加装防回归测试。

---

## 2. V2 蓝图 → 代码实现与测试可追溯矩阵

| V2 架构模块 | 代码落盘文件（行数） | 核心实现机制 | 对应测试集（用例数） |
|---|---|---|---|
| 不可变契约与接口 | `rht_2d/contracts.py` (449)<br>`rht_2d/arenas/base.py` (132) | 四级权限 `PermissionTier`、`EvidenceStatus`（含 `SUSPENDED`）、四契约（`TaskView/ObservationMap/ScaleMap/ClaimContract`）、三值 `KleeneGuard`、`SupportEnvelope`、三层 `CounterexampleRecord`、四向 `WithdrawalReceipt`、`InteractiveArena/ReplicaSandbox` | `test_core_graph.py` |
| 安全可执行沙箱与账本 | `rht_2d/sandbox.py` (448) | AST 白名单安全检查（精确报错 `Disallowed name: <id>`）+ 子进程硬超时执行 `extract_features / run_probe / solve / check_bridge` + 内容寻址 `ExecutionReceipt` 写入不可篡改 `ReceiptLedger` | `test_core_graph.py` |
| 一图三投影与有根 ATMS | `rht_2d/state.py` (445) | `UnifiedEventGraph`（三通道独立版本 `representation_version / observation_protocol_version / evaluation_epoch`）、`ProofProjection`（有根最小不动点，禁止循环自证、组内 AND 取最弱权限与累计误差、禁跨证明拼接）、`InquiryProjection`、`CausalProjection` | `test_core_graph.py` (57) |
| 三态虫洞与迁移桥 $B_w$ | `rht_2d/wormholes.py` (173) | `HorizontalBridge` / `VerticalLens` / `DiagonalInquiryTemplate` 统一携带可证伪 `bridge_claim_id`（$H_{\mathrm{target}} \Leftarrow H_{\mathrm{source}} \land B_w \land G_w$）、含初始误差 $e_0$ 的非传递复合界 `compose_error_bound`、四态非交换方图检查 `check_commutativity_square` | `test_core_graph.py` |
| 2D 马尔科夫毯与贝叶斯诊断 | `rht_2d/blanket.py` (278) | 修改证明毯 $B_{\mathrm{edit}} \subseteq B_{\mathrm{verify}} \subseteq B_{\mathrm{inspect}}$ 与独立因果毯 $B_{\mathrm{causal}}$、统一接口投影截断（守住契约/支持域/松弛/权限）、贝叶斯配偶后验重排 + 三级介入诊断（故障证据 → $\Delta_{\mathrm{repair}}$ → 极小联合修复 $S^\star$） | `test_core_graph.py` |
| 2×2 双轴信用分配引擎 | `rht_2d/credit.py` (419) | 双账本分离、唯一外生收益 $G_\tau$ 与冻结参考基线 $\pi_0$（在线锚定 $a^{\mathrm{pre}}$ 防垃圾提案刷分）、多步 HRL Option 估值、等价类分组精确反事实 Shapley、全生命周期资产价值 $A_k(T)$ + `Nogood` 净省分红、Q4 四类归责、三重正交时间尺度、$I_{VH}/\phi_V/\phi_H/\Delta_D/\Delta\kappa$ 计算 | `test_credit_and_invention.py` (45) |
| 决策可辨识性与后缀编译 | `rht_2d/invention.py` (385) | 最小最坏决策遗憾 $\rho(C)$（区分理论未决与决策未决）、5 步 `DistinguishingSuffixCompiler`（最短后缀 $c^\star \to$ 主动探针 $q^\star \to$ 被动谓词提升/信息恢复 vs 主动获取 + 完整 $\Delta L$ 检验） | `test_credit_and_invention.py` |
| 统一双轴仲裁引擎 | `rht_2d/engine.py` (1,340) | 完整实现 V2 §5.1 仲裁闭环：5 臂统一框架（`full / full_no_diag / vertical_only / horizontal_only / flat_base`）、`InventProbe/InventPredicate` Option、AST 零成本预检、标定生命周期管理、冻结 `passive_decision` 传入探针、`prior_observations` 去重与 0.60 预算护栏、post-commit `_refine_representation`、运行期反例即时 `SUSPENDED` 与三级诊断、有界自愈修复与可见日志安全降级 | `test_e2e_rht_2d.py` (61) |
| 多账号 LLM 提案器与并行评测 | `rht_2d/llm.py` (892)<br>`rht_2d/runner.py` (388) | `ScriptedProposer` + `CodexCLIProposer`（原生 `--output-schema` 4 套严格 Draft-7 Schema + 零领域公式提示词）+ 3 账号 × 8 CLI `CodexAccountPool`（`CODEX_ROUTER_DISABLED=1` + 独立 `CODEX_HOME` + `--ephemeral`）+ 保持轨迹顺序的多 seed / 多臂 / 无状态回合并发评测器 | `test_cli_pool_and_parallel_runner.py` (22) |
| 双赛道交互环境 | `rht_2d/arenas/hyper_proto.py` (375)<br>`rht_2d/arenas/stateful_service.py` (469) | **Track 1**：动态匿名依赖超图（$N\in[6,18]$，$K_Q$ 混叠、被动/隐藏双层日志、家族通道编码 $T_{\text{family}}$、共享总线 $B_w$ 漂移）；<br>**Track 2**：可执行 `ingress→middleware→storage` 微服务集群部署与 Staging 回滚模拟器（多租户资源争用 $B_w$ 漂移、`org_alpha→org_beta` 跨组织全量重命名） | `test_hyper_proto_arena.py` (26)<br>`test_stateful_service_arena.py` (46) |

**总计**：核心代码 `5,882` 行 + 测试代码 `3,735` 行；在最新推送基线 `cd34464f9` 上执行 `PYTHONPATH=. pytest tests/rht_2d` 全部通过（**`257 passed in 67.13s, 0 warnings`**）。

---

## 3. 确定性脚本化双轴协同基线（机制上限验证，Seeds 42, 43）

在消除 LLM 采样噪声的 `scripted` 模式下，同一套 `RHT2DEngine` 在 Track 1 与 Track 2 上均呈现出清晰、稳定、超加性的二维协同曲线（均值 ± 总体标准差，每臂 20 回合 × 2 种子）：

### 3.1 Track 1：`hyper_proto`（Scripted，Seeds 42, 43）

| 试验臂 | Utility | Optimal% | Probe Cost | LLM Calls (0-LLM) | 净收益 $G_\tau$ | S5 探查成本 $\kappa_{S5}$ |
|---|---:|---:|---:|---:|---:|---:|
| `flat_base` ($V=0, H=0$) | 33.50 ± 3.50 | 40.0% | 0.00 | 20.0 (0) | 29.50 ± 3.50 | 1.00 |
| `horizontal_only` ($V=0, H=1$) | 41.50 ± 3.50 | 55.0% | 0.00 | 18.5 (8.5) | 37.80 ± 4.00 | 0.90 |
| `vertical_only` ($V=1, H=0$) | 49.00 ± 2.00 | 80.0% | 21.25 | 43.0 (0) | 19.15 ± 3.65 | 9.90 |
| `full_no_diag` ($V=1, H=1$, 无 $w_{\mathrm{D}}$) | 57.00 ± 2.00 | 95.0% | 8.60 | 6.0 (16.0) | 47.20 ± 2.15 | 3.00 |
| **`full` ($V=1, H=1$, 含 $w_{\mathrm{D}}$)** | **56.50 ± 1.50** | **93.0%** | **7.40** | **5.5 (16.5)** | **48.00 ± 1.40** | **1.50** |

- **双轴协同指标**：$I_{VH} = \mathbf{+20.55 \pm 2.75}$，$\Delta_D = \mathbf{+0.80 \pm 0.75}$，$\Delta\kappa = \mathbf{+1.50 \pm 0.25}$（相对 `vertical_only` 降本 **`+8.40`**）。

### 3.2 Track 2：`stateful_service`（Scripted，Seeds 42, 43 — 0 行引擎改动）

| 试验臂 | Utility | Optimal% | Probe Cost | LLM Calls (0-LLM) | 净收益 $G_\tau$ | S5 探查成本 $\kappa_{S5}$ |
|---|---:|---:|---:|---:|---:|---:|
| `flat_base` ($V=0, H=0$) | 37.00 ± 4.00 | 38.0% | 0.00 | 20.0 (0) | 33.00 ± 4.00 | 1.00 |
| `horizontal_only` ($V=0, H=1$) | 45.50 ± 1.50 | 55.0% | 0.00 | 18.0 (9.0) | 41.90 ± 1.50 | 0.40 |
| `vertical_only` ($V=1, H=0$) | 49.00 ± 4.00 | 78.0% | 25.50 | 43.0 (0) | 14.90 ± 5.65 | 11.90 |
| `full_no_diag` ($V=1, H=1$, 无 $w_{\mathrm{D}}$) | 57.50 ± 1.50 | 95.0% | 5.15 | 6.0 (16.0) | 51.15 ± 1.95 | 2.30 |
| **`full` ($V=1, H=1$, 含 $w_{\mathrm{D}}$)** | **57.50 ± 1.50** | **95.0%** | **4.65** | **5.0 (17.0)** | **51.85 ± 1.95** | **1.40** |

- **双轴协同指标**：$I_{VH} = \mathbf{+28.05 \pm 1.20}$，$\Delta_D = \mathbf{+0.70 \pm 0.00}$，$\Delta\kappa = \mathbf{+0.90 \pm 0.00}$（相对 `vertical_only` 降本 **`+10.50`**）。

---

## 4. 真实 LLM 在线实测全量矩阵（1,200 回合，零筛选、全透明）

为兼顾测试成本与统计覆盖，所有在线实测均在廉价低强度模型（`gpt-6-luna @ low` 与 `gpt-6.2-sol @ low`）上经 3 账号 × 8 CLI 并发池跑完双赛道 × 5 臂 × 2 种子（每组 400 回合）。我们在下表完整区分**主证据（零领域公式剧透的 V4 与 V6）**以及**诊断性对照（含提示词公式线索的 V5）**。

### 4.1 实验 A（主证据 — V4 零剧透）：`gpt-6-luna @ low`（`ce9ddf5ac`，400 回合，`555/555` 零 CLI 错误）

| 赛道 | 试验臂 | Utility | Optimal% | Probe Cost | LLM Calls | 净收益 $G_\tau$ | $\kappa_{S5}$ | 实测有机触发机制 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Track 1** | `flat_base` | 33.50 ± 1.50 | 27.5% | 0.00 | 20.0 | 29.50 ± 1.50 | 1.00 | — |
| | `horizontal_only` | 27.50 ± 5.50 | 25.0% | 0.00 | 24.0 | 22.70 ± 4.50 | 0.90 | `conservative_lift`, `generalization_lift` |
| | `vertical_only` | 38.50 ± 0.50 | 35.0% | 21.55 | 47.5 | 7.45 ± 1.60 | 9.45 | `brF=3`（3/3 检出 $B_w$ 漂移） |
| | `full_no_diag` | **42.00 ± 2.00** | **47.5%** | 16.00 | 20.5 | 21.90 ± 0.65 | 8.40 | `conservative_lift`, `limiting_case=1`, `brF=3` |
| | `full` | 38.50 ± 0.50 | 42.5% | 16.85 | 21.5 | 17.35 ± 0.35 | **5.12** | `diagonal_transfer=1`, `bridge_exclusion`, `conservative_lift` |
| **Track 2** | `flat_base` | 31.00 ± 0.00 | 12.5% | 0.00 | 20.0 | 27.00 ± 0.00 | 1.00 | — |
| | `horizontal_only` | 31.00 ± 0.00 | 20.0% | 0.00 | 30.5 | 24.90 ± 0.30 | 1.50 | `generalization_lift` |
| | `vertical_only` | 33.50 ± 0.50 | 25.0% | 17.73 | 44.5 | 6.88 ± 1.17 | 7.55 | `brF=3` |
| | `full_no_diag` | **38.00 ± 6.00** | 30.0% | 11.70 | 23.5 | 21.60 ± 5.30 | 5.08 | `brF=3`, 0-LLM 复用 |
| | `full` | **38.00 ± 3.00** | **35.0%** | 14.75 | 25.5 | 18.15 ± 6.50 | **5.00** | `diagonal_transfer=1`, `brF=3` |

- **V4 协同指标**：Track 1 $I_{VH} = \mathbf{+16.70 \pm 4.05}$、$\Delta\kappa = \mathbf{+3.28 \pm 0.72}$（vs `V_only` `+4.33`）；Track 2 $I_{VH} = \mathbf{+13.38 \pm 5.63}$。
- **V4 暴露出的工程瓶颈**：由于引擎中标定状态 `ready` 字段默认逻辑与空标定 `{}` 烧槽位等 5 个生命周期 bug，所有 8 组 V4 轨迹中 `cal_ready = 0`，且存在重复零收益探查重试，导致 `Probe Cost` 偏高（14–17），使 `full` 虽在 Utility/Optimal% 上大幅领先 `flat_base`（Track 2 最优率 `35.0%` vs `12.5%` 接近 3 倍），但净收益 $G_\tau$ 尚未反超 `flat_base`。

---

### 4.2 实验 B（主证据 — V6 零剧透 + V5 引擎修复）：`gpt-6.2-sol @ low`（`cd34464f9`，400 回合，`569/570` OK）

在修复上述标定生命周期、去重与 post-commit 表征细化，并**严格剥离全部领域公式线索（通过单元测试防回归）**后，我们在 `gpt-6.2-sol @ low` 上实测得到极富信息量的**双峰分化（Bimodal Split）**：

#### （1）多籽汇总表（Mean ± Std）

| 赛道 | 试验臂 | Utility | Optimal% | Probe Cost | LLM Calls | 净收益 $G_\tau$ | $\kappa_{S5}$ | $\Delta\kappa$ (vs `full_no_diag` / `V_only`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Track 1** | `flat_base` | 25.50 ± 1.50 | 30.0% | 0.00 | 20.0 | 21.50 ± 1.50 | 1.00 | — |
| | `horizontal_only` | 35.00 ± 4.00 | 45.0% | 0.00 | 21.0 | **30.80 ± 4.40** | 1.00 | — |
| | `vertical_only` | **49.00 ± 0.00** | **65.0%** | 22.88 | 64.5 | 13.22 ± 1.33 | 10.78 | — |
| | `full_no_diag` | 39.00 ± 14.00 | 57.5% | 16.05 | 19.5 | 19.05 ± 14.50 | 7.35 | — |
| | `full` | 35.00 ± 8.00 | 45.0% | 17.40 | 20.0 | 13.60 ± 10.05 | **4.92** | **`+2.43` / `+5.85`** |
| **Track 2** | `flat_base` | 20.00 ± 1.00 | 40.0% | 0.00 | 20.0 | 16.00 ± 1.00 | 1.00 | — |
| | `horizontal_only` | 36.50 ± 2.50 | 45.0% | 0.00 | 22.5 | **32.00 ± 2.20** | 1.20 | — |
| | `vertical_only` | **49.00 ± 1.00** | **70.0%** | 17.23 | 59.5 | 19.88 ± 0.57 | 7.03 | — |
| | `full_no_diag` | 37.50 ± 13.50 | 52.5% | 12.75 | 18.5 | 21.05 ± 14.75 | 4.40 | — |
| | `full` | 35.00 ± 4.00 | 45.0% | 12.80 | 19.5 | 18.30 ± 5.90 | **3.27** | **`+1.13` / `+3.75`** |

#### （2）逐种子分解与双峰归因（关键发现！）

| 案例 | Utility | Optimal% | Probe Cost | LLM (0-LLM) | $G_\tau$ | `solve` 错误数 | 实测有机触发的 RHT-2D 机制 |
|---|---:|---:|---:|---:|---:|---:|---|
| **Track 1 s43 `full_no_diag`（高光）** | **53.0** | **75.0%** | 15.65 | 19 (**10**) | **33.55** (vs `flat 23.0`) | **0** | `representation_refinement` ×2, **`conservative_lift`**, `generalization_lift` ×2, **`bridge_exclusion`**, **`limiting_case=1`**, `wdr=2` |
| **Track 2 s42 `full_no_diag`（全场第 1）** | **51.0** | **70.0%** | 12.20 | **15** (**9**) | **35.80** (超全部 4 臂！) | **0** | **`cal_ready=3`（零剧透！）**, `generalization_lift` ×2, `representation_refinement` ×2, **`bridge_exclusion`**, `wdr=1` |
| **Track 2 s43 `full`（对角大胜）** | 39.0 | 55.0% | 11.40 | 17 (7) | 24.20 ($\Delta_D=\mathbf{+17.90}$) | 3 | **`diagonal_transfer=1`**, **`bridge_exclusion`**, **`conservative_lift`**, `wdr=2`, $\Delta\kappa=+1.90$ |
| Track 1 s42 `full`（锁死失败） | 27.0 | 35.0% | 19.25 | 21 (3) | 3.55 | **9** | `ep_06..ep_14` 连续 9 回合命中同一缓存求解器 `solve:execution_error` 并 `Abstain`，`rev=[]` |
| Track 2 s42 `full`（锁死失败） | 31.0 | 35.0% | 14.20 | 22 (4) | 12.40 | **5** | `ep_05,06,08,18,19` 命中 `solve:execution_error`，`rev=[]`（`ep_15..16` 对角迁移成功拿到 `G=1.45, 1.55`） |
| Track 2 s43 `full_no_diag`（锁死失败） | 24.0 | 35.0% | 13.30 | 22 (4) | 6.30 | **7** | 同上，缓存求解器反复 `execution_error` 导致 9 回合 `Abstain` |

**核心科学洞见**：
1. **机制真实有效且无公式剧透**：在未遭遇缓存求解器代码崩溃的种子中（Track 1 `s43 full_no_diag` 与 Track 2 `s42 full_no_diag`），零剧透 `gpt-6.2-sol @ low` 完整自主打通了**表征细化 → 保守扬弃 → $B_w$ 桥接排除 → 极限特例 0-LLM 回归 → 跨组织迁移**，把 Optimal% 推高至 **`70–75%`**（比 `flat_base` 高出 `+30` 至 `+45 pp`），且 Track 2 `s42 full_no_diag` 以 `G_tau=35.80` 击败了包括 `horizontal_only=29.80` 与 `vertical_only=20.45` 在内的所有对照臂；同时 `full` 的对角虫洞在**全部 4/4 个种子**上均稳定降低了跨表面探测成本（$\Delta\kappa \in [+0.35, +2.80]$，相对 `vertical_only` 降低 `+3.15` 至 `+6.45`）。
2. **首次实证暴露“2D 坏缓存锁死”问题（为何均值 $I_{VH}$ 转负）**：在 `horizontal_only` 中没有复杂的探针/标定交互状态，而 `full / full_no_diag` 一旦在早期缓存了带沙箱边界 bug（例如在 $R_2$ 或 $k=3$ 场景下触发 `solve:execution_error`）的求解器代码，当前引擎对“结构反例（`scientific_mismatch`）”有完善的 `SUSPENDED` + 扬弃机制，却对“已缓存代码的反复运行期异常（`solve:execution_error`）”缺乏**硬熔断驱逐 + 重合成/回退机制**，直接导致 5–9 回合连环弃权，把本来为正的二维协同拉成了负值（$I_{VH}=-8.93 / -17.57$）。

---

### 4.3 实验 C（诊断性对照 — V5 引擎 + 含公式提示词）：`gpt-6-luna @ low`（`bade1abcc`，400 回合，`415/415` 零错误）

> **透明声明**：本组实验不是主证据，而是我们在推送前自审抓出 `llm.py` 残留领域公式线索后保留的**诊断性上界/反面对照**（相关线索已在 V6 `cd34464f9` 全部清除）。

- **说明了什么（正向引擎能力验证）**：当 V5 引擎收到零崩溃的干净候选代码时，标定生命周期在 8 组轨迹中稳定激活 `cal_ready = 11..15`，`solve` 错误降至 `0/0/0`，`full` 与 `full_no_diag` 在真实在线流上双双超越 `flat_base`：
  - Track 1 `s43 full`：`U=56.0, Opt=80%, PC=7.05, LLM=8 (14/20 0-LLM), G_tau=47.35 > flat 45.00`, $I_{VH}=+24.50, \Delta_D=+8.70, \Delta\kappa=+3.90$；
  - Track 2 `s43 full`：`U=55.0, Opt=85%, PC=5.55, LLM=6 (16/20 0-LLM), G_tau=48.25 > flat 43.00`, $I_{VH}=+28.20, \Delta_D=+1.60, \Delta\kappa=+1.80$；Track 2 `full_no_diag` 均值 `G_tau=47.65 > flat 45.00`。
- **警示了什么（反面方法学教训）**：提示词中泄露公式让 `ep_00` 直接合成了覆盖 $R_2$ 的通用求解器，导致 `ep_05` 漂移不再触发反例，`rev = []`（扬弃被提前短路）。这也反证了**保持 V6 零剧透纪律 + 补上“缓存求解器运行期熔断驱逐”**才是把零剧透均值推上稳定正向协同的正道。

---

## 5. 坦诚自审与提请深度评审的 4 个核心建设性问题

基于上述全部代码与 1,200 回合真实实测，我们不回避任何短板，重点请评审围绕**“逻辑严密性 + 科研突破路径 + 创造性增强”**给出判断与方案建议（无需陷入过度保守的否决循环）：

1. **架构机制补强：如何优雅根治“2D 坏缓存锁死（Bad-Cache Lock-In）”？**
   - V6 实测清晰分离了两类失败：**认识论证伪（`scientific_mismatch`）** vs **代码制品运行期腐化（`solve/predicate/probe:execution_error` 或长期 `cal.ready=False` 的死胡同探针）**。
   - 在现有 2D 马尔科夫毯、三层反例与四级权限框架内，应该如何设计统一的**制品健康度降权/熔断驱逐（Artifact Health Circuit-Breaker）与低成本热修复协议**，既不破坏认识论永久见证，又杜绝单个带 bug 的缓存求解器毒化整条横向流（让零剧透实测稳定跨过 $I_{VH} > 0$ 与 $G_\tau > \max(\text{flat}, H\text{-only}, V\text{-only})$）？
2. **迈向真正结构异构的 Track 2B（突破同构骨架局限）**：
   - 我们坦诚评估：当前 `StatefulServiceArena`（Track 2）虽模拟了真实的 `ingress→middleware→storage` 多层有状态微服务部署/回滚与跨组织重命名，验证了 `RHT2DEngine` 的零修改可移植性，但其底层核心依然与 Track 1 共享“集合阈值 + 通道编码 + 互斥锁”的同构骨架。
   - 若要让论文与系统在顶会/顶刊上无懈可击，**下一步最值得投入、且工程可控的“真正结构异构 Track 2B”应该长什么样？**（例如：带顺序依赖与副作用的真实多文件 Python 仓库缺陷/脆弱测试诊断与修复？或带隐状态迁移的有状态网络/API 协议机？如何同时满足 V2 四大结构锚点而不沦为不可控的昂贵大工程？）
3. **Phase 2 强平铺全能基线（Strong Flat Baseline）的公平与决定性设计**：
   - 当前 `flat_base` 是零探查单轮被动基线（`PC=0`）。进入 Phase 2 后，要构建**同等工具权限、同等沙箱副本访问、同等预算计费的强平铺基线**（如 `Flat ReAct + Trajectory Archive + Replica Probing`，但不具备 2D 证明图/三态虫洞/2D 毯/有根 ATMS/对角 Option 沉淀）。
   - 在哪些具体结构性机制上，RHT-2D 的“2D 组织优势”最容易且最本质地拉开与强平铺基线的差距（例如：长程多工况回归的 0-LLM 摊销、$B_w$ 失效时的精准不毁律隔离、跨表面对角迁移降低 $\kappa_t$、避免上下文爆炸导致的平铺检索退化）？引擎里还缺哪一两个关键抓手来放大这种本质优势？
4. **验证矩阵与论文叙事路线（从便宜模型探索到高置信确认）**：
   - 结合 `gpt-6-luna @ low`（极速极省、代码偏简但错误少）与 `gpt-6.2-sol @ low`（代码更强但单次耗时高、偶发沙箱语法越界）的实测特征，如何在**低预算下设计“多模型 × 多种子（5+ seeds）× 双异构赛道”的决定性确认实验**，并把“零剧透下首次在真实 LLM 上观测到 $\kappa_t \to \kappa_{t+1}$ 与双轴协同 $I_{VH} > 0$”讲成一条锐利、不可辩驳的科研主线？
