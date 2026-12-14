# 方案 I — Phase 1A 精密验证台（Track 1：`hyper_proto_arena`）与 RHT-2D 共享核心工程规范

> **架构依据**：严格落实 [`rht_2d_architecture_design.md`](./rht_2d_architecture_design.md)（V2 定稿，commit `0aa57308d`）。
> **双阶段路线**：
> - **Phase 1A（本文档范围 — Track 1 精密验证台）**：构建通用域无关核心引擎 `rht_2d/` 与动态隐蔽依赖超图/交互协议世界 `rht_2d/arenas/hyper_proto.py`，用真实 LLM（`gpt-6.3-astra`）端到端跑通完整 2D 闭环，实测验证自主发明探针与关系谓词、递归验证迁移桥 $B_w$、0-call 极限特例回归、对角虫洞降低 $\kappa_t$ 及双轴超加性协同 $I_{VH} > 0$。
> - **Phase 1B（下一阶段 — Track 2 真实世界主战）**：零内核重写，仅新增 `rht_2d/arenas/stateful_service.py` 适配器，将同一套 `rht_2d/` 引擎无缝切入真实多模块有状态代码与服务演化诊断环境。

---

## 1. 共享公共类型与接口契约（所有模块强制对齐）

所有模块放在工作树根目录下新建的 Python 包 `rht_2d/`，兼容 Python 3.10+ 标准库（零重型外部依赖，仅用标准库 + `pytest`），便于确定性复现与沙箱隔离。

### 1.1 `rht_2d/contracts.py`（共享不可变契约与基础数据类，由主控先落盘，三路并行实现共享导入）

- `PermissionTier(IntEnum)`:
  `RETRIEVE_CANDIDATE = 1`, `BOUNDED_TRIAL = 2`, `LOCAL_SOLVER_GUIDANCE = 3`, `VALIDATED_PRUNING = 4`
- `EvidenceStatus(str, Enum)`:
  `CANDIDATE`, `SUPPORTED_IN_SCOPE`, `SUSPENDED`, `REFUTED_IN_SCOPE`, `UNKNOWN`
- `TaskView`: `goal_kind`, `target_metric`, `tolerance`, `budget_spec`, `action_budget`
- `ObservationMap`: `channel_id`, `readout_transform`, `protocol_version`, `calibration_params`
- `ScaleMap`: `representation_version`, `coarse_op`, `predicate_ids`, `closure_scope`, `discarded_fields`
- `ClaimContract`: `claim_id`, `claim_kind` (`law | premise | probe | predicate | bridge | option`), `statement`, `preconditions`, `tolerance`, `permission_tier`, `evidence_status`
- `GuardClause` & `KleeneGuard`: 三值强 Kleene 逻辑（`TRUE | FALSE | UNKNOWN`）+ `SupportEnvelope`（`observed_bounds`, `gray_zone_bounds`）
- `ExecutionReceipt`: 不可篡改内容寻址回执（`receipt_id`, `sha256`, `kind`, `episode_id`, `input_digest`, `code_digest`, `passed`, `utility`, `cost`, `output`, `error_kind`）
- `CounterexampleRecord`（三层反例模型）：`ce_id`, `witness`（永久事实 dict）, `interpretation`（极小冲突假设集 `frozenset[str]` + 可修说明）, `applicability`（作用域/版本/是否活跃或已撤回）
- `WithdrawalReceipt`（四向撤回凭证）：`rho_prior`, `rho_pres`, `rho_fail`, `rho_new`（允许 `rho_new=None` 时先置 `SUSPENDED`）
- `EpisodePublicView`、`ProbeResult`、`EpisodeOutcome`、`ReplayResult`、`InteractiveArena` ABC

---

## 2. 模块职责切分与接口规范

### 2.1 子包 A：统一图、三投影、三态虫洞、2D 马尔科夫毯与沙箱

1. **`rht_2d/sandbox.py`**：
   - `SafeCodeSandbox`: 对 LLM 编写的任意可执行 Python 代码（`extract_features`、`run_probe`、`solve`、`check_bridge`）执行 AST 安全检查（禁止 `import os/sys/subprocess/socket/open/eval/exec/__import__`，允许纯计算 + `math/collections/itertools/statistics`）并在独立子进程中带硬超时（默认 2.0s）运行，每次执行自动生成内容寻址 `ExecutionReceipt` 并写入不可篡改 `ReceiptLedger` ($\mathcal{L}_t$)。
2. **`rht_2d/state.py`**：
   - `EpistemicNode`: 统一节点 $v = (h_v, \mathcal{T}_v, \mathcal{O}_v, \Sigma_v, \mathcal{C}_v, (g_v, \mathcal{S}_v, Z_v^{\mathrm{gray}}), \Gamma_v, \nu_v, \mathbf{c}_v)$；
   - `UnifiedEventGraph`: 单一版本化事件图 $\mathfrak{H}_t = (\mathcal{H}_t, \mathcal{B}_t, \mathcal{Q}_t, \mathcal{P}_t, \mathcal{N}_t, \mathcal{L}_t, \pi_t)$，支持三通道独立版本号（`representation_version`, `observation_protocol_version`, `evaluation_epoch`）；
   - **三语义投影**：
     - `ProofProjection`: 带权限有根 ATMS（最小不动点迭代自有效回执/根公理出发，组内 AND 取最弱权限与累计误差、组间 OR 不允许跨证明拼接权限与误差，自动过滤含活跃 `Nogood` 的证明，支持立即挂起 `SUSPENDED` 与四向撤回验证）；
     - `InquiryProjection`: 允许递归、回访与未决义务队列的调查控制视图；
     - `CausalProjection`: 局部故障诊断图（支持配偶节点与动态扩毯）。
3. **`rht_2d/wormholes.py`**：
   - `WormholeBridge` 基类 + `HorizontalBridge`（$w_{\mathrm{H}}$）、`VerticalLens`（$w_{\mathrm{V}}$）、`DiagonalInquiryTemplate`（$w_{\mathrm{D}}$）；
   - 每条虫洞显式携带可证伪桥接命题 `bridge_claim_id`（$B_w$），满足 $H_{\mathrm{target}} \Leftarrow H_{\mathrm{source}} \land B_w \land G_w$；
   - `compose_error_bound(e0, hops)`: 精确实现 $e_k \le (\prod L_m)e_0 + \sum_j (\prod_{m>j} L_m)\varepsilon_j$ 与离散后置契约复合，超容差自动降权；
   - `check_commutativity_square(p1_out, p2_out, tol, comparable, enough_samples)`: 返回 `COMMUTES | VIOLATED | UNRESOLVED | INCOMPARABLE` 并在 `VIOLATED` 时产出跨层发现义务。
4. **`rht_2d/blanket.py`**：
   - `RevisionBlanket2D`: 计算 $B_{\mathrm{edit}} \subseteq B_{\mathrm{verify}} \subseteq B_{\mathrm{inspect}}$ 及独立因果调查毯 $B_{\mathrm{causal}}$；
   - `interface_projection_equivalent(old_proj, new_proj, consumer_z)`: 统一截断判据 $\mathrm{Stop}(u \to z) \iff I_{u\to z}^{\mathrm{old}} \equiv_z I_{u\to z}^{\mathrm{new}}$（同时守住行为契约、支持域激活、决策松弛与权限等级）；
   - `BayesianDiagnosisEngine`: 修正版配偶解释消除（后验重排而非清零）+ 三级介入诊断（① `Fault(u)=1` → ② 修复增益 $\Delta_{\mathrm{repair}}(S)$ → ③ 极小联合修复 $S^\star$）。

### 2.2 子包 B：2×2 信用分配引擎、发明编译器、LLM 提案器与 V2 仲裁引擎

1. **`rht_2d/credit.py`**：
   - `CreditLedger2D`: 严格维护结构真值与 RL 经济价值双账本；
   - 唯一外生收益窗口 $G_\tau = \sum \gamma^{t-t_0}[U_{\mathcal{T}} - \lambda_c C_t - \lambda_r L_t]$ 与冻结参考基线 $\pi_0$（在线锚定调查前最佳安全动作 $a^{\mathrm{pre}}$），彻底堵死“提垃圾假设再证伪”刷分；
   - **Q1 纵向正例**：多步 HRL Option 估值 $Q(b, \omega)$ + 等价类分组局部精确反事实 Shapley（支持 $|\mathcal{J}_H| \le 6$ 确定性重放）；
   - **Q2 纵向反例**：锚定 $\pi_0$ 的符号反转保护律 + 修复决策 VoI 探针排序；
   - **Q3 横向正例**：全生命周期边际资产价值 $A_k(T)$ + 净省验证成本 `Nogood` 剪枝分红；
   - **Q4 横向反例**：区分守卫之罪 / 机制之罪 / 迁移桥 $B_w$ 之罪 / 灰区路由越权之罪 + 合法 HER 重标；
   - **三重时间尺度**：认识论永久保留 / 经济折现 / 工况相似度与有效经验计数衰减 $w_i(t) = K(c_t, c_i)\lambda^{N_{c_i}(t) - N_{c_i}(i)}$；
   - `compute_synergy_metrics(f00, f10, f01, f11, f11_local)`: 输出 $I_{VH}, \phi_V, \phi_H, \Delta_D$ 与 $\Delta\kappa$。
2. **`rht_2d/invention.py`**：
   - `compute_decision_regret(rivals, actions, utility_fn)`: 计算最小最坏决策遗憾 $\rho(C)$，识别“理论未决但行动已唯一”；
   - `DistinguishingSuffixCompiler`: 实现 5 步反例区分后缀编译（$c^\star \to$ 主动探针 $q^\star \to$ 尝试从原始被动历史合成廉价谓词 $f$（信息恢复）或保留付费主动探针 $q^\star$（信息获取）），执行完整描述长度检查 $\Delta L = L(f) + L(B_f) + L(\text{exc}_{\mathrm{after}}) - L(\text{exc}_{\mathrm{before}})$。
3. **`rht_2d/llm.py`**：
   - `LLMProposer` 抽象 + 两种实现：
     - `CodexCLIProposer`: 调用本地 `/home/erzhu419/.local/bin/codex exec --sandbox read-only -m <model> -c model_reasoning_effort="<effort>"` 进行单轮结构化 JSON/Python 代码生成（支持 `gpt-6.3-astra` / `gpt-6.2-sol`，自动记录调用次数、耗时与近似/实际 token 消耗）；
     - `ScriptedProposer`: 确定性可复现提案器，用于离线单元测试与快速回归验证（不替代真 LLM 实测）。
4. **`rht_2d/engine.py`**：
   - `RHT2DEngine`: 完整实现 V2 §5.1 仲裁流程图（含 `InventProbe / InventPredicate` Option 解除死锁、两层单位解耦决策、运行期反例即时回流 `SUSPENDED` + 三级介入诊断、预算/灰区安全暂缓退出、`w_D` 对角调查模板沉淀与迁移）；
   - 同时提供 4 个干净可比消融/基线模式（共享同一沙箱、同一 LLM 接口与同一预算计费）：
     - `full` ($V=1, H=1$, 含对角虫洞 $w_{\mathrm{D}}$)
     - `full_no_diag` ($V=1, H=1$, 禁用 $w_{\mathrm{D}}$ 以测 $\Delta_D$)
     - `vertical_only` ($V=1, H=0$, 禁用跨回合历史树)
     - `horizontal_only` ($V=0, H=1$, 禁用主动纵向发明与递归)
     - `flat_base` ($V=0, H=0$, 平铺 ReAct/历史摘要基线)

### 2.3 子包 C：域无关 Arena 接口 + Track 1（`hyper_proto_arena`）+ 流式评测器

1. **`rht_2d/arenas/base.py`**：统一 `InteractiveArena` 与 `ReplicaSandbox` 协议（直接兼容 Track 2 真实代码/服务环境）。
2. **`rht_2d/arenas/hyper_proto.py`**（Track 1 精密验证台）：
   - **任意规模动态依赖超图**：$N \in [6, 18]$ 待办任务、$M \in [6, 16]$ 前置动作（表面符号可任意匿名重命名）、每步可选动作预算 $k \in [2, 3]$；
   - **三类演化工况**：
     - `R1_CONJUNCTIVE`：任务 $j$ 当且仅当 $D_j \subseteq X$ 解锁（$r_j = |D_j|$）；
     - `R2_THRESHOLD`：任务 $j$ 当且仅当 $|D_j \cap X| \ge r_j$ 解锁（$r_j = |D_j| - 1$，保守泛化覆盖 R1）；
     - `R3_CONFLICT_LOCK`：在 R1/R2 之上存在共享互斥资源锁，同时选冲突动作触发惩罚；
   - **真实 $K_Q$ 混叠 + 三层信息结构**：
     - 默认粗聚合特征仅暴露度数、缺口数与单步解锁数（精心构造的混叠对，如 $A=(ab,ab,cd,cd)$ vs $B=(ac,ac,bd,bd)$ 的高维扩展，在粗特征上 100% 不可区分！）；
     - 原始被动日志里对部分任务保留匿名共现事件流（供 LLM 发明关系谓词 $f$ 做信息恢复），但对关键隐藏边与锁不暴露于被动日志（必须依靠可重置副本 `ReplicaSandbox` 做多步组合探测！）；
   - **历史-观测真信息互补（$X_t = T(Y_t)$）**：
     - 副本诊断通道 `read_channel(ch)` 经过家族内部分稳定的结构编码/通道置换 $T_{\text{family}}$（跨回合保持稳定、换家族时改变），使历史标定 $T$ 与当期观测 $X_t$ 严格互补（单独两者均不足，合体后精准锁定目标并大幅压低 $\kappa_t$！）；
   - **不完美副本-正式迁移桥 $B_w$**：
     - 在指定上下文（如 `deploy_mode == "shared_bus"`）下，副本缺失生产锁或沿用旧阈值（$B_w = \mathrm{FALSE}$）；调用轻量级生产侧哨兵探针 `check_bridge_probe()` 可低成本检出 $B_w$ 失效；
   - **标准 20 回合 5 阶段持续流（`build_standard_stream(seed)`）**：
     - S1（Ep 1–5，Alpha 家族 R1）：发现粗表征混叠 → 发明组合探针 & 共现谓词 → 标定 $T_\alpha$；
     - S2（Ep 6–9，Alpha 家族 R2 阈值漂移）：反例触发保守泛化上提 $F \to F'$，保留 $F$ 为 0-call 特例；
     - S3（Ep 10–12，Alpha 家族迁移桥失效 + R3 冲突锁）：检验 2D 毯与三级介入归因精准归责 $B_w$ 而不毁掉 $F'$；
     - S4（Ep 13–15，Alpha 家族回切 R1）：检验 0-call 极限特例命中与横向摊销红利；
     - S5（Ep 16–20，Beta 家族 — 全量符号重命名 + 更大图规模 $N=14..18$ + 新编码 $T_\beta$）：检验对角虫洞 $w_{\mathrm{D}}$ 跨表面迁移调查策略，实测 $\Delta\kappa$ 与 $\Delta_D$！
3. **`rht_2d/runner.py`**：串联运行引擎与 Arena，落盘完整 JSONL 轨迹、回执哈希、2×2 $I_{VH}$ / $\Delta\kappa$ / $\Delta_D$ 汇总报表。

---

## 3. 并行施工计划（Scheme A：Neon Harness + 3 路并发 Codex `gpt-6.3-astra @ ultra`）

1. **Step 0（主控直接落盘并提交）**：编写 `rht_2d/contracts.py` 与本规范文档，提交到 `feat/hegel-rht-2d`，作为三路并行 worktree 的冻结接口基线。
2. **Step 1（三路零冲突并发 Codex `gpt-6.3-astra @ ultra` 施工）**：
   - `wt-rht-core`：实现 `sandbox.py` + `state.py` + `wormholes.py` + `blanket.py` + `tests/rht_2d/test_core_graph.py`
   - `wt-rht-credit-inv`：实现 `credit.py` + `invention.py` + `llm.py` + `engine.py` + `tests/rht_2d/test_credit_and_invention.py`
   - `wt-rht-arena`：实现 `arenas/base.py` + `arenas/hyper_proto.py` + `runner.py` + `tests/rht_2d/test_hyper_proto_arena.py`
3. **Step 2（主控集成合并 + 全量单测 + 端到端闭环验收）**：
   - 合并三路分支进 `feat/hegel-rht-2d`，跑全套 `pytest tests/rht_2d`；
   - 跑通确定性端到端验收测试（覆盖全 5 阶段 20 回合流 + 刷分防御 + 权限不泄漏 + $I_{VH} > 0$）；
   - **立即启动真实 LLM（`gpt-6.3-astra`）Live Pilot**，亲眼核验 LLM 自主写出的可执行探针、关系谓词、桥接核查与扬弃曲线！
