# 二维黑格尔机（2D Recursive Hegel Machine）统一架构与双轴信用分配设计蓝图

> **定位**：在确定下一阶段测试主战场之前，先把“**纵向递归提出假设与递归论证**”和“**横向哲学树历史扬弃**”这两条正交轴的数学结构、已有黑格尔组件的二维泛化规则、以及正例/反例在双轴上的信用分配（Credit Assignment）机制彻底打通，避免“牵一发动全身”的后期返工。
> **关联证据卷宗**：得出本方案的全部一手构想溯源、各历史分支实证数据、外部局限性批评映射及 RL/因果理论依据，见同目录 [`evidence_dossier.md`](./evidence_dossier.md)。

---

## 1. 统一状态表示：从“两张拼起来的图”到“二维纤维化认识论图” $\mathcal{H}_t^{2\mathrm{D}}$

早期原型（`ResearchGraph` 与 `PhilosophicalForest`）之所以容易割裂，是因为“提子问题图”和“历史规则树”被当成了两套松耦合的数据结构。在 2D 架构里，它们合并为**同一张带类型二维图（结构上对应纤维化范畴 / 双范畴）**：

$$\mathcal{H}_t^{2\mathrm{D}} = \bigl(V_t,\; E_t^{\mathrm{H}},\; E_t^{\mathrm{V}},\; \mathcal{W}_t^{\mathrm{H}},\; \mathcal{W}_t^{\mathrm{V}},\; \mathcal{W}_t^{\mathrm{D}},\; \mathcal{N}_t,\; \mathcal{L}_t\bigr)$$

### 1.1 节点解剖：每个节点都是一个“活的四契约认识论单元”

直接复用并统一既有代码 `Hegel Machine/src/hegel_machine/cognition/wormhole_forest.py` 的四契约抽象与 `paper/hegel_2026/sections/04_method.tex` 的三值 Kleene 守卫及回执契约，每个节点 $v \in V_t$ 定义为：

$$v = \Bigl(\underbrace{h_v}_{\text{可执行载体}},\; \underbrace{(g_v, \mathcal{S}_v, Z_v^{\mathrm{gray}})}_{\text{双层支持域与灰区}},\; \underbrace{(\mathcal{T}_v, \mathcal{O}_v, \Sigma_v)}_{\text{TaskView / ObsMap / ScaleMap}},\; \underbrace{\Gamma_v}_{\text{ATMS 析取支撑标签}},\; \underbrace{p_v}_{\text{4级权限}},\; \underbrace{\mathbf{c}_v}_{\text{双轴信用账本}}\Bigr)$$

其中关键字段的统一语义为：
- **$h_v$（可执行载体）**：不仅可以是“预测规律/求解程序”，也可以是**前提断言、仪器标定器、区分探针/实验脚本、抽象特征提取器或共享概念契约**——因此父假设与子论证共享同一套节点协议与验证合同。
- **$(g_v, \mathcal{S}_v, Z_v^{\mathrm{gray}})$（双层支持域）**：$g_v$ 为三值强 Kleene 逻辑守卫（缺测返回 `UNKNOWN`），$\mathcal{S}_v$ 为实证支撑包络，$Z_v^{\mathrm{gray}}$ 为已证实上界与已证伪下界之间的显式灰区（`UNKNOWN_GRAY_ZONE`，拒绝盲目外推）。
- **$\Gamma_v = \{\mathcal{J}_1, \mathcal{J}_2, \dots\}$（ATMS 极小支撑标签）**：每一条 $\mathcal{J}_k = \{\gamma_{k,1}, \gamma_{k,2}, \dots\}$ 表示支撑 $v$ 成立的一组极小纵向前提合取（**组内 AND，组间 OR**）。只要至少还有一条 $\mathcal{J}_k$ 未被证伪，$v$ 就仍然有效。
- **$\mathcal{N}_t$（反向反例与 Nogood 池）**：每条已证反例 $x^-$ 都绑定到它所证伪的极小前提组合或作用域，构成反向反例树（吸收 `feat/b2-lean-ha-hegel` 的核心突破）。
- **$\mathcal{L}_t$（不可篡改回执账本）**：所有沙箱探针、反例复现、四向撤回凭证全部内容寻址落盘，保证“假设提出（LLM 随机性）”与“事实验证（确定性回执）”严格隔离。

### 1.2 两条正交轴与交换方图（2-Cell）检验

```mermaid
flowchart TB
    subgraph L0["纵向层级 0：目标与抽象概念层 (TaskView / Concept Contracts)"]
        C["抽象共享概念 C^(2)"]
    end

    subgraph L1["纵向层级 1：横向哲学树层 (Historical Aufhebung Axis)"]
        H_old["旧特例 H_old (0-call 保留)"]
        H_a["当前假设 H_a (域 A)"]
        H_b["目标假设 H_b (域 B)"]
        H_old -- "横向扬弃: limit_preserve / split" --> H_a
        H_a -- "横向虫洞 w_H (迁移答案+拉回守卫)" --> H_b
        C -- "横向概念上提 / 继承" --> H_a
        C -- "横向概念上提 / 继承" --> H_b
    end

    subgraph L2["纵向层级 2：前提、表征与区分实验层 (ScaleMap / Premises / Probes)"]
        P1["子前提 gamma_1 (标定/状态)"]
        P2["子前提 gamma_2 (新特征/ScaleMap)"]
        Q_a["主动区分探针 Q_a (打破 K_Q 盲区)"]
        Q_b["迁移后探针 Q_b"]
        H_a <-- "纵向虫洞 w_V (下推冲突 / 上推证据)" --> P1
        H_a <-- "纵向虫洞 w_V (抽象闭环细化)" --> P2
        H_a <-- "纵向虫洞 w_V (VoI 主动探查)" --> Q_a
        Q_a -. "对角虫洞 w_D (迁移调查模板/策略)" .-> Q_b
        H_b <-- "纵向虫洞 w_V" --> Q_b
    end

    subgraph L3["纵向层级 3：确定性观测与反向反例基 (ObservationMap & Nogood Tree)"]
        Obs["确定性沙箱 / 观测回执 L_t"]
        Neg["反向反例树 / ATMS Nogood N_t"]
        P1 --> Obs
        Q_a --> Obs
        Obs -- "反例证伪 (防小样本妄想)" --> Neg
        Neg -. "硬剪枝冲突候选" .-> H_a
        Neg -. "解释消除 / 精准归因" .-> P1
    end
```

**双轴耦合的几何核心（非交换即异常）**：横向移动改变“**规律在何域/何时成立**”，纵向移动改变“**规律凭何前提/经何观测镜头成立**”。借鉴 `广义对位关系.md` 的范畴论思想：先横向迁移再纵向细化，与先纵向细化再横向迁移，两者在非传递误差界 $\varepsilon$ 内应构成一个**近似交换方图（2-Cell）**；一旦该方图不再交换，就自动暴露出隐藏的跨层耦合或迁移前提失效。

---

## 2. 已有黑格尔组件的二维系统化升级（全组件牵一发动全身盘点）

为最大化复用既有黑格尔积累并消除组件间冲突，下面给出**全部 10 个核心组件**从 1D（仅横向或割裂）到 2D（横纵协同）的精确升级规范。

### 2.1 虫洞（Generalized Wormhole）：从 1D 横向迁移升级为“三态虫洞代数”

此前 U4 和 `hegel_2026` 只把虫洞用作**横向**跨领域规则复用。在 2D 架构下，虫洞自然扩展为三种严格类型化、共享同一套非传递误差预算和四级权限门的态射：

1. **横向虫洞 $w_{\mathrm{H}}: v_a \to v_b$（迁移“答案/规律”）**
   - 保留 U4 角色路由 + 守卫拉回 $g_w^{\mathrm{eff}} = g_a(u_w(x)) \land g_b(x) \land g_w^{\mathrm{stored}}(x)$ + ALIGN 近失排除谓词；
   - **去仿射化升级**：不再局限于线性仿射 $(A_w f + b_w)$，升级为 `广义对位关系.md` 中的**带类型结构态射**（角色绑定、协议适配器、对称/单调/守恒/负反馈结构跨度），并沿用非传递误差复合界：
     $$\varepsilon_{\mathrm{total}} = \sum_{j=1}^k \left(\prod_{m=j+1}^k L_m\right)\varepsilon_j, \qquad L_m = \max(1, L_{w_m}).$$

2. **纵向虫洞 $w_{\mathrm{V}} = (\pi^{\downarrow}, \iota^{\uparrow}): v_{\mathrm{parent}} \rightleftarrows v_{\mathrm{child}}$（双向抽象-实证透镜 / Lens）**
   - **为什么纵向依赖边必须是“虫洞”而非普通指针？** 因为父假设与子研究往往处在**不同的概念空间、观测通道或尺度**（例如父层在讨论“系统吞吐骤降/公式边界失效”，子层在检查“缓存键编码/传感器偏置/离散边界变量”）。
   - **四要素定义**：
     - **下推映射（Pullback $\pi^{\downarrow}$）**：把父节点的冲突残差、竞争假设对 $(H_a, H_b)$ 和 `TaskView` 翻译为子层可执行的观测/探针空间（绑定 `ObservationMap` 与 `ScaleMap`），指明“子研究需要区分哪两个父层分支”；
     - **上推映射（Pushforward $\iota^{\uparrow}$）**：把子层获得的标定参数、实证结论或底层反例映射回父层语义空间（例如动态改写父节点待执行的实验参数、收窄父节点守卫，或划掉 $\Gamma_{\mathrm{parent}}$ 中的某条前提）；
     - **纵向非传递误差与闭包合同 $(\varepsilon_{\mathrm{V}}, L_{\mathrm{V}}, \text{closure\_scope})$**：纵向代理实验/实验室标定迁移到父层同样是非传递的（例如子层探针与父层真实场景存在迁移误差 $\varepsilon_{\mathrm{transfer}}$、放大倍数 $L_{\mathrm{up}}$）。若逐层复利后的纵向误差 $\varepsilon_{\mathrm{parent}} > \tau_{\mathrm{parent}}$，权限门自动将子结论降级为 `local_solver_guidance` 或 `bounded_trial`，**严禁带噪的底层代理测试直接 hard-prune 掉一个好的父假设**；
     - **跨层捷径虫洞（Skip-Level Vertical Shortcut）**：允许底层极端反例直接击穿顶层抽象假设（直接写入顶层 `Nogood`），也允许顶层元先验（如守恒律、不变量）直接约束底层探针空间，不必每一步都逐级爬树。

3. **对角虫洞 $w_{\mathrm{D}}: (v_a \downarrow Q_a) \to (v_b \downarrow Q_b)$（迁移“如何递归提问/如何诊断”）**
   - 横向虫洞迁移**是什么（What / Answer）**，对角虫洞迁移**怎么查（How / Inquiry Motif）**。
   - 当分支 $A$ 在遇到某类 $K_Q$ 不可辨识或异常特征时，通过一段有效的纵向递归调查模板 $Q_a$ 成功破局，系统把该纵向子图抽象为可复用的**调查宏动作（Inquiry Option）**；当分支 $B$ 遇到结构对位相似的冲突时，通过 $w_{\mathrm{D}}$ 拉回并实例化为 $Q_b$，把 `manuscript.md` §5.2 的“研究方法书（procedure book）”与 `hegel_2026` M6 Suite 3 的“wormhole-first recursive pullback”收编进同一套虫洞代数。

---

### 2.2 马尔科夫毯（Markov Blanket）：升级为 2D 因果毯 + 对撞机“解释消除（Explaining-Away）”

此前 U4 的动态修改毯 $B_{\mathrm{edit}} \subseteq B_{\mathrm{verify}} \subseteq B_{\mathrm{inspect}}$ 与 `hegel_2026` 的 `d-sepset` 截断主要做**横向防波及**。进入 2D 图后，节点 $v$ 的精确 Pearl 马尔科夫毯包含**四类边界**：

$$\mathrm{MB}_{2\mathrm{D}}(v) = \underbrace{\mathrm{Pa}_{\mathrm{V}}(v)}_{\text{依赖 }v\text{ 的父命题}} \;\cup\; \underbrace{\mathrm{Ch}_{\mathrm{V}}(v)}_{\text{支撑 }v\text{ 的子前提/观测}} \;\cup\; \underbrace{\mathrm{Sp}_{\mathrm{V}}(v)}_{\text{共父配偶(Explaining-Away)}} \;\cup\; \underbrace{\mathrm{Nb}_{\mathrm{H}}(v)}_{\text{横向概念/虫洞邻域}}$$

这里有**两项决定性的二维机制升级**：

1. **激活“共父配偶（Spouses）”实现精确的纵向归因与解释消除**：
   - 在因果图中，马尔科夫毯不仅有父和子，还有**同一子节点的其他父节点（配偶）**。在黑格尔纵向树里，父假设 $H$ 是所有子前提（如 $\gamma_1$: 仪器标定、$\gamma_2$: 上游契约、$\gamma_3$: 本层规律）的共同汇节点（Collider：$\gamma_1 \to H \leftarrow \gamma_2, \gamma_3$）。
   - 平时 $\gamma_1, \gamma_2, \gamma_3$ 彼此独立；**一旦现实反例 $x^-$ 证伪了 $H$（汇节点被观测条件化）**，根据 Pearl Bayes-ball 规则，配偶集 $\mathrm{Sp}_{\mathrm{V}}$ 立刻变成强条件相关。
   - **操作后果**：只要子研究证实“$\gamma_1$ 标定错了”，故障就被 $\gamma_1$ **解释消除（Explaining Away）**，配偶 $\gamma_2, \gamma_3$ 的嫌疑瞬间清零，**彻底保护本层规律不被误伤或误分裂**；反过来，若证实 $\gamma_1$ 完好，嫌疑自动锐化集中到 $\{\gamma_2, \gamma_3\}$。

2. **用“三大通用结构截断规则”替代纯连续 Lipschitz 截断（彻底脱离方程/Jacobian 依赖）**：
   当节点 $u$ 发生修订或撤回时，局部校验毯 $B_{\mathrm{verify}}^{2\mathrm{D}}$ 的外扩在满足以下任一条件时**自截断**：
   - **ATMS 替代支撑截断（纵向上行截断）**：若子前提 $\gamma$ 失效，但父命题 $P$ 的析取标签 $\Gamma_P$ 里仍存在另一条不含 $\gamma$ 的完好支撑集 $\mathcal{J}'$，则 $P$ 免于失效，上行传播立刻停止（修复旧 `research_graph._invalidate` 无差别清空全部祖先的硬伤）；
   - **通用决策松弛 / 接口契约不变截断（横纵通用截断）**：把 U4 的连续 RMSE 松弛 $\delta_w \le \tau - \mathrm{RMSE}$ 泛化为**离散+连续通用不变性**：若 $h_u \to h'_u$ 在下游节点 $z$ 的路由见证集 $X_z^{\mathrm{routed}}$ 上满足输出等价类 / 后置契约不变（或连续误差波及 $\delta_z \le \mathrm{slack}_z$），或该依赖边在运行时边追踪中未被激活，则截断；
   - **双层支持域不相交截断（横向截断）**：若虫洞拉回守卫 $g_w^{\mathrm{eff}}$ 在邻居支持域 $\mathcal{S}_z$ 上恒为 `FALSE`，立即截断，零重验。

---

### 2.3 其余 8 个已有黑格尔组件的 2D 映射总表

| # | 已有组件（出处） | 原 1D 角色 | 2D 升级后的精确角色与耦合规则 |
|---|---|---|---|
| **3** | **四契约分离** (`TaskView`, `ObservationMap`, `ScaleMap`, `ClaimContract`，`wormhole_forest.py`) | 虫洞森林静态合同 | **直接成为纵向递归的 4 个标准层次**：L0 目标契约 → L1 假设命题 → L2 抽象/特征尺度 → L3 观测/探针映射；内置 5 类诊断病因直接充当纵/横路由表 |
| **4** | **观测核 $K_Q$ 与纯似然可辨识筛** (`manuscript.md` §3.2 + U4 Prop. 1 Schur) | 连续拟合防幻影可辨识 | **升级为非参数通用可辨识门控**：在任何横向分裂或采纳前，检查竞争假设是否在现有探针集合 $Q$ 上同构/打平（$H_a \equiv_Q H_b$）；**只要处于 $K_Q$ 盲区，禁止盲目横向分裂，强制触发纵向区分探针生成** |
| **5** | **双层支持域 + 三值 Kleene 守卫 + 灰区** (`cepr_drift` + `hegel_2026` + `wormhole_forest.py`) | 横向防灾难性外推 ($R^2=-1625$) | **横向**：支持域外安全暂缓/边界探测；**纵向**：刻画**探针与子前提的迁移有效域**（例如实验室标定到生产环境的迁移边界进入灰区时，自动触发迁移前提子研究） |
| **6** | **ATMS `Nogood` + 反向反例树 + 四向撤回凭证** (`hegel_2026` + `b2-lean-doctrine`) | 离线撤回合规 + Lean 反例证明 | **双向树硬支柱**：每条反例以极小冲突集挂在树上，横向收紧守卫/撤回误分离，纵向封死已证伪的假前提组合，防止 LLM 反复提出同一类已被证伪的假设 |
| **7** | **极限特例 0-call 保留 + 可撤销软约束** (U4 + `cepr_drift` G3) | 横向旧环境回切 0-call 复用 | **横向**：旧工况回切零调用命中；**纵向**：已验证子引理/标定结果缓存为 **0-call 纵向捷径**，底层前提变化时可在 $\mathrm{MB}_{\mathrm{V}}$ 内干净软撤回而不毒化整棵树 |
| **8** | **保守泛化门控 + 比特校准 MDL / 自由能** (`Hegel_assumption.md` + U4 + `hegel_2026`) | 横向四象限仲裁（重权/分裂/上提/暂缓） | **双轴统一仲裁器**：把**纵向概念/谓词发明**纳入同一 MDL/自由能目标——当横向不断分裂导致描述长度爆炸时，引入 1 个纵向新特征/谓词折叠多条横向例外，自然触发“表征扬弃” |
| **9** | **四级权限门** (`retrieve` → `bounded_trial` → `local_guidance` → `validated_pruning`) | 限制横向虫洞越权 | **2D 复合信任天花板**：同时受横向与纵向复合非传递误差 $\varepsilon_{\mathrm{total}}$ 及回执完备性约束，严防未闭环的子研究或跨层代理测试把父假设误杀 |
| **10** | **Epoch 版本化与外部锚点控制** (`黑格尔机和泛函分析.md` §四) | 文档中提出，未接入 | **纵向表征/度量演化的防作弊锁**：当纵向递归发明新观测量或修改距离度量导致新旧分数不可比时，开启新 Evaluation Epoch，通过固定外部 `TaskView` 硬锚点校验新旧表征优劣 |

---

## 3. 核心攻坚：横纵双轴 × 正例/反例 信用分配引擎（2D Credit Assignment）

### 3.1 为什么标准 RL 标量信用分配会在这里失效（4 大病灶）

1. **认识论动作的“零即时奖励”病灶（POMDP Observation-CAP）**：纵向子探针/前提核查本身只花成本、不直接产出任务得分，真实价值要在 2–3 层之上的父假设切换决策时才兑现。
2. **反例与正例的语义极度不对称（符号反转陷阱）**：若**子探针**抓出反例并提前否决错误父假设，普通 RL 会因父尝试失败而惩罚整条轨迹，反而把立功的证伪探针给罚死。
3. **双轴归因混叠**：同一条失败反例，可能是横向换了工况（应保留机制、收窄守卫），也可能是纵向传感器/前提坏了（应修子前提、保护父规律）。
4. **合取（AND）与析取（OR）逻辑结构**：父假设依赖 $\gamma_1 \land \gamma_2 \land \gamma_3$。失败时往往只是**单个罪魁**（需稀疏精准反事实归因，不能均匀涂抹负分），成功时则是**多组件协同**（需反事实边际贡献 / Shapley 分配）。

### 3.2 核心架构：双账本分离（结构真值账本 vs. RL 效用价值账本）

1. **结构认识论账本（Exact / Symbolic）**：由确定性回执、ATMS 极小冲突集、2D 马尔科夫毯和四级权限门驱动——决定“谁对、谁错、谁有效、谁被撤回”。
2. **经济效用与策略信用账本（RL / Decision-Theoretic）**：融合 HRL Options、POMDP 信息价值下界（VoI-floored TD）、事后信用分配（HCA）、反事实 Shapley / 差分奖励（Difference Rewards）和事后经验回放（HER）——决定“未来把 LLM 调用和探针预算优先投给哪个节点、哪条虫洞、哪种递归调查策略”。

```mermaid
flowchart LR
    Ev["新实证反馈到达"] --> Split{"正例 x+ 还是 反例 x- ?"}

    Split -- "正例 x+ (成功)" --> VP["象限 1: 纵向正例信用<br/>事后决策翻转 VoI + 局部精确 Shapley<br/>(解决 O-CAP 零即时奖励)"]
    Split -- "正例 x+ (成功)" --> HP["象限 3: 横向正例信用<br/>跨期摊销差分奖励 (0-call 省流)<br/>+ 支撑包络扩张 + 负约束剪枝分红"]

    Split -- "反例 x- (失败/证伪)" --> Sub{"发生时机?"}
    Sub -- "主动子探针提前拦截坏假设" --> AntiInv["符号反转保护律!<br/>父候选: 写入 Nogood / 降权<br/>子探针: 按避免损失 Harm_avoided 给重奖!"]
    Sub -- "父节点运行期真实失败" --> MB["象限 2: 纵向介入式归因 (MB_V 内)<br/>按嫌疑分测试最优子前提 u*"]
    MB -- "u* 实测失败" --> BlameV["确认为 Halpern-Pearl 真因<br/>仅罚 u*, 配偶节点解释消除(0责)!"]
    MB -- "全部纵向前提通过" --> BlameH["颁发纵向清白凭证 -> 移交象限 4"]

    BlameH --> HC{"x- 落点判定"}
    HC -- "在支持域外 / 灰区" --> ScopeBlame["仅罚过宽守卫 g_v<br/>保留原机制 h_v 为 0-call 特例"]
    HC -- "支持域内同输入冲突" --> KQBack["K_Q 观测碰撞!<br/>回弹纵向触发新特征/探针发明"]
    HC -- "支持域内单叶失效" --> LocalBlame["仅罚局部例外/单条横向虫洞"]
    HC -- "多兄弟同向残差" --> LiftBlame["归因共享祖先 C -> 触发保守概念上提"]
```

### 3.3 2×2 信用分配精确公式与算法规则

#### 象限 1：纵向 × 正例（解决 O-CAP 零即时奖励）
1. **事后决策翻转信息价值（Hindsight VoI Credit）**：
   $$\Delta \mathrm{VoI}^{\mathrm{hindsight}}(q \to H;\, \tau_t) \;=\; U\bigl(H^{\mathrm{post}}(q), \tau_t\bigr) - U\bigl(H^{\mathrm{pre}}(\neg q), \tau_t\bigr) - \mathrm{Cost}(q).$$
   翻转父决策并带来收益的探针获高额正向 VoI 信用；未改变决策的探针仅获微小先验熵减确认分，扣除探测成本后自然抑制冗余提问。
2. **纵向合取链的局部精确反事实 Shapley 分配**（由于活跃纵向子图 $|\mathcal{J}_H| \le 6$，用账本 $\mathcal{L}_t$ 零 LLM 重放即可精确算出）：
   $$\phi_u^{\mathrm{V}}(H, \tau_t) = \sum_{S \subseteq \mathcal{J}_H \setminus \{u\}} \frac{|S|!\,(|\mathcal{J}_H|-|S|-1)!}{|\mathcal{J}_H|!}\,\Bigl[V_{\mathrm{replay}}(S \cup \{u\}) - V_{\mathrm{replay}}(S)\Bigr].$$
3. **对角宏策略分红（HRL Option Credit）**：将正 $\Delta\mathrm{VoI}$ 同步归功给生成该子树的对角虫洞调查模板 $w_{\mathrm{D}}$。

#### 象限 2：纵向 × 反例（反符号反转律 + Halpern-Pearl 介入式归因）
1. **场景 2A — 主动证伪成功（符号反转保护律）**：坏父候选 $H_{\mathrm{bad}}$ 记负分入 `Nogood`；拦截它的子探针 $q$ 获正向避损信用：
   $$r_{\mathrm{falsify}}^+(q;\, x^-) = \mathrm{Harm}_{\mathrm{avoided}}(H_{\mathrm{bad}}, x^-) - \mathrm{Cost}(q).$$
2. **场景 2B — 运行期失败的纵向介入归因（$\mathrm{MB}_{\mathrm{V}}$ 内 Halpern-Pearl 真因定位）**：
   - 仅在 $\mathrm{MB}_{\mathrm{V}}(H)$ 圈定嫌疑集（毯外严格 0 责）；
   - 按 $\mathrm{Suspect}(u \mid x^-) \propto P(\mathrm{fault}_u \mid x^-) \cdot (1 - \mathrm{FreshSupport}(u, x^-)) \cdot \mathrm{Cost}_{\mathrm{test}}(u)^{-1}$ 排序；
   - 最小介入实测最高嫌疑 $u^*$：若失败则定为 `but-for` 真因，配偶集 $\mathrm{Sp}_{\mathrm{V}}(u^*)$ 解释消除免责；若全部通过则签发**纵向清白凭证**移交横向轴。

#### 象限 3：横向 × 正例（跨期摊销差分奖励 + 负约束剪枝分红）
1. **跨期摊销差分奖励（Delayed Amortization Difference Reward）**：
   $$\Delta R_{\mathrm{amort}}(a \to t') = \Bigl[U(v, t') - U_{\mathrm{no}\text{-}a}(t')\Bigr] + \lambda_{\mathrm{cost}}\Bigl[\hat{c}_{\mathrm{fresh}}(t') - c_{\mathrm{actual}}(t')\Bigr],$$
   配非平稳遗忘衰减 $\gamma_{\mathrm{H}} \in (0, 1]$，把 0-call 旧特例回切、概念复用、虫洞迁移的延迟红利精准回算给祖先结构。
2. **反向反例树剪枝分红**：每当 `Nogood` 在付费探测/LLM 调用前拦截一个注定失败的候选，按省下成本给该 `Nogood` 记正向剪枝分红。
3. **支持域扩张不越界**：正例仅扩张实证支持包络 $\mathcal{S}_v$，不无根据放大乐观外推。

#### 象限 4：横向 × 反例（守卫之罪 vs. 机制之罪 + 反例 HER 资产化）
- **4A 支持域外 / 灰区失效** ($x^- \notin \mathcal{S}_v$ 且 $g_v(x^-)=\mathrm{TRUE}$)：**仅罚守卫 $g_v$ 过宽**，保留机制 $h_v$ 作为 0-call 极限特例；
- **4B 支持域内同输入冲突** ($x^- \in \mathcal{S}_v$)：若有可观测时间漂移则建时间窗口分支；若观测相同结果相反则是 **$K_Q$ 观测碰撞 → 回弹纵向轴触发新特征/探针发明**；
- **4C 支持域内单叶/单虫洞失效**：仅罚局部特例或该条横向虫洞，共享祖先 $C$ 与健康兄弟 0 责；
- **4D 多兄弟对齐残差失效**：归因共享祖先 $C$ → 触发**保守概念上提** ($C^{(1)} \to C^{(2)}$)，旧概念保留为 0-call 特例；
- **反例 HER 事后经验重标**：失败候选的反例既作为永久负见证 $N_b$，又可在其真正自洽的另一历史子域做低权限重标归档。

---

## 4. 统一双轴仲裁循环与防失控护栏

1. **Tier 0（0-Call 支持域极速复用）**：无活跃 `Nogood` 且 $\mathcal{S}_v$ 覆盖当前输入的活跃节点、极限特例与高权限横向虫洞优先 0-LLM 闭合。
2. **Tier 1（$K_Q$ 不可辨识门控 — 纵向探查优先于盲目横向分裂）**：竞争解释在现有观测 $Q$ 下打平且存在 $\mathrm{VOI}(q) > \mathrm{Cost}(q)$ 的纵向区分探针时（优先检索对角虫洞 $w_{\mathrm{D}}$），**先纵向探查再做结构编辑**。
3. **Tier 2（统一 2D 自由能 + RL 期望效用仲裁）**：所有横纵动作统一按下列目标排序并在局部 2D 修改毯 $B_{\mathrm{verify}}^{2\mathrm{D}}$ 内核验后提交：
   $$\mathrm{Score}_{2\mathrm{D}}(a) \;=\; \mathbb{E}\bigl[-\Delta \mathcal{F}_{\mathrm{MDL}}(a)\bigr] \;+\; \mathbb{E}\bigl[\Delta \mathrm{VoI}_{\mathrm{future}}(a)\bigr] \;-\; \lambda_{\mathrm{risk}}\,\mathrm{Harm}_{\mathrm{OOD}}(a) \;-\; \lambda_{\mathrm{cost}}\,\mathrm{Cost}(a).$$
4. **防失控护栏**：深度上限 $D_{\max} \in \{3, 4\}$ + 边际信息早停 + ATMS/语义摘要防循环锁 + 轻量结构化信用账本（UCB/Thompson）驱动元策略 $\pi_t^{2\mathrm{D}}$。

---

## 5. 待审阅与拍板的 3 个关键设计取舍

1. **纵向“特征/谓词/度量发明”的开放边界**：A（推荐）允许 LLM 自由编写可执行特征/探针并开启 Epoch 版本化，同时冻结外部 `TaskView` 锚点防改尺子；vs. B 连带做双层评估器演化。
2. **RL 信用层形态**：A（推荐）结构化非参数折扣信用账本 + 轻量上下文仲裁器（小样本 10–50 步见效、全可归因）；vs. B 训练神经网络策略梯度。
3. **ATMS 反向反例树撤回属性**：A（推荐）可重放反例见证 + 允许在底层漂移时经四向凭证软撤回；vs. B 静态硬公理反例。
