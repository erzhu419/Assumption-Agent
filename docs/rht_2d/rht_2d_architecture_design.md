# 二维黑格尔机（2D Recursive Hegel Machine）统一架构与双轴信用分配设计蓝图（V2）

> **版本状态**：V2（经 ChatGPT `6.3 Astra Pro` 深度逻辑与创造性评审后，由主控独立裁决修订定稿；完整评审原文见 [`reviews/20261214_1050_rht_2d_gpt63_astra_pro_review.md`](./reviews/20261214_1050_rht_2d_gpt63_astra_pro_review.md)，全部依据与复核数据见 [`evidence_dossier.md`](./evidence_dossier.md)）。
> **核心科研总命题（V2 升级版）**：
> **一个能够递归研究自身观测条件、表征方式与迁移前提的智能体，能否通过持续的历史理论扬弃，在固定基础交互接口与资源预算下，逐步拓展未来可构造的实验策略集合 $\Pi_t(B)$、缩小观测不可辨识等价类、降低认识未知世界所需的最小实验成本 $\kappa_t$，甚至把原本不可区分的世界（$\kappa_t = +\infty$）变为可区分的世界（$\kappa_{t+1} < +\infty$）？**

---

## 1. 五大核心子系统与“一图三投影”语义架构

在 V1 将 10 个既有黑格尔组件二维化的基础上，V2 进一步把它们收敛为**共享同一份版本化事件图与回执账本的 5 大核心子系统**，并用**一图三投影**彻底消除逻辑支撑、调查控制与因果诊断之间的语义混叠。

### 1.1 统一状态对象与五类认识演化

$$\mathfrak{H}_t \;=\; \bigl(\mathcal{H}_t,\; \mathcal{B}_t,\; \mathcal{Q}_t,\; \mathcal{P}_t,\; \mathcal{N}_t,\; \mathcal{L}_t,\; \pi_t\bigr)$$

| 成员 | 核心职责 | 收敛的既有黑格尔组件 | 对应的认识能力演化 |
|---|---|---|---|
| **$\mathcal{H}_t$（可执行理论与证明）** | 活理论节点、带权限 ATMS 支撑与作用域 | 四契约、Kleene 守卫、支持域与灰区、四级权限门 | $\mathcal{H}_t \to \mathcal{H}_{t+1}$：修订对世界的解释 |
| **$\mathcal{B}_t$（关系与可证伪迁移桥）** | 横/纵/对角三态虫洞及其显式桥接命题 $B_w$ | 广义对位关系、非传递契约复合、近似交换方图 | $\mathcal{B}_t \to \mathcal{B}_{t+1}$：修订知识如何跨层/跨域成立 |
| **$\mathcal{Q}_t$（递归调查与实验库）** | 主动区分探针、标定程序与可复用调查 Option | `ResearchGraph`、方法书、$K_Q$ 区分实验 | $\mathcal{Q}_t \to \mathcal{Q}_{t+1}$：发明并迁移新的调查方法 |
| **$\mathcal{P}_t$（表征、谓词与尺度库）** | 可执行特征/关系谓词与 `ScaleMap` 演化 | 反例后缀编译、CEGAR、Epoch/版本管理 | $\mathcal{P}_t \to \mathcal{P}_{t+1}$：发明新的认识概念与观测镜头 |
| **$\mathcal{N}_t$（反向反例与负约束）** | 三层反例（永久见证 / 逻辑解释 / 可撤回适用性） | ATMS `Nogood`、B2 Lean 反向反例树、四向撤回凭证 | 历史证伪成为硬约束与新概念生成器 |
| **$\mathcal{L}_t$（不可篡改事件回执）** | 内容寻址的沙箱执行、观测与撤回凭证 | 不可篡改回执账本 | 隔离 LLM 随机提案与确定性事实验证 |
| **$\pi_t$（研究策略与信用引擎）** | 双账本 2×2 反事实信用与预算调度 | HRL Options、VoI、跨期资产估值、上下文仲裁 | $\pi_t \to \pi_{t+1}$：持续学会“怎么更有效地研究” |

### 1.2 单一事件超图 → 三种严格分离的语义投影

V1 将逻辑支撑、调查派发、现实因果和迁移关系混画在同一张边集上，可能把合法的调查控制环（$H \to \text{查 }\gamma \to \text{改 }H$）误判为循环论证。V2 保持**底层只有一张版本化、带类型的事件图**，但按推理职责导出三个严格投影：

$$\mathfrak{H}_t \;\xrightarrow{\;\text{projection}\;}\; \bigl(\mathcal{G}_t^{\mathrm{proof}},\;\; \mathcal{G}_t^{\mathrm{inquiry}},\;\; \mathcal{M}_t^{\mathrm{causal}}\bigr)$$

1. **$\mathcal{G}_t^{\mathrm{proof}}$（带权限有根证明超图）**：AND/OR 超图，按最小不动点从有效回执/公理出发迭代求值——**彻底禁止无根循环自证**。
2. **$\mathcal{G}_t^{\mathrm{inquiry}}$（调查控制图）**：允许递归、回访与迭代修订，负责生成子假设、子实验与调查 Option。
3. **$\mathcal{M}_t^{\mathrm{causal}}$（局部诊断因果模型）**：用于运行期故障归因、最小介入修复与配偶优先级更新；若毯内解释无法恢复故障，自动扩展模型引入遗漏变量假设。

### 1.3 节点解剖：四契约在任意纵向深度递归复现

不再把四契约硬绑死在四个固定层级，而是让**任意深度的每一个研究节点**都携带完整四契约（补齐 V1 遗漏的显式 `ClaimContract` $\mathcal{C}_v$）：

$$v = \bigl(h_v,\; \mathcal{T}_v,\; \mathcal{O}_v,\; \Sigma_v,\; \mathcal{C}_v,\; (g_v, \mathcal{S}_v, Z_v^{\mathrm{gray}}),\; \Gamma_v,\; \nu_v,\; \mathbf{c}_v\bigr)$$

纵向递归深度完全由**未解决的认识论义务**驱动，每一层子研究都有独立的 `TaskView`、`ObservationMap`、`ScaleMap` 和 `ClaimContract`。

```mermaid
flowchart TB
    subgraph Core["统一底层：版本化事件图与回执账本 L_t"]
        direction LR
        P["证明投影 G_proof<br/>(有根最小不动点 + 带权限 ATMS)"]
        I["调查控制投影 G_inquiry<br/>(允许递归/回访 + HRL Option)"]
        M["局部因果投影 M_causal<br/>(贝叶斯配偶排序 + 介入修复)"]
    end

    subgraph AxisH["横向轴：历史哲学树扬弃 (Aufhebung)"]
        H_old["旧特例 H_old (0-call 保留)"]
        H_a["当前假设 H_a (域 A)"]
        H_b["目标假设 H_b (域 B)"]
        C_lift["保守泛化共享概念 C^(2)"]
        H_old -- "收窄守卫 / 极限保留" --> H_a
        H_a -- "横向虫洞 w_H + 桥接命题 B_w" --> H_b
        C_lift --> H_a
        C_lift --> H_b
    end

    subgraph AxisV["纵向轴：递归论证、表征与实验发明"]
        Sub["子假设 / 标定 / 桥接核查"]
        Opt["调查 Option Q_a (多步互补探针)"]
        Pred["新谓词 / 新 ScaleMap P_t<br/>(由反例区分后缀或非交换方图编译)"]
        Opt_b["迁移后调查策略 Q_b"]
        H_a <-- "纵向虫洞 w_V + 桥接命题 B_w" --> Sub
        H_a <-- "纵向虫洞 w_V" --> Opt
        H_a <-- "ScaleMap 细化" --> Pred
        Opt -. "对角虫洞 w_D (迁移调查 Option)" .-> Opt_b
        H_b <-- "纵向虫洞 w_V" --> Opt_b
    end

    subgraph NegLayer["反向反例树 N_t (三层：永久见证 / 可修解释 / 可撤回适用性)"]
        Neg["反例见证 x- & ATMS Nogood"]
    end

    Core -.-> AxisH
    Core -.-> AxisV
    Opt --> Neg
    Neg -- "硬剪枝 + 触发区分后缀编译" --> Pred
    Neg -- "否定合取 H_src ∧ B_w ∧ G_w" --> AxisH
```

---

## 2. 既有黑格尔组件的 V2 精炼与逻辑闭合

### 2.1 三态虫洞统一抽象 + 虫洞自身升级为“可递归研究的假设”

所有横/纵/对角虫洞统一为同一基类契约 $w = (R_w, G_w, B_w, E_w, P_w)$（工程上拆为清晰的 `HorizontalBridge`、`VerticalLens`、`DiagonalInquiryTemplate`，无需引入重型抽象集合演算）：
- **$B_w$（显式可证伪桥接命题 — V2 核心增量）**：每条重要虫洞不再只是“管道”，而是自带可执行的迁移假设 $B_w$（例如“实验室/副本区分结果能够预测正式环境”）。父结论的真实逻辑结构是：
  $$H_{\mathrm{target}} \;\Leftarrow\; H_{\mathrm{source}} \;\land\; B_w \;\land\; G_w.$$
  一旦目标域出现反例，被否决的是这个三元合取——系统自动可以递归调查三件事：**源规律错、映射桥 $B_w$ 错，还是适用守卫 $G_w$ 变了**（直击 CEPR 144/568 错放根源）。
- **补全初始误差的通用契约复合**：在连续情形完整保留初始误差 $e_0$：
  $$e_k \le \left(\prod_{m=1}^k L_m\right)e_0 + \sum_{j=1}^k \left(\prod_{m=j+1}^k L_m\right)\varepsilon_j, \qquad L_m = \max(1, L_{w_m});$$
  在一般离散程序/逻辑情形推广为一般契约复合 $E_{1:k} = E_k \circ \cdots \circ E_1$（允许输出集、后置条件或协议保证），非传递纵向误差超容差时自动限制子结论权限，防底层噪点误杀父假设。
- **非交换方图升级为主动发现任务**：两条路径 $P_1 = V_B \circ H$ 与 $P_2 = H' \circ V_A$ 在共同外部语义下比较 $D_\square(x) = d_{\mathcal{T}}(\mathrm{Obs}(P_1(x)), \mathrm{Obs}(P_2(x)))$，分为 `COMMUTES` / `VIOLATED` / `UNRESOLVED` / `INCOMPARABLE` 四态。非交换首先反驳的是路径相容性，并自动生成纵向发现任务：**寻找条件/谓词 $z$ 使 $D_\square(x \mid z) \le \varepsilon$ 且能解释未见方图**。

### 2.2 2D 马尔科夫毯重构：修复配偶清零误区 + 统一接口投影截断

1. **修正配偶解释消除语义（从“清零”改为“贝叶斯优先级动态更新”）**：
   V1 中“证实仪器坏了则配偶本层规律嫌疑归零”在多故障场景（$P(A)=P(B)=0.1, F=A\lor B$ 时 $P(B\mid F,A)=0.1 \neq 0$）下在数学上不成立。V2 改为：
   - 解释消除动态降低配偶嫌疑（按 $P(F_i \mid e_{\mathrm{new}}) \propto P(e_{\mathrm{new}} \mid F_i, e_{\mathrm{old}}) P(F_i \mid e_{\mathrm{old}})$ 重排调查优先级），优先修好 $A$ 后立刻实测 $F$ 是否恢复；
   - **只有当最小介入修复 $A$ 确实使 $F$ 恢复（或获明确互斥证据）时，才停止动 $B$**；若修完 $A$ 仍失败，立即按更新后的后验继续定位联合故障 $B$。
2. **分离修改证明毯与因果调查毯**：保留 $B_{\mathrm{edit}} \subseteq B_{\mathrm{verify}} \subseteq B_{\mathrm{inspect}}$ 作为证明与修订隔离边界；另设局部因果调查毯 $B_{\mathrm{causal}}$ 指导故障定位，且允许在毯内修复无效时自动向外扩展提出遗漏变量假设。
3. **统一局部传播截断判据（杜绝权限泄漏）**：
   修复 V1 中“有替代支撑就截断但可能悄悄丢失 `validated_pruning` 权限”的漏洞。定义下游消费者 $z$ 对上游节点 $u$ 的依赖接口投影 $I_{u\to z} = \mathrm{Proj}_z(h_u, g_u, \mathcal{S}_u, p_u, E_u, \Gamma_u, \nu_u)$，三大截断规则统一为单一原则：
   $$\mathrm{Stop}(u \to z) \;\iff\; I_{u \to z}^{\mathrm{old}} \equiv_z I_{u \to z}^{\mathrm{new}},$$
   即仅当下游实际消费的**行为契约、决策松弛、支持域激活状态与权限等级全部等价保持**时才自截断。

### 2.3 带权限的有根 ATMS + 三层反向反例树

- **严格分离“尚未证伪”与“有根有效”**：
  $$\mathrm{Valid}(v, c, \nu, p) \iff \exists \mathcal{J} \in \Gamma_v:\; \mathcal{J}\text{ 有根可追溯} \;\land\; \mathcal{J}\text{ 在 }(c,\nu)\text{ 成立} \;\land\; \mathcal{J}\cap \mathcal{N}_t^{\mathrm{act}}=\varnothing \;\land\; \mathrm{Perm}(\mathcal{J})\succeq p \;\land\; \mathrm{Err}(\mathcal{J})\le \tau_v.$$
  同一条证明 $\mathcal{J}$ 内部取最弱权限、不可跨证明拼接“A 的高权限 + B 的低误差”；证明系统在有根最小不动点上求解，彻底防止自证循环。
- **三层反例模型 + `SUSPENDED` 暂挂态**：
  每条反例记为 $N = (\text{Witness 永久事实},\; \text{Interpretation 可修订逻辑解释},\; \text{Applicability 可软撤回适用条件})$。旧结论一旦遭遇可信反例，即使新理论 $\rho_{\mathrm{new}}$ 尚未找到，也允许立即将其高权限置为 **`SUSPENDED`**，完成新解验证后再补全四向撤回凭证 $\mathcal{W}=(\rho_{\mathrm{prior}}, \rho_{\mathrm{pres}}, \rho_{\mathrm{fail}}, \rho_{\mathrm{new}})$。

---

## 3. 核心创造性闭环：决策可辨识性、反例后缀编译与观测能力演化

### 3.1 广义观测等价类 + 决策可辨识性（$\rho(C)$）

将 $K_Q$ 从线性空间推广到预算 $B$ 下自适应调查策略集合 $\Pi_t(B)$ 诱导的观测等价类：
$$\theta_1 \sim_{\Pi_t, B} \theta_2 \iff \forall \pi \in \Pi_t(B),\;\; P_{\theta_1}^{\pi}(O_{0:T}) = P_{\theta_2}^{\pi}(O_{0:T}).$$
同时引入**最小最坏决策遗憾**区分“理论未决”与“决策未决”（直击 CEPR 中 32 次关系未唯一却已确定唯一正确行动的实证）：
$$\rho(C) = \min_{\mu \in \Delta(\mathcal{A})} \max_{\theta \in C}\Bigl[\max_a U(\theta, a) - \mathbb{E}_{a \sim \mu} U(\theta, a)\Bigr].$$
- **理论未决但 $\rho(C) = 0$**：直接安全执行共同最优行动，不白烧探针预算，仅标记理论待决；
- **$\rho(C) > \tau_{\mathrm{regret}}$ 且现有 $\Pi_t(B)$ 有区分方案**：执行多步调查 Option；
- **$\rho(C) > \tau_{\mathrm{regret}}$ 且现有探针全打平**：启动 **`InventProbe / InventPredicate` 发明 Option**（彻底解除 V1 的 Tier 1 死锁！）。

### 3.2 纵向特征与探针自主发明的可执行闭环（反例区分后缀编译）

明确**三层信息边界**：① 表征重组（压缩已有信息）、② 信息恢复（从被 `ScaleMap` 丢弃的原始历史中挽回信号）、③ 信息获取（通过新实验/新干预打破物理盲区——任何纯函数都无法从相同观测中凭空变出不存在的信息）。

当发现当前表征合并了两个真实行为不同的情境 $\phi(h) = \phi(h')$，但在接续操作序列 $c$ 后产生不同结果 $o(\mathrm{run}(h, c)) \neq o(\mathrm{run}(h', c))$ 时，执行 5 步可执行编译闭环：
1. **缩减区分后缀**：找到保持差异的最短操作序列 $c^\star$，排除执行/测量故障；
2. **编译主动探针**：把 $c^\star$ 封装为可执行探针 $q^\star(h) = o(\mathrm{run}(\mathrm{copy}(h), c^\star))$；
3. **尝试低成本谓词提升**：让 LLM 从决策前可得的原始历史中合成廉价谓词 $f$ 预测 $q^\star$；若命中则升级表征 $\phi'(h) = (\phi(h), f(h))$（信息恢复层）；
4. **保留主动实验**：若任何被动历史都无法预测 $q^\star$，则把 $q^\star$ 作为一等付费主动探针沉淀入 $\mathcal{Q}_t$（信息获取层）；
5. **回流横向扬弃与对角沉淀**：用新表征/新探针重整历史例外（校验完整描述长度 $\Delta L = L(f) + L(B_f) + L(\text{exc}_{\mathrm{after}}) - L(\text{exc}_{\mathrm{before}}) < 0$），并将此次调查过程抽成对角虫洞模板 $w_{\mathrm{D}}$。

### 3.3 历史知识改变未来观测能力的数学主线

随着历史理论、标定程序、新谓词与对角调查模板持续沉淀，在相同外部物理接口与预算 $B$ 下，机器的可执行调查策略集扩张 $\Pi_t(B) \subseteq \Pi_{t+1}(B)$，等价类收缩 $\sim_{\Pi_{t+1}, B} \subseteq \sim_{\Pi_t, B}$。定义以错误率 $\le \delta$ 区分两个竞争世界的最小实验成本：
$$\kappa_t(\theta_i, \theta_j; \delta) = \inf_{\pi \in \Pi_t(B)} \bigl\{\mathbb{E}[C(\pi)] : P_\pi(\mathrm{error}) \le \delta\bigr\}.$$
真正的二维认识能力增长表现为 $\kappa_{t+1} < \kappa_t$，乃至从不可区分跃迁为可区分（$\kappa_t = +\infty \longrightarrow \kappa_{t+1} < +\infty$）。

---

## 4. V2 2×2 双轴信用分配引擎（统一外生收益锚 + 防刷分 + 多步 Option）

保留 V1 的**双账本分离**（确定性结构真值账本 vs. RL 经济效用账本）与**2×2 四象限结构**，同时通过 5 项精准修订彻底堵死重复计账与激励扭曲漏洞：

### 4.1 唯一外生经济收益锚（根治“提垃圾假设再证伪”刷分漏洞）

所有四象限经济正奖必须锚定同一个外部任务窗口收益与**提案前冻结的参考基线 $\pi_0$**（在线轻量化实现时，$\pi_0$ 直接取调查前已缓存的最佳安全动作 $a^{\mathrm{pre}} \in \mathcal{A}_{\mathrm{safe}}$，零额外 LLM 成本）：
$$G_\tau = \sum_{t \in \tau} \gamma^{t-t_0}\Bigl[U_{\mathcal{T}}(y_t, a_t) - \lambda_c C_t - \lambda_r L_t\Bigr], \qquad D_\tau = \mathbb{E}[G_\tau \mid \pi] - \mathbb{E}[G_\tau \mid \pi_0].$$
- **反垃圾提案刷分律**：若某提案器先造一个损失 100 的垃圾假设再派探针花 1 成本将其证伪，外部真实增益 $D_\tau = -2 < 0$，整体方案记负分；**只有当冻结基线 $\pi_0$ 本身会落入该风险时，避损才转化为正外部经济奖**！同时保留探针自身的**局部诊断精度反馈**，让好检测器继续变强，而垃圾提案器承担负收益。

### 4.2 四象限核心修订规则

| 象限 | V2 精确机制 | 修复的 V1 漏洞 |
|---|---|---|
| **Q1 纵向 × 正例** | **多步 HRL Option 估值** $Q(b, \omega) = \mathbb{E}_\omega[\sum_{j<K}\gamma^j r_{t+j} + \gamma^K V(b_{t+K})]$ + **等价类分组局部反事实 Shapley**（优先按确定性重放/配对干预计算） | 解决互补双探针（如 $q_1=R, q_2=R\oplus Y$）单步 VoI 全负被扼杀的问题；按功能/来源等价类分组堵死“复制玩家刷 Shapley”漏洞 |
| **Q2 纵向 × 反例** | **符号反转保护律（锚定 $\pi_0$）** + **三级介入诊断**：① 故障证据 $\mathrm{Fault}(u)=1$ → ② 修复增益 $\Delta_{\mathrm{repair}}(S)$ → ③ 极小联合修复 $S^\star$；探针选择直接最大化**修复决策 VoI** | 解决单故障查出即误判为唯一 HP 真因的漏洞，自然兼容多故障/联合故障，且统一了正例探查与反例诊断的决策引擎 |
| **Q3 横向 × 正例** | **资产全生命周期边际价值** $A_k(T) = -C_{\mathrm{build}}(k) + \sum_{t>s}\gamma^{t-s}[\Delta U_{k,t} + \lambda_c\Delta C_{k,t} - C_{\mathrm{maint}}(k,t)]$；`Nogood` 剪枝分红按相对无 `Nogood` 基线的**实际省下验证成本减误剪损失**计费 | 堵死造 100 个垃圾候选反复剪枝刷分，同时把维护/构建成本纳入净资产，避免树无限膨胀 |
| **Q4 横向 × 反例** | 在“守卫之罪 / 机制之罪”之外，显式增加**迁移桥 $B_w$ 之罪**与**灰区路由越权之罪**；反例 HER 仅允许重标“已验证子域/必要条件/独立引理”，不虚增外部总收益 | 防止把共享观测通道损坏或虫洞映射失效误归因为概念上提，守住 HER 真实边界 |

### 4.3 三重正交时间尺度（彻底解决“历史保留”与“非平稳遗忘”的冲突）

| 时间尺度 | 维护对象 | 更新规则 |
|---|---|---|
| **认识论时间** | 历史见证、回执、反例事实 | 永久保存；依赖变更触发适用性复核或 `SUSPENDED` |
| **经济时间** | 资产建设成本与跨期摊销回报 | 按实际时间步折现 $\gamma^{t-s}$ |
| **策略时间** | 动作/虫洞/调查模板的当前期望收益 | 按工况相似度与该工况有效经验计数衰减：$w_i(t) = K(c_t, c_i)\lambda^{N_{c_i}(t) - N_{c_i}(i)}$ |

在 $A \to B \to A$ 长周期切换中，工况 $B$ 跑得再久也不会无条件抹除工况 $A$ 的策略统计。

### 4.4 双轴超加性协同分解（未来核心评估量）

定义能力组合 $(V, H) \in \{0, 1\}^2$ 下的期望外部净收益 $F_{vh} = \mathbb{E}[G_\tau \mid V=v, H=h]$，双轴交互协同项与两轴 Shapley 分摊为：
$$I_{VH} = F_{11} - F_{10} - F_{01} + F_{00}, \qquad \phi_V = F_{10} - F_{00} + \tfrac{1}{2}I_{VH}, \qquad \phi_H = F_{01} - F_{00} + \tfrac{1}{2}I_{VH},$$
并单独度量对角虫洞净价值 $\Delta_D = F_{11}^{\mathrm{transfer\ inquiry}} - F_{11}^{\mathrm{local\ reinvention}}$。

---

## 5. 统一双轴仲裁循环与 3 项拍板定案

### 5.1 两层单位解耦的统一仲裁循环（含完整运行流程图）

在吸收 `6.3 Astra Pro` §5.1 运行闭环的基础上，补全了**运行期反例即时入库与三级介入诊断回流**以及**预算耗尽/灰区风险时的安全暂缓（`Abstain / SUSPENDED`）出口**，保证任意分支无死锁、有终止：

```mermaid
flowchart TD
    A["新任务到达 / 外部输入"] --> B["恢复相关历史、0-call 特例与有根证书 (G_proof)"]
    B --> C{"决策是否已有充分支撑?<br/>(rho(C) <= tau 且权限达标)"}
    C -- "是" --> D["执行行动并记录确定性回执 L_t"]
    D --> D_chk{"实测是否出现运行期反例 x- ?"}
    D_chk -- "否 (成功)" --> O["统一外生收益结算 D_tau<br/>更新 2x2 信用账本与三重时间尺度"]
    D_chk -- "是 (失败)" --> NegIn["写入三层反例 N_t (旧高权限置 SUSPENDED)<br/>触发 M_causal 毯内三级介入诊断"]
    NegIn --> E
    C -- "否" --> Guard{"预算充足且存在<br/>认识论进展空间?"}
    Guard -- "否 (预算耗尽/灰区高风险)" --> Abstain["安全暂缓退出 (Abstain / 保留开放问题)"]
    Abstain --> O
    Guard -- "是" --> E["生成竞争解释与未决认识论义务 (G_inquiry)"]
    E --> F{"现有调查 Option / 对角虫洞<br/>能否降低决策遗憾?"}
    F -- "能" --> G["选择或经 w_D 迁移多步调查 Option"]
    F -- "不能 (K_Q 盲区)" --> H["触发 InventProbe / InventPredicate Option<br/>(反例后缀编译 / 非交换方图发现)"]
    G --> I["递归验证标定、ScaleMap 与迁移桥 B_w"]
    H --> I
    I --> J["执行主动实验并更新证据与回执 L_t"]
    J --> K{"证据指向修订哪类知识?"}
    K -- "前提 / 表征 / 新谓词" --> E
    K -- "规律 / 作用域 / 概念" --> L["横向扬弃 (收窄守卫 / 0-call 特例 / 概念上提)"]
    K -- "调查方法 / 迁移桥" --> M["修订调查 Option Q_t 与虫洞桥 B_w"]
    L --> N["2D 修改毯 B_verify 局部验证<br/>(统一接口投影截断 + 历史一致检查)"]
    M --> N
    N --> C
    O --> Next["沉淀至 H_{t+1}，进入下一任务流"]
```

1. **认识论准入层**：筛出满足有根证明、四级权限、预算及必要历史保留条件的合法候选集 $\mathcal{A}_{\mathrm{adm}}$（包含 0-call 复用、多步调查 Option、**`InventProbe/Predicate` 发明 Option**、横向扬弃与安全暂缓）；
2. **经济决策层（单位统一，消除 MDL 与 VoI 重复计分）**：
   $$a^\star = \arg\max_{a \in \mathcal{A}_{\mathrm{adm}}}\Bigl[\widehat{Q}_{\mathrm{external}}(b, a) + \beta_t\,\mathrm{Explore}(b, a) - \lambda_m\,\Delta L_{\mathrm{model}}(a)\Bigr],$$
   其中深度上限 $D_{\max}$ 仅作工程资源护栏，核心停止条件为“决策遗憾 $\rho(C)$ 已闭合 / 无新信息进展 / 剩余预算不足”。

### 5.2 三项开放取舍的 V2 定案

1. **纵向开放边界 → 选 A + 三通道独立版本控制**：全面开放 `Representation Version`（特征/谓词/内部距离）与 `Observation Protocol Version`（探针/实验协议）供 LLM 自由编程发明；一期冻结外部 `Evaluation Epoch` 硬锚点防改尺子（允许影子模式提出新评估假设）。
2. **RL 信用层形态 → 选 A（结构化非参数信用账本 + 上下文 Thompson/UCB 仲裁）**：天然兼容开放动态动作空间（昨天还不存在今天刚发明的新探针），且按结构特征共享先验；待积累充足高质量轨迹后再视需要蒸馏参数化价值模型 $\widehat{Q}_\psi(b, \omega)$。
3. **ATMS 反例树撤回属性 → 选 A（三层反例：永久见证 + 可修解释 + 可软撤回适用性 + `SUSPENDED` 暂挂态）**。

---

## 6. 独立裁决日志（Neon Triage Log：对 6.3 Astra Pro 评审的取舍）

遵循“**最终修改决定权在主控、坚持逻辑严密与建设性创造力、坚决防止过度保守或工程臃肿**”的原则，对 `6.3 Astra Pro` 评审意见裁决如下：

| 裁决 | 涉及建议 | 裁决理由 |
|---|---|---|
| **全盘采纳** | 1. 一图三投影 + 四契约任意深度复现 + 显式 `ClaimContract`；<br>2. 虫洞升级为带桥接命题 $B_w$ 的可证伪假设；<br>3. 修正配偶解释消除为贝叶斯重排 + 统一接口投影截断防权限泄漏；<br>4. 解除 Tier 1 死锁（把 `InventProbe/Predicate` 设为独立 Option）+ $\rho(C)$ 决策可辨识性；<br>5. 统一外生收益锚 $\pi_0$ 防刷分 + 多步 HRL Option 估值 + 等价类分组 Shapley + 三重时间尺度 + $I_{VH}$ 协同分解；<br>6. 反例区分后缀编译闭环 + 历史改变实验可达性 $\Pi_t(B)$ / $\kappa_t$ 总命题；<br>7. 三通道独立版本与三层反例（含 `SUSPENDED`）。 | 每一条都命中了 V1 真实存在的数学/逻辑缺陷，或者把整体理论高度与创造性拔高了一个量级，且与“走出可行正向之路”完全同向。 |
| **工程化简适配** | 1. 虫洞关系代数（$R_!, R^\forall$ 伽罗瓦伴随）：保留为论文理论统一语义，代码层落为清晰类型化的 `WormholeBridge` 三子类契约，不造抽象集合证明器；<br>2. 因果归因与反事实识别等级：采纳“故障证据 → 修复增益 $\Delta_{\mathrm{repair}}$ → 极小联合修复 $S^\star$”的三级实测诊断，但一期不建繁琐的 5 级形式因果识别标签库或重型显式 SCM 声明框架；<br>3. 冻结基线 $\pi_0$：在线每步直接以调查前缓存的最佳安全动作 $a^{\mathrm{pre}}$ 作为 0-LLM 参考基线，周期性在回合级做配对基线评估。 | 避免陷入过早形式化官僚体系，把工程复杂度集中在真正产生认识论突破的核心闭环上。 |
| **有意识暂缓 / 拒绝保守化** | 1. 暂不在一期强行同时满足评审 §7.2 全部 8 条防伪审计细则再允许动手——先挑出同时满足**四大核心结构条件**（开放程序/探针空间、真实 $K_Q$ 混叠与多步调查、历史-观测信息互补 $I(Y_t;\mathcal{H}_{t-1}, X_t)>0$、部分漂移可回归）的通用主战场，**先用真 LLM 跑通活的正向闭环**；<br>2. 强平铺全能基线与完整 $I_{VH}/\Delta\kappa/\Delta_D$ 确认矩阵放到 Phase 1 正向闭环跑通后的 Phase 2 严谨补齐。 | 坚守“Constructive-First, Audit-As-Guardrail”铁律：先证明它活起来并真正变强，再做严苛对照与消融，绝不重蹈先把自己审死的覆辙。 |

---

## 7. 下一阶段挑选主战场的四大硬结构锚点（准备进入主战场决策）

在下一步正式敲定主战场时，不限离散或连续世界，只需避开“封闭假设表 / 封闭探针表 / 明文 regime 标签”三类伪通用陷阱，并保证环境同时具备以下 **4 个核心结构**：
1. **开放可编程的假设与探针空间**：LLM 真正编写可执行规律、诊断脚本与新谓词，而非在预写表中做选择题；
2. **真实观测混叠 + 调查前提/迁移桥风险**：存在 $K_Q$ 盲区与互补多步探查需求，且实验室/局部探针到正式环境的迁移桥 $B_w$ 偶尔失效，使多层纵向递归成为刚需；
3. **历史与当前观测的真信息互补性**：存在历史积累解释当前测量、当前测量激活历史结构的强协同结构（$I(Y_t; \mathcal{H}_{t-1}, X_t) > I(Y_t; \mathcal{H}_{t-1}) + I(Y_t; X_t)$），使历史直接改写未来实验规划与 $\kappa_t$；
4. **部分稳定 + 非平稳漂移 + 旧工况回归 + 跨表面结构迁移**：让横向 0-call 极限特例、可撤回反例树、保守概念上提与对角虫洞模板都有真实的长期复利舞台。
