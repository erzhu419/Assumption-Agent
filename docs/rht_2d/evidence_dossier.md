# 二维黑格尔机设计方案的完整证据卷宗（Evidence & Provenance Dossier）

> **目的**：为 [`rht_2d_architecture_design.md`](./rht_2d_architecture_design.md) 提供完整、自洽、可追溯的原始构想、历史实证数据、代码组件出处、外部局限性批评映射以及 RL/因果信用分配理论依据，确保评审者无需翻阅私有本地上下文即可准确把握每一条设计决策的来龙去脉。
> **代码仓库**：`https://github.com/erzhu419/Assumption-Agent`（本方案所在分支：`feat/hegel-rht-2d`）

---

## A. 原始第一性原理构想证据（Founding Vision Evidence）

源自仓库 `Hegel Machine/markdown/initial thought/` 中的四份原始构想文档：

1. **`黑格尔机.md`（递归假设与防妄想原理）**：
   - 人类面对未知世界的核心能力是“自主提出假设 → 现实检验 → 失败后进一步提出子假设追问原因并递归论证”，而不是在固定候选空间里机械选公式；
   - **防止小样本过拟合/妄想的约束机制**：不能因为“红果子能吃”就妄断“红蘑菇也能吃”——**全部历史有效假设的总和（哲学史本身）构成对新假设的元约束**；同时引入中介特征/新概念（如植物科属/种子结构）才能从根本上消解矛盾，而不是堆叠脆弱的口头例外补丁。
2. **`黑格尔机和泛函分析.md`（观测核 $K_Q$、表征演化与 RQGM 对比）**：
   - **泛函半范数与观测核 $K_Q$**：任何一组有限观测量/测试算子 $Q$ 只能诱导半范数 $p_Q$，产生不可辨识核 $K_Q = \{h_1 - h_2 : p_Q(h_1 - h_2) = 0\}$；处于 $K_Q$ 中的竞争假设在当前观测下等价，**必须通过主动设计新观测量或新实验打破 $K_Q$**，否则任何分支选择都是虚假的；
   - **与 AI Scientist-v2 / RQGM 的本质区分**：AI Scientist-v2 缺乏概念操作化保证（如将 compositionality 随意映射为相邻 embedding 距离）；RQGM 演化的是评价标准（utility evolution），而黑格尔机要求演化**本体/表征/关系/度量**；但 RQGM 的 **Epoch + 固定 ground-truth anchor + selective erasure** 正好是防止“改度量自嗨”的关键护栏。
3. **`Hegel_assumption.md`（保守泛化门控 Conservative Generalization Gate）**：
   - 新理论替代旧理论必须经受四项实证门槛：旧成功保持（`old_success_preservation`）、极限特例退化一致（`limiting_case_reduction`）、泛化增益（`generality_gain`）、新预测成功（`new_prediction_success`）。
4. **`广义对位关系.md`（从“相似度”走向带类型结构态射）**：
   - 传统 RAG / 检索仅度量语义相似 $x \approx y$，而跨领域深层迁移依赖**非相似型结构关系**（对称、单调、守恒、互补、正交、因果先后、负反馈跨度如勒夏特列—楞次定律）；
   - **范畴论定位**：范畴论提供“关系的类型 + 关系的组合 + 交换图约束”，一旦路径图不交换，假设即被反驳。这直接支撑了本方案中 2D 图的“非交换方图即异常”以及虫洞从仿射升级为一般带类型结构态射。

---

## B. 历史论文与各分支代码实证证据（Empirical & Code Evidence）

### B1. 早期在线递归研究原型：`manuscript.md` & `research_graph.py`
- **代码位置**：`Hegel Machine/src/hegel_machine/cognition/research_graph.py`，论文：`Hegel Machine/paper/manuscript.md`。
- **关键机制与实证**：
  - 实现了 `ResearchGraph`（父问题 → 子前提研究 → 证据回传修订待执行父实验）：Figure 2 演示了子层传感器标定证据返回后，把父层待执行探针从混叠点 `(-0.6, -1)` 改写为可区分点 `(-1, -0.6)`；
  - **方法书/研究过程复用（§5.2）**：保留已学研究步骤在保持 `30/30` 精度不变的前提下，将后继观测从 `5,088` 降至 `4,028`、计费计算量下降 `42,514` 单位；
  - **证伪后保留（§5.3）**：条件保留 vs. 全局删除在 90 个后继任务上达到 `90/90` vs. `69/90`，总观测降 `20.00%`、总计算降 `26.59%`；
- **暴露出的结构性短板（直接促成 2D 升级）**：
  - `research_graph._invalidate()` 一旦底层变更会**无差别清空全部下游依赖节点**（缺乏 2D 马尔科夫毯与 ATMS 替代支撑截断）；
  - 在简单四原语饱和环境下，完整 Hegel Agent（`26/30`）并未优于普通 Code/ReAct（`29/30`），说明**只有在存在真实观测盲区、非平稳漂移与跨分支结构复用的开放任务里，递归组织才具备不可替代价值**。

### B2. 主线论文 U4（`arXiv:2612.13350`，branch/worktree `hegel-u4-perf-t2400`，commit `b65fbfdc6`）
- **关键实证（474 次真实 LLM 在线流运行）**：
  - 完整活理论图 $\mathcal{H}_t$ 在 2×2 消融中比 `Local + Policy` 提升 **`+24.16 pp`**；
  - 相比等能力 `Flat Archive`，前沿模型调用量降低 **`43%–45%`**，复合干扰域 Family B 退化降低 **`4.3×`**；
  - 动态修改毯在 144 条插桩流、2,459 次非平凡修订与 311 次全账本对账中实现 **`0` 次毯审计失配**，平均仅需重验 `23.6%–27.6%` 历史义务；
  - 形式化了**非传递多跳虫洞复合误差界**（Eq. 280：$\varepsilon_{\mathrm{total}} = \sum_j (\prod_{m>j} L_m)\varepsilon_j$）与**纯似然 Schur 可辨识筛**（Prop. 1，阻止父先验精度渗漏造成幻影可辨识）。
- **暴露出的短板（直接促成 2D 升级）**：
  - **仅有横向轴，完全缺失纵向递归子假设/主动观测循环**；
  - 依赖 1–3D 连续方程与 Jacobian/仿射虫洞，且乐观作用域导致真实物理外推区出现灾难性误差（$R^2 = -150 / -1625$）；
  - 元策略 $\pi_t$（线性 ROI 头，仅靠 6 代稀疏汇总统计更新）在 2×2 消融中增益不显著——直接证明必须引入**结构化反事实信用分配**而非粗糙的标量轨迹汇总。

### B3. 通用可执行 DAG 与虫洞森林：`paper/hegel_2026` & `wormhole_forest.py`（commits `de4a7f672`, `861897542`）
- **已有可直接复用的成熟工程模块**：
  - **四契约分离**：`TaskView`、`ObservationMap`、`ScaleMap`（含 `closure_scope`、`verified_discarded_in_scope`）、`ClaimContract`，以及内置 5 类竞争病因（`execution_error`、`observation_map_mismatch`、`protocol_or_scope_mismatch`、`abstraction_closure_loss`、`claim_refuted_or_unprofitable`）——天然构成 2D 纵向层次与纵/横路由表；
  - **灰区守卫与四级权限门**：显式区分 `max_supported` 与 `min_refuted` 之间的 `UNKNOWN_GRAY_ZONE`，配合 4 级权限（`retrieve_candidate` → `bounded_trial` → `local_solver_guidance` → `validated_pruning`）；
  - **Bayes-ball `d-sepset` 截断 + ATMS `Nogood`**：在 125 个 $K=80$ 森林上实现 `0.0%` 毯外漂移；
  - **Track B 任意 Python DAG 契约**：不可篡改回执账本 $\mathcal{L}$、精确 $\le 4$ 子句 MRV 三值 Kleene 守卫预检（Prop. 1）、四向验证双向撤回凭证 $\mathcal{W}=(\rho_{\mathrm{prior}}, \rho_{\mathrm{pres}}, \rho_{\mathrm{fail}}, \rho_{\mathrm{new}})$（Prop. 2）。

### B4. 12 月 12–14 日 Codex 对话与分支实证
1. **`feat/hegel-cepr-drift`（R7–R126 及 Round 9–14 `e6adce613`）**：
   - **正向机制验证（R8–R39，`cepr_drift/inquiry.py`）**：首次把 3 层递归（对象规律 → 区分实验 → 标定/迁移前提）与哲学树接通，反例自动重开子研究改写父决策；R37–R39 加入主动新测量后，**预测准确率由 `61.54%` 跃升至 `88.46%`，零错发布率由 `23.08%` 跃升至 `77.88%`**；
   - **安全门控与软撤回验证（Round 9–14 `active_revocation_v1`）**：双层支持域门控与可撤销软约束在受控协议上通过 `G0–G3`（`+33.3 pp` 撤回恢复，0 次不安全放行）；
   - **关键反面教训（`G4/G5 FAIL` 与过度保守陷阱）**：当 Codex 把系统不断收缩到写死 7/19 条布尔规则的 `$0` 离线 3-消费者固定包选择问题后，扁平查表/索引轻松打平甚至胜出。这证明了两件事：① **假设与探针语言不能写死成有限离散表**，必须由 LLM 在开放空间生成可执行假设/探针；② **审计应做护栏而非先把任务阉割成静态查表**。
2. **`feat/b2-lean-ha-hegel`（R1–R69，commit `156ba2792`）**：
   - 实现了**双向树（正向证明树 + 反向已证反例树）**：`5/5` 错误命题被 Lean 形式化证伪；从 265 行失败傅里叶证明中逆向拆解反例并泛化出一条新 Lean 定理 $\int_{\mathbb{R}} \frac{1-\cos(bx)}{x^2}dx = \pi|b|$；修复引理抽取器后提取 `139` 条已验定理，并在 10 题 6.3 Astra Ultra 试点中暴露 3 题为假命题（反向反例回放可直接省去 `14` 次无效调用）。
   - 该实证直接支撑了本方案把**反向反例树 + ATMS `Nogood`** 提升为 2D 架构的一等核心支柱。

---

## C. 外部“狭隘化”批评证据映射（针对 `aimode` 批评 `zOvk5x6kSiywLO9np`）

外部核心质疑可归纳为 6 条，本 2D 架构逐一给出结构级而非补丁级的根治设计：

1. **1–3D 方程/Jacobian/仿射虫洞过于狭隘** → 升级为通用带类型三态虫洞 + 非参数 $K_Q$ 门控 + 通用离散/连续接口契约不变截断（完全脱离 Jacobian 与方程形式）。
2. **乐观作用域导致灾难性外推** → 双层支持域 $(g_v, \mathcal{S}_v)$ + 显式灰区 `UNKNOWN_GRAY_ZONE` + 4 级权限门降级探测。
3. **100% 硬保留把坏假设钉死** → 可撤销软约束 + 四向回执撤回凭证 + 2D 马尔科夫毯局部撤回隔离。
4. **3–4 点稀疏对抗流反应慢** → 支持域内冲突即时触发局部 2D 毯与稀疏介入归因。
5. **预算不公平 / 原语捆绑 / $\pi_t$ 无效** → 统一回执成本计费 + 2×2 反事实结构化信用账本替代稀疏黑盒线性 $\pi_t$。
6. **被动接数据、不会自主立假设与选观测量** → 纵向递归子假设引擎 + $K_Q$ 盲区优先触发主动探针合成 + 纵向 `ScaleMap` 特征/谓词发明。

---

## D. RL 与因果信用分配理论支撑证据

本方案 §3 的 2×2 信用分配引擎综合了以下 5 条成熟理论主线，并针对“认识论树”的特殊语义做了关键修正：

1. **POMDP 观测信用分配与信息价值下界（O-CAP / VoI-floored TD）**：解决纵向探针“零即时外在奖励、只花成本”的信用衰减难题——用事后决策翻转 $\Delta\mathrm{VoI}^{\mathrm{hindsight}}$ 直接给改变父决策的探针定值。
2. **层次化 RL 宏动作（HRL Options）与事后信用分配（HCA）**：把成功的纵向调查子图沉淀为对角虫洞模板 $w_{\mathrm{D}}$（Option），并利用事后证据区分“实力（因果改变）”与“运气（冗余巧合）”。
3. **合作博弈反事实 Shapley 值与差分奖励（Difference Rewards）**：在规模极小（$|\mathcal{J}_H| \le 6$）的活跃纵向合取链上零 LLM 重放计算精确 Shapley；在横向非平稳流上用跨期摊销差分奖励把 0-call 复用和 `Nogood` 剪枝的延迟红利准确分配给历史祖先。
4. **Halpern-Pearl 实际因果 + Pearl 对撞机解释消除（Explaining-Away Spouses）**：将传统马尔科夫毯扩展出共父配偶集，使运行期失败归因从“全局负梯度涂抹”变成“毯内成本加权最小介入真因定位 + 解释消除保护无辜分支”。
5. **反符号反转律（Anti-Inversion Law）+ 反例事后经验回放（Epistemic HER）**：明确区分“主动证伪立功（子探针拿正避损奖）”与“运行期失误（真因扣分）”，并将失败候选的反例转化为负见证与事后作用域重标资产。

---

## E. 设计决策可追溯矩阵（Evidence → Architecture Traceability）

| 2D 蓝图核心机制 | 直接对应的证据条目 | 解决的核心矛盾 |
|---|---|---|
| 三态虫洞（横/纵/对角）+ 纵向非传递误差 | A4, B2 (Eq. 280), B3 (`wormhole_forest.py`), B1 (§5.2) | 打通跨抽象层证据传递与调查策略复用，防底层噪点误杀父假设 |
| 2D 马尔科夫毯 + 共父配偶解释消除 + 三大通用截断 | B1 (`_invalidate` 缺陷), B2 (毯 0 失配), B3 (`d-sepset` + ATMS), D4 | 脱离连续 Lipschitz 依赖，解决“传感器错却把规律分裂”的纵横误归因 |
| $K_Q$ 盲区门控优先于横向分裂 | A2 ($p_Q, K_Q$), B2 (Schur Prop. 1), B4 (R39 `+27 pp`) | 消除在观测混叠时盲目建假分支的问题 |
| 反向反例树 + 可撤回 ATMS `Nogood` | A1 (防妄想), B3 (4-way receipt), B4 (`b2-lean`, `cepr_drift` G3) | 兼顾历史反例硬约束与非平稳漂移下的安全可撤回 |
| 双账本分离 + 2×2 信用分配（含符号反转保护律） | B2 ($\pi_t$ 无效), D1–D5 | 让系统既守住确定性认识论真值，又能小样本高效学会“问好问题、用好结构” |
| 纵向 `ScaleMap` 发明 + Epoch/外部锚点锁 | A1 (红果子/红蘑菇), A2 (RQGM 启发), B3 (`ScaleMap`) | 支持真正的概念/特征自演化，同时杜绝修改评价标准自嗨 |
