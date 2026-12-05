# 最终硬裁决：选 A，但只给一次封顶的诊断与确认机会；当前不放行 Phase 3

**Option 2 应判为 Conditional Fix / needs_targeted_fix。**

我的建议是：**做最后一次公平的 Huber × Top-3 消融，明确分离估计器、候选重拟合和双向机制的贡献；若仍不能通过事先写定的继续投资条件，就停止原 Paper 2 的核心主张并归档。**

现在直接选 B、围绕几个正向切片重写成成功故事，证据不足；现在直接选 C、认定整个方向已被数学不可能性彻底否定，也超过了现有证据。最后一次测试有价值，是因为源码中确实存在可直接干预的估计与候选输出瓶颈，而不是因为 v2_B 已经证明了双向优势。

我核对了两个指定 commit、冻结源码、封存 A/B 裁决 JSON 与 manifests；两份附件报告的 SHA-256 与封存记录一致。**本轮没有重新执行 103 项测试或 15,120 次实验。** 封存目录提供的是报告、裁决和原始结果的哈希，未包含可直接复算所有逐 cell 法医结论的 results.jsonl。因此，下面会区分“源码与封存结果已支持的事实”和“仍待干预验证的归因”。[冻结代码提交](https://github.com/erzhu419/Assumption-Agent/commit/1d0ea9737074c2adc3b47be862ba366e9be00c16)；[封存结果提交](https://github.com/erzhu419/Assumption-Agent/commit/c14e6f480d41ff3f3fae5094b3decc1cb4ed0ecd)。

我也先纠正自己的上一轮解读：**LH+LL 是 LOW_q_fid，HL+LL 才是 LOW_q_sel。我此前建立在这两个轴混淆之上的相区解释，应当撤回。**

---

## 一、问题 1：止血是否通过，是否值得最后补跑？

### 1.1 工程止血有实质进展；科学主张尚未通过

这轮不能整体称为失败，也不能整体称为翻盘。不同目标的裁决如下。

| 目标 | 本轮裁决 |
| --- | --- |
| 修复账本、验证选优泄漏、误记辩证修正等工程缺陷 | 所提供审计及本次源码复核支持显著进展；本轮未发现新的已证实 P0 |
| 降低错误签发全局认证 | **有明确经验改善** |
| 消除小预算下 F 的负收益 | **未完成** |
| 证明 F 优于最佳单向方法 | **未完成** |
| 证明五个可靠胜出相区 | **未完成；当前五个 YES 未经过相区间多重校正** |
| 证明轨迹模块具有独立收益 | **未完成；现有消融结果相当不利** |
| 证明 16% 是不可突破的 minimax 天花板 | **没有证明** |
| 进入完整 Phase 3、宣布论文结果成立 | **不支持** |

完整 v2_A 的四个 KG 仍全部为 KILL。v2_B 的总裁决则明确是 **INCOMPLETE_SMOKE**，KG3、KG4 没有覆盖。不能把 B 的 STANDARD 结果当作对 A 完整矩阵的整体翻案。[A 裁决](https://github.com/erzhu419/Assumption-Agent/blob/c14e6f480d41ff3f3fae5094b3decc1cb4ed0ecd/CAD_RSI/outputs/v2_option2_hemostasis_1d0ea9737/v2_A_N48_b025/kill_gate_verdict.json)；[B 裁决](https://github.com/erzhu419/Assumption-Agent/blob/c14e6f480d41ff3f3fae5094b3decc1cb4ed0ecd/CAD_RSI/outputs/v2_option2_hemostasis_1d0ea9737/v2_B_N72_b025/kill_gate_verdict.json)。

### 1.2 v2_B 的“第一名”需要准确限定

封存 B 的精确结果是：

| 指标 | F | A |
| --- | --- | --- |
| Discovery | 185/360 = **51.39%** | 193/360 = **53.61%** |
| Retention | **73.06%** | 57.50% |
| 平均逐次 Discovery/Cost | **0.0046217** | 0.0043620 |
| 平均实验成本 | **113.37** | 124.35 |
| 平均 candidate eval 次数 | **65.15** | 27.73 |

F 的总体 D/C 相对提升为 **5.95%**，差值的 95% CI 为：

$$
[-0.000214,\;0.000752],
$$

KG1 的 Holm 校正 $p=0.8321$。因此准确说法是：

> **F 与 F-minus 在 D/C 点估计上并列第一；总体发现率略低于 A，实验成本较低，尚未确认总体优势。**

成本下降有实际价值，但必须按它真正衡量的东西解释。源码中的 D/C 是：

$$
\frac{1}{n}\sum_i\frac{D_i}{C_i},
$$

其中 $C_i$ 是实验成本；它没有把全部计算开销纳入分母，也不等于两列总体均值相除。F 的 eval 次数约为 A 的 **2.35 倍**，所以“实验查询更省”与“总计算效率更高”需要分开报告。[指标定义与 B 封存统计](https://github.com/erzhu419/Assumption-Agent/blob/c14e6f480d41ff3f3fae5094b3decc1cb4ed0ecd/CAD_RSI/outputs/v2_option2_hemostasis_1d0ea9737/v2_B_N72_b025/kill_gate_verdict.json)。

三个主要正向切片也都尚未越过零：

| B 的切片 | D/C 相对提升 | 报告中的 nested 95% CI，绝对差 |
| --- | --- | --- |
| HIGH_q_fid | +11.1% | [−0.00033, +0.00166] |
| LOW_q_id | +18.2% | [−0.00010, +0.00148] |
| LOW_q_sel | +15.3% | [−0.00019, +0.00128] |

而 HIGH_q_fid 的 Discovery .861 vs .856，在 180 个 cells 上实际约为 **155 次对 154 次，仅多一次发现**。这是值得追查的成本与查询分配信号，证据强度还不足以称为“全面消除负收益”。[B 报告](https://github.com/erzhu419/Assumption-Agent/blob/c14e6f480d41ff3f3fae5094b3decc1cb4ed0ecd/CAD_RSI/outputs/v2_option2_hemostasis_1d0ea9737/v2_B_N72_b025/kill_gate_report.md)。

### 1.3 一个确定的 P1：五个 YES 没有经过 40 相区多重校正

冻结 metrics_and_gates.py 对每个相区直接使用：

Python

`st["p_value"] < alpha_holm`

变量名称虽然含有 holm，**这里实际上没有执行相区间 Holm 校正**。真正的 Holm 校正作用于四个大 KG。REGIME_CONDITIONAL 可以由未校正的局部 YES 触发。[冻结统计实现](https://github.com/erzhu419/Assumption-Agent/blob/1d0ea9737074c2adc3b47be862ba366e9be00c16/CAD_RSI/src/cad_rsi/metrics_and_gates.py)。

五个 YES 的最小原始 $p$ 为 $0.0078125$。按 40 个相区进行 Holm：

$$
p_{\min,\mathrm{adjusted}}=40\times0.0078125=0.3125.
$$

**没有一个通过。** 即使只把 24 个预定互补相区作为检验家族，最小校正值也是 $0.1875$。而五个 YES 中，只有两个属于报告指定的互补相区。

因此，我接受“五个探索性局部信号”，不接受“五个已确认的胜出相区”。这不会抹掉观察到的效应，但会改变它是否足以支撑科学转向的裁决。

### 1.4 更重要的纠正：KG2 的 70% 门槛被混淆了

**冻结代码没有 RejRecall >= 70% 这一 KG2 条件。**

实际实现要求：

- 拒绝召回相对静态约束 C 显著提高；
- recovery 相对 C 的均值提升至少 0.10；
- **每一种坏先验**的 retention 至少 0.70、recovery 至少 0.50。

也就是说，**70% 是 retention 下限。** 仓库 charter 的 KG2 文字也没有写“拒绝召回必须达到 70%”。如果前轮另设过这个召回目标，应把它作为额外研究目标列出，不能用它解释当前机器裁决。[冻结 KG2 实现](https://github.com/erzhu419/Assumption-Agent/blob/1d0ea9737074c2adc3b47be862ba366e9be00c16/CAD_RSI/src/cad_rsi/metrics_and_gates.py)；[研究 charter](https://github.com/erzhu419/Assumption-Agent/blob/c14e6f480d41ff3f3fae5094b3decc1cb4ed0ecd/CAD_RSI/00_research_charter_and_kill_gate.md)。

B 真正卡住的地方是：

| 坏先验类别 | Retention | Recovery | 已实现门槛 |
| --- | --- | --- | --- |
| correct_out_of_scope | 70.83% | 52.78% | 通过 |
| outdated | 70.83% | 54.17% | 通过 |
| wrong_plausible | **68.06%** | **38.89%** | **失败** |

另外两项已经通过：拒绝召回相对 C 的提升显著，Holm $p\approx0.002$；recovery 相对 C 提升约 0.454。[B 的 KG2 详细裁决](https://github.com/erzhu419/Assumption-Agent/blob/c14e6f480d41ff3f3fae5094b3decc1cb4ed0ecd/CAD_RSI/outputs/v2_option2_hemostasis_1d0ea9737/v2_B_N72_b025/kill_gate_verdict.json)。

这实际上增加了最后一次 Huber／Top-3 检查的价值：**它们可能改善当前 KG2 真正失败的恢复与输出指标。** 但即使因此过了 KG2，也不能把约 16% 的拒绝召回包装成高功效的动态修正。

### 1.5 认证修复应保留，但必须带上覆盖率和正式保证的边界

这里有真实进步。我不会因为主方法尚未成功而否认它。

不过，源码的两个量是：

$$
FAR_{\mathrm{global}}=\Pr(\mathrm{Cert}\cap\mathrm{Wrong}),
$$

$$
\mathrm{CertPrecision}
=1-\Pr(\mathrm{Wrong}\mid\mathrm{Cert}).
$$

它们分母不同。B 中：

| 方法 | 认证次数 | 错误认证 | 正确认证 | 认证覆盖率 |
| --- | --- | --- | --- | --- |
| F | 138/360 | 2 | 136 | 38.33% |
| A | 136/360 | 2 | 134 | 37.78% |

所以 F 的 FAR_global≈0.56% 是 $2/360$，认证条件下错误率则是 $2/138≈1.45\%$。F 比 A 多了两次正确认证。这支持**共同认证基础设施有效**，还不支持 F 独有的认证优势。[B 认证统计与指标定义](https://github.com/erzhu419/Assumption-Agent/blob/c14e6f480d41ff3f3fae5094b3decc1cb4ed0ecd/CAD_RSI/outputs/v2_option2_hemostasis_1d0ea9737/v2_B_N72_b025/kill_gate_verdict.json)。

还有一个需要明确写入论文的边界：_certify_frozen_finalists 中的 val_global_ucb 是对归一化平方残差去掉最大值后，计算：

$$
\text{均值}+1\times\text{标准误}.
$$

**这本身不是已证明的 95% 上置信界。** 留出验证不再参与选优，解决了一个重要问题；它没有自动使后续阈值成为分布无关的概率认证。三个 FAR 又分别使用不同的真值域和阈值，其数值递减也不能单独充当认证定理。[冻结认证实现](https://github.com/erzhu419/Assumption-Agent/blob/1d0ea9737074c2adc3b47be862ba366e9be00c16/CAD_RSI/src/cad_rsi/baselines.py)。

### 1.6 原 Paper 2 最不利的机制证据仍然存在

B 中 F 与 F-minus 的 Discovery、Retention、D/C、认证、recovery、拒绝召回等主要指标相同。A 的 KG4 中，F 对 F-minus 的辩证适应差也是：

$$
0.0000\;[0.0000,0.0000].
$$

**目前应当停止把 Layer 2 轨迹模块作为已得到实证支持的核心贡献。** Huber 或 Top-3 救回候选输出，并不会自动救回这项主张。[A 的机制消融](https://github.com/erzhu419/Assumption-Agent/blob/c14e6f480d41ff3f3fae5094b3decc1cb4ed0ecd/CAD_RSI/outputs/v2_option2_hemostasis_1d0ea9737/v2_A_N48_b025/kill_gate_verdict.json)。

---

## 二、问题 2：L2 是否使全部 LH/LL 比较无效？最后测试应怎样做？

### 2.1 我的判断：需要鲁棒敏感性实验，但“全部无效”和“全部已被 OLS 彩票解释”都过头了

源码确认了核心事实：普通线性拟合使用带参数边界和微小 ridge 的 L2 最小二乘；非线性拟合使用默认 L2 的 least_squares。同时，候选评分已经使用 Huber 损失。因此，**L2 拟合、Huber 选优之间的组合是否造成瓶颈，值得直接干预。**[冻结拟合器](https://github.com/erzhu419/Assumption-Agent/blob/1d0ea9737074c2adc3b47be862ba366e9be00c16/CAD_RSI/src/cad_rsi/worlds.py)。

但这不等于旧实验全部作废。旧结果仍然说明：**在那个具体估计器、预算和选择协议下，各算法表现如何。** 失去支撑的是把这些结果直接归因于“构造–可容许性对偶具有稳健优势”。

你们目前的自我证伪叙事，有三处需要收紧。

#### 第一，污染概率不等于拟合崩溃概率

$$
0.88^8\approx35.96\%,\qquad
1-0.88^{40}\approx99.40\%.
$$

这两个计算正确，但分别表示“八点没有污染”和“四十点至少有一次污染”。

**它们没有证明四十点有 99.4% 概率使发现失败。**

实际生成器以 12% 概率加入的是：

$$
S\,U\,\max(|y_{\mathrm{true}}|,1),
\quad S=\pm1,\quad U\sim\mathrm{Uniform}(2.5,4.5),
$$

而非每次固定正向 $4.5|y|$。对称扰动可能部分抵消；有限方差下，更多样本也可能降低估计方差。仅凭“撞到过离群点”的概率，不能推出“样本越多，L2 必然越差”。[冻结测量模型](https://github.com/erzhu419/Assumption-Agent/blob/1d0ea9737074c2adc3b47be862ba366e9be00c16/CAD_RSI/src/cad_rsi/data_matrix.py)。

#### 第二，0.094 → 12.494 必须确认是哪一种 MSE

当前序列化输出的是 selected_hypothesis.train_mse。**如果举例使用的是这个字段，那么比较的是两个不同训练集上的残差，不能直接证明泛化误差暴涨。**

即使参数完全固定为正确值，往训练集加入大离群点，也会显著抬高训练 MSE。真正需要比较的是：相同 evaluator 干净 holdout 上的 NMSE、各 scope 预测偏差，以及参数变化。

还有一个应回查的小问题：冻结代码在 N48、N72 下均保留六个验证点；在耗尽观测预算的通常路径上，all_train_obs 应分别是 **42、66 点**。handoff 的“40 点”需要对应到实际 fit-input 记录，而不能直接作为冻结实现事实。[数据切分与结果序列化](https://github.com/erzhu419/Assumption-Agent/blob/1d0ea9737074c2adc3b47be862ba366e9be00c16/CAD_RSI/src/cad_rsi/baselines.py)。

#### 第三，相同 mech_id 还没有排除结构变化

这是本次源码核查中一个具体的 P1。

_fit_scope_wise_piecewise 可以在所有 scope 使用同一公式，却为每个 scope 拟合不同参数。此时 mech_id 仍可相同。

Option B 却在发现 scope_mechanisms 只有一个不同 mechanism ID 时，转去调用 _fit_global_hypothesis，让所有 scope 使用**同一组参数**。

因此可能发生：

$$
\text{各域同公式、不同参数}
\;\longrightarrow\;
\text{各域同公式、共同参数}.
$$

**这会在 mechanism ID 完全相同的情况下改变假设类。** 源码支持这个语义判断，但目前没有足够逐 cell 参数记录，不能说它已经解释了那个失败例子或全部 35% 缺口。[分域拟合与 Option B 重拟合路径](https://github.com/erzhu419/Assumption-Agent/blob/1d0ea9737074c2adc3b47be862ba366e9be00c16/CAD_RSI/src/cad_rsi/baselines.py)。

因此，目前最严谨的自我证伪表述应是：

> **v1 的 LOW_q_fid 优势对拟合样本、参数共享结构和重拟合协议高度敏感，不能继续作为双向机制稳健优势的证据。小样本避开污染是可信解释之一，其贡献尚未被单独量化。**

### 2.2 公平 Huber 升级可能提高绝对表现，但 F 的相对优势可能缩小

我预期鲁棒拟合有机会降低 LH/LL 中极端残差对参数估计的影响。这个预期有明确方法依据；SciPy 也将 Huber 等鲁棒损失用于减弱离群残差影响，并强调尺度参数 f_scale 的重要性。[SciPy v1.18.0 Manual](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.least_squares.html?utm_source=chatgpt.com)

但我不会承诺发现率一定提高，更不会承诺 F 获益最多：

- A、D 等方法同样会受益；
- Huber 不会自动去掉 0.20 的系统测量偏差；
- 机制失配、错误的跨 scope 参数共享、覆盖不足仍然存在；
- 干净条件下可能有估计效率损失；
- 小样本保留候选的偶然优势消失后，F 相对基线可能更弱。

**这正是为什么值得做这个实验：它有能力同时救活和进一步否定当前解释。**

### 2.3 Top-3 值得试，但 Ret−Disc 不是 Top-3 的可兑现收益

Retention 的实现是在整个历史 candidate pool 中，用 evaluator 真值寻找任意一个好预测器。它衡量的是“池里曾经存在好模型”，不等于“训练侧能够识别并输出这个模型”。[Retention 定义](https://github.com/erzhu419/Assumption-Agent/blob/1d0ea9737074c2adc3b47be862ba366e9be00c16/CAD_RSI/src/cad_rsi/metrics_and_gates.py)。

要把 World B 的缺口归因于 Top-1，至少需要分解三步：

1. **排序：**好候选是否真的位于学习器可见分数的 Top-3？
2. **重拟合：**该候选进入 Top-3 后，重拟合是否仍然保持好预测？
3. **最终选择：**重拟合后的好候选是否被最终选择器选中？

如果卡在第二步，增加 K 不能解决拟合失真；如果卡在第三步，问题仍然是选择规则。**“保留了 98.3%，所以 Top-3 能救回 35 个百分点”目前没有成立。**

### 2.4 我建议的最后实验：一个 2×2，而非只跑联合补丁

| 普通候选拟合 | Option B Top-1 | Option B Top-3 |
| --- | --- | --- |
| 冻结 L2 | 对照 | 单独检查候选截断 |
| 固定 Huber | 单独检查估计器 | 联合修复 |

这次实验应满足以下条件。

**第一，先做固定数据的归因检查。** 对同一训练输入、同一作用域及参数共享结构比较 L2／Huber，在同一 evaluator holdout 上评分。离群点标签只供 evaluator 做事后诊断，不能进入学习器。

**第二，公平升级全部七组的普通拟合路径。** 线性和非线性路径都覆盖；统一参数边界、非 oracle 尺度规则、优化停止规则及计费。Top-3 按训练侧分数选择，结构去重要包含 scope 映射及参数共享方式，不能仅按 mech_id 去重。

**第三，保留已审计的 null_ramp 专用优化。** 普通预测拟合可以换 Huber；复合零假设证据所需的最不利参数最小化不能顺手替换。否则可能把证据放大，破坏 e-process 的有效性。主分支保留约束的 admissibility 检查也应继续满足。

**第四，先比较两个预算档的同一 STANDARD 矩阵。** A 的四 gate 汇总不能直接与 B 的 STANDARD 汇总比较；N48 的 eval cap100 与 N72 的120也应明确列为不同预算配置。b0_obs=8/14 是瓶颈线索，还不是被单独操纵后确认的因果阈值。

**第五，增加一个最小覆盖对照。** 给 data-only 方法相同的 B0 资源比例、均衡探索及同等最终重拟合机会，用它回答：F 的收益是否只是一般的覆盖与候选组合收益。否则，即使最后 F 赢了原始 A，也仍无法把优势归于双向约束机制。

**第六，控制工作量。** 旧三个 seeds 只能作为开发诊断。若只改 F 家族的 Top-K，且共用逻辑未变，两个 N 档的 STANDARD 2×2 可以复用不变的 A–E 结果及已有 L2／Top-1，对应约 **7,920 次新增开发运行**，另计覆盖对照。若修正了参数共享语义，共同对照必须一起重建，不能继续复用已不等价的旧结果。

**第七，只留一次独立确认机会。** 开跑前固定最终实现、主终点、fresh seeds 数量和运行上限；结果不明确时，按未通过继续投资条件处理，不追加 seeds 直到显著。

### 2.5 继续投资与止损条件

我建议把最后确认的主终点固定为 **N72、b0=25%、STANDARD 全矩阵中，F 对最佳公平单向基线的 D/C 优势**，使用 nested-best 或针对全部单向基线的 IU 比较。

继续投资至少需要：

- 主效应达到事先保留的实际收益要求，例如原 KG1 的 **+10%**，且预定 CI 下界大于零；
- N48 和高／低 fidelity 的 Discovery 满足事先写定的非劣效条件；**CI 跨零不能当作“负收益已经消除”**；
- 已实现 KG2 的各类坏先验 retention／recovery 下限通过；
- 对公平覆盖对照仍有剩余收益；
- 改善没有通过认证风险、有效 scope 错修或额外未计账资源换取。

这里把总体作为唯一确认主终点，是我建议的继续投资规则；它应明确预注册，不能冒充原 charter 唯一允许的相区裁决方式。

最后结果应这样处理：

| 最后测试结果 | 决策 |
| --- | --- |
| Huber 使各臂一起改善，F 没有剩余优势 | 共享估计器修复成功；停止用它挽救双向性主张 |
| Top-3 提高 Discovery，但公平覆盖对照也达到相同水平 | 候选输出机制改善；原双向贡献未成立 |
| 仍只有局部正点估计、CI 跨零或小预算明显负收益 | **停止原 Paper 2 的继续补丁循环，归档** |
| 独立确认通过，且有机制特异的剩余收益 | 允许针对已确认机制开展下一阶段；KG3／KG4 及轨迹贡献仍须另行证明 |

---

## 三、问题 3：16% 是否是数学天花板？怎样检验参数一致性而保留有效 scope？

### 3.1 16% 目前只能叫“实测平台”

拒绝召回由多个环节共同决定：

- 是否查询了有辨识力的位置；
- 每个 prior–scope 是否积累了足够完整批次；
- e-process 是否越过阈值；
- Stage 2 是否授权 release；
- 最终状态是否被计入拒绝。

所以 N48 与 N72 的拒绝率接近，不能单独证明统计不可辨识。应该先用已有日志分解漏拒发生在哪一层。

还有一个术语必须改：当前校准使用的是 **Gaussian inliers、偏差位于 $[0,0.30]$、条件标准差上界 0.30、条件污染概率上界 0.18**。只有污染部分允许任意分布。

**它不是对“所有仅满足标准差上界的噪声分布”都有效的分布无关检验。** 若改成只限制全程污染比例、允许污染任意集中在某些时刻，也不能自动继承当前条件期望校准。[冻结 tracker 的假设与校准](https://github.com/erzhu419/Assumption-Agent/blob/1d0ea9737074c2adc3b47be862ba366e9be00c16/CAD_RSI/src/cad_rsi/solver_bilevel.py)。

### 3.2 真正的不可辨识性存在，但它不能推出“恰好 16%”

一个直接反例：

- 零假设预测 $f_\theta(x)$，允许测量 bias $\delta$；
- 备择真实规律是 $f_\theta(x)+\delta$，测量 bias 为零；
- $\delta\in[0,0.30]$。

这两种解释可以产生完全相同的观测分布。对该观测分布，任何合法 size-$\alpha$ 检验都无法获得超过 $\alpha$ 的区分功效。

标准 Huber 污染模型也存在类似边界：若两个干净分布足够接近，其污染邻域可以重合；特别地，阈值涉及

$$
\operatorname{TV}(P_0,P_1)\leq
\frac{\epsilon}{1-\epsilon}.
$$

在 $\epsilon=0.18$ 时，右侧约为 0.2195。这说明某些备择可以被污染完全掩盖，相关不可辨识构造有成熟理论依据。[cseweb.ucsd.edu](https://cseweb.ucsd.edu/~dakane/robustOptError.pdf?utm_source=chatgpt.com)

但要把整个 benchmark 的召回上限定为 16%，还必须证明：哪些备择在允许的主动查询下不可区分、它们占多少权重、其余备择在给定预算下的最优功效是多少。**当前实验没有完成这项 minimax 下界证明。**

### 3.3 有一个更直接的合法改进：先在同一 scope 内保留共同参数

你们指出“每批自由拟合会吸收偏差”，这个机制判断有道理。但首先可以检查**同一 scope 跨批次的参数一致性**，暂时不引入跨 scope 的额外物理假设。

当前每批重新最小化，相当于给予：

$$
\forall b,\;\exists\theta_b
$$

的解释自由度。若科学零假设本来要求该 scope 内存在同一组固定参数，则目标应是：

$$
\exists\theta,\;\forall b.
$$

下面是针对当前有界赌注构造的推导。

令第 $b$ 批的中心、ramp 起点、宽度、均值上界和赌注均在批次前冻结。记有界残差分数为

$$
X_{bi}(\theta)\in[0,1],
$$

并且在真参数 $\theta^\star$ 下满足

$$
\mathbb E[X_{bi}(\theta^\star)\mid\mathcal F_{bi-1}]
\leq\mu_b.
$$

取可预测 $\lambda_b>0$，定义

$$
e_b(\theta)=
\prod_{i\in b}
\frac{\exp\{\lambda_bX_{bi}(\theta)\}}
{1+\mu_b(e^{\lambda_b}-1)}.
$$

由于

$$
e^{\lambda x}\leq1+x(e^\lambda-1),\qquad 0\leq x\leq1,
$$

对固定真参数，$M_t(\theta^\star)=\prod_{b\leq t}e_b(\theta^\star)$ 是有效的 test supermartingale。

当前逐批重置的构造对应：

$$
E_t^{\mathrm{reset}}
=\prod_{b\leq t}\inf_\theta e_b(\theta).
$$

可以考虑共同参数构造：

$$
E_t^{\mathrm{persistent}}
=\inf_\theta\prod_{b\leq t}e_b(\theta).
$$

对**相同数据及相同历史冻结赌注**，

$$
E_t^{\mathrm{persistent}}
\geq E_t^{\mathrm{reset}}.
$$

同时，

$$
E_t^{\mathrm{persistent}}
\leq M_t(\theta^\star),
$$

所以

$$
\Pr_{H_0}\!\left(
\exists t:E_t^{\mathrm{persistent}}\geq1/\alpha
\right)\leq\alpha.
$$

它应称为 **e-process**，不应无条件称为 supermartingale。这个“被真参数过程支配”的原则与复合零假设 e-process／universal inference 的标准构造一致；上面的具体比较是对你们当前评分形式的应用。[web.stanford.edu](https://web.stanford.edu/~aramdas/ebook-final.pdf?utm_source=chatgpt.com)

实施时有三条硬边界：

1. 对整个历史 prefix 求共同参数最小值，保留各批原来冻结的校准；不能用今天的拟合改写历史。
2. 不能把重叠 prefix 的 e-values 再相乘。
3. 要得到全局最小值或可认证的目标**下界**。局部优化解、粗网格最小值通常给出真最小值的上界，可能夸大拒绝证据。

此外，若后续查询策略因新方法改变，上述固定路径优势不能直接推出线上 Discovery 必然增加。**这是有根据的后续研究候选，不是本轮已经完成的修复，也不应塞进 Huber／Top-3 最后测试。**

### 3.4 跨 scope 一致性可以检验，但拒绝的是“共享关系”

考虑：

$$
\omega_0:\;Y=x,\qquad
\omega_2:\;Y=2x.
$$

两个 scope 都满足“存在某个线性斜率”的局部先验，但不满足“共享同一个斜率”。

因此：

$$
\text{拒绝共同参数}
\;\not\Rightarrow\;
\text{任一局部线性模型无效}.
$$

要避免污染有效 $\omega_0$，至少应区分两类命题：

| 命题 | 拒绝后的含义 |
| --- | --- |
| $H_{0,j}^{\mathrm{local}}$：scope $j$ 存在可容许参数 | 可以撤销该局部先验 |
| $H_{0,0j}^{\mathrm{transfer}}$：scope $j$ 可沿用 anchor 的物理参数 | 撤销参数转移／共享关系 |

**联合一致性拒绝，不得直接回写所有参与 scope 的 INAPPLICABLE。** 只对理论确实宣称不变的物理常数共享；允许变化的 nuisance 参数继续单独处理。

如果需要有方向的 target 检验，可以：

1. 用 anchor 的真实数据建立覆盖率至少 $1-\delta$ 的参数集合 $C_0$；
2. 冻结该集合，并在 target 上构造
  $$
E_{j,t}=\inf_{\theta\in C_0}M_{j,t}(\theta);
$$
3. 在共享参数零假设成立时，错误撤销该转移关系的概率由
  $$
\delta+\alpha_j
$$
  控制；多个 target 可统一分配误差预算。

这里的保证针对**转移命题**。它仍然不能把“target 有另一个合法局部参数”误判成“target 的整个局部理论为假”。同时，anchor 的未被拒绝状态不能替代一个经过校准的参数置信集合；bias 与污染造成的不确定性必须包含在集合内。

### 3.5 Huber 拟合和零假设最小化必须保持不同职责

预测拟合追求好的参数估计；复合零假设最小化则要给零假设最有利的解释，从而保持拒绝证据保守。

Huber 解不一定最小化你们的 clipped ramp。若用 Huber 参数替换 minimize_null_ramp，可能出现：

$$
\text{Huber 参数下的 ramp}
>
\text{真参数下的 ramp},
$$

从而破坏当前证明依赖的支配关系。

**最后一次止血实验可以更换预测估计器，但必须保住已经审计的零假设证据计算。** 将来研究 persistent-parameter 或跨 scope 方法时，再单独证明、实现和审核。

---

## 四、问题 4：Severity 与 Dual-Model Convergence Declaration

### Severity-tagged issues

| 级别 | 问题 | 本轮状态与处理 |
| --- | --- | --- |
| **P0** | 新的已证实泄漏、账本违规或 e-process 有效性破坏 | **本轮未发现。** 这不等于我重新运行并认证了全部测试 |
| **P1** | 40 相区未校正的 YES 触发 REGIME_CONDITIONAL，容易被写成确认性胜出 | 已由源码确认；修正报告与确认规则 |
| **P1** | 将 KG2 的 70% retention 下限误读为 rejection-recall 下限 | 已由源码及 JSON 确认；按真实失败项裁决 |
| **P1** | 将 LOW_q_fid 的全部收益完整归因为 OLS 彩票 | 证据不足；需要同数据、同结构、同 holdout 的因果对照 |
| **P1** | Option B 可能把分域参数模型收缩成全域共同参数模型 | 源码语义已确认；实际影响尚待逐 cell 量化 |
| **P1** | 将约 16% 平台称为 minimax 定理，将当前噪声包络称为完全分布无关 | 应撤回强表述，明确零假设与可辨识性 |
| **P1** | 将经验认证精度解释为正式概率保证，或忽略认证覆盖率 | 保留经验改善结论，限定理论声明 |
| **P1** | F 与 F-minus 的主要消融指标无增益 | 当前不足以支持轨迹模块核心贡献 |
| **P2** | 固定 4.5 倍离群点、40 点重拟合、总成本口径等描述不精确 | 对齐生成器、实际 fit-input 与成本定义 |

**后续修改中的阻断条件：**如果共享 Huber 改造替换了 null_ramp 的最不利优化、让验证集重新参与 Top-3 选优，或给 F 增加未计账拟合资源，应立即按 P0 处理。这些是具体接口约束，并非本轮已经发现的违规。

### Dual-Model Convergence Declaration

以下是本轮审阅方的声明；它与所提供的 Codex 工程审计形成对照，不代表 Codex 已对这些新增科学解释重新投票。

YAML

`new_direction_proposed: yes
disagreement_status: minor
goal_achieved: no
verdict: needs_targeted_fix`

- **new_direction_proposed: yes**：提出了参数共享语义核查，以及同一 scope 内 persistent-parameter e-process 的后续研究方向；当前执行建议仍限于一次封顶的 Huber × Top-3 诊断与确认。
- **disagreement_status: minor**：对已经关闭的工程缺陷基本对齐，不要求回滚正确修复；分歧集中在交接报告对相区显著性、OLS 归因、KG2 门槛及 minimax 上限的解释。
- **goal_achieved: no**：认证止血取得明确进展，但负收益消除、双向机制独立收益和核心论文贡献尚未完成验证。
- **verdict: needs_targeted_fix**：最后一次测试通过，才有理由按被确认的机制重新界定后续研究；未通过则停止原 Paper 2 的继续补丁循环，保留审计、负结果和认证修复材料。**现阶段既不是 ready_for_paper，也不是完整 Phase 3 的放行。**
