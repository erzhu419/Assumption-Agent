# 最终闭环裁决：同意 HARD STOP，正式归档原 Paper 2 的双向优越性主张

**我同意 PI 的停止与归档决定。本轮不再追加补丁、不再增加 seeds，也不再以挽救原主张为目的进入 Phase 3。**

这次已经满足结束调查的条件：公平覆盖对照已实现，前轮识别出的关键缺陷已修复，最终配置经过冻结和审计，并接受了预先限定的独立种子确认。**确认结果没有达到预注册的继续门槛，应当按规则结束。**

我的最终声明是：

> **goal_achieved: yes，verdict: milestone_passed。**
> 达成的是“可证伪调查、独立确认和止损决策”的研究目标；原 Paper 2 的总体双向优越性及轨迹模块独立收益主张未获支持。

我核对了附件、b2718ffa1ec396bbce0029ffe34139370b917d67 的冻结实现与 ROADMAP，以及 0d4a3bda9e631180c017f407796246f118158301 的封存结果。确认裁决 JSON、N72 报告和 N48 报告的附件哈希均与封存 manifest 一致。本轮进行的是源码、协议和封存产物复核，没有重新运行测试或实验。[冻结研究协议](https://github.com/erzhu419/Assumption-Agent/blob/b2718ffa1ec396bbce0029ffe34139370b917d67/CAD_RSI/workflow/ROADMAP.md)；[封存提交](https://github.com/erzhu419/Assumption-Agent/commit/0d4a3bda9e631180c017f407796246f118158301)。

---

## 一、是否应立刻停止并正式归档？——是，停止依据已经充分

### 1. 五项预注册条件的裁决明确，不需要再增加判断条件

冻结 ROADMAP 写明：**五项条件全部通过才继续，任何一项失败即停止并归档。** 冻结评估器与这一规则一致。

| 条件 | 预注册要求 | 独立确认结果 | 裁决 |
| --- | --- | --- | --- |
| C1：主要 D/C 优势 | N72 的 F 对最佳公平单向方法，增益 ≥10%，且 cluster CI 下界 >0 | 最佳单向方法为 A_fair_coverage；增益仅 **0.452%**，CI 跨零 | **FAIL** |
| C2：Discovery 非劣效 | 相对 A_pure_data，N48 总体及 N72 高／低 fidelity 三个切片，CI 下界均 ≥−5 个百分点 | 三项均通过 | **PASS** |
| C3：坏先验下恢复 | N72 各类坏先验 Retention≥70%、Recovery≥50%，满足误撤销约束及 KG2 | 三类均通过，KG2=GO | **PASS** |
| C4：公平覆盖之外的剩余收益 | N72 的 F−`A_fair_coverage` D/C，cluster CI 下界 >0 | CI 跨零 | **FAIL** |
| C5：完整性与认证 | 两档预算完整性通过、拟合账本等检查通过，F 的 FAR_global≤3% | 全部通过 | **PASS** |

因此：

纯文本

`all_5_strict_passed = false
all_5_charter_plus_residual_passed = false`

与冻结规则完全一致。[确认裁决 JSON](https://github.com/erzhu419/Assumption-Agent/blob/0d4a3bda9e631180c017f407796246f118158301/CAD_RSI/outputs/phase26_fresh_confirmation_seeds100_104/phase26_confirmation_verdict.json)；[冻结确认评估器](https://github.com/erzhu419/Assumption-Agent/blob/b2718ffa1ec396bbce0029ffe34139370b917d67/CAD_RSI/src/cad_rsi/metrics_and_gates.py)。

这里有两点应严格保留：

- **C2 正式比较的是 A_pure_data。** 不能因为现在发现 A_fair_coverage 更强，就事后把 C2 改成相对后者的非劣效检验，然后宣布又多失败了一项。
- **即使采用较宽的“相对原 A–E”版本，C4 仍失败。** 所以停止结论不依赖于是否把公平覆盖对照纳入 C1 的最佳基线集合。

C1 和 C4 指向同一个核心问题：没有确认额外的总体双向收益。它们不是两份独立重复研究，但任何一项失败都已经足以触发原定停止规则。

### 2. 公平覆盖对照是有效对照，不能作为“过强基线”排除

冻结源码中，A_fair_coverage 在搜索阶段没有专家 priors、grammar、约束、e-process 或 trajectory；它使用共同的 B0 探索、普通拟合器、Top-K 重拟合和独立验证。其无约束权重更新使用空约束矩阵；用于指标计算的 priors 只在最终模型与验证结果产生后交给 evaluator。

上轮指出的参数共享结构缺陷也已修复：同一公式、不同 scope 参数的候选，不再因为 mechanism ID 相同而被强制重拟合为一组全局共享参数。[冻结基线与重拟合实现](https://github.com/erzhu419/Assumption-Agent/blob/b2718ffa1ec396bbce0029ffe34139370b917d67/CAD_RSI/src/cad_rsi/baselines.py)。

因此，这个对照确实回答了本轮最关键的问题：

> 在共享覆盖、估计、候选重拟合和验证能力之后，F 的专属双向模块是否仍提供达到预定标准的额外收益？

答案是：**本次独立确认没有验证出这种总体收益。**

这里的“纯数据”仍使用共同候选机制库、scope 定义和成本信息。结论的适用对象是所测试的**专属专家与双向模块的增量价值**，不应扩写为“所有结构知识或领域知识都没有价值”。

### 3. N72 的决定性结果，应以两条对比并列呈现

| N72 对比 | D/C 相对提升 | D/C 绝对差的 95% CI | 报告的 p |
| --- | --- | --- | --- |
| F 对最佳原 A–E | **+25.42%** | [0.0012466, 0.0017035] | 0.000400 |
| F 对 A_fair_coverage，专门配对对比 | **+0.452%** | [−0.0002016, 0.0002721] | 0.79344 |

C1 的 nested-best 对比得到略有不同的区间 [−0.0001928, 0.0002713] 和 IU p≈0.79264；这是另一项统计计算，应与 C4 的专门对比分别标注，停止结论相同。[封存确认统计](https://github.com/erzhu419/Assumption-Agent/blob/0d4a3bda9e631180c017f407796246f118158301/CAD_RSI/outputs/phase26_fresh_confirmation_seeds100_104/phase26_confirmation_verdict.json)。

**不能因为相对旧基线的 +25.4% 很漂亮，就忽略公平对照上的结果。** 同样，也不需要把 p≈0.793 解释成“已经证明真实效应恰好为零”，才能执行停止规则。预注册要求的是达到实际收益和统计支持门槛，当前没有达到。

### 4. 原主张应归档，真实的有利细节仍应保留

两档预算的主要结果如下：

| 指标 | N72：F | N72：公平覆盖 | N48：F | N48：公平覆盖 |
| --- | --- | --- | --- | --- |
| Discovery | 83.0% | **85.7%** | 74.0% | **77.3%** |
| Retention | 91.0% | **94.3%** | 86.8% | **92.0%** |
| Recovery | 83.3% | **87.2%** | 70.0% | **78.9%** |
| D/C | 0.00729 | 0.00726 | 0.00995 | **0.01008** |
| 平均 candidate eval 次数 | 68.09 | **51.08** | 58.91 | **50.99** |
| 平均实验成本 | **114.44** | 118.84 | **73.99** | 77.14 |
| 报告中的平均 heldout MSE | **0.23256** | 0.26706 | **0.73170** | 2.32416 |
| FAR_global | 0.333% | 0.333% | 0.833% | **0.500%** |

来源：[N72 裁决](https://github.com/erzhu419/Assumption-Agent/blob/0d4a3bda9e631180c017f407796246f118158301/CAD_RSI/outputs/phase26_fresh_confirmation_seeds100_104/N72_huber_top3/kill_gate_verdict.json)；[N48 裁决](https://github.com/erzhu419/Assumption-Agent/blob/0d4a3bda9e631180c017f407796246f118158301/CAD_RSI/outputs/phase26_fresh_confirmation_seeds100_104/N48_huber_top3/kill_gate_verdict.json)。

因此，handoff 中“N48 全指标反超 F”应改为具体列举占优指标。**公平覆盖对照没有严格支配每一个指标；F 的实验成本和报告中的平均 MSE 更低。** 这些结果应完整保存，但不能在主终点失败后，临时把 MSE 改成挽救项目的新主终点。

另外两处需要精确表述：

- N48 的 F−公平覆盖 Discovery 差为 −3.33 个百分点，bootstrap CI 为 [−6.33, −0.33] 个百分点，但 sign-flip p≈0.064。应并列报告，不能说两个统计程序都在 5% 水平确认劣势。
- 轨迹模块并非在两个预算上都“精确零差”。N72 的主要指标相同；N48 的 F Discovery 是 **444/600**，F-minus 是 **445/600**。准确结论是：**未观察到正向轨迹增益，N48 的 F 还略低。**

本轮报告中的 INCOMPLETE_SMOKE 也应原样保留，因为 KG3、KG4 没有在这次 STANDARD 确认中覆盖。**Phase 2.6 自身已经触发停止，不需要补齐 KG3／KG4 才能结束。**

---

## 二、哪些发现值得沉淀？——有六项，但需要明确它们分别证明了什么

### 1. 最有价值的发现：共享基础能力对照改变了收益归因

“约 98%”的算术是成立的：

$$
\frac{\overline{DC}_{A_{\mathrm{cov}}}-\overline{DC}_{A_{\mathrm{pure}}}}
{\overline{DC}_{F}-\overline{DC}_{A_{\mathrm{pure}}}}
=
\frac{0.00725955-0.00581446}
{0.00729236-0.00581446}
\approx97.78\%.
$$

推荐归档表述：

> **公平纯数据对照复现了 F 相对原纯数据基线所观察到的 D/C 均值增量的约 97.8%；剩余增益未通过预注册独立确认。**

这个发现的价值，在于它排除了一个原本很有吸引力的解释：相对旧基线的显著优势，不足以证明优势来自双向理论机制。

但这个比例不是严格的因果贡献分解，原因包括：

- 确认期的 A_pure_data **本身也使用 Huber**，所以该比例不能分摊出 Huber 的单独贡献。
- A_fair_coverage 同时改变了 B0 分支、预算分配、全数据重拟合与最终候选选择。
- D/C 包含实验成本，比例同时反映发现、查询分配和成本的交互。
- 当前没有给出这个“增量比例”自身的不确定性区间。

因此，不应写成“已经证明 98% 的因果收益来自覆盖／Huber／Top-3”，也不应反推“双向机制只贡献了 2.2%”。

**最强的归档论点是：一个不使用待证明专属模块的具体算法，在相同资源上限下几乎复现了总体 D/C，并取得更高的 Discovery、Retention 和 Recovery。** 这足以阻断原有的专属机制归因。

### 2. 鲁棒拟合的共享收益得到支持，但“小样本彩票”应限定到观察范围

匹配输入法医结果比上一轮的事后解释更有说服力。封存结果为：

| 条件 | L2，8 点 | L2，42 点 | Huber，8 点 | Huber，42 点 |
| --- | --- | --- | --- | --- |
| HH | 100% | 100% | 100% | 100% |
| HL | 100% | 100% | 100% | 100% |
| LH | 30.56% | 33.33% | 61.11% | **80.56%** |
| LL | 30.56% | 19.44% | 55.56% | **80.56%** |

**这张表的成功标准是 NMSE≤0.08，每个条件 36 次试验。它不是主实验 Discovery 使用的同一个阈值。** 归档时应注明。[匹配输入法医结果](https://github.com/erzhu419/Assumption-Agent/blob/0d4a3bda9e631180c017f407796246f118158301/CAD_RSI/outputs/phase26_dev_2x2_option_a/matched_input_l2_vs_huber_forensics.json)。

LL 上的证据尤其清楚：

- L2 median holdout NMSE：8 点 **0.17172**，42 点 **0.23053**；
- Huber 的 42 点 median NMSE：**0.02533**；
- Huber 在 **91.67%** 的 42 点匹配试验中优于 L2。

这支持保留：

> 在所测试的低保真污染条件与固定机制下，普通 L2 拟合可导致明显的估计脆弱性；共享 Huber 改善了匹配输入上的预测质量，LL 中小样本偶然有利的现象得到直接诊断支持。

同时要保留反例：**LH 中增加样本后，L2 的成功率和 median NMSE都改善了。** 因而，不能总结成“低保真下样本越多，L2 越坏”，也不能声称这 36 次诊断已经完整分解了历史 +51% 的全部来源。

这是一个可信的**估计器敏感性发现**，不是双向性优势证据，也不是新的普遍鲁棒估计定理。

### 3. 参数共享结构是模型身份的一部分，这是可复用的法医教训

这一点值得明确沉淀：

> **“同一个公式／mechanism ID”不足以说明两个候选属于同一个假设类；参数在作用域之间如何共享，也是模型结构的一部分。**

旧路径可能把“各 scope 同公式、不同参数”的模型压缩成“所有 scope 共用参数”的模型。当前 _hypothesis_structure_key 和重拟合逻辑已显式保留这一差别。

World B 开发期高保真子集，在修复后的四个 2×2 配置中全部达到：

- Retention：60/60；
- Discovery：60/60；
- 重拟合后存在好候选：60/60；
- 最终选出好候选：60/60；
- Ret=1、Disc=0：0 次。

**L2 + Top-1 已经达到 60/60。** 因此，在这个子集上，Huber 和 Top-3 都不是缺口闭合的必要条件。[World B 三步分解](https://github.com/erzhu419/Assumption-Agent/blob/0d4a3bda9e631180c017f407796246f118158301/CAD_RSI/outputs/phase26_dev_2x2_option_a/world_b_3step_decomp.json)。

我接受“修复参数共享语义后缺口消失，与前轮诊断一致”。但是，这份 JSON 没有提供同一新代码中只开关该修复的反事实比较，所以不应将“sharing 修复 alone 因果解释全部 21 次旧失败”写成已经被完全隔离证明的结论。

**直接限定归档措辞即可，无需为这句话另开一次实验。**

Top-3 的开发期总体点估计改善也应保留：它对 F 有一定收益，但没有证明双向模块的必要性，亦不能再作为 World B 缺口的唯一解释。[开发期 2×2 汇总](https://github.com/erzhu419/Assumption-Agent/blob/0d4a3bda9e631180c017f407796246f118158301/CAD_RSI/outputs/phase26_dev_2x2_option_a/dev_2x2_summary.json)。

### 4. 验证独立性与分层核算值得保留；经验认证不应升级为形式风险保证

本轮可以沉淀一项明确的验证实践：

> 冻结最终候选，避免验证数据参与选优，并分别核算局部、scope 与全局承诺，使错误认证和弃权代价能够被审计。

确认期的认证账目应这样报告：

| 方法与预算 | 认证数 | 错误认证数 | 全运行 FAR | 认证后的条件错误率 | Coverage |
| --- | --- | --- | --- | --- | --- |
| F，N72 | 312/600 | 2 | 0.333% | 0.641% | 52.00% |
| 公平覆盖，N72 | 323/600 | 2 | 0.333% | 0.619% | 53.83% |
| F，N48 | 289/600 | 5 | 0.833% | 1.730% | 48.17% |
| 公平覆盖，N48 | 289/600 | 3 | 0.500% | 1.038% | 48.17% |

这些结果支持：**改进后的共同验证流程，在独立种子确认中维持了较低的经验全局错误签发率，同时报告了约一半运行未获得全局认证的代价。**[N72 认证统计](https://github.com/erzhu419/Assumption-Agent/blob/0d4a3bda9e631180c017f407796246f118158301/CAD_RSI/outputs/phase26_fresh_confirmation_seeds100_104/N72_huber_top3/kill_gate_verdict.json)；[N48 认证统计](https://github.com/erzhu419/Assumption-Agent/blob/0d4a3bda9e631180c017f407796246f118158301/CAD_RSI/outputs/phase26_fresh_confirmation_seeds100_104/N48_huber_top3/kill_gate_verdict.json)。

边界有三条：

1. 冻结实现仍使用 trimmed mean 加 **1 个标准误**作为 val_global_ucb。变量名不构成 95% 覆盖保证。
2. 从历史约 33% 到本轮约 0.3% 是**端到端系统的跨版本变化**，其间估计器、模型质量、预算和验证流程均有变化。不能把全部下降单独归因于三层认证。
3. 本轮三层 FAR 不再严格递减。例如 N72 的 F：
  $$
FAR_{\mathrm{local}}=0.1117
<
FAR_{\mathrm{scope}}=0.1917.
$$
  三层对应不同事件与真值域，不能把数值顺序当作普遍风险定理。

所以，适合保存的是“**验证独立性、承诺范围与风险—覆盖率的经验审计**”，而不是“已证明分布无关的高可靠性科学认证”。

### 5. 复合零假设拒绝机制可以独立保存，但有效性、功效和恢复必须分开

e-process 部分仍有可保存的内容：在明示噪声包络下，使用可预测赌注、完整不重叠批次和最不利零假设参数评分，形成具有 anytime 错误控制依据的拒绝机制。

其适用假设仍包括：

- bias 位于 $[0,0.30]$；
- Gaussian inliers 的条件标准差不超过 0.30；
- 任意污染部分的条件概率不超过 0.18；
- 对参数类、容差和信息过滤的约定成立。

**FalseRev=0.000 是这批确认数据中的观察结果，不是错误概率等于零的证明。** 数学有效性来自条件模型下的论证；数值审计、零误撤销和 null-ramp 不变性检查提供实现层面的支持。[冻结 e-process 实现](https://github.com/erzhu419/Assumption-Agent/blob/b2718ffa1ec396bbce0029ffe34139370b917d67/CAD_RSI/src/cad_rsi/solver_bilevel.py)。

KG2 在本轮通过，也值得如实保留。它说明系统满足了既定的坏先验保留／恢复门槛，并相对静态约束实现了拒绝改善；它没有证明高绝对拒绝功效，也没有识别出动态拒绝是最终发现率提高的必要原因。N72 的总体拒绝召回仍约为 **17.4%**，而公平覆盖对照在坏先验标记的 benchmark cells 中取得更高的最终发现率。

至于前轮讨论的 $E_t^{\mathrm{persistent}}$：**当前冻结实现仍逐批最小化，它没有被实现，也没有获得本轮功效验证。** 可以作为未实施的理论备忘随档案保存，但不能计入已完成贡献，更不构成本轮继续实验的理由。

### 6. 负结果本身应完整保存，包括仍然存在的局部阳性

这批结果最诚实的结论是：

> 在三个固定合成 microworld、给定候选库、两档预算及冻结协议下，独立种子确认未能支持预注册要求的总体双向增益；轨迹模块也未显示正向的实用边际收益。

应同时保留 N72 唯一满足当前完整局部判定规则的相区：

纯文本

`HL | correct_in_scope | low`

其 D/C 相对增益约 **12.38%**，40 相区 Holm 校正 $p≈0.024$。它属于非互补相区，不满足预注册的总体继续标准。[N72 相区结果](https://github.com/erzhu419/Assumption-Agent/blob/0d4a3bda9e631180c017f407796246f118158301/CAD_RSI/outputs/phase26_fresh_confirmation_seeds100_104/N72_huber_top3/kill_gate_report.md)。

**不能为了写成整齐的负结果而删除这个阳性结果，也不能用它事后改写主终点并重新启动补丁循环。**

同样，轨迹模块的结论适用于所测试的实现与任务范围。此次 STANDARD 确认没有重新完成 counterfactual KG4，因此不应将其写成“任何科学历史轨迹方法均已被否定”。

---

## 三、50,640 次运行应怎样进入归档结论？

按项目记录，累计量为：

$$
10{,}080_{\mathrm{v1}}
+
15{,}120_{\mathrm{Phase\,2.5}}
+
15{,}840_{\mathrm{development}}
+
9{,}600_{\mathrm{confirmation}}
=
50{,}640.
$$

这个数字可以作为**研究过程与审计规模**报告，不应作为一个同版本、同假设检验的样本量。

最终确认阶段，每个预算包含：

$$
3\text{ worlds}\times5\text{ priors}\times4\text{ conditions}
\times2\text{ identifiability levels}\times5\text{ seeds}
=600\text{ paired cells}.
$$

八个 arms、两个预算，共 9,600 次运行；报告的 cluster 单元为 (world, seed)，每个预算有 **15 个 clusters**。五个新 seeds 验证的是同一冻结任务族中的随机重复表现，未引入新的物理世界或候选机制库。[确认 manifest](https://github.com/erzhu419/Assumption-Agent/blob/0d4a3bda9e631180c017f407796246f118158301/CAD_RSI/outputs/phase26_fresh_confirmation_seeds100_104/manifest_sha256.json)。

这并不削弱停止决定。研究事先选择了这个任务范围和继续门槛，随后没有达到门槛，执行停止即可。

### 建议采用的最终归档结论

> 在三个合成科学 microworld、两档固定观测预算及五个未见随机种子的确认实验中，经过共享鲁棒拟合和结构重拟合修复的 CAD-RSI，相对原单向基线取得了显著的成本调整发现优势。然而，一个不使用专家先验、约束、语法或轨迹模块、但共享 B0 覆盖与重拟合能力的数据驱动对照，复现了该观察增量的约 97.8%。完整系统相对这一公平对照的总体 D/C 增益为 0.45%，未通过预注册的独立确认条件；轨迹模块未显示正向边际收益。研究据此停止原双向优越性主张的开发，并保留鲁棒拟合敏感性、参数共享结构保持、验证独立性和条件化拒绝机制的审计记录。该结论限于所测试的实现与任务范围。

这段结论足以支撑一份诚实的诊断档案。是否以后整理成独立方法或负结果论文，不影响今天的停止决定。

---

## 四、Severity 与最终 Dual-Model Convergence Declaration

### Severity 列表

**针对本轮“能否接受停止并归档”的审阅范围：P0=0，阻断性 P1=0。**

剩余事项是归档表述的精度限定，直接在结论中处理即可，不要求修改冻结算法或追加实验。

| 编号 | 级别 | 归档限定 |
| --- | --- | --- |
| R12-P2-1 | P2 | 将“98% 因果贡献”改为“复现约 97.8% 的观察 D/C 均值增量”；注明 A_pure 同样使用 Huber |
| R12-P2-2 | P2 | 匹配输入法医实验注明每条件 36 次、成功阈值 NMSE≤0.08，并保留 LH 中 L2 随样本增加改善的结果 |
| R12-P2-3 | P2 | World B 写成“修复后四格缺口均消失”；不将现有 2×2 冒充只切换 sharing 修复的单因素因果实验 |
| R12-P2-4 | P2 | 认证同时报告 FAR、条件错误率与 coverage；保留经验规则和形式保证的区别 |
| R12-P2-5 | P2 | 删除“全指标支配”“两个预算精确零轨迹增益”“statistical zero”等过强表述，并保留局部阳性及 CI／p 的程序差异 |
| R12-P2-6 | P2 | 50,640 使用累计运行口径；独立确认使用 9,600 次运行、每预算 600 paired cells／15 clusters 的实际推断口径 |

这里的分级针对**归档闭环**。上述限定已经能够在本次判词中落实，没有需要以“修复未完成”为由重新打开研究循环的问题。

### Final Dual-Model Convergence Declaration

YAML

`severity:
  P0: 0
  P1_blocking: 0
  P2_nonblocking_archival_clarifications: 6

new_direction_proposed: no
disagreement_status: aligned
goal_achieved: yes
verdict: milestone_passed`

- **new_direction_proposed: no**：本轮不提出新的挽救路线，不把 persistent-parameter 理论备忘转为新的实验任务。
- **disagreement_status: aligned**：同意 PI 的 HARD STOP & ARCHIVE 决定；对冻结实现、确认评估器和停止规则的核验没有发现改变该决定的问题。
- **goal_achieved: yes**：可证伪调查、关键混杂排查、独立确认与停止决策已经完成。
- **verdict: milestone_passed**：这是对研究闭环完成的签署。**原 Paper 2 的总体双向优越性与轨迹模块收益主张归档，Phase 3 不推进。**
