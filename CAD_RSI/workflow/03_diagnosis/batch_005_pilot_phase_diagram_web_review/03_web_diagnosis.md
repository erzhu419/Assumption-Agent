# **CAD-RSI Paper 2：10,080 次实验独立终审与战略裁决**

总体：KILL（v1）

实验完整性：PASS

战略：REGIME PIVOT

**我的最终建议：选择 Regime-Pivot，批准有条件的 v2，不批准 v1 进入论文阶段，也不杀死 CAD-RSI 研究方向。**

但我先说一个可能不太好听的判断：

这次实验最有价值的结果，不是证明双向演化有效，而是第一次比较清楚地暴露了：

1. 双向系统在哪类环境中可能有优势；
2. 为什么它在另一些环境中反而输给纯数据系统；
3. 当前架构为什么没有成功地识别并利用这种差异；
4. 人类专家知识的生成价值和历史修订价值，目前实际上都没有得到充分证明。

因此，这不是一次可以用「实现还有几个 bug」轻轻带过的实验。

它同时包含了**真实的架构失败、真实的基准缺陷，以及尚未得到确认的研究信号**。

我检查了：

- 两份上传的完整审计材料；
- 冻结代码 `eeac4cc877d7f1130bae29451e4cdb684ecff4cf`；
- 封存结果 commit `229cf69eaa5f8d1e577b45a95cd4ce7da11cb7a4`；
- Paper 2 分支的研究章程、核心求解器、七组实验实现、Expert 资产、预算账本和评估代码。

核对入口：

- [冻结代码 commit](https://github.com/erzhu419/Assumption-Agent/commit/eeac4cc877d7f1130bae29451e4cdb684ecff4cf?utm_source=chatgpt.com)
- [10,080 次实验封存 commit](https://github.com/erzhu419/Assumption-Agent/commit/229cf69eaa5f8d1e577b45a95cd4ce7da11cb7a4?utm_source=chatgpt.com)
- [CAD-RSI 核心求解器](https://github.com/erzhu419/Assumption-Agent/blob/paper2/constructive-admissibility-rsi/CAD_RSI/src/cad_rsi/solver_bilevel.py?utm_source=chatgpt.com)
- [CAD-RSI 实验实现](https://github.com/erzhu419/Assumption-Agent/blob/paper2/constructive-admissibility-rsi/CAD_RSI/src/cad_rsi/baselines.py?utm_source=chatgpt.com)
- [研究章程与预注册门禁](https://github.com/erzhu419/Assumption-Agent/blob/paper2/constructive-admissibility-rsi/CAD_RSI/00_research_charter_and_kill_gate.md?utm_source=chatgpt.com)

下面逐项裁决 handoff 中的五个问题。

# **一、首先重新解释 10,080 次实验：到底是科学方向被否定，还是 v1 被否定？**

## **1.1 不能回避的总体结果**

# **10,080**

完整运行数

# **0**

Provenance violations

# **91/91**

冻结代码测试通过

# **2,612/2,612**

拟合调用账本对齐

# **4 / 4**

**四个预注册 Kill Gates 全部触发 KILL。**

原始实验判决必须保留，不能通过重新划分数据将其改写成 PASS。

七组算法的整体结果：

| Arm | Discovery | Discovery/Cost | Retention | Recovery |
| --- | --- | --- | --- | --- |
| A Pure Data | 0.487 | 0.0061 | 0.519 | 0.449 |
| B Formula RAG | 0.473 | 0.0059 | 0.497 | 0.425 |
| C Static Constraints | 0.144 | 0.0019 | 0.396 | 0.039 |
| D Expert Grammar | 0.490 | 0.0061 | 0.531 | 0.442 |
| E Expert Trajectory | 0.443 | 0.0057 | 0.492 | 0.394 |
| F Full Bidirectional | 0.429 | 0.0061 | 0.594 | 0.388 |
| F-minus-Trajectory | 0.429 | 0.0061 | 0.594 | 0.388 |

这里出现了一个很重要的现象：

**F 的 Retention 最好，但 Discovery 并不好，Recovery 也没有改善。**

这说明它更擅长保留候选理论，却没有证明自己更擅长发现正确的新理论。

这两件事不能混为一谈。

尤其是 F 和 F-minus：

- Discovery 完全相同；
- Retention 完全相同；
- Recovery 完全相同；
- Counterfactual Adapt 完全相同；
- 只有极少量细微指标差异。

这不是 Layer 2 成功的证据，而是一个明确的消融失败。

## **1.2 最重要的 Phase Reversal：确实有信号，但现在还不能称为已验证的相变**

上传材料报告：

**LOW**$q_{\mathrm{sel}}$**：LH + LL**

报告中的正向差异

# **+51.0%**

Discovery/Cost 相对最佳单侧组

# **+80.5%**

Retention 相对最佳单侧组

$$
0.00319\quad\text{vs.}\quad0.00211
$$

报告的 95% CI：

$$
[0.00054,\ 0.00159]
$$

报告的 sign-flip $p=0.0005$。

**HIGH**$q_{\mathrm{sel}}$**：HH + HL**

负向差异

# **−11.8%**

$$
0.00901\quad\text{vs.}\quad0.01021
$$

报告的 95% CI：

$$
[-0.00175,\ -0.00066]
$$

报告的 sign-flip $p=0.0005$。

这组结果有科学价值。

它支持一个值得继续检验的假设：

> 双端架构可能在选择偏置、覆盖不足和多机制辨识困难同时存在时有价值，但在数据覆盖充分、纯数据归纳已经有效时，复杂的双端架构可能产生负收益。

然而，我必须指出一个比你列出的四个根因更重要的统计问题。

### **统计 P0：720 个配对 cell 不等于 720 个独立实验单位**

整个实验的种子只有：

$$
3
$$

虽然有 10,080 次运行，但它们共享：

- 3 个微世界；
- 相同的机制族；
- 相同的实验协议；
- 相同的三个随机种子层级；
- 相互关联的 Gate 和 prior 条件。

`n=720` 是汇总后的配对 cell 数量，不自动等于 720 个独立的随机实验单位。

尤其是 LOW $q_{\mathrm{sel}}$ 汇总同时包含不同 world、gate、prior、identifiability 条件。如果 bootstrap 或 sign-flip 将这些 cell 当成独立单位，就可能低估不确定性。

必须核对原始统计代码中的 resampling unit。

正确的做法应当是：

1. 在相同的世界、先验、信息条件、identifiability 和 Gate 条件内进行配对；
2. 保留每个 seed 的成对结构；
3. 以独立 world / mechanism / seed cluster 为单位做分层或 cluster bootstrap；
4. 报告跨世界的异质性；
5. 在新的独立机制和种子上进行确认。

只有三个微世界时，世界层面的总体泛化推断仍然很弱。

还有第二个问题：

**LOW/HIGH 汇总是有解释价值的，但不能自动取代预注册的总体 Kill Gate。**

尤其是 `LOW q_sel` 结果中的最佳单侧基线，是从多个候选单侧组中选择的。必须确认选择最佳组的过程是否在每个 bootstrap replicate 和统计检验中得到正确处理。

目前不能把这个 subgroup 结果称为已经通过预注册的总体 KG1。

我的裁决：

- Phase Reversal：
保留为强探索性信号
- Phase Reversal 已证明普遍相区规律：
不成立
- v1 总体 KG1：
KILL，原判决不变

## **1.3 一个更严重的指标问题：F 的认证错误率并没有解决**

所有组的 Certification FAR 都在：

$$
0.304\sim0.333
$$

这意味着，按当前评估定义，错误认证比例约为 30%。

对于一个强调科学验证的系统，这不是普通性能缺点。

如果系统能够发现很多候选，却不能可靠区分：

- 已经验证的规律；
- 仅仅拟合良好的候选；
- 只在偏置观测范围内成立的规律；

那么它还不能被称为科学发现系统。

这里尤其要警惕：

$$
\text{Low Training Error}
\not\Rightarrow
\text{Scientific Validity}
$$

而且，F 的高 Retention 与较低 Discovery 可能部分来自候选保留过多，而不是知识质量提高。

因此，v2 必须把全域独立验证放在比 Discovery 数量更高的优先级。

## **1.4 最终战略选择**

我不选择 Hard Kill 整个方向。

但也不接受「四个 Kill Gate 失败只是工程问题」的解释。

我的裁决是：

REGIME PIVOT

**保留 CAD-RSI 的科学问题，否定 CAD-RSI v1 的普遍双向优势主张。**

新的研究问题应该改成：

$$
\boxed{
\text{Regime-Conditioned Constructive–Admissibility Evolution}
}
$$

研究的不是双向系统是否总是更好，而是：

$$
\text{何时排除更好？}
$$

$$
\text{何时构造更好？}
$$

$$
\text{何时双端协作才产生净收益？}
$$

而且必须包含一个非常重要的可能结果：

$$
\text{Bidirectional System}
<
\text{Pure Data System}
$$

在某些环境下，系统应该主动退回简单方法。

这才是这次实验真正应该带来的理论进步。

# **二、KG2：如何提高 E-Process 的拒绝能力，同时不破坏序贯有效性？**

这是 v2 的第一个真正需要动数学的地方。

目前：

| 指标 | F | E |
| --- | --- | --- |
| Prior Rejection Recall | 7.05% | 87.5% |
| False Revision | 0% | 29.0% |

这两个极端分别意味着：

- F：非常保守，几乎不愿意释放错误先验；
- E：非常激进，连有效先验也经常推翻。

我不建议把 E 的 87.5% 当成目标，然后试图把 FalseRev 从 29% 压到 5%。

应该重新设计检测系统，让它在保证 Type-I Error 的条件下提高 Type-II Power。

## **2.1 先纠正一个关键认识：m=4 本身不是数学错误**

当前系统采用 Composite-Null E-Process，并使用完整 disjoint batch。

这种设计有一个合理动机：

- 每个 batch 使用独立的新观测；
- 不复用已经用于校准的观测；
- 避免数据依赖的停止规则破坏有效性；
- 使用适合 composite null 的保守 e-factor。

问题不在于 $m=4$ 天生错误，而在于：

**当前样本预算、scope 数量、验证预算、调度器消耗和批次大小之间没有匹配。**

48 个观测中，扣除：

- 初始和验证观测；
- B0 的 8 个保留观测；
- scheduler holdout；
- warm-up；

最终每个 scope 能够使用的完整诊断 batch 太少。

因此，7.05% 的 Rejection Recall 是严重的实际失败。

但不能通过直接减少 batch size 来假装获得更高功效。

## **2.2 三个候选修复方案的裁决**

| 方案 | 裁决 | 主要理由 |
| --- | --- | --- |
| 删除 scheduler_holdout | 有条件修改 | 必须保留独立评估，不能直接重复使用训练数据 |
| m=2 / m=3 | 重新证明后试验 | 小批次不自动保证 composite-null e-validity |
| Predictable plug-in e-value | 重点采用 | 可以在不破坏 anytime validity 的情况下改善功效 |

### **A. MetaScheduler：必须修改**

83.5% abstain 是非常明确的架构失败。

当前 `_scheduler_gains()` 使用：

- 删除最新拟合候选的方式估计构造收益；
- 恢复上一次 query 前的状态估计排除收益；
- 在 holdout 上比较预测混合分布；
- 通过成本进行归一化。

但这里的收益存在尺度不一致。

`construct` 和 `exclude` 主要是预测分数差，而 `bidirectional` 又除以：

$$
1+c_{\mathrm{query}}
$$

三个收益量并不完全处于相同尺度。

此外，固定的：

$$
\delta=0.015
$$

可能在不同噪声、不同数据覆盖和不同实验成本条件下完全不合适。

我建议：

**不要先删除 scheduler****_****holdout，而是重新设计它的用途。**

保留三个明确分离的数据角色：

1. Model fitting；
2. Scheduler gain estimation；
3. Final independent certification。

scheduler_holdout 可以采用更高效的 cross-fitting 或在线预测损失差，但不能用已经被当前模型反复拟合的观测来虚构独立收益。

建议把调度器改成尺度不变的收益：

$$
S_a=
\frac{
\widehat{\Delta L}_a
}{
\widehat{\sigma}_{\mathrm{paired}}+\varepsilon
}
-
\lambda_c\widehat c_a
$$

其中 $a\in\{\uparrow,\downarrow,\leftrightarrow\}$。

同时增加一个明确的诊断变量：

$$
U_t=
\text{Uncertainty about the current regime}
$$

当收益差异不确定时，允许 abstain。

但 abstain 不能意味着后续继续无目标地进行 joint-MI 搜索。

应该有一个 fallback policy：

- 如果存在高 shadow-price 且有独立异常证据，优先定向诊断；
- 如果存在高不确定性但没有明确异常，优先探索；
- 如果覆盖充分、模型分歧很低，优先利用简单数据驱动策略。

### **B. m=2 或 m=3：可以试，但不能直接采用**

这里我不建议预先指定 $m=2$ 一定更好。

对于 composite-null e-process，必须证明：

$$
\mathbb E[E_b\mid\mathcal F_{b-1}]\le1
$$

对于每个合法的 null distribution 都成立。

如果新 batch 内部存在任意相关性、污染机制发生变化，或者 e-factor 的 nuisance 参数是使用当前 batch 选择的，那么减少 batch size 可能直接破坏有效性。

正确顺序是：

1. 明确每个 batch 的 null family；
2. 证明 e-factor 对整个 null family 的条件期望不超过 1；
3. 允许 nuisance 参数仅依据过去信息选择；
4. 用完整 disjoint batch 更新；
5. 通过 simulation 检验最坏污染条件下的 Type-I Error。

我更建议采用两条并行路线：

- Route A：保留 $m=4$，增加观测预算；
- Route B：推导 $m=2$ 或 $m=3$ 的有效 e-factor。

两者都必须与所有基线保持相同总预算。

不能只给 F 增加观测量。

### **C. Predictable Betting：这是我最推荐的数学路线**

设：

$$
E_b(\lambda_b)
$$

是第 $b$ 个 batch 的 e-factor。

如果：

$$
\lambda_b\in\mathcal F_{b-1}
$$

并且对所有 $P\in H_0$：

$$
\mathbb E_P[E_b(\lambda_b)\mid\mathcal F_{b-1}]
\le1
$$

那么：

$$
M_n=
\prod_{b=1}^nE_b(\lambda_b)
$$

仍然是非负 supermartingale。

因此可以使用 Ville's inequality：

$$
P_{H_0}
\left(
\sup_n M_n\ge\frac1\alpha
\right)
\le\alpha
$$

这正好允许系统根据过去数据调整 betting 参数，同时保留 anytime validity。

但我不建议把多个 e-process 结果直接相加后仍然声称它们具有相同的检验性质。

对于三种 scope 和多个先验，必须预先定义：

- 每个理论–作用域的风险预算；
- 跨 scope 的多重性控制；
- 共同证据是否被重复使用；
- 诊断触发和正式拒绝是否分离。

尤其是最后一点：

**Stage 2 诊断不是第二次独立证据检验。**

不能在同一批数据上先挑选最有利的原因，再把同一数据作为独立确认。

### **2.3 我建议的 KG2 v2 架构**

**Sequential Diagnosis v2**

**Layer 1：Past-only Calibration**

只用过去数据估计噪声、污染率和 betting 参数。

**Layer 2：Predictable Composite E-Process**

每个理论–作用域使用独立证据流，控制总体误释放概率。

**Layer 3：Observable Conflict Diagnosis**

Bug、映射错误、测量偏差、scope exceedance、真实反驳。

**Layer 4：Scope-local Release**

只释放通过独立统计门禁的理论–作用域，不释放整个理论。

## **2.4 我建议的 v2 功效目标**

可以将以下指标作为新的预注册工程目标：

| 指标 | v1 | v2 目标 |
| --- | --- | --- |
| Rejection Recall | 7.05% | ≥70% |
| False Revision | 0% | ≤5% |
| Recovery | 0.388 | 不低于最强单侧基线 |
| Historical Preservation | 0.554 | ≥0.60 |

但有一个统计细节：

False Revision 的总体上界不能只看样本比例。

例如，在 288 个有效先验样本中，0 次错误释放，并不意味着真实错误率已经被证明为零。

应该报告单侧置信上界，或者直接使用序贯风险保证。

同样，Rejection Recall 的 70% 必须同时报告对应的置信区间。

**我的裁决：KG2 不应该通过放松统计门槛修复，而应该通过提高诊断样本效率、改善可预测 betting 和减少不必要的资源分流修复。**

# **三、B0：8 个观测拟合三作用域非线性模型，应该怎样修复？**

这里的根因相当清楚。

当前 F 的 B0 分支：

- 独立 RNG；
- 独立预算；
- 独立候选拟合；
- 不接受主分支的约束；
- 使用独立数据进行探索。

这些设计本身正确。

真正的问题是：

**B0 被要求在非常小的数据预算内，独立完成一个过于复杂的三作用域非线性模型识别任务。**

它获得 8 个观测，平均每个 scope 只有约 2.7 个点。

在这种条件下：

$$
\text{Three-scope nonlinear identification}
$$

本来就不应该期待稳定结果。

更糟糕的是，当前 B0 分支还被用于竞争最终验证。

它可能在局部数据上选出一个很差的模型，然后因为主分支被错误先验锁定，最终反而赢得选择。

## **3.1 我支持方案 A，但需要明确它不破坏隔离**

方案 A：

> B0 与 main 出现显著差异，触发 main 对相应 scope 进行定向审计。

推荐

它可以保留 B0 的独立性。

流程：

1. B0 在独立 RNG 下探索；
2. 形成候选机制结构；
3. 在独立保留证据上发现与 main 的预测差异；
4. 只将差异位置作为诊断目标；
5. main 使用自己的独立观测检验该区域；
6. 只有 main 的序贯检验和冲突诊断均通过，才释放对应理论约束。

这里有一个非常重要的边界：

**B0 可以提供诊断线索，但不能直接提供理论失效的统计证据。**

否则就会把一个独立探索分支产生的候选结构，变成另一个分支释放理论约束的直接依据。

这会导致错误的证据循环。

## **3.2 方案 B：允许 B0 结构进入 main refit，但必须严格区分结构来源与证据来源**

有条件采用

我不认为 A+B 必然破坏隔离。

因为候选结构和实验观测本来就是不同的对象。

可以允许：

$$
m_{B_0}
\rightarrow
\text{Main Candidate Registry}
$$

但必须：

- 保留候选结构的 B0 来源标签；
- main 使用自己的数据重新拟合参数；
- 不把 B0 的拟合参数当成 main 的已验证参数；
- 重新计算完整验证成本；
- 使用没有参与候选生成、模型筛选和参数拟合的独立确认数据。

但是，当前代码中的 `val_obs` 是所有 arm 共同使用的验证集。

它已经被用于候选选择。

因此，不能再把同一批 `val_obs` 当成新候选的独立最终确认集。

这会产生 winner's curse 和 selection bias。

我建议把验证分成：

| 数据集 | 用途 |
| --- | --- |
| Main training | 主分支拟合 |
| B0 exploration | 独立探索 |
| Selection validation | 比较冻结候选 |
| Final confirmation | 对胜出候选进行独立确认 |

如果预算不足，就减少候选数量，而不是重复使用同一验证集。

## **3.3 还有一个更重要的设计：B0 应该发现结构，而不是独立完成全模型**

这是我建议的架构修改。

B0 不应该把目标定义成：

$$
\arg\min_m L(m;D_{B_0})
$$

而应该更接近：

$$
\arg\max_{\Delta m}
\text{Structural Novelty}
+
\text{Predictive Disagreement}
$$

例如，它发现：

- 旧模型缺少某个交互项；
- 某个 scope 可能存在非线性；
- 旧模型的对称性假设可能不成立；
- 某个变量可能存在延迟反馈。

这些结构提案再交给 main 进行数据充足的验证和拟合。

这样 B0 的预算才被用于最有价值的事情：

**寻找主分支没有考虑过的解释，而不是用 8 个点和主分支竞争完整模型。**

## **3.4 还有一个当前评估指标的 P1 问题**

`metrics_and_gates.py` 将：

Python

```
unconstrained_fallback = (
    hyp.origin == "b0_explore"
    and hyp.revision_op is None
)
```

用于将某些 B0 产生的成功反事实模型的 `counterfactual_adapted` 归零。

这个判据有明显的概念错误。

是否成功适应反事实世界，应由模型在独立隐藏测试数据上的预测表现和实际机制变化判断。

不能因为它没有使用指定的 RevisionOperator，就认定它没有适应。

但是，也不能简单把所有 B0 成功都记为 Hegelian Aufhebung。

应该分成两个指标：

- `counterfactual_model_adaptation`；
- `dialectical_revision_adaptation`。

第一个评估新模型是否适应反事实世界。

第二个评估系统是否真正执行了可审计的理论修订操作。

这样才能避免指标把不同机制混成一件事。

**我的裁决：A 必须实施，B 可以作为独立候选通道实施，但 B0 的参数、训练结果和验证证据不能绕过 main 的重新拟合及独立确认。**

# **四、KG3 / KG4：扩大假设空间，是否会变成刻意削弱 Pure Data？**

我的答案是：

**可以扩大到 80–150 个候选机制，但不能仅仅为了让 A 无法穷举而扩大。**

这两个理由看起来相似，科学意义却完全不同。

## **4.1 当前 13 个候选的微世界，确实无法检验 Expert Grammar 的搜索价值**

实验报告给出的数据：

| Arm | 平均 evals |
| --- | --- |
| A Pure Data | 27.6 |
| B Formula RAG | 27.6 |
| D Expert Grammar | 27.5 |

而最大预算为 100。

这意味着 A、B、D 都可以基本穷举整个候选库。

在这种条件下，Expert Grammar 没有多少机会展现其搜索空间压缩优势。

但这里还有一个更严重的问题：

**如果 Pure Data 已经可以穷举所有候选，Expert Grammar 即使完全没有价值，也可能获得相同的最终发现率。**

因此 KG3 不能再只比较最终预测准确率。

它应该研究：

$$
\text{Search Efficiency}
$$

而不是仅仅研究：

$$
\text{Final Discovery Accuracy}
$$

## **4.2 80–150 个候选机制是否合理？**

我支持。

但建议不要把候选库固定成 80–150 个人工手写的完整公式。

而应该从原始机制原语生成组合空间：

$$
\mathcal H=
\bigcup_{r=2}^{4}
\mathcal H_r
$$

例如：

- 变量交互；
- 守恒项；
- 阻尼项；
- 非线性反馈；
- 延迟机制；
- 乘法耦合；
- 饱和项；
- 分段机制。

每个候选必须满足预先规定的语法和物理合法性。

然后生成：

$$
|\mathcal H| \approx 80\text{–}150
$$

这里我特别强调：

**候选生成必须 label-blind。**

不能让系统在组合过程中看到测试世界的隐藏真值，然后把正确机制偷偷加入候选池。

这点当前代码的动态三原语合成已经有了较好的基础，v2 应当继承。

## **4.3 max_evals=36 或 48，是否合理？**

我建议第一版选择：

$$
\text{max\_evals}=48
$$

理由：

- 当前 100 次预算明显过大；
- 48 可以形成真实的搜索竞争；
- 又不会让搜索预算小到所有方法都无法发现机制；
- 可以保留 B0 的独立候选探索预算。

但必须做到：

| 项目 | 要求 |
| --- | --- |
| A Pure Data | 获得完整 48 次公平搜索预算 |
| B Formula RAG | 同样 48 次 |
| D Expert Grammar | 同样 48 次 |
| E Expert Trajectory | 同样 48 次 |
| F Full | 总计 48 次，包含 B0 |
| F-minus | 同样 48 次，包含 B0 |

不能把 F 的 48 次预算理解成 main 48 + B0 额外 12。

B0 必须从总预算中划出。

## **4.4 但是，不能把 A 降级成随机搜索**

这是我最担心的地方。

如果 A Pure Data 使用随机穷举，而 D Expert Grammar 使用高质量组合搜索，D 很容易获胜。

但这个结果不能证明专家文法有效。

我建议 A 至少使用一个强数据驱动搜索算法：

1. 先拟合基础模型；
2. 分析残差结构；
3. 识别未解释的模式；
4. 按残差相关性生成候选原语；
5. 进行逐步组合搜索；
6. 通过 BIC 或独立验证选择候选。

而 D 则使用：

1. 人类专家结构文法；
2. 生成候选排序；
3. 组合候选；
4. 预测性验证；
5. 允许残差反驳专家文法。

这样才能真正比较：

$$
\text{Data-driven Search}
\quad\text{vs.}\quad
\text{Expert-guided Search}
$$

而不是比较强搜索与弱搜索。

## **4.5 KG3 需要增加两个指标**

除了最终发现率，还应该增加：

$$
\text{Candidate Efficiency}
=
\frac{
\text{Validated Discoveries}
}{
\text{Candidate Evaluations}
}
$$

以及：

$$
\text{Search Compression}
=
\frac{
|\mathcal H|
}{
N_{\mathrm{evaluated}}
}
$$

但 Search Compression 高不代表科学发现更好。

必须同时报告：

- 正确机制的覆盖率；
- 错误候选的排除率；
- 搜索成本；
- 独立验证结果。

另外，建议在不同空间规模上测试：

$$
|\mathcal H|
\in\{13,48,96,192\}
$$

这样可以观察专家文法的优势是否随着搜索空间扩大而出现，而不是只在某个精心选择的规模上成立。

## **4.6 KG4：当前 F 和 F-minus 的零差异，是一个比低 Rejection Recall 更严重的问题**

当前：

$$
\Delta_{\mathrm{CF}}(F,F^{-})=0
$$

而且 288 个配对比较完全相同。

报告还发现：

- Aufhebung 只在 4.1% 的 F 运行中触发；
- 即使触发，也先运行通用 empirical candidate screen；
- 小候选库中的正确机制已经被 generic screen 找到；
- 因此 `propose_trajectory_revisions` 实际上没有发挥作用。

这意味着：

**当前实验并没有真正测出 Expert Trajectory 的边际价值。**

不是说科学史策略一定没有用。

而是说它在当前执行路径中没有真正承担决定性的搜索职责。

我建议 v2 修改为：

**KG4 v2：Trajectory-Causal Ablation**

1. 先冻结当前理论节点与已知候选池。
2. 让系统观察一个反事实异常。
3. F 使用历史修订策略选择修订算子。
4. F-minus 只能使用数据残差驱动的通用修订策略。
5. 两组使用相同的候选机制库、搜索预算和验证预算。
6. 评估两组在未知机制下的预测误差和修订正确率。
7. 额外记录实际执行的 RevisionOperator 和理论谱系变化。

必须确保修订策略真正位于因果路径上

此外，历史修订轨迹不能包含测试世界最终正确理论的直接答案。

例如：

如果测试世界是一个新的非线性阻尼机制，那么训练轨迹可以包含：

- 引入隐藏变量；
- 缩小适用范围；
- 打破对称性；
- 引入延迟项；

但不能直接包含这个测试世界最终的正确公式。

否则仍然是记忆泄漏。

## **4.7 我建议 KG3 和 KG4 的最终门禁**

| Gate | v2 最低要求 |
| --- | --- |
| KG3-A Formula Stripped | D 不依赖公式文本和理论名称 |
| KG3-C Unseen Composition | 对未见组合保持正向独立发现增益 |
| KG3 Search Scaling | 在空间扩大时显示可测量的搜索效率优势 |
| KG4 Counterfactual | F 优于 F-minus，且 False Revision 不增加超过预设容忍范围 |
| KG4 Operator Execution | 每次理论修订都必须有真实执行记录 |

我的裁决：

- 扩大候选空间：**批准**。
- 降低所有组共同搜索预算：**批准**。
- 弱化 A Pure Data：**禁止**。
- 仅凭 F 的最终预测表现证明科学史 IRL：**禁止**。

# **五、比四个根因更重要的发现：当前 v1 还有一个基础评估缺陷**

这一点我认为必须在 v2 开始前修复。

当前所有七组的 Certification FAR 都接近 31%。

而报告明确指出：

`val_obs` 与训练观测来自相同的偏置信息条件。

例如在 LH/LL 下，训练和验证可能都偏向同一个已覆盖区域。

这样会产生：

$$
\text{Biased Training}
+
\text{Biased Validation}
\rightarrow
\text{False Scientific Confidence}
$$

这不只是一个数据集问题，而是当前 Certification 机制的结构性缺陷。

我建议将验证体系拆成三个独立层次：

| 验证层 | 任务 |
| --- | --- |
| Local Validation | 当前观测区域的预测准确性 |
| Scope Validation | 各个作用域的机制正确性 |
| Global OOD Confirmation | 未参与模型选择的完整领域验证 |

特别是：

**一个模型不能因为在自己主要采集数据的区域表现好，就被认定为发现了全域规律。**

v2 的所有算法组必须使用同一份预先冻结的验证协议。

并且要分别报告：

$$
\mathrm{FAR}_{\mathrm{local}},
\quad
\mathrm{FAR}_{\mathrm{scope}},
\quad
\mathrm{FAR}_{\mathrm{global}}
$$

如果某个微世界的验证集在特定条件下不能提供充分的独立覆盖，就应该报告不可认证，而不是给出一个看起来很漂亮的全局准确率。

这也意味着原先的四本保证账本必须再明确职责：

- Retention：没有丢掉真正有价值的理论；
- Discovery：找到了新理论；
- Certification：证明了理论在声明范围内有效；
- Recovery：错误理论存在时仍能重新发现。

这四本账不能相互补偿。

例如，高 Retention 不能弥补高 Certification FAR。

# **六、我建议的 v2 完整架构修改**

这次实验后，我不建议再沿用 v1 的「一个 MetaScheduler 同时调节所有东西」的设计。

我建议将 v2 拆成四个相互独立、但通过明确接口连接的控制层。

## **CAD-RSI v2：Regime-Aware Scientific Discovery**

**Layer 1 — Information Diagnosis**

输入三个正交维度：

$$
(q_{\mathrm{sel}},q_{\mathrm{fid}},q_{\mathrm{id}})
$$

识别数据偏置、测量可靠性和结构可辨识性。

输出：当前信息状态与不确定性

**Layer 2 — Dual Growth Operators**

$$
\mathcal G^\uparrow,\quad\mathcal G^\downarrow
$$

- 专家文法与数据驱动构造；
- Scope-conditioned theory constraints；
- 独立 B0 结构探索。

输出：候选理论、约束和作用域分歧

**Layer 3 — Sequential Conflict Resolution**

- Predictable composite e-process；
- 三阶段冲突诊断；
- 局部理论释放；
- 独立验证。

输出：经审计的理论有效性状态

**Layer 4 — Regime-Aware Meta-Control**

决定：

- Construct；
- Exclude；
- Bidirectional；
- Explore；
- Abstain。

依据独立收益和证据不确定性调度，而不是固定调用双端模式

更新 Hegel 活体理论树及其历史证据账本

这套设计有一个重要变化：

**MetaScheduler 不再负责弥补所有底层算法的不足。**

它只负责在已经具有明确统计和成本定义的操作之间选择。

例如：

- 不应该由 scheduler 决定一个统计上无效的 e-process 是否可以释放理论；
- 不应该由 scheduler 决定一个未经独立验证的 B0 候选是否成为科学事实；
- 不应该由 scheduler 将低质量文献直接提升为硬约束。

它只能在已经满足各自契约的操作之间分配预算。

这会大幅降低 v2 的理论复杂度。

# **七、v2 是否应该继续叫 CAD-RSI？论文应该怎样定位？**

我的建议是保留 CAD-RSI，但改变它的核心主张。

v1 的主张接近：

> Bidirectional constructive and admissibility operators jointly improve recursive scientific discovery.

这个主张被当前总体 Kill Gate 否定了。

v2 应改为：

> The value of constructive–admissibility coupling depends on the information regime, structural identifiability, and the reliability of external theories. A recursive scientific discovery system must learn when to construct, exclude, coordinate both, or preserve independent exploration.

中文：

构造与可容许性约束的协同价值，取决于信息状态、结构可辨识性和外部理论的可靠程度。递归科学发现系统必须能够学习何时构造、何时排除、何时双端协作，以及何时保留独立探索。

这是一个更强、也更诚实的研究问题。

但我暂时不建议立即把论文改成「Regime-Aware CAD-RSI」并开始写作。

原因是：

**目前还没有独立实验确认这个相区规律。**

我们现在有的是：

- 一轮完整的 10,080 次实验；
- 一组很有价值的相区异质性信号；
- 一套可以定位的算法瓶颈；
- 一套明确的下一轮实验计划。

这足以支持 v2 研究立项，不足以支持顶会论文的核心科学主张。

## **7.1 我建议 v2 只保留三个真正有价值的研究贡献**

| 贡献 | 是否保留 | 证明方式 |
| --- | --- | --- |
| Regime-conditioned dual growth | 核心 | 新独立相图实验 |
| Safe theory revision | 核心 | 序贯统计保证 + 错误先验实验 |
| Human expert structure transfer | 核心但待验证 | Formula-stripped + unseen composition |

不要在 v2 同时声称：

- 人类哲学知识首次进入 RSI；
- 科学史 IRL 首次学习辩证策略；
- Gibbs 对偶首次用于科学发现；
- 双向演化普遍提高发现效率；
- B0 保证科学发现不退化；
- MetaScheduler 学会最优认识论策略。

这些主张现在没有足够证据。

尤其是 Gibbs 优化本身，属于合理的内层求解技术，不应该被包装成论文最主要的数学创新。

## **7.2 需要增加一个新的理论问题：相区识别本身的泛化**

这是当前实验暴露出来、但之前没有真正解决的问题。

假设：

$$
r=(q_{\mathrm{sel}},q_{\mathrm{fid}},q_{\mathrm{id}},
q_{\mathrm{prior}})
$$

表示一个科学发现任务的信息状态。

我们希望学习：

$$
\pi^*(r)
\in
\{
\uparrow,\downarrow,\leftrightarrow,B_0,\mathrm{abstain}
\}
$$

但不能只在已经看到的四个信息条件 HH、HL、LH、LL 上记住答案。

需要测试：

- 连续变化的信息质量；
- 未见过的质量组合；
- 作用域数量变化；
- 先验错误程度变化；
- 候选空间大小变化。

最终应该研究：

$$
\text{How well does }\pi(r)
\text{ generalize to unseen regimes?}
$$

如果 MetaScheduler 只是记住：

- LH/LL 就用 F；
- HH/HL 就用 A；

那么它不是一个元调度器，而是一个四格 lookup table。

这也是 v2 必须加入的反记忆测试。

# **八、我建议的下一轮研发顺序**

不要同时修复所有代码。

我建议按科学因果关系排序。

## **CAD-RSI v2 分阶段执行计划**

1. **Phase 1：统计与基准修复**
  P0
    - 核对 LOW/HIGH $q_{\mathrm{sel}}$ 的独立统计单位；
  - 重新计算 cluster bootstrap；
  - 修复 biased validation；
  - 拆分 local / scope / global certification；
  - 冻结统计协议。
  完成标准：原始 v1 结果保持不变，v2 的统计协议可以独立复现。
2. **Phase 2：KG2 与 B0 修复**
  P0
    - 实现 predictable betting；
  - 验证 $m=2,3,4$ 的 composite-null 有效性；
  - 修复 scheduler 的尺度不一致；
  - B0 改为结构探索；
  - main 独立诊断和重新拟合。
  完成标准：错误理论拒绝能力提升，FalseRev 保持在预注册上限内。
3. **Phase 3：KG3 / KG4 非退化基准**
  P1
    - 80–150 个 label-blind 组合候选；
  - 共同 48 evals；
  - 加强 A 的残差驱动搜索；
  - 确保 F 与 F-minus 的修订策略真正不同；
  - 加入未见组合和反事实机制。
  完成标准：能够测出 Expert Grammar 与 Expert Trajectory 的真实边际价值。
4. **Phase 4：独立确认相区规律**
  P1
    - 增加独立微世界；
  - 增加独立机制族；
  - 扩展连续信息质量；
  - 冻结 MetaScheduler；
  - 使用未见相区进行确认。
  完成标准：双向协作的优势区域可以跨世界、跨机制复现。
5. **Phase 5：最终理论与论文**
  P2
    - Theorem 1：错误先验下的探索保留；
  - Theorem 2：局部理论失效的序贯识别；
  - 相区决策理论；
  - 实验和代码封存；
  - 才进入论文写作。
  完成标准：数学保证与实验主张完全对应。

## **8.1 v2 还应该增加哪些实验预算？**

我建议不要立即把全部预算提高到 96。

先做一个更小的消融实验，专门研究预算分配。

| 实验 | 观测预算 | B0 | 目的 |
| --- | --- | --- | --- |
| V2-A | 48 | 25% | 与 v1 对齐 |
| V2-B | 72 | 25% | 检验诊断样本饥饿 |
| V2-C | 72 | 15% | 检验 B0 资源效率 |
| V2-D | 72 | 25% | 检验预算与独立探索的交互 |

所有组的基线必须同样增加预算。

这里不允许只增加 F 的预算。

先用这些实验确认：

- Rejection Recall 是否确实受到样本预算限制；
- B0 是否因为数据过少而失去作用；
- 双向协作是否在更多预算下出现净收益；
- 额外成本是否超过发现收益。

如果 72 预算仍然无法让 F 超越最强单侧基线，就不应该继续用增加预算来挽救它。

# **九、五个核心问题的最终裁决表**

| 问题 | 我的最终裁决 | 下一步 |
| --- | --- | --- |
| 1. Go / Pivot / Kill | Regime-Pivot | v1 保持 KILL，v2 有条件立项 |
| 2. E-Process 功效 | 保留有效性，提升功效 | Predictable betting + 预算重分配 |
| 3. B0 碎片化 | 保留隔离，改变职责 | A 必须，B 有条件 |
| 4. 搜索空间饱和 | 扩大组合空间 | 48 evals、强 A 基线、label-blind |
| 5. 双模型收敛 | 尚未达到论文阶段 | 先完成 P0 修复和独立确认 |

# **十、我对当前结果最重要的三个科学判断**

最后，我想把注意力从具体代码问题重新拉回研究本身。

### **判断一：目前没有证明双向演化比单向演化更强**

总体：

$$
\Delta_{\mathrm{Discovery/Cost}}\approx0
$$

$$
p_{\mathrm{KG1}}=0.9461
$$

F 的优势并没有在总体上得到确认。

因此，v1 的普遍性主张必须停止。

### **判断二：目前也没有证明人类 Expert Trajectory 是可迁移的辩证策略**

F 与 F-minus 的差异：

$$
0
$$

这意味着科学史轨迹在当前实现中没有表现出可测量的边际贡献。

但这不是对科学史 IRL 的最终否定。

它只是说明目前的实验实现没有成功测试它。

下一轮必须先证明轨迹策略真正改变了修订决策，而不是先运行一个通用搜索程序把正确候选找出来。

### **判断三：最有希望的突破可能不是更强的双向优化，而是学会识别什么时候不应该双向优化**

这点我认为非常重要。

假设系统能够估计：

$$
\widehat{\Delta}_{\leftrightarrow}(r)
=
\text{双端策略相对最佳单端策略的预期净收益}
$$

那么真正的目标应该是：

$$
\pi_t=
\begin{cases}
\leftrightarrow,&
\widehat{\Delta}_{\leftrightarrow}(r_t)>0
\text{ 且证据充分}\\
\uparrow,&
\text{构造端占优}\\
\downarrow,&
\text{排除端占优}\\
B_0,&
\text{理论不确定或存在封闭风险}\\
\mathrm{abstain},&
\text{无法可靠判断}
\end{cases}
$$

这里的重点是：

**双向演化只是一个可选的认识论操作，不是系统必须始终执行的默认架构。**

我认为这比「双端永远相互促进」更接近你最初的黑格尔思想。

# **十一、最终 Dual-Model Convergence Declaration**

## **Independent Scientific Convergence**

**P0**

3 项

1. v1 的四个预注册 Kill Gates 全部失败，不能进入论文阶段。
2. LOW/HIGH $q_{\mathrm{sel}}$ subgroup 的独立统计单位和 cluster uncertainty 尚需核验，不能直接将 720 cells 解释为 720 个独立实验。
3. Certification FAR 约 30%–33%，现有验证体系不足以支持可靠的全域科学认证。

**P1**

6 项

1. MetaScheduler 83.5% abstain，双向协作实际触发率极低。
2. Composite-null E-Process 在现有预算下功效严重不足。
3. B0 观测不足以稳定拟合三作用域非线性机制。
4. KG3 候选空间饱和，无法识别 Expert Grammar 的真实搜索收益。
5. KG4 中 F 与 F-minus 的策略消融退化。
6. B0 的 Counterfactual Adapt 评估规则错误地混淆了无约束模型成功和辩证修订成功。

**P2**

4 项

1. 缺少跨微世界的独立确认。
2. 缺少连续信息质量下的相区泛化。
3. 需要拆分 Local / Scope / Global Certification。
4. 需要增加搜索空间规模与计算效率的联合分析。

**战略状态**

| 字段 | 裁决 |
| --- | --- |
| `new_direction_proposed` | `yes` |
| `disagreement_status` | `minor` |
| `goal_achieved` | `no` |
| `verdict` | `strategic_fork` |

这里的 P0/P1/P2 是本轮独立战略审查的严重度分类，不代表已经通过 Codex 确认的代码缺陷数量。

标准 YAML：

YAML

```
dual_model_convergence:
  project: "CAD-RSI Paper 2"
  frozen_code_commit: "eeac4cc877d7f1130bae29451e4cdb684ecff4cf"
  sealed_results_commit: "229cf69eaa5f8d1e577b45a95cd4ce7da11cb7a4"

  integrity:
    status: PASS
    runs: 10080
    provenance_violations: 0
    tests: "91/91"
    fit_ledger: "2612/2612"

  original_v1_kill_gates:
    KG1: KILL
    KG2: KILL
    KG3: KILL
    KG4: KILL
    overall: KILL

  review_severity:
    P0: 3
    P1: 6
    P2: 4

  scientific_assessment:
    bidirectional_universal_superiority: NOT_SUPPORTED
    low_qsel_phase_reversal: PROMISING_UNCONFIRMED
    expert_grammar_transfer: NOT_ESTABLISHED
    expert_trajectory_transfer: NOT_ESTABLISHED
    sequential_revision_power: INSUFFICIENT
    certification_reliability: INSUFFICIENT

  strategic_decision:
    new_direction_proposed: yes
    direction: "Regime-Conditioned CAD-RSI"
    v1_paper_ready: false
    v2_research_authorized: true
    v2_confirmation_required: true
    disagreement_status: minor
    goal_achieved: no
    verdict: strategic_fork
```

# **十二、最后的科研建议：不要让 v2 变成一次更昂贵的自我救赎**

我希望特别强调这一点。

这次 10,080 次实验最值得珍惜的地方，是你们没有因为系统表现不好，就把失败的门禁偷偷修改成通过。

这比某一个正向实验结果更重要。

现在要避免的是另一种相反的错误：

**看到 LOW**$q_{\mathrm{sel}}$**的 +51% 后，开始围绕这个区域重新设计所有实验，最后把 CAD-RSI 做成一个只在某类精心挑选的环境中获胜的系统。**

我建议 v2 必须预先冻结三件事：

1. LOW/HIGH 相区的定义和连续边界，不允许观察结果后重新划分；
2. 最强单侧基线的选择规则；
3. 所有 Kill Gates 的统计单位、效应阈值和多重性控制。

另外，v2 应当保留 v1 的原始数据、原始代码、原始 Kill 判决，绝不覆盖。

## **我最终只批准三个下一步任务**

第一优先级

**重新核验 Phase Reversal 的统计有效性**

先确认 +51% 是否在正确的 cluster-level 推断下仍然成立。若不成立，Regime-Pivot 的主要实证依据就要重新评估。

第二优先级

**修复 KG2 与 B0**

让系统真正能够发现错误理论，同时不误杀有效理论。不能以降低 FalseRev 的方式牺牲所有拒绝能力，也不能以提高 RejRecall 的方式破坏序贯保证。

第三优先级

**让 KG3 / KG4 成为真实的结构泛化实验**

扩大机制空间、加强纯数据基线、确保科学史策略真正进入因果路径。

**我的最终意见：保留 Paper 2，冻结 v1 的 KILL 结果，启动 Regime-Pivot v2。现在不应写论文，也不应立即扩展真实科学文献库。**

如果 v2 能在独立世界中再次发现相区反转，能正确拒绝错误理论，又能证明 Expert Grammar 或 Expert Trajectory 至少有一项产生独立增量，那么 CAD-RSI 就开始具备一篇真正有说服力的顶会论文的基础。

如果不能，我们就应该进一步收缩理论主张，而不是继续增加模块。

这次我最愿意保留的一句话是：

> **A scientific RSI should not be committed to dual growth. It should learn when dual growth is worth its cost, when one-sided reasoning is sufficient, and when neither direction is justified by the available evidence.**

科学发现系统不应该信仰双向演化。它应该学会判断，什么时候双向演化值得付出成本，什么时候单向推理已经足够，以及什么时候现有证据根本不足以支持任何一端。

这才是我认为 CAD-RSI v2 真正值得追求的方向。
