# R127 · 撤回分解与结构必要性 / Withdrawal factorization

**RR 结论**　冻结模型、沿用实际路线且仅允许三条旧规则时，普通组有 4 个单次撤回组必须看回票才可选规则，但每折都能固定走 external 并跨撤回查一张表。安慰组逐状态均能预选规则，合并后 4 个前缀组无共同规则，software_engineering 折两条固定路线均失败。重训也会让相同六票得出相反答案，无法单独解释全部分歧。

## 1　冻结决策 / Decisions before the R90 join

每面板 6 折、100 题、96 个状态。mask_only 只遮评价票，train_only 仅删训练行、遮其余训练行中的该分量并重拟合，joint 两者兼做。缺票和失配都记 ?，平票记 0，不补位。P/R 分别按前缀或前缀加回票拟合，双字母依次指定选择方向和终裁的模型。

**严格折内目标隔离 / Strict fold-local target isolation**　六折交叉拟合中，每折训练源与本折留出目标的关联分量重叠数均为 0。Stage 1 校验共享的 `judgments.json`，R89 读取整个文件并只解码当前折允许的训练票。一折留出的题目在其他折可作训练源，因此没有对该档案实施全局禁读。R91 和 R117 模块均未导入。三组视图、路由、答案、模型标识及结构检验序列化后，只有 Stage 1 摘要与预设值一致，才打开并校验 R90 `real.json` 以计算历史得分。

每面板 474 个有效折撤回，其余沿用 intact。joint 与 R119 稀疏文件逐字节一致，普通/安慰分别 498/966 个变更行，展开后 19,200 行 × 15 臂，**288,000 项零差异**。

每格按 **逐状态 A/少数/B → 折内合并 A/少数/B · C 本地/外部/失败折** 排列。A 数同前缀异答组，少数是各组较少一方人数之和。B 数实际回票下 parent、strict、vote 兼容集交为空的组。C 数两种固定路线各自冲突的 (前缀, 回票) 键及两路均失败的折。所有检验均含 intact。

|面板|臂|mask_only|train_only|joint|
|---|---|---|---|---|
|base|RR|5/7/4 → 6/26/5 · 6/0/0|0/0/0 → 2/19/2 · 2/2/2|6/8/4 → 13/68/11 · 5/7/4|
|base|PR|4/6/4 → 3/14/2 · 3/0/0|0/0/0 → 0/0/0 · 0/0/0|6/8/4 → 11/41/9 · 3/5/2|
|base|RP|1/2/0 → 2/4/0 · 0/1/0|2/2/0 → 2/17/2 · 3/3/2|2/2/0 → 9/32/3 · 4/2/2|
|base|PP|2/3/0 → 3/6/0 · 0/2/0|2/2/0 → 2/14/0 · 3/3/2|2/2/0 → 9/30/2 · 4/2/2|
|base|sharedR|2/4/2 → 4/16/4 · 4/0/0|0/0/0 → 2/22/2 · 2/2/2|4/6/2 → 8/53/6 · 4/6/2|
|base|sharedP|2/3/0 → 3/6/0 · 0/2/0|2/2/0 → 2/14/2 · 3/3/2|2/2/0 → 10/38/2 · 4/3/2|
|base|localR|0/0/0 → 1/1/0 · 0/0/0|0/0/0 → 0/0/0 · 0/0/0|4/6/0 → 10/35/2 · 0/7/0|
|base|externalR|5/7/4 → 6/26/6 · 6/0/0|0/0/0 → 2/19/2 · 2/2/2|4/6/4 → 4/40/4 · 5/2/2|
|base|localP|4/7/0 → 4/13/0 · 0/4/0|0/0/0 → 0/0/0 · 0/0/0|4/6/0 → 10/35/2 · 0/7/0|
|base|externalP|0/0/0 → 0/0/0 · 0/0/0|3/4/0 → 3/20/3 · 4/4/3|0/0/0 → 9/31/3 · 4/2/2|
|placebo|RR|97/100/0 → 9/121/4 · 4/4/1|92/92/1 → 7/145/7 · 7/8/5|97/100/4 → 16/155/13 · 12/5/4|
|placebo|PR|97/100/0 → 9/122/3 · 3/5/1|92/92/0 → 6/143/6 · 6/7/5|97/98/3 → 16/144/13 · 10/2/2|
|placebo|RP|186/372/0 → 7/399/0 · 3/3/1|180/362/0 → 9/424/9 · 10/11/6|180/359/0 → 19/432/17 · 13/7/5|
|placebo|PP|186/372/0 → 8/401/0 · 3/4/1|181/363/0 → 9/419/9 · 10/11/6|181/360/0 → 19/425/17 · 12/7/5|
|placebo|sharedR|6/7/0 → 8/22/4 · 5/2/0|13/13/1 → 7/67/7 · 7/8/5|20/23/4 → 12/79/11 · 13/7/4|
|placebo|sharedP|94/96/0 → 7/119/0 · 2/4/0|100/114/0 → 9/171/9 · 9/10/6|98/113/0 → 18/170/13 · 10/7/5|
|placebo|localR|95/95/0 → 6/114/2 · 0/5/0|93/93/1 → 7/144/7 · 7/8/5|97/99/4 → 15/142/12 · 9/4/3|
|placebo|externalR|4/7/1 → 8/17/6 · 7/0/0|1/1/0 → 1/3/1 · 1/1/1|3/4/0 → 5/11/3 · 5/1/1|
|placebo|localP|93/94/0 → 5/114/0 · 0/4/0|90/90/0 → 7/131/7 · 8/9/5|90/90/0 → 16/141/13 · 7/5/4|
|placebo|externalP|93/278/0 → 5/291/0 · 3/0/0|94/276/0 → 7/327/7 · 7/8/6|91/270/0 → 17/340/8 · 11/7/5|

### RR 改答与交互 / Matched answer changes

每个面板按题目和撤回分量配对，共 **9,500 对**。下表统计 RR 相对 intact 的改答次数，无论改答后是否正确。joint-only 是仅在联合处理时改答的子集，两个单独处理的效果不能直接相加。

|Panel|mask_only|train_only|joint|joint-only|
|---|---:|---:|---:|---:|
|Base|67|19|66|8|
|Placebo|104|49|68|7|

三位依次表示 mask_only、train_only、joint 相对 intact 是否改答。

|面板|000|001|010|011|100|101|110|111|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|base|9406|8|0|19|28|39|0|0|
|placebo|9366|7|0|23|40|38|26|0|

### RR 的冲突归因与跨折检验

按固定路线分别枚举每个冲突键内所有负答 × 正答对，再合计两路。相同全视图的冲突会在两路各计一次。重复状态会放大冲突对数，不能据此推断训练漂移占主导。下表前四列只在折内计数。跨折列改用六折共用一张表，数字为本地/外部冲突键数。

主归因 `pairs` 比较各臂的**可执行策略**。按 `PAIRS` 顺序，对全部 16 个前缀记录实际路线和 16 个回票对应的规则编号（parent、strict、vote），包含未见值的默认规则。前缀和回票给定后，规则唯一决定答案。双字母臂用首字母选路、次字母在该路选规则。共享路线臂和固定路线臂各用自身的分支。训练胜数、样本量与未执行分支不影响此标识。隐路与策略同时变化只表明两者都不同，不能单独识别各自的因果效应。

|面板|处理|六票同、模型同|六票同、模型异|隐路异、模型同|隐路异、模型异|跨折 intact|跨折全量|
|---|---|---:|---:|---:|---:|---:|---:|
|base|mask_only|0|0|9195|0|2/1|6/2|
|base|train_only|0|8926|0|0|2/1|2/1|
|base|joint|0|8338|749|8814|2/1|10/8|
|placebo|mask_only|0|0|5001|0|1/2|3/6|
|placebo|train_only|0|18322|7|3905|1/2|4/5|
|placebo|joint|0|2938|1097|5711|1/2|9/12|

### RR 来源对照 / Provenance checks

`pairs_by_deletion_provenance` 按（折，实际删除的训练分量）分组，冻结拟合及无效删除均记 intact。`pairs_by_full_pr_fit` 比较完整 P+R 拟合，包括所有分支、样本量和胜数。不同删除可得到相同拟合，不同拟合也可执行相同策略。`stage1.model_identities[面板][折][model]` 保存各臂的 `executable_sha256` 和完整拟合的 `full_pr_fit_sha256`，其中 `model` 沿用决策记录中的实际删除标识。

下表四项顺序与主表相同。joint 下，按删除来源归为隐路异、模型异的冲突中，普通组有 739 对、安慰组有 1,090 对执行相同 RR 策略，其中完整 P+R 拟合也相同的分别有 32 对和 2 对。

|面板|处理|删除来源|完整 P+R 拟合|
|---|---|---|---|
|base|mask_only|0/0/9195/0|0/0/9195/0|
|base|train_only|0/8926/0/0|0/8926/0/0|
|base|joint|0/8338/10/9553|0/8338/42/9521|
|placebo|mask_only|0/0/5001/0|0/0/5001/0|
|placebo|train_only|0/18322/7/3905|0/18322/7/3905|
|placebo|joint|0/2938/7/6801|0/2938/9/6799|

### 最小见证 / Minimal certificates

记法为 前缀/本地/外部。+、− 分别表示 +1、−1。所有实际 A、B 失败均有两条记录的最短见证。B 在重训合并时只排除共用的旧规则，若同一回票也异答，共用的晚选表同样无解。

- **A 与 B**　普通 mask_only 撤 mathematics_0092。daily_life_0011 为 `--/--/+?`，走外部答 +，仅 strict 兼容。daily_life_0183 为 `--/--/++`，同走外部答 −，仅 parent 兼容。
- **C 排除本地**　安慰 mask_only 的 software_engineering_0142 从 intact 的 `-0/-?/+-` 答 −，到撤 science_0083 的 `-0/-?/+?` 答 +。本地键相同，实际走外部。
- **C 排除外部**　同折 software_engineering_0225 从 intact 的 `--/0?/++` 答 +，到撤 business_0094 的 `--/??/++` 答 −。外部键相同，实际走本地。
- **同六票异拟合**　普通 train_only 的 mathematics_0018 始终为 `--/-0/-+`。intact 走外部答 +，撤 business_0176 后走本地答 −，单对即排除两路。
- **跨折**　普通 intact 的 engineering_0197 与 mathematics_0018 均走外部，键同为 `--/-+`，分别答 − 和 +。science_0022 与 engineering_0197 甚至同为 `--/--/-+`，却答 +。固定路线查表无法跨这六折共用。

## 2　历史结果 / Historical verdict accounting

**95 次撤回反复使用同一面板的 100 题，不能当作 95 个独立数据集。** 两面板也共享题目。以下胜数只度量旧裁判偏好，裁判平局双方均不计胜。

|intact 胜/负/平|RR|PR|RP|PP|sharedR|sharedP|localR|externalR|localP|externalP|parent|localStrict|externalStrict|localVote|externalVote|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|base|59/32/9|56/35/9|50/41/9|50/41/9|59/32/9|51/40/9|56/35/9|59/32/9|56/35/9|50/41/9|56/35/9|57/34/9|48/43/9|56/35/9|47/44/9|
|placebo|54/38/8|55/37/8|55/37/8|56/36/8|54/38/8|55/37/8|55/37/8|53/39/8|54/38/8|55/37/8|53/39/8|49/43/8|56/36/8|52/40/8|56/36/8|

|RR 撤回合计胜/负/平|mask_only|train_only|joint|
|---|---|---|---|
|base|5571/3074/855|5591/3054/855|5562/3083/855|
|placebo|5113/3627/760|5127/3613/760|5140/3600/760|

按面板和处理，在全部 96 状态、全部折合计胜数最高的单一路线与旧规则作为事后固定对照。parent 忽略路线。安慰 train_only 的 externalStrict 与 externalVote 并列，分差逐状态相同，两种逐题比较均保留。

下表为 **RR 减对照**。逐题配对列按胜/负/平统计，平含同答及异答时裁判平局。最后一列为 95 个总胜数差的正/负/零次数及 [最小, 中位, 精确均值, 最大]。

|面板|处理|对照|intact 配对|撤回逐题配对|撤回分差|
|---|---|---|---:|---:|---|
|base|mask_only|parent|3/0/97|277/13/9210|93/1/1 [-4, 3, 264/95, 4]|
|base|mask_only|sharedR|0/0/100|2/7/9491|0/1/94 [-5, 0, -5/95, 0]|
|base|mask_only|PR|3/0/97|273/4/9223|94/1/0 [-1, 3, 269/95, 3]|
|base|mask_only|localStrict|3/1/96|295/131/9074|86/5/4 [-5, 2, 164/95, 6]|
|base|train_only|parent|3/0/97|271/0/9229|95/0/0 [1, 3, 271/95, 3]|
|base|train_only|sharedR|0/0/100|2/0/9498|1/0/94 [0, 0, 2/95, 2]|
|base|train_only|PR|3/0/97|271/0/9229|95/0/0 [1, 3, 271/95, 3]|
|base|train_only|localStrict|3/1/96|271/95/9134|90/0/5 [0, 2, 176/95, 2]|
|base|joint|parent|3/0/97|278/23/9199|84/2/9 [-2, 3, 255/95, 8]|
|base|joint|sharedR|0/0/100|13/8/9479|3/2/90 [-1, 0, 5/95, 3]|
|base|joint|PR|3/0/97|259/0/9241|87/0/8 [0, 3, 259/95, 3]|
|base|joint|localStrict|3/1/96|268/113/9119|83/11/1 [-3, 2, 155/95, 5]|
|placebo|mask_only|parent|4/3/93|373/279/8848|90/4/1 [-1, 1, 94/95, 2]|
|placebo|mask_only|sharedR|2/2/96|183/182/9135|1/0/94 [0, 0, 1/95, 1]|
|placebo|mask_only|PR|0/1/99|0/90/9410|0/90/5 [-1, -1, -90/95, 0]|
|placebo|mask_only|externalVote|2/4/94|216/417/8867|1/92/2 [-11, -2, -201/95, 3]|
|placebo|train_only|parent|4/3/93|366/274/8860|86/0/9 [0, 1, 92/95, 2]|
|placebo|train_only|sharedR|2/2/96|170/167/9163|3/0/92 [0, 0, 3/95, 1]|
|placebo|train_only|PR|0/1/99|1/84/9415|0/82/13 [-2, -1, -83/95, 0]|
|placebo|train_only|externalStrict|4/6/90|394/587/8519|0/95/0 [-3, -2, -193/95, -1]|
|placebo|train_only|externalVote|2/4/94|194/387/8919|0/95/0 [-3, -2, -193/95, -1]|
|placebo|joint|parent|4/3/93|411/290/8799|90/1/4 [-3, 1, 121/95, 10]|
|placebo|joint|sharedR|2/2/96|187/179/9134|7/1/87 [-3, 0, 8/95, 3]|
|placebo|joint|PR|0/1/99|2/84/9414|0/81/14 [-2, -1, -82/95, 0]|
|placebo|joint|externalVote|2/4/94|204/378/8918|0/91/4 [-3, -2, -174/95, 0]|

**Interpretation.** Reproducing RR with the three old rules on its executed routes requires late selection under masking alone on base. The frozen placebo model defeats both fixed routes in one fold, and refitting separately can reverse an answer at an unchanged six-slot view. Across 9,500 matched pairs per panel, masking alone changed more RR decisions than refitting alone in both panels. Conflict counts multiply repeated records and sum over both routes, so they cannot establish that training drift dominates. The 95 perturbations reuse the same 100 items per panel and provide no independent transfer test.

## 3　复核 / Reproduction

运行 `python3 scripts/cepr_drift/run_withdrawal_factorization.py --verify` 核验三份输出。[完整 JSON](../../workflow/03_diagnosis/batch_009_r127_withdrawal_factorization/attachments/factorization_results.json) 的 stage1.decisions 以 intact 加变更行保存 [六票视图, 各臂决定]，stage1.structure 保存每个失败键及见证，changed_answers 三位依次表示 mask_only、train_only、joint 是否相对 intact 改答。stage2 保留全部逐状态得分及比较。Stage 1 摘要按键排序、紧凑 UTF-8 JSON 计算。

|SHA-256|摘要|
|---|---|
|R117 frozen.sha256|cf3b246dc58a2d989c6f533a69009fbd63cfc87e19b9f1bd18da2c3537f4195c|
|R89 real_schedule.json|ded9af7a9c1cf0607f068e3fcababf0e8a0cfef7f51374a67b12de426cc52c3b|
|R119 predictions.json|16eba3954d40bd0f679c55acd0ab2523ff5b21673ac81d66af38ea2c76014961|
|Stage 1 lock|cfcb86898ce48f7916c89aeadb7a992e1c295271f03279101ba6729a4a57d984|
|R90 real.json|7e8fb177d61bcb2439e7da6615ab0988e7cfcc2e1f1c650976227a1bd10c6e10|
|factorization_results.json|ee390a439ffcca523ab871b1bb6b15876752914b96d50c0e3100148f2aaa403b|
