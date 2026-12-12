# B2 第 33–37 轮　找对引理后还缺哪一步

在原 20 题里，只有 7 题具备历史类型候选且前两步搜索都失败。固定第三步的输入后，所有自动方法都只解出第 19 题。公开 Mathlib 检索能独立找出同一条成功引理。第 6 题的公开候选也有用，但要用两次，且需要中间的见证选择。这个组合由人给出，自动成绩保持 1/7。

## 第 6 题的一维线性映射

取一个非零向量 `x`。先表示 `T x = c • x`，从而在看到任意 `v` 之前选定 `c`。再表示 `v = d • x`，用线性性和标量交换律收尾。直接 `apply` 只会产生针对单个向量的存在式，无法处理目标里的量词次序。

```lean
obtain ⟨x, hx⟩ := (Module.finrank_pos_iff_exists_ne_zero (R := F) (M := V)).mp (by omega)
obtain ⟨c, hc⟩ := exists_smul_eq_of_finrank_eq_one hT hx (T x)
refine ⟨c, ?_⟩
intro v
obtain ⟨d, rfl⟩ := exists_smul_eq_of_finrank_eq_one hT hx v
rw [T.map_smul, ← hc, smul_comm]
```

[四份脚本](../../workflow/03_diagnosis/batch_037_reachable_apply/witness/inputs.json)用原命题核验。只用一次 `apply`、删去表示 `v` 的一步、把两处引理原位换成历史首选 `MulAction.exists_smul_eq` 都失败。后者只说明直接替换不适用。完整脚本另起 Lean 进程核对，公理只有 `propext`、`Quot.sound`、`Classical.choice`。下一步可以跟踪历史经验能否帮助模型构造中间见证，保留独立模型回答和实际接收的提示。

## 搜索耗时来自哪里

[同一批七题](../../workflow/03_diagnosis/batch_033_paired_search_cost/04_triage_decision.md)为 5、6、7、16、17、19、20。每个方法按正反顺序各一次，数值为两次七题合计的均值。心跳取 Lean 原始计数除以 1000，限制 160000。进程墙钟秒含冷加载，排除建库、排名与独立复核。外层启动器的 CPU 计数不能代表 Lean。各轮机器负载可能不同。

| 轮次与第三步 | 心跳 | 墙钟秒 |
|---|---:|---:|
| 33 原始可选 simp 再 exact? | 282372.38 | 115.09 |
| 33 先用历史名称再 exact? | 88971.61 | 49.23 |
| 34 强制 simp 再 exact? | 160634.85 | 59.67 |
| 35 强制 rw 再 exact? | 42571.91 | 31.55 |
| 35 强制 rw 再用历史名称和 assumption | 3546.09 | 19.06 |
| 36 强制 rw 再用公开名称和 assumption | 3546.09 | 18.23 |
| 37 可选 rw 再用历史名称和 assumption | 3660.44 | 18.17 |
| 37 可选 rw 再用公开名称和 assumption | 3625.40 | 18.23 |

第 33 轮差额 65.86 秒中，65.55 秒来自失败项。第 35 轮两种方案的失败工作量相同，差异缩小到第 19 题是否启动通用搜索。强制改写还会让另六题提前退出。第 37 轮允许失败后继续，自动命中集合仍相同。原完整固定搜索清单仍只有第 9、13、19 题通过，第 14 题超时未决。原模型三组同为 14/20，和这里的本地搜索分开核算。

[公开目录](../../workflow/03_diagnosis/batch_036_public_rank/04_triage_decision.md)读取 313390 条定理，按语法和结论头筛到 122312 条候选，用结论常量集合的 Jaccard 相似度排名，同分取字典序首名。第 19 题的首名 `exists_prime_orderOf_dvd_card` 得分 0.75，两条并列。两次公开扫描与排名分别 6.37 和 5.81 秒，编译 1.16 秒。历史方案从缓存建表与排名 3.43 秒，此前提取另计 77.93 秒。双方都使用缓存的目标形状。此次没有模型调用，无法据此推算服务费用或新增解题率。

[汇总与逐题计时](../../workflow/03_diagnosis/batch_037_reachable_apply/results.json)和[公开方案原数据](../../workflow/03_diagnosis/batch_036_public_rank/)保存在本机。下列命令复核本机输入、28 条计时记录、成功脚本与独立公理检查的对应关系。

```sh
PYTHONPATH=.:workflow/03_diagnosis/batch_033_paired_search_cost python3 -B workflow/03_diagnosis/batch_037_reachable_apply/check.py
```
