# Gate G1 paired evaluation

Split **dev** contains 256 matched families (192 in R2, 88 shifted). Manifest `7d758dc95862d1e10652f6ca3e1b92a178dc8998089347aff53b3fb60e9768db`.

Confirmation is blocked by missing results for `base_cot`, `frozen_hegel_tree`, `live_scheduler`.

| Arm | Precision | Trained | Net utility | Delivery accuracy | Cost | Coverage | Harm |
|:----|:----------|:--------|------------:|------------------:|-----:|---------:|-----:|
| `hegel_o2o` | bf16 | Yes | 0.3199 | 46.05% | 0.2473 | 56.25% | 0.00% |
| `flat_memory` | bf16 | Yes | 0.2813 | 41.32% | 0.2275 | 49.61% | 1.95% |
| `standard_r1` | bf16 | Yes | 0.2763 | 43.06% | 0.2725 | 53.52% | 6.25% |

## Gate G1b checks

The DEV-selected rival is `flat_memory`. Confirmatory result **Ineligible**.

The one-sided 95% upper bound on collateral harm in `hegel_o2o` is 1.16%, the larger of the bootstrap (0.00%) and exact Clopper–Pearson (1.16%) bounds.

| Comparison | Criterion | Result |
|:-----------|:----------|:-------|
| DEV-selected learned rival | R2 utility lower limit > 0 | Pass |
| Collateral harm | Upper limit < 5% | Pass |
| Coverage | At most 1 pp below any comparator | Pass |
| Standard R1 | Gain ≥ 5 pp in accuracy or save ≥ 25% cost without accuracy loss | Fail |
| Flat memory | Reduce R2 delivery error by ≥ 40% | Fail |
| Frozen tree | Gain ≥ 0.04 utility or ≥ 4 pp in accuracy | Unavailable |
| Stop-loss | Frozen-tree utility contrast upper limit ≤ 0 | Unavailable |

## Paired effects

Each contrast subtracts the comparator from `hegel_o2o`. Brackets give family-clustered 95% percentile intervals from 2,000 bootstrap draws with seed 0. Negative cost differences indicate savings. R2 combines shifted, demand twin, XOR twin and confounded families. The secondary `shifted_only` contrast isolates shifted families and does not affect the gate.

| Comparator | Stratum | Families | Δ Net utility | Δ Delivery accuracy | Δ Cost |
|:-----------|:--------|---------:|--------------:|--------------------:|-------:|
| `flat_memory` | Overall | 256 | +0.0387 [+0.0127, +0.0647] | +0.0473 [+0.0197, +0.0750] | +0.0197 [+0.0094, +0.0316] |
| `flat_memory` | R2 | 192 | +0.0442 [+0.0121, +0.0784] | +0.0590 [+0.0245, +0.0958] | +0.0286 [+0.0161, +0.0430] |
| `flat_memory` | shifted_only | 88 | +0.1094 [+0.0649, +0.1552] | +0.1351 [+0.0852, +0.1881] | +0.0511 [+0.0267, +0.0784] |
| `flat_memory` | D1 | 85 | -0.0069 [-0.0382, +0.0174] | -0.0247 [-0.0565, +0.0000] | -0.0288 [-0.0406, -0.0165] |
| `flat_memory` | D2 | 86 | +0.1360 [+0.0872, +0.1905] | +0.1630 [+0.1062, +0.2208] | +0.0430 [+0.0238, +0.0669] |
| `flat_memory` | D3 | 85 | -0.0142 [-0.0548, +0.0320] | +0.0022 [-0.0393, +0.0481] | +0.0447 [+0.0259, +0.0636] |
| `flat_memory` | aligned | 47 | +0.0171 [-0.0220, +0.0680] | +0.0165 [-0.0189, +0.0686] | +0.0096 [-0.0128, +0.0340] |
| `flat_memory` | demand_twin | 45 | -0.0141 [-0.1136, +0.0866] | -0.0124 [-0.1139, +0.0910] | +0.0000 [-0.0111, +0.0111] |
| `flat_memory` | xor_twin | 45 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| `flat_memory` | confounded | 14 | -0.0357 [-0.0679, -0.0107] | +0.0000 [+0.0000, +0.0000] | +0.0714 [+0.0286, +0.1214] |
| `flat_memory` | sham_shift | 17 | +0.0353 [+0.0162, +0.0559] | +0.0000 [+0.0000, +0.0000] | -0.0529 [-0.0765, -0.0294] |
| `standard_r1` | Overall | 256 | +0.0436 [+0.0180, +0.0664] | +0.0299 [+0.0051, +0.0532] | -0.0252 [-0.0346, -0.0148] |
| `standard_r1` | R2 | 192 | +0.0376 [+0.0080, +0.0692] | +0.0288 [-0.0021, +0.0595] | -0.0159 [-0.0274, -0.0031] |
| `standard_r1` | shifted_only | 88 | +0.0925 [+0.0555, +0.1296] | +0.0802 [+0.0461, +0.1174] | -0.0256 [-0.0483, +0.0000] |
| `standard_r1` | D1 | 85 | +0.0096 [-0.0213, +0.0428] | -0.0059 [-0.0376, +0.0271] | -0.0324 [-0.0441, -0.0212] |
| `standard_r1` | D2 | 86 | +0.1214 [+0.0814, +0.1657] | +0.1156 [+0.0769, +0.1576] | -0.0221 [-0.0419, +0.0012] |
| `standard_r1` | D3 | 85 | -0.0012 [-0.0494, +0.0429] | -0.0212 [-0.0671, +0.0235] | -0.0212 [-0.0376, -0.0024] |
| `standard_r1` | aligned | 47 | +0.0742 [+0.0387, +0.1169] | +0.0449 [+0.0130, +0.0840] | -0.0511 [-0.0702, -0.0319] |
| `standard_r1` | demand_twin | 45 | -0.0510 [-0.1506, +0.0440] | -0.0560 [-0.1556, +0.0395] | -0.0067 [-0.0156, +0.0000] |
| `standard_r1` | xor_twin | 45 | +0.0222 [+0.0000, +0.0667] | +0.0222 [+0.0000, +0.0667] | +0.0000 [+0.0000, +0.0000] |
| `standard_r1` | confounded | 14 | +0.0268 [-0.0054, +0.0571] | +0.0000 [+0.0000, +0.0000] | -0.0357 [-0.0857, +0.0143] |
| `standard_r1` | sham_shift | 17 | +0.0265 [+0.0132, +0.0397] | +0.0000 [+0.0000, +0.0000] | -0.0588 [-0.0824, -0.0353] |
