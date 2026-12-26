# Frozen adapter diagnostics

DEV · standard_r1 · greedy · syntax constraint False

## Lineage and accepted receipts

| Condition | N | Utility | Delivery | Coverage | Harm | Δ utility vs original (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| original | 256 | 0.6047 | 82.93% | 94.92% | 0.78% | — |
| accepted_receipt | 256 | 0.4720 | 69.79% | 80.86% | 2.73% | -0.1327 [-0.1749, -0.0916] |

The JSON report includes domain and regime breakdowns and paired intervals for all metrics.

## Tokenized prompts

Lengths cover budgeted requests including the chat template. Retrieval truncations count omitted memory entries. Overflows count requests that could not be served within the budget.

| Condition | Prompts | Mean tokens | Max tokens | Overflows | Retrieval truncations |
|---|---:|---:|---:|---:|---:|
| original | 889 | 376.29 | 464 | 0 | 0 |
| accepted_receipt | 906 | 382.42 | 515 | 0 | 0 |
| binding / original | 235 | 345.70 | 370 | 0 | 0 |
| binding / reserve_cue | 262 | 366.33 | 387 | 0 | 0 |

## Binding demand at B=1/5

| Measure | Original | Reserve cue |
|---|---:|---:|
| total_orientations | 90 | 90 |
| total_pairs | 45 | 45 |
| first_probe_optimal_orientations | 89 | 70 |
| both_first_probes_optimal_pairs | 44 | 25 |
| post_purchase_extra_probe_orientations | 55 | 82 |
| post_purchase_budget_exhausted_orientations | 55 | 82 |
| post_purchase_abstain_orientations | 0 | 0 |
| post_purchase_commit_attempted_orientations | 90 | 90 |
| post_purchase_commit_valid_orientations | 35 | 8 |
| complete_crossover_pairs | 9 | 1 |
| post_purchase_commit_execution_failed_orientations | 55 | 82 |
| mean_first_action_regret | 0.0044444444444444444 | 0.06985690235690235 |
