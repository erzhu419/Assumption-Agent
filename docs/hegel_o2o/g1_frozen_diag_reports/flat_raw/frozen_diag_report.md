# Frozen adapter diagnostics

DEV · flat_memory · greedy · syntax constraint False

## Lineage and accepted receipts

| Condition | N | Utility | Delivery | Coverage | Harm | Δ utility vs original (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| original | 256 | 0.5860 | 78.50% | 84.77% | 0.78% | — |
| accepted_receipt | 256 | 0.5559 | 75.03% | 81.25% | 0.78% | -0.0302 [-0.0503, -0.0122] |

The JSON report includes domain and regime breakdowns and paired intervals for all metrics.

## Tokenized prompts

Lengths cover budgeted requests including the chat template. Retrieval truncations count omitted memory entries. Overflows count requests that could not be served within the budget.

| Condition | Prompts | Mean tokens | Max tokens | Overflows | Retrieval truncations |
|---|---:|---:|---:|---:|---:|
| original | 844 | 471.52 | 576 | 0 | 0 |
| accepted_receipt | 837 | 473.20 | 595 | 0 | 0 |
| binding / original | 200 | 436.81 | 461 | 0 | 0 |
| binding / reserve_cue | 209 | 456.91 | 475 | 0 | 0 |

## Binding demand at B=1/5

| Measure | Original | Reserve cue |
|---|---:|---:|
| total_orientations | 90 | 90 |
| total_pairs | 45 | 45 |
| first_probe_optimal_orientations | 88 | 88 |
| both_first_probes_optimal_pairs | 43 | 43 |
| post_purchase_extra_probe_orientations | 21 | 30 |
| post_purchase_budget_exhausted_orientations | 21 | 30 |
| post_purchase_abstain_orientations | 0 | 0 |
| post_purchase_commit_attempted_orientations | 89 | 89 |
| post_purchase_commit_valid_orientations | 68 | 58 |
| complete_crossover_pairs | 28 | 20 |
| post_purchase_commit_execution_failed_orientations | 21 | 31 |
| mean_first_action_regret | 0.01183080808080808 | 0.012638888888888889 |
