# Frozen adapter diagnostics

DEV · hegel_o2o · greedy · syntax constraint True

## Lineage and accepted receipts

| Condition | N | Utility | Delivery | Coverage | Harm | Δ utility vs original (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| original | 256 | 0.5970 | 81.26% | 92.58% | 1.17% | — |
| accepted_receipt | 256 | 0.4210 | 66.72% | 76.17% | 0.39% | -0.1760 [-0.2339, -0.1267] |

The JSON report includes domain and regime breakdowns and paired intervals for all metrics.

## Tokenized prompts

Lengths cover budgeted requests including the chat template. Retrieval truncations count omitted memory entries. Overflows count requests that could not be served within the budget.

| Condition | Prompts | Mean tokens | Max tokens | Overflows | Retrieval truncations |
|---|---:|---:|---:|---:|---:|
| original | 872 | 404.76 | 502 | 0 | 0 |
| accepted_receipt | 1006 | 418.62 | 553 | 0 | 0 |
| binding / original | 243 | 375.61 | 401 | 0 | 0 |
| binding / reserve_cue | 267 | 396.04 | 420 | 0 | 0 |

At decoding step 240, nonempty reasoning is forced to close. This can block a split comparison that would be legal before the cap.

## Binding demand at B=1/5

| Measure | Original | Reserve cue |
|---|---:|---:|
| total_orientations | 90 | 90 |
| total_pairs | 45 | 45 |
| first_probe_optimal_orientations | 89 | 89 |
| both_first_probes_optimal_pairs | 44 | 44 |
| post_purchase_extra_probe_orientations | 61 | 82 |
| post_purchase_budget_exhausted_orientations | 61 | 82 |
| post_purchase_abstain_orientations | 0 | 0 |
| post_purchase_commit_attempted_orientations | 89 | 90 |
| post_purchase_commit_valid_orientations | 28 | 8 |
| complete_crossover_pairs | 7 | 1 |
| post_purchase_commit_execution_failed_orientations | 61 | 82 |
| mean_first_action_regret | 0.0025252525252525255 | 0.0044444444444444444 |
