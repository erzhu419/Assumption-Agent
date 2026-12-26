# Frozen adapter diagnostics

DEV · hegel_o2o · greedy · syntax constraint False

## Lineage and accepted receipts

| Condition | N | Utility | Delivery | Coverage | Harm | Δ utility vs original (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| original | 256 | 0.5970 | 81.26% | 92.58% | 1.17% | — |
| masked_p | 256 | 0.4988 | 70.40% | 81.64% | 1.95% | -0.0982 [-0.1413, -0.0573] |
| shuffled_p | 256 | 0.5794 | 79.43% | 91.02% | 1.56% | -0.0176 [-0.0351, -0.0027] |
| accepted_receipt | 256 | 0.4264 | 66.72% | 76.17% | 0.39% | -0.1706 [-0.2285, -0.1217] |

The JSON report includes domain and regime breakdowns and paired intervals for all metrics.

### Shuffled parent fields

Counts cover visible frontiers on each turn, including the root marker. A majority parent prevents complete derangement. A pure star permits no change without a self-loop.

| Measure | Value |
|---|---:|
| frontiers | 867 |
| total_frontier_edges | 5126 |
| changed_edges | 1433 |
| changed_edge_fraction | 0.2795552087397581 |
| self_loop_count | 0 |
| multiset_preserved_fraction | 1.0 |
| star_degenerate_frontiers | 720 |
| unchangeable_frontiers | 492 |

## Tokenized prompts

Lengths cover budgeted requests including the chat template. Retrieval truncations count omitted memory entries. Overflows count requests that could not be served within the budget.

| Condition | Prompts | Mean tokens | Max tokens | Overflows | Retrieval truncations |
|---|---:|---:|---:|---:|---:|
| original | 872 | 404.76 | 502 | 0 | 0 |
| masked_p | 873 | 393.11 | 495 | 0 | 0 |
| shuffled_p | 867 | 404.44 | 505 | 0 | 0 |
| accepted_receipt | 1000 | 418.01 | 553 | 0 | 0 |
| binding / original | 243 | 375.61 | 401 | 0 | 0 |
| binding / reserve_cue | 267 | 396.04 | 420 | 0 | 0 |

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
