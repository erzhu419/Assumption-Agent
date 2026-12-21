# Bilibili Gate 0A · Real-data archive

**Decision for V4** — Disable the learned scalar residual in deployed decisions.
Use the Bilibili training partition only to initialize the structure and action
hypotheses of `T_0^video`, following Turn-3 §5.3. The temporal model improved on
a static frame but failed to improve on the B3 rule.

## Historical panel

The completed run on `jtl110gpu2` at commit `0d87c32b7` produced
`gate0a_report.json`. These are the recorded results for the original matching
procedure. Its settings predate the V4 prefix whitelist and full exclusion
follow-up option.

Of **23,265** canonical ego-front events, N2 matching at `caliper=0.35s`
yielded **5,762** pairs. PTS verification rejected 11 whole pairs, leaving
**5,751** evaluated pairs and **11,502** windows. The split contained
**9,370 train / 1,060 dev / 1,072 holdout** windows, with **787** holdout roots.
The prediction horizon was two media seconds. Model fitting used train and
regularization selection used dev.

## Shortcut checks

All gating nuisance checks passed. The HUD-only probe was diagnostic.

| Probe | Recorded measurement | Status |
| --- | --- | --- |
| `position_only` | AUROC = 0.4900, CI [0.4801, 0.5003] | PASS |
| `survivor_position_gate` | AUROC = 0.4968, CI [0.4877, 0.5046] | PASS |
| `source_only` | AUROC = 0.4838 | PASS |
| `suffix_replacement` | max_score_delta = 0.0 | PASS |
| `overlay_substitution` | | PASS |
| `playback_correction` | | PASS |
| `hud_only` | AUROC = 0.5253 | DIAGNOSTIC |

## Holdout discrimination

The holdout included 1,072 windows from 787 roots. Intervals use the root bootstrap.

| Model | AUROC | 95% CI | AP |
| --- | ---: | --- | ---: |
| `static_t15` | 0.5396 | [0.5129, 0.5693] | 0.5396 |
| `temporal_residual` | 0.5684 | [0.5355, 0.6062] | 0.5596 |
| `b3_only` | 0.5820 | [0.5537, 0.6110] | 0.5614 |

The paired lift over `static_t15` was **+0.0288 AUROC** (95% CI
**[+0.0004, +0.0568]**) and **+0.0200 AP**. The AUROC interval excludes zero.

Destroying temporal order changed AUROC by **-0.0748**. The probe reported
`reverse_auroc = 0.4690` and `shuffled_auroc = 0.5182`. The interval for the
positive drop was **[+0.0430, +0.1091]**. The implementation subtracts the
mean of the reversed and shuffled scores from the ordered score. These
interventions show that the model uses temporal information in causal video
prefixes. They do not establish a causal effect on crashes or vehicle safety.

The paired lift over `b3_only` was **-0.0135 AUROC** (CI
**[-0.0506, +0.0295]**, **p = 0.219**). The B3-lift criterion therefore failed.
`b3_stratified_residual_permutation`, `repost_component_holdout` and
`time_order_destruction` each reported **FAIL**. The reported paired estimates
are preserved at their original precision.

## Physical-clock audit

The HUD audit covered **1,334** files and **2,709** backfilled canonical records.

| Screen | Records |
| --- | ---: |
| `no_feasible_rate` | 1,801 |
| `rate_too_wide` | 901 |
| `rate_survivors` | 7 |
| `physical_grid_survivors` | **5** (0.18% of backfilled records) |

Only five records survived both rate and grid verification. The media-time
results cannot support a corpus-wide physical two-second anticipation claim.

## Implication for synthesis

The simple linear residual on 2D YOLO boxes did not beat `b3_only` across
seven heterogeneous mechanisms. Single-vehicle self-skids
(`scene_mechanism=7`) accounted for 48%. This composition is useful for
interpreting the result, but mechanism labels must stay outside V4 matching,
precursor clustering and executable predicates.

Keep these dev-selected fits as archival diagnostics. Build the structured
crash-process prior from train-only connected components and grouped
out-of-fold predicate checks. Compare it with permuted-action, text-only
and empty initial trees under the same refinement budget. Every proposed
action remains an unverified offline hypothesis pending independent
closed-loop evaluation.
