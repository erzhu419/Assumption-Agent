All **2 P0 and 3 P1 findings** are closed in the working tree at `cfd557c4b152d533919c6c87cbb9caefb7ca6d2f`. The four-suite replay passed **179/179 tests** in **143.36 seconds**, with zero failures and zero skips. G0 passed **13/13**, and all **9/9 module SHA-256 hashes** match the final source. [Round 4 receipt](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine/workflow/03_diagnosis/batch_004_u5_phase1_closure_pass/g0_receipts.json>)

| Finding | Fix and adversarial result |
|---|---|
| **P0-1 · Receipt authority** | Both engines now require a live, active verified instance before using any archived receipt. The 15-row donor trial reproduced the original failure before the fix. It now grants neither archive reuse nor certified closure. Promoting a different SHA leaves the old receipt deactivated, and historical donor provenance survives retirement and reassessment. |
| **P0-2 · Sealed inputs** | Every runner prediction across all 12 events passed only a domain ID and detached coordinates. Both engines reject sealed probes. The engine-held oracle exposes metered noisy queries and remaining budgets through its in-process API. Tests verified the noise, evidence IDs, call and row caps, and ledger charges. |
| **P1-1 · Retirement scope** | G2 measures overlap with valid probe rows. Global A1 retirement scored **1/3** on frozen lineages 0 and 2. A wrong-axis retirement also scored **1/3**. Both engines inferred the correct permuted axis on lineage 2 and preserved every low-field probe row, scoring **0/3**. Both retain the verified prior when public observations provide no unique separating grid cut. |
| **P1-2 · B1 attribution** | The runner compares the same protected B1 probe immediately before and after Event 4. On odd lineage 3, both engines scored **0** violations for an Event-2-only mutation and **1** when Event 4 reversed it. |
| **P1-3 · Evaluation telemetry** | Both engines charge support, closure, and residual predictions when executed. Tree also charges its in-event execution-closure predictions. Read-only scoring incurred zero ledger changes. Across all five G0 smoke arms, utilities, solve counts, and candidate-evaluation counts matched the previous receipt. |

### New regressions

| Finding | Exact test names |
|---|---|
| P0-1 | `test_deactivated_archive_cannot_restore_after_donor_trial` · `test_only_current_reassessed_receipt_can_reactivate` |
| P0-2 | `test_public_probe_contains_only_detached_domain_and_coordinates` · `test_engine_rejects_sealed_inputs_and_exposes_only_metered_queries` · `test_runner_passes_only_public_inputs_for_every_event_probe` |
| P1-1 | `test_global_retirement_on_frozen_event4_reaches_runner_destruction` · `test_retirement_region_overlap_wrong_axis_variant_domain_and_legacy_digest` · `test_live_event4_retirement_preserves_permuted_low_field` · `test_retirement_guard_lower_tail_partial_overlap_and_no_supported_separation` |
| P1-2 | `test_odd_lineage_b1_violation_measures_event4_only` |
| P1-3 | `test_positive_revision_prediction_telemetry` · `test_multievent_prediction_telemetry_and_read_only_probes` · `test_query_disambiguation_charges_only_invoked_predictions` |

### Modified files and isolation

- Five source modules changed. [u5_prior_quarantine.py](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine/src/hegel_machine/u5/u5_prior_quarantine.py>), [u5_benchmark_worlds.py](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine/src/hegel_machine/u5/u5_benchmark_worlds.py>), [u5_runner.py](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine/src/hegel_machine/u5/u5_runner.py>), [u5_adaptive_flat.py](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine/src/hegel_machine/u5/u5_adaptive_flat.py>), [u5_tree_engine.py](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine/src/hegel_machine/u5/u5_tree_engine.py>)
- The two U5 test files contain **13 new test functions**, yielding **25 additional cases**. [test_u5_foundation_g0.py](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine/tests/test_u5_foundation_g0.py>), [test_u5_engines_g0.py](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine/tests/test_u5_engines_g0.py>)
- The G0 script now honors `--out`. The requested Round 4 receipt was the sole generated file changed. [run_u5_g0_receipts.py](</home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine/scripts/run_u5_g0_receipts.py>)

`git diff --check` passed. The merge-base diff contained **34 U5 or workflow paths and zero sealed U4 files**. No performance sweep, commit, or push was performed.