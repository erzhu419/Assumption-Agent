**`needs_targeted_fix` — 1 P0 remains.** The exact failed-third-assessment case is fixed, but both engines still advance the epoch on an unchanged deployment after a failed support shift.

- **Provenance passed.** HEAD, its code parent, the receipt’s embedded code SHA, and the pinned SHA-256 all matched. Zero sealed U4/U5 files changed. The Cycle-2 code commit touches exactly three files. The wider `dd3560229..c959c98e3` range also includes the preceding receipt and four reports.
- **Requested P0-7 controls passed.** Both engines kept route and dependency `0002` at epoch `1` on the third batch. Failure cleared the active receipt and left the Type-15 fit `OK / KEPT`. A passing third batch issued a fresh receipt, deleting the live concept denied certification, and a genuine predictor change advanced to epoch `2`. Flat’s actual donor eviction also cleared the borrower’s dependency.
- **Regression replay passed.** Pytest passed **21/21**. All **14/14** in-memory G0 checks matched every pinned non-timing field. No files were changed and no restricted lineages were generated or run.

**Remaining P0-7 reproduction.** Run batches of `27/27/36/36` rows with zero TRAIN labels. Shift covariates from `(0.3, 0.4, 0.5, 0.6)` to `(0.9, 0.9, 0.5, 0.6)` at batch 3, and alternate `±100` on assessment rows in batches 3 and 4. Batch 3 legitimately advances to epoch `2` and fails certification. Batch 4 also fails, but both engines advance to epoch `3` despite identical predictor bytes, support, live route, and dependency binding. They count a proposed mint before assessment, even though it never happens. See `u6_tree_engine.py:538` and `u6_adaptive_flat.py:473`.

```yaml
tier1_codex_audit: U6_PHASE1_BUILD_AND_G0_SIGNOFF
reviewed_code_commit: c959c98e3f6a8b5873d2aff3225176b3e6ed43ed
reviewed_receipts_commit: d50e62d39f74927e84aedb5728aef0ddb36613a4
p0_count: 1
p1_count: 0
p2_count: 0
new_direction_proposed: no
disagreement_status: aligned
goal_achieved: no
verdict: needs_targeted_fix
```