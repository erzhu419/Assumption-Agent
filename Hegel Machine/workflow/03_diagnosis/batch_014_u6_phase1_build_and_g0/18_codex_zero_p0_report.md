**U6 Phase-1 Build & G0 passed.** The read-only confirmation found no remaining P0, P1, or P2 issues in scope.

- **Provenance.** HEAD, its parent, and the receipt’s embedded code SHA matched the requested pins. The committed and working-copy receipts both matched SHA-256 `c2faa5525de7f6ce87311bf0a81c9912e3beb2c6516f7e0e5d97891553e82a7d`. The code diff was `+29/-18` across four files, with zero sealed U4/U5 edits.
- **P0-7.** Both `U6TreeEngine` and `AdaptiveFlatEngine` independently reproduced `[0, 1, 2, 2, 3]` on the `27/27/36/36/36` sequence. Batch 4’s failed repeat retained route `0002` at epoch `2`. Batch 5 certified and committed route and dependency `0003` at epoch `3`. A sixth batch with unchanged bindings stayed at epoch `3` whether assessment passed or failed.
- **Regression checks.** Pytest passed **21/21**. All **14/14** in-memory G0 checks passed and matched every pinned non-timing field. The worktree and receipt remained unchanged. No restricted lineage was generated or run.

```yaml
tier1_codex_audit: U6_PHASE1_BUILD_AND_G0_SIGNOFF
reviewed_code_commit: 5415c73aca04154287ef3a250894b022b5068148
reviewed_receipts_commit: 2e352f7e41f75401dfa5f2b186dad3f94febfaab
p0_count: 0
p1_count: 0
p2_count: 0
new_direction_proposed: no
disagreement_status: aligned
goal_achieved: no
verdict: milestone_passed
```