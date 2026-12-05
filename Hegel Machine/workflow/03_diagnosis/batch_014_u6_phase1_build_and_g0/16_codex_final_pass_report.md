**Needs targeted fix — one P0 remains in P0-7.** Both engines now correctly hold epoch `2` on the second failed assessment. But when batch 5 passes, both mint `0003`, change the live route and dependency from `0002` to `0003`, and certify at epoch `2`. The frozen spec requires a committed routing or dependency change to advance the epoch. The observed sequence is `0 → 1 → 2 → 2 → 2`. The required sequence is `0 → 1 → 2 → 2 → 3`.

The new guard in `u6_tree_engine.py:540` and `u6_adaptive_flat.py:475` suppresses the speculative increment on batch 4, but also suppresses the required increment on batch 5. G0 #6 currently asserts the incorrect final epoch, so its passing result does not clear the blocker. See `U6_FROZEN_SPEC_v5.md:66` and `run_u6_g0_receipts.py:613`.

- **Provenance passed.** HEAD, its code parent, and the receipt’s embedded code SHA matched the requested pins. The committed and worktree receipt both matched SHA-256 `c4d4ef494a672ef4920e15651760e4b88132ec73318362548089075f01636531`. Zero sealed U4/U5 edits.
- **Replay passed.** Pytest passed **21/21**. All **14/14** in-memory G0 checks matched every pinned non-timing field. No files were changed and no restricted lineages were generated or run.

```yaml
tier1_codex_audit: U6_PHASE1_BUILD_AND_G0_FINAL_SIGNOFF
reviewed_code_commit: 0618ddeb57f3e592059a980003047fa169df9d2a
reviewed_receipts_commit: 043654394bef78af2a32fe1793521ee674230371
p0_count: 1
p1_count: 0
p2_count: 0
new_direction_proposed: no
disagreement_status: aligned
goal_achieved: no
verdict: needs_targeted_fix
```