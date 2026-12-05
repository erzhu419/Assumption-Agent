## Round 8 independent read-only audit

**Audit FAIL on two material report inaccuracies.** The pinned code, saved provenance, 512-run ledger, and statistical evaluator reconciled. The frozen scientific verdict remains `FAIL`: G0 and G3 passed, G1 and G2 failed, and G4 did not pass because its prior contrast was uncertain. No files were changed and no confirmation scoring was rerun.

### Verified

- **Code and isolation.** HEAD `5a3b5e91e67441cc6bbe202aa2a6a651179503c7` has zero diff lines against `a10cff195830a464a765a4b0b71aeb2a0f438d2d` and zero porcelain entries under `src/`, `scripts/`, and `tests/`. The Paper-1 base diff touches zero sealed U4 files. `/tmp/u5conf_pin_a10cff195` is absent from disk and Git’s worktree registry.
- **Hashes and launch.** The Batch 007 and 008 G0 receipts are byte-identical. The independently computed receipt, full-results, launcher, driver, and manifest SHA-256 values match all supplied or recorded values. All nine module hashes match the receipt, saved provenance, and audited Git blobs. Both saved provenance objects record the exact pin, both dirty flags `false`, and `tier1_audited_exact_pin`. The launcher has one call to the unchanged confirmation suite in Mode B with traces enabled, no cohort override, and no `TEST_ONLY` path.
- **Ledger and evaluator.** The ledger contains the exact `32 × 4 × 4` cohort with the required seeds and 12 events per run. All 6,144 event and 512 lineage `assert_invariants` checks passed with zero cap overruns. Independent totals were **0** contract errors, **0** sibling-B violations, **32** incorrect closures in **32** runs with exactly **2 per cell**, **12** scope errors, and **3,007** false branches. Of 6,656 batches, the same 865 were exhausted and truncated, with 855 updates, 10 incumbent keeps, zero abstentions, and 5,475 unvisited skeletons. Evaluating only the saved score records reproduced the `gates` bytes in both JSON files exactly. Reported numerical estimates, intervals, p-values, Holm results, interaction estimates, revocation and destruction counts, and aggregate totals matched at displayed precision.

### Report findings

- **P1 — Incorrect closure attribution, line 96.** Both P1 WithPrior arms had incorrect closures on lineages `{16,31}`, while both NoPrior arms had them on `{30,31}`. All 32 incorrect closures occurred at `E12_return_terminal` on `B1_protected_full`, none at E10. Equal cell counts do not establish the report’s causal claim that the errors were not prior-induced. A direct counterexample is in `u5conf_results_full.json:184279–184295` and `184911–184928`.
- **P1 — Misstated preregistered floor, lines 59 and 110.** P1’s architecture contrast was Holm-significant, but its mean `+0.01471` failed the binding `+0.02` floor. The floor applies to **both** P1 contrasts, not to P2 or P4. The overall gate verdicts are unchanged. See `u5_gate_evaluator.py:377–385`, `420–441`, and `503–518`.
- **P2 — Diagnostics presented as gate criteria, lines 63 and 66.** G2 gates on the observed destruction rate `≤5%`, not the reported upper confidence bound. G4 gates on two contrast lower bounds, not revocation, destruction, or E05 recovery.
- **P2 — Synthesis overstates scope, lines 106–110.** G3 established non-inferiority within a `−0.01` margin, not zero negative transfer. The quoted E04 range covers P1/P2 only. Across all four regimes it was `+0.1589` to `+0.2582`, and the overall architecture gains were not statistically established in all four. The P4 Tree_NoPrior baseline was `0.8771`, not `0.9041`.

```text
VERDICT: FAIL
P0_COUNT: 0
P1_COUNT: 2
P2_COUNT: 2
```