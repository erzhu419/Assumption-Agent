# Fresh Separate Tier-1 `read-only` Confirmation Audit — Hegel Machine U5 Phase-1 Post-Hardening

- **Project Root**: `/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine`
- **Role**: Independent `read-only` forensic confirmation pass (separate from the earlier `workspace-write` session).
- **Prior Audit Findings to Verify Closed**: Read `workflow/03_diagnosis/batch_003_r3_u5_phase1_implementation_and_g0/02_codex_audit.md` and `03_neon_codex_surgical_fix_contract.md`.

## Mandatory Independent Checks on Current `HEAD`
Verify against actual source code, fresh `pytest`, and committed `workflow/03_diagnosis/batch_003_r3_u5_phase1_implementation_and_g0/g0_receipts.json`:
1. **P0-1 Closed**: Bitstream encodes full role remapping, local gauge/frozen parameters (`loc_s`, `loc_a`, `loc_c`), residual `local_ast` + params, overlapping-branch precedence, deterministic tie-breaking on `shared_defs`, AND both engines execute predictions/scoring/assessment strictly from decoded wire IR.
2. **P0-2 Closed**: Quarantine authority (`has_closure_authority`, `has_donor_authority`) enforced before closure, commit, or donor reuse; exact `(template_id, version)` identity preserved; `promote_to_verified` rejects replayed receipts from mismatched parameter values (`p=1` vs `p=9`).
3. **P0-3 Closed**: Zero seed-derivable `package_id`, zero true generator column permutation in `PriorRelationIR`, zero private `a1`/`b1` slot names in Event-12 evidence IDs.
4. **P0-4 Closed**: `evaluate_u5_gates` enforces fixed cohort size with all 4 primary arms on every lineage, rejects zero eligible valid-prior denominators, and handles exact `115/100` G3 aggregate resource boundary cleanly.
5. **P1-1..P1-6 Closed**: Extreme Huber bin tails (`1e12`, `1e306`) & `huber_cdf(-inf)==0.0`; EB rejects `success=False`, adds exact analytic prior Hessian, propagates transitive provenance union; train/assessment split depends strictly on covariate/index (never `y_vec`) BEFORE cache/Mode-A bank; true AST free param count checked; strict `nfev <= max_nfev` and `budget_exhausted` fallback honored with single 3-bit EB charge; all 164 U4 seeds checked disjoint.
6. **AdaptiveFlat Parity Closed**: Confirm all 3 previously reported Flat handicaps (upgraded shared concept minting, `relation_id` preservation on direct/EB transfers, validated archived-domain retrieval) are cleanly closed with no new asymmetry introduced.
7. **U4 Isolation & Receipt Integrity**: Confirm `git diff --name-only exp/hegel-u4-perf-t2400` touches zero sealed U4 files (`m11_*`, `m12_*`, `u4_*`, `test_u4_*`) and `g0_receipts.json` SHA256s match the committed files on disk.

## Output Format
- **Overall Tier-1 Confirmation Verdict**: `PASS` or `FAIL`
- **Remaining P0 Findings**: explicit list (or `None (0 P0)`)
- **Remaining P1 Findings**: explicit list (or `None (0 P1)`)
- **Verified Closed Checklist** (P0-1..4, P1-1..6, Flat Parity, U4 Isolation, Receipt Integrity with exact file:line evidence).
