**`revise_phase1_code`**. Both prior reproductions pass on `23bf39ab…`, and the requested pytest run passed **23/23**, including all 14 G0 checks. One P1 remains at the handoff from proposal to assessment.

- **Budget fallback — passed.** At 144 candidate evaluations, changing the labels produced the same unfitted zero constant with `OPT_FAILED`. The fallback made no fit, decoded-prediction, or candidate-scoring calls. In all three `WithPrior` arms, an all-failed continuation retained the exact pre-query winner without scoring a new candidate. An abundant `OPT_FAILED` outcome passed `authority_eligible=False` and acquired neither certification nor donor or incumbent rights.
- **Same-scope version scheduling — passed.** In both package orders and all three arms, exact `v1` supplied the relation test, worse-screened `v2` was not fit, and the relation was not revoked. In the six-version fixture, both distinct edges were tested in the first two prior solves.
- **Remaining P1 — an expired fitted version can still drive revocation.** In a two-event fixture using public seed `30450101`, the proposer fit `v1` at epoch 0. The predictor change advanced the epoch to 1 before assessment, with no support shift. With `v1` alone, all three arms correctly returned `UNASSESSED`. Adding `v2`, which becomes eligible at epoch 1 and exactly matches the fixture law, caused all three arms to revoke the edge using the **expired `v1` fit** in both package orders. The ledger counted one exact valid prior destroyed, and `contract_errors` stayed empty. The assessment path checks whether *any* matching version is eligible, rather than whether the version actually fitted is still eligible. (`u6_prior_quarantine.py:604–614`, `u6_adaptive_flat.py:524–548`, `u6_tree_engine.py:581–604`)

**Provenance and isolation passed.** The spec, receipt file, and recomputed manifest hashes matched. The receipt identifies `23bf39ab…` and records 14/14 passes. The endpoint diff and commit history since `274730ce…` show zero sealed U4/U5 edits. No locked lineages were opened, and no files were changed.

`P0_COUNT = 0`  
`P1_COUNT = 1`  
`P2_COUNT = 0`  
`VERDICT = revise_phase1_code`