**`revise_phase1_code`**. The three exact reproductions from the previous audit now pass on `756a117d…`, and the requested pytest run passed **23/23**, including all 14 G0 checks. Two adjacent P1 defects remain.

### Previous findings

- **Scope isolation** — After real high-scope revocation, both package orders preserved the low-scope relation. The proposer tested the correct low version, and the ledger reported zero valid-prior destruction.
- **Tier-1 continuation accounting** — With `OPT_FAILED` injected for nonconstant continuation fits, all three `WithPrior` arms ran and logged exactly 10 Tier-1 solves. The phase sum matched all 33 solves, with zero unattributed solves and no `contract_errors`.
- **Phase-2 screening stop** — In all three arms, the 256-screen ceiling omitted the guard-eligible type-22 target. It remained in `outcome.untested_relations`, and Phase 2 now fit the remaining worse-screened prior instead of stopping at five solves.

### Remaining P1 findings

1. **The fallback scores a new candidate after the candidate-evaluation budget is exhausted.** In a handcrafted cap-boundary replay, the new median fallback was wire-decoded and scored while the counter stayed at 144 and the fallback reported zero candidate evaluations. All three engines accepted the result with empty `contract_errors`. Changing the labels changed the fitted constant, so this was not reuse of an already-scored candidate. The fallback also reported `OPT_TRUNCATED` without running an optimizer restart. (`u6_shared_proposer.py:833–862`, V5 lines 173–186)
2. **A second version in the same scope can bypass the Phase-2 stop and overwrite a completed relation test.** On public seed `30450100` with `y = 2*x0 + 0.5`, the first version fit exactly. The second version screened worse than the baseline (`−0.814078` versus `−0.004015`), but retained its original relation-target flag after the relation had been tested. It was fitted anyway, replaced the exact fit in `tested_relations`, and caused revocation in all three arms, in both package orders. The single-version control did not revoke. (`u6_shared_proposer.py:707–744, 764–774`, V5 line 193)

**Provenance and isolation passed.** The frozen spec hash, receipt file hash, and independently recomputed manifest hash matched. The receipt at `b598a4c4…` names `756a117d…` as `git_head_sha` and records 14/14 passes. The endpoint diff and commit history since `274730ce…` showed zero sealed U4/U5 edits. No locked lineages were opened, and no files were changed.

`P0_COUNT = 0`  
`P1_COUNT = 2`  
`P2_COUNT = 0`  
`VERDICT = revise_phase1_code`