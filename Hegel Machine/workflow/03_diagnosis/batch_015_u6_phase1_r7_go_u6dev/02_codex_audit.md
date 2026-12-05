**Verdict `revise_phase1_code`.** All 23 requested tests passed, including all 14 G0 checks. The pinned receipts and Hard Double Isolation verified. The Round-6 reproductions now pass, but targeted tests found two remaining P1 contract defects. I used only public seeds and handcrafted inputs, and left the checkout and receipt unchanged.

## Structured summary

`P0_COUNT = 0`  
`P1_COUNT = 2`  
`P2_COUNT = 0`

**`U6-R6-P1-01` — Epoch persistence passes, but scope isolation is incomplete.** On public `30450000` P3, all three `WithPrior` arms kept `G_0` retired on A1 through E05 → E06 (epoch `1 → 2`) and `G_1` retired on B1 through E04 → E14 (`0 → 1`). Both templates remained eligible on C1. `evaluate_prior_ledger` matched retirement by registered scope and did not count a high-scope retirement against a valid low-scope template. However, a handcrafted package with two wire-addressable versions of `T`, one low and one high, exposed an execution mismatch. After a real high-scope revocation, the low template remained eligible, but its distinct low-scope relation stopped being proposed when the high version was listed last. Reversing package order restored the relation. The registry resolves the target by template ID alone and then checks the selected version’s scope (`u6_prior_quarantine.py:555, 593–600`). The ledger reported zero valid-prior destruction in both orders, so it did not expose the loss of eligibility.

**`U6-R6-P1-02 A` — Normal continuation quotas pass, but the fallback bypasses Tier-1 accounting.** Across all three `WithPrior` arms, a real four-row continuation logged 2 active refits, 10 Tier-1 solves, 12 Phase-1 solves, 6 prior solves, 36 total solves, 94 candidate evaluations, and 256 screening evaluations. Injecting over-limit counters triggered all seven expected `contract_errors` in every arm. But when I injected documented `OPT_FAILED` results for nonconstant fits on continuation, the real constant fallback ran as the **11th Tier-1 solve** in every arm. Telemetry still showed 10, the phase totals accounted for only 33 of 34 solves, and `contract_errors` stayed empty. The fallback checks the global budget but neither checks the Tier-1 quota nor charges a phase (`u6_shared_proposer.py:809–819`).

**`U6-R6-P1-02 B` — Both screening controls pass, but the stop condition uses an incomplete relation set.** All three arms fit the better-screened `y = 0.06 * x0 * x1` prior once (`−0.004001` versus baseline `−0.012113`) and skipped the worse-screened linear control (`−0.989511` versus `−0.004015`). In a real four-row continuation in all three arms, the 256-screen ceiling omitted a still guard-eligible type-22 target. Phase 2 stopped at five prior solves and skipped a remaining worse-screened prior even though its own outcome listed the type-22 relation as untested. The stop predicate only checks relations that made it into the screened task list, conflating a budget omission with completion of V5 line 193’s relation condition (`u6_shared_proposer.py:701–737, 822`).

**Provenance — passed.** The spec SHA-256, receipt file SHA-256, and independently recomputed manifest SHA-256 all matched the supplied pins. The receipt at `c23fe840…` names `0ccfadb9…` as `git_head_sha`, records 14/14 passes, and is the only file changed between those commits.

**Hard Double Isolation — passed.** Both the endpoint diff and commit-by-commit path history since `274730ce…` showed zero edits to sealed Paper-1 U4 and sealed Paper-2 U5. No locked lineages were opened.

**Final verdict `revise_phase1_code`.**