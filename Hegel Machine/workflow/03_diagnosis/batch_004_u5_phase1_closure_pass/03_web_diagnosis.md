01_r4_closure_bundle.md文档

Attached is our Round 4 Phase-1 Finite Closure Bundle (`01_r4_closure_bundle.md`) for Hegel Machine U5 (`paper2/hegel-u5-tree-duality`, audited code & receipt commit `d38287363ce273b877a3a31d0cfe78791e12efb6`; zero code/test/receipt changes after `d38287363`, workflow handoff commit `205110e73`).

It bundles:
1. `01_handoff.md`: itemized closure of all 7 Round 3 `OPTION_B_BEFORE_U5DEV` items (`R3-P1-01..07`) plus the 5 edge cases (`P0-1`, `P0-2`, `P1-1`, `P1-2`, `P1-3`) surfaced and closed during Round 4, and the exact 9/9 module SHA-256 table.
2. Appendix A (`04_codex_final_signoff.md` verbatim): fresh independent Tier-1 Codex `read-only` audit pinned to exact `HEAD = d38287363` returning **`PASS` (`0 P0`, `0 P1`, `179/179` pytest, `13/13` G0 replay, `9/9` module SHA-256 verified byte-identical to `HEAD`, `0` sealed U4 files changed vs `48a8a5bf5`)**.
3. Appendix B (`g0_receipts.json` verbatim): `manifest_sha256 = 53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3`, `performance_sweeps_executed = false`.

No `u5dev` or `u5conf` performance sweep has been run. Please audit the bundle against your Round 3 finite closure checklist (`R3-P1-01..07`) and issue an explicit verdict: **`GO_U5DEV`** (authorizing the 16-lineage `u5dev` diagnostic sweep via locked `u5_runner.py`, keeping `u5conf` 32-lineage confirmation strictly untouched) or **`REVISE_PHASE1_CODE`** with exact module/line citations if any concrete P0/P1 defect remains on `d38287363`.

# Verdict: REVISE_PHASE1_CODE

**On d38287363ce273b877a3a31d0cfe78791e12efb6, I found 0 remaining confirmed P0s and 1 concrete remaining P1.** Six of the seven Round 3 items are closed. **R3-P1-01 remains partially open because an actual abstention fallback does not suppress the previously deployed trial prediction, which the runner can still score.**

This is a narrowly bounded repair within the existing closure checklist. I accept the other closures and am **not** requesting another architecture revision, new baseline, additional seeds, or a performance experiment before fixing it.

## 1. The single remaining P1

### R3-P1-01 residual: the engine returns abstain, but its public reader still predicts and receives utility

The frozen fallback rule is:

纯文本

`keep_best_valid_incumbent_or_abstain`

Trial branches deliberately lack incumbent authority. Consequently, when the budget is exhausted, both engines correctly choose the abstain action. However, that action only appears in the returned event dictionary: the previously installed trial remains deployable through the prediction reader.

The runner then calls that reader and scores its prediction without enforcing the affected domain’s abstention. [Frozen fallback rule, u5_manifest.py:78–90](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_manifest.py#L78-L90) · [Fallback implementation, u5_adaptive_flat.py:437–451](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_adaptive_flat.py#L437-L451) · [Runner scoring, u5_runner.py:141–154](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_runner.py#L141-L154)

### Independent reproduction

I executed the body of your existing test_option_b_scarce_predictions_never_gain_prior_authority fixture with its assertions unchanged, then inspected the public prediction after its exhaustion check.

I also reproduced the behavior with **DEFAULT_U5_BUDGET restored**, supplying an event ledger whose preceding work had already consumed the frozen **96 candidate evaluations**. This used the production process_event and predict_public_probe methods.

Both engines produced:

| Observation | U5TreeEngine | AdaptiveFlatEngine |
| --- | --- | --- |
| Existing fixture assertions | All pass | All pass |
| Budget configuration | Frozen default | Frozen default |
| Event candidate evaluations | 96 | 96 |
| Returned batch action | **abstain** | **abstain** |
| budget_exhausted | True | True |
| Subsequent public prediction status | **valid** | **valid** |
| Prediction | [0.5, 1.0, 1.5, 2.0] | [0.5, 1.0, 1.5, 2.0] |
| certified_closure | False | False |
| Utility using the runner’s scoring formula | **1.0** | **1.0** |

The original test’s zero-candidate-budget case exhibits the same discrepancy. Its final assertion checks the returned action, but never checks the subsequent public output. [Existing Option B regression, tests/test_u5_engines_g0.py:1471–1484](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/tests/test_u5_engines_g0.py#L1471-L1484)

**This is an invariant test, not a performance finding.** It does not establish that the planned 256-run development sweep will encounter this state, or that any supplied smoke utility was inflated by it.

### Exact source trail

| Stage | Exact location | What happens |
| --- | --- | --- |
| Trial has no incumbent authority | [u5_adaptive_flat.py:172–176](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_adaptive_flat.py#L172-L176) | trial_grounded / target_authority=False correctly denies authority |
| Exhausted Flat processing | [u5_adaptive_flat.py:1961–1973](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_adaptive_flat.py#L1961-L1973) | Computes no authorized incumbent, then returns the abstention fallback |
| Exhausted Tree processing | [u5_tree_engine.py:1686–1698](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_tree_engine.py#L1686-L1698) | Same behavior |
| Fallback itself | [u5_adaptive_flat.py:437–451](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_adaptive_flat.py#L437-L451) | Returns a dictionary; does not change deployable prediction state |
| Flat reader | [u5_adaptive_flat.py:1111–1120](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_adaptive_flat.py#L1111-L1120) | Still accepts and executes the retained trial |
| Tree reader | [u5_tree_engine.py:543–552](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_tree_engine.py#L543-L552) | Still accepts and executes the retained trial |
| Benchmark scoring | [u5_runner.py:151–154](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_runner.py#L151-L154) | Assigns ordinary predictive utility whenever the reader returns valid |

The same fallback helper is also used when candidate processing produces no eligible winner: [u5_adaptive_flat.py:2208–2216](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_adaptive_flat.py#L2208-L2216) and [u5_tree_engine.py:1942–1950](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_tree_engine.py#L1942-L1950).

### Why this is within the finite checklist

Round 3 explicitly allowed ordinary trial prediction while excluding protected-incumbent fallback. Your new test also explicitly distinguishes those capabilities.

The problematic condition is therefore precise:

> **After processing an event for the target domain, the engine has actually selected abstention, yet the output used for evaluation remains predictive.**

A trial can continue to predict between unrelated events. That permission does not resolve a contradiction between an actual target-domain abstention decision and the subsequent scored output.

The authority protections themselves remain intact here: no target receipt is minted, closure remains false, and donor authority is not acquired. **The remaining defect is the connection between the fallback decision and deployed output. Severity: P1.**

## 2. Minimum repair required

Preserve the historical trial, source provenance, and registry records. Make the affected domain’s actual abstention effective at the prediction boundary.

One acceptable implementation is a per-domain deployment state that:

1. Marks the domain as abstaining when processing selects action="abstain".
2. Makes both ordinary and public prediction readers return:
纯文本
  `status = abstained
predictions = None
certified_closure = False`
3. Clears that state on a subsequent eligible installation, permitted revision, or authorized reuse.
4. Preserves authorized-incumbent fallback and leaves unrelated domains unchanged.
5. Includes any prediction-affecting deployment state in the relevant deterministic execution-closure accounting.

An explicitly scoped output policy can achieve the same result. The essential requirement is agreement among the processing result, the public reader, and the runner’s score.

**Simply renaming abstain to mean “no update” would change the frozen fallback contract.**

Extend the existing regression past its final action assertion:

Python

`assert exhausted["action"] == "abstain"
assert exhausted["budget_exhausted"]

detail = engine.predict_public_probe(public_probe)
assert detail["status"] == "abstained"
assert detail["predictions"] is None
assert detail["certified_closure"] is False`

Also check that the corresponding runner endpoint receives abstention utility, while an authorized incumbent can still survive exhaustion. This is sufficient to address the demonstrated gap; it does not require another performance trial.

## 3. What I accept as closed

The repair list has contracted substantially. I am not reopening the accepted items.

| Round 3 item | Ruling at d38287363 | Evidence |
| --- | --- | --- |
| **R3-P1-01 — Option B capability split** | **Partially closed; one residual P1 above** | Trial deployment, donor provenance, source withdrawal, exact parameter binding, and separate trial_link behavior work; actual abstention is not enforced on readout |
| **R3-P1-02 — Live prior reachability** | **Closed** | Actual package-to-proposer check reaches all **6/2/3/2** direct templates and all six eligible modifier compositions across the regimes, under unchanged grammar limits |
| **R3-P1-03 — Canonical scalar lattice** | **Closed** | Both bounds produce exactly 1.234, encoded in **16 bits**; guard .17 uses **12 bits**; the deliberate one-ULP perturbation uses **80 bits** |
| **R3-P1-04 — Fixed measurement bins** | **Closed** | Same-bin observations receive identical Huber and Gaussian scores; extreme-tail checks retain the specified finite/`inf` behavior without NaN |
| **R3-P1-05 — Robust source curvature** | **Closed** | The live conditional helper returns $R^\top R=0.04000000000000001$ on the old counterexample; boundary fallback and selected-EB-matrix retention are connected to both engines |
| **R3-P1-06 — Locked cohorts and real runner** | **Closed for the identified cohort and aggregation requirements** | Eight-lineage override is TEST_ONLY; production cohort sizes are fixed; real records, canonical endpoint extraction, and query reconciliation are connected |
| **R3-P1-07 — Compute telemetry** | **Closed to the agreed measurement scope** | Numerical auxiliary work and event elapsed time are recorded; G3 remains explicitly a solve/evaluation proxy comparison |

These observations come from the pinned implementation, targeted numerical checks, and the existing G0 replay. [Numerical implementation](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_coding_and_eb.py) · [Live reachability check](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_benchmark_worlds.py#L696-L751) · [Locked runner](https://github.com/erzhu419/Assumption-Agent/blob/d38287363ce273b877a3a31d0cfe78791e12efb6/Hegel%20Machine/src/hegel_machine/u5/u5_runner.py#L234-L258)

I also accept the disclosed Round 4 edge-case closures on the inspected paths:

- **P0-1:** deactivation and trial grounding no longer regain authority through historical receipts; provenance remains available.
- **P0-2:** the locked runner passes detached, coordinate-only public probe inputs to the engines.
- **P1-1:** valid-prior destruction can be scored through actual retirement-region overlap, with the shared permutation-aware retirement guard.
- **P1-2:** B1 attribution compares immediately before and after canonical Event 4.
- **P1-3:** the specified in-event prediction accounting is present, and post-event read-only calls do not acquire event-ledger charges.

The positive G0 revision fixture independently produced **one validated propagation and one trial propagation**, each with maximum probe revision **3.0**, while preserving the protected sibling’s execution closure. Round 4 bundle and detailed receipts

## 4. Verification provenance and limits

I independently confirmed:

- **9/9 module hashes** match the pinned receipt.
- The **manifest hash** is:
纯文本
  `53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3`
- The bundled JSON matches the receipt retrieved from d38287363.
- 205110e73 adds only workflow documents; it changes no code, tests, scripts, or receipt.
- The comparison against 48a8a5bf5 shows **zero sealed U4 modifications**.
- **13/13 existing G0 Boolean checks pass** in this review environment.
- No development or confirmation performance sweep was executed during this audit. [Pinned commit](https://github.com/erzhu419/Assumption-Agent/commit/d38287363ce273b877a3a31d0cfe78791e12efb6) · [Post-pin workflow comparison](https://github.com/erzhu419/Assumption-Agent/compare/d38287363ce273b877a3a31d0cfe78791e12efb6...205110e730043835336d2c41fc193d28e3a0f1e9)

Two limits deserve explicit disclosure.

**First, I did not rerun the full 179-test pytest suite.** I verified the supplied exact-pin Codex report, replayed G0, and executed focused regression bodies and counterexamples. The full-suite result remains supported by your supplied independent audit.

**Second, my G0 replay did not reproduce every non-timing receipt field identically.** In this runtime—Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0—both NoPrior smoke utilities were approximately 0.83129012, versus 0.80474857 in the supplied receipt, and some evaluation counters differed. All 13 Boolean checks, the manifest, module hashes, reachability results, and positive revision checks passed.

I have not established the cause of that numerical difference, so **I am not classifying it as a second P1 or using it as performance evidence**. It does mean I cannot claim a bit-identical full receipt replay in this environment.

## 5. Final release decision

The fresh Codex PASS is correctly pinned and resolves the audit-provenance problem from Round 3. My disagreement is limited to the newly reproduced **abstention-to-output gap** that its existing regression does not inspect.

YAML

`verdict: REVISE_PHASE1_CODE
audited_code_commit: d38287363ce273b877a3a31d0cfe78791e12efb6

remaining_confirmed_P0: 0
remaining_confirmed_P1: 1

remaining_item:
  parent: R3-P1-01
  defect: >
    A target-domain abstention fallback leaves the prior trial
    publicly deployable, and the runner can score that prediction.

other_R3_items: CLOSED
disclosed_R4_edge_case_fixes: ACCEPTED_ON_INSPECTED_PATHS

module_hashes_verified: "9/9"
existing_G0_boolean_replay: "13/13 PASS"
full_non_timing_receipt_identical_in_review_runtime: false

u5dev_authorized_at_this_pin: false
u5conf_authorized: false
performance_sweeps_executed_by_this_audit: false

new_direction_proposed: false
disagreement_status: ONE_REPRODUCED_P1_VS_SUPPLIED_CODEX_PASS`

**Close this one output-contract defect symmetrically, add the post-abstention reader/scoring assertion, and obtain an exact-pin closure check. The next intended stage remains the original 16-lineage, four-regime, four-primary-arm development sweep—256 runs—with confirmation untouched.**

01_r4_closure_bundle.md文档打开文件
