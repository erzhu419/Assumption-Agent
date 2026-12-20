# Turn 19 offline review

`TRACKB-BRIDGE-B255-v1` is an engineering rehearsal. Its ledger authorizes zero credits. No result qualifies a reset, a reference population, a controller, or P1. P0 remains closed. The recorded balance of 484 is historical. No balance query, session, purchase, or live command is part of this tool.

## Reproduce the review

Run from the worktree root with the local Track B environment, original Turn 18 attachments, and both sealed archive mirrors available.

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="Hegel Machine/src:Hegel Machine/scripts"
export PYTEST_ADDOPTS="-p no:cacheprovider"
PY=/home/erzhu419/.venvs/trackb/bin/python
REF=workflow/02_p0_pilot/attachments_gpt_trackb_r18/TrackB_Turn18_Bridge_Contract_extracted
PYTHONPATH="$PYTHONPATH:Hegel Machine/tests" "$PY" -W error "$REF/selector_probes.py"
"$PY" -W error "$REF/check_estimates.py"
"$PY" -W error "Hegel Machine/scripts/track_b/verify_bridge_b255_offline.py"
/home/erzhu419/.venvs/trackb/bin/pytest -W error -p no:cacheprovider "Hegel Machine/tests"/test_track_b*.py
```

The verifier has no launch flags. It checks the P0 closure, P1 hold, certificates, 68 custody files, archive mirrors, and exact L2 calibration bytes before publishing to `workflow/02_p0_pilot/bridge_b255/`. It recomputes source pins at the end. A nonzero exit means the new rehearsal did not verify. The last published summary can still describe an earlier run.

## Inspect the output

| Artifact | Review question |
| --- | --- |
| `bridge_ledger_inactive_v1.json` | Are all authority and spending counters zero, with the original 90, 110, 110, 90 caps? |
| `order_commitment.json` | Which single arm order does the synthetic positive run use? |
| `plan_manifest.json` | Do all 15 schedules match their fixture, wire strings, ordered frame roles and intervention indicators? |
| `timing_watchdog_audit.json` | Does the worst remaining branch fit after host work and cleanup? |
| `branch_audit.json` | Do both orders and all three remedies preserve public decisions, and does every merged variant fail the prefix counterexample? |
| `B*_private.json`, `B*_public.json`, `B*_screen.json` | Which synthetic rows, permitted observations and score calculations produced the result? |
| `failure_*.json` | Where did each independent negative rehearsal stop? |
| `rehearsal_summary.json` | Do the output SHA-256 values, synthetic receipts, two-day checks and holds agree? |

The fixture digest covers the original indented JSON bytes. Wire and row digests use compact, key-sorted JSON with list order preserved. The summary is published last and hashes the other files. Repeating the command with identical source and evidence produces identical artifact bytes. A test edit changes the ledger and order commitment digests.

The dry journal charges full synthetic gross at intent and freezes until successful reconciliation. Each negative rehearsal starts a fresh counterfactual journal and stops at its designated block. No journal modifies the inactive ledger. The nominal 400 gross would need a 471 funded envelope. Neither the 71 contingency credits nor the 13 outside that envelope are available for another booking.

The verifier groups observations into one list per response before injecting failures. Replay seals each complete response before checking embedded IDs, column identity, finite measurements, and clock order. A flat fixture of ambiguous length stops at the first boundary and retains the full input under `unpartitioned_payload`. Repricing uses the highest of the previous floor, supplied metadata, and rates inferred from device timestamps, ordered writes, motor travel, and request wall time.

Reconciliation requires both the exact timing record and the original replay result. It recomputes the screen and records the response lengths, digests and timing boundaries. Supply the journal's `records` as the `receipts` argument to `evaluate_days`. The two-day flag requires a successful B1 and separate, linked B2 and B3 receipts matching the evaluated rows and schedules.

## Interpret the screens

* B1 uses all six signed, adjacent comparisons. A point-screen pass leaves washout unknown.
* B2 and B3 use immutable B255 knots from the original failed L2 calibration. The synthetic fixture constructs consistent IR and VIS readings for a code check. This construction provides no independent evidence of predictive accuracy. The evaluator freezes predictions before matching nominal outcomes. Reported intervals retain crossed-floor uncertainty for mistaken decisions. Two-day comparisons require separate journal entries on distinct Zurich dates at least 24 hours apart.
* B4 uses a fixed A− stress and a deterministic rehearsal seed. Only the prefix and assigned diagnostic VIS readings enter the public projection. The policy commits once per arm. Each objective uses differences within a request. The wall sensitivity includes the full locked feedback request. The shadow audit demonstrates that merging the prefix and diagnostic can expose a failed path to the probe. Cost equality is unavailable if either path lacks measurements.
* Device rows, wall timing metadata, dates and wallet receipts are synthetic. The verifier times local parsing, checking, policy decisions and custody writes. It records whether these fit the fixed host budgets. It omits variable runtime samples from reproducible files. Neither SDK serialization nor the 118 estimator comparisons establish server acceptance, latency or hardware safety.

## R58 production evidence

The versioned B255 selector validates a single qualification record against every supplied copy and requires affirmative evidence at its source. A fresh fingerprint cannot remove an acquisition hold. Historical 35° and 45° replay retains the original fingerprint format.

Each stress must supply exact common-denominator joint, completion, calendar and admission counts, with full-data joint successes or both endpoints. A count summary carries `replicates` and `successes` or the simulator's `hits`. Duplicate counts, rates and intervals must agree. Raw endpoints use the full trial universe. Explicit `endpoint_basis="completed"` uses the completion count for the endpoint intersection. All five regenerated null cells and their reported maximum are mandatory.

The production selector rejects denominators above one billion before evaluating quantiles. The one-sided 95% Clopper–Pearson limits must establish power of at least 0.80 and maximum null rejection probability of at most 0.055. Direct binomial upper- and lower-tail tests must agree with the corresponding limits. The selector rejects nonfinite results and reprices any supplied `cost`, `cost_model` or `budget` against the frozen design.

Each row supplies a common nonempty `training_manifest` of stream IDs and a `validation_manifest` with `stress`, `design_fingerprint`, `admission_rule`, `null_method="regenerated"`, `power_stream` and `null_streams` keyed by the five null cells. IDs must be unique across the independent streams and disjoint from training. These checks establish internal consistency of the declared evidence. They cannot authenticate how the simulations were run. The existing translated-null R58 screens remain exploratory.
