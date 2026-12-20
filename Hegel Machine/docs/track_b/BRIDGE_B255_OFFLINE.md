# Turn 21 offline review

`TRACKB-BRIDGE-B255-v1` is an engineering rehearsal. Its ledger authorizes zero credits. No result qualifies a reset, a reference population, a controller, or P1. P0 remains closed. The recorded balance of 484 is historical. No balance query, session, purchase, or live command is part of this tool.

## Reproduce the review

Run from the worktree root with the local Track B environment, original Turn 18–20 attachments, and both sealed archive mirrors available. Live B1 and all successors remain on HOLD.

```bash
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="src:scripts:tests"
export PYTEST_ADDOPTS="-p no:cacheprovider"
PY=/home/erzhu419/.venvs/trackb/bin/python
PILOT="$PWD/workflow/02_p0_pilot"
REF="$PILOT/attachments_gpt_trackb_r18/TrackB_Turn18_Bridge_Contract_extracted"
PROBES="$PILOT/attachments_gpt_trackb_r19/TrackB_Turn19_Probes.py"
TURN20="$PILOT/attachments_gpt_trackb_r20/TrackB_Turn20_Probes.py"
V5="$PILOT/live_lt_aeon_dlpv_c3_v5/pilot_calibration.json"
V2="$PILOT/live_lt_aeon_dlpv_c3_v2/pilot_calibration.json"
cd "Hegel Machine"
"$PY" -W error "$TURN20"
"$PY" -W error "$TURN20" --v5 "$V5"
"$PY" -W error "$TURN20" --v5 "$V5" --v2 "$V2"
"$PY" -W error "$PROBES"
"$PY" -W error "$PROBES" --calibration "$V2"
"$PY" -W error "$PROBES" --calibration "$V5"
"$PY" -W error "$REF/selector_probes.py"
"$PY" -W error "$REF/check_estimates.py"
"$PY" -W error scripts/track_b/verify_bridge_b255_offline.py
/home/erzhu419/.venvs/trackb/bin/pytest -W error tests/test_track_b*.py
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

The ledger identifies `0bcaa7c41de9f480e4ea59ece454966495176613` as `parent_commit`. Its `executable_bundle_sha256` hashes the source map, including `p1_planning.py`. After external review, `bind_executable_commit(ledger, commit_sha)` binds the reviewed SHA to the ledger, parent, bundle and a snapshot of the source map. The manifest and its nested map are read-only. Use `canonical(manifest)` for the JSON bytes. The verifier never infers a reviewed commit from the checkout.

The dry journal charges full synthetic gross at intent and freezes until successful reconciliation. Each negative rehearsal starts a fresh counterfactual journal and stops at its designated block. No journal modifies the inactive ledger. The nominal 400 gross would need a 471 funded envelope. Neither the 71 contingency credits nor the 13 outside that envelope are available for another booking.

Replay counts planned requests, attempts and received envelopes separately. It seals each reached response before checking rows or request timing. `[]` means no response and `[[]]` means one empty response. An ambiguous nonempty flat fixture stops at the first boundary and retains the input under `unpartitioned_payload`. Admission charges preopening and boot once, rejects a higher duplicate boot observation and reserves remaining host work and cleanup against both deadlines. Repricing retains the highest supplied or inferred timing floors.

Each received envelope must have a matching sealed record. Malformed readings such as finite NumPy scalars, arrays, decimals and missing-value sentinels carry a `__custody_type__` tag and a JSON value. A JSON round trip preserves their rejection and the screen digest. Nonfinite floating-point readings retain their string representation.

Identity and discrete fields must match the planned scalar type and value. The seal retains rejected NumPy text verbatim and bytes in hexadecimal. Before recording a receipt, the journal repeats the decision from the JSON-sealed prefix and checks the full screen digest. An ambiguous fixture must reproduce its failure from the preserved unpartitioned payload.

Reconciliation replays the received prefix with the recorded timing and any sanitized R56 `InterruptionEvent` for open, request or close. A request interruption excludes that envelope and its successors. After all expected envelopes arrive, a close interruption remains in the receipt even if the last response or its timing fails validation. Reconciliation verifies the full screen digest. A known charge, refund and balance can settle a failed attempt while progression stays frozen across restarts. Uncertain openings and unknown transactions remain unresolved.

Before publication the verifier reloads all eight screen/private/public file sets, matches each full replay to its receipt and repeats the two-day evaluation. Synthetic debits stay in receipts and summary screens. Supply the journal's `records` as `receipts` to `evaluate_days`. The two-day flag requires a successful B1 and linked B2 and B3 receipts. Reduced day reports reject unknown fields and contradictory replay metadata.

## Interpret the screens

* B1 uses all six signed, adjacent comparisons. A point-screen pass leaves washout unknown.
* B2 and B3 use immutable B255 knots from the original failed L2 calibration. The synthetic fixture provides no independent evidence of predictive accuracy. The evaluator freezes predictions before matching nominal outcomes. Each first sweep checks intended-action error by state and weight at K=1 and 12. A breach stops before request two and records `D_lock_partial` and the missing sweep. Only both sweeps can establish `D_lock`, including all cross-sweep checks. Two-day comparisons require separate journal entries on distinct Zurich dates at least 24 hours apart.
* B4 uses a fixed A− stress and a deterministic rehearsal seed. Only the prefix and assigned diagnostic VIS readings enter the public projection. The policy commits once per arm. Each objective uses differences within a request. The wall sensitivity includes the full locked feedback request. The shadow audit demonstrates that merging the prefix and diagnostic can expose a failed path to the probe. Cost equality is unavailable if either path lacks measurements.
* Device rows, wall timing metadata, dates and wallet receipts are synthetic. The verifier times local parsing, checking, policy decisions and custody writes. It records whether these fit the fixed host budgets. It omits variable runtime samples from reproducible files. Neither SDK serialization nor the 118 estimator comparisons establish server acceptance, latency or hardware safety.

## R58 production evidence

The versioned B255 selector validates a single qualification record against every supplied copy and requires affirmative evidence at its source. A fresh fingerprint cannot remove an acquisition hold. Historical 35° and 45° replay retains the original fingerprint format.

The selector recomputes mode-specific cycle bounds, normalized remedy errors and minimum trial separation when the underlying measurements are supplied. Errors and censoring bounds must stay below 0.040, and conditional bias, switch transients and cycle bounds below 0.010. L3 separation must exceed its envelope and the chosen primitive must meet accuracy and signal-dependent gap limits. Nested certificates must preserve active B255 scope through lists and tuples. Historical parent illumination remains separate.

The selector checks remedy row flags and keyed partners. It recomputes diagnostic accuracy and separation from two-pass trials and compares the recorded timings with the trial medians. Paired submissions must fit their wall times and evaluator totals. Simultaneous IR contributes zero evaluator device time.

Each L4 arm must cover recorded submissions and mandatory time for remaining operations. Setup must exceed washout, each batch must exceed request overhead and restoration must take positive time. The selector apportions measured VIS device time exactly across deliveries and counts it once within service time. Equality with the combined minimum is permitted only for a fully recorded arm that exceeds the physical lower bound.

Each stress must supply exact common-denominator joint, completion, calendar and admission counts, with full-data joint successes or both endpoints. A count summary carries `replicates` and `successes` or the simulator's `hits`. Duplicate counts, rates and intervals must agree. Raw endpoints use the full trial universe. Explicit `endpoint_basis="completed"` uses the completion count for the endpoint intersection. All five regenerated null cells and their reported maximum are mandatory.

When full-data joint hits are implicit, raw endpoint hits L and U, completions C and joint successes J among N trials must satisfy `max(0, L + U + C - 2N) <= J <= min(L, U, C)`. Only calendars with initial losses can consume reserve slots. Exhausted calendars consume their full allocation, and initial losses on other calendars require separate replacements. The counters must admit a common exhaustion count even when it is omitted. Broken bookings limit retained four-session blocks in adaptive designs. Locked designs count complete pairs within each booking, including the completed prefix of an interrupted booking. Nonzero retained effects require at least one feasible matched unit even if the unit count is omitted. Booking failure fractions must equal integer counts divided by total bookings. When no booking exceeds its cap, the 95th percentile calendar duration cannot exceed the sum of booking caps, even after a watchdog failure. Resampling units and cluster counts follow the design and stress.

The production selector rejects denominators above one billion before evaluating quantiles. The one-sided 95% Clopper–Pearson limits must establish power of at least 0.80 and maximum null rejection probability of at most 0.055. Direct binomial upper- and lower-tail tests must agree with the corresponding limits. The selector rejects nonfinite results and reprices any supplied `cost`, `cost_model` or `budget` against the frozen design.

Each row supplies a common nonempty `training_manifest` of stream IDs and a `validation_manifest` with `stress`, `design_fingerprint`, `admission_rule`, `null_method="regenerated"`, `power_stream` and `null_streams` keyed by the five null cells. IDs must be unique across the independent streams and disjoint from training. These checks establish internal consistency of the declared evidence. They cannot authenticate how the simulations were run. The existing translated-null R58 screens remain exploratory.
