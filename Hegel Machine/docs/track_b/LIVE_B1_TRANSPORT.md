# B1 transport review

**HOLD.** This change supplies code for offline review. No grant, provider admission, hardware result or spending authority accompanies it. P0 stays closed. The frozen B255 verifier and ledger remain disconnected.

## Offline checks

Run from `Hegel Machine/` with the Track B environment.

```bash
export PATH="/home/erzhu419/.venvs/trackb/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts:tests
export PYTEST_ADDOPTS="-p no:cacheprovider"
python -W error scripts/track_b/run_b1_live.py
python -W error scripts/track_b/run_b1_live.py --print-grant-template
pytest -W error tests/test_track_b_live_b1.py
```

The default command prints HOLD and exits 0 without writing files or importing the transport or SDK. The template is inactive. Its authorization reference, candidate commit, expiry and evidence are blank, and both confirmation flags are false. An optional `--campaign-dir PATH` selects the resolved directory for the template.

Tests use temporary campaigns, mock source digests, synthetic account data and clocks, and guards against network access and login. The SDK tests pass local replies through the installed constructor and stop methods. With private C3-v2 calibration or C3-v5 custody unavailable, the tests use deterministic curves for mock replay and check that real preflight refuses missing evidence. B1 scoring does not use the curves. Live execution requires the frozen predecessor and pinned calibration, and rejects injected loaders and preflight substitutions.

`--verify-grant-only` with `--grant PATH` checks the grant, local Git revision, runtime source bytes and frozen predecessor offline. An explicitly supplied campaign path must also match. A grant alone or the execution flag alone leaves the CLI on HOLD. The only provider path requires both `--execute-b1-live` and `--grant PATH`. There is no target, plan, pricing, retry, purchase or successor option. Rejection or a failed execution exits nonzero. Unknown options exit 2.

## What needs independent review

A separate operator authorization must cover this exact scope. The canonical SHA-256 omits only `grant_sha256`. It binds the contents but cannot authenticate the operator or prove provider admission. Protect the grant and campaign directories against replacement. Keep credentials and account details out of references and evidence.

* `approved_transport_commit` is the independently reviewed 40-character lowercase Git SHA, distinct from the frozen predecessor. Read-only preflight compares it to `git rev-parse HEAD` and checks both runtime blobs from `git show` against `live_b1_code_sha256` and the working files. A missing repository, unapproved revision or local runtime drift blocks execution.
* `campaign_dir` is the normalized, absolute campaign path. Together with the safe `output_dir` leaf it names the full evidence destination. The default root appears in the inactive template. An override requires explicit approval of that root.
* `provider_limits_confirmed` must be true. `provider_limits_evidence` must confirm **162 operations, 38 MSR groups of up to 13, 228 rows in one request**. An undocumented limit keeps B1 on HOLD.
* `readback_and_start_positions_confirmed` must be true. `readback_and_start_positions_evidence` must independently confirm the standard 1.1 readback schema and zero start positions for both motors (`pol_1=0, pol_2=0`). SDK 1.0.0 offers no separate initial position measurement here. The first echoes follow movement commands. The receipt binds the evidence digest, any boolean inspection observation and their effective result. A contradictory observation prevents dispatch. There is no preliminary measurement.
* The operator reference is limited to 256 characters and each evidence field to 1,024. Text must be printable, nonempty and trimmed. The validator rejects common negative or uncertain wording. Independent review must still establish the meaning and provenance of both attestations.
* The hardware scope is interactive `lt-aeon-dlpv`, Light Tunnel Mk2, standard v1.1, codebase `181cb9027176ae615ad878ac1578ea156609f927`. The single ordered request has 124 SET, 38 MSR, zero WAIT and zero discarded frames.
* Preflight rebuilds the inactive ledger, including the 68 custody files, mirrors, certificates, closure, inactive P1 record, calibration, fixture and 14 source hashes. The two live source pins use paths relative to `Hegel Machine/`. The grant is checked again before the durable intent. Expiry is checked before booking and dispatch.

| Reviewed object | Pin |
| --- | --- |
| Offline commit | `27dd8fc1688cd2abcb02b12954fcbab0fabc4a40` |
| Executable bundle | `c9042218dd2b310a627c3bd1d0114bf10015698733bcc899e7bb6b1d7d3c2b0e` |
| Inactive ledger | `a74a2663015cb3753696fdf148f318f7bd60c76d5c99bbb472ef22f4bffea679` |
| Commit manifest | `3ed264ce7eba8c0b01c60f073a31ec795f1a7c533fe680d608ecc9e13dcd4524` |
| Published rehearsal, sorted 30-file manifest | `d5acc5f46c9dfd8ac95789de25e887a9a50569460cc201c933cf7b7e4e3caeb0` |
| Ordered B1 plan | `b4367d36d3fd93e4e2e4a2c799f18cd4d766207f60de9a418d58fa929c6c4c7a` |
| Wire list | `fd5aed7ab1d2044108bdebd1354e802bb18bd4abe6e59fc9f376365e9336181e` |
| Single request | `27af6e4c61bd577f5ec43ef33358c664c2a40b9c6ca9288644d1d1131eaae6f8` |
| Frame map | `b8d87ac3aa7bd624df952ed7ac72507a7bbf5600697b0352fb1deaab2e3bd618` |

## One attempt

The default campaign is `workflow/02_p0_pilot/bridge_b255_live_b1/`. Use a private POSIX filesystem with working exclusive creation, nonblocking `flock`, directory `fsync` and no symlinks. Directories use mode 0700 and evidence files use 0600. For a live `--campaign-dir PATH` override, the runner locks and records the same transitions at the default root too. The override holds the evidence files. All invocations must share the same protected default root. Copying or deleting the authority directory defeats local one-use accounting.

Before provider access the runner rejects a held lock, an existing transition or an occupied output name. It compares open directory descriptors to avoid locking an alias of the default root twice. An interrupted SDK login propagates as `KeyboardInterrupt` before any intent or booking. The CLI reports a stop on HOLD.

Preflight requires a 484-credit wallet, empty session and experiment lists, and a ready idle chamber. Any queued or running experiment on the account blocks the attempt before intent, even on a different chamber. The SDK adapter requires both lists and projects only session and chamber IDs, optional session configuration, experiment IDs and status. Notes, tags and account details stay out of the journal.

The runner checks for consumed slots before comparing the locked directory to the approved campaign path. Under the lock it saves the grant and starts the event log. The intent binds `campaign_root`, `authority_root`, the output leaf and the reviewed revision. The runner syncs `transition-0.json` at the authority root first, then at a distinct override, before opening. Any existing intent, including a partial write, permanently reserves all 90 credits of authority.

The same order applies to `transition-1.json`. If the authority write fails, the override cannot finalize. A failure at either root leaves the attempt frozen for manual review. **A standalone public file is provisional.** Before accepting a result, `verify_b1_sealed_bundle` checks the opened campaign directory and requires exactly two transitions at each bound root, byte-identical across roots. Keep both directories available for verification.

## Timing and release

The POSIX watchdog requires the main thread, an unused `ITIMER_REAL` and unblocked `SIGALRM` before each SDK operation. Ordinary calls also check elapsed time on return. A late opening handle or batch response stays available for a single release attempt and evidence capture. A missed cutoff prevents a pass.

The record preserves the actual monotonic `login_start`, `login_end`, `first_adapter_clock` and booking start `t0`. They must be finite and ordered. Preopening time includes the entire interval from login start to booking. Stress admission charges at least 5 seconds for preopening, 27 for boot and 6 for cleanup. The stress request costs 48.084545 seconds. A grant can reserve 1–3 seconds for host work, leaving 2.915455 to 0.915455 seconds of margin. Measured preparation plus evaluation remains capped at 1 second. A request must take more than zero and less than 54 seconds.

The installed `causalchamber` 1.0.0 constructor discards the opening expiry. During the single `new_session` call, the adapter temporarily wraps the lab client's request method to capture `expires_on`, `started_on` and `duration_seconds` from the existing `POST /sessions` response. It restores the original method in `finally`. No additional HTTP request is made.

Admission requires an authoritative provider deadline. It selects the earliest bound from the opening response and the session's `expires_on`, `expires_at` and `deadline_remaining_s`. Numeric values must be positive and finite. Absolute timestamps use Unix seconds. An `expires_at` string or datetime must include a time zone. The receipt seals all sources, the selected raw value, the UTC observation and expiry, and the monotonic cutoff. Readback reconstructs the conversion and applies both the provider limit and the local 90-second budget. A missing, invalid, expired or insufficient bound prevents dispatch and still requires release.

The runner records receipt immediately on return. A failed clock sample retains the last valid timestamp and flags the phase in `clock_errors`. Such a trace cannot pass. A returned handle gets one stop attempt even if a receive or release sample fails. The receipt records both cleanup endpoints, the gap after receipt and the duration from booking through cleanup. Replay charges the larger of 6 seconds and the entire gap plus cleanup time. Passing requires timely receipt and release, with both actual session time and total charged time within 90 seconds.

## Evidence and decision

The private output directory contains the following files.

| File | Contents |
| --- | --- |
| `b1_grant_copy.json`, `events.jsonl` | Exact grant fields, inspection, dispatch wire, raw seal and outcome |
| `raw_sdk_response.csv` or `raw_sdk_response_quarantine.json` | SDK DataFrame reserialization or a tagged snapshot. The private receipt distinguishes an absent response from a returned null. |
| `b1_private.json` | Raw schema, converted rows, CSV verification, clocks, sanitized interruptions, activity counts, postflight errors and projected transaction history |
| `b1_screen.json` | Frozen replay or an interrupted processing summary, with final pass flags gated by reconciliation |
| `b1_billing_reconciliation.json` | Wallet delta, fresh transaction evidence and matching result |
| `b1_public.json` | Decision and holds without provider identifiers |
| `b1_custody_manifest.json` | Intent digest and exact file SHA-256 values |

The raw file is synced before conversion. `raw_sdk_response.csv` contains the UTF-8 reserialization of the SDK DataFrame using `to_csv(index=False)`. Original HTTP multipart bytes are unavailable at that boundary. A pass requires the complete 228-row, 100-column schema and an unnamed default `RangeIndex(0, 228, 1)`. The receipt records index type, dtype, names, range and default-index status. Unexpected indexes go to quarantine with typed index values, indexed CSV and its digest when serialization succeeds.

Quarantined DataFrames retain ordered typed cells, schema, available CSV text and SHA-256 values. Unsupported dtypes, including extended-precision floats, and unexpected `(DataFrame, images)` tuples cannot qualify. Image metadata includes counts, shapes and dtypes. Pixels are omitted. Typed values distinguish NumPy half and single precision from Python floats even when CSV spellings coincide.

The runner checks numeric CSV round trips at the column precision, including the sign of floating-point zero. Only float16 and float32 columns allow their shorter decimal spellings. Float64 and numeric object values require decimal agreement with the retained readings. Discrete integer-valued floats become integers, fractional values stay fractional, and duplicate names retain ordered pairs. Precision loss blocks a pass.

Ordinary Ctrl-C with the default handler is deferred during the attempt. A catchable interruption during clock sampling, CSV serialization, conversion or replay leaves a sanitized phase diagnostic. Interrupted CSV serialization falls back to typed quarantine. A failed conversion may leave no converted rows. The sealed return, postflight observations, billing record and a failed summary still bind the actual response count. Readback reproduces an interrupted summary without retrying the failed step. Process death or storage failure can leave an incomplete chain. No interruption releases the slot.

The journal binds the manifest, receipt and screen in the final transition. Offline `verify_b1_sealed_bundle(output_dir, campaign_dir)` checks both chains when applicable, clock and start evidence, CSV or quarantine, replay and billing from disk. Its optional `knots_loader` supports mock readback. The default requires the pinned calibration.

## Financial reconciliation

The two histories must each contain at most 20 rows, newest first. The second cannot shrink. Fresh transactions form a contiguous prefix, followed by the unchanged prior history. Only a full 20-row result may drop the oldest suffix. If present, the newest prior balance must equal 484. Each new row requires a unique transaction ID and an explicit integer balance.

A booking requires one new charge of −90 with balance 394 for a new session ID. A positive refund or reconciliation must be newer than the charge, for the same session, and show the final wallet balance. A zero refund requires the charge alone. The final wallet must be between 394 and 484 with no active sessions or experiments. Failed postflight reads leave the corresponding values null and block reconciliation. The private `postflight_errors` map records only sanitized exception classes by operation.

A refusal before opening or an SDK `UserError` with status 400, 401, 402, 403, 409 or 422 requires unchanged history and wallet to reconcile as uncharged. `LabError`, including HTTP 404, leaves opening uncertain. Recovery may stop a session by ID only when exactly one new session matches the chamber and any supplied configuration, no experiment is active, the wallet is 394 and one fresh matching charge proves the debit. Without this proof the runner leaves the session alone. Postflight can still identify an already closed booking from complete financial evidence. An unresolved opening or missing final transition requires manual review.

Both stop methods retain only the returned session and chamber identifiers, configuration, refund, unused seconds and session timing. Supplied identifiers and timing must agree with the booking. The integer refund and whole unused seconds must match the ledger, even if the response arrived late. Every close error, including HTTP 409, retains a sanitized diagnostic and blocks a pass even if billing reconciles.

Discovery preserves the projected wallet, active sessions, experiment count, fresh transactions, stopped ID and sanitized errors. Recovery errors, competing activity, conflicting identity or configuration, and changed or missing transactions keep the opening unresolved. The final history must retain the exact recovery transactions, including IDs and intermediate balances. Execution and readback apply the same checks.

**Every consumed attempt remains frozen**, including a clean refusal, refund, unresolved incident or pass. Only a successful conditioning screen with verified billing can set `conditioning_screen_passed`. Washout stays null. Reset, reference population and P1 qualification remain false. B2–B4 and P1 remain held.
