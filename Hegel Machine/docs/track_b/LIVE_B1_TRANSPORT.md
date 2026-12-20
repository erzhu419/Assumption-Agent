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

The first command after the exports prints the HOLD message and exits 0 without importing the transport or SDK or writing files. The template is inactive, with blank authorization reference, expiry and evidence. Tests use temporary campaigns, mock code digests, a fake clock and wallet, and a socket and login guard.

The test suite uses the private C3-v2 calibration and C3-v5 custody evidence when available. Without them, it supplies deterministic curves for mock execution and readback and checks that production preflight refuses missing evidence. B1 scoring does not use calibration curves. Real execution still requires the frozen predecessor and calibration, and rejects injected loaders or preflight substitutions.

`--verify-grant-only` with `--grant PATH` checks an existing grant and the frozen predecessor offline. A grant alone or the execution flag alone leaves the CLI on HOLD. The only provider path requires both `--execute-b1-live` and `--grant PATH`. There is no target, plan, pricing, retry, purchase or successor option. Rejection or a failed execution exits nonzero. Unknown options exit 2.

## What needs independent review

* The operator must separately approve this exact scope and both live source files. The canonical SHA-256 over the grant omits only `grant_sha256`. It binds the contents but cannot authenticate the operator or prove provider admission. Protect the grant and campaign directories from replacement. Do not put credentials or account details in the reference or evidence.
* Both text fields must be printable, nonempty and trimmed. The authorization reference allows up to 256 characters and the provider evidence up to 1,024. Control characters, Unicode format characters and line breaks are invalid. The scope check rejects common negative or uncertain phrases, including “cannot”, “declined”, “unsupported”, “insufficient”, “hold” and “without”. The operator must still review the meaning of the evidence.
* Confirm provider acceptance of **162 operations, 38 MSR groups of up to 13, 228 rows in one request**. The validator checks this scope in the attestation and requires an affirmative boolean. An undocumented limit keeps B1 on HOLD. Confirm standard v1.1 readback and reset start positions independently. SDK 1.0.0 does not expose a separate initial motor-position reading through this interface. The timing model assumes zero starts. The first B1 command sequence sets both motors and replay checks their returned echoes.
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

Under the lock the runner saves the grant and starts the event log. It syncs `transition-0.json` at the default authority root first, then at a distinct override, before opening. Failure at the default root prevents any override intent. Failure at the override leaves the default slot consumed. Any existing intent, including a partial write, permanently reserves all 90 credits of authority.

## Timing and release

The main-thread POSIX watchdog requires an unused `ITIMER_REAL`. Stress admission charges at least 5 seconds for preopening, 27 for boot and 6 for cleanup. The stress request costs 48.084545 seconds. A grant can reserve 1–3 seconds for host work, leaving 2.915455 to 0.915455 seconds of margin. A larger reservation makes admission stricter. Dispatch still caps measured preparation at 1 second, and frozen replay caps preparation plus evaluation at 1 second. A request must take more than zero and less than 54 seconds.

The API exposes `expires_on` as a Unix timestamp. The installed `causalchamber` 1.0.0 constructor in `chamber.py` lines 175–182 does not retain it on the returned `Session`. The wrapper enforces the earliest of `expires_on`, `expires_at` and `deadline_remaining_s` whenever supplied. Numeric values must be positive and finite. An absolute `expires_at` can also be timezone-aware text or a timezone-aware datetime. Invalid, expired or insufficient deadlines prevent dispatch. The local 90-second cap applies even when none of these fields is available.

Clock readings must be finite and monotonic from login through capture and postflight. Invalid preopening timing prevents booking. After intent, a failed clock read is flagged in `clock_errors` and the last valid timestamp is retained for safe cleanup and sealing. Such a trace cannot pass. A returned session gets one cleanup attempt, including after a request exception. The receipt records both cleanup endpoints, the gap after receipt and the actual duration from booking through cleanup. Replay charges the larger of 6 seconds and the entire gap plus cleanup time. Passing requires receipt by the request cutoff, cleanup by the effective deadline, and both actual session time and total charged time within 90 seconds.

## Evidence and decision

The private output directory contains the following files.

| File | Contents |
| --- | --- |
| `b1_grant_copy.json`, `events.jsonl` | Exact grant fields, inspection, dispatch wire, raw seal and outcome |
| `raw_sdk_response.csv` or `raw_sdk_response_quarantine.json` | Original SDK CSV bytes or a tagged snapshot. The private receipt distinguishes an absent response from a returned null. |
| `b1_private.json` | Raw schema, converted rows, CSV verification, clocks, sanitized interruptions, activity counts, postflight errors and projected transaction history |
| `b1_screen.json` | Frozen replay evidence and digest, with final pass flags gated by reconciliation |
| `b1_billing_reconciliation.json` | Wallet delta, fresh transaction evidence and matching result |
| `b1_public.json` | Decision and holds without provider identifiers |
| `b1_custody_manifest.json` | Intent digest and exact file SHA-256 values |

CSV sealing precedes conversion. Only the complete 228-row, 100-column SDK schema can pass. Discrete integer-valued floats become integers, fractional values stay fractional, and duplicate names retain ordered pairs. Standard B1 does not produce images. An unexpected `(DataFrame, images)` response fails closed. Its quarantine JSON preserves the measurement CSV as UTF-8, its SHA-256, schema and image count, shapes and dtypes. It omits the image pixels.

Before publishing a pass, the runner checks numeric CSV round trips at the column precision, including the sign of floating-point zero. Precision loss in mixed object columns forces a failed decision that can still be verified. Replay receives the planned B1 identities and the measured boot time. The journal binds the manifest, receipt and screen in `transition-1.json`. Offline `verify_b1_sealed_bundle(output_dir, campaign_dir)` checks the chain, clock trace, CSV result, replay and billing from disk. Its optional `knots_loader` supports mock readback. The default requires the pinned calibration. Preserve the entire campaign for separate review and mirroring.

## Financial reconciliation

The two histories must each contain at most 20 rows, newest first. The second cannot shrink. Fresh transactions form a contiguous prefix, followed by the unchanged prior history. Only a full 20-row result may drop the oldest suffix. If present, the newest prior balance must equal 484. Each new row requires a unique transaction ID and an explicit integer balance.

A booking requires one new charge of −90 with balance 394 for a new session ID. A positive refund or reconciliation must be newer than the charge, for the same session, and show the final wallet balance. A zero refund requires the charge alone. The final wallet must be between 394 and 484 with no active sessions or experiments. Failed postflight reads leave the corresponding values null and block reconciliation. The private `postflight_errors` map records only sanitized exception classes by operation.

A refusal before opening or an SDK `UserError` with status 400, 401, 402, 403, 409 or 422 requires unchanged history and wallet to reconcile as uncharged. `LabError`, including HTTP 404, leaves opening uncertain. Recovery may stop a session by ID only when exactly one new session matches the chamber and any supplied configuration, no experiment is active, the wallet is 394 and one fresh matching charge proves the debit. Without this proof the runner leaves the session alone. Postflight can still identify an already closed booking from complete financial evidence. An unresolved opening or missing final transition requires manual review.

**Every consumed attempt remains frozen**, including a clean refusal, refund, unresolved incident or pass. Only a successful conditioning screen with verified billing can set `conditioning_screen_passed`. Washout stays null. Reset, reference population and P1 qualification remain false. B2–B4 and P1 remain held.
