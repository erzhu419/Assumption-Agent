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

Tests use temporary campaigns, mock source digests, synthetic account data and clocks, and guards against network access and login. Local replies at `HTTPAdapter.send` exercise Requests, the installed SDK constructor, multipart parser and both stop methods. With private C3-v2 calibration or C3-v5 custody unavailable, the tests use deterministic curves for mock replay and check that real preflight refuses missing evidence. B1 scoring does not use the curves. Live execution requires the frozen predecessor and pinned calibration, and rejects injected loaders and preflight substitutions.

For offline cross-version verification, run the Turn 37 probe with `TRACK_B_T37_PEER` set to the other Python executable, then swap interpreters. Use `TRACK_B_T37_PEER_PATH` if the reader needs a separate `PYTHONPATH`. Each process must have causalchamber 1.0.0. The writer verifies the sealed bundle locally before the reader checks the same files.

`--verify-grant-only` with `--grant PATH` checks the grant, local Git revision, runtime source bytes and frozen predecessor offline. An explicitly supplied campaign path must also match. A grant alone or the execution flag alone leaves the CLI on HOLD. The only provider path requires both `--execute-b1-live` and `--grant PATH`. There is no target, plan, pricing, retry, purchase or successor option. Rejection or a failed execution exits nonzero. Unknown options exit 2.

## What needs independent review

A separate operator authorization must cover this exact scope. The canonical SHA-256 omits only `grant_sha256`. It binds the contents but cannot authenticate the operator or prove provider admission. Protect the grant and campaign directories against replacement. Keep credentials and account details out of references and evidence.

* `approved_transport_commit` is the independently reviewed 40-character lowercase Git SHA, distinct from the frozen predecessor. Read-only preflight compares it to `git rev-parse HEAD` and checks both runtime blobs from `git show` against `live_b1_code_sha256` and the working files. A missing repository, unapproved revision or local runtime drift blocks execution.
* `campaign_dir` is the normalized, absolute campaign path. Together with the safe `output_dir` leaf it names the full evidence destination. The default root appears in the inactive template. An override requires explicit approval of that root.
* `provider_limits_confirmed` must be true. `provider_limits_evidence` must confirm **162 operations, 38 MSR groups of up to 13, 228 rows in one request**. An undocumented limit keeps B1 on HOLD.
* `readback_and_start_positions_confirmed` must be true. `readback_and_start_positions_evidence` must independently confirm the standard 1.1 readback schema and zero start positions for both motors (`pol_1=0, pol_2=0`). SDK 1.0.0 offers no separate initial position measurement here. The first echoes follow movement commands. The receipt binds the evidence digest, any boolean inspection observation and their effective result. If inspection reports `positions_verified=false`, the runner seals a failed receipt after the durable intent, with zero bookings and zero credits spent. The slot stays consumed.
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

Preflight requires a 484-credit wallet, empty session and experiment lists, and a ready idle chamber. Any queued or running experiment on the account blocks the attempt before intent, even on a different chamber. The SDK adapter requires both lists and retains only session identity and timing, experiment IDs, chamber IDs and status. Notes, tags and account details stay out of the journal.

The runner checks for consumed slots before comparing the locked directory to the approved campaign path. Under the lock it saves the grant and starts the event log. The intent binds `campaign_root`, `authority_root`, the output leaf and the reviewed revision. The runner syncs `transition-0.json` at the authority root first, then at a distinct override, before opening. Any existing intent, including a partial write, permanently reserves all 90 credits of authority.

**Finalization and recovery (T29-07).** Finalization uses the same root order. At each root the runner syncs `transition-1.json` and its parent directory before publishing `transition-1.committed`. The marker binds the SHA-256 of the final transition and its `receipt_sha256`. Its presence proves the final JSON sync completed before publication. The writer then syncs the marker file and directory.

On a reported marker write or sync failure, the writer removes only the unacknowledged marker and syncs the directory on a best-effort basis. If the override fails after the authority root finished, it also withdraws the authority marker. Cleanup preserves the original error and leaves both JSON transitions untouched. A second storage failure can prevent cleanup. **A standalone public file is provisional.** Readback requires all three files, identical at both roots when applicable.

After abrupt power loss or `SIGKILL`, read-only inspection of visible bytes cannot recover a past OS `fsync` return code. Interrupted finalization requires explicit operator inspection under the campaign locks and verification of durable storage. The intent stays permanently consumed, even if the marker is missing or its durability is uncertain. Never free or retry the slot.

**HTTP isolation (T29-01).** For each SDK call the adapter temporarily replaces only the SDK API module's Requests binding and restores it on exit. A fresh Requests session mounts HTTP and HTTPS adapters with zero retries. Redirects are disabled with `allow_redirects=False` and `max_redirects=0`. A response hook rejects every 300–399 status before Requests can resolve a redirect. This covers booking, batch submission, handle release and recovery release by ID. The first response ends the operation. An opening redirect leaves the outcome uncertain pending independent account and transaction evidence. A batch redirect triggers one release attempt. Any release redirect blocks a pass.

The private trace and screen retain the numeric redirect status without the URL, headers or body. Frozen R56 accepts only 400–599 or null. The additive verifier checks the redirect diagnostic, supplies a copy with null status to frozen replay and restores the observed status in the screen evidence.

## Timing and release

The POSIX watchdog requires the main thread, an unused `ITIMER_REAL` and unblocked `SIGALRM` before each SDK operation. Its handler records delivery for that invocation before raising. The adapter checks the flag at parser boundaries and on normal and exceptional SDK exits. Even if a dependency catches the alarm or translates it to a provider error, the diagnostic remains `TimeoutError`. A `KeyboardInterrupt` keeps its own diagnostic. A late opening handle still permits one stop, but no submission. A missed cutoff prevents a pass.

**HTTP send (T37-02).** After Requests prepares the request and proxy settings, the per-call session checks the alarm latch, live countdown and remaining invocation window before handing off to Requests. A spent timer, expired window or swallowed alarm prevents transmission. The smaller remaining budget caps the HTTP timeout while preserving any shorter connect or read limit. The session rechecks the latch on return. The adapter never resends an uncertain request.

The record preserves the actual monotonic `login_start`, `login_end`, `first_adapter_clock` and booking start `t0`. They must be finite and ordered. Preopening time includes the entire interval from login start to booking. Stress admission charges at least 5 seconds for preopening, 27 for boot and 6 for cleanup. The stress request costs 48.084545 seconds. A grant can reserve 1–3 seconds for host work, leaving 2.915455 to 0.915455 seconds of margin. Measured preparation plus evaluation remains capped at 1 second. A request must take more than zero and less than 54 seconds.

**Invocation boundary (T35-01, T35-02).** After each countdown read, the adapter brackets one UTC observation, all pricing and all clock projections with monotonic samples. Only constant-time scalar checks and timestamp assignments remain after the trailing sample. They cover grant expiry, preopening or host time, start and deadline limits, remaining work, cancellation and both watchdog bounds. Live SDK entry requires more than 1 ms of residual grant life. Replay checks expiry exactly. The trailing sample binds `t0` to `t_open_invoke` and `t_send` to `t_submit_invoke`. A logged dispatch can end with `sdk_submitted=false`.

Each observation records `{"mono", "utc"}` or, when time advanced, `{"mono", "after", "utc"}`. Expiry projects from the leading `mono`. Replay chains each observation from the previous bracket end and checks the invocation against the final end. Independent readings with equal UTC retain their separate start constraints. A reversed final sample remains a separate refusal entry.

**Watchdog bounds (T31-01, T33-01, T34-01).** The observed countdown plus the first monotonic sample after the read must fit the tightest cutoff. At the trailing sample the adapter checks two estimates of time left. It subtracts elapsed time since arming and 1 µs of timer resolution from the requested duration. It also subtracts the bracket duration from the observed countdown. Both must remain positive and cover all required work (48.08454486273229 seconds for submission). Each rearm deducts the largest measured installation overhead and up to 1 ms of slack, then repeats admission. The adapter refuses entry if the window is too short or eight adjustments fail. It disarms the timer and restores the signal handler on exit.

SDK 1.0.0 derives some identity fields from the request and discards the opening expiry. The adapter captures selected fields from the existing `POST /sessions` reply in `opening_identity` and `opening_timing`, distinguishing invalid values from omissions. Before dispatch and on readback, every supplied session ID, `chamber_id`, `chamber_config`, model and version must match the returned handle and approved scope. Any supplied `duration_seconds` must be the integer 90. Start and expiry must be positive and finite, with `started_on < expires_on` when both are present. A conflict blocks submission and the runner attempts one release.

**Provider deadline (T33-B).** Admission requires an opening expiry, an explicit `started_on + duration_seconds` pair, or a session `expires_on`, `expires_at` or `deadline_remaining_s`. With independent evidence and a start but no duration echo, `opening.started_on+booked_duration` adds a 90-second upper bound. A start alone cannot authorize dispatch. The earliest limit governs admission, receipt and release. Numeric values must be positive and finite. Absolute timestamps use Unix seconds. An `expires_at` string or datetime must include a time zone. Readback reconstructs the sources, selected value, UTC observation and expiry, and monotonic cutoff. Missing, invalid, expired or insufficient evidence blocks dispatch and still requires release.

Each deadline is evaluated independently (T37-08). With a malformed sibling, valid bounds still cap cleanup and refunds. The trace lists rejected names in sorted `invalid_sources` and the closed event binds the deadline evidence by digest. Replay requires an admission breach and no dispatch. Clean records omit both diagnostics.

**Clock checks.** The intent binds the preflight UTC and monotonic pair. The receipt retains distinct observations in `open_clock_samples` and `submit_clock_samples` through each rearm. Replay projects grant expiry from every observation available at each gate. Absolute provider limits use every pair from booking onward. Relative `deadline_remaining_s` keeps its original bound at `t_open + duration`. Its UTC endpoint also constrains every pair from handle return through dispatch, rearming, receipt, release and settlement. The original boot evidence stays unchanged. First activity bounds lifetime to 90 seconds on both clocks. After reserving six seconds for cleanup, the tightest window must cover stress work and outstanding host time. The watchdog caps each call at 54 seconds.

On return, `t_recv_utc` must follow or equal the submission check and leave at least six seconds until provider expiry. Receipt and stop initiation (`t_close_start`, `t_close_start_utc`) further constrain release. Cleanup must follow the latest available activity and finish by expiry on both clocks. A failed monotonic sample retains the last valid value. A failed UTC sample stays null. Either flags `clock_errors` and blocks a pass.

**Cleanup watchdog (T35-06, T35-09, T35-A).** Handle and recovery releases share one stop claim. The watchdog starts at the smaller of six seconds and the remaining window. Every `getitimer` inspection ends with a fresh monotonic sample, even when the timer already fits. Up to eight adjustments reserve the largest measured installation delay and verify the final arm. Failure to converge blocks reconciliation and qualification.

**Inferred cleanup (T37-01, T37-A).** The wrapper computes the remaining window at the end of its decision bracket. Cleanup and replay subtract the decimal spellings of monotonic timestamps and use integral UTC microseconds. A residual of **1 µs or less** withdraws the ID, even before the adapter claims cleanup. No positive arm uses that range.

If the first adapter clock fails, the wrapper evidence limits a single guard to at most one second. After a later observation fault the adapter samples monotonic time again, retains the latest usable UTC anchor and checks the running countdown against the tighter budget. It shortens a stale timer and verifies each adjustment. Expiry, loss of proof or failure to converge withdraws the ID. A successful fallback still records the fault and cannot reconcile.

For an established handle, an exhausted window uses a one-second best-effort timer. A setup fault retains a running guard where possible. An alarm during setup or fallback inspection disarms the old timer, clears its flag and starts a fresh one-second guard under the same claim. A failed timer installation prevents unguarded entry. Once the SDK could have entered, the runner never repeats stop. Replay charges the larger of six seconds and the gap after receipt plus the full wrapper duration. Actual session time and total charged time must both fit within 90 seconds.

If the alarm interrupted the timer inspection itself, the send guard checks the replacement using the previous countdown returned atomically by `setitimer`. A spent replacement cannot authorize a send.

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
| `b1_custody_manifest.json` | Intent digest, file SHA-256 values, envelope completeness and defects, CSV part count, ordered row counts and part digests |

**Multipart custody (T37-06).** SDK 1.0.0 returns only the last CSV DataFrame. Before the first header lookup, the adapter retains any fully buffered bytes, encoding and references to the combined and raw headers. It checks again if `Response.text` fails after consuming the body. An alarm stops SDK parsing. After release, `finalize_custody()` resolves any outstanding Content-Type locally with the watchdog disarmed and clears all transient headers and buffers even on failure. It never repeats a provider read or a failed pandas parse. Only the ordered CSV payloads, UTF-8 digests and sanitized diagnostics survive. Each SDK read must match its ordinal and text. Direct test adapters count one in-memory DataFrame as one part.

**MIME validity (T33-03, T34-05, T34-B).** The schema and manifest bind `envelope_complete` and sanitized `envelope_defects`. The reader parses RFC 2045 and RFC 2231 parameters separately for each field. Malformed headers, duplicate fields, competing declarations, invalid encodings and broken continuations force quarantine without erasing earlier CSV parts. Every declared CSV charset must strictly decode the literal UTF-8 bytes to the same text. An empty, unknown or incompatible declaration adds `UnsupportedCharsetDefect` and preserves the original payload. A CSV part can omit Content-Transfer-Encoding or declare `7bit`, `8bit` or `binary`. For base64 or quoted-printable, the reader decodes a disposable copy to record additional defects.

**Outer boundaries (T35-08, T35-B).** Qualification requires a single RFC 2046 §5.1.1 boundary of 1–70 permitted characters with no trailing space. Missing, malformed and duplicate declarations fail qualification. For quarantine the reader tries distinct case-sensitive candidates, including recoverable values with trailing padding removed. It coalesces repeated RFC 2231 sections only when every copy at each index is byte-identical, including the encoding flag. A conflicting index discards that group. A unique ordered CSV result survives in quarantine. Different nonempty results produce `AmbiguousBoundaryDefect` and no selected or concatenated parts.

The private schema and manifest bind `csv_part_count`, `csv_part_row_counts` and `csv_part_sha256s`. Only one losslessly serializable measurement part with 228 rows, 100 standard columns, an unnamed default `RangeIndex(0, 228, 1)` and zero surplus fields can produce `raw_sdk_response.csv`. That file contains the DataFrame's UTF-8 `to_csv(index=False)` representation. The private schema also retains the original SDK CSV text so readback can independently check the source digest and reproduce the reserialization. The runner syncs the raw file before converting measurements to replay rows.

Zero parts, multiple parts and partial parses go to `raw_sdk_response_quarantine.json`. Readback verifies order and digests and reconstructs typed rows and index values only for `parsed` parts. One `inspection_failed`, `parse_failed` or `metadata_failed` part can follow, with a sanitized error and null row count. Any remaining parts stay `unvisited` with their original text and null row counts. Quarantine records each unvisited part's width or a separate sanitized `width_error` if that inspection was interrupted. The runner never retries a failed parse or concatenates parts.

Pandas 3.1 can turn a surplus leading column numbered 0 through 227 into the same index as a clean CSV. During submission, the adapter temporarily observes the SDK CSV reader's input and records surplus field counts without changing the parsed cells. The mock frame fixture uses the same observer for local replies parsed before submission. A surplus, unreadable width or unexpected index sends the frame to quarantine with typed index values, indexed CSV and its digest when serialization succeeds.

Quarantined DataFrames retain ordered typed cells, schema, available CSV text and SHA-256 values. Unsupported dtypes, including extended-precision floats, and unexpected `(DataFrame, images)` tuples cannot qualify. Image metadata includes counts, shapes and dtypes. Pixels are omitted. Typed values distinguish NumPy half and single precision from Python floats even when CSV spellings coincide.

**Cross-version readback (T37-B).** For parsed quarantine parts only, pandas 2.2.3 and 3.1.2 may infer `object` versus `str` or `string`, or represent a regular integer index as `Index` versus `RangeIndex`. Replay reparses each original CSV and checks its exact bytes, digest, ordinal, status, surplus width, dimensions, columns and every cell and index value. It accepts equivalent Python and NumPy scalar tags only with matching values. Integer and string index labels must reproduce the exact decimal tokens in the CSV. Unknown tags and altered values fail. The numeric CSV qualification path remains strict.

**Original values (T30-04).** Before selecting the CSV file and again on disk readback, a strict CSV reader parses the original SDK tokens as finite decimals. Discrete values must be exact integers matching replay and the pinned settings. Motor echoes must lie within 0.0001 of their targets. Timestamps must increase, ADC readings must stay in range, and conversion must preserve optical floor and digital angle decisions. Equivalent decimal spellings are accepted at the column precision, including checks on floating-point zero signs. A failed source check quarantines the original text and typed measurements. The DataFrame reserialization also has to round-trip independently.

**Exact qualification.** Sealing and readback use rational arithmetic on the original tokens and pinned frame labels for blank medians, health, drift, mean returns, witnesses, elapsed differences and cumulative loss at both endpoints of all six comparisons. An illuminated optical floor that relies on the crossed-angle exception must have an exact adjusted digital separation of at least 85 degrees. A rounded pass that fails exact qualification goes to quarantine. A measurement that fails both screens can retain its numeric CSV and failed replay.

With the default Ctrl-C handler, a shared cancellation flag spans postflight and sealing. A SIGINT before the private receipt becomes immutable, including at seal entry, records `deferred_interrupt=true` and a `sigint` diagnostic and forces a failed screen. A SIGINT during the private write or final transition lets durable finalization finish. The runner then restores the handler and raises `KeyboardInterrupt` without rewriting the receipt.

After release, a local conversion or verification timeout produces a failed typed quarantine with the original CSV part counts, digests and a sanitized `TimeoutError` diagnostic. If verification fails after CSV sync, the manifest binds both the synced CSV and the quarantine. A write or sync failure propagates and cannot certify a file. Interrupted summaries retain the actual response count and unresolved `loss_interval = [0.0, 1.0]`. Readback reproduces the summary without retrying the failed step. No interruption releases the slot.

If the local row copy fails after quarantine sync, the runner rebuilds the receipt row from the synced canonical JSON (T37-07). Before publishing `transition-1.committed` it checks the file digest and row binding against disk. Failure leaves the consumed intent without a completion marker.

The journal binds the manifest, receipt and screen in the final transition. Offline `verify_b1_sealed_bundle(output_dir, campaign_dir)` checks both chains when applicable, clock and start evidence, CSV or quarantine, replay and billing from disk. Its optional `knots_loader` supports mock readback. The default requires the pinned calibration.

## Financial reconciliation

The two histories must each contain at most 20 rows, newest first. The second cannot shrink. Fresh transactions form a contiguous prefix, followed by the unchanged prior history. Only a full 20-row result may drop the oldest suffix. If present, the newest prior balance must equal 484. Each new row requires a unique transaction ID and an explicit integer balance.

A booking requires one new charge of −90 with balance 394 for a new session ID. A positive refund or reconciliation must be newer than the charge, for the same session, and show the final wallet balance. A zero refund requires the charge alone. The final wallet must be between 394 and 484 with no active sessions or experiments. Failed postflight reads leave the corresponding values null and block reconciliation. The private `postflight_errors` map records only sanitized exception classes by operation.

A refusal before opening or an SDK `UserError` with status 400, 401, 402, 403, 409 or 422 requires unchanged history and wallet to reconcile as uncharged. `LabError`, including HTTP 404, leaves opening uncertain. Recovery may stop a session by ID only when exactly one new session matches the chamber and any supplied configuration, no experiment is active, the wallet is 394 and one fresh matching charge proves the debit. Without this proof the runner leaves the session alone. Postflight can still identify an already closed booking from complete financial evidence. An unresolved opening or missing final transition requires manual review.

**Session evidence (T32-03).** Opening, active discovery and stop must agree on every supplied session ID, chamber ID, configuration, model, configuration version and codebase version. Invalid fields remain explicit nulls. Start, expiry, activity and unused-time comparisons use full UTC microsecond precision with zero skew allowance. An explicit start must be at or after idle preflight and every pre-booking UTC check, and possible by observation on both clocks. Expiry must follow the attempt and an active session must still be valid at discovery. Contradictory starts prevent inferred stops and reconciliation. An established handle still gets one prompt release. The earliest of expiry and start plus duration must cover submission and receipt with six seconds left for cleanup, and release through completion.

**First activity and recovery (T37-03, T37-04).** Each decision projects `started_on` from every independent observation available so far, including idle preflight. At nanosecond resolution, the latest leading projection from booking onward (at both the initial boot/snapshot prefix and the current phase) must reach `t_open_invoke`, and the latest leading projection across all observations including idle preflight must precede or equal handle return (`t_open`) or the active recovery snapshot (`snapshot_at`). A bracket contains one UTC reading and never turns its trailing endpoint into a second UTC observation, while a later forward UTC step tightens upper expiry limits without falsely invalidating an already-proven booking start. The same snapshot bound applies to an already settled booking, including a full refund restoring 484 credits. The 90-credit reservation remains consumed.

Settlement also uses genuine close-end and postflight pairs. A failed monotonic read copied from a previous phase cannot supply a projection. A later contradiction blocks reconciliation and qualification and preserves opening uncertainty. Replay keeps dispatch, receipt and stop decisions tied to the evidence available at each decision.

Recovery preserves the snapshot and history separately from the wrapper and adapter `release_checks`. Replay verifies each decision from that prefix. The closed event binds the recovery digest. A measured lapse is irreversible. If the leading monotonic sample already rules out release, the check records `utc=null`. Once UTC is available, its leading anchor constrains both start and expiry even if the next clock fails.

`release_outcome` records `not_eligible`, `authorized` or `withdrawn`. Only an authorized stop has a `release_decision_at`. Withdrawal records `expired`, `chronology`, `clock_error` or `watchdog` in `release_reason`. A pre-entry alarm withdraws an inferred ID. An isolated adapter observation fault while ownership still holds preserves one guarded attempt and blocks reconciliation. Later automatic settlement can prove the debit while a withdrawn opening remains uncertain and unreconciled.

**Unused time (T35-06).** Execution and replay intersect the first-active bound, explicit expiry, any start plus 90 seconds and every provider deadline source, including handle-only `expires_on`, `expires_at` and `deadline_remaining_s`. Relative projections begin at handle return. The synthetic stress charge limits work and is excluded from refund calculations. After arming, the adapter brackets `t_close_invoke_utc` between `t_close_invoke_anchor` and `t_close_invoke`. The wrapper start determines cleanup cost. The trailing invocation time determines the maximum unused seconds and whole-credit refund. Automatic closure before recovery has no runner stop time. A conflict blocks reconciliation and qualification while preserving wallet, charge, refund, net debit and transactions. Every close error, including HTTP 409, retains a sanitized diagnostic and blocks a pass even if billing reconciles.

At settlement, close-end and postflight evidence also tighten each applicable lifetime and deadline at the stop invocation (T37-05). Replay checks continuous `unused_seconds` against the decimal maximum before flooring that maximum for whole-credit refunds.

**Opening exceptions (T30-07).** The adapter retains sanitized opening identity and timing before SDK construction can fail. For an already closed booking without a handle, reconciliation and readback derive the candidate ID from the complete fresh transaction proof before checking the captured fields. A missing or matching ID permits attribution. Ambiguous proof or conflicting fields keep the opening uncertain. No stop or submission follows an already closed booking. An established handle still receives one prompt release attempt.

Discovery preserves the projected wallet, active sessions, experiment count, fresh transactions, stopped ID and sanitized errors. Recovery with no fresh transactions requires a wallet of 484 and no active work. Otherwise the recovery transactions must exactly match the oldest part of the final fresh history, with the newest recovery balance equal to the observed wallet. Recovery errors, competing activity or contradictory evidence keep the opening unresolved. An explicit conflict in the opening identity or timing also prevents financial reconciliation. Execution and readback apply the same checks.

**Every consumed attempt remains frozen**, including a clean refusal, refund, unresolved incident or pass. Only a successful conditioning screen with verified billing can set `conditioning_screen_passed`. Washout stays null. Reset, reference population and P1 qualification remain false. B2–B4 and P1 remain held.
