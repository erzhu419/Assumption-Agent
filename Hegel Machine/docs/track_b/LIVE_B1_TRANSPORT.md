# B1 transport review

**HOLD.** This change supplies code for offline review. No grant, provider admission, hardware result or spending authority accompanies it. P0 stays closed. The frozen B255 verifier and ledger remain disconnected.

## Offline checks

Run from `Hegel Machine/` with the Track B environment.

```bash
export PATH="/home/erzhu419/.venvs/trackb/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts:tests
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS="-p no:cacheprovider" CAUSALCHAMBER_QUIET=1
export TMPDIR="$(mktemp -d)"
python -B -W error scripts/track_b/run_b1_live.py
python -B -W error scripts/track_b/run_b1_live.py --print-grant-template
python -B -W error -m pytest tests/test_track_b_live_b1.py
```

The default command prints HOLD and exits 0 without writing files or importing the transport or SDK. The template is inactive. Its authorization reference, candidate commit, expiry and evidence are blank, and both confirmation flags are false. An optional `--campaign-dir PATH` selects the resolved directory for the template.

Tests use temporary campaigns, mock source digests, synthetic account data and clocks, and guards against network access and login. Local replies at `HTTPAdapter.send` exercise Requests, the installed SDK constructor, multipart parser and both stop methods. With private C3-v2 calibration or C3-v5 custody unavailable, the tests use deterministic curves for mock replay and check that real preflight refuses missing evidence. B1 scoring does not use the curves. Live execution requires the frozen predecessor and pinned calibration, and rejects injected loaders and preflight substitutions.

For offline cross-version verification, run the Turn 37 probe with `TRACK_B_T37_PEER` set to the other Python executable, then swap interpreters. Use `TRACK_B_T37_PEER_PATH` if the reader needs a separate `PYTHONPATH`. Each process must have causalchamber 1.0.0. The writer verifies the sealed bundle locally before the reader checks the same files.

Run the unmodified Turn 38 companion separately with `python -B -W error`. Check all 134 behavioral, arithmetic and custody cases. Its additional `formula` check describes the old lower bound and is expected to fail, giving exit 1. The corrected 3,456-case integer oracle is `test_booking_start_integer_projection_oracle` in the candidate suite.

Run the unchanged Turn 39 companion with `python -B -W error` in two separate processes with an idle `ITIMER_REAL` and unblocked `SIGALRM`. The default run requires 69 passes. Setting `TRACK_B_T39_DIAGNOSTICS=1` selects nine more cases covering stream reads and the inferred release timer. Both runs must exit 0.

Use the same process isolation for Turn 40. Its default suite requires 126 passes and `TRACK_B_T40_DIAGNOSTICS=1` selects six compressed-stream and manifest checks. The candidate test `test_relative_deadline_precision_grid` independently checks 12,012 relative settlement cases.

Run Turn 41 in two more isolated processes. The default suite requires 80 passes. Set `TRACK_B_T41_DIAGNOSTICS=1` for 15 streamed opening, decimal context and chunk trailer checks.

Run the unchanged Turn 42 companion in separate POSIX main processes on both runtimes. Keep `SIGALRM` unblocked and `ITIMER_REAL` idle. Require 64 default passes, 49 diagnostic passes and zero unexpected exceptions.

```bash
probe=../workflow/02_p0_pilot/attachments_gpt_trackb_r42/TrackB_Turn42_Probes.py
python -B -W error "$probe"
TRACK_B_T42_DIAGNOSTICS=1 python -B -W error "$probe"
```

Use the same isolation for the unchanged Turn 43 companion. Require **84/84** default checks, including the 1,568 valid offset conversions, and **22/22** diagnostics with zero unexpected exceptions on each runtime.

```bash
probe=../workflow/02_p0_pilot/attachments_gpt_trackb_r43/TrackB_Turn43_Probes.py
python -B -W error "$probe"
TRACK_B_T43_DIAGNOSTICS=1 python -B -W error "$probe"
```

Run Turn 44 under the same conditions on both runtimes. Require **134/134** default checks, including 6,028 exact deadline comparisons and 110 UTC checks, and **28/28** diagnostics with zero unexpected exceptions.

```bash
probe=../workflow/02_p0_pilot/attachments_gpt_trackb_r44/TrackB_Turn44_Probes.py
python -B -W error "$probe"
TRACK_B_T44_DIAGNOSTICS=1 python -B -W error "$probe"
```

Run the unmodified Turn 45 companion in three fresh processes on each runtime. Require **149/149** default checks, **19/19** interval checks and **33/33** diagnostics, each with exit 0 and zero unexpected exceptions.

```bash
probe=../workflow/02_p0_pilot/attachments_gpt_trackb_r45/TrackB_Turn45_Probes.py
python -B -W error "$probe"
TRACK_B_T45_INTERVALS=1 python -B -W error "$probe"
TRACK_B_T45_DIAGNOSTICS=1 python -B -W error "$probe"
```

The separate `TRACK_B_T45_DOSSIER=1` comparison expects an empty SDK return to invalidate a valid HTTP reply. Under the stop policy below, its two empty-return assertions fail by design (4/6, exit 1). The candidate tests check both cleanup routes against the documented policy.

Run the unchanged Turn 46 companion in three isolated POSIX processes on each runtime. Require **55/55** default checks, **53/53** diagnostics and **19/19** framing checks, each with exit 0 and zero unexpected exceptions. Keep `ITIMER_REAL` idle and `SIGALRM` unblocked. The high-uptime grid requires zero underestimates in 127,872 comparisons.

```bash
probe=../workflow/02_p0_pilot/attachments_gpt_trackb_r46/TrackB_Turn46_Probes.py
python -B -W error "$probe"
TRACK_B_T46_DIAGNOSTICS=1 python -B -W error "$probe"
TRACK_B_T46_FRAMING=1 python -B -W error "$probe"
```

Run the unchanged Turn 47 companion under the same conditions on each runtime. Require **42/42** default checks, **62/62** diagnostics and **40/40** framing checks, each with exit 0 and zero unexpected exceptions. The diagnostic grid also checks 135,168 distinct endpoint pairs for underestimation.

```bash
probe=../workflow/02_p0_pilot/attachments_gpt_trackb_r47/TrackB_Turn47_Probes.py
python -B -W error "$probe"
TRACK_B_T47_DIAGNOSTICS=1 python -B -W error "$probe"
TRACK_B_T47_FRAMING=1 python -B -W error "$probe"
```

Run the unchanged Turn 48 companion in three fresh processes on each runtime with an idle `ITIMER_REAL` and unblocked `SIGALRM`. Require **78/78** default checks, **42/42** diagnostics and **90/90** framing checks, all with exit 0 and zero unexpected exceptions. The default group includes 24 large-cache controls and counts the 168-case decoder grid once.

```bash
probe=../workflow/02_p0_pilot/attachments_gpt_trackb_r48/TrackB_Turn48_Probes.py
python -B -W error "$probe"
TRACK_B_T48_DIAGNOSTICS=1 python -B -W error "$probe"
TRACK_B_T48_FRAMING=1 python -B -W error "$probe"
```

Run each unchanged Turn 49 check in a fresh process under the same conditions. Expect **52/52** diagnostics, **56/56** framing and **12/12** CSV size checks, all with exit 0. The default run should report **72/88** and exit 1. Only the eight `origin-control-gzip` and eight `origin-control-deflate` cases should fail. These caches were drained before observation, so their decoded origin cannot be verified. Require zero unexpected exceptions, rejection of every suffix and acceptance of every fresh chunked control. The candidate test `test_http_handoff_requires_byte_zero` also covers compressed caches populated during the guarded call.

```bash
review=../workflow/02_p0_pilot/attachments_gpt_trackb_r49
probe="$review/TrackB_Turn49_Probes.py"
python -B -W error "$probe"
TRACK_B_T49_DIAGNOSTICS=1 python -B -W error "$probe"
TRACK_B_T49_FRAMING=1 python -B -W error "$probe"
python -B -W error "$review/TrackB_Turn49_CsvSize.py"
```

Run the unchanged Turn 50 stock-SDK custody probe in a fresh process under the same conditions. Require **14/14** full-sized trials with **0 CSV losses** and exit 0.

```bash
python -B -W error ../workflow/02_p0_pilot/attachments_gpt_trackb_r50/TrackB_Turn50_Probes.py
```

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

The default campaign is `workflow/02_p0_pilot/bridge_b255_live_b1_r2/` (B1-r2 amendment after Attempt 1 in `bridge_b255_live_b1/`, session `63d78c6f-d57f-42f8-b8e4-a3f53466a521`, aborted on a `−1.088 s` WSL2-vs-ETH clock skew before dispatch and settled `484 → 394 → 458`, net `26` credits, permanently preserved untouched). Use a private POSIX filesystem with working exclusive creation, nonblocking `flock`, directory `fsync` and no symlinks. Directories use mode 0700 and evidence files use 0600. For a live `--campaign-dir PATH` override, the runner locks and records the same transitions at the default root too. The override holds the evidence files. All invocations must share the same protected default root. Copying or deleting the authority directory defeats local one-use accounting.

Before provider access the runner rejects a held lock, an existing transition or an occupied output name. It compares open directory descriptors to avoid locking an alias of the default root twice. An interrupted SDK login propagates as `KeyboardInterrupt` before any intent or booking. The CLI reports a stop on HOLD.

Preflight requires a 458-credit wallet, empty session and experiment lists, and a ready idle chamber. Any queued or running experiment on the account blocks the attempt before intent, even on a different chamber. The SDK adapter requires both lists and retains only session identity and timing, experiment IDs, chamber IDs and status. Notes, tags and account details stay out of the journal.

The runner checks for consumed slots before comparing the locked directory to the approved campaign path. Under the lock it saves the grant and starts the event log. The intent binds `campaign_root`, `authority_root`, the output leaf and the reviewed revision. The runner syncs `transition-0.json` at the authority root first, then at a distinct override, before opening. Any existing intent, including a partial write, permanently reserves all 90 credits of authority.

**Finalization and recovery (T29-07).** Finalization uses the same root order. At each root the runner syncs `transition-1.json` and its parent directory before publishing `transition-1.committed`. The marker binds the SHA-256 of the final transition and its `receipt_sha256`. Its presence proves the final JSON sync completed before publication. The writer then syncs the marker file and directory.

On a reported marker write or sync failure, the writer removes only the unacknowledged marker and syncs the directory on a best-effort basis. If the override fails after the authority root finished, it also withdraws the authority marker. Cleanup preserves the original error and leaves both JSON transitions untouched. A second storage failure can prevent cleanup. **A standalone public file is provisional.** Readback requires all three files, identical at both roots when applicable.

After abrupt power loss or `SIGKILL`, read-only inspection of visible bytes cannot recover a past OS `fsync` return code. Interrupted finalization requires explicit operator inspection under the campaign locks and verification of durable storage. The intent stays permanently consumed, even if the marker is missing or its durability is uncertain. Never free or retry the slot.

**HTTP isolation (T29-01, T38-02).** Each SDK call temporarily replaces the SDK API module's Requests binding and guards urllib3 connection setup, writes and response entry. The urllib3 changes are process-wide but enforce the budget only on the watchdog thread. The adapter restores the previous bindings on exit. A fresh Requests session mounts HTTP and HTTPS adapters with zero retries. Redirects are disabled with `allow_redirects=False` and `max_redirects=0`. A response hook rejects every 300–399 status before Requests can resolve a redirect. This covers booking, batch submission, handle release and recovery release by ID. An opening redirect leaves the outcome uncertain pending independent account and transaction evidence. A batch redirect triggers one release attempt. Any release redirect blocks a pass.

The private trace and screen retain the numeric redirect status without the URL, headers or body. Frozen R56 accepts only 400–599 or null. The additive verifier checks the redirect diagnostic, supplies a copy with null status to frozen replay and restores the observed status in the screen evidence.

## Timing and release

The POSIX watchdog requires the main thread, an unused `ITIMER_REAL` and unblocked `SIGALRM` before each SDK operation. Its handler records delivery for that invocation before raising. The adapter checks the flag at parser boundaries and on normal and exceptional SDK exits. Even if a dependency catches the alarm or translates it to a provider error, the diagnostic remains `TimeoutError`. A `KeyboardInterrupt` keeps its own diagnostic. A late opening handle still permits one stop, but no submission. A missed cutoff prevents a pass.

**HTTP send and receive (T37-02, T38-02).** The adapter checks the alarm latch, countdown and remaining invocation window after proxy preparation, before address resolution and each new socket, after connection, and before each HTTP send and response read. The remaining budget caps HTTP and connection timeouts while preserving shorter limits. An ordinary refusal can advance to another address while the timer is live. A swallowed alarm blocks further attempts. TLS receives the original socket.

**Stream reads (T39-A, T40-A, T41-C, T42-C, T43-C, T44-C, T45-C, T47-04, T48-05, T49-07).** The adapter guards the owning thread’s stream at both `HTTPResponse.begin` and `_read_status`. This covers interim responses, final headers and proxy CONNECT parsers that skip `begin`. Every operation checks the budget before proxy status and each header read. Proxy replies never supply opening evidence. Requests defers body consumption until a fresh check permits a read or streamed handoff. On expiry the adapter closes an unread response without starting its stream. The watchdog checks urllib3’s read methods and the underlying stream’s `read`, `read1`, `readline`, `readinto` and `peek`. Even a caught alarm prevents the next read. Each temporary binding registers its undo before assignment. Writable slots take precedence over an instance dictionary. After disarm, a final sweep with `SIGALRM` blocked restores remaining owned bindings in reverse order and leaves closed streams closed.

**Opening status (T40-01, T40-08, T41-01, T42-01, T43-01, T43-A, T44-01, T45-01).** Before reading the origin status, the adapter records a pending outcome in the opening call. It survives an interruption while the parser unwinds. Every 1xx keeps it pending. If the parser stops on 102 or 103, the adapter leaves any final reply unread and records an unresolved identity. A definitive final non-200 clears the pending outcome only if no opening 200 was already observed. A 200 or interrupted parse requires a completed body to establish identity. Proxy CONNECT handshakes are excluded. The adapter rechecks status at header, urllib3 and Requests handoffs without an extra read or retry. Unresolved ownership blocks inferred release and matching. A returned handle still receives one cleanup attempt.

**Opening evidence (T39-02, T40-02, T41-A, T42-A, T42-B).** Normal capture and interrupted handoff require RFC 8259 JSON in strict UTF-8. A declared codec must resolve to UTF-8. A streamed opening is consumed once under the watchdog. Capture checks completed bytes even after a custom JSON reader. Valid bytes supply the same exact numbers to the SDK’s `response.json()` and to opening evidence. Duplicate keys at any depth, nonstandard numeric constants, invalid encodings and unread or empty replies leave ownership unresolved. They block dispatch, inferred release and reconciliation. A decode failure leaves the SDK reader intact so a constructible handle can still receive one release attempt. An interrupted projection is never retried.

The record preserves the actual monotonic `login_start`, `login_end`, `first_adapter_clock` and booking start `t0`. They must be finite and ordered. Preopening time includes the entire interval from login start to booking. Stress admission charges at least 5 seconds for preopening, 27 for boot and 6 for cleanup. The stress request costs 48.084545 seconds. A grant can reserve 1–3 seconds for host work, leaving 2.915455 to 0.915455 seconds of margin. Measured preparation plus evaluation remains capped at 1 second. A request must take more than zero and less than 54 seconds.

**Invocation boundary (T35-01, T35-02).** After each countdown read, the adapter brackets one UTC observation, all pricing and all clock projections with monotonic samples. Only constant-time scalar checks and timestamp assignments remain after the trailing sample. They cover grant expiry, preopening or host time, start and deadline limits, remaining work, cancellation and both watchdog bounds. Live SDK entry requires more than 1 ms of residual grant life. Replay checks expiry exactly. The trailing sample binds `t0` to `t_open_invoke` and `t_send` to `t_submit_invoke`. A logged dispatch can end with `sdk_submitted=false`.

Each observation records `{"mono", "utc"}` or, when time advanced, `{"mono", "after", "utc"}`. Expiry projects from the leading `mono`. Replay chains each observation from the previous bracket end and checks the invocation against the final end. Independent readings with equal UTC retain their separate start constraints. A reversed final sample remains a separate refusal entry.

**Watchdog bounds (T31-01, T33-01, T34-01).** The observed countdown plus the first monotonic sample after the read must fit the tightest cutoff. At the trailing sample the adapter checks two estimates of time left. It subtracts elapsed time since arming and 1 µs of timer resolution from the requested duration. It also subtracts the bracket duration from the observed countdown. Both must remain positive and cover all required work (48.08454486273229 seconds for submission). Each rearm deducts the largest measured installation overhead and up to 1 ms of slack, then repeats admission. The adapter refuses entry if the window is too short or eight adjustments fail. It disarms the timer and restores the signal handler on exit.

SDK 1.0.0 derives some identity fields from the request and discards the opening expiry. The adapter captures selected fields from the existing `POST /sessions` reply in `opening_identity` and `opening_timing`, distinguishing invalid values from omissions. Before dispatch and on readback, every supplied session ID, `chamber_id`, `chamber_config`, model and version must match the returned handle and approved scope. Any supplied `duration_seconds` must be the integer 90. Start and expiry must be positive and finite, with `started_on < expires_on` when both are present. A conflict blocks submission and the runner attempts one release.

**Provider deadline (T33-B, T42-07, T42-A, T43-B).** Admission requires an opening or handle `expires_on`, `expires_at` or `deadline_remaining_s`, or an explicit `started_on + duration_seconds` pair. A start alone can only tighten an independent source via `opening.started_on+booked_duration`. The adapter captures all three opening fields before SDK conversion. The closed event binds `opening_timing_sha256`. Replay reconstructs each `opening.*` bound alongside the handle values, including callable relative deadlines. The earliest limit governs admission, receipt, release and settlement. If no handle returns, recovery conservatively measures a relative opening bound from the final booking UTC check.

**Timestamp syntax (T43-07).** Numeric deadlines must be positive and finite. Absolute numbers use Unix seconds. Grant expiry and ISO deadlines require a complete calendar date, wall time and zone. The parser validates the whole string, including offset hours 00–23 and minutes and seconds 00–59. It accepts `Z` or `z`, signed hours and consistent compact or colon-separated offsets. Wall and offset fractions must be exactly representable in microseconds. Conversion preserves signed subsecond offsets. Invalid fields block dispatch while independent valid bounds still constrain cleanup.

**Early deadline capture (T39-04, T40-06).** Every returned handle triggers one collection of deadline sources before lateness, identity and metadata checks. Either boot clock failure blocks dispatch. Absolute deadlines project across surviving booking pairs. If only UTC fails, relative time runs from the genuine monotonic return. If only monotonic time fails, the runner adds the duration to boot UTC and projects that expiry across genuine clock pairs. A copied monotonic stamp cannot serve as a boot observation. If both fail, the relative timer starts conservatively at `t0` and the refund maximum is unproven. Replay reconstructs the same limits without replacement observations.

**UTC rollback (T41-05, T42-05, T43-08).** Cleanup and postflight use the latest UTC observed across preflight, every opening and submission sample, boot, dispatch, receipt and recovery, including a peak before a refused dispatch. Postflight also checks every release and HTTP bracket. A witnessed reversal leaves `postflight_utc` null, binds the rejected `postflight_reversal_utc` to the closed event and blocks reconciliation on execution and replay. A failed sample without a witnessed reversal can still permit inferred billing. Close UTC faults and unproven postflight chronology after a known boot UTC block reconciliation. A known handle still receives one best-effort release.

**Deadline access (T39-06, T40-07).** Declared fields use `type(session).__getattribute__(session, field)` to honor custom refreshes and descriptors. A failed declared field stays invalid. Only undeclared fields can use `__getattr__`. Valid bounds cap cleanup and refunds even on early refusal. If no source is usable, admission fails unless an earlier refusal already ended the attempt. When valid and invalid sources coexist, the trace lists rejected names in sorted `invalid_sources` and the closed event binds the evidence by digest. Replay checks the derived cutoffs and requires a failed `session_identity` or `admission` outcome with no dispatch.

**Opening receipt (T44-A, T45-03, T45-04, T45-08, T45-A, T46-03).** When a completed body can contain `deadline_remaining_s`, the adapter samples `t_opening_received` and `opening_received_utc` independently. The closed event binds both fields even when construction fails. The receipt constrains recovery, close and postflight chronology. A genuine pair also constrains grant expiry, absolute deadlines, the latest possible start and refunds. Booking replay excludes this later observation. The lower-bound witnesses for start stay fixed.

Opening and account replies share the same delivery rule. When framing and decoding finish on the final data read, the adapter records delivery before yielding those bytes. Other streams need iterator exhaustion or a genuine complete read. The adapter keeps up to 32 bytes between chunks to detect split field names and JSON escapes even after the 1 MiB capture limit. Iterator teardown and wrapper return cannot renew a relative deadline.

**Interrupted receipts (T46-05, T47-03, T47-A, T48-04, T48-A).** A completed opening or account body that may contain a relative deadline requires a receipt even if an alarm interrupts the delivery flag assignment. The adapter saves each raw clock reading before validation or UTC conversion. After disarm it validates surviving readings without resampling. A registration or acquisition alarm leaves a `TimeoutError` diagnostic. A complete, validated pair recovered with that diagnostic still constrains the latest possible start and earliest expiry in execution and replay. The lower-bound witnesses stay fixed. An alarm during final publication alone preserves the pair without adding a receipt fault. A subsequent reversal on either clock blocks inferred release and reconciliation.

**Receipt reversals (T49-06).** A monotonic or UTC reading earlier than its predecessor at opening or recovery receipt leaves the corresponding slot null. The private record and closed event preserve the rejected readings in `receipt_reversals` only when a reversal occurred. Replay checks each value against its preceding observation and requires a matching `ValueError`. For a reversed recovery monotonic reading, the recovery record also binds the preceding sample in `snapshot_prior_at`. A witnessed reversal blocks inferred release by ID and financial matching. An established handle still receives prompt cleanup.

With a handle, the opening duration begins at receipt and the handle’s own duration begins at return. A direct adapter without a separate receipt uses handle return for both. A receipt fault blocks dispatch and matching. Cleanup still uses the surviving monotonic origin or projects the surviving UTC expiry through genuine clock pairs. If both receipt readings fail, the opening timer starts at `t0`. A lost handle keeps the conservative booking origin.

**Clock checks.** The intent binds the preflight UTC and monotonic pair. The receipt retains distinct observations in `open_clock_samples` and `submit_clock_samples` through each rearm. Replay projects grant expiry at each gate. Absolute provider limits use booking and subsequent clock pairs. Each relative duration keeps its original monotonic bound. Its UTC endpoint also constrains dispatch, rearming, receipt, release and settlement. First activity bounds lifetime to 90 seconds on both clocks. After reserving six seconds for cleanup, the tightest window must cover stress work and outstanding host time. The watchdog caps each call at 54 seconds.

On return, `t_recv_utc` must follow or equal the submission check and leave at least six seconds until provider expiry. Receipt and stop initiation (`t_close_start`, `t_close_start_utc`) further constrain release. Cleanup must follow the latest available activity and finish by expiry on both clocks. A failed monotonic sample retains the last valid value. A failed UTC sample stays null. Either flags `clock_errors` and blocks a pass.

**Cleanup watchdog (T35-06, T35-09, T35-A).** Handle and recovery releases share one stop claim. The watchdog starts at the smaller of six seconds and the remaining window. Every `getitimer` inspection ends with a fresh monotonic sample, even when the timer already fits. Up to eight adjustments reserve the largest measured installation delay and verify the final arm. Failure to converge blocks reconciliation and qualification.

**Inferred cleanup (T37-01, T37-A, T39-B, T40-03, T42-04, T43-04, T43-05, T44-06, T44-07, T45-06, T45-07, T46-04).** Monotonic samples bracket UTC readings at setup, during timer fitting, on recovery from a clock fault, at SDK entry and at each HTTP boundary. UTC cannot reverse. Before entry the adapter rereads `ITIMER_REAL` and checks the alarm. It subtracts the longest inspection interval across active clocks. For distinct binary64 endpoints it charges the exact difference plus half a spacing at each endpoint for each conversion, first to floating-point nanoseconds and then to seconds. The countdown lower bound and remaining window must both exceed 1 µs. A fresh reading may equal the measured window. Financial comparisons retain their decimal arithmetic.

Even on expiry or without a reported start, the final host sample extends the recorded bracket before refusal. Before entry this updates `release_checks`. An authorized entry fixes `release_decision_at`, `t_close_invoke` and the refund limit on replay. Later checks extend only `close_http_samples`. Failure before entry withdraws the inferred ID. Failure after entry blocks HTTP and records a timeout under the existing claim.

**First clock failure (T38-01, T39-03, T40-04, T41-03).** Independent host monotonic readings bracket the wrapper decision. If the first post-claim adapter clock fails, expiry runs from the earlier host reading plus the decimal window at the decision. Setup and timer inspection consume that window. Elapsed time since the later host reading gives a conservative lower bound for translating subsequent host brackets to the adapter clock. With a known start, the recovered adapter clock must also bracket fresh UTC before SDK entry and at each HTTP boundary. This exposes pauses inside the decision bracket. Each pair constrains the upper start bound against the recovery snapshot. The lower-bound witnesses stay fixed. Unusable or reversing clocks prevent inferred entry when that comparison is required.

When an absolute expiry exists, each fallback check brackets a fresh UTC reading with host samples. The leading sample projects the deadline and the trailing one charges the elapsed time. UTC must never reverse and projections can only shorten the deadline. The fallback arms at most one second, shortens an overlong countdown and verifies the fit again before SDK entry and at HTTP boundaries. A clock fault, expiry or failure to converge withdraws the inferred ID before entry.

After a later observation fault the adapter obtains another complete bracket and checks the running countdown against the tighter budget. A successful fallback still records the fault and cannot reconcile. The ordered `release_checks` retain distinct pre-entry observations, including translated fallback pairs. Replay applies each check in order. HTTP checks after entry cannot move the recorded invocation.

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

**Multipart custody (T37-06, T40-08, T41-06, T42-06, T43-06, T44-05).** SDK 1.0.0 returns only the last CSV DataFrame. Both initial inspection and `finalize_custody()` scan MIME boundaries on a byte-preserving view of the consumed body and decode individual CSV parts as UTF-8. A conflicting outer charset cannot erase the CSV. Duplicate Content-Type fields force quarantine. Only replies without buffered bytes need the text fallback. An alarm before `getlist` starts leaves the lookup pending. An interruption inside it ends the attempt. Completed values are cached immediately. Recovery never repeats a provider read, interrupted lookup or failed pandas parse. It clears transient references, headers and buffers even on failure. Each SDK read must match its ordinal and text. Direct test adapters count one in-memory DataFrame as one part.

**Measurement transport (T48-02, T49-04, T50-01).** The `submit_batch` multipart reply requires complete HTTP framing, finished decoders and coverage from byte zero. A late chunk or length error can leave Requests without a cache and strand the final decoded bytes inside urllib3’s local `_decoded_buffer`. Before clearing the capture, the adapter snapshots any contiguous, already-decoded residual tail non-destructively (keeping total retained bytes within the 1 MiB cap from a verified origin) and passes it to the quarantine reader. Local MIME extraction preserves the exact CSV part and SHA-256 without rereading, resubmitting, mutating the decoder or inventing typed rows. Failure sets `envelope_complete=false` and records `IncompleteHttpResponseDefect`. The screen fails and financial reconciliation proceeds independently.

**MIME validity (T33-03, T34-05, T34-B).** The schema and manifest bind `envelope_complete` and sanitized `envelope_defects`. The reader parses RFC 2045 and RFC 2231 parameters separately for each field. Malformed headers, duplicate fields, competing declarations, invalid encodings and broken continuations force quarantine without erasing earlier CSV parts. Every declared CSV charset must strictly decode the literal UTF-8 bytes to the same text. An empty, unknown or incompatible declaration adds `UnsupportedCharsetDefect` and preserves the original payload. A CSV part can omit Content-Transfer-Encoding or declare `7bit`, `8bit` or `binary`. For base64 or quoted-printable, the reader decodes a disposable copy to record additional defects.

**Outer boundaries (T35-08, T35-B, T45-05).** Qualification requires a single RFC 2046 §5.1.1 boundary of 1–70 permitted characters with no trailing space. Missing, malformed and duplicate declarations fail qualification. For quarantine the reader tries distinct case-sensitive candidates, including recoverable values with trailing padding removed. It coalesces repeated RFC 2231 sections only when every copy at each index is byte-identical, including the encoding flag. A conflicting index discards that group. Competing boundaries must yield the same ordered list of literal CSV bytes. Different nonempty results produce `AmbiguousBoundaryDefect` and no selected or concatenated parts.

The private schema and manifest bind `csv_part_count`, `csv_part_row_counts` and `csv_part_sha256s`. Only one losslessly serializable measurement part with 228 rows, 100 standard columns, an unnamed default `RangeIndex(0, 228, 1)` and zero surplus fields can produce `raw_sdk_response.csv`. That file contains the DataFrame's UTF-8 `to_csv(index=False)` representation. The private schema also retains the original SDK CSV text so readback can independently check the source digest and reproduce the reserialization. The runner syncs the raw file before converting measurements to replay rows.

Zero parts, multiple parts and partial parses go to `raw_sdk_response_quarantine.json`. Readback verifies each ordinal, `raw_csv_byte_length` and `raw_csv_sha256` against the literal bytes. Valid UTF-8 uses only `raw_csv_utf8`. Undecodable parts require `UnsupportedCharsetDefect`, null text and surplus width, and canonical `raw_csv_base64`. Readback decodes and re-encodes the base64 and rejects valid UTF-8 disguised this way.

Readback reconstructs typed rows and index values only for `parsed` parts. One `inspection_failed`, `parse_failed` or `metadata_failed` part can follow, with a sanitized error and null row count. Any remaining parts stay `unvisited` with their original bytes and null row counts. Quarantine records each unvisited text part's width or a separate sanitized `width_error` if that inspection was interrupted. The runner never retries a failed parse or concatenates parts.

Pandas 3.1 can turn a surplus leading column numbered 0 through 227 into the same index as a clean CSV. During submission, the adapter temporarily observes the SDK CSV reader's input and records surplus field counts without changing the parsed cells. The mock frame fixture uses the same observer for local replies parsed before submission. A surplus, unreadable width or unexpected index sends the frame to quarantine with typed index values, indexed CSV and its digest when serialization succeeds.

Quarantined DataFrames retain ordered typed cells, schema, available CSV text and SHA-256 values. Unsupported dtypes, including extended-precision floats, and unexpected `(DataFrame, images)` tuples cannot qualify. Image metadata includes counts, shapes and dtypes. Pixels are omitted. Typed values distinguish NumPy half and single precision from Python floats even when CSV spellings coincide.

**Cross-version readback (T37-B).** For parsed quarantine parts only, pandas 2.2.3 and 3.1.2 may infer `object` versus `str` or `string`, or represent a regular integer index as `Index` versus `RangeIndex`. Replay reparses each original CSV and checks its exact bytes, digest, ordinal, status, surplus width, dimensions, columns and every cell and index value. It accepts equivalent Python and NumPy scalar tags only with matching values. Integer and string index labels must reproduce the exact decimal tokens in the CSV. Unknown tags and altered values fail. The numeric CSV qualification path remains strict.

**Original values (T30-04).** Before selecting the CSV file and again on disk readback, a strict CSV reader parses the original SDK tokens as finite decimals. Discrete values must be exact integers matching replay and the pinned settings. Motor echoes must lie within 0.0001 of their targets. Timestamps must increase, ADC readings must stay in range, and conversion must preserve optical floor and digital angle decisions. Equivalent decimal spellings are accepted at the column precision, including checks on floating-point zero signs. A failed source check quarantines the original text and typed measurements. The DataFrame reserialization also has to round-trip independently.

**Exact qualification.** Sealing and readback use rational arithmetic on the original tokens and pinned frame labels for blank medians, health, drift, mean returns, witnesses, elapsed differences and cumulative loss at both endpoints of all six comparisons. An illuminated optical floor that relies on the crossed-angle exception must have an exact adjusted digital separation of at least 85 degrees. A rounded pass that fails exact qualification goes to quarantine. A measurement that fails both screens can retain its numeric CSV and failed replay.

With the default Ctrl-C handler, a shared cancellation flag spans postflight and sealing. A SIGINT before the private receipt becomes immutable, including at seal entry, records `deferred_interrupt=true` and a `sigint` diagnostic and forces a failed screen. A SIGINT during the private write or final transition lets durable finalization finish. The runner then restores the handler and raises `KeyboardInterrupt` without rewriting the receipt.

After release, a local conversion or verification timeout produces a failed typed quarantine with the original CSV part counts, digests and a sanitized `TimeoutError` diagnostic. If verification fails after CSV sync, the manifest binds both the synced CSV and the quarantine. A write or sync failure propagates and cannot certify a file. Interrupted summaries retain the actual response count and unresolved `loss_interval = [0.0, 1.0]`. Readback reproduces the summary without retrying the failed step. No interruption releases the slot.

**Quarantine publication (T37-07, T38-07).** If the local row copy fails after quarantine sync, the runner rebuilds it from the synced canonical JSON. Before writing the private receipt or manifest, it checks the file digest and performs full local quarantine verification, including row binding, required frame and index metadata, and parsed parts. For a single parsed CSV with a returned frame, the two writer views must agree exactly on shape, columns, ordered dtypes, surplus fields, typed cells and index values. Only the independent reparse can use pandas compatibility rules. The verifier never retries a failed parse or a provider operation. Failure leaves the consumed intent without `transition-1.committed`.

**Numeric CSV publication (T39-07).** Before publishing any receipt, screen, billing record or manifest, the writer rereads the synced CSV. Its SHA-256 must match both the recorded raw digest and the final schema’s `raw_csv_sha256`. The schema must exclude quarantine, and the same single-part verification and source reparse used on readback must succeed. A failure leaves the intent consumed and prevents a completion marker.

**Manifest verification (T40-B).** The manifest builder hashes the CSV or quarantine again and compares that digest with the sealed receipt’s `raw_sdk_sha256`. A mismatch prevents the manifest write and journal completion. The journal binds the manifest, receipt and screen in the final transition. Offline `verify_b1_sealed_bundle(output_dir, campaign_dir)` checks both chains when applicable, clock and start evidence, CSV or quarantine, replay and billing from disk. Its optional `knots_loader` supports mock readback. The default requires the pinned calibration.

## Financial reconciliation

The two histories must each contain at most 20 rows, newest first. The second cannot shrink. Fresh transactions form a contiguous prefix, followed by the unchanged prior history. Only a full 20-row result may drop the oldest suffix. If present, the newest prior balance must equal 458. Each new row requires a unique transaction ID and an explicit integer balance.

**Transaction identity (T39-01).** Projection preserves an omitted `session_id`, a genuine JSON null on a prior top-up and a valid identifier as distinct states. A malformed non-null ID becomes the empty string on every projection. This invalid marker retains no provider text. Every history row must pass type checks, including retained rows. Malformed history blocks preflight, inferred release and reconciliation. Fresh charges and refunds require a valid new session ID.

A booking requires one new charge of −90 with balance 368 for a new session ID. A positive refund or reconciliation must be newer than the charge, for the same session, and show the final wallet balance. A zero refund requires the charge alone. The final wallet must be between 368 and 458 with no active sessions or experiments. Failed postflight reads leave the corresponding values null and block reconciliation. The private `postflight_errors` map records only sanitized exception classes by operation.

A refusal before opening or an SDK `UserError` with status 400, 401, 402, 403, 409 or 422 requires unchanged history and wallet to reconcile as uncharged. `LabError`, including HTTP 404, leaves opening uncertain. Recovery may stop a session by ID only when exactly one new session matches the chamber and any supplied configuration, no experiment is active, the wallet is 368 and one fresh matching charge proves the debit. Without this proof the runner leaves the session alone. Postflight can still identify an already closed booking from complete financial evidence. An unresolved opening or missing final transition requires manual review.

**Session evidence (T32-03, T44-03, T44-04, B1-r2).** Opening, active discovery and stop must agree on shared identity, device, configuration, version, `started_on`, `expires_on` and `duration_seconds` fields. Start, expiry, activity and unused-time comparisons use exact decimal seconds with explicit grant-bound cross-host NTP skew tolerance `cross_host_skew_s` in `[0.0, 3.0]` (default `0.0` for strict zero-skew offline checks; up to `3.0 s` for WAN hardware execution). `LiveB1ChamberAdapter.utc_now()` is monotonic-steered from a single startup `(monotonic, UTC)` anchor so host/WSL2 NTP steps cannot inject mid-run wall-clock reversals. An explicit start must be feasible within `cross_host_skew_s` of idle preflight and every pre-booking UTC check, and possible by observation on both clocks. An established handle still gets one prompt release.

**Lifetime origins (T45-09, T45-B).** Each observation retains `expires_at` and `deadline_remaining_s`, including invalid markers that block matching. Absolute ends project through every applicable clock pair. Each duration keeps its own phase and clock origin, even if two phases have equal timestamps. Earlier UTC drift cannot shorten a later duration. When a monotonic origin is lost, the surviving UTC end can still project through earlier pairs to cap cleanup.

For an active account row, the adapter timestamps a potentially relative deadline when the eager or streamed body completes. The recovery digest binds `snapshot_received_at` and `snapshot_received_utc` when available. The later `snapshot_at` and `snapshot_utc` still mark wrapper return and supply the origin for direct adapters without HTTP evidence. Both stop projections use invocation time, falling back to close start then close end. Discovery excludes later stop evidence. Execution and replay require the earliest applicable expiry, including start plus 90 seconds, to follow the start strictly even for automatic settlement. Active sessions must be unexpired at discovery. Submission and receipt require six seconds of cleanup reserve. Stop completion may equal expiry.

**First activity and recovery (T37-03, T37-04, T38-03).** The start must be at or after the UTC readings at preflight and every opening observation. Each bracket contributes one leading projection in decimal seconds, computed as its leading monotonic time plus `started_on` minus its UTC reading. The trailing endpoint supplies no second UTC reading.

* The lower bound uses only the final booking bracket and the first genuine activity pair. That pair is `(t_open, t_open_utc)` for a returned handle or `(snapshot_at, snapshot_utc)` for recovery. A failed monotonic sample or missing UTC cannot supply that pair. The maximum of these projections must reach `t_open_invoke`. This decision stays fixed through dispatch, recovery, all release checks and replay. Preliminary setup and later UTC stalls cannot validate a predated start.
* The upper bound uses every genuine observation available at that phase, including preflight, all preliminary and final booking readings, opening and discovery body receipts, boot or recovery, dispatch, submission, batch receipt, release, close end and postflight. The maximum projection must be at or before first activity. Later forward UTC steps can tighten expiry without undoing a valid lower bound.

**Recovery receipt bound (T49-A, T50-A).** For active and already settled bookings, including full refunds, a genuine account body receipt also limits `started_on` whenever that receipt was recorded (bodies that may contain a relative deadline). Plain absolute-only account replies without an early receipt fall back to wrapper return (`snapshot_at`, `snapshot_utc`). When recorded, the start cannot exceed `snapshot_received_utc`, and with `snapshot_received_at` all start projections must fit by the earlier of that reading and wrapper return. Valid readings recovered after a timeout count. When a receipt is recorded, a wrapper delay cannot make a future start eligible. Only the final booking gate and the first activity pair at wrapper return supply lower-bound witnesses. The 90-credit reservation remains consumed.

**Stop HTTP observations (T41-04).** After inferred SDK entry, `close_http_samples` retains distinct ordered `{anchor, at, utc}` brackets through close completion. Each completed pair replaces its provisional leading sample. The closed event binds the list by digest. Settlement and readback use these observations alongside close-end and postflight pairs to check release and refunds at the original invocation. They leave the earlier `release_checks`, decision and claim intact. A failed monotonic read copied from a previous phase cannot supply a projection.

Recovery preserves the snapshot and history separately from the wrapper and adapter `release_checks`. Replay verifies each decision from that prefix. The closed event binds the recovery digest. A measured lapse is irreversible. If the leading monotonic sample already rules out release, the check records `utc=null`. Once UTC is available, its leading anchor constrains both start and expiry even if the next clock fails.

`release_outcome` records `not_eligible`, `authorized` or `withdrawn`. Only an authorized stop has a `release_decision_at`. Withdrawal records `expired`, `chronology`, `clock_error` or `watchdog` in `release_reason`. A pre-entry alarm withdraws an inferred ID. An isolated adapter observation fault while ownership still holds preserves one guarded attempt and blocks reconciliation. Later automatic settlement can prove the debit while a withdrawn opening remains uncertain and unreconciled.

**Unused time (T35-06).** Execution and replay intersect the first-active bound, explicit expiry, any start plus 90 seconds and every provider deadline source, including handle-only `expires_on`, `expires_at` and `deadline_remaining_s`. The synthetic stress charge limits work and is excluded from refund calculations. After arming, the adapter brackets `t_close_invoke_utc` between `t_close_invoke_anchor` and `t_close_invoke`. The wrapper start determines cleanup cost. The trailing invocation time determines the maximum unused seconds and whole-credit refund. Automatic closure before recovery has no runner stop time. A conflict blocks reconciliation and qualification while preserving wallet, charge, refund, net debit and transactions. Every close error, including HTTP 409, retains a sanitized diagnostic and blocks a pass even if billing reconciles.

**Release coverage (T37-05, T38-05).** Submission and receipt retain their original evidence and cleanup reserve. Settlement intersects all applicable lifetime and provider bounds, including genuine close-end and postflight pairs, at wrapper start, stop invocation and stop completion. Exact equality at completion is allowed. A negative decimal remainder fails reconciliation even for a zero refund with no unused-time echo. Replay checks continuous `unused_seconds` against the nonnegative maximum at invocation before flooring it for whole-credit refunds.

**Stop replies (T42-02, T42-03, T43-02, T43-03, T44-02, T44-B, T45-02, T46-01, T46-06).** Both cleanup routes validate every distinct completed HTTP 200 body. A bounded buffer captures consumed bytes once across `iter_content`, `iter_lines`, `raw.stream`, `raw.read`, `raw.read1` and `raw.read_chunked`, including nested calls. After disarm the adapter checks local bytes and clears the buffers without further provider I/O.

A close-delimited prefix stays unresolved until a full read, genuine EOF or iterator exhaustion. A local close, an empty read after close or a zero-size read or stream cannot supply that proof. The parser may close during a successful final read. Pending data and read errors invalidate the reply. An abandoned iterator requires independent proof of complete fixed-length delivery.

**HTTP completion (T47-01, T47-02, T48-01).** Both urllib3 and `http.client` require a nonempty ASCII hexadecimal chunk size before any optional extension. The adapter checks the token independently of the installed parser. Each size line, nonzero chunk payload and trailer line must end in CRLF. Completion requires the zero chunk and a final blank line. Every non-identity content coding must have a matching decoder that reached its end marker and drained all input and output. This applies to every layer, concatenated gzip members and preloaded caches. Unsupported, skipped or unverifiable codings fail closed. These checks use only the original reads.

**Transfer coding (T49-02).** Across all five JSON endpoints and batch submission, the adapter checks the ordered `Transfer-Encoding` fields in both urllib3 and Requests, including repeated and comma-separated values. An absent declaration is allowed. Each present declaration must specify exactly one `chunked` layer, the parser must be chunked and `Content-Length` must be absent. Empty, conflicting, repeated or unsupported layers invalidate streamed and preloaded replies.

**Whole-body coverage (T46-02, T47-B, T47-C, T48-03, T49-01, T49-05).** Handoff checks include prior reads, decoder state and chunk progress, even when a chunk read leaves the wire counter at zero. A preloaded identity cache must agree with every available declared and consumed byte count. Encoded lengths are compared only with wire counts. Malformed or conflicting lengths invalidate the cache.

Within `_sdk_http`, the first urllib3 read establishes the origin. Each stream tracks the decoded byte count and SHA-256 incrementally, counting nested reads once. A preloaded compressed cache needs a clean origin, successful reads, complete framing and decoding, and an exact length and digest match. An encoded stream drained before the call leaves no independent decoded count or digest to distinguish a complete cache from a suffix, so the adapter refuses it. A close-delimited cache also requires observed completion because a local close can leave a valid prefix with matching byte counts. Captures discard retained bytes above 1 MiB and continue counting and hashing. A matching full Requests cache can then establish coverage even for direct raw reads. No body is spooled to disk or reread for this check.

**Account, chamber and transaction evidence (T48-06, T49-03).** After disarm and before clearing captures, the adapter strictly decodes every consumed HTTP 200 body, including when the SDK parses `response.content` directly. The projected replies must agree with one another and with the SDK. Wire values govern the result. Chamber checks require the exact configuration, a null session and the expected device. Transaction histories must agree in order and projected fields. An SDK account timestamp rounded to binary64 must equal the float conversion of the exact wire value. Recovery, settlement and receipts retain the lossless timestamp.

Every stop wire reply must contain a `session` object. Malformed or conflicting replies leave an unresolved identity in both `http_stop_response` and `stop_response`. The closed event binds both projections by digest. Reconciliation and replay require exact agreement on all shared fields, including alternate deadlines, and check each projection against identity, timing, unused seconds and the ledger. Conflicts preserve the amounts and block matching and qualification.

An **empty SDK return** of `{}` or `None` after a valid HTTP 200 session means the SDK omitted its echo. The receipt stores `stop_response=null` and can match using `http_stop_response`. An **empty wire object** `{}` always fails. Only a single pre-consumed synthetic response with `raw is None` may use `{}` as a placeholder, and only when `Response.json()` was never started and the SDK returned a nonempty dictionary without an exception or alarm.

**Timestamp precision (T39-05, T40-05, T41-02, T41-B, T42-A, T42-B).** All five HTTP 200 JSON endpoints (opening, account snapshot, transactions, chamber inspection and stop) require strict UTF-8 and RFC 8259 numbers. They reject duplicate keys, `NaN`, `Infinity` and `-Infinity` anywhere in the body. Fractional tokens decode as `Decimal`. Timing calculations use an isolated 384-digit context. Frozen bridge comparisons retain their original 28-digit precision. The receipt keeps ordinary integers and floats whose decimal spelling reproduces the input exactly. Other timestamps, derived ends and decimal unused-time echoes use validated decimal strings. Values needing more than 368 fractional places are rejected before arithmetic. UTC datetimes contribute exact elapsed microseconds from the epoch. The booked end adds 90 seconds to the original start. Only the serialized provider UTC cutoff and live UTC timer endpoint round down to whole microseconds. With expiry `1767225683.7499999` and invocation `1767225669.75`, the remaining 13.9999999 seconds permit at most 13 whole credits.

**Opening exceptions (T30-07, T38-04).** Before SDK construction, the adapter projects identity and timing independently. Out-of-range JSON integers in opening fields, active sessions and stop echoes become explicit nulls while valid siblings such as `expires_on` survive. If opening evidence cannot be projected, the explicit conflict prevents recovery by ID and reconciliation. For an already closed booking without a handle, reconciliation and readback derive the candidate ID from the complete fresh transaction proof before checking the captured fields. A genuinely omitted or matching ID permits attribution. Ambiguous proof or conflicting fields keep the opening uncertain. No stop or submission follows an already closed booking. An established handle still receives one prompt release attempt.

Discovery preserves the projected wallet, active sessions, experiment count, fresh transactions, stopped ID and sanitized errors. Recovery with no fresh transactions requires a wallet of 484 and no active work. Otherwise the recovery transactions must exactly match the oldest part of the final fresh history, with the newest recovery balance equal to the observed wallet. Recovery errors, competing activity or contradictory evidence keep the opening unresolved. An explicit conflict in the opening identity or timing also prevents financial reconciliation. Execution and readback apply the same checks.

**Every consumed attempt remains frozen**, including a clean refusal, refund, unresolved incident or pass. Only a successful conditioning screen with verified billing can set `conditioning_screen_passed`. Washout stays null. Reset, reference population and P1 qualification remain false. B2–B4 and P1 remain held.
