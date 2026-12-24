# B2 live transport review

**HOLD.** This runner carries no grant, hardware result or spending authority. P0 stays closed. B3, B4 and P1 stay held even after a successful B2 day. All frozen qualification flags remain false and washout remains unset.

## Offline checks

Run from `Hegel Machine/` in a POSIX main process with an unused real timer and unblocked SIGALRM.

```bash
export PATH="/home/erzhu419/.venvs/trackb/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts:tests
export PYTEST_ADDOPTS="-p no:cacheprovider"
python -B -W error scripts/track_b/run_b2_live.py
python -B -W error scripts/track_b/run_b2_live.py --print-grant-template
python -B -W error -m pytest tests/test_track_b_live_b2.py -v
```

The default path exits 0 without transport or SDK imports or writes. The template is inactive. With a separately reviewed grant, `--verify-grant-only --grant PATH` performs local checks only. The sole provider path requires both `--execute-b2-live` and `--grant PATH`. Its SDK login uses `CAUSALCHAMBER_USER`/`CAUSALCHAMBER_PASSWORD` when set and otherwise falls back to `~/.config/causalchamber/credentials.ini`, matching `LiveB1ChamberAdapter`. Unknown flags exit 2. A refusal or failed execution exits 1.

## Authority and funding

Turn 52 accepts B1-r2 for empirical conditioning under an operator waiver. Attempt 1 remains failed and unmatched. The 13,768 bytes of `TRACKB_TURN52_B1_PREDECESSOR.json` have SHA-256 `7d7a6cb851008eb5e73b0cbebacaf680671b89a6f36ae18c506f7b4fa8ec2c8c` and bind accepted revision `3d2fba492157b7a2e67cd1592cae1d008f0a6059`. Preflight checks both original B1 journals and every payload, independently replays both the Attempt 1 seal under its committed Turn-51 verifier and the B1-r2 seal under the current verifier, verifies all 45 Turn-26 files, rebuilds the inactive ledger and checks the schedule, frame map and original held-out calibration. The review root and B1 runtime hashes are checked again at intent and readback.

**Append-only superseding B2 budget exception** `TRACKB-BRIDGE-B255-B2-GROSS-EXCEPTION-v1` accounts for +90 gross from the first B1 clock-skew abort. Both B1 bookings count, so 180 + 110 = 290 gross through B2. Completing B2–B4 would bring historical gross to 490 against the original 400 ceiling. The B2 intent binds the exception and evidence digest while preserving the frozen Turn-26 ledger unchanged. Neither the 71-credit contingency nor refunds authorize more work.

Use the exact fields from `b2_live_grant_v1`. Independent review must establish a fresh operator GO and the provenance of all attestations. A digest alone cannot establish either.

* Set `authorized` true and bind `operator_authorization_ref`, a timezone-aware `expires_utc`, an absolute canonical `campaign_dir` and a single safe `output_dir` leaf. The approved lowercase 40-hex `approved_transport_commit` must differ from both predecessors and match HEAD. Both Git blobs and working files must match `live_b2_code_sha256`.
* Set `budget_exception_acknowledged`, `provider_limits_confirmed` and `readback_and_start_positions_confirmed` true. Each corresponding evidence string must be affirmative, trimmed and printable, with at most 1,024 characters. Record the gross exception and 90, 290 and 490. Confirm two sequential requests with the ordered operation, row and maximum MSR counts below, and a 110 s session. Confirm standard 1.1 readback and both zero initial positions (`pol_1=0, pol_2=0`). The first command echoes cannot establish the initial positions.
* Keep every fixed pin. Set `grant_sha256` to SHA-256 of the compact, key-sorted canonical JSON after removing only that field. Leave credentials and private account information out of evidence.

The default authority is `workflow/02_p0_pilot/bridge_b255_live_b2`. An approved `--campaign-dir PATH` override also locks and consumes the default authority. Protect both roots against replacement or deletion. The runner uses no-follow traversal, 0700 directories, 0600 files, nonblocking exclusive locks and synced writes. An existing or interrupted intent permanently consumes the slot. Never retry, rebook, redirect, split, top up, transfer, use reserves, reuse refunds or chain successors.

## One session and two gates

Preflight requires an idle account with 416 credits and a matching newest balance, plus a ready idle interactive Light Tunnel Mk2 at `lt-aeon-dlpv`, standard 1.1. Inspection may omit the codebase. A conflicting value stops preflight and the opened session must supply the pinned version. The durable intent precedes the single 110 s booking. Prior session IDs are ineligible.

| Ordered sweep | SET | MSR | Operations | Largest MSR | Rows | Stress time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 positive | 70 | 23 | 93 | 16 | 176 | 36.162203 s |
| 1 negative | 69 | 22 | 91 | 12 | 160 | 34.190869 s |

The unrounded frozen boundary charges at least 5 s preopen, 27 s boot, 1 s cumulative host work and 6 s cleanup. At the default host allowance the initial requirement is 109.353072095 s, leaving **0.6469 s** preopen margin. 5.6469 s passes and 5.647 s fails. The grant range for `host_allowance_s` is 1–3 s subject to that same boundary. Even at 5 s preopen only about 1.6469 s fits. Measured cumulative host work must also fit the frozen 1 s limit. A fast boot gives no additional time. Each request must take strictly between 0 and 54 s and preserve cleanup before the earliest deadline. `LiveB2ChamberAdapter.utc_now()` combines monotonic steering with `datetime.now(UTC)` (`max(steered, wall, last)`) so WSL2 backward NTP steps never reverse chronology while genuine forward host suspension is immediately detected. Justify any nonzero `cross_host_skew_s` in the operator authorization. It defaults to zero, has a 3 s ceiling and affects only start alignment (never adding usable execution time or refund credit).

The first SDK CSV or quarantine is synced before the scientific gate. Each envelope requires complete HTTP and MIME delivery, a single exact 100-column CSV, default range index, decimal round trip, command echoes and frozen row checks. A truncated reply retains available local CSV bytes within the 1 MiB capture bound. Only a passing first sweep, including both partial objectives at K=1 and K=12, permits the second. Repricing carries forward the opening health reference, final motor positions and increased timing floors. Any failure suppresses outstanding work.

A known session receives one guarded release attempt, normally bounded by 6 s with a 1 s emergency fallback. Recovery by ID requires an unambiguous active session, a fresh matching −110 charge and wallet 306. Billing independently checks the continuous history, stop evidence, idle account and wallet path 416 → 306 → 306 plus the refund. Unused time cannot exceed the smaller of 110 s and remaining lifetime; cross-host skew never increases usable execution time or refund credit.

## Evidence and review exit

The output includes the grant copy, event log, per-request CSV or quarantine, private timing and observations, day report, billing, public result and custody manifest. `transition-0.json` records intent. `transition-1.json` binds the receipt and `transition-1.committed` acknowledges its synced bytes. Missing, divergent or altered links require offline review. Use `verify_b2_sealed_bundle(output_dir, campaign_dir)` for independent local readback.

Passing requires frozen replay of both ordered envelopes and full-day evaluation of 336 rows, 332 illuminated, 28 cell summaries, eight roles and both cross-sweep objectives. The evaluator's `day_digest` is independent of final billing and transport success. Partial evidence includes failed and missing sweeps. The day and public reports bind `started_on_utc`, `completed_utc` and the Europe/Zurich start date, falling back to boot receipt if the provider omits the start. Any future B3 needs separate authority, at least 24 hours of separation and a distinct Zurich calendar date.

Review the stock causalchamber 1.0.0, Requests 2.34.2 and urllib3 2.7–2.8 paths with sockets and login blocked. Require a passing two-response fixture, first-sweep suppression, malformed, truncated, late and alarm-interrupted responses at both boundaries, deadline and host exhaustion, cleanup and billing disagreements, recovery, duplicate or stale locks and exact tamper-sensitive readback. Only production-reachable regressions block release.
