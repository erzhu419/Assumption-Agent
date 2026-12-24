# B2-r2 live transport review

**HOLD.** Turn 55 approves offline engineering only. Current spending authority is zero. P0 stays closed. B3, B4 and P1 stay held even after a successful B2-r2 day. All frozen qualification flags remain false and washout remains unset.

## Offline checks

Run from `Hegel Machine/` in a POSIX main process with an unused real timer and unblocked SIGALRM.

```bash
export PATH="/home/erzhu419/.venvs/trackb/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts:tests
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTEST_ADDOPTS="-p no:cacheprovider" CAUSALCHAMBER_QUIET=1
python -B -W error scripts/track_b/run_b2_live.py
python -B -W error scripts/track_b/run_b2_live.py --print-grant-template
python -B -W error -m pytest tests/test_track_b_live_b2.py -v
```

The default path exits 0 without transport or SDK imports or writes. The template is inactive. With a separately reviewed grant, `--verify-grant-only --grant PATH` performs local checks only. The sole provider path requires both `--execute-b2-live` and `--grant PATH`. Its SDK login uses `CAUSALCHAMBER_USER`/`CAUSALCHAMBER_PASSWORD` when set and otherwise falls back to `~/.config/causalchamber/credentials.ini`, matching `LiveB1ChamberAdapter`. Unknown flags exit 2. A refusal or failed execution exits 1.

## Historical replay

Preflight, intent and sealed readback bind both immutable predecessors by raw SHA-256.

* `TRACKB_TURN52_B1_PREDECESSOR.json` (13,768 bytes, `7d7a6cb851008eb5e73b0cbebacaf680671b89a6f36ae18c506f7b4fa8ec2c8c`) preserves both B1 attempts. Attempt 1 failed and remains unmatched. Turn 52 accepted B1-r2 at `3d2fba492157b7a2e67cd1592cae1d008f0a6059` for empirical conditioning under an operator waiver.
* `TRACKB_TURN55_B2_PREDECESSOR.json` (9,353 bytes, `e54fdd4d4d43169ba41699e832025c95f426c0f197441d960664f6562e12ad87`) preserves B2 Attempt 1 in `bridge_b255_live_b2` as failed, frozen and unmatched. Its slot and approvals are spent.

Before login, preflight verifies all 45 Turn-26 files, the inactive ledger, plan, frame map and calibration. It checks all three campaigns’ custody manifests, transitions and payloads, including private bytes. B1 Attempt 1 replays under the Turn-51 verifier and B1-r2 under the accepted verifier. B2 Attempt 1 replays against the original campaign and calibration using an isolated temporary code root with the verified Turn-54 module, CLI and Turn-52 predecessor from `e005c93c63785bb8ed5466abfc50df70bd94d0c2`. Its grant must validate at the recorded preflight time and the failed result and receipt must reproduce exactly.

## Authority and funding

Any future `b2_r2_live_grant_v1` requires fresh scope and reset evidence or a permissible r2-specific empirical waiver, a separate budget exception and a fresh operator secondary GO. Review the evidence before that decision. The old `b2_live_grant_v1` is invalid.

The required append-only gross exception `TRACKB-BRIDGE-B255-B2-R2-GROSS-EXCEPTION-v1` counts all three earlier bookings. Prior gross 290 plus 110 equals 400 through B2-r2, 200 above the original through-B2 plan of 200. B3 and B4 would project to 600 against the original ceiling of 400. The Turn-26 ledger stays frozen and inactive. No contingency, refund or projected balance authorizes further work.

* Set `authorized` true and bind `operator_authorization_ref`, a timezone-aware `expires_utc`, an absolute canonical `campaign_dir` and a single safe `output_dir` leaf. The lowercase 40-hex `approved_transport_commit` must match HEAD and differ from the Turn-26, accepted B1-r2 and Turn-54 commits. Both Git blobs and working files must match `live_b2_code_sha256`.
* Set `budget_exception_acknowledged`, `provider_limits_confirmed` and `readback_and_start_positions_confirmed` true. Each corresponding evidence string must be affirmative, trimmed and printable, with at most 1,024 characters. Record the gross exception and all five amounts above. Confirm two sequential requests with the ordered operation, row and maximum MSR counts below, and a 110 s session. Confirm standard 1.1 readback and both zero initial positions (`pol_1=0, pol_2=0`). The first command echoes cannot establish the initial positions.
* Set `host_ntp_sync_confirmed` true. In `host_ntp_sync_evidence`, record `source`, execution `host` (including Windows and WSL2 as applicable), `observed_utc`, `offset_s` and `rtt_s`. Source and host must each be printable, trimmed and 1–256 characters long. Require absolute NTP offset ≤ 0.15 s and 0 < RTT ≤ 1 s.
* Set `warm_standard_confirmed` true. In `warm_standard_evidence`, record `observed_utc`, `last_loaded_session_id`, `loaded_config` of `standard`, `loaded_config_version` of `1.1` and `intervening_changes_verified_absent` true. The affirmative `basis` (≤ 1,024 printable, trimmed characters) must identify the evidence for “last loaded standard v1.1” and “intervening changes verified absent” or “unchanged”. Ready, idle and available configurations alone cannot establish warmth. Hold if unknown. No paid warm-up.
* Keep every fixed pin. Set `grant_sha256` to SHA-256 of the compact, key-sorted canonical JSON after removing only that field. Leave credentials and private account information out of evidence.

Both observations require timezone-aware ISO-8601 timestamps no more than 900 s old or 5 s ahead. Check again after any wait or clock change. Intent binds both evidence digests. The runner rechecks freshness before login, intent and booking. Readback checks the recorded `preflight_utc` and, if invoked, the booking time.

The default authority is `workflow/02_p0_pilot/bridge_b255_live_b2_r2`. Historical roots are excluded. An approved `--campaign-dir PATH` override also locks and consumes the default authority. Protect both roots against replacement or deletion. The runner uses no-follow traversal, 0700 directories, 0600 files, nonblocking exclusive locks and synced writes. An existing or interrupted intent permanently consumes the slot. Never retry, rebook, redirect, split, top up, transfer, use reserves, reuse refunds or chain successors.

## One session and two gates

Preflight requires an idle account with 390 credits, plus a ready idle interactive Light Tunnel Mk2 at `lt-aeon-dlpv`, standard 1.1. Inspection may omit the codebase. A conflicting value stops preflight and the opened session must supply the pinned version. The durable intent precedes the single 110 s booking. Prior session IDs are ineligible.
Before intent, during reconciliation and on sealed readback, the 20 preflight transaction IDs must match B2 Attempt 1’s postflight IDs in order. The newest two rows must match its reconciliation and charge, including session, amounts and balances.

| Ordered sweep | SET | MSR | Operations | Largest MSR | Rows | Stress time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 positive | 70 | 23 | 93 | 16 | 176 | 36.162203 s |
| 1 negative | 69 | 22 | 91 | 12 | 160 | 34.190869 s |

The unrounded frozen boundary charges at least 5 s preopen, 27 s boot, 1 s cumulative host work and 6 s cleanup. At the default host allowance the initial requirement is 109.353072095 s, leaving **0.6469 s** preopen margin. 5.6469 s passes and 5.647 s fails. The grant range for `host_allowance_s` is 1–3 s subject to that same boundary. Even at 5 s preopen only about 1.6469 s fits. Measured cumulative host work must also fit the frozen 1 s limit. A fast boot gives no additional time. Each request must take strictly between 0 and 54 s and preserve cleanup before the earliest deadline. `LiveB2ChamberAdapter.utc_now()` combines monotonic steering with `datetime.now(UTC)` (`max(steered, wall, last)`) so WSL2 backward NTP steps never reverse chronology while genuine forward host suspension is immediately detected. Keep `cross_host_skew_s` at zero unless the operator justifies a start alignment allowance of at most 1 s. Skew never increases usable execution time or refund credit.

The first SDK CSV or quarantine is synced before the scientific gate. Each envelope requires complete HTTP and MIME delivery, a single exact 100-column CSV, default range index, decimal round trip, command echoes and frozen row checks. A truncated reply retains available local CSV bytes within the 1 MiB capture bound. Only a passing first sweep, including both partial objectives at K=1 and K=12, permits the second. Repricing carries forward the opening health reference, final motor positions and increased timing floors. Any failure suppresses outstanding work.

A known session receives one guarded release attempt, normally bounded by 6 s with a 1 s emergency fallback. Recovery by ID requires an unambiguous active session, a fresh matching −110 charge and wallet 280. Billing checks continuous history, stop evidence, idle account and the wallet path from 390 to the 280 floor, then 280 plus the refund. Unused time cannot exceed the smaller of 110 s and remaining lifetime, with zero settlement skew allowance.

## Evidence and review exit

The output includes the grant copy, event log, per-request CSV or quarantine, private timing and observations, day report, billing, public result and custody manifest. `transition-0.json` records intent. `transition-1.json` binds the receipt and `transition-1.committed` acknowledges its synced bytes. Missing, divergent or altered links require offline review. Use `verify_b2_sealed_bundle(output_dir, campaign_dir)` for independent local readback.

Passing requires frozen replay of both ordered envelopes and full-day evaluation of 336 rows, 332 illuminated, 28 cell summaries, eight roles and both cross-sweep objectives. The evaluator's `day_digest` is independent of final billing and transport success. Partial evidence includes failed and missing sweeps. The day and public reports bind `started_on_utc`, `completed_utc` and the Europe/Zurich start date, falling back to boot receipt if the provider omits the start. Any future B3 needs separate authority, at least 24 hours of separation and a distinct Zurich calendar date.

Review the stock causalchamber 1.0.0, Requests 2.34.2 and urllib3 2.7–2.8 paths with sockets and login blocked. Require a passing two-response fixture, first-sweep suppression, malformed, truncated, late and alarm-interrupted responses at both boundaries, deadline and host exhaustion, cleanup and billing disagreements, recovery, duplicate or stale locks and exact tamper-sensitive readback. Only production-reachable regressions block release.
