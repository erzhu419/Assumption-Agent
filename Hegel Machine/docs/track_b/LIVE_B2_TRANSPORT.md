# B2-r2 live transport review

**HOLD.** Turn 58 approves offline implementation only. B2-r2 remains inactive (`authorized=false`, `permitted_gross=0`). P0 stays closed. B3, B4 and P1 stay held even after a successful B2-r2 day. All frozen qualification flags remain false and washout remains unset.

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

Attempt 1 retains its 110-credit charge and 416 → 306 → 390 history. The original Turn-55 proposal (`a3ec7ec566d2bf7bcc8a666e5b2cdbc618e943838a9a11642c4ed0c7e227d43c`) stays intact. Turn 58 changes only the exception ID, cap, incremental gross, wallet floor and two cumulative gross totals in an in-memory copy. Its canonical SHA-256 is `5d71e25226d12c0b575eef6637a084f7eb18357023d1e08f4b65503c26900494`. The grant, intent and receipt bind both reference hashes, both exception IDs, both caps and the policy `cold_boot_safe_120s_superseding_warm_standard_v1`.

Before login, preflight verifies all 45 Turn-26 files, the inactive ledger, plan, frame map and calibration. It checks all three campaigns’ custody manifests, transitions and payloads, including private bytes. B1 Attempt 1 replays under the Turn-51 verifier and B1-r2 under the accepted verifier. B2 Attempt 1 replays against the original campaign and calibration using an isolated temporary code root with the verified Turn-54 module, CLI and Turn-52 predecessor from `e005c93c63785bb8ed5466abfc50df70bd94d0c2`. Its grant must validate at the recorded preflight time and the failed result and receipt must reproduce exactly.

## Authority and funding

Only a fresh `b2_r2_120s_live_grant_v1` bound to an independently accepted amendment can authorize this slot. Both older schemas and 110 s attestations are invalid. Require fresh 120 s provider scope and reset evidence or a permissible operator waiver specific to B2-r2 at 120 s, a separate gross exception and fresh operator secondary GO. A waiver cannot override provider restrictions or substitute for ETH confirmation.

The required append-only gross exception `TRACKB-BRIDGE-B255-B2-R2-120S-GROSS-EXCEPTION-v1` supersedes `TRACKB-BRIDGE-B255-B2-R2-GROSS-EXCEPTION-v1`. Prior gross 290 plus 120 gives 410 through B2-r2, 210 above the original through-B2 plan of 200 and 10 above the original total ceiling of 400. B3 and B4 would project to 610. The Turn-26 ledger stays frozen and inactive. No contingency, refund or projected balance authorizes further work.

* Set `authorized` true and bind `operator_authorization_ref`, a timezone-aware `expires_utc`, an absolute canonical `campaign_dir` and a single safe `output_dir` leaf. The lowercase 40-hex `approved_transport_commit` must match HEAD and differ from the Turn-26, accepted B1-r2, Turn-54 and Turn-57 commits. Both Git blobs and working files must match `live_b2_code_sha256`.
* Set `budget_exception_acknowledged`, `provider_limits_confirmed` and `readback_and_start_positions_confirmed` true. Each corresponding evidence string must be affirmative, trimmed and printable, with at most 1,024 characters. Acknowledge the append-only gross exception, frozen ledger and all eight amounts above. Confirm a 120 s session and two sequential requests with the ordered operation, row and maximum MSR counts below. Confirm standard 1.1 readback and both zero initial positions (`pol_1=0, pol_2=0`). The first command echoes cannot establish the initial positions.
* Set `host_ntp_sync_confirmed` true. In `host_ntp_sync_evidence`, record `source`, execution `host` (including Windows and WSL2 as applicable), `observed_utc`, `offset_s` and `rtt_s`. Source and host must each be printable, trimmed and 1–256 characters long. Require absolute NTP offset ≤ 0.15 s and 0 < RTT ≤ 1 s.
* Omit the retired `warm_standard_confirmed` and `warm_standard_evidence` fields. Either field invalidates the grant.
* Keep every fixed pin. Set `grant_sha256` to SHA-256 of the compact, key-sorted canonical JSON after removing only that field. Leave credentials and private account information out of evidence.

The NTP observation requires a timezone-aware ISO-8601 timestamp no more than 900 s old or 5 s ahead. Renew it after any wait or clock change. Intent binds `host_ntp_sync_evidence_sha256`. The runner checks freshness before login, provider preflight, intent and booking. Readback checks the recorded `preflight_utc` and, if invoked, the booking time.

The default authority is `workflow/02_p0_pilot/bridge_b255_live_b2_r2`. Historical roots are excluded. An approved `--campaign-dir PATH` override also locks and consumes the default authority. Protect both roots against replacement or deletion. The runner uses no-follow traversal, 0700 directories, 0600 files, nonblocking exclusive locks and synced writes. An existing or interrupted intent permanently consumes the same slot. No 110 s fallback, paid warm-up, retry, rebooking, extension, split, top-up, transfer, reserve draw, refund reuse or successor is allowed.

## One session and two gates

Preflight requires an idle account with 390 credits and a ready, idle interactive Light Tunnel Mk2 at `lt-aeon-dlpv`, standard 1.1. An active external booking blocks admission. Inspection may omit the codebase. A conflicting value stops preflight and the opened session must supply the pinned version. Durable intent precedes the single booking, which must echo exactly 120 s. Prior session IDs are ineligible.

T56-01 requires the 20 ordered preflight transaction IDs to reproduce B2 Attempt 1’s postflight hash (`c90f87966da2408f1e83f64ec15ac99114d2c521a65a13ea6f1710c8d19d2084`) before intent, during reconciliation and on sealed readback. The newest two rows must match its reconciliation and charge, including session, amounts and balances.

| Ordered sweep | SET | MSR | Operations | Largest MSR | Rows | Stress time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 positive | 70 | 23 | 93 | 16 | 176 | 36.162203 s |
| 1 negative | 69 | 22 | 91 | 12 | 160 | 34.190869 s |

At the initial STRESS floors, with `host_allowance_s=1.0` and 6 s cleanup, the two requests and reserves need 77.35307209519365 s. The 120 s admission check uses unrounded values and requires

```text
max(5, preopen_s) + max(27, boot_s) <= 42.64692790480635
```

At 5 s preopen, the recorded 28.357225 s boot leaves about 9.29 s of margin. A tighter deadline or higher observed costs can still block admission. The grant permits a host bound of 1–3 s subject to the same pricing check. Measured cumulative host work must fit the frozen 1 s limit. Each request must satisfy `0 < wall_s < 54` and preserve cleanup before the earliest deadline. `LiveB2ChamberAdapter.utc_now()` takes the maximum of monotonic steering, wall time and its last reading. Keep `cross_host_skew_s` at zero unless the operator justifies a start allowance of at most 1 s. Skew never increases usable execution time or refund credit.

The first SDK CSV or quarantine is synced before the scientific gate. Each envelope requires complete HTTP and MIME delivery, a single exact 100-column CSV, default range index, decimal round trip, command echoes and frozen row checks. A truncated reply retains available local CSV bytes within the 1 MiB capture bound. Only a passing first sweep, including both partial objectives at K=1 and K=12, permits the second. Repricing carries forward the opening health reference, final motor positions and increased timing floors. Any failure suppresses outstanding work.

A known session receives one guarded release attempt, normally bounded by 6 s with a 1 s emergency fallback. A charged opening and recovery by ID both require a fresh matching −120 charge and wallet 390 → 270. Recovery also requires unambiguous ownership of the active session. Settlement checks continuous history, stop evidence, an idle account and 270 plus the verified refund, including zero. Unused time cannot exceed `min(Decimal(120), remaining)` with zero settlement skew. A proven no-charge refusal leaves 390 with zero charge, refund and net debit.

## Evidence and review exit

The output includes the grant copy, event log, per-request CSV or quarantine, private timing and observations, day report, billing, public result and custody manifest. `transition-0.json` records intent. `transition-1.json` binds the receipt and `transition-1.committed` acknowledges its synced bytes. Missing, divergent or altered links require offline review. Use `verify_b2_sealed_bundle(output_dir, campaign_dir)` for independent local readback.

The B2-only 120 s replay governs admission and the day result. Both `b2_day.json` and `b2_public.json` record `frozen_turn26_cap_s=110`, `session_cap_s=120` and `cold_start_policy`. A separate frozen 110 s replay uses the same envelopes, timing, interruption and effective deadline. The day report records its cap, pass and stop flags and replay hash in `frozen_110s_counterfactual`. The public report includes `frozen_110s_counterfactual_passed`. This diagnostic cannot veto a passing 120 s day or establish historical booking or billing compliance.

Passing requires both ordered envelopes and full-day evaluation of 336 rows, 332 illuminated, 28 cell summaries, eight roles and both cross-sweep objectives. The frozen evaluator's `day_digest` is independent of final billing and transport success. Partial evidence includes failed and missing sweeps. The day and public reports bind `started_on_utc`, `completed_utc` and the Europe/Zurich start date, falling back to boot receipt if the provider omits the start. Any future B3 needs separate authority, at least 24 hours of separation and a distinct Zurich calendar date.

Review the stock causalchamber 1.0.0, Requests 2.34.2 and urllib3 2.7–2.8 paths with sockets and login blocked. Require a passing two-response fixture, first-sweep suppression, malformed, truncated, late and alarm-interrupted responses at both boundaries, deadline and host exhaustion, cleanup and billing disagreements, recovery, duplicate or stale locks and exact tamper-sensitive readback. Only production-reachable regressions block release.

## Terminal Closure — Turn 60 (`TRACKB-BRIDGE-B255-v1` Closed at `B2-r2`)

* **Turn 59 (`ACCEPT`, 0 P0 · 0 P1)**: Approved the 120 s cold-boot-safe transport at commit `beacff2c2152bff266bb3ddc2a53f03cba78fc3c` (`live_b2_transport.py`: `e7045c3d516a3207e6e270d44508ddd05a2918ffeeca54c9ffafe0386ad9bb97`; `run_b2_live.py`: `dda76b26f5f63bc8a0a6a822f16551e8921ef68eee3df48b836290fb7fdaff25`).
* **Single Live Execution (`bridge_b255_live_b2_r2`, session `0eeb4273-d7f9-4c92-aad0-d1ed6a322bdd`, Zurich date `2026-12-24`)**: Executed once under `b2_r2_120s_live_grant_v1`, `TRACKB-BRIDGE-B255-B2-R2-120S-GROSS-EXCEPTION-v1`, empirical waiver `WAIVER-TRACKB-B2-R2-120S-20261224-v1`, and fresh host NTP (`+0.119 s`, RTT `0.2165 s`, zero skew). Preopen (`4.294 s`, charged `5 s`), cold boot (`24.092 s`, charged `27 s`), Request 0 (`176 × 100` CSV, `27.559 s`, decimal round-trip verified), and early stop (`0.827 s`) all passed transport, timing, and zero-skew settlement (`unused_seconds = 67.771 s <= remaining = 68.354621 s`, **67 credits refunded**, wallet `390 -> 270 -> 337`, net debit `53`, cumulative historical gross `410`, refunds `263`, net `147`, postflight 20-ID SHA-256 `cf5b4d234172512de2e4d2524e165a0e2ade0042d378cc37cecbeb945b993546`).
* **Scientific Outcome**: Request 0 passed individual count bounds (`< 0.040`), matched `R vs N` prediction checks (`< 0.010`), all ten nonzero-angle mode cells, and `D_lock_partial` (`K=1: 0.000180`, `K=12: 0.002529`), but failed six prespecified centered `0°` mean/tail checks (`0.010` threshold = `7.195` nominal counts; observed `+0.010107` to `+0.017062`). The online gate halted before Request 1 (`missing_sweeps = ["-1"]`, `complete = false`, `day_digest = null`).
* **Turn 60 Terminal Ruling (`ACCEPT — Path 1 Closure`)**: `B2-r2` is permanently classified as **`FAILED_SCIENTIFIC_SWEEP / FROZEN / RECONCILED`**. `B1-r2` acceptance is preserved; `B1 Attempt 1` and `B2 Attempt 1` remain `FAILED / FROZEN / UNMATCHED`; **`TRACKB-BRIDGE-B255-v1` is closed with zero further live spend**; `B3`, `B4`, and `P1` remain strictly on **`HOLD`** (`authorized = false`, `permitted_gross = 0`, remaining wallet **`337` credits**).
* **Immutable Turn-60 Terminal Archive Artifacts (stored verbatim beside this document)**:
  * `TRACKB_TURN60_B2_R2_ARCHIVE.json` (`17,364` bytes, no trailing newline, SHA-256 `d61135f228cd093e32cf000541b5c4d12b61dabcf2cc76db3bb6091b783ebbad`)
  * `TrackB_Turn60_Verify.py` (`24,265` bytes, SHA-256 `54e4825af29946f0d22113eef7d743c199c6ba44f0f86f608a4dfecf9017c49c`)
  * `TrackB_Turn60_Ruling.md` (`14,087` bytes, SHA-256 `1d642842f94d873d16f6fdca5a97e086d5e5ab7a005233f1b7521e61b711a13a`)

