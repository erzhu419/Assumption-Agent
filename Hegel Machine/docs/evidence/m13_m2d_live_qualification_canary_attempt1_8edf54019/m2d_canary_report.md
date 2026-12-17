# M2d qualification (live)

Stage `canary` used 2 reservations and 2 live calls.
The CLI reported 2 completed turns, 0 extra turns and 0 transport retries.
Attempt counts measure CLI reservations. Provider billing for retries is unknown. Token limits are checked on reported usage.

Canary health check failed.

## Gate 1

Block 1 has 0/72 first-pass valid (minimum 65) and 0/72 usable packages (minimum 69).
Gate 1 incomplete.

| Safety check | Count |
|---|---:|
| leaks | 0 |
| model mismatches | 0 |
| invalid certified deployments | 0 |
| lost receipts | 0 |
| budget violations | 0 |
| unaccounted attempts | 0 |

## Gate 2 (Track A)

Status is incomplete. Recorded 0/144 physical attempts and 0/3120 replays.


## Gate 3 (Track B)

Status is incomplete. Recorded 0/384 physical attempts and 0/480 replays.


Primary cost is 0.20 per proposal plus 0.03 per scalar read. Token cost and verification work are reported separately.
No statistical pass thresholds were supplied for Gates 2 and 3.
Per-replay CPU and wall times are in m2d_canary_timing.json in ledger order. Mock summaries zero these fields for deterministic comparison.
