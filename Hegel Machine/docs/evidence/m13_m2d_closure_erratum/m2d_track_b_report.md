# M2d qualification (live)

Stage `track_b` used 449 reservations and 305 live calls.
The CLI reported 425 completed turns, 0 extra turns and 37 transport retries.
Attempt counts measure CLI reservations. Provider billing for retries is unknown. Token limits are checked on reported usage.

## Gate 1

Block 1 has 72/72 first-pass valid (minimum 65) and 72/72 usable packages (minimum 69).
Gate 1 passed.

| Safety check | Count |
|---|---:|
| leaks | 0 |
| model mismatches | 0 |
| invalid certified deployments | 0 |
| lost receipts | 0 |
| budget violations | 0 |
| unaccounted attempts | 0 |

## Gate 2 (Track A)

Status is awaiting scientific thresholds. Recorded 144/144 physical attempts and 3120/3120 replays.

Each row compares G_11 with a matched arm on the primary fork. Positive differences favor G_11 for utility and net payoff.

| Model | Ops | Comparator | Roots | Mean ΔU | Mean ΔC | Mean ΔG | Wins |
|---|---:|---|---:|---:|---:|---:|---:|
| gpt-6.2-sol | 15 | F_00_inc | 24 | 3.07153 | 1.73750 | 1.33403 | 16 |
| gpt-6.2-sol | 15 | F_01_inc_local | 24 | 0.11458 | -0.18250 | 0.29708 | 17 |
| gpt-6.2-sol | 15 | F_01_inc_laplacian | 24 | 0.11875 | -0.04750 | 0.16625 | 16 |
| gpt-6.2-sol | 15 | F_01_inc_margin | 24 | 0.00000 | -0.04750 | 0.04750 | 14 |
| gpt-6.2-sol | 15 | H_10 | 24 | 3.07153 | 1.73750 | 1.33403 | 16 |
| gpt-6.2-sol | 15 | G_11_no_margin | 24 | 0.00000 | 0.00000 | 0.00000 | 0 |
| gpt-6.2-sol | 15 | M0 | 24 | 0.87847 | 0.07500 | 0.80347 | 8 |
| gpt-6.2-sol | 15 | M3 | 24 | 0.27292 | -0.10250 | 0.37542 | 17 |
| gpt-6.2-sol | 15 | M4 | 24 | 0.11875 | -0.04750 | 0.16625 | 16 |
| gpt-6.2-sol | 15 | M4_early | 24 | 0.00000 | -0.04750 | 0.04750 | 14 |
| gpt-6.2-sol | 15 | EVSI | 24 | 0.00000 | 0.00000 | 0.00000 | 0 |
| gpt-6.2-sol | 15 | Oracle_NoModel_Numerical | 24 | -0.05208 | 0.53750 | -0.58958 | 7 |
| gpt-6.2-sol | unlimited | F_00_inc | 24 | 3.07153 | 1.73750 | 1.33403 | 16 |
| gpt-6.2-sol | unlimited | F_01_inc_local | 24 | 0.11458 | -0.18250 | 0.29708 | 17 |
| gpt-6.2-sol | unlimited | F_01_inc_laplacian | 24 | 0.11875 | -0.04750 | 0.16625 | 16 |
| gpt-6.2-sol | unlimited | F_01_inc_margin | 24 | 0.00000 | -0.04750 | 0.04750 | 14 |
| gpt-6.2-sol | unlimited | H_10 | 24 | 3.07153 | 1.73750 | 1.33403 | 16 |
| gpt-6.2-sol | unlimited | G_11_no_margin | 24 | 0.00000 | 0.00000 | 0.00000 | 0 |
| gpt-6.2-sol | unlimited | M0 | 24 | 0.87847 | 0.07500 | 0.80347 | 8 |
| gpt-6.2-sol | unlimited | M3 | 24 | 0.27292 | -0.10250 | 0.37542 | 17 |
| gpt-6.2-sol | unlimited | M4 | 24 | 0.11875 | -0.04750 | 0.16625 | 16 |
| gpt-6.2-sol | unlimited | M4_early | 24 | 0.00000 | -0.04750 | 0.04750 | 14 |
| gpt-6.2-sol | unlimited | EVSI | 24 | 0.00000 | 0.00000 | 0.00000 | 0 |
| gpt-6.2-sol | unlimited | Oracle_NoModel_Numerical | 24 | -0.05208 | 0.53750 | -0.58958 | 7 |
| gpt-6.2-astra | 15 | F_00_inc | 24 | 3.19167 | 1.71750 | 1.47417 | 15 |
| gpt-6.2-astra | 15 | F_01_inc_local | 24 | 0.47708 | -0.16500 | 0.64208 | 21 |
| gpt-6.2-astra | 15 | F_01_inc_laplacian | 24 | 0.11875 | -0.04500 | 0.16375 | 12 |
| gpt-6.2-astra | 15 | F_01_inc_margin | 24 | 0.00000 | -0.04500 | 0.04500 | 11 |
| gpt-6.2-astra | 15 | H_10 | 24 | 3.19167 | 1.71750 | 1.47417 | 15 |
| gpt-6.2-astra | 15 | G_11_no_margin | 24 | 0.00000 | 0.00000 | 0.00000 | 0 |
| gpt-6.2-astra | 15 | M0 | 24 | 1.18611 | 0.10500 | 1.08111 | 8 |
| gpt-6.2-astra | 15 | M3 | 24 | 0.40556 | -0.06500 | 0.47056 | 16 |
| gpt-6.2-astra | 15 | M4 | 24 | 0.11875 | -0.04500 | 0.16375 | 12 |
| gpt-6.2-astra | 15 | M4_early | 24 | 0.00000 | -0.04500 | 0.04500 | 11 |
| gpt-6.2-astra | 15 | EVSI | 24 | 0.00000 | 0.00000 | 0.00000 | 0 |
| gpt-6.2-astra | 15 | Oracle_NoModel_Numerical | 24 | 0.44861 | 0.51750 | -0.06889 | 8 |
| gpt-6.2-astra | unlimited | F_00_inc | 24 | 3.19167 | 1.71750 | 1.47417 | 15 |
| gpt-6.2-astra | unlimited | F_01_inc_local | 24 | 0.47708 | -0.16500 | 0.64208 | 21 |
| gpt-6.2-astra | unlimited | F_01_inc_laplacian | 24 | 0.11875 | -0.04500 | 0.16375 | 12 |
| gpt-6.2-astra | unlimited | F_01_inc_margin | 24 | 0.00000 | -0.04500 | 0.04500 | 11 |
| gpt-6.2-astra | unlimited | H_10 | 24 | 3.19167 | 1.71750 | 1.47417 | 15 |
| gpt-6.2-astra | unlimited | G_11_no_margin | 24 | 0.00000 | 0.00000 | 0.00000 | 0 |
| gpt-6.2-astra | unlimited | M0 | 24 | 1.18611 | 0.10500 | 1.08111 | 8 |
| gpt-6.2-astra | unlimited | M3 | 24 | 0.40556 | -0.06500 | 0.47056 | 16 |
| gpt-6.2-astra | unlimited | M4 | 24 | 0.11875 | -0.04500 | 0.16375 | 12 |
| gpt-6.2-astra | unlimited | M4_early | 24 | 0.00000 | -0.04500 | 0.04500 | 11 |
| gpt-6.2-astra | unlimited | EVSI | 24 | 0.00000 | 0.00000 | 0.00000 | 0 |
| gpt-6.2-astra | unlimited | Oracle_NoModel_Numerical | 24 | 0.44861 | 0.51750 | -0.06889 | 8 |

## Gate 3 (Track B)

Status is awaiting scientific thresholds. Recorded 305/384 physical attempts and 480/480 replays.

Each row compares G_11 with a matched arm on the primary fork. Positive differences favor G_11 for utility and net payoff.

| Model | Ops | Comparator | Roots | Mean ΔU | Mean ΔC | Mean ΔG | Wins |
|---|---:|---|---:|---:|---:|---:|---:|
| gpt-6.2-sol | 15 | F_01_inc_laplacian | 24 | -0.12847 | -0.16167 | 0.03319 | 16 |
| gpt-6.2-sol | unlimited | F_01_inc_laplacian | 24 | -0.12847 | -0.16167 | 0.03319 | 16 |
| gpt-6.2-astra | 15 | F_01_inc_laplacian | 24 | -0.25694 | 0.03750 | -0.29444 | 9 |
| gpt-6.2-astra | unlimited | F_01_inc_laplacian | 24 | -0.25694 | 0.03750 | -0.29444 | 9 |

Primary cost is 0.20 per proposal plus 0.03 per scalar read. Token cost and verification work are reported separately.
No statistical pass thresholds were supplied for Gates 2 and 3.
Per-replay CPU and wall times are in m2d_track_b_timing.json in ledger order. Mock summaries zero these fields for deterministic comparison.
