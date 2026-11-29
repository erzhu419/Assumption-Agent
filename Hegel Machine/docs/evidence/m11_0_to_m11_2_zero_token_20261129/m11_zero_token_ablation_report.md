# Hegel Machine M11.0–M11.2 Zero-Token 5-Arm, Out-of-Template & Blanket Scaling Report

- **Canonical World Seed**: `42` (`9` curriculum steps, `9` held-out probes, `noise_std_hint=None`)
- **In-Basis Blind Multi-World Suite**: `N = 12` randomized hidden worlds (`base_seed = 2026`, `12–18` steps/world, continuous saturation rates in `[0.35, 3.50]`, `noise_std_hint=None`)
- **Out-of-Template (`OOT`) Stress Suite**: `N = 4` transcendental hidden worlds (`base_seed = 3026`, damped oscillators & saturating exponential drift outside M11.2's built-in algebraic basis)
- **Metric Definitions**: OOD Mean RMSE values are explicitly **capped at `50.0`** per probe (`mean_rmse_capped_50`); Structural Complexity is measured in **heuristic symbolic MDL bits** (`node_overhead + token_ops + guard_clauses`); Limiting Cert Coverage is **per-probe domain-and-predictor-bound** `REDUCES_TO_UNDER_SCOPE` coverage.
- **Paid LLM Calls**: `0`

## 1. Canonical 9-Step Dialectical Curriculum World (5-Arm Package Comparison)

| Arm | Hist. Retention | All-Obs Explained | Contradiction Res. | Novel OOD Pass (End / At-Activation) | OOD Mean RMSE (capped at 50.0) | Transition OOD | Interventional OOD | Cross-Domain | Limiting Pass (Cert Cov.) | Active Nodes | Structural Complexity (heuristic MDL bits) | Compression Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FlatArchive` | 1.000 | 0.667 | 0.625 | 0.167 / 0.167 | 3.915 | 0.333 | 0.000 | 0.000 | 0.667 (0.00) | 5 | 49.20 | 0.1220 |
| `GrowingTree` | 1.000 | 0.556 | 0.500 | 0.000 / 0.000 | 4.537 | 0.000 | 0.000 | 0.000 | 0.667 (0.00) | 4 | 20.40 | 0.2451 |
| `FixedGraph` | 1.000 | 0.444 | 0.375 | 0.000 / 0.000 | 6.524 | 0.000 | 0.000 | 0.000 | 0.667 (0.00) | 2 | 7.20 | 0.5556 |
| `WormholeDAG` | 1.000 | 0.556 | 0.500 | 0.000 / 0.000 | 4.537 | 0.000 | 0.000 | 0.000 | 0.667 (0.00) | 4 | 20.40 | 0.2451 |
| `FullHegel` | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 | 0.004 | 1.000 | 1.000 | 1.000 | 1.000 (1.00) | 3 | 16.50 | 0.5455 |

## 2. Randomized In-Basis Blind Multi-World Suite (`N = 12` Worlds, Mean Across Worlds)

| Arm | Hist. Retention | All-Obs Explained | Contradiction Res. | Novel OOD Pass (End / At-Act) | OOD Mean RMSE (capped at 50.0) | Transition OOD | Interventional OOD | Cross-Domain | Limiting Pass (Cert Cov.) | Active Nodes | Structural Complexity (heuristic MDL bits) | Compression Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FlatArchive` | 1.000 | 0.677 | 0.495 | 0.144 / 0.144 | 4.429 | 0.111 | 0.333 | 0.000 | 0.875 (0.00) | 4.92 | 53.07 | 0.2113 |
| `GrowingTree` | 1.000 | 0.511 | 0.370 | 0.144 / 0.144 | 4.084 | 0.111 | 0.333 | 0.000 | 0.875 (0.00) | 3.83 | 21.15 | 0.3664 |
| `FixedGraph` | 1.000 | 0.428 | 0.261 | 0.078 / 0.078 | 8.826 | 0.000 | 0.333 | 0.000 | 0.792 (0.00) | 2.00 | 7.73 | 0.8502 |
| `WormholeDAG` | 1.000 | 0.511 | 0.370 | 0.144 / 0.144 | 4.084 | 0.111 | 0.333 | 0.000 | 0.875 (0.00) | 3.83 | 21.15 | 0.3664 |
| `FullHegel` | 1.000 | 1.000 | 1.000 | 1.000 / 1.000 | 0.011 | 1.000 | 1.000 | 1.000 | 1.000 (0.88) | 3.00 | 18.34 | 0.8455 |

## 3. Paired Nonparametric Statistical Tests on In-Basis Blind Suite (`FullHegel - Baseline`)

| Comparison | Metric | Mean Delta | 95% Bootstrap CI | Wins / Losses / Ties | Exact Sign-Test p | Exact Wilcoxon p |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `FullHegel vs WormholeDAG` | Novel OOD Pass Rate | +0.8556 | `[+0.7778, +0.9333]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs WormholeDAG` | OOD Mean RMSE (capped at 50.0, lower better) | -4.0723 | `[-4.8459, -3.2257]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs WormholeDAG` | Transition OOD Pass Rate | +0.8889 | `[+0.8056, +0.9722]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs WormholeDAG` | Interventional OOD Pass Rate | +0.6667 | `[+0.4167, +0.9167]` | `8W / 0L / 4T` | 0.007812 | 0.007812 |
| `FullHegel vs WormholeDAG` | Cross-Domain Transfer Pass Rate | +1.0000 | `[+1.0000, +1.0000]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs WormholeDAG` | Limiting-Case Pass Rate | +0.1250 | `[+0.0278, +0.2361]` | `4W / 0L / 8T` | 0.125000 | 0.125000 |
| `FullHegel vs WormholeDAG` | Structural Complexity (heuristic MDL bits, lower better) | -2.8083 | `[-4.6584, -1.2917]` | `11W / 1L / 0T` | 0.006348 | 0.001953 |
| `FullHegel vs WormholeDAG` | Theory Compression Ratio | +0.4791 | `[+0.3923, +0.5723]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs GrowingTree` | Novel OOD Pass Rate | +0.8556 | `[+0.7778, +0.9333]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs GrowingTree` | OOD Mean RMSE (capped at 50.0, lower better) | -4.0723 | `[-4.8459, -3.2257]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs GrowingTree` | Transition OOD Pass Rate | +0.8889 | `[+0.8056, +0.9722]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs GrowingTree` | Interventional OOD Pass Rate | +0.6667 | `[+0.4167, +0.9167]` | `8W / 0L / 4T` | 0.007812 | 0.007812 |
| `FullHegel vs GrowingTree` | Cross-Domain Transfer Pass Rate | +1.0000 | `[+1.0000, +1.0000]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs GrowingTree` | Limiting-Case Pass Rate | +0.1250 | `[+0.0278, +0.2361]` | `4W / 0L / 8T` | 0.125000 | 0.125000 |
| `FullHegel vs GrowingTree` | Structural Complexity (heuristic MDL bits, lower better) | -2.8083 | `[-4.6584, -1.2917]` | `11W / 1L / 0T` | 0.006348 | 0.001953 |
| `FullHegel vs GrowingTree` | Theory Compression Ratio | +0.4791 | `[+0.3923, +0.5723]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |

## 4. Out-of-Template (`OOT`) Transcendental Stress Suite (`N = 4` Worlds — Honest Pre-LLM Baseline)

| Arm | Hist. Retention | All-Obs Explained | Contradiction Res. | Novel OOD Pass | OOD Mean RMSE (capped at 50.0) | Limiting Pass (Cert Cov.) | Active Nodes | Structural Complexity (heuristic MDL bits) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FlatArchive` | 1.000 | 0.375 | 0.250 | 0.125 | 15.068 | 1.000 (0.00) | 2.50 | 25.40 |
| `GrowingTree` | 1.000 | 0.375 | 0.250 | 0.125 | 12.826 | 1.000 (0.00) | 2.50 | 12.10 |
| `FixedGraph` | 1.000 | 0.333 | 0.200 | 0.000 | 22.035 | 1.000 (0.00) | 2.00 | 8.80 |
| `WormholeDAG` | 1.000 | 0.375 | 0.250 | 0.125 | 12.826 | 1.000 (0.00) | 2.50 | 12.10 |
| `FullHegel` | 1.000 | 0.375 | 0.250 | 0.062 | 12.591 | 1.000 (0.25) | 2.00 | 10.90 |

## 5. Coupled Dynamic Revision Blanket vs Full Re-Verification Parity & Scaling

| Domains (`n`) | Steps | Action Parity | Max Probe / Hist Diff | Shared-Step Re-Ver / Reused | Committed Checks (Blanket / Full / Savings) | Candidate-Eval Checks (Blanket / Full / Savings) | Wall Time ms (Blanket / Full / Speedup) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 13 | 100.0% | `0.0e+00` / `0.0e+00` | 13 / 0 (`AncestorReweight`) | 32 / 91 (64.8%, 2.84x) | 56 / 121 (53.7%, 2.16x) | 180.3 / 172.3 (0.96x) |
| 3 | 20 | 100.0% | `0.0e+00` / `0.0e+00` | 13 / 7 (`AncestorReweight`) | 45 / 210 (78.6%, 4.67x) | 90 / 304 (70.4%, 3.38x) | 296.2 / 365.0 (1.23x) |
| 4 | 28 | 100.0% | `0.0e+00` / `0.0e+00` | 13 / 15 (`AncestorReweight`) | 59 / 406 (85.5%, 6.88x) | 154 / 685 (77.5%, 4.45x) | 836.5 / 990.8 (1.18x) |
| 8 | 52 | 100.0% | `0.0e+00` / `0.0e+00` | 13 / 39 (`AncestorReweight`) | 83 / 1378 (94.0%, 16.60x) | 178 / 1897 (90.6%, 10.66x) | 1036.9 / 1287.9 (1.24x) |
| 12 | 76 | 100.0% | `0.0e+00` / `0.0e+00` | 13 / 63 (`AncestorReweight`) | 107 / 2926 (96.3%, 27.35x) | 202 / 3685 (94.5%, 18.24x) | 1362.9 / 2182.1 (1.60x) |
