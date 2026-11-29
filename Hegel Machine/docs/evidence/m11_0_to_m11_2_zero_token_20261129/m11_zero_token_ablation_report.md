# Hegel Machine M11.0–M11.2 Zero-Token 5-Arm Ablation & Blanket Scaling Report

- **Canonical World Seed**: `42` (`9` curriculum steps, `9` held-out probes)
- **Blind Multi-World Suite**: `N = 12` randomized hidden worlds (`base_seed = 2026`, `12–18` steps/world, zero leakage)
- **Paid LLM Calls**: `0` (100% deterministic symbolic/algebraic/causal engine verification)

## 1. Canonical 9-Step Dialectical Curriculum World (5-Arm Comparison)

| Arm | Hist. Retention | All-Obs Explained | Contradiction Res. | Novel OOD Pass | Transition OOD | Interventional OOD | Cross-Domain | Limiting-Case Pass | Active Nodes | MDL Bits | Compression Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FlatArchive` | 1.000 | 1.000 | 1.000 | 0.500 (RMSE 0.923) | 1.000 | 0.000 | 0.000 | 1.000 | 8 | 86.60 | 0.1039 |
| `GrowingTree` | 1.000 | 0.667 | 0.625 | 0.000 (RMSE 3.472) | 0.000 | 0.000 | 0.000 | 0.667 | 5 | 25.60 | 0.2344 |
| `FixedGraph` | 1.000 | 0.556 | 0.500 | 0.000 (RMSE 5.459) | 0.000 | 0.000 | 0.000 | 0.667 | 3 | 12.40 | 0.4032 |
| `WormholeDAG` | 1.000 | 0.667 | 0.625 | 0.000 (RMSE 3.472) | 0.000 | 0.000 | 0.000 | 0.667 | 5 | 25.60 | 0.2344 |
| `FullHegel` | 1.000 | 1.000 | 1.000 | 1.000 (RMSE 0.005) | 1.000 | 1.000 | 1.000 | 1.000 | 3 | 16.50 | 0.5455 |

## 2. Randomized Blind Multi-World Suite (`N = 12` Worlds, Mean Across Worlds)

| Arm | Hist. Retention | All-Obs Explained | Contradiction Res. | Novel OOD Pass | Transition OOD | Interventional OOD | Cross-Domain | Limiting Pass | Active Nodes | MDL Bits | Compression Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FlatArchive` | 1.000 | 0.830 | 0.737 | 0.244 (RMSE 2.235) | 0.278 | 0.333 | 0.000 | 0.958 | 6.58 | 73.97 | 0.1766 |
| `GrowingTree` | 1.000 | 0.583 | 0.463 | 0.144 (RMSE 3.110) | 0.111 | 0.333 | 0.000 | 0.875 | 4.83 | 27.38 | 0.3233 |
| `FixedGraph` | 1.000 | 0.484 | 0.336 | 0.078 (RMSE 7.953) | 0.000 | 0.333 | 0.000 | 0.792 | 2.92 | 13.30 | 0.5663 |
| `WormholeDAG` | 1.000 | 0.486 | 0.402 | 0.067 (RMSE 3.337) | 0.111 | 0.000 | 0.000 | 0.875 | 4.92 | 27.80 | 0.2655 |
| `FullHegel` | 1.000 | 1.000 | 1.000 | 1.000 (RMSE 0.017) | 1.000 | 1.000 | 1.000 | 1.000 | 3.00 | 18.05 | 0.8600 |

## 3. Paired Statistical Tests on Blind Suite (`FullHegel - Baseline`)

| Comparison | Metric | Mean Delta | 95% Bootstrap CI | Wins / Losses / Ties | Exact Sign-Test p | Exact Wilcoxon p |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `FullHegel vs WormholeDAG` | Novel OOD Pass Rate | +0.9333 | `[+0.8833, +0.9833]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs WormholeDAG` | Novel OOD Mean RMSE (lower better) | -3.3201 | `[-3.6804, -2.9556]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs WormholeDAG` | Transition OOD Pass Rate | +0.8889 | `[+0.8056, +0.9722]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs WormholeDAG` | Interventional OOD Pass Rate | +1.0000 | `[+1.0000, +1.0000]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs WormholeDAG` | Cross-Domain Transfer Pass Rate | +1.0000 | `[+1.0000, +1.0000]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs WormholeDAG` | Limiting-Case Pass Rate | +0.1250 | `[+0.0278, +0.2361]` | `4W / 0L / 8T` | 0.125000 | 0.125000 |
| `FullHegel vs WormholeDAG` | Final MDL Bits (lower better) | -9.7500 | `[-11.9292, -8.0542]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs WormholeDAG` | Theory Compression Ratio | +0.5946 | `[+0.5193, +0.6690]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs GrowingTree` | Novel OOD Pass Rate | +0.8556 | `[+0.7778, +0.9333]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs GrowingTree` | Novel OOD Mean RMSE (lower better) | -3.0931 | `[-3.3790, -2.8156]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs GrowingTree` | Transition OOD Pass Rate | +0.8889 | `[+0.8056, +0.9722]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs GrowingTree` | Interventional OOD Pass Rate | +0.6667 | `[+0.4167, +0.9167]` | `8W / 0L / 4T` | 0.007812 | 0.007812 |
| `FullHegel vs GrowingTree` | Cross-Domain Transfer Pass Rate | +1.0000 | `[+1.0000, +1.0000]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs GrowingTree` | Limiting-Case Pass Rate | +0.1250 | `[+0.0278, +0.2361]` | `4W / 0L / 8T` | 0.125000 | 0.125000 |
| `FullHegel vs GrowingTree` | Final MDL Bits (lower better) | -9.3333 | `[-11.4792, -7.8167]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs GrowingTree` | Theory Compression Ratio | +0.5367 | `[+0.4490, +0.6264]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |

## 4. Dynamic Revision Blanket vs Full Re-Verification Parity & Scaling

| Domains (`n`) | Total Steps | Action Parity | Retention Parity | Max Probe Diff | Blanket Re-Verified | Full Re-Verified | Cert Reuses | Savings (%) | Speedup Ratio |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 15 | 100.0% | `True` | 0.00e+00 | 25 | 120 | 95 | 79.17% | 4.80x |
| 4 | 28 | 100.0% | `True` | 0.00e+00 | 41 | 406 | 365 | 89.90% | 9.90x |
| 8 | 52 | 100.0% | `True` | 0.00e+00 | 65 | 1378 | 1313 | 95.28% | 21.20x |
| 12 | 76 | 100.0% | `True` | 0.00e+00 | 95 | 2926 | 2831 | 96.75% | 30.80x |
