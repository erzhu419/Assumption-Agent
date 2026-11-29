# Hegel Machine M11.2.1–M11.2.2 Integrity, 6-Arm Ablation, S1–S5 Attribution & Blanket Receipt Report

- **Evidence Regime**: `Regime I: Controlled Development Evidence` (`0` paid LLM calls)
- **6 Ablation Arms**: `FlatArchive, GrowingTree, FixedGraph, WormholeDAG, FullHegel, EqualExprLocal`
- **Canonical World**: `seed = 42` (`9` steps, `9` probes, exact truncated-normal SCM posterior `N04`, fail-closed activation snapshots `N05`)
- **In-Basis Blind Suite**: `N = 12` worlds (`base_seed = 2026`, `noise_std_hint=None`, continuous saturation rates in `[0.35, 3.50]`)
- **Topological Attribution Suite (`S1–S5`)**: `base_seed = 4026` (`S3` `n_train=5` 5D sparse conservation + donor deletion/corruption controls; `S4` delayed retroactive recovery + 4th-instance shared-ancestor propagation from Instance 3 counterexample; `S5` false-commonality negative control)
- **Out-of-Template (`OOT`) Stress Suite**: `N = 4` transcendental worlds (`base_seed = 3026`)

## 1. Canonical 9-Step Dialectical Curriculum World (6-Arm Comparison)

| Arm | Hist. Retention | Contradiction Res. | Novel OOD Pass (End / At-Act) | OOD Mean RMSE (cap 50) | Transition OOD | Interventional OOD | Cross-Domain | Limiting Pass (Live Cert Cov.) | Active Nodes | AST MDL Bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FlatArchive` | 1.000 | 0.625 | 0.167 / 0.167 | 10.848 | 0.333 | 0.000 | 0.000 | 0.667 (0.00) | 6 | 150.25 |
| `GrowingTree` | 1.000 | 0.500 | 0.000 / 0.000 | 11.489 | 0.000 | 0.000 | 0.000 | 0.667 (0.00) | 4 | 50.00 |
| `FixedGraph` | 1.000 | 0.375 | 0.000 / 0.000 | 13.476 | 0.000 | 0.000 | 0.000 | 0.667 (0.00) | 2 | 14.88 |
| `WormholeDAG` | 1.000 | 0.500 | 0.000 / 0.000 | 11.489 | 0.000 | 0.000 | 0.000 | 0.667 (0.00) | 4 | 50.00 |
| `FullHegel` | 1.000 | 1.000 | 1.000 / 1.000 | 0.004 | 1.000 | 1.000 | 1.000 | 1.000 (0.33) | 3 | 40.70 |
| `EqualExprLocal` | 1.000 | 0.833 | 0.667 / 0.667 | 1.208 | 1.000 | 0.000 | 1.000 | 1.000 (0.00) | 4 | 52.75 |

## 2. Topological Mechanism, Retroactive Recovery & Negative Control Suite (`S1–S5`)

| World | Arm | Hist. Ret. | Contra. Res. | Retroactive Res. | Novel OOD Pass | OOD Mean RMSE | Limiting Pass (Cert Cov.) | Active Nodes (Shared `*`) | AST MDL Bits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1_param_drift` | `FlatArchive` | 1.000 | 1.000 | 0.000 | 1.000 | 0.010 | 1.000 (0.00) | 5 (0) | 168.75 |
| `S1_param_drift` | `GrowingTree` | 1.000 | 1.000 | 0.000 | 1.000 | 0.001 | 1.000 (0.00) | 1 (0) | 17.75 |
| `S1_param_drift` | `FixedGraph` | 1.000 | 1.000 | 0.000 | 1.000 | 0.001 | 1.000 (0.00) | 1 (0) | 17.75 |
| `S1_param_drift` | `WormholeDAG` | 1.000 | 1.000 | 0.000 | 1.000 | 0.001 | 1.000 (0.00) | 1 (0) | 17.75 |
| `S1_param_drift` | `FullHegel` | 1.000 | 1.000 | 0.000 | 1.000 | 0.001 | 1.000 (0.00) | 1 (0) | 17.75 |
| `S1_param_drift` | `EqualExprLocal` | 1.000 | 1.000 | 0.000 | 1.000 | 0.001 | 1.000 (0.00) | 1 (0) | 17.75 |
| `S2_disjoint_regimes` | `FlatArchive` | 1.000 | 1.000 | 0.000 | 1.000 | 0.010 | 1.000 (0.00) | 5 (0) | 140.75 |
| `S2_disjoint_regimes` | `GrowingTree` | 1.000 | 1.000 | 0.000 | 1.000 | 0.031 | 1.000 (0.00) | 2 (0) | 29.62 |
| `S2_disjoint_regimes` | `FixedGraph` | 1.000 | 0.333 | 0.000 | 0.500 | 10.912 | 1.000 (0.00) | 1 (0) | 12.12 |
| `S2_disjoint_regimes` | `WormholeDAG` | 1.000 | 1.000 | 0.000 | 1.000 | 0.031 | 1.000 (0.00) | 2 (0) | 29.62 |
| `S2_disjoint_regimes` | `FullHegel` | 1.000 | 1.000 | 0.000 | 1.000 | 0.031 | 1.000 (0.00) | 2 (0) | 29.62 |
| `S2_disjoint_regimes` | `EqualExprLocal` | 1.000 | 1.000 | 0.000 | 1.000 | 0.031 | 1.000 (0.00) | 2 (0) | 29.62 |
| `S3_sparse_cross_domain_transfer` | `FlatArchive` | 1.000 | 0.667 | 0.000 | 0.000 | 50.000 | 1.000 (0.00) | 3 (0) | 160.25 |
| `S3_sparse_cross_domain_transfer` | `GrowingTree` | 1.000 | 0.500 | 0.000 | 0.000 | 50.000 | 1.000 (0.00) | 1 (0) | 13.12 |
| `S3_sparse_cross_domain_transfer` | `FixedGraph` | 1.000 | 0.500 | 0.000 | 0.000 | 50.000 | 1.000 (0.00) | 1 (0) | 13.12 |
| `S3_sparse_cross_domain_transfer` | `WormholeDAG` | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 (0.00) | 2 (0) | 29.75 |
| `S3_sparse_cross_domain_transfer` | `FullHegel` | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 (0.00) | 2 (0) | 29.75 |
| `S3_sparse_cross_domain_transfer` | `EqualExprLocal` | 1.000 | 1.000 | 0.000 | 0.000 | 32.203 | 1.000 (0.00) | 2 (0) | 34.62 |
| `S4_upward_unification_and_retroactive` | `FlatArchive` | 1.000 | 0.600 | 0.000 | 0.000 | 25.744 | 1.000 (0.00) | 6 (0) | 153.88 |
| `S4_upward_unification_and_retroactive` | `GrowingTree` | 1.000 | 0.500 | 0.000 | 0.000 | 26.385 | 1.000 (0.00) | 5 (0) | 65.88 |
| `S4_upward_unification_and_retroactive` | `FixedGraph` | 1.000 | 0.300 | 0.000 | 0.000 | 27.186 | 1.000 (0.00) | 3 (0) | 26.75 |
| `S4_upward_unification_and_retroactive` | `WormholeDAG` | 1.000 | 0.500 | 0.000 | 0.000 | 26.385 | 1.000 (0.00) | 5 (0) | 65.88 |
| `S4_upward_unification_and_retroactive` | `FullHegel` | 1.000 | 1.000 | 1.000 | 1.000 | 0.061 | 1.000 (0.50) | 2 (1) | 30.30 |
| `S4_upward_unification_and_retroactive` | `EqualExprLocal` | 1.000 | 0.778 | 0.000 | 0.000 | 1.549 | 1.000 (0.00) | 6 (0) | 88.88 |
| `S5_negative_control_false_commonality` | `FlatArchive` | 1.000 | 0.778 | 0.000 | 0.000 | 4.396 | 1.000 (0.00) | 7 (0) | 197.62 |
| `S5_negative_control_false_commonality` | `GrowingTree` | 1.000 | 0.667 | 0.000 | 0.000 | 2.050 | 1.000 (0.00) | 6 (0) | 90.25 |
| `S5_negative_control_false_commonality` | `FixedGraph` | 1.000 | 0.333 | 0.000 | 0.000 | 9.328 | 1.000 (0.00) | 3 (0) | 26.88 |
| `S5_negative_control_false_commonality` | `WormholeDAG` | 1.000 | 0.667 | 0.000 | 0.000 | 2.050 | 1.000 (0.00) | 6 (0) | 90.25 |
| `S5_negative_control_false_commonality` | `FullHegel` | 1.000 | 1.000 | 0.000 | 1.000 | 0.009 | 1.000 (1.00) | 3 (0) | 52.30 |
| `S5_negative_control_false_commonality` | `EqualExprLocal` | 1.000 | 1.000 | 0.000 | 1.000 | 0.003 | 1.000 (0.00) | 7 (0) | 108.38 |

### 2b. `S3` Causal Donor-Deletion & Donor-Corruption Controls

| Arm | Full `S3` Transfer Pass (RMSE) | Donor-Deleted Pass (RMSE) | Donor-Corrupted Pass (RMSE, `Unify` Count) |
| --- | ---: | ---: | ---: |
| `FlatArchive` | 0.000 (50.000) | 0.000 (50.000) | 0.000 (50.000, `Unify=0`) |
| `GrowingTree` | 0.000 (50.000) | 0.000 (50.000) | 0.000 (50.000, `Unify=0`) |
| `FixedGraph` | 0.000 (50.000) | 0.000 (50.000) | 0.000 (50.000, `Unify=0`) |
| `WormholeDAG` | 1.000 (0.000) | 0.000 (50.000) | 0.000 (50.000, `Unify=0`) |
| `FullHegel` | 1.000 (0.000) | 0.000 (32.203) | 0.000 (32.203, `Unify=0`) |
| `EqualExprLocal` | 0.000 (32.203) | 0.000 (32.203) | 0.000 (32.203, `Unify=0`) |

### 2c. `S4` 4th Dependent Instance (`s4_inst_4`) Propagation from Instance 3 Counterexample (Step 7)

| Arm | Step 5 Pre-Counterexample RMSE | Step 7 Action on `s4_inst_3` | Step 7 Post-Counterexample RMSE on Unseen `s4_inst_4` | Passed (`<= 0.160`) |
| --- | ---: | --- | ---: | :---: |
| `FlatArchive` | 50.0000 | `LocalRefit` | 50.0000 | `FAIL` |
| `GrowingTree` | 50.0000 | `LocalRefit` | 50.0000 | `FAIL` |
| `FixedGraph` | 50.0000 | `LocalRefit` | 50.0000 | `FAIL` |
| `WormholeDAG` | 50.0000 | `LocalRefit` | 50.0000 | `FAIL` |
| `FullHegel` | 1.0765 | `AncestorReweight` | 0.0368 | `PASS` |
| `EqualExprLocal` | 1.1646 | `LocalRefit` | 1.1646 | `FAIL` |

## 3. Randomized In-Basis Blind Multi-World Suite (`N = 12` Worlds — Regime I)

| Arm | Hist. Retention | Contradiction Res. | Novel OOD Pass (End / At-Act) | OOD Mean RMSE (cap 50) | Transition OOD | Interventional OOD | Cross-Domain | Limiting Pass (Cert Cov.) | Active Nodes (Shared `*`) | AST MDL Bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FlatArchive` | 1.000 | 0.600 | 0.189 / 0.189 | 15.412 | 0.111 | 0.500 | 0.000 | 0.875 (0.00) | 7.75 (0.00) | 216.01 |
| `GrowingTree` | 1.000 | 0.370 | 0.144 / 0.144 | 15.129 | 0.111 | 0.333 | 0.000 | 0.875 (0.00) | 3.67 (0.00) | 48.99 |
| `FixedGraph` | 1.000 | 0.261 | 0.078 / 0.078 | 19.853 | 0.000 | 0.333 | 0.000 | 0.792 (0.00) | 2.00 (0.00) | 16.49 |
| `WormholeDAG` | 1.000 | 0.370 | 0.144 / 0.144 | 15.129 | 0.111 | 0.333 | 0.000 | 0.875 (0.00) | 3.67 (0.00) | 48.99 |
| `FullHegel` | 1.000 | 1.000 | 1.000 / 1.000 | 0.009 | 1.000 | 1.000 | 1.000 | 1.000 (0.39) | 3.00 (0.00) | 48.00 |
| `EqualExprLocal` | 1.000 | 0.723 | 0.811 / 0.811 | 0.539 | 1.000 | 0.333 | 1.000 | 1.000 (0.00) | 4.83 (0.00) | 79.59 |

## 4. Paired Nonparametric Statistical Tests on In-Basis Blind Suite (`FullHegel - Baseline`)

| Comparison | Metric | Mean Delta | 95% Bootstrap CI | Wins / Losses / Ties | Exact Sign-Test p | Exact Wilcoxon p |
| --- | --- | ---: | --- | --- | ---: | ---: |
| `FullHegel vs EqualExprLocal` | Novel OOD Pass Rate | +0.1889 | `[+0.1056, +0.2667]` | `8W / 0L / 4T` | 0.007812 | 0.007812 |
| `FullHegel vs EqualExprLocal` | OOD Mean RMSE (capped at 50, lower better) | -0.5297 | `[-0.7794, -0.2776]` | `8W / 1L / 3T` | 0.039062 | 0.007812 |
| `FullHegel vs EqualExprLocal` | Interventional OOD Pass Rate | +0.6667 | `[+0.4167, +0.9167]` | `8W / 0L / 4T` | 0.007812 | 0.007812 |
| `FullHegel vs EqualExprLocal` | Cross-Domain Transfer Pass Rate | +0.0000 | `[+0.0000, +0.0000]` | `0W / 0L / 12T` | 1.000000 | 1.000000 |
| `FullHegel vs EqualExprLocal` | Limiting-Case Live Cert Coverage | +0.3889 | `[+0.1944, +0.5833]` | `8W / 0L / 4T` | 0.007812 | 0.007812 |
| `FullHegel vs EqualExprLocal` | AST MDL Bits (lower better) | -31.5958 | `[-42.9273, -20.9844]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs WormholeDAG` | Novel OOD Pass Rate | +0.8556 | `[+0.7778, +0.9333]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs WormholeDAG` | OOD Mean RMSE (capped at 50, lower better) | -15.1197 | `[-17.0338, -13.1797]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs WormholeDAG` | Interventional OOD Pass Rate | +0.6667 | `[+0.4167, +0.9167]` | `8W / 0L / 4T` | 0.007812 | 0.007812 |
| `FullHegel vs WormholeDAG` | Cross-Domain Transfer Pass Rate | +1.0000 | `[+1.0000, +1.0000]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs WormholeDAG` | Limiting-Case Live Cert Coverage | +0.3889 | `[+0.1944, +0.5833]` | `8W / 0L / 4T` | 0.007812 | 0.007812 |
| `FullHegel vs WormholeDAG` | AST MDL Bits (lower better) | -0.9917 | `[-8.4730, +6.2251]` | `5W / 7L / 0T` | 0.774414 | 1.000000 |
| `FullHegel vs GrowingTree` | Novel OOD Pass Rate | +0.8556 | `[+0.7778, +0.9333]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs GrowingTree` | OOD Mean RMSE (capped at 50, lower better) | -15.1197 | `[-17.0338, -13.1797]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs GrowingTree` | Interventional OOD Pass Rate | +0.6667 | `[+0.4167, +0.9167]` | `8W / 0L / 4T` | 0.007812 | 0.007812 |
| `FullHegel vs GrowingTree` | Cross-Domain Transfer Pass Rate | +1.0000 | `[+1.0000, +1.0000]` | `12W / 0L / 0T` | 0.000488 | 0.000488 |
| `FullHegel vs GrowingTree` | Limiting-Case Live Cert Coverage | +0.3889 | `[+0.1944, +0.5833]` | `8W / 0L / 4T` | 0.007812 | 0.007812 |
| `FullHegel vs GrowingTree` | AST MDL Bits (lower better) | -0.9917 | `[-8.4730, +6.2251]` | `5W / 7L / 0T` | 0.774414 | 1.000000 |

## 5. Out-of-Template (`OOT`) Transcendental Stress Suite (`N = 4` Worlds — Pre-LLM Baseline)

| Arm | Hist. Retention | All-Obs Explained | Contradiction Res. | Novel OOD Pass | OOD Mean RMSE (cap 50) | Limiting Pass | Active Nodes | AST MDL Bits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FlatArchive` | 1.000 | 0.375 | 0.278 | 0.125 | 28.058 | 1.000 | 4.50 | 115.84 |
| `GrowingTree` | 1.000 | 0.375 | 0.250 | 0.125 | 25.836 | 1.000 | 2.50 | 28.22 |
| `FixedGraph` | 1.000 | 0.333 | 0.200 | 0.000 | 35.045 | 1.000 | 2.00 | 19.53 |
| `WormholeDAG` | 1.000 | 0.375 | 0.250 | 0.125 | 25.836 | 1.000 | 2.50 | 28.22 |
| `FullHegel` | 1.000 | 0.375 | 0.250 | 0.062 | 25.601 | 1.000 | 2.00 | 26.21 |
| `EqualExprLocal` | 1.000 | 0.500 | 0.350 | 0.250 | 25.105 | 1.000 | 3.00 | 42.72 |

## 6. Coupled Dynamic Revision Blanket vs Full Re-Verification (`VerificationReceiptStore` & Per-Candidate Parity)

| Domains (`n`) | Steps | Per-Candidate Parity | Action Parity | Max Probe / Hist Diff | Receipt `explain_obligation` (Blanket / Full / `cert_reuse` / Savings) | Wall Time ms (Blanket / Full / Speedup) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 13 | `28/28` (100.0%) | 100.0% | `0.0e+00` / `0.0e+00` | 116 / 217 (`reuse=101`, 46.5%, 1.87x) | 637.9 / 678.3 (1.06x) |
| 3 | 20 | `38/38` (100.0%) | 100.0% | `0.0e+00` / `0.0e+00` | 183 / 454 (`reuse=271`, 59.7%, 2.48x) | 805.7 / 932.6 (1.16x) |
| 4 | 28 | `52/52` (100.0%) | 100.0% | `0.0e+00` / `0.0e+00` | 301 / 860 (`reuse=559`, 65.0%, 2.86x) | 1457.4 / 1629.6 (1.12x) |
| 8 | 52 | `74/74` (100.0%) | 100.0% | `0.0e+00` / `0.0e+00` | 329 / 2022 (`reuse=1693`, 83.7%, 6.15x) | 1496.3 / 1964.3 (1.31x) |
| 12 | 76 | `102/102` (100.0%) | 100.0% | `0.0e+00` / `0.0e+00` | 429 / 3988 (`reuse=3559`, 89.2%, 9.30x) | 2264.2 / 3391.6 (1.50x) |
