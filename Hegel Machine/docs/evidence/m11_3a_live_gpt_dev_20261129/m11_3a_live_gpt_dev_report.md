# Hegel Machine M11.3A Isolated GPT `TheoryPatch` Dev Report (`mode=live`)

- **Evidence Regime**: `Regime I: Controlled Development Evidence` (`excluded_from_confirmation = True`)
- **Execution Mode**: `live` (`model = gpt-6.2-sol`, `reasoning_effort = high`, `max_workers = 4`, `bwrap_kernel_isolated_calls = 93`)
- **Cost Policy**: `hegel_cost_policy_v2_m961_call_uuid_conserved` (`conserved = True`)
- **Arms**: `Live_FullHegel, Live_WormholeDAG, Live_IndependentSymbolic, ZeroToken_FullHegel`

## 1. `D1–D6` Development Suite Aggregate (4 Controlled Arms)

| Arm | Hist. Ret. | Contra. Res. | Retro. Res. | Novel OOD Pass (End / At-Act) | OOD Mean RMSE | Limiting Pass (Cert Cov.) | Active Nodes (`*`) | AST MDL Bits | LLM Calls | Total Tokens | Scope-1 `v2` Proxy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Live_FullHegel` | 1.000 | 0.952 | 0.167 | 1.000 / 1.000 | 0.007 | 1.000 (0.17) | 1.83 (0.33) | 67.92 | 34 | 616559 | 529495 |
| `Live_WormholeDAG` | 1.000 | 0.897 | 0.000 | 0.611 / 0.611 | 5.141 | 1.000 (0.00) | 3.83 (0.00) | 97.54 | 29 | 532947 | 488145 |
| `Live_IndependentSymbolic` | 1.000 | 0.952 | 0.000 | 0.611 / 0.611 | 2.006 | 1.000 (0.00) | 4.17 (0.00) | 101.38 | 30 | 557664 | 455381 |
| `ZeroToken_FullHegel` | 1.000 | 0.433 | 0.000 | 0.139 / 0.139 | 35.980 | 1.000 (0.08) | 1.83 (0.00) | 20.12 | 0 | 0 | 0 |

## 2. Per-World `D1–D6` Diagnostic Matrix

| World | Arm | Hist. Ret. | Contra. Res. | Retro. Res. | Novel OOD Pass | OOD RMSE | Active Nodes (`*`) | AST MDL Bits | Chosen Actions | Calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `D1_oot_damped_oscillator` | `Live_FullHegel` | 1.000 | 1.000 | 0.000 | 1.000 | 0.004 | 2 (0) | 58.83 | `{'LocalRefit': 2, 'Reuse': 1, 'Generalize': 1, 'Reground': 1}` | 4 |
| `D1_oot_damped_oscillator` | `Live_WormholeDAG` | 1.000 | 1.000 | 0.000 | 1.000 | 0.004 | 4 (0) | 93.38 | `{'LocalRefit': 2, 'Reuse': 1, 'Specialize': 2}` | 4 |
| `D1_oot_damped_oscillator` | `Live_IndependentSymbolic` | 1.000 | 1.000 | 0.000 | 1.000 | 0.004 | 4 (0) | 85.12 | `{'LocalRefit': 2, 'NoChange': 1, 'Specialize': 2}` | 4 |
| `D1_oot_damped_oscillator` | `ZeroToken_FullHegel` | 1.000 | 0.750 | 0.000 | 0.500 | 16.518 | 2 (0) | 20.35 | `{'LocalRefit': 2, 'Reuse': 1, 'NoChange': 1, 'Reground': 1}` | 0 |
| `D2_sparse_underdetermined_transfer` | `Live_FullHegel` | 1.000 | 1.000 | 0.000 | 1.000 | 0.002 | 2 (0) | 109.22 | `{'LocalRefit': 1, 'Generalize': 1, 'AcquireObservation': 1}` | 4 |
| `D2_sparse_underdetermined_transfer` | `Live_WormholeDAG` | 1.000 | 0.667 | 0.000 | 0.500 | 25.001 | 2 (0) | 71.75 | `{'LocalRefit': 1, 'Specialize': 1, 'NoChange': 1}` | 3 |
| `D2_sparse_underdetermined_transfer` | `Live_IndependentSymbolic` | 1.000 | 1.000 | 0.000 | 0.500 | 1.886 | 3 (0) | 92.88 | `{'LocalRefit': 1, 'Specialize': 2}` | 3 |
| `D2_sparse_underdetermined_transfer` | `ZeroToken_FullHegel` | 1.000 | 0.333 | 0.000 | 0.000 | 43.173 | 1 (0) | 11.88 | `{'LocalRefit': 1, 'NoChange': 2}` | 0 |
| `D3_multidomain_transfer_chain` | `Live_FullHegel` | 1.000 | 1.000 | 0.000 | 1.000 | 0.002 | 1 (1) | 36.20 | `{'LocalRefit': 1, 'Generalize': 1, 'Unify': 2}` | 4 |
| `D3_multidomain_transfer_chain` | `Live_WormholeDAG` | 1.000 | 1.000 | 0.000 | 0.667 | 4.881 | 4 (0) | 97.38 | `{'LocalRefit': 2, 'Specialize': 1, 'Unify': 1}` | 4 |
| `D3_multidomain_transfer_chain` | `Live_IndependentSymbolic` | 1.000 | 1.000 | 0.000 | 0.667 | 4.888 | 4 (0) | 98.25 | `{'LocalRefit': 2, 'Specialize': 2}` | 4 |
| `D3_multidomain_transfer_chain` | `ZeroToken_FullHegel` | 1.000 | 0.500 | 0.000 | 0.000 | 38.213 | 2 (0) | 30.38 | `{'LocalRefit': 2, 'NoChange': 2}` | 0 |
| `D4_shared_premise_refutation_4th_inst` | `Live_FullHegel` | 1.000 | 1.000 | 0.000 | 1.000 | 0.026 | 1 (1) | 37.58 | `{'LocalRefit': 1, 'Generalize': 1, 'Unify': 3, 'AncestorReweight': 1}` | 6 |
| `D4_shared_premise_refutation_4th_inst` | `Live_WormholeDAG` | 1.000 | 1.000 | 0.000 | 0.000 | 0.500 | 5 (0) | 140.62 | `{'LocalRefit': 2, 'Specialize': 1, 'Unify': 3}` | 6 |
| `D4_shared_premise_refutation_4th_inst` | `Live_IndependentSymbolic` | 1.000 | 1.000 | 0.000 | 0.000 | 0.503 | 5 (0) | 142.75 | `{'LocalRefit': 2, 'Specialize': 4}` | 6 |
| `D4_shared_premise_refutation_4th_inst` | `ZeroToken_FullHegel` | 1.000 | 0.333 | 0.000 | 0.000 | 50.000 | 2 (0) | 19.38 | `{'LocalRefit': 2, 'NoChange': 4}` | 0 |
| `D5_delayed_retroactive_resolution` | `Live_FullHegel` | 1.000 | 1.000 | 1.000 | 1.000 | 0.002 | 2 (0) | 108.97 | `{'LocalRefit': 1, 'NoChange': 1, 'Generalize': 1, 'Unify': 1}` | 5 |
| `D5_delayed_retroactive_resolution` | `Live_WormholeDAG` | 1.000 | 1.000 | 0.000 | 0.500 | 0.452 | 3 (0) | 104.75 | `{'LocalRefit': 1, 'Specialize': 2, 'Reuse': 1}` | 3 |
| `D5_delayed_retroactive_resolution` | `Live_IndependentSymbolic` | 1.000 | 1.000 | 0.000 | 0.500 | 4.751 | 4 (0) | 111.62 | `{'LocalRefit': 1, 'Specialize': 3}` | 4 |
| `D5_delayed_retroactive_resolution` | `ZeroToken_FullHegel` | 1.000 | 0.250 | 0.000 | 0.000 | 42.982 | 1 (0) | 12.00 | `{'LocalRefit': 1, 'NoChange': 3}` | 0 |
| `D6_negative_control_noise_and_false_commonality` | `Live_FullHegel` | 1.000 | 0.714 | 0.000 | 1.000 | 0.006 | 3 (0) | 56.70 | `{'LocalRefit': 3, 'NoChange': 2, 'Generalize': 2}` | 5 |
| `D6_negative_control_noise_and_false_commonality` | `Live_WormholeDAG` | 1.000 | 0.714 | 0.000 | 1.000 | 0.006 | 5 (0) | 77.38 | `{'LocalRefit': 3, 'NoChange': 2, 'Specialize': 2}` | 5 |
| `D6_negative_control_noise_and_false_commonality` | `Live_IndependentSymbolic` | 1.000 | 0.714 | 0.000 | 1.000 | 0.006 | 5 (0) | 77.62 | `{'LocalRefit': 3, 'NoChange': 2, 'Specialize': 2}` | 5 |
| `D6_negative_control_noise_and_false_commonality` | `ZeroToken_FullHegel` | 1.000 | 0.429 | 0.000 | 0.333 | 24.994 | 3 (0) | 26.75 | `{'LocalRefit': 3, 'NoChange': 4}` | 0 |

## 3. `D2` Sparse `n_train=4` Causal Donor-Deletion & Donor-Corruption Controls

| Arm | Full `D2` Pass (RMSE) | Donor-Deleted Pass (RMSE) | Donor-Corrupted Pass (RMSE, `Unify` Count) |
| --- | ---: | ---: | ---: |
| `Live_FullHegel` | 1.000 (0.002) | 0.000 (2.517) | 0.000 (50.000, `Unify=0`) |
| `Live_WormholeDAG` | 0.500 (25.001) | 0.000 (0.901) | 0.000 (0.901, `Unify=0`) |
| `Live_IndependentSymbolic` | 0.500 (1.886) | 0.000 (3.770) | 0.000 (3.770, `Unify=0`) |
| `ZeroToken_FullHegel` | 0.000 (43.173) | 0.000 (50.000) | 0.000 (50.000, `Unify=0`) |

## 4. `D4` Unseen 4th Dependent Instance (`d4_inst_4`) Propagation (`Delta_propagation`)

| Arm | Step 3 Pre-Counterexample RMSE | Step 5 Action on `d4_inst_3` | Step 5 Post-Counterexample RMSE | `Delta_propagation` | Passed (`<= 0.125`) |
| --- | ---: | --- | ---: | ---: | :---: |
| `Live_FullHegel` | 0.5078 | `AncestorReweight` | 0.0251 | `+0.4828` | `PASS` |
| `Live_WormholeDAG` | 0.5107 | `LocalRefit` | 0.5107 | `+0.0000` | `FAIL` |
| `Live_IndependentSymbolic` | 0.5171 | `LocalRefit` | 0.5171 | `+0.0000` | `FAIL` |
| `ZeroToken_FullHegel` | 50.0000 | `LocalRefit` | 50.0000 | `+0.0000` | `FAIL` |
