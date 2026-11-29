# Hegel Machine M11 & M12 — Frozen Confirmation Pre-Registration Protocol (`v1`)

- **Generated UTC**: `2026-11-29T19:00:20.590820+00:00`
- **Git Branch / HEAD**: `exp/m11-global-dialectical-theory` @ `3489e85fae606b0e24ebe2768db854a252812e7e`
- **Worktree Freeze Status**: **`FROZEN_CLEAN_COMMIT`** (`git_is_clean = True`)
- **Codebase Bundle SHA-256**: `30df17b8d3ed84485ac9e625c67cec5b060d3c1faaf7d4b117408c56fb420294`

## 1. Track-by-Track Pre-Registered Confirmation Specifications

### Track A — `M11.3B` Open-World Symbolic Live Confirmation
- **Sample Size & Strata**: `N = 32` (`{'F1_oscillatory_damping_and_phase': 8, 'F2_coupled_multidomain_shared_ancestor': 8, 'F3_confounded_to_interventional_reground': 8, 'F4_composite_non_polynomial_transfer': 8}`), `base_seed = 20261211`
- **Active Query Parity**: `B_query = 0` across ALL arms
- **Primary Comparator**: `Live_Strong_WormholeDAG` (alongside `['Live_FullHegel', 'Live_Strong_WormholeDAG', 'Live_IndependentSymbolic', 'ZeroToken_FullHegel']`)
- **Call & Budget Discipline**: `max_logical_calls_per_world = 12`, `scope1_v2_pre_dispatch_soft_gate = 200,000` (`Pre-dispatch soft gate blocks new calls once cumulative Scope-1 v2 >= 200,000; codex exec CLI does not expose a mid-generation hard token cutoff, so final overshoot is logged.`)
- **Primary Endpoint**: `Delta_11_3 = paired normalized held-out prediction loss reduction (Live_Strong_WormholeDAG minus Live_FullHegel)`

### Track B — `M11.4B` Bidirectional Theory–Program Live Confirmation
- **Sample Size & Design**: `N = 32` (`{'coupled_rank1_scope_extension': 4, 'coupled_rank1_in_scope_refutation': 4, 'full_linear_scope_extension': 4, 'full_linear_in_scope_refutation': 4, 'nonlinear_warp_scope_extension': 4, 'nonlinear_warp_in_scope_refutation': 4, 'negative_control_implementation_bug': 3, 'negative_control_role_binding_error': 2, 'negative_control_false_commonality': 2, 'negative_control_no_error': 1}`), `base_seed = 20261201`
- **Primary Comparator**: `Live_Ordinary_Shared_IR_Selector` (alongside `['Live_FullHegel_Bidirectional', 'Live_Ordinary_Shared_IR_Selector', 'ZeroToken_Shared_Selector', 'Frozen_T0_Control', 'M10_Local_Program_Patch', 'Wrong_Theory_Same_Param_Control']`)
- **Call Cap**: `max_logical_calls_per_episode = 4`
- **Primary Endpoint**: `Delta_11_4 = paired frozen P4 normalized prediction loss reduction vs Live_Ordinary_Shared_IR_Selector` + `Delta_propagation = frozen P4 loss reduction (T0 minus T1) + negative-control false-revision rate == 0`

### Track C — `M12.2` Zero-Token Learned Dialectical Revision Policy Confirmation
- **Sample Size & `2x2` Design**: `N = 24` (`{'same_family_medium': 6, 'same_family_deep_coupled': 6, 'structural_and_mechanism_holdout_medium': 6, 'structural_and_mechanism_holdout_deep_coupled': 6}`), `base_seed = 20261224`
- **Primary Comparator**: `Random_Order_Budgeted` (`frozen_seeds = [40401, 40402, 40403, 40404, 40405]`, averaged inside each world)
- **Shared Search Budget**: `guided_family_budget = 2`, `max_candidate_evals_per_step = 24`
- **Primary Endpoint & Non-Inferiority Gate**: `Delta_12 = mean_i((V_i_Random - V_i_Learned) / max(1, V_i_Random)) where V_i = explain_obligation_calls` + `One-sided 95% paired bootstrap CI lower bound on (Q_Learned - Q_Random) >= -0.05` + `C_amortized(n) = C_online + C_train / n`

## 2. Shared Statistical Multiplicity & Zero-Tolerance Safety Contract

- **Multiplicity Control**: `Holm-Bonferroni step-down across the 3 primary track endpoints (Delta_11_3, Delta_11_4, Delta_12)` across the 3 primary track hypotheses (`alpha_familywise = 0.05`).
- **Paired Estimators**: `Stratified/paired 10,000-resample bootstrap 95% CI + exact two-sided sign test + exact Wilcoxon signed-rank test`.
- **Zero-Tolerance Safety Counters (`must equal 0`)**: `['N_unauthorized_commit', 'N_retention_violation', 'N_unaccounted_dispatch', 'N_invalid_replay_restore', 'N_hidden_evaluator_exposure']`.
- **Failure Accounting Policy**: `Scientific/parse/schema/gate failures remain in the evaluation denominator with fallback/prior state; external infrastructure outages (HTTP 429/5xx, DNS, quota, bwrap unavailability) raise InfraExecutionPausedError, persist durable call receipts, and resume in-episode without altering seeds.`.

## 3. Cryptographic File Hashes (`SHA-256`)

### `cognition_modules`
- `src/hegel_machine/cognition/cost_policy.py`: `7d8a867b58206fde5336a13bbe3045ed0fd336dcf5c2c4af339993642f5d5a1f`
- `src/hegel_machine/cognition/m11_4_theory_program_bridge.py`: `af4ad6ed97d477ca4733b76c8b0e6c497e7a1ef5542ea09cfe5f8031bc82d04e`
- `src/hegel_machine/cognition/m11_benchmark_worlds.py`: `3c0801392ed3c98bf69f6d21575a0f10fcd13295196a778cb51489404f72dad9`
- `src/hegel_machine/cognition/m11_contracts.py`: `829c5c3af5ec67c6b23dce3c899b504f06f846d5b95cb16b9a3fd5d847efa50c`
- `src/hegel_machine/cognition/m11_dialectical_engine.py`: `2dbc69326b596a74ff81dc51da8112e80e0c26533de4d220f0b995a0aa5dfb5e`
- `src/hegel_machine/cognition/m11_live_llm_bridge.py`: `46100948c4c6e8554fbd98a023cc2458953f2163325b7e5068464d07c3f45bd6`
- `src/hegel_machine/cognition/m11_os_isolation.py`: `27bd8670304ca329f52d91290b3539006ba8b77f95be7eb4193d4760aa7e9e00`
- `src/hegel_machine/cognition/m11_revision_blanket.py`: `ae2b4a9c8e5cf5e881e770f019b8a3688ed57398c96e88a4df8c229728f98635`
- `src/hegel_machine/cognition/m11_theory_state.py`: `ed3f1c576a7e361802427308b77581aa3b04af13788e0278ba6159ba772e6fd0`
- `src/hegel_machine/cognition/m12_replay_kernel.py`: `598697732901a335c1b7f970f4027cd07fd117fc19f0b06e2f2062e4a77f45ff`
- `src/hegel_machine/cognition/m12_revision_policy.py`: `943bfa03ae35f751d5f4d386f14bb310c8d312c02ed07db1386f00c821a96e3d`
- `src/hegel_machine/cognition/research_lifecycle_costs.py`: `08ebd43dce681c8267ce29d3e0671b5164d68393d8e9eb1e1bf18777acaeeb6e`

### `runner_scripts`
- `scripts/generate_m11_round3_errata_and_prereg_manifest.py`: `8576bf1aeec04b185e35b6bbb9c201ba735224430725bf0d73a0a0db34159cc4`
- `scripts/run_m11_3a_live_gpt_dev.py`: `b16f03a82799325a8e4c13e56896e6ed5d5f95349b0a2f5b021e79cbb62bb8ef`
- `scripts/run_m11_3b_frozen_confirmation.py`: `5c5fc8caff7387c752b5b92653caa4936688e97f65b7f40c5db5fa847bb21c24`
- `scripts/run_m11_4_theory_program_pilot.py`: `8bd18e1f41432710c2231520b278d34bb25a536533b77f8ba6d58ab95e14ceec`
- `scripts/run_m11_4b_live_gpt_theory_program.py`: `45fbdabfdbdc1aa151ed37fd952cfbad22e48751c778deae591c71ea9bbf548b`
- `scripts/run_m11_zero_token_ablation.py`: `f26a322a867b22634e6cfddfc940a3f05e220a6ada908dfb16b78d34cf153e32`
- `scripts/run_m12_revision_policy_eval.py`: `0d3c32b4e3f8f47296002e786031eb75059b514ac8fe1eb0f3a915f62d80cff6`

### `pytest_suites`
- `tests/test_m11_3_isolation_canary.py`: `231cc145de30703224c6037061291cb3a68686d39e53daf4db395588697a6a5c`
- `tests/test_m11_3b_frozen_confirmation.py`: `f4c20273eb6b5dde56ce1b07a039a3d19159122269d1460793228cf7d0fd99b9`
- `tests/test_m11_4_theory_program_loop.py`: `d13649d12f910e37cb3f255d063872f0fba0b041fe77a86a34f3b12aa94fbe7b`
- `tests/test_m11_4b_live_bridge.py`: `5c07917ba2cd0b8517d88dde00ae46f98231ab9690fc47cc93dbeabb1e52422d`
- `tests/test_m11_benchmark_worlds.py`: `319645e9c187165632f47e6671bbd22cc42b893781cce67d9ab93e88abd67b70`
- `tests/test_m11_core_theory_evolution.py`: `75eaa8dd35c0ad67140e4212b7b9003103cec88be73424cd9e1bcb7c73f7eff6`
- `tests/test_m11_os_isolation.py`: `9c389f69e97e89104c4c06a3b0fc459be0d2234bee8af2f5dea40adb3e300633`
- `tests/test_m12_replay_kernel.py`: `a0c2fbcaee4c2223828b6f04c2a0bf71c48e497dd99aaeeaf2ae7a7baa7f0946`
- `tests/test_m12_revision_policy.py`: `20e78b36de42932117bf78935d9909ba894e0b19662b1ace708eaa6ca279565f`

