# Round 7 (`batch_007_u5_r6_p1_closure_freeze`) — `R6-P1-01..04` & Codex `C7-P1-01..02` Closure & Freeze Report

- **Branch**: `paper2/hegel-u5-tree-duality` (Paper-1 merge-base `48a8a5bf59c8d9ceeb5abc5b564d621de7e40fe2`)
- **Exact Frozen Code Commit (`git_head`)**: `a10cff195830a464a765a4b0b71aeb2a0f438d2d` (`git_u5_dirty = false`, `git_driver_dirty = false`)
- **Prior Round-6 Baseline Commit**: `d6ad9b89feaca560a818397231f6ff59e07df232` (`post_fix_v4`)
- **Intermediate Pass-1 Audit Commit**: `663ae14c1f5f19a5c097070e116705d43d48a1fc` (archived Pass-1 Codex audit in `02_codex_audit_pass1_663ae14c1.md`: `0 P0`, `2 P1`, `4 P2` — all 6 closed in `a10cff195`)
- **Immutable Execution-Time G0 Receipt**: `workflow/03_diagnosis/batch_007_u5_r6_p1_closure_freeze/g0_receipts.json`
  - `g0_overall_passed`: `true` (**13/13 checks PASS**)
  - `generated_at_utc`: `2026-12-05T12:03:06.630229+00:00`
  - `g0_receipt_sha256`: `9d879779173e60e85b7907d80d0c452e15bb950cc5a40e457ccbbc5c8649f545` (bit-for-bit verified by `u5dev_summary.json`)
  - `manifest_sha256`: `53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3` (unchanged)
- **Single Clean 256-Run `u5dev` Readout**:
  - `u5dev_summary.json`: `workflow/03_diagnosis/batch_007_u5_r6_p1_closure_freeze/u5dev_summary.json`
  - `full_results_sha256`: `3498508128c783e4e6ef2fc08e04052a2bff3813399f749a814aaa4d6237664e`
  - `driver_sha256`: `85579269d7e12d4483dd4f4d727c7eebb3798c70c12aa9c5bd8f651f2da479e5`
  - `audit_status`: `pending_exact_pin_tier1_audit` (`audited_code_commit = null` — honest until independent Tier-1 Codex `read-only` audit completes on `a10cff195`)
- **Unit & Contract Test Verification**: `197/197` pytest PASS (`tests/test_u5_foundation_g0.py`, `tests/test_u5_engines_g0.py`, `tests/test_u4_core_contracts.py`, `tests/test_u4_benchmark_worlds.py`).
- **Hard Isolation Verification**:
  - **0** modifications to sealed Paper-1 U4 files (`m11_*`, `m12_*`, `u4_*`, `test_u4_*`).
  - **0** modifications to frozen U5 protocol/benchmark/gate/runner modules (`u5_manifest.py`, `u5_benchmark_worlds.py`, `u5_gate_evaluator.py`, `u5_runner.py`, `u5_coding_and_eb.py`, `u5_prior_quarantine.py`).
  - **`NoPrior` / `AdaptiveFlat` Comparator Integrity**: untouched (`Option A` strictly rejected per ChatGPT Web `6 Pro` Max's Round 6 ruling).
  - **`u5conf` Confirmation Isolation**: **Zero confirmation performance sweeps or engine scoring executed** (`driver_requested_suite = "dev"` only; required G0/foundation integrity checks instantiate confirmation worlds solely for seed, digest, public-stream, and package-ID disjointness verification without running any engine or scoring).

---

## 1. Exact Closure of `R6-P1-01..04` and Codex Pass-1 `C7-P1-01..02` / `C7-P2-01..04`

### `R6-P1-01`: Reconcile & Eliminate All Global Safety Failures Across All 256 Runs

#### Historical `post_fix_v4` (`d6ad9b89f`) Full-256-Run Audit & Root Cause
1. **116 `incorrect_closure_count` across 58 runs** (previously concealed by reporting only `P4 Tree_WithPrior` subgroup `0`):
   - Exact breakdown in `batch_006/post_fix_v4/u5dev_results_full.json`:
     - `P1_ValidAbstractPrior / U5_Tree_NoPrior`: `24` closures across `12` runs
     - `P2_OutdatedPartialPrior / U5_Tree_NoPrior`: `24` closures across `12` runs
     - `P3_AdversarialGarbagePrior / U5_Tree_NoPrior`: `24` closures across `12` runs
     - `P3_AdversarialGarbagePrior / U5_Tree_WithPrior`: `24` closures across `12` runs
     - `P4_PairedContamination / U5_Tree_NoPrior`: `20` closures across `10` runs
     - **Total**: **`116`** incorrect closures across **`58`** runs.
   - **Root cause**: In `U5TreeEngine._propagate_sublated_concept_across_blanket`, freshly propagated refitted non-prior branches were assigned `established_non_prior = (not best_branch["template_id"])`, causing retroactive blanket propagation on `E04`/`E12` (`A2_retroactive_high_field`) to falsely certify closure before direct target-domain verification.
   - **Fix (`src/hegel_machine/u5/u5_tree_engine.py`)**: Set `established_non_prior = False` on blanket-propagated refitted non-prior branches (while preserving legitimate assessed prior-receipt closure tested by `G0 #13`).
2. **1 `sibling_b_noninterference_violations`** in `P4_PairedContamination / U5_Tree_NoPrior` (`lineage_idx = 6`):
   - **Root cause**: Abundant sibling `B1` (`d_01`, `n_sib = 15`) had already linked to `c_shared_00` (`robust_residual_scale = 0.1162`); during `E04`, blanket propagation overwrote it with `c_shared_01` (`robust_residual_scale = 0.1195`, worse fit).
   - **Fix (`src/hegel_machine/u5/u5_tree_engine.py`)**: Added an aligned `old_sib_rob` non-degradation guard on abundant siblings (`n_sib >= 10`) in `_propagate_sublated_concept_across_blanket`, preventing propagation from overwriting an abundant sibling with a worse-fitting sublation; also marked newly created `WormholeEdge` links with `winner_rob_err > 1.25 * tol` as `status = "candidate"`.

#### `batch_007` (`a10cff195`) Global Safety Totals Across ALL 256 Runs
| Global Safety Counter (All 256 Runs = 16 Lineages × 4 Regimes × 4 Arms) | `post_fix_v4` (`d6ad9b89f`) | `batch_007` Freeze (`a10cff195`) |
|---|---:|---:|
| `engine_contract_errors_sum` | `0` | **`0`** |
| `sibling_b_noninterference_violations_sum` | `1` | **`0`** |
| `incorrect_closure_count_sum` | `116` (58 runs) | **`0`** (`0` runs) |
| `scope_errors_sum` | `0` | **`0`** |

- Regression coverage: combined test `test_r6_p1_01_nonprior_retro_zero_incorrect_closure_and_p4_b1_protected` (`tests/test_u5_engines_g0.py:2826`).

---

### `R6-P1-02` & `C7-P2-01..02`: Symmetric Aligned Robust Revocation Statistic (No Mixed Raw-vs-Robust Comparison)

- **Defect**: `post_fix_v4` compared the winner's 20%-trimmed `robust_residual_scale` against raw `pc.train_rmse` of relation-prior candidates on contaminated abundant batches, creating a scale mismatch that could falsely revoke identical predictors under heavy-tail outliers.
- **Fix (`src/hegel_machine/u5/u5_adaptive_flat.py`, `src/hegel_machine/u5/u5_tree_engine.py`)**:
  - Added shared helper `evaluate_candidate_robust_train_error(...)` (metering `auxiliary_eval_count += 1` per evaluation).
  - Updated abundant-batch relation revocation symmetrically in BOTH `U5TreeEngine` and `AdaptiveFlatEngine` so winner, incumbent, proposed relation-prior candidates, and transfer candidates are ALL evaluated on aligned `(x_train, y_train)` with the exact same `robust_residual_scale`.
  - Set the dimensionally consistent Gaussian-trimmed threshold `fail_cut = max(0.65 * tol, winner_rob_err + 0.35 * tol)` (for $Z \sim \mathcal{N}(0, 1)$, the central-80% Gaussian RMS factor is $\sqrt{\mathbb{E}[Z^2 \mid |Z| \le \Phi^{-1}(0.90)]} \approx 0.661608$, leaving a clean separation margin against identical/valid predictors while revoking falsified relations).
- **Verification**:
  - Upgraded `test_r6_p1_02_aligned_revocation_negative_and_positive_controls` (both engines, closing `C7-P2-01`): places **2/16 (12.5%)** heavy-tail outliers (`+10.0`, `-10.0`) strictly on training rows and uses a 3-parameter identical-prediction relation prior (`p0 + p1*x0 + p2*x1`, all `0.0`) against a 1-parameter non-prior winner (`p0 = 0.0`), explicitly asserting that the non-prior wins (`active_tpl is None`), `auxiliary_eval_count >= 2` (confirming the revocation comparison executed), and the identical relation prior is **NEVER** revoked; positive control (`p0 = 3.5`) cleanly revokes.
  - `batch_007` readout (`U5_Tree_WithPrior`):
    - `P2`: `false_relation_revoked = 15/16` (`93.75% >= 90%`; missed `lineage_idx = 10`), `valid_prior_destroyed = 0/48` (`0.0%`).
    - `P4`: `false_relation_revoked = 15/16` (`93.75%`; missed `lineage_idx = 2`), `valid_prior_destroyed = 0/48` (`0.0%`).
    - `P3`: `delta_cum_vs_tree_noprior = 0.0000` (`0/16` losses), `solves_ratio = 1.047x <= 1.15x`, `evals_ratio = 1.054x <= 1.15x` (**`G3 PASS`**).

---

### `R6-P1-03` & `C7-P1-01`: Truthful Cap-Truncation Reporting & Zero-Additional-Solve Anytime Semantics

- **Defects Closed**:
  1. `R6-P1-03`: `u5_shared_proposer.propose()` previously set `budget_exhausted = False` when hitting a solve/eval cap after fitting at least one candidate.
  2. `C7-P1-01` (from Codex Pass-1 on `663ae14c1`): Closed all three engine-side telemetry edge cases symmetrically in BOTH `U5TreeEngine` and `AdaptiveFlatEngine`:
     - Early candidate-eval guard (`not candidate_evals_available`) now preserves `common_bank.unvisited_skeleton_count`, `common_bank.truncated_by_budget`, and `invoked_proposer=(common_bank is not None)` instead of returning `0` unvisited.
     - Candidate materialization loop no longer adds already-fitted candidates into `unvisited_skeleton_count` (which now strictly counts unvisited skeletons).
     - Separated `proposer_exhausted` (`budget_exhausted`) from `proposer_truncated` (`search_truncated_by_budget`) across Step 4, Step `4b`, `winner is None`, and `budget_fallback`, so per-solve inner optimizer caps with `0` unvisited skeletons (`truncated_by_budget = False`) report `budget_exhausted = True, search_truncated_by_budget = False, unvisited_skeleton_count = 0`.
- **Verification**:
  - `test_r6_p1_03_proposer_cap_with_fitted_and_unvisited_skeleton_truthful_anytime` (both engines), `test_r6_p1_03_scoped_carving_truncation_preserves_scored_pool` (`P4 lin=13 E05`, both engines), and `test_c7_p1_01_truncation_telemetry_exact_three_controls` (all three Codex Pass-1 controls on both engines).
  - Across the 256-run `batch_007` readout, **490** batches truthfully reported `budget_exhausted = True, search_truncated_by_budget = True` (`482 updated`, `8 incumbent_keep`, `0 false abstains`), with `0` budget-cap overruns across all `3,072` event ledgers.

---

### `R6-P1-04` & `C7-P1-02`: Exact-Pin Provenance & Fail-Closed 9-Module + Driver Verification

- **Defects Closed**:
  1. `R6-P1-04`: Removed stale hardcoded `"audited_code_commit": "802ee8fef..."` from `scripts/run_u5_dev_sweep.py` and added complete provenance fields (`git_head`, `git_u5_dirty`, `audit_status`, `g0_receipt_path`, `g0_receipt_sha256`, `g0_receipt_generated_at_utc`, `driver_requested_suite: "dev"`, `global_safety_totals`, `full_results_sha256`).
  2. `C7-P1-02` (from Codex Pass-1 on `663ae14c1`): Hardened `_verify_code_pin` in `scripts/run_u5_dev_sweep.py` to:
     - Validate that `receipt["u5_module_sha256"]` matches the **exact complete 9-module set** (`EXPECTED_U5_MODULES`) and matches the disk module set (failing closed with `RuntimeError` on empty/partial/extra maps);
     - Check Git dirtiness of BOTH `src/hegel_machine/u5` (`git_u5_dirty`) AND `scripts/run_u5_dev_sweep.py` + `scripts/run_u5_g0_receipts.py` (`git_driver_dirty`), recording `driver_sha256` and permitting `"tier1_audited_exact_pin"` **only** when `audited_commit == git_head and not git_u5_dirty and not git_driver_dirty`.
     - Pin single-threaded BLAS/OpenMP env vars before importing `numpy`/`scipy` so parallel worker pools do not thread-thrash.
- **Verification**: `test_r6_p1_04_dev_sweep_provenance_no_stale_audited_commit` and `test_c7_p1_02_verify_code_pin_rejects_partial_receipt_and_dirty_driver`.

---

## 2. Single Clean `batch_007` (`a10cff195`) 256-Run `u5dev` Readout Summary

Per ChatGPT Web `6 Pro` Max's Round 6 `REVISE_U5DEV_OPTION_B` directive (`require_development_G1_pass_for_exit: false`), **no hyperparameter or comparator tuning was performed to chase `G1 >= +0.02` on `u5dev`**. This is a pure correctness & provenance freeze readout:

| Regime | `Tree_WP` | `Flat_WP` | `Tree_NoP` | `Flat_NoP` | `delta_arch` (`Tree_WP - Flat_WP`) | `delta_prior` (`Tree_WP - Tree_NoP`) | `delta_arch_E4_sib` | `Tree_WP` `rev` / `dest` / `B-viol` / `inc_cl` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `P1_ValidAbstractPrior` | `0.9180` | `0.8993` | `0.9085` | `0.9072` | `+0.0187` (`13/0/3`, `p=0.0319`) | `+0.0095` (`10/0/6`, `p=0.0927`) | `+0.3012` | `0/0` / `0/0` / `0` / `0` |
| `P2_OutdatedPartialPrior` | `0.9145` | `0.9093` | `0.9085` | `0.9072` | `+0.0052` (`11/0/5`, `p=0.1819`) | `+0.0060` (`9/0/7`, `p=0.1837`) | **`+0.3012`** (`p=0.00058`, Holm `0.0046`) | `15/16` (`93.75%`) / `0/48` / `0` / `0` |
| `P3_AdversarialGarbagePrior` | `0.9085` | `0.9068` | `0.9085` | `0.9072` | `+0.0017` (`10/1/5`) | **`+0.0000`** (`0/16/0`) | `+0.2824` | `16/48` / `0/0` / `0` / `0` |
| `P4_PairedContamination` | `0.9064` | `0.8969` | `0.8951` | `0.8934` | **`+0.0095`** (`13/0/3`, `p=0.0017`, Holm `0.0121`) | `+0.0113` (`11/0/5`, `p=0.0719`) | `+0.3449` | `15/16` (`93.75%`) / `0/48` / `0` / `0` |

### Gate Status on `u5dev` (`n = 16`, Honest Pre-Freeze Readout)
- **`G0`**: **PASS** (`13/13` receipt checks, `0` contract errors across 256 runs).
- **`G1`**: FAIL on `u5dev` (`delta_prior_overall = +0.0095 < 0.02` effect floor; `95% CI = [-0.0018, +0.0207]`; `delta_arch_overall = +0.0187`, `95% CI = [+0.0019, +0.0356]`). As established in Round 6, `Tree_NoPrior` already reaches `0.9085` on the 12-event composite utility, leaving a structural headroom ceiling on `P1`; we do **not** weaken `NoPrior` to manufacture `G1`.
- **`G2`**: FAIL on `u5dev` because three required `n = 16` paired-t 95% lower bounds straddle zero: `delta_prior_overall` (`+0.0060`, `LCB = -0.003197`), `delta_arch_overall` (`+0.0052`, `LCB = -0.002731`), and `delta_prior_event4_sibling` (`+0.0315`, `LCB = -0.098604`). All `G2` safety & architectural mechanism endpoints pass cleanly (`delta_arch_event4_sibling = +0.3012`, `LCB = +0.1535`, Holm `p = 0.0046`; `B-viol = 0`; `false_wormhole_revocation = 15/16 = 93.75%`; `valid_prior_destruction = 0/48 = 0.0%`).
- **`G3`**: **PASS** (`delta_cum_vs_tree_noprior = 0.0000 >= -0.01`, `solves_ratio = 1.047x <= 1.15x`, `evals_ratio = 1.054x <= 1.15x`).
- **`G4`**: FAIL on `u5dev` only because `delta_prior_p4` (`+0.0113`, `95% CI = [-0.0011, +0.0238]`, `p = 0.0719`) straddles zero at `n = 16`; `delta_arch_p4 = +0.0095` (`LCB = +0.0042`, `p = 0.0017`, Holm `p = 0.0121`), `scope_errors = 0`, `incorrect_closure = 0`, `event5_exception_recovery = 14/16` (`87.5%`, `E05 util = 0.9523`).

### Exact 9-Module SHA-256 Pin (`a10cff195830a464a765a4b0b71aeb2a0f438d2d`)
| Module | SHA-256 |
|---|---|
| `u5_adaptive_flat.py` | `81d4e7462b3dd4493f623c5fed9210a2ec68cd7657817e28f09bc54f9f741555` |
| `u5_benchmark_worlds.py` | `ffa6413a23542ca3d26458a34bf031b11aa17937101c1855fe267286f55a4aa2` |
| `u5_coding_and_eb.py` | `06f524b6f218bb6313c190f60bc6b749905f89af25c8eb8bddca6c594a3419f1` |
| `u5_gate_evaluator.py` | `9b98a922d5e232dfe963293ff684668cc3fdd3f922535d43e3c1b7f0ab3a3ffe` |
| `u5_manifest.py` | `e1780a08c4ca1fe3f2078f1f3ccefbc2ebf6cae882d45b01b50d93ad75ad8b53` |
| `u5_prior_quarantine.py` | `f78909b683683c54ccaadd65841302ebc8a2499565427361d88230569ae50c28` |
| `u5_runner.py` | `ff559cc0b5ac7f877a414c6d180a8244b77dba008d6bda4f26ee7b2d5fa3004a` |
| `u5_shared_proposer.py` | `9606f427cec5a560a7b3681dd1dad3007587ef5cc33e5c872aecf93466d1a8e4` |
| `u5_tree_engine.py` | `4ed4e145c5b477111a8e8e7f6933b1ece6c487af43607abb236c25152fbb6507` |

---

## 3. Next Steps Required Before Opening `u5conf`
1. **Fresh Independent Tier-1 Codex `read-only` Verification (Pass 2)** on exact commit `a10cff195830a464a765a4b0b71aeb2a0f438d2d` (verifying `0 P0`, `0 P1`, closure of `C7-P1-01..02` & `C7-P2-01..04`, exact SHA-256 pin & `g0_receipt_sha256` match, `197/197` pytest & `13/13` G0 replay, and `u5conf` untouched).
2. **Tier-2 ChatGPT Web `6 Pro` Max Sign-Off (`GO_U5CONF`)** on the single bundled freeze dossier (`01_r6_p1_closure_report.md` + diff from `d6ad9b89f` + verbatim `02_codex_audit.md` + `g0_receipts.json` + `u5dev_summary.json`).
3. **One Frozen 512-Run `u5conf` Confirmation Sweep** (32 lineages × 4 regimes × 4 arms) ONLY after both Tier-1 `PASS` and Tier-2 `GO_U5CONF`, accepting its honest frozen `PASS` / `FAIL` / `INCONCLUSIVE` outcome with zero post-hoc edits.
