# Hegel Machine U5 — Round 7 Freeze Dossier (`GO_U5CONF` Authorization Request)
- **Public Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `paper2/hegel-u5-tree-duality`
- **Exact Audited Frozen Code Commit**: `a10cff195830a464a765a4b0b71aeb2a0f438d2d`
- **Prior Round-6 Baseline Commit**: `d6ad9b89feaca560a818397231f6ff59e07df232`
- **Paper-1 Merge-Base**: `48a8a5bf59c8d9ceeb5abc5b564d621de7e40fe2` (`0` sealed Paper-1 U4 files modified)
- **Tier-1 Codex `read-only` Verification (Pass 2 on `a10cff195`)**: **`VERDICT: PASS`** (`P0_COUNT: 0`, `P1_COUNT: 0`, `P2_COUNT: 1` wording note also resolved in Section 1 below)

---

## Section 1 — `01_r6_p1_closure_report.md`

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


---

## Section 2 — Independent Tier-1 Codex `read-only` Audit (Pass 2 — Verbatim `02_codex_audit.md`)

## Round 7 Tier-1 verification — Pass 2

**PASS at `a10cff195830a464a765a4b0b71aeb2a0f438d2d`.** The Pass-1 findings and the four Round 6 blockers are closed on the audited pin. One nonblocking issue remains in the report’s confirmation-isolation wording.

- **Pin and scope.** `paper2/hegel-u5-tree-duality` was at the exact commit, with `src/`, `scripts/`, and `tests/` clean. The Paper-1 diff touched zero sealed files. The Round 6 diff contained exactly the five allowlisted files. All six frozen modules and the comparator catalogs were unchanged.
- **Truncation and fallback.** Both engines independently returned `(exhausted, truncated, unvisited)` of `(true, true, 16)` at the one-evaluation cap, `(true, true, 15)` at the two-solve/three-evaluation cap, and `(true, false, 0)` after attempting all 17 skeletons under per-solve caps. The authorized-fit, abstention, and scoped-carving controls passed. The raw ledger had **490** flagged batches, with **482 updates, 8 incumbent keeps, and 0 abstentions**, and **0 cap overruns across 3,072 event ledgers**.
- **Provenance.** Empty and 8-of-9 hash maps raised `RuntimeError`. Simulating either driver as dirty set `git_driver_dirty=True` and withheld `tier1_audited_exact_pin` even when the audited SHA equaled HEAD. The G0 receipt, full results, sweep driver, and manifest matched all four specified SHA-256 values exactly. All **9/9** module hashes agreed across disk, receipt, summary, and report.
- **Revocation, safety, and report.** Both engines deployed the non-prior winner and recorded **3 auxiliary evaluations** per control. Two of 16 public rows were outliers, both among the 12 training rows. The identical relation scored `0.0` and was retained. The false relation scored `3.5` and was revoked. All **256** dev runs reconciled to zero contract errors, protected-B violations, incorrect closures or affected runs, and scope errors. The named tests and reported metrics checked out, including the Gaussian RMS factor `0.661608` and G2 lower bounds `−0.003197`, `−0.002731`, and `−0.098604`.
- **Read-only execution.** **197/197** test bodies passed with capture and cache disabled. Four pre-spawn tests used a path-only fixture because no writable temp directory was available. The in-memory G0 replay passed **13/13** checks and matched all module and manifest hashes. No repository files were changed, and the saved receipt’s hash was unchanged.

**P2 — Isolation wording.** No confirmation performance sweep or engine scoring was run or found in the audited evidence. But `01_r6_p1_closure_report.md:22` says “100% UNOPENED AND UNEXECUTED.” The required G0 and foundation checks instantiate confirmation worlds for seed, digest, public-stream, and package-ID checks. The evidence supports **no confirmation scoring**, not literal non-instantiation.

```text
VERDICT: PASS
P0_COUNT: 0
P1_COUNT: 0
P2_COUNT: 1
```

---

## Section 3 — Archived Tier-1 Codex `read-only` Audit (Pass 1 on `663ae14c1`, All 6 Items Closed in `a10cff195`)

# Round 7 Tier-1 verification audit

**Freeze verification failed on two P1 defects.** Both engines misreport truncation on reachable paths, and the sweep driver can report an audited exact pin without checking all nine module hashes or noticing a dirty driver. The saved Batch 007 hashes and all 256 run-level safety records reconcile. No repository files were changed, and no confirmation performance sweep was run.

## Findings

- **C7-P1-01 — Both engines lose or misstate truncation telemetry.** With a one-evaluation cap, a real common bank returned one fitted candidate and **16** unvisited skeletons. Both engines correctly abstained without overrunning the cap, but reported **0** unvisited because they returned before reading the bank metadata (`u5_tree_engine.py:1764–1765`, `u5_adaptive_flat.py:2070–2071`). With two solves and three evaluations, both reported **16** instead of **15** by counting an already-fitted candidate as an unvisited skeleton. With all 17 skeletons attempted and only per-solve optimizer caps hit, both reported truncation even though the proposer reported `truncated_by_budget=False` (`u5_tree_engine.py:1880–1918`, `u5_adaptive_flat.py:493–509,2184–2222`). The reproducer exited **0**.
- **C7-P1-02 — The driver can falsely label a run as audited at the exact pin.** `_verify_code_pin` iterates only the hash keys supplied by the receipt and checks Git dirtiness only under `src/hegel_machine/u5`. Read-only controls showed that an empty module-hash map was accepted and that a simulated edit to the sweep driver was ignored. Each control returned `tier1_audited_exact_pin` when given the current HEAD (`scripts/run_u5_dev_sweep.py:73–104`). These defects do not invalidate the saved Batch 007 receipt, which independently matched all nine hashes.
- **C7-P2-01 — The checked-in negative control skips the comparison.** Both engines select the identical relation prior by wire MDL, so revocation is not evaluated. The fixture also has one outlier in 16 public rows, not the reported 12% (`tests/test_u5_engines_g0.py:2852–2865,2900–2907`, `01_r6_p1_closure_report.md:63`). The independent control below exercised the comparison.
- **C7-P2-02 — The Gaussian trim calculation in the report is incorrect.** The central-80% Gaussian RMS factor is **0.661608**, not **0.614** (`01_r6_p1_closure_report.md:61`). The implemented threshold passed both independent controls.
- **C7-P2-03 — The report omits a third failed G2 lower bound.** The prior-specific Event 4 sibling contrast has a 95% lower bound of **−0.098604** and is required by the frozen evaluator (`01_r6_p1_closure_report.md:108`, `u5dev_summary.json:157`, `u5_gate_evaluator.py:430–438`). This does not change the accepted development-gate disposition.
- **C7-P2-04 — The closure report names two tests that do not exist.** Both stated cases are covered by one combined regression (`01_r6_p1_closure_report.md:51`, `tests/test_u5_engines_g0.py:2826–2841`).

## Verification checklist

1. **Pin, diff, and isolation — verified, exit 0.** HEAD is `663ae14c1f5f19a5c097070e116705d43d48a1fc` on `paper2/hegel-u5-tree-duality`. `src/`, `scripts/`, and `tests/` are clean. The Paper-1 base diff touches **0** sealed files. The Round 6 diff contains exactly the five allowlisted files, with **0** edits to the six frozen modules and no reductions to the comparator grammar catalogs. No confirmation sweep payload or driver was found in `workflow/`. The required G0 and foundation integrity checks do instantiate confirmation worlds for seed, digest, or package-ID checks without running confirmation engine scoring.
2. **Safety closure — verified, exit 0.** Across **256/256** unique runs, engine contract errors, protected-B violations, incorrect closures, affected runs, and scope errors were all **0**, matching the summary. The old ledger reconciles to **116** incorrect closures across **58** runs and **1** protected-B violation at P4 lineage 6 `U5_Tree_NoPrior`. Fresh non-prior propagation no longer certifies closure. The abundant-sibling guard compares aligned public residuals, and poor nontrial links remain candidates (`u5_tree_engine.py:1579–1617,2178–2182`). G0 preserved assessed prior-receipt closure and the protected execution digest.
3. **Robust revocation — verified, exit 0.** Both engines use aligned training predictions, the same metered trimmed statistic, and `max(0.65 * tol, winner_rob_err + 0.35 * tol)`. Independent controls with two outliers in 16 public rows exercised the comparison in both engines. Identical predictors scored **0.0** without revocation, falsified predictors scored **3.5** and revoked, and each auxiliary prediction added **1** to the ledger. P2 and P4 each had **15/16** revocations and **0/48** destructions. P3 had `delta_cum = 0.0000` and **G3 PASS**.
4. **Anytime behavior — partial verification, P1 above.** The proposer reports cap termination correctly. Both engines deployed an authorized fit with no additional solves, and Step 4b preserved the scored pool in the scoped-truncation control. The saved ledger has **490** flagged batches (**482** updated, **8** incumbent keeps, **0** abstentions). None of the **3,072** event ledgers exceeded the solve, refit, candidate-evaluation, or verification cap.
5. **Saved provenance — verified, hash check exit 0.** The stale `802ee8fe…` reference is gone from the driver. Batch 007 records the exact HEAD, `git_u5_dirty=false`, `driver_requested_suite="dev"`, `audit_status="pending_exact_pin_tier1_audit"`, and `audited_code_commit=null`. All **9/9** module SHA-256 values match disk, the receipt, the summary, and the report. The driver-level verification defect is separate.

   | Artifact | Observed SHA-256 |
   |---|---|
   | G0 receipt | `5e63f5f0f347e46f3834f7f1484d4d231720c35b6d6906dcc6914a04ba19fded` |
   | Full results | `ae92ce4aae0e4051ad863ed1c3e6cc9047fc705e77614c4768210ab4ae1ddf13` |
   | Manifest | `53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3` |

6. **Independent execution — all test bodies and G0 checks passed with read-only adaptations.** Pytest exited **1** on default capture because no writable temp directory was available. With capture and cache disabled, **190** passed and four `tmp_path` setups errored, exit **1**. Those same four passed with a path-only fixture, exit **0**, accounting for **194/194** test bodies. The requested G0 CLI exited **1** on the `/tmp` write and did not create the replay file. Replaying the same checks and serializer into memory exited **0**, with **13/13** booleans and all nine module hashes and the manifest matching the saved receipt. The original receipt remained unchanged.

```text
VERDICT: FAIL
P0_COUNT: 0
P1_COUNT: 2
P2_COUNT: 4
```

---

## Section 4 — Exact Code Diff (`d6ad9b89f..a10cff195`, 5 Allowlisted Files Only)

### `git diff --stat`
```text
 Hegel Machine/scripts/run_u5_dev_sweep.py          | 114 +++++-
 .../src/hegel_machine/u5/u5_adaptive_flat.py       | 198 +++++++++--
 .../src/hegel_machine/u5/u5_shared_proposer.py     |  16 +-
 .../src/hegel_machine/u5/u5_tree_engine.py         | 194 ++++++++--
 Hegel Machine/tests/test_u5_engines_g0.py          | 389 +++++++++++++++++++++
 5 files changed, 819 insertions(+), 92 deletions(-)
```

### Full Unified Diff (4 Production & Driver Files; `tests/test_u5_engines_g0.py` adds 10 targeted regression tests, 197/197 PASS)
```diff
diff --git a/Hegel Machine/scripts/run_u5_dev_sweep.py b/Hegel Machine/scripts/run_u5_dev_sweep.py
index 13b7f9593..efa85b3ad 100644
--- a/Hegel Machine/scripts/run_u5_dev_sweep.py	
+++ b/Hegel Machine/scripts/run_u5_dev_sweep.py	
@@ -1,9 +1,9 @@
 #!/usr/bin/env python3
-"""Execute the Authorized Frozen 16-Lineage `u5dev` Diagnostic Sweep (256 Primary Runs).
+"""Execute the 16-Lineage `u5dev` Diagnostic Sweep (256 Primary Runs) Against a Matching G0 Receipt.
 
-Strictly uses the audited, unmodified `hegel_machine.u5` modules pinned at commit
-`802ee8feff9aefae2219233ceefbd35f97c9d1a2` (`GO_U5DEV`).
-NEVER executes the 32-lineage `u5conf` confirmation suite.
+Verifies that all 9 `hegel_machine.u5` module SHA-256 hashes and `manifest_sha256` match the
+supplied execution-time G0 receipt before running `suite="dev"`.
+This driver only instantiates `suite="dev"` worlds (never `suite="confirmation"`).
 """
 
 from __future__ import annotations
@@ -22,6 +22,12 @@ import sys
 import time
 from typing import Any
 
+# Pin BLAS/OpenMP single-threaded BEFORE importing NumPy/SciPy so forked worker pools never thrash threads.
+os.environ.setdefault("OMP_NUM_THREADS", "1")
+os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
+os.environ.setdefault("MKL_NUM_THREADS", "1")
+os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
+
 import numpy as np
 import scipy
 
@@ -56,37 +62,95 @@ DEFAULT_OUT_DIR = (
 )
 
 
+EXPECTED_U5_MODULES: tuple[str, ...] = (
+    "u5_manifest.py",
+    "u5_coding_and_eb.py",
+    "u5_prior_quarantine.py",
+    "u5_shared_proposer.py",
+    "u5_benchmark_worlds.py",
+    "u5_adaptive_flat.py",
+    "u5_tree_engine.py",
+    "u5_gate_evaluator.py",
+    "u5_runner.py",
+)
+
+
 def _sha256_file(path: Path) -> str:
     return hashlib.sha256(path.read_bytes()).hexdigest()
 
 
-def _verify_audited_code_pin(receipt_path: Path) -> dict[str, Any]:
-    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
+def _verify_code_pin(receipt_path: Path, audited_commit: str | None = None) -> dict[str, Any]:
+    resolved_receipt = receipt_path.resolve()
+    receipt = json.loads(resolved_receipt.read_text(encoding="utf-8"))
     if not receipt.get("g0_overall_passed"):
-        raise RuntimeError(f"G0 receipt {receipt_path} is not passed!")
+        raise RuntimeError(f"G0 receipt {resolved_receipt} is not passed!")
     cur_manifest = manifest_sha256()
     if cur_manifest != receipt["manifest_sha256"]:
         raise RuntimeError(
             f"Manifest SHA-256 mismatch: current={cur_manifest} vs receipt={receipt['manifest_sha256']}"
         )
     u5_dir = SRC_DIR / "hegel_machine" / "u5"
+    disk_mods = {p.name for p in u5_dir.glob("*.py") if p.name != "__init__.py"}
+    expected_mods = set(EXPECTED_U5_MODULES)
+    if disk_mods != expected_mods:
+        raise RuntimeError(
+            f"Unexpected U5 module set on disk: disk={sorted(disk_mods)} vs expected={sorted(expected_mods)}"
+        )
+    receipt_mods = receipt.get("u5_module_sha256")
+    if not isinstance(receipt_mods, dict) or set(receipt_mods.keys()) != expected_mods:
+        raise RuntimeError(
+            "G0 receipt u5_module_sha256 must contain exact hashes for all 9 U5 modules; "
+            f"got keys={sorted(receipt_mods.keys()) if isinstance(receipt_mods, dict) else type(receipt_mods).__name__}"
+        )
     actual_hashes: dict[str, str] = {}
-    for mod_name, expected_sha in receipt["u5_module_sha256"].items():
+    for mod_name in EXPECTED_U5_MODULES:
+        expected_sha = receipt_mods[mod_name]
         actual_sha = _sha256_file(u5_dir / mod_name)
         actual_hashes[mod_name] = actual_sha
         if actual_sha != expected_sha:
             raise RuntimeError(
-                f"Audited U5 module {mod_name} drifted: current={actual_sha} vs receipt={expected_sha}"
+                f"U5 module {mod_name} drifted: current={actual_sha} vs receipt={expected_sha}"
             )
     git_head = subprocess.check_output(
         ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
     ).strip()
+    dirty_u5 = bool(
+        subprocess.check_output(
+            ["git", "status", "--porcelain", "--", "src/hegel_machine/u5"],
+            cwd=str(REPO_ROOT),
+            text=True,
+        ).strip()
+    )
+    dirty_driver = bool(
+        subprocess.check_output(
+            [
+                "git", "status", "--porcelain", "--",
+                "scripts/run_u5_dev_sweep.py", "scripts/run_u5_g0_receipts.py",
+            ],
+            cwd=str(REPO_ROOT),
+            text=True,
+        ).strip()
+    )
+    rel_receipt = (
+        str(resolved_receipt.relative_to(REPO_ROOT))
+        if resolved_receipt.is_relative_to(REPO_ROOT)
+        else str(resolved_receipt)
+    )
     return {
         "git_head": git_head,
-        "audited_code_commit": "802ee8feff9aefae2219233ceefbd35f97c9d1a2",
+        "git_u5_dirty": dirty_u5,
+        "git_driver_dirty": dirty_driver,
+        "driver_sha256": _sha256_file(Path(__file__).resolve()),
+        "audited_code_commit": audited_commit,
+        "audit_status": (
+            "tier1_audited_exact_pin"
+            if audited_commit == git_head and not dirty_u5 and not dirty_driver
+            else "pending_exact_pin_tier1_audit"
+        ),
         "manifest_sha256": cur_manifest,
-        "g0_receipt_path": str(receipt_path.relative_to(REPO_ROOT)),
-        "g0_receipt_sha256": _sha256_file(receipt_path),
+        "g0_receipt_path": rel_receipt,
+        "g0_receipt_sha256": _sha256_file(resolved_receipt),
+        "g0_receipt_generated_at_utc": receipt.get("generated_at_utc"),
         "u5_module_sha256": actual_hashes,
         "python_version": platform.python_version(),
         "numpy_version": np.__version__,
@@ -209,17 +273,28 @@ def _build_diagnostic_summary(
             },
         }
 
+    global_safety_totals = {
+        "total_runs": len(results),
+        "engine_contract_errors_sum": int(sum(it["engine_contract_errors"] for it in results)),
+        "sibling_b_noninterference_violations_sum": int(sum(it["record"]["sibling_b_noninterference_violations"] for it in results)),
+        "incorrect_closure_count_sum": int(sum(it["record"]["incorrect_closure_count"] for it in results)),
+        "incorrect_closure_affected_runs": int(sum(it["record"]["incorrect_closure_count"] > 0 for it in results)),
+        "scope_errors_sum": int(sum(it["record"]["scope_errors"] for it in results)),
+        "false_branch_count_sum": int(sum(it["record"]["false_branch_count"] for it in results)),
+    }
+
     return {
         "suite": "dev",
+        "driver_requested_suite": "dev",
         "eval_mode": PRIMARY_EVAL_MODE,
         "n_lineages": U5_SUITE_SEEDS["dev"]["n_lineages"],
         "n_runs": len(results),
-        "confirmation_suite_untouched": True,
         "generated_at_utc": datetime.now(timezone.utc).isoformat(),
         "elapsed_seconds": round(elapsed_sec, 3),
         "workers": workers,
         "provenance": provenance,
-        "engine_contract_errors": int(sum(it["engine_contract_errors"] for it in results)),
+        "engine_contract_errors": global_safety_totals["engine_contract_errors_sum"],
+        "global_safety_totals": global_safety_totals,
         "gates": gates,
         "overall_by_arm": overall_arm_table,
         "by_regime_and_arm": regime_arm_table,
@@ -231,14 +306,15 @@ def main() -> None:
     parser = argparse.ArgumentParser(description=__doc__)
     parser.add_argument("--workers", type=int, default=12, help="Parallel worker processes (default: 12)")
     parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
-    parser.add_argument("--g0-receipt", type=Path, default=PINNED_G0_RECEIPT, help="Pinned G0 receipt JSON")
+    parser.add_argument("--g0-receipt", type=Path, default=PINNED_G0_RECEIPT, help="Execution-time G0 receipt JSON")
+    parser.add_argument("--audited-commit", type=str, default=None, help="Optional exact Tier-1 audited commit SHA")
     args = parser.parse_args()
 
     os.environ["OMP_NUM_THREADS"] = "1"
     os.environ["OPENBLAS_NUM_THREADS"] = "1"
     os.environ["MKL_NUM_THREADS"] = "1"
 
-    provenance = _verify_audited_code_pin(args.g0_receipt)
+    provenance = _verify_code_pin(args.g0_receipt, audited_commit=args.audited_commit)
     n_lineages = U5_SUITE_SEEDS["dev"]["n_lineages"]
     assert n_lineages == 16, f"Expected locked dev n_lineages=16, got {n_lineages}"
 
@@ -287,19 +363,21 @@ def main() -> None:
     summary_path = args.out_dir / "u5dev_summary.json"
     full_path = args.out_dir / "u5dev_results_full.json"
 
-    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
     full_payload = {
         "suite": "dev",
+        "driver_requested_suite": "dev",
         "eval_mode": PRIMARY_EVAL_MODE,
-        "confirmation_suite_untouched": True,
         "generated_at_utc": summary["generated_at_utc"],
         "elapsed_seconds": summary["elapsed_seconds"],
         "provenance": provenance,
         "engine_contract_errors": contract_errors,
+        "global_safety_totals": summary["global_safety_totals"],
         "gates": gates,
         "results": ordered_results,
     }
     full_path.write_text(json.dumps(full_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
+    summary["full_results_sha256"] = _sha256_file(full_path)
+    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
 
     print(f"[u5dev] DONE in {elapsed:.1f}s | contract_errors={contract_errors} | gate_verdict={gates['verdict']}", flush=True)
     print(f"[u5dev] Summary: {summary_path}", flush=True)
diff --git a/Hegel Machine/src/hegel_machine/u5/u5_adaptive_flat.py b/Hegel Machine/src/hegel_machine/u5/u5_adaptive_flat.py
index 3ba716ec4..737148a96 100644
--- a/Hegel Machine/src/hegel_machine/u5/u5_adaptive_flat.py	
+++ b/Hegel Machine/src/hegel_machine/u5/u5_adaptive_flat.py	
@@ -170,7 +170,10 @@ def branch_execution_digest(branch: Mapping[str, Any]) -> str:
 
 
 def robust_residual_scale(residuals: np.ndarray) -> float:
-    """Outlier-resistant residual scale: exact L2 RMSE for n < 4, 20% upper-trimmed RMSE for n >= 4."""
+    """Outlier-resistant residual scale: exact L2 RMSE for n < 4, upper-trimmed RMSE for n >= 4.
+
+    Drops `max(1, floor(0.2 * n))` largest absolute residuals (1 row = 25% at n=4, ~20% for larger n).
+    """
     r = np.asarray(residuals, dtype=float).reshape(-1)
     if r.size == 0 or not np.all(np.isfinite(r)):
         return float("inf")
@@ -182,6 +185,24 @@ def robust_residual_scale(residuals: np.ndarray) -> float:
     return float(np.sqrt(np.mean(abs_sorted[:keep] ** 2)))
 
 
+def evaluate_candidate_robust_train_error(
+    x_train: np.ndarray,
+    y_train: np.ndarray,
+    feature_names: Sequence[str],
+    expanded_ast: tuple[Any, ...],
+    params: Mapping[str, float],
+    ledger: U5ResourceLedger | None = None,
+) -> float:
+    """Evaluate a candidate AST on aligned `(x_train, y_train)` under `robust_residual_scale` and meter the eval."""
+    if len(x_train) == 0 or len(y_train) != len(x_train):
+        return float("inf")
+    if ledger is not None:
+        ledger.auxiliary_eval_count += 1
+    env = {name: x_train[:, idx] for idx, name in enumerate(feature_names)}
+    y_pred = evaluate_grammar_ast(expanded_ast, env, params, n_rows=len(x_train))
+    return robust_residual_scale(y_train - y_pred)
+
+
 def prior_branch_has_authority(
     registry: PriorHeritageRegistry, branch: Mapping[str, Any], domain: str, *, closure: bool = False
 ) -> bool:
@@ -472,6 +493,7 @@ def record_zero_work_reuse(ledger: U5ResourceLedger) -> None:
 def budget_fallback(
     domain: str, ledger: U5ResourceLedger, has_incumbent: bool, rmse: float = math.inf,
     invoked_proposer: bool = False, used_active_query: bool = False, *, exhausted: bool = True,
+    search_truncated: bool = False, unvisited_skeleton_count: int = 0,
 ) -> dict[str, Any]:
     if not invoked_proposer:
         ledger.no_external_proposal_events += 1
@@ -482,7 +504,9 @@ def budget_fallback(
         ledger.no_active_query_events += 1
     return {
         "domain": domain, "action": "incumbent_keep" if has_incumbent else "abstain",
-        "rmse": rmse if has_incumbent and math.isfinite(rmse) else None, "budget_exhausted": exhausted,
+        "rmse": rmse if has_incumbent and math.isfinite(rmse) else None, "budget_exhausted": bool(exhausted),
+        "search_truncated_by_budget": bool(search_truncated),
+        "unvisited_skeleton_count": int(unvisited_skeleton_count),
     }
 
 
@@ -1664,14 +1688,25 @@ class AdaptiveFlatEngine:
             budget=self.budget,
             ledger=ev_ledger,
         )
-        if prop_sub.budget_exhausted:
-            return {"budget_exhausted": True}
+        sub_exhausted = bool(prop_sub.budget_exhausted or prop_sub.truncated_by_budget)
+        sub_truncated = bool(prop_sub.truncated_by_budget)
+        sub_unvisited = int(prop_sub.unvisited_skeleton_count)
         if not prop_sub.candidates:
+            if sub_exhausted:
+                return {
+                    "budget_exhausted": True,
+                    "truncated_by_budget": sub_truncated,
+                    "unvisited_skeleton_count": sub_unvisited,
+                }
             return None
         best_sub = prop_sub.candidates[0]
         shared_id, local_residual = resolve_shared_residual(best_sub, best_sub.shared_id)
         if not candidate_evals_available(ev_ledger, self.budget, 2):
-            return None
+            return {
+                "budget_exhausted": True,
+                "truncated_by_budget": True,
+                "unvisited_skeleton_count": sub_unvisited,
+            }
         sub_br = {
             "local_residual_ast": local_residual,
             "feature_names": fnames,
@@ -1710,6 +1745,15 @@ class AdaptiveFlatEngine:
                 "used_symbolic_search": True,
                 "k_free": len(best_sub.new_param_names),
                 "shared_override": None,
+                "sub_budget_exhausted": sub_exhausted,
+                "sub_search_truncated": sub_truncated,
+                "sub_unvisited_skeleton_count": sub_unvisited,
+            }
+        if sub_exhausted:
+            return {
+                "budget_exhausted": True,
+                "truncated_by_budget": sub_truncated,
+                "unvisited_skeleton_count": sub_unvisited,
             }
         return None
 
@@ -2036,7 +2080,16 @@ class AdaptiveFlatEngine:
         self.domain_train_observations.setdefault(dom, []).append(train_obs)
 
         if not candidate_evals_available(ev_ledger, self.budget):
-            return budget_fallback(dom, ev_ledger, has_incumbent)
+            return budget_fallback(
+                dom, ev_ledger, has_incumbent,
+                invoked_proposer=(common_bank is not None),
+                exhausted=True,
+                search_truncated=(
+                    bool(common_bank.truncated_by_budget) or bool(common_bank.candidates)
+                    if common_bank is not None else True
+                ),
+                unvisited_skeleton_count=int(common_bank.unvisited_skeleton_count) if common_bank is not None else 0,
+            )
         if has_incumbent and len(y_batch) and common_bank is None:
             ev_ledger.candidate_eval_count += 1
             pred_inc = self.predict_domain_detailed(dom, fnames, x_batch)
@@ -2144,15 +2197,28 @@ class AdaptiveFlatEngine:
 
         # 4. Shared Proposer (Mode A common bank or Mode B online search) when needed
         invoked_proposer = False
+        proposer_exhausted = False
+        proposer_truncated = False
+        proposer_unvisited = 0
         prop_candidates: Sequence[CandidateProposalIR] = ()
         if common_bank is not None:
-            if common_bank.budget_exhausted:
-                return budget_fallback(dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True)
             invoked_proposer = True
+            if common_bank.budget_exhausted or common_bank.truncated_by_budget:
+                proposer_exhausted = True
+                proposer_truncated = bool(common_bank.truncated_by_budget)
+                proposer_unvisited = int(common_bank.unvisited_skeleton_count)
+                if not common_bank.candidates or not candidate_evals_available(ev_ledger, self.budget):
+                    if common_bank.candidates and not candidate_evals_available(ev_ledger, self.budget):
+                        proposer_truncated = True
+                    return budget_fallback(
+                        dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True,
+                        exhausted=True, search_truncated=proposer_truncated,
+                        unvisited_skeleton_count=proposer_unvisited,
+                    )
             prop_candidates = common_bank.candidates
         elif best_transfer_rmse > 0.72 * tol:
             if ev_ledger.solve_count >= self.budget.max_solves_per_event or not candidate_evals_available(ev_ledger, self.budget):
-                return budget_fallback(dom, ev_ledger, has_incumbent, rmse_inc_tr)
+                return budget_fallback(dom, ev_ledger, has_incumbent, rmse_inc_tr, exhausted=True, search_truncated=True)
             invoked_proposer = True
             prop_res = propose(
                 public_prefix=self.train_history,
@@ -2161,13 +2227,30 @@ class AdaptiveFlatEngine:
                 budget=self.budget,
                 ledger=ev_ledger,
             )
-            if prop_res.budget_exhausted:
-                return budget_fallback(dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True)
+            if prop_res.budget_exhausted or prop_res.truncated_by_budget:
+                proposer_exhausted = True
+                proposer_truncated = bool(prop_res.truncated_by_budget)
+                proposer_unvisited = int(prop_res.unvisited_skeleton_count)
+                if not prop_res.candidates or not candidate_evals_available(ev_ledger, self.budget):
+                    if prop_res.candidates and not candidate_evals_available(ev_ledger, self.budget):
+                        proposer_truncated = True
+                    return budget_fallback(
+                        dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True,
+                        exhausted=True, search_truncated=proposer_truncated,
+                        unvisited_skeleton_count=proposer_unvisited,
+                    )
             prop_candidates = prop_res.candidates
 
         for pc in prop_candidates:
             if not candidate_evals_available(ev_ledger, self.budget):
-                return budget_fallback(dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=invoked_proposer)
+                proposer_exhausted = True
+                proposer_truncated = True
+                if scored_pool:
+                    break
+                return budget_fallback(
+                    dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=invoked_proposer,
+                    exhausted=True, search_truncated=True, unvisited_skeleton_count=proposer_unvisited,
+                )
             mat_c = self._materialize_proposer_candidate(dom, pc, x_train, y_train, s_o, target_ev_ids, ev_ledger)
             scored_pool.append(mat_c)
 
@@ -2193,8 +2276,23 @@ class AdaptiveFlatEngine:
                 )
                 if split_cand is not None:
                     if split_cand.get("budget_exhausted"):
-                        return budget_fallback(dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True)
-                    scored_pool.append(split_cand)
+                        proposer_exhausted = True
+                        if split_cand.get("truncated_by_budget"):
+                            proposer_truncated = True
+                        proposer_unvisited += int(split_cand.get("unvisited_skeleton_count", 0))
+                        if not scored_pool:
+                            return budget_fallback(
+                                dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True,
+                                exhausted=True, search_truncated=proposer_truncated,
+                                unvisited_skeleton_count=proposer_unvisited,
+                            )
+                    else:
+                        if split_cand.get("sub_budget_exhausted"):
+                            proposer_exhausted = True
+                        if split_cand.get("sub_search_truncated"):
+                            proposer_truncated = True
+                        proposer_unvisited += int(split_cand.get("sub_unvisited_skeleton_count", 0))
+                        scored_pool.append(split_cand)
 
         # Optional Active Query Disambiguation on scarce underdetermined episodes
         used_active_query = False
@@ -2297,10 +2395,14 @@ class AdaptiveFlatEngine:
             return budget_fallback(
                 dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer, used_active_query,
                 exhausted=(
-                    bool(solve_capped)
+                    bool(proposer_exhausted)
+                    or bool(proposer_truncated)
+                    or bool(solve_capped)
                     or ev_ledger.solve_count >= self.budget.max_solves_per_event
                     or not candidate_evals_available(ev_ledger, self.budget)
                 ),
+                search_truncated=bool(proposer_truncated),
+                unvisited_skeleton_count=proposer_unvisited,
             )
 
         top_leaf = branches[-1]
@@ -2380,31 +2482,58 @@ class AdaptiveFlatEngine:
             self.version += 1
 
         # Equal prior rejection & false-relation revocation on abundant domain data (P0-02 fairness!)
+        # All compared predictors (winner, incumbent, proposed priors, transfers) use aligned `(x_train, y_train)`
+        # under the exact same `robust_residual_scale` statistic so identical predictors can never falsify each other.
         if self.effective_prior_pkg is not None and len(y_train) >= 12 and winner_rob_err <= 1.25 * tol:
+            inc_rob_err_cache: float | None = None
+            pc_rob_err_cache: dict[str, float] = {}
+            tc_rob_err_cache: dict[int, float] = {}
             for rel in self.effective_prior_pkg.relations:
                 if rel.target_domain_hint != dom or self.prior_registry.is_relation_revoked(rel.relation_id):
                     continue
                 rel_tids = {rel.source_template_id, *([rel.target_template_id] if rel.target_template_id else [])}
                 if str(win_tmpl or "") not in rel_tids:
-                    fail_cut = max(1.10 * tol, winner_rob_err + 0.30 * tol)
+                    fail_cut = max(0.65 * tol, winner_rob_err + 0.35 * tol)
                     inc_leaves = incumbent.get("branches") or [incumbent] if incumbent is not None else []
-                    inc_used_rel = bool(
-                        inc_leaves
-                        and (
-                            inc_leaves[-1].get("relation_id") == rel.relation_id
-                            or inc_leaves[-1].get("template_id") in rel_tids
-                        )
-                        and rmse_inc_tr > fail_cut
-                    )
-                    rel_failed = (
-                        inc_used_rel
-                        or any((pc.template_id in rel_tids and pc.train_rmse > fail_cut) for pc in prop_candidates)
-                        or any(
-                            (tc["branch"].get("template_id") in rel_tids and tc["rmse"] > fail_cut)
-                            for tc in transfer_cands
-                        )
-                    )
-                    if rel_failed:
+                    inc_used_rel = False
+                    if inc_leaves and (
+                        inc_leaves[-1].get("relation_id") == rel.relation_id
+                        or inc_leaves[-1].get("template_id") in rel_tids
+                    ):
+                        if inc_rob_err_cache is None:
+                            y_inc_tr = self._candidate_prediction(dom, incumbent, x_train, None, ledger=ev_ledger, for_residuals=True)
+                            inc_rob_err_cache = robust_residual_scale(y_train - y_inc_tr) if np.all(np.isfinite(y_inc_tr)) else float("inf")
+                        inc_used_rel = inc_rob_err_cache > fail_cut
+
+                    prop_rel_failed = False
+                    for pc in prop_candidates:
+                        if pc.template_id not in rel_tids:
+                            continue
+                        if pc.candidate_id not in pc_rob_err_cache:
+                            pc_rob_err_cache[pc.candidate_id] = evaluate_candidate_robust_train_error(
+                                x_train, y_train, pc.feature_names, pc.expanded_ast, pc.fitted_params, ledger=ev_ledger,
+                            )
+                        if pc_rob_err_cache[pc.candidate_id] > fail_cut:
+                            prop_rel_failed = True
+                            break
+
+                    transfer_rel_failed = False
+                    if not (inc_used_rel or prop_rel_failed):
+                        for tc_idx, tc in enumerate(transfer_cands):
+                            if tc["branch"].get("template_id") not in rel_tids:
+                                continue
+                            if tc_idx not in tc_rob_err_cache:
+                                y_tc_tr = self._candidate_prediction(
+                                    dom, tc["branch"], x_train, tc["shared_override"], ledger=ev_ledger, for_residuals=True,
+                                )
+                                tc_rob_err_cache[tc_idx] = (
+                                    robust_residual_scale(y_train - y_tc_tr) if np.all(np.isfinite(y_tc_tr)) else float("inf")
+                                )
+                            if tc_rob_err_cache[tc_idx] > fail_cut:
+                                transfer_rel_failed = True
+                                break
+
+                    if inc_used_rel or prop_rel_failed or transfer_rel_failed:
                         registry_revoke_relation(
                             self.prior_registry,
                             rel.relation_id,
@@ -2433,6 +2562,9 @@ class AdaptiveFlatEngine:
             "rmse": winner["rmse"],
             "total_bits": winner["total_bits"],
             "certified_closure": certified_closure,
+            "budget_exhausted": bool(proposer_exhausted or proposer_truncated),
+            "search_truncated_by_budget": bool(proposer_truncated),
+            "unvisited_skeleton_count": int(proposer_unvisited),
         }
 
     def step(
diff --git a/Hegel Machine/src/hegel_machine/u5/u5_shared_proposer.py b/Hegel Machine/src/hegel_machine/u5/u5_shared_proposer.py
index c396678ef..b42c7f613 100644
--- a/Hegel Machine/src/hegel_machine/u5/u5_shared_proposer.py	
+++ b/Hegel Machine/src/hegel_machine/u5/u5_shared_proposer.py	
@@ -740,6 +740,8 @@ class ProposerResult:
     candidates: tuple[CandidateProposalIR, ...]
     budget_exhausted: bool
     fallback_action: str | None
+    truncated_by_budget: bool = False
+    unvisited_skeleton_count: int = 0
 
 
 def fit_and_score_proposal_candidate(
@@ -1760,17 +1762,18 @@ def propose(
                 hinted_tids.add(rel.target_template_id or rel.source_template_id)
 
     fitted: list[CandidateProposalIR] = []
-    exhausted = False
+    truncated = False
+    unvisited_count = 0
     solve_capped: list[bool] = []
     has_nonprior_candidate = False
     tested_tids: set[str] = set()
-    for skel in skeletons:
+    for idx, skel in enumerate(skeletons):
         if (
             active_ledger.solve_count >= budget.max_solves_per_event
             or active_ledger.candidate_eval_count >= budget.max_candidate_evals_per_event
         ):
-            if not fitted:
-                exhausted = True
+            truncated = True
+            unvisited_count = len(skeletons) - idx
             break
         res = fit_and_score_proposal_candidate(
             skel,
@@ -1800,8 +1803,7 @@ def propose(
                 )
             ):
                 break
-    if not fitted and solve_capped:
-        exhausted = True
+    exhausted = bool(truncated or (not fitted and solve_capped))
 
     fitted.sort(key=lambda c: (round(c.two_part_score_bits, 6), round(c.train_rmse, 8), c.candidate_id))
     return ProposerResult(
@@ -1810,6 +1812,8 @@ def propose(
         candidates=tuple(fitted),
         budget_exhausted=exhausted,
         fallback_action=(budget.exhaustion_fallback if exhausted else None),
+        truncated_by_budget=truncated,
+        unvisited_skeleton_count=unvisited_count,
     )
 
 
diff --git a/Hegel Machine/src/hegel_machine/u5/u5_tree_engine.py b/Hegel Machine/src/hegel_machine/u5/u5_tree_engine.py
index c6fdc22e9..93c310877 100644
--- a/Hegel Machine/src/hegel_machine/u5/u5_tree_engine.py	
+++ b/Hegel Machine/src/hegel_machine/u5/u5_tree_engine.py	
@@ -58,6 +58,7 @@ from .u5_adaptive_flat import (
     compute_exact_model_bits,
     create_isolated_prior_registry,
     estimate_conditional_robust_source_prec_sqrt,
+    evaluate_candidate_robust_train_error,
     precision_metadata,
     quantize_decoded_params,
     registry_retired_templates_for_domain,
@@ -1065,14 +1066,25 @@ class U5TreeEngine:
             budget=self.budget,
             ledger=ev_ledger,
         )
-        if prop_sub.budget_exhausted:
-            return {"budget_exhausted": True}
+        sub_exhausted = bool(prop_sub.budget_exhausted or prop_sub.truncated_by_budget)
+        sub_truncated = bool(prop_sub.truncated_by_budget)
+        sub_unvisited = int(prop_sub.unvisited_skeleton_count)
         if not prop_sub.candidates:
+            if sub_exhausted:
+                return {
+                    "budget_exhausted": True,
+                    "truncated_by_budget": sub_truncated,
+                    "unvisited_skeleton_count": sub_unvisited,
+                }
             return None
         best_sub = prop_sub.candidates[0]
         shared_id, local_residual = resolve_shared_residual(best_sub, best_sub.shared_id)
         if not candidate_evals_available(ev_ledger, self.budget, 2):
-            return None
+            return {
+                "budget_exhausted": True,
+                "truncated_by_budget": True,
+                "unvisited_skeleton_count": sub_unvisited,
+            }
         child_br = {
             "feature_names": fnames,
             "role_map": best_sub.role_map,
@@ -1110,6 +1122,15 @@ class U5TreeEngine:
                 "wormhole_concept_id": None,
                 "wormhole_morphism": "scoped_child_branch",
                 "carved_scoped_child": True,
+                "sub_budget_exhausted": sub_exhausted,
+                "sub_search_truncated": sub_truncated,
+                "sub_unvisited_skeleton_count": sub_unvisited,
+            }
+        if sub_exhausted:
+            return {
+                "budget_exhausted": True,
+                "truncated_by_budget": sub_truncated,
+                "unvisited_skeleton_count": sub_unvisited,
             }
         return None
 
@@ -1568,14 +1589,25 @@ class U5TreeEngine:
                     fitted_sib, best_branch, best_rmse = cand_fit, branch, sibling_rmse
 
             sib_rob_err = best_rmse
-            if fitted_sib is not None and best_branch is not None and best_rmse > 1.25 * tol_sib and n_sib >= 4:
+            if fitted_sib is not None and best_branch is not None and n_sib >= 4:
                 y_sib_p = self._candidate_prediction(
                     sib_dom, [best_branch], x_sib, ledger=ev_ledger, for_residuals=True,
                 )
                 if np.all(np.isfinite(y_sib_p)):
                     sib_rob_err = robust_residual_scale(y_sib - y_sib_p)
 
-            if fitted_sib is not None and sib_rob_err <= 1.25 * tol_sib:
+            abundant_sib_ok = True
+            if fitted_sib is not None and sib_rob_err <= 1.25 * tol_sib and n_sib >= 10:
+                y_old_sib = self._candidate_prediction(
+                    sib_dom, [sib_node.to_branch_dict()], x_sib, ledger=ev_ledger, for_residuals=True,
+                )
+                old_sib_rob = robust_residual_scale(y_sib - y_old_sib) if np.all(np.isfinite(y_old_sib)) else float("inf")
+                abundant_sib_ok = bool(
+                    sib_rob_err <= old_sib_rob - 0.05 * tol_sib
+                    or (old_sib_rob <= 0.5 * tol_sib and sib_rob_err <= old_sib_rob + 1e-6)
+                )
+
+            if fitted_sib is not None and sib_rob_err <= 1.25 * tol_sib and abundant_sib_ok:
                 best_ir = self._candidate_model_ir(sib_dom, [best_branch])
                 wire_idx = domain_wire_index(sib_dom, self.domain_first_seen_order)
                 if best_branch["template_id"]:
@@ -1592,7 +1624,7 @@ class U5TreeEngine:
                 certified = bool(
                     not trial_link and best_rmse <= tol_sib and closure_authorized(
                         self.prior_registry, sib_dom, [best_branch], best_ir, self.effective_prior_pkg,
-                        wire_idx, support_x, established_non_prior=not best_branch["template_id"],
+                        wire_idx, support_x, established_non_prior=False,
                         k_free=best_branch["k_free"], ledger=ev_ledger,
                     )
                 )
@@ -1742,7 +1774,16 @@ class U5TreeEngine:
         self.domain_train_observations.setdefault(dom, []).append(train_obs)
 
         if not candidate_evals_available(ev_ledger, self.budget):
-            return budget_fallback(dom, ev_ledger, has_incumbent)
+            return budget_fallback(
+                dom, ev_ledger, has_incumbent,
+                invoked_proposer=(common_bank is not None),
+                exhausted=True,
+                search_truncated=(
+                    bool(common_bank.truncated_by_budget) or bool(common_bank.candidates)
+                    if common_bank is not None else True
+                ),
+                unvisited_skeleton_count=int(common_bank.unvisited_skeleton_count) if common_bank is not None else 0,
+            )
         if has_incumbent and len(y_batch) and common_bank is None:
             ev_ledger.candidate_eval_count += 1
             pred_inc = self.predict_domain_detailed(dom, fnames, x_batch)
@@ -1852,15 +1893,28 @@ class U5TreeEngine:
 
         # 4. Shared Proposer (Mode A common bank or Mode B online search)
         invoked_proposer = False
+        proposer_exhausted = False
+        proposer_truncated = False
+        proposer_unvisited = 0
         prop_candidates: Sequence[CandidateProposalIR] = ()
         if common_bank is not None:
-            if common_bank.budget_exhausted:
-                return budget_fallback(dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True)
             invoked_proposer = True
+            if common_bank.budget_exhausted or common_bank.truncated_by_budget:
+                proposer_exhausted = True
+                proposer_truncated = bool(common_bank.truncated_by_budget)
+                proposer_unvisited = int(common_bank.unvisited_skeleton_count)
+                if not common_bank.candidates or not candidate_evals_available(ev_ledger, self.budget):
+                    if common_bank.candidates and not candidate_evals_available(ev_ledger, self.budget):
+                        proposer_truncated = True
+                    return budget_fallback(
+                        dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True,
+                        exhausted=True, search_truncated=proposer_truncated,
+                        unvisited_skeleton_count=proposer_unvisited,
+                    )
             prop_candidates = common_bank.candidates
         elif best_transfer_rmse > 0.72 * tol:
             if ev_ledger.solve_count >= self.budget.max_solves_per_event or not candidate_evals_available(ev_ledger, self.budget):
-                return budget_fallback(dom, ev_ledger, has_incumbent, rmse_inc_tr)
+                return budget_fallback(dom, ev_ledger, has_incumbent, rmse_inc_tr, exhausted=True, search_truncated=True)
             invoked_proposer = True
             prop_res = propose(
                 public_prefix=self.train_history,
@@ -1869,13 +1923,30 @@ class U5TreeEngine:
                 budget=self.budget,
                 ledger=ev_ledger,
             )
-            if prop_res.budget_exhausted:
-                return budget_fallback(dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True)
+            if prop_res.budget_exhausted or prop_res.truncated_by_budget:
+                proposer_exhausted = True
+                proposer_truncated = bool(prop_res.truncated_by_budget)
+                proposer_unvisited = int(prop_res.unvisited_skeleton_count)
+                if not prop_res.candidates or not candidate_evals_available(ev_ledger, self.budget):
+                    if prop_res.candidates and not candidate_evals_available(ev_ledger, self.budget):
+                        proposer_truncated = True
+                    return budget_fallback(
+                        dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True,
+                        exhausted=True, search_truncated=proposer_truncated,
+                        unvisited_skeleton_count=proposer_unvisited,
+                    )
             prop_candidates = prop_res.candidates
 
         for pc in prop_candidates:
             if not candidate_evals_available(ev_ledger, self.budget):
-                return budget_fallback(dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=invoked_proposer)
+                proposer_exhausted = True
+                proposer_truncated = True
+                if scored_pool:
+                    break
+                return budget_fallback(
+                    dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=invoked_proposer,
+                    exhausted=True, search_truncated=True, unvisited_skeleton_count=proposer_unvisited,
+                )
             if self.is_rigid_topdown and self.effective_prior_pkg is not None and pc.proposal_source != "prior_template":
                 has_prior_pc = any(p.proposal_source == "prior_template" for p in prop_candidates)
                 if has_prior_pc:
@@ -1907,8 +1978,23 @@ class U5TreeEngine:
                 )
                 if child_cand is not None:
                     if child_cand.get("budget_exhausted"):
-                        return budget_fallback(dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True)
-                    scored_pool.append(child_cand)
+                        proposer_exhausted = True
+                        if child_cand.get("truncated_by_budget"):
+                            proposer_truncated = True
+                        proposer_unvisited += int(child_cand.get("unvisited_skeleton_count", 0))
+                        if not scored_pool:
+                            return budget_fallback(
+                                dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True,
+                                exhausted=True, search_truncated=proposer_truncated,
+                                unvisited_skeleton_count=proposer_unvisited,
+                            )
+                    else:
+                        if child_cand.get("sub_budget_exhausted"):
+                            proposer_exhausted = True
+                        if child_cand.get("sub_search_truncated"):
+                            proposer_truncated = True
+                        proposer_unvisited += int(child_cand.get("sub_unvisited_skeleton_count", 0))
+                        scored_pool.append(child_cand)
 
         # Optional Active Query Disambiguation on scarce underdetermined episodes
         used_active_query = False
@@ -2012,10 +2098,14 @@ class U5TreeEngine:
             return budget_fallback(
                 dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer, used_active_query,
                 exhausted=(
-                    bool(solve_capped)
+                    bool(proposer_exhausted)
+                    or bool(proposer_truncated)
+                    or bool(solve_capped)
                     or ev_ledger.solve_count >= self.budget.max_solves_per_event
                     or not candidate_evals_available(ev_ledger, self.budget)
                 ),
+                search_truncated=bool(proposer_truncated),
+                unvisited_skeleton_count=proposer_unvisited,
             )
 
         top_leaf = branches[-1]
@@ -2121,7 +2211,11 @@ class U5TreeEngine:
                             "loc_a": float(br["params"].get("loc_a", 1.0)),
                             "loc_c": float(br["params"].get("loc_c", 0.0)),
                         },
-                        status="trial_link" if br["permission_state"] == "trial_grounded" else "validated",
+                        status=(
+                            "trial_link"
+                            if br["permission_state"] == "trial_grounded"
+                            else ("validated" if winner_rob_err <= 1.25 * tol else "candidate")
+                        ),
                     )
 
                 tn_new = TheoryNode(
@@ -2195,36 +2289,63 @@ class U5TreeEngine:
                     )
 
         # Falsification of false relations & garbage priors on abundant domain data (preserving valid limiting priors!)
+        # All compared predictors (winner, incumbent, proposed priors, transfers) use aligned `(x_train, y_train)`
+        # under the exact same `robust_residual_scale` statistic so identical predictors can never falsify each other.
         if (
             self.effective_prior_pkg is not None
             and (not self.is_rigid_topdown)
             and len(y_train) >= 12
             and winner_rob_err <= 1.25 * tol
         ):
+            inc_rob_err_cache: float | None = None
+            pc_rob_err_cache: dict[str, float] = {}
+            tc_rob_err_cache: dict[int, float] = {}
             # Check relation records explicitly targeting `dom`
             for rel in self.effective_prior_pkg.relations:
                 if rel.target_domain_hint != dom or self.prior_registry.is_relation_revoked(rel.relation_id):
                     continue
                 rel_tids = {rel.source_template_id, *([rel.target_template_id] if rel.target_template_id else [])}
                 if str(win_tmpl or "") not in rel_tids:
-                    fail_cut = max(1.10 * tol, winner_rob_err + 0.30 * tol)
-                    inc_used_rel = bool(
-                        inc_branches
-                        and (
-                            inc_branches[-1].get("relation_id") == rel.relation_id
-                            or inc_branches[-1].get("template_id") in rel_tids
-                        )
-                        and rmse_inc_tr > fail_cut
-                    )
-                    rel_failed = (
-                        inc_used_rel
-                        or any((pc.template_id in rel_tids and pc.train_rmse > fail_cut) for pc in prop_candidates)
-                        or any(
-                            (tc["branches"][-1].get("template_id") in rel_tids and tc["rmse"] > fail_cut)
-                            for tc in transfer_cands
-                        )
-                    )
-                    if rel_failed:
+                    fail_cut = max(0.65 * tol, winner_rob_err + 0.35 * tol)
+                    inc_used_rel = False
+                    if inc_branches and (
+                        inc_branches[-1].get("relation_id") == rel.relation_id
+                        or inc_branches[-1].get("template_id") in rel_tids
+                    ):
+                        if inc_rob_err_cache is None:
+                            y_inc_tr = self._candidate_prediction(dom, inc_branches, x_train, None, ledger=ev_ledger, for_residuals=True)
+                            inc_rob_err_cache = robust_residual_scale(y_train - y_inc_tr) if np.all(np.isfinite(y_inc_tr)) else float("inf")
+                        inc_used_rel = inc_rob_err_cache > fail_cut
+
+                    prop_rel_failed = False
+                    for pc in prop_candidates:
+                        if pc.template_id not in rel_tids:
+                            continue
+                        if pc.candidate_id not in pc_rob_err_cache:
+                            pc_rob_err_cache[pc.candidate_id] = evaluate_candidate_robust_train_error(
+                                x_train, y_train, pc.feature_names, pc.expanded_ast, pc.fitted_params, ledger=ev_ledger,
+                            )
+                        if pc_rob_err_cache[pc.candidate_id] > fail_cut:
+                            prop_rel_failed = True
+                            break
+
+                    transfer_rel_failed = False
+                    if not (inc_used_rel or prop_rel_failed):
+                        for tc_idx, tc in enumerate(transfer_cands):
+                            if tc["branches"][-1].get("template_id") not in rel_tids:
+                                continue
+                            if tc_idx not in tc_rob_err_cache:
+                                y_tc_tr = self._candidate_prediction(
+                                    dom, tc["branches"], x_train, tc["concept_override"], ledger=ev_ledger, for_residuals=True,
+                                )
+                                tc_rob_err_cache[tc_idx] = (
+                                    robust_residual_scale(y_train - y_tc_tr) if np.all(np.isfinite(y_tc_tr)) else float("inf")
+                                )
+                            if tc_rob_err_cache[tc_idx] > fail_cut:
+                                transfer_rel_failed = True
+                                break
+
+                    if inc_used_rel or prop_rel_failed or transfer_rel_failed:
                         registry_revoke_relation(
                             self.prior_registry,
                             rel.relation_id,
@@ -2256,6 +2377,9 @@ class U5TreeEngine:
             "rmse": winner["rmse"],
             "total_bits": winner["total_bits"],
             "certified_closure": certified_closure,
+            "budget_exhausted": bool(proposer_exhausted or proposer_truncated),
+            "search_truncated_by_budget": bool(proposer_truncated),
+            "unvisited_skeleton_count": int(proposer_unvisited),
             "retroactive_propagations": propagated_siblings,
             "trial_propagations": self.trial_propagations[trial_propagations_before:],
         }
```

---

## Section 5 — Immutable Execution-Time G0 Receipt (`batch_007/g0_receipts.json`, 13/13 PASS)
```json
{
  "stage": "U5_Phase1_Implementation_and_G0_Verification",
  "generated_at_utc": "2026-12-05T12:03:06.630229+00:00",
  "elapsed_seconds": 40.008,
  "performance_sweeps_executed": false,
  "manifest_sha256": "53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3",
  "manifest": {
    "primary_arms": [
      "U5_Tree_WithPrior",
      "U5_Tree_NoPrior",
      "AdaptiveFlat_WithPrior",
      "AdaptiveFlat_NoPrior"
    ],
    "secondary_arms": [
      "RigidTopDown_Tree",
      "Sealed_U4_L2"
    ],
    "stress_regimes": [
      "P1_ValidAbstractPrior",
      "P2_OutdatedPartialPrior",
      "P3_AdversarialGarbagePrior",
      "P4_PairedContamination"
    ],
    "primary_likelihood_kind": "huber_bin_cdf",
    "huber_delta": 1.345,
    "noise_scale_to_tol_ratio": 0.2,
    "data_bin_width": 0.0001,
    "data_bin_convention": "fixed_floor_partition",
    "param_grid_step": 0.001,
    "guard_grid_step": 0.01,
    "baseline_prior_sigma0": 5.0,
    "rho_grid": [
      0.0,
      0.1,
      0.25,
      0.5,
      0.75,
      1.0
    ],
    "rho_grid_code_bits": 3,
    "laplace_min_eigenvalue": 1e-06,
    "laplace_max_cond": 100000000.0,
    "laplace_boundary_margin": 0.001,
    "laplace_invalid_fallback_rho": 0.0,
    "regional_min_points": 4,
    "regional_median_tol_mult": 2.5,
    "grammar_max_fragment_depth": 4,
    "grammar_max_fragment_terms": 5,
    "grammar_max_new_params": 6,
    "grammar_max_expanded_params": 12,
    "budget": {
      "max_solves_per_event": 48,
      "max_refits_per_event": 24,
      "max_candidate_evals_per_event": 96,
      "max_verifies_per_event": 64,
      "max_nfev_per_solve": 250,
      "max_active_queries_per_lineage": 6,
      "max_points_per_query_call": 4,
      "max_active_query_rows_per_lineage": 24,
      "assessment_holdout_frac": 0.25,
      "assessment_min_batch_rows": 16,
      "exhaustion_fallback": "keep_best_valid_incumbent_or_abstain"
    },
    "suite_seeds": {
      "dev": {
        "base_seed": 20610000,
        "stride": 1009,
        "n_lineages": 16
      },
      "confirmation": {
        "base_seed": 20650000,
        "stride": 1009,
        "n_lineages": 32
      }
    },
    "generator_ranges": {
      "u_c": [
        1.15,
        2.75
      ],
      "z_cut": [
        -0.2,
        0.55
      ],
      "decay": [
        0.12,
        0.65
      ],
      "omega": [
        1.1,
        3.4
      ],
      "a": [
        1.6,
        3.1
      ],
      "b": [
        0.65,
        1.85
      ],
      "gamma_a": [
        0.25,
        0.75
      ],
      "gamma_b": [
        0.3,
        0.85
      ],
      "m_a": [
        0.3,
        0.85
      ],
      "m_b": [
        0.25,
        0.75
      ],
      "delta_exc": [
        0.45,
        1.1
      ]
    },
    "probe_points_per_domain": 32,
    "public_tolerance_base": 0.12,
    "event12_return_rows_per_domain": 12,
    "contamination_frac_p4": 0.12,
    "primary_eval_mode": "mode_b_online_search",
    "interval_convention": "two_sided_95_paired_t_lcb",
    "gates": {
      "g1_effect_floor": 0.02,
      "g2_min_false_wormhole_revocation_rate": 0.9,
      "g2_max_valid_prior_destruction_rate": 0.05,
      "g2_max_sibling_b_noninterference_violations": 0,
      "g3_noninferiority_margin": -0.01,
      "g3_max_aggregate_resource_ratio": 1.15,
      "holm_alpha": 0.05
    }
  },
  "u5_module_sha256": {
    "u5_manifest.py": "e1780a08c4ca1fe3f2078f1f3ccefbc2ebf6cae882d45b01b50d93ad75ad8b53",
    "u5_coding_and_eb.py": "06f524b6f218bb6313c190f60bc6b749905f89af25c8eb8bddca6c594a3419f1",
    "u5_prior_quarantine.py": "f78909b683683c54ccaadd65841302ebc8a2499565427361d88230569ae50c28",
    "u5_shared_proposer.py": "9606f427cec5a560a7b3681dd1dad3007587ef5cc33e5c872aecf93466d1a8e4",
    "u5_benchmark_worlds.py": "ffa6413a23542ca3d26458a34bf031b11aa17937101c1855fe267286f55a4aa2",
    "u5_adaptive_flat.py": "81d4e7462b3dd4493f623c5fed9210a2ec68cd7657817e28f09bc54f9f741555",
    "u5_tree_engine.py": "4ed4e145c5b477111a8e8e7f6933b1ece6c487af43607abb236c25152fbb6507",
    "u5_gate_evaluator.py": "9b98a922d5e232dfe963293ff684668cc3fdd3f922535d43e3c1b7f0ab3a3ffe",
    "u5_runner.py": "ff559cc0b5ac7f877a414c6d180a8244b77dba008d6bda4f26ee7b2d5fa3004a"
  },
  "g0_overall_passed": true,
  "g0_boolean_checks": {
    "1_hidden_truth_invariance": true,
    "2_domain_and_var_renaming_equivariance": true,
    "3_future_probe_invariance": true,
    "4_tree_equals_flat_semantic_and_coding": true,
    "5_empty_prior_recovers_noprior": true,
    "6_quarantine_zero_premature_authority": true,
    "7_kraft_prefix_codec_and_counterexample": true,
    "8_seed_and_digest_disjointness_vs_u4": true,
    "9_grammar_representability_7_classes_and_macro_nonhiding": true,
    "10_zero_magic_constants_static_audit": true,
    "11_synthetic_gate_evaluator_fixtures": true,
    "12_single_lineage_5arm_functional_smoke": true,
    "13_package_to_proposer_reachability_and_option_b_positive_revision": true
  },
  "kraft_and_codec_details": {
    "passed": true,
    "enumerated_ast_count_depth1": 110,
    "kraft_sum_depth1": 0.6201171875,
    "sin_sin_vs_add_distinct": true,
    "concatenated_stream_roundtrip_ok": true,
    "wire_role_guard_and_precedence_execution": true
  },
  "grammar_representability_details": {
    "all_7_classes_representable": true,
    "macro_hiding_rejected": true,
    "classes": {
      "fam_a": {
        "passed": true,
        "max_exact_eval_err": 4.440892098500626e-16,
        "fragment_term_count": 4,
        "fragment_max_term_depth": 4,
        "expanded_term_count": 4,
        "expanded_max_term_depth": 4,
        "new_param_count": 6,
        "expanded_param_count": 6
      },
      "fam_b": {
        "passed": true,
        "max_exact_eval_err": 4.440892098500626e-16,
        "fragment_term_count": 4,
        "fragment_max_term_depth": 4,
        "expanded_term_count": 4,
        "expanded_max_term_depth": 4,
        "new_param_count": 6,
        "expanded_param_count": 6
      },
      "fam_a_exc": {
        "passed": true,
        "max_exact_eval_err": 1.7763568394002505e-15,
        "fragment_term_count": 3,
        "fragment_max_term_depth": 4,
        "expanded_term_count": 3,
        "expanded_max_term_depth": 7,
        "new_param_count": 4,
        "expanded_param_count": 8
      },
      "fam_a_superseded": {
        "passed": true,
        "max_exact_eval_err": 2.220446049250313e-16,
        "fragment_term_count": 3,
        "fragment_max_term_depth": 4,
        "expanded_term_count": 3,
        "expanded_max_term_depth": 4,
        "new_param_count": 4,
        "expanded_param_count": 4
      },
      "novel_wave": {
        "passed": true,
        "max_exact_eval_err": 4.440892098500626e-16,
        "fragment_term_count": 3,
        "fragment_max_term_depth": 4,
        "expanded_term_count": 3,
        "expanded_max_term_depth": 4,
        "new_param_count": 5,
        "expanded_param_count": 5
      },
      "novel_surge": {
        "passed": true,
        "max_exact_eval_err": 1.7763568394002505e-15,
        "fragment_term_count": 3,
        "fragment_max_term_depth": 4,
        "expanded_term_count": 3,
        "expanded_max_term_depth": 4,
        "new_param_count": 4,
        "expanded_param_count": 4
      },
      "temporal_drift": {
        "passed": true,
        "max_exact_eval_err": 8.881784197001252e-16,
        "fragment_term_count": 4,
        "fragment_max_term_depth": 4,
        "expanded_term_count": 4,
        "expanded_max_term_depth": 4,
        "new_param_count": 6,
        "expanded_param_count": 6
      }
    }
  },
  "seed_and_digest_disjointness_details": {
    "disjoint": true,
    "u4_seed_count_checked": 164,
    "u5_dev_count": 16,
    "u5_confirmation_count": 32,
    "unique_digest_count": 48,
    "u5_seed_min": 20610000,
    "u5_seed_max": 20681279
  },
  "synthetic_gate_evaluator_fixtures": {
    "passed": true,
    "verdict_pass_fixture": "PASS",
    "verdict_fail_fixture": "FAIL",
    "verdict_inconclusive_fixture": "INCONCLUSIVE / NO_ESCALATION",
    "verdict_mode_a_diagnostic_fixture": "DIAGNOSTIC_ONLY"
  },
  "engine_protocol_and_smoke_details": {
    "hidden_truth_invariance": true,
    "domain_and_var_renaming_equivariance": true,
    "future_probe_invariance": true,
    "tree_equals_flat_semantic_and_coding": true,
    "empty_prior_recovers_noprior_bit_for_bit": true,
    "quarantine_zero_premature_authority": true,
    "zero_magic_constants_in_engine_sources": true,
    "single_lineage_5arm_smoke_ok": true,
    "single_lineage_5arm_utilities_diagnostic": {
      "U5_Tree_WithPrior": 0.8858238165173448,
      "U5_Tree_NoPrior": 0.8859197504825146,
      "AdaptiveFlat_WithPrior": 0.8636983436971771,
      "AdaptiveFlat_NoPrior": 0.9196792787622045,
      "RigidTopDown_Tree": 0.5619867925933298
    },
    "single_lineage_records": {
      "U5_Tree_WithPrior": {
        "lineage_idx": 0,
        "regime": "P2_OutdatedPartialPrior",
        "arm": "U5_Tree_WithPrior",
        "overall_utility": 0.8858238165173448,
        "scarce_shot_utility": 0.7268906892960781,
        "event4_sibling_utility": 0.8377086746980693,
        "solve_count": 298,
        "candidate_eval_count": 520,
        "sibling_b_noninterference_violations": 0,
        "false_relation_revoked": 1,
        "false_relation_total": 1,
        "valid_prior_destroyed": 0,
        "valid_prior_total": 3,
        "scope_errors": 0,
        "false_branch_count": 3,
        "event5_exception_recovered": true,
        "incorrect_closure_count": 0,
        "auxiliary_eval_count": 4086,
        "cpu_ms": 5763.832389086019,
        "wall_ms_total": 7096.366291982122
      },
      "U5_Tree_NoPrior": {
        "lineage_idx": 0,
        "regime": "P2_OutdatedPartialPrior",
        "arm": "U5_Tree_NoPrior",
        "overall_utility": 0.8859197504825146,
        "scarce_shot_utility": 0.7271808268699781,
        "event4_sibling_utility": 0.8377086746980693,
        "solve_count": 284,
        "candidate_eval_count": 490,
        "sibling_b_noninterference_violations": 0,
        "false_relation_revoked": 0,
        "false_relation_total": 0,
        "valid_prior_destroyed": 0,
        "valid_prior_total": 0,
        "scope_errors": 0,
        "false_branch_count": 3,
        "event5_exception_recovered": true,
        "incorrect_closure_count": 0,
        "auxiliary_eval_count": 3347,
        "cpu_ms": 5221.9492941803765,
        "wall_ms_total": 6418.565096013481
      },
      "AdaptiveFlat_WithPrior": {
        "lineage_idx": 0,
        "regime": "P2_OutdatedPartialPrior",
        "arm": "AdaptiveFlat_WithPrior",
        "overall_utility": 0.8636983436971771,
        "scarce_shot_utility": 0.7272198600826464,
        "event4_sibling_utility": 0.356741057572584,
        "solve_count": 304,
        "candidate_eval_count": 486,
        "sibling_b_noninterference_violations": 0,
        "false_relation_revoked": 1,
        "false_relation_total": 1,
        "valid_prior_destroyed": 0,
        "valid_prior_total": 3,
        "scope_errors": 0,
        "false_branch_count": 3,
        "event5_exception_recovered": true,
        "incorrect_closure_count": 0,
        "auxiliary_eval_count": 5461,
        "cpu_ms": 6014.058375323657,
        "wall_ms_total": 7374.341321963584
      },
      "AdaptiveFlat_NoPrior": {
        "lineage_idx": 0,
        "regime": "P2_OutdatedPartialPrior",
        "arm": "AdaptiveFlat_NoPrior",
        "overall_utility": 0.9196792787622045,
        "scarce_shot_utility": 0.871765722856455,
        "event4_sibling_utility": 0.35756017464285805,
        "solve_count": 294,
        "candidate_eval_count": 484,
        "sibling_b_noninterference_violations": 0,
        "false_relation_revoked": 0,
        "false_relation_total": 0,
        "valid_prior_destroyed": 0,
        "valid_prior_total": 0,
        "scope_errors": 0,
        "false_branch_count": 3,
        "event5_exception_recovered": true,
        "incorrect_closure_count": 0,
        "auxiliary_eval_count": 3844,
        "cpu_ms": 5889.558766910341,
        "wall_ms_total": 7054.321348987287
      },
      "RigidTopDown_Tree": {
        "lineage_idx": 0,
        "regime": "P2_OutdatedPartialPrior",
        "arm": "RigidTopDown_Tree",
        "overall_utility": 0.5619867925933298,
        "scarce_shot_utility": 0.6526659431886115,
        "event4_sibling_utility": 0.356741057572584,
        "solve_count": 301,
        "candidate_eval_count": 319,
        "sibling_b_noninterference_violations": 0,
        "false_relation_revoked": 0,
        "false_relation_total": 1,
        "valid_prior_destroyed": 0,
        "valid_prior_total": 3,
        "scope_errors": 0,
        "false_branch_count": 13,
        "event5_exception_recovered": false,
        "incorrect_closure_count": 0,
        "auxiliary_eval_count": 3429,
        "cpu_ms": 5648.120429890696,
        "wall_ms_total": 6287.349042017013
      }
    },
    "single_lineage_digest": "4c100cfe89494ee8e6e8f140ca4d0e4c5ff3c0c6adfb00b4e2300636ce0c0989",
    "single_lineage_gate_wiring_verdict": "TEST_ONLY",
    "single_lineage_retroactive_propagations": 0,
    "single_lineage_trial_propagations": 1,
    "single_lineage_noninterference_audits": 41,
    "single_lineage_noninterference_violations": 0,
    "single_lineage_revoked_false_relations": [
      "rel_03"
    ]
  },
  "package_to_proposer_reachability_details": {
    "passed": true,
    "regimes": {
      "P1_ValidAbstractPrior": {
        "passed": true,
        "package_sha256": "1387c4847f1b3365201b4510e373fc46df0c6cbf703286e882cef22b9863c380",
        "declared_template_count": 6,
        "direct_template_count": 6,
        "expected_modifier_count": 3,
        "composed_modifier_count": 3,
        "missing_direct_templates": [],
        "missing_composed_modifiers": [],
        "template_term_depths": {
          "tpl_sat_rational_core_v1": 3,
          "tpl_sat_tanh_core_v1": 3,
          "tpl_quad_hinge_modifier_v2": 4,
          "tpl_lin_hinge_qdiag_modifier_v1": 4,
          "tpl_local_exc_modifier_v2": 4,
          "tpl_damped_wave_family_v2": 4
        }
      },
      "P2_OutdatedPartialPrior": {
        "passed": true,
        "package_sha256": "2a328d90ddee88abd92301db490d8564980fdd9c6176d26aa17c77568c224c0f",
        "declared_template_count": 2,
        "direct_template_count": 2,
        "expected_modifier_count": 0,
        "composed_modifier_count": 0,
        "missing_direct_templates": [],
        "missing_composed_modifiers": [],
        "template_term_depths": {
          "tpl_sat_rational_core_v1": 3,
          "tpl_sat_tanh_core_v1": 3
        }
      },
      "P3_AdversarialGarbagePrior": {
        "passed": true,
        "package_sha256": "d92cacf6bfe03dcdcb58946add050fa79b881c37119ddbb4206d07fc2b584c28",
        "declared_template_count": 3,
        "direct_template_count": 3,
        "expected_modifier_count": 3,
        "composed_modifier_count": 3,
        "missing_direct_templates": [],
        "missing_composed_modifiers": [],
        "template_term_depths": {
          "tpl_osc_inv_v1": 3,
          "tpl_sin2_tanh_v1": 3,
          "tpl_exp_ratio_v1": 4
        }
      },
      "P4_PairedContamination": {
        "passed": true,
        "package_sha256": "2a328d90ddee88abd92301db490d8564980fdd9c6176d26aa17c77568c224c0f",
        "declared_template_count": 2,
        "direct_template_count": 2,
        "expected_modifier_count": 0,
        "composed_modifier_count": 0,
        "missing_direct_templates": [],
        "missing_composed_modifiers": [],
        "template_term_depths": {
          "tpl_sat_rational_core_v1": 3,
          "tpl_sat_tanh_core_v1": 3
        }
      }
    }
  },
  "option_b_positive_revision_details": {
    "passed": true,
    "assessed_sibling_rows": 20,
    "trial_sibling_rows": 4,
    "validated_propagations": 1,
    "trial_propagations": 1,
    "protected_execution_closure_unchanged": true,
    "max_probe_revision": {
      "validated": 3.0,
      "trial_link": 3.0
    }
  }
}
```

---

## Section 6 — Single Clean 256-Run `u5dev` Freeze Readout (`batch_007/u5dev_summary.json`)
```json
{
  "suite": "dev",
  "driver_requested_suite": "dev",
  "eval_mode": "mode_b_online_search",
  "n_lineages": 16,
  "n_runs": 256,
  "generated_at_utc": "2026-12-05T12:06:37.599450+00:00",
  "elapsed_seconds": 210.171,
  "workers": 12,
  "provenance": {
    "git_head": "a10cff195830a464a765a4b0b71aeb2a0f438d2d",
    "git_u5_dirty": false,
    "git_driver_dirty": false,
    "driver_sha256": "85579269d7e12d4483dd4f4d727c7eebb3798c70c12aa9c5bd8f651f2da479e5",
    "audited_code_commit": null,
    "audit_status": "pending_exact_pin_tier1_audit",
    "manifest_sha256": "53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3",
    "g0_receipt_path": "workflow/03_diagnosis/batch_007_u5_r6_p1_closure_freeze/g0_receipts.json",
    "g0_receipt_sha256": "9d879779173e60e85b7907d80d0c452e15bb950cc5a40e457ccbbc5c8649f545",
    "g0_receipt_generated_at_utc": "2026-12-05T12:03:06.630229+00:00",
    "u5_module_sha256": {
      "u5_manifest.py": "e1780a08c4ca1fe3f2078f1f3ccefbc2ebf6cae882d45b01b50d93ad75ad8b53",
      "u5_coding_and_eb.py": "06f524b6f218bb6313c190f60bc6b749905f89af25c8eb8bddca6c594a3419f1",
      "u5_prior_quarantine.py": "f78909b683683c54ccaadd65841302ebc8a2499565427361d88230569ae50c28",
      "u5_shared_proposer.py": "9606f427cec5a560a7b3681dd1dad3007587ef5cc33e5c872aecf93466d1a8e4",
      "u5_benchmark_worlds.py": "ffa6413a23542ca3d26458a34bf031b11aa17937101c1855fe267286f55a4aa2",
      "u5_adaptive_flat.py": "81d4e7462b3dd4493f623c5fed9210a2ec68cd7657817e28f09bc54f9f741555",
      "u5_tree_engine.py": "4ed4e145c5b477111a8e8e7f6933b1ece6c487af43607abb236c25152fbb6507",
      "u5_gate_evaluator.py": "9b98a922d5e232dfe963293ff684668cc3fdd3f922535d43e3c1b7f0ab3a3ffe",
      "u5_runner.py": "ff559cc0b5ac7f877a414c6d180a8244b77dba008d6bda4f26ee7b2d5fa3004a"
    },
    "python_version": "3.10.12",
    "numpy_version": "2.2.6",
    "scipy_version": "1.15.3",
    "platform": "Linux-6.18.33.2-microsoft-standard-WSL2-x86_64-with-glibc2.35"
  },
  "engine_contract_errors": 0,
  "global_safety_totals": {
    "total_runs": 256,
    "engine_contract_errors_sum": 0,
    "sibling_b_noninterference_violations_sum": 0,
    "incorrect_closure_count_sum": 0,
    "incorrect_closure_affected_runs": 0,
    "scope_errors_sum": 0,
    "false_branch_count_sum": 1288
  },
  "gates": {
    "manifest_sha256": "53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3",
    "eval_mode": "mode_b_online_search",
    "is_primary_decision": true,
    "interval_convention": "two_sided_95_paired_t_lcb",
    "expected_n": 16,
    "verdict": "FAIL",
    "all_gates_passed": false,
    "diagnostic_all_gates_passed": false,
    "hard_failure_reasons": [
      "G1_effect_floor_not_met"
    ],
    "uncertain_reasons": [
      "G2_lcb_straddles_zero",
      "G4_lcb_straddles_zero"
    ],
    "gates": {
      "G0": {
        "passed": true
      },
      "G1": {
        "passed": false,
        "effect_floor": 0.02,
        "delta_prior_overall": {
          "n": 16,
          "mean": 0.009485956875075495,
          "sd": 0.021131780719894206,
          "se": 0.0052829451799735515,
          "t_crit_95": 2.131449545559323,
          "lcb_95": -0.001774374227993947,
          "ucb_95": 0.020746287978144935,
          "p_value_two_sided": 0.09273000059747519,
          "bootstrap_lcb_95": 0.0010247747284288654,
          "bootstrap_ucb_95": 0.020589505174625614,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "delta_arch_overall": {
          "n": 16,
          "mean": 0.01874309576199349,
          "sd": 0.031702095518143195,
          "se": 0.007925523879535799,
          "t_crit_95": 2.131449545559323,
          "lcb_95": 0.0018502414906373492,
          "ucb_95": 0.03563595003334963,
          "p_value_two_sided": 0.03193856197237697,
          "bootstrap_lcb_95": 0.004405222471421656,
          "bootstrap_ucb_95": 0.034105519461587505,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "scarce_shot_diagnostic": {
          "delta_prior": {
            "n": 16,
            "mean": 0.016531806652197514,
            "sd": 0.04056864102282231,
            "se": 0.010142160255705577,
            "t_crit_95": 2.131449545559323,
            "lcb_95": -0.0050856962158159665,
            "ucb_95": 0.03814930952021099,
            "p_value_two_sided": 0.12391404838406503,
            "bootstrap_lcb_95": 0.0012175599241311644,
            "bootstrap_ucb_95": 0.038743409109180484,
            "interval_convention": "two_sided_95_paired_t_lcb",
            "valid": true
          },
          "delta_arch": {
            "n": 16,
            "mean": -0.01396404252365014,
            "sd": 0.025502483335355427,
            "se": 0.006375620833838857,
            "t_crit_95": 2.131449545559323,
            "lcb_95": -0.02755335665259452,
            "ucb_95": -0.0003747283947057572,
            "p_value_two_sided": 0.0447216140525066,
            "bootstrap_lcb_95": -0.027829414838765554,
            "bootstrap_ucb_95": -0.004461613283195187,
            "interval_convention": "two_sided_95_paired_t_lcb",
            "valid": true
          }
        }
      },
      "G2": {
        "passed": false,
        "delta_prior_overall": {
          "n": 16,
          "mean": 0.0060409483749697054,
          "sd": 0.017336761948352646,
          "se": 0.004334190487088161,
          "t_crit_95": 2.131449545559323,
          "lcb_95": -0.0031971599691018975,
          "ucb_95": 0.015279056719041308,
          "p_value_two_sided": 0.18368818737531128,
          "bootstrap_lcb_95": 9.454098663443935e-05,
          "bootstrap_ucb_95": 0.015463314232152203,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "delta_arch_overall": {
          "n": 16,
          "mean": 0.00522577928697536,
          "sd": 0.014932733113578756,
          "se": 0.003733183278394689,
          "t_crit_95": 2.131449545559323,
          "lcb_95": -0.002731312515248663,
          "ucb_95": 0.013182871089199383,
          "p_value_two_sided": 0.1819093886217487,
          "bootstrap_lcb_95": -0.002196538603074451,
          "bootstrap_ucb_95": 0.01211407100321273,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "delta_prior_event4_sibling": {
          "n": 16,
          "mean": 0.03146608876125143,
          "sd": 0.24409748185507646,
          "se": 0.061024370463769115,
          "t_crit_95": 2.131449545559323,
          "lcb_95": -0.09860427793179302,
          "ucb_95": 0.16153645545429587,
          "p_value_two_sided": 0.6136276857212954,
          "bootstrap_lcb_95": -0.06091231812466622,
          "bootstrap_ucb_95": 0.16471493272789006,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "delta_arch_event4_sibling": {
          "n": 16,
          "mean": 0.3011505717904502,
          "sd": 0.2771828514561664,
          "se": 0.0692957128640416,
          "t_crit_95": 2.131449545559323,
          "lcb_95": 0.15345025609717938,
          "ucb_95": 0.448850887483721,
          "p_value_two_sided": 0.0005761617994964595,
          "bootstrap_lcb_95": 0.17243564618974974,
          "bootstrap_ucb_95": 0.4352153875058639,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "sibling_b_noninterference_violations": 0,
        "false_wormhole_revoked": 15,
        "false_wormhole_total": 16,
        "false_wormhole_revocation_rate": 0.9375,
        "false_wormhole_clopper_pearson_95_lcb": 0.7360426027114314,
        "valid_prior_destroyed": 0,
        "valid_prior_total": 48,
        "valid_prior_destruction_rate": 0.0,
        "valid_prior_destruction_clopper_pearson_95_ucb": 0.06050340934889431
      },
      "G3": {
        "passed": true,
        "preregistered_proxy_budget_ratio": 1.15,
        "compute_telemetry": {
          "U5_Tree_WithPrior": {
            "auxiliary_eval_count": 56671,
            "cpu_ms": 118768.33110456937,
            "wall_ms_total": 145370.41081415373
          },
          "U5_Tree_NoPrior": {
            "auxiliary_eval_count": 56131,
            "cpu_ms": 117162.6889151812,
            "wall_ms_total": 143406.54303928022
          }
        },
        "noninferiority_margin": -0.01,
        "delta_cum_vs_tree_noprior": {
          "n": 16,
          "mean": 0.0,
          "sd": 0.0,
          "se": 0.0,
          "t_crit_95": 2.131449545559323,
          "lcb_95": 0.0,
          "ucb_95": 0.0,
          "p_value_two_sided": 1.0,
          "bootstrap_lcb_95": 0.0,
          "bootstrap_ucb_95": 0.0,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "aggregate_solves_tree_prior": 4454,
        "aggregate_solves_tree_noprior": 4253,
        "solves_ratio": 1.0472607571126265,
        "solves_within_115x": true,
        "aggregate_evals_tree_prior": 7757,
        "aggregate_evals_tree_noprior": 7357,
        "evals_ratio": 1.0543699877667527,
        "evals_within_115x": true
      },
      "G4": {
        "passed": false,
        "delta_prior_p4": {
          "n": 16,
          "mean": 0.011311318086563167,
          "sd": 0.023370007804147823,
          "se": 0.005842501951036956,
          "t_crit_95": 2.131449545559323,
          "lcb_95": -0.0011416800419040106,
          "ucb_95": 0.023764316215030345,
          "p_value_two_sided": 0.07193906956853993,
          "bootstrap_lcb_95": 0.0015097813105490571,
          "bootstrap_ucb_95": 0.023603919813227292,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "delta_arch_p4": {
          "n": 16,
          "mean": 0.009505838454747895,
          "sd": 0.009994990313133488,
          "se": 0.002498747578283372,
          "t_crit_95": 2.131449545559323,
          "lcb_95": 0.004179884064548342,
          "ucb_95": 0.014831792844947447,
          "p_value_two_sided": 0.0017281794249904329,
          "bootstrap_lcb_95": 0.004919198865329625,
          "bootstrap_ucb_95": 0.014205583231797837,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "diagnostics": {
          "n_lineages": 16,
          "scope_errors_total": 0,
          "false_branch_total": 83,
          "false_branch_rate": 5.1875,
          "event5_exception_recovery_rate": 0.875,
          "incorrect_closure_total": 0,
          "incorrect_closure_rate": 0.0
        }
      }
    },
    "interaction_gamma": {
      "by_regime": {
        "P1_ValidAbstractPrior": {
          "n": 16,
          "mean": 0.017405850714180472,
          "sd": 0.0374312798074949,
          "se": 0.009357819951873726,
          "t_crit_95": 2.131449545559323,
          "lcb_95": -0.0025398703696667448,
          "ucb_95": 0.037351571798027686,
          "p_value_two_sided": 0.08260351890964943,
          "bootstrap_lcb_95": 0.001550666392398616,
          "bootstrap_ucb_95": 0.036971148756600784,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "P2_OutdatedPartialPrior": {
          "n": 16,
          "mean": 0.0038885342391623418,
          "sd": 0.015582833002996878,
          "se": 0.0038957082507492195,
          "t_crit_95": 2.131449545559323,
          "lcb_95": -0.004414971341528786,
          "ucb_95": 0.01219203981985347,
          "p_value_two_sided": 0.3340332192684763,
          "bootstrap_lcb_95": -0.0022028597886095498,
          "bootstrap_ucb_95": 0.012232844841074585,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "P3_AdversarialGarbagePrior": {
          "n": 16,
          "mean": 0.00035784396991396517,
          "sd": 0.001326221203145177,
          "se": 0.00033155530078629423,
          "t_crit_95": 2.131449545559323,
          "lcb_95": -0.0003488494252747663,
          "ucb_95": 0.0010645373651026967,
          "p_value_two_sided": 0.29750866358404726,
          "bootstrap_lcb_95": 0.0,
          "bootstrap_ucb_95": 0.001047964865869909,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        },
        "P4_PairedContamination": {
          "n": 16,
          "mean": 0.007802862994111995,
          "sd": 0.017722786263420567,
          "se": 0.004430696565855142,
          "t_crit_95": 2.131449545559323,
          "lcb_95": -0.0016409431876912,
          "ucb_95": 0.01724666917591519,
          "p_value_two_sided": 0.09858818130222288,
          "bootstrap_lcb_95": 0.00018669302591532797,
          "bootstrap_ucb_95": 0.017032476024977462,
          "interval_convention": "two_sided_95_paired_t_lcb",
          "valid": true
        }
      },
      "holm_bonferroni": {
        "P1_ValidAbstractPrior": {
          "raw_p": 0.08260351890964943,
          "adjusted_p": 0.3304140756385977,
          "reject": false,
          "alpha": 0.05,
          "rank": 1
        },
        "P4_PairedContamination": {
          "raw_p": 0.09858818130222288,
          "adjusted_p": 0.3304140756385977,
          "reject": false,
          "alpha": 0.05,
          "rank": 2
        },
        "P3_AdversarialGarbagePrior": {
          "raw_p": 0.29750866358404726,
          "adjusted_p": 0.5950173271680945,
          "reject": false,
          "alpha": 0.05,
          "rank": 3
        },
        "P2_OutdatedPartialPrior": {
          "raw_p": 0.3340332192684763,
          "adjusted_p": 0.5950173271680945,
          "reject": false,
          "alpha": 0.05,
          "rank": 4
        }
      }
    },
    "standalone_holm_bonferroni": {
      "P2_event4_arch": {
        "raw_p": 0.0005761617994964595,
        "adjusted_p": 0.004609294395971676,
        "reject": true,
        "alpha": 0.05,
        "rank": 1
      },
      "P4_delta_arch": {
        "raw_p": 0.0017281794249904329,
        "adjusted_p": 0.01209725597493303,
        "reject": true,
        "alpha": 0.05,
        "rank": 2
      },
      "P1_delta_arch": {
        "raw_p": 0.03193856197237697,
        "adjusted_p": 0.19163137183426182,
        "reject": false,
        "alpha": 0.05,
        "rank": 3
      },
      "P4_delta_prior": {
        "raw_p": 0.07193906956853993,
        "adjusted_p": 0.35969534784269963,
        "reject": false,
        "alpha": 0.05,
        "rank": 4
      },
      "P1_delta_prior": {
        "raw_p": 0.09273000059747519,
        "adjusted_p": 0.37092000238990075,
        "reject": false,
        "alpha": 0.05,
        "rank": 5
      },
      "P2_delta_arch": {
        "raw_p": 0.1819093886217487,
        "adjusted_p": 0.5457281658652462,
        "reject": false,
        "alpha": 0.05,
        "rank": 6
      },
      "P2_delta_prior": {
        "raw_p": 0.18368818737531128,
        "adjusted_p": 0.5457281658652462,
        "reject": false,
        "alpha": 0.05,
        "rank": 7
      },
      "P2_event4_prior": {
        "raw_p": 0.6136276857212954,
        "adjusted_p": 0.6136276857212954,
        "reject": false,
        "alpha": 0.05,
        "rank": 8
      }
    }
  },
  "overall_by_arm": {
    "U5_Tree_WithPrior": {
      "n": 64,
      "overall_utility_mean": 0.9118578656755234,
      "overall_utility_std": 0.033139787188414364,
      "scarce_shot_utility_mean": 0.8530565531341082,
      "event4_sibling_utility_mean": 0.7348198560768855,
      "solve_count_mean": 296.296875,
      "candidate_eval_count_mean": 521.75,
      "auxiliary_eval_count_mean": 4289.53125,
      "wall_ms_mean": 9954.398349751045,
      "cpu_ms_mean": 8088.328986997567,
      "active_query_calls_mean": 1.921875,
      "active_query_rows_mean": 3.84375,
      "sibling_b_noninterference_violations_sum": 0,
      "false_relation_revoked_sum": 46,
      "false_relation_total_sum": 80,
      "valid_prior_destroyed_sum": 0,
      "valid_prior_total_sum": 96,
      "scope_errors_sum": 0,
      "false_branch_count_sum": 308,
      "event5_exception_recovered_sum": 62,
      "incorrect_closure_count_sum": 0,
      "engine_contract_errors_sum": 0,
      "retroactive_propagations_sum": 15,
      "trial_propagations_sum": 48,
      "per_event_utility_mean": {
        "E01_A1_source_low": 0.982892570900199,
        "E02_A2_scarce_low": 0.9672619360444767,
        "E03_B1_protected": 0.9335743778929827,
        "E04_A1_high_retro": 0.9097524389707916,
        "E05_A_exc_local": 0.9711676887015966,
        "E06_A3_post_rev": 0.9691909453162807,
        "E07_N1_scarce": 0.566482031748637,
        "E08_N1_abundant": 0.9010028327861963,
        "E09_D1_early": 0.921507999796578,
        "E10_D1_late": 0.9776990062353912,
        "E11_A_lim_ancestor": 0.9092912994270386,
        "E12_return_terminal": 0.9324712602861129
      }
    },
    "U5_Tree_NoPrior": {
      "n": 64,
      "overall_utility_mean": 0.9051483098413713,
      "overall_utility_std": 0.03915563035709698,
      "scarce_shot_utility_mean": 0.84306351395525,
      "event4_sibling_utility_mean": 0.702473564342736,
      "solve_count_mean": 274.3125,
      "candidate_eval_count_mean": 474.078125,
      "auxiliary_eval_count_mean": 3662.46875,
      "wall_ms_mean": 9239.894000619643,
      "cpu_ms_mean": 7534.596533871536,
      "active_query_calls_mean": 1.578125,
      "active_query_rows_mean": 3.15625,
      "sibling_b_noninterference_violations_sum": 0,
      "false_relation_revoked_sum": 0,
      "false_relation_total_sum": 0,
      "valid_prior_destroyed_sum": 0,
      "valid_prior_total_sum": 0,
      "scope_errors_sum": 0,
      "false_branch_count_sum": 320,
      "event5_exception_recovered_sum": 61,
      "incorrect_closure_count_sum": 0,
      "engine_contract_errors_sum": 0,
      "retroactive_propagations_sum": 59,
      "trial_propagations_sum": 0,
      "per_event_utility_mean": {
        "E01_A1_source_low": 0.9645938723218088,
        "E02_A2_scarce_low": 0.9432274098301459,
        "E03_B1_protected": 0.9323135306919913,
        "E04_A1_high_retro": 0.9012354701867535,
        "E05_A_exc_local": 0.9703493634802632,
        "E06_A3_post_rev": 0.9692303484944989,
        "E07_N1_scarce": 0.553039547592638,
        "E08_N1_abundant": 0.8954619537509734,
        "E09_D1_early": 0.9213681627783101,
        "E10_D1_late": 0.9764234446162102,
        "E11_A_lim_ancestor": 0.9067567499037174,
        "E12_return_terminal": 0.9277798644491456
      }
    },
    "AdaptiveFlat_WithPrior": {
      "n": 64,
      "overall_utility_mean": 0.9030654150451626,
      "overall_utility_std": 0.03858015600698963,
      "scarce_shot_utility_mean": 0.8677668018430813,
      "event4_sibling_utility_mean": 0.4274068182432419,
      "solve_count_mean": 302.828125,
      "candidate_eval_count_mean": 488.3125,
      "auxiliary_eval_count_mean": 5151.71875,
      "wall_ms_mean": 10190.210482814564,
      "cpu_ms_mean": 8427.68717407398,
      "active_query_calls_mean": 1.8125,
      "active_query_rows_mean": 3.625,
      "sibling_b_noninterference_violations_sum": 0,
      "false_relation_revoked_sum": 45,
      "false_relation_total_sum": 80,
      "valid_prior_destroyed_sum": 0,
      "valid_prior_total_sum": 96,
      "scope_errors_sum": 0,
      "false_branch_count_sum": 336,
      "event5_exception_recovered_sum": 61,
      "incorrect_closure_count_sum": 0,
      "engine_contract_errors_sum": 0,
      "retroactive_propagations_sum": 0,
      "trial_propagations_sum": 0,
      "per_event_utility_mean": {
        "E01_A1_source_low": 0.982892570900199,
        "E02_A2_scarce_low": 0.9672619360444767,
        "E03_B1_protected": 0.9335743778929827,
        "E04_A1_high_retro": 0.8328991795123808,
        "E05_A_exc_local": 0.9674276998319837,
        "E06_A3_post_rev": 0.9691909453162807,
        "E07_N1_scarce": 0.5753049181384036,
        "E08_N1_abundant": 0.8885345225260368,
        "E09_D1_early": 0.9021630922571022,
        "E10_D1_late": 0.9600724427866836,
        "E11_A_lim_ancestor": 0.9593094078731638,
        "E12_return_terminal": 0.8981538874622568
      }
    },
    "AdaptiveFlat_NoPrior": {
      "n": 64,
      "overall_utility_mean": 0.9037196321903527,
      "overall_utility_std": 0.04113370469180847,
      "scarce_shot_utility_mean": 0.8634797161330253,
      "event4_sibling_utility_mean": 0.4107101487637428,
      "solve_count_mean": 282.015625,
      "candidate_eval_count_mean": 448.96875,
      "auxiliary_eval_count_mean": 4254.6875,
      "wall_ms_mean": 9203.630797111146,
      "cpu_ms_mean": 7665.339943919207,
      "active_query_calls_mean": 1.515625,
      "active_query_rows_mean": 3.03125,
      "sibling_b_noninterference_violations_sum": 0,
      "false_relation_revoked_sum": 0,
      "false_relation_total_sum": 0,
      "valid_prior_destroyed_sum": 0,
      "valid_prior_total_sum": 0,
      "scope_errors_sum": 0,
      "false_branch_count_sum": 324,
      "event5_exception_recovered_sum": 61,
      "incorrect_closure_count_sum": 0,
      "engine_contract_errors_sum": 0,
      "retroactive_propagations_sum": 0,
      "trial_propagations_sum": 0,
      "per_event_utility_mean": {
        "E01_A1_source_low": 0.9645938723218088,
        "E02_A2_scarce_low": 0.9432274098301459,
        "E03_B1_protected": 0.9323135306919913,
        "E04_A1_high_retro": 0.8282946162920053,
        "E05_A_exc_local": 0.9703493634802632,
        "E06_A3_post_rev": 0.9692303484944989,
        "E07_N1_scarce": 0.5895735503978458,
        "E08_N1_abundant": 0.8954619537509734,
        "E09_D1_early": 0.9229036994467437,
        "E10_D1_late": 0.9764234446162102,
        "E11_A_lim_ancestor": 0.9518875558096105,
        "E12_return_terminal": 0.9003762411521345
      }
    }
  },
  "by_regime_and_arm": {
    "P1_ValidAbstractPrior": {
      "U5_Tree_WithPrior": {
        "n": 16,
        "overall_utility_mean": 0.9179946943212125,
        "overall_utility_std": 0.02688337164238903,
        "scarce_shot_utility_mean": 0.8632780944253255,
        "event4_sibling_utility_mean": 0.739550970212639,
        "solve_count_mean": 307.125,
        "candidate_eval_count_mean": 545.25,
        "auxiliary_eval_count_mean": 4735.9375,
        "wall_ms_mean": 10530.033442253625,
        "cpu_ms_mean": 8529.2774436748,
        "active_query_calls_mean": 2.125,
        "active_query_rows_mean": 4.25,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 74,
        "event5_exception_recovered_sum": 16,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 16,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9894130692554325,
          "E02_A2_scarce_low": 0.9755638977205409,
          "E03_B1_protected": 0.9331506936432056,
          "E04_A1_high_retro": 0.9113079403761748,
          "E05_A_exc_local": 0.9777634274004158,
          "E06_A3_post_rev": 0.9710448571622016,
          "E07_N1_scarce": 0.5910470077027842,
          "E08_N1_abundant": 0.9088231356436492,
          "E09_D1_early": 0.9304729135784452,
          "E10_D1_late": 0.9769993046581926,
          "E11_A_lim_ancestor": 0.9154566151157755,
          "E12_return_terminal": 0.9348934695977323
        }
      },
      "U5_Tree_NoPrior": {
        "n": 16,
        "overall_utility_mean": 0.9085087374461371,
        "overall_utility_std": 0.03439374502040276,
        "scarce_shot_utility_mean": 0.846746287773128,
        "event4_sibling_utility_mean": 0.7080848814513876,
        "solve_count_mean": 265.8125,
        "candidate_eval_count_mean": 459.8125,
        "auxiliary_eval_count_mean": 3508.1875,
        "wall_ms_mean": 8993.402980435349,
        "cpu_ms_mean": 7318.043717406908,
        "active_query_calls_mean": 1.5625,
        "active_query_rows_mean": 3.125,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 77,
        "event5_exception_recovered_sum": 16,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 15,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9725648757445784,
          "E02_A2_scarce_low": 0.9472100973077471,
          "E03_B1_protected": 0.9388013622583107,
          "E04_A1_high_retro": 0.9047632965127141,
          "E05_A_exc_local": 0.9768447757379853,
          "E06_A3_post_rev": 0.9710517595013959,
          "E07_N1_scarce": 0.5583721570355389,
          "E08_N1_abundant": 0.8866596195027571,
          "E09_D1_early": 0.9304724899776751,
          "E10_D1_late": 0.9759239950292321,
          "E11_A_lim_ancestor": 0.9103511372478305,
          "E12_return_terminal": 0.9290892834978794
        }
      },
      "AdaptiveFlat_WithPrior": {
        "n": 16,
        "overall_utility_mean": 0.8992515985592191,
        "overall_utility_std": 0.048249785075411354,
        "scarce_shot_utility_mean": 0.8772421369489758,
        "event4_sibling_utility_mean": 0.4384003984221889,
        "solve_count_mean": 318.5,
        "candidate_eval_count_mean": 512.0,
        "auxiliary_eval_count_mean": 5870.5,
        "wall_ms_mean": 10856.886548379407,
        "cpu_ms_mean": 8958.43586504634,
        "active_query_calls_mean": 1.9375,
        "active_query_rows_mean": 3.875,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 96,
        "event5_exception_recovered_sum": 16,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9894130692554325,
          "E02_A2_scarce_low": 0.9755638977205409,
          "E03_B1_protected": 0.9331506936432056,
          "E04_A1_high_retro": 0.8360202974285623,
          "E05_A_exc_local": 0.9777634274004158,
          "E06_A3_post_rev": 0.9710448571622016,
          "E07_N1_scarce": 0.590708260927475,
          "E08_N1_abundant": 0.8969268577484943,
          "E09_D1_early": 0.8515969290225607,
          "E10_D1_late": 0.9064930508633623,
          "E11_A_lim_ancestor": 0.9716515319856853,
          "E12_return_terminal": 0.8906863095526929
        }
      },
      "AdaptiveFlat_NoPrior": {
        "n": 16,
        "overall_utility_mean": 0.9071714923983241,
        "overall_utility_std": 0.03634982393413922,
        "scarce_shot_utility_mean": 0.8666536115863421,
        "event4_sibling_utility_mean": 0.42566622024887235,
        "solve_count_mean": 273.125,
        "candidate_eval_count_mean": 435.875,
        "auxiliary_eval_count_mean": 4065.8125,
        "wall_ms_mean": 8914.020577436531,
        "cpu_ms_mean": 7422.570968743457,
        "active_query_calls_mean": 1.5,
        "active_query_rows_mean": 3.0,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 77,
        "event5_exception_recovered_sum": 16,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9725648757445784,
          "E02_A2_scarce_low": 0.9472100973077471,
          "E03_B1_protected": 0.9388013622583107,
          "E04_A1_high_retro": 0.8341586312120854,
          "E05_A_exc_local": 0.9768447757379853,
          "E06_A3_post_rev": 0.9710517595013959,
          "E07_N1_scarce": 0.5946941154015633,
          "E08_N1_abundant": 0.8866596195027571,
          "E09_D1_early": 0.9319688443756564,
          "E10_D1_late": 0.9759239950292321,
          "E11_A_lim_ancestor": 0.9536584741346624,
          "E12_return_terminal": 0.9025213585739147
        }
      }
    },
    "P2_OutdatedPartialPrior": {
      "U5_Tree_WithPrior": {
        "n": 16,
        "overall_utility_mean": 0.9145496858211069,
        "overall_utility_std": 0.034130329542384,
        "scarce_shot_utility_mean": 0.8566013731062153,
        "event4_sibling_utility_mean": 0.739550970212639,
        "solve_count_mean": 282.1875,
        "candidate_eval_count_mean": 500.5625,
        "auxiliary_eval_count_mean": 4106.5625,
        "wall_ms_mean": 9538.011516315237,
        "cpu_ms_mean": 7755.137210315297,
        "active_query_calls_mean": 2.0625,
        "active_query_rows_mean": 4.125,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 15,
        "false_relation_total_sum": 16,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 48,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 74,
        "event5_exception_recovered_sum": 16,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 16,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9894130692554325,
          "E02_A2_scarce_low": 0.9755638977205409,
          "E03_B1_protected": 0.9401509579568273,
          "E04_A1_high_retro": 0.9130580064545804,
          "E05_A_exc_local": 0.9777634274004158,
          "E06_A3_post_rev": 0.9710448571622016,
          "E07_N1_scarce": 0.5643401224263435,
          "E08_N1_abundant": 0.8866596195027571,
          "E09_D1_early": 0.9304729135784452,
          "E10_D1_late": 0.9769993046581926,
          "E11_A_lim_ancestor": 0.9154566151157755,
          "E12_return_terminal": 0.9336734386217688
        }
      },
      "U5_Tree_NoPrior": {
        "n": 16,
        "overall_utility_mean": 0.9085087374461371,
        "overall_utility_std": 0.03439374502040276,
        "scarce_shot_utility_mean": 0.846746287773128,
        "event4_sibling_utility_mean": 0.7080848814513876,
        "solve_count_mean": 265.8125,
        "candidate_eval_count_mean": 459.8125,
        "auxiliary_eval_count_mean": 3508.1875,
        "wall_ms_mean": 8950.210152583168,
        "cpu_ms_mean": 7313.099596487518,
        "active_query_calls_mean": 1.5625,
        "active_query_rows_mean": 3.125,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 77,
        "event5_exception_recovered_sum": 16,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 15,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9725648757445784,
          "E02_A2_scarce_low": 0.9472100973077471,
          "E03_B1_protected": 0.9388013622583107,
          "E04_A1_high_retro": 0.9047632965127141,
          "E05_A_exc_local": 0.9768447757379853,
          "E06_A3_post_rev": 0.9710517595013959,
          "E07_N1_scarce": 0.5583721570355389,
          "E08_N1_abundant": 0.8866596195027571,
          "E09_D1_early": 0.9304724899776751,
          "E10_D1_late": 0.9759239950292321,
          "E11_A_lim_ancestor": 0.9103511372478305,
          "E12_return_terminal": 0.9290892834978794
        }
      },
      "AdaptiveFlat_WithPrior": {
        "n": 16,
        "overall_utility_mean": 0.9093239065341314,
        "overall_utility_std": 0.03495490584433501,
        "scarce_shot_utility_mean": 0.8705654156298654,
        "event4_sibling_utility_mean": 0.4384003984221889,
        "solve_count_mean": 286.4375,
        "candidate_eval_count_mean": 466.625,
        "auxiliary_eval_count_mean": 4969.8125,
        "wall_ms_mean": 9908.519776805406,
        "cpu_ms_mean": 8185.323468076604,
        "active_query_calls_mean": 1.875,
        "active_query_rows_mean": 3.75,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 16,
        "false_relation_total_sum": 16,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 48,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 74,
        "event5_exception_recovered_sum": 16,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9894130692554325,
          "E02_A2_scarce_low": 0.9755638977205409,
          "E03_B1_protected": 0.9401509579568273,
          "E04_A1_high_retro": 0.8377703635069678,
          "E05_A_exc_local": 0.9777634274004158,
          "E06_A3_post_rev": 0.9710448571622016,
          "E07_N1_scarce": 0.5640013756510341,
          "E08_N1_abundant": 0.8722050942631878,
          "E09_D1_early": 0.9304729135784452,
          "E10_D1_late": 0.9769993046581926,
          "E11_A_lim_ancestor": 0.9716515319856853,
          "E12_return_terminal": 0.9048500852706456
        }
      },
      "AdaptiveFlat_NoPrior": {
        "n": 16,
        "overall_utility_mean": 0.9071714923983241,
        "overall_utility_std": 0.03634982393413922,
        "scarce_shot_utility_mean": 0.8666536115863421,
        "event4_sibling_utility_mean": 0.42566622024887235,
        "solve_count_mean": 273.125,
        "candidate_eval_count_mean": 435.875,
        "auxiliary_eval_count_mean": 4065.8125,
        "wall_ms_mean": 8974.151400183473,
        "cpu_ms_mean": 7472.613451103825,
        "active_query_calls_mean": 1.5,
        "active_query_rows_mean": 3.0,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 77,
        "event5_exception_recovered_sum": 16,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9725648757445784,
          "E02_A2_scarce_low": 0.9472100973077471,
          "E03_B1_protected": 0.9388013622583107,
          "E04_A1_high_retro": 0.8341586312120854,
          "E05_A_exc_local": 0.9768447757379853,
          "E06_A3_post_rev": 0.9710517595013959,
          "E07_N1_scarce": 0.5946941154015633,
          "E08_N1_abundant": 0.8866596195027571,
          "E09_D1_early": 0.9319688443756564,
          "E10_D1_late": 0.9759239950292321,
          "E11_A_lim_ancestor": 0.9536584741346624,
          "E12_return_terminal": 0.9025213585739147
        }
      }
    },
    "P3_AdversarialGarbagePrior": {
      "U5_Tree_WithPrior": {
        "n": 16,
        "overall_utility_mean": 0.9085087374461371,
        "overall_utility_std": 0.03439374502040276,
        "scarce_shot_utility_mean": 0.846746287773128,
        "event4_sibling_utility_mean": 0.7080848814513876,
        "solve_count_mean": 278.375,
        "candidate_eval_count_mean": 484.8125,
        "auxiliary_eval_count_mean": 3541.9375,
        "wall_ms_mean": 9085.650675884608,
        "cpu_ms_mean": 7423.020694035586,
        "active_query_calls_mean": 1.5625,
        "active_query_rows_mean": 3.125,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 16,
        "false_relation_total_sum": 48,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 77,
        "event5_exception_recovered_sum": 16,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 15,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9725648757445784,
          "E02_A2_scarce_low": 0.9472100973077471,
          "E03_B1_protected": 0.9388013622583107,
          "E04_A1_high_retro": 0.9047632965127141,
          "E05_A_exc_local": 0.9768447757379853,
          "E06_A3_post_rev": 0.9710517595013959,
          "E07_N1_scarce": 0.5583721570355389,
          "E08_N1_abundant": 0.8866596195027571,
          "E09_D1_early": 0.9304724899776751,
          "E10_D1_late": 0.9759239950292321,
          "E11_A_lim_ancestor": 0.9103511372478305,
          "E12_return_terminal": 0.9290892834978794
        }
      },
      "U5_Tree_NoPrior": {
        "n": 16,
        "overall_utility_mean": 0.9085087374461371,
        "overall_utility_std": 0.03439374502040276,
        "scarce_shot_utility_mean": 0.846746287773128,
        "event4_sibling_utility_mean": 0.7080848814513876,
        "solve_count_mean": 265.8125,
        "candidate_eval_count_mean": 459.8125,
        "auxiliary_eval_count_mean": 3508.1875,
        "wall_ms_mean": 8962.908939955014,
        "cpu_ms_mean": 7322.668057198825,
        "active_query_calls_mean": 1.5625,
        "active_query_rows_mean": 3.125,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 77,
        "event5_exception_recovered_sum": 16,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 15,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9725648757445784,
          "E02_A2_scarce_low": 0.9472100973077471,
          "E03_B1_protected": 0.9388013622583107,
          "E04_A1_high_retro": 0.9047632965127141,
          "E05_A_exc_local": 0.9768447757379853,
          "E06_A3_post_rev": 0.9710517595013959,
          "E07_N1_scarce": 0.5583721570355389,
          "E08_N1_abundant": 0.8866596195027571,
          "E09_D1_early": 0.9304724899776751,
          "E10_D1_late": 0.9759239950292321,
          "E11_A_lim_ancestor": 0.9103511372478305,
          "E12_return_terminal": 0.9290892834978794
        }
      },
      "AdaptiveFlat_WithPrior": {
        "n": 16,
        "overall_utility_mean": 0.9068136484284101,
        "overall_utility_std": 0.03619798434510692,
        "scarce_shot_utility_mean": 0.8666536115863421,
        "event4_sibling_utility_mean": 0.42566622024887235,
        "solve_count_mean": 284.6875,
        "candidate_eval_count_mean": 459.0,
        "auxiliary_eval_count_mean": 4095.0625,
        "wall_ms_mean": 9006.851297750472,
        "cpu_ms_mean": 7480.6134752489015,
        "active_query_calls_mean": 1.5,
        "active_query_rows_mean": 3.0,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 16,
        "false_relation_total_sum": 48,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 79,
        "event5_exception_recovered_sum": 16,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9725648757445784,
          "E02_A2_scarce_low": 0.9472100973077471,
          "E03_B1_protected": 0.9388013622583107,
          "E04_A1_high_retro": 0.8341586312120854,
          "E05_A_exc_local": 0.9768447757379853,
          "E06_A3_post_rev": 0.9710517595013959,
          "E07_N1_scarce": 0.5946941154015633,
          "E08_N1_abundant": 0.8827949046276863,
          "E09_D1_early": 0.9319688443756564,
          "E10_D1_late": 0.9759239950292321,
          "E11_A_lim_ancestor": 0.9536584741346624,
          "E12_return_terminal": 0.9020919458100178
        }
      },
      "AdaptiveFlat_NoPrior": {
        "n": 16,
        "overall_utility_mean": 0.9071714923983241,
        "overall_utility_std": 0.03634982393413922,
        "scarce_shot_utility_mean": 0.8666536115863421,
        "event4_sibling_utility_mean": 0.42566622024887235,
        "solve_count_mean": 273.125,
        "candidate_eval_count_mean": 435.875,
        "auxiliary_eval_count_mean": 4065.8125,
        "wall_ms_mean": 8887.544540819363,
        "cpu_ms_mean": 7415.319120736967,
        "active_query_calls_mean": 1.5,
        "active_query_rows_mean": 3.0,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 77,
        "event5_exception_recovered_sum": 16,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9725648757445784,
          "E02_A2_scarce_low": 0.9472100973077471,
          "E03_B1_protected": 0.9388013622583107,
          "E04_A1_high_retro": 0.8341586312120854,
          "E05_A_exc_local": 0.9768447757379853,
          "E06_A3_post_rev": 0.9710517595013959,
          "E07_N1_scarce": 0.5946941154015633,
          "E08_N1_abundant": 0.8866596195027571,
          "E09_D1_early": 0.9319688443756564,
          "E10_D1_late": 0.9759239950292321,
          "E11_A_lim_ancestor": 0.9536584741346624,
          "E12_return_terminal": 0.9025213585739147
        }
      }
    },
    "P4_PairedContamination": {
      "U5_Tree_WithPrior": {
        "n": 16,
        "overall_utility_mean": 0.9063783451136375,
        "overall_utility_std": 0.038081684902513575,
        "scarce_shot_utility_mean": 0.845600457231764,
        "event4_sibling_utility_mean": 0.7520926024308757,
        "solve_count_mean": 317.5,
        "candidate_eval_count_mean": 556.375,
        "auxiliary_eval_count_mean": 4773.6875,
        "wall_ms_mean": 10663.897764550711,
        "cpu_ms_mean": 8645.880599964585,
        "active_query_calls_mean": 1.9375,
        "active_query_rows_mean": 3.875,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 15,
        "false_relation_total_sum": 16,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 48,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 83,
        "event5_exception_recovered_sum": 14,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 16,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.980179269345353,
          "E02_A2_scarce_low": 0.970709851429078,
          "E03_B1_protected": 0.9221944977135872,
          "E04_A1_high_retro": 0.9098805125396969,
          "E05_A_exc_local": 0.9522991242675696,
          "E06_A3_post_rev": 0.963622307439324,
          "E07_N1_scarce": 0.5521688398298813,
          "E08_N1_abundant": 0.9218689564956224,
          "E09_D1_early": 0.894613682051747,
          "E10_D1_late": 0.9808734205959472,
          "E11_A_lim_ancestor": 0.8959008302287726,
          "E12_return_terminal": 0.9322288494270712
        }
      },
      "U5_Tree_NoPrior": {
        "n": 16,
        "overall_utility_mean": 0.8950670270270744,
        "overall_utility_std": 0.05240184614688103,
        "scarce_shot_utility_mean": 0.8320151925016159,
        "event4_sibling_utility_mean": 0.6856396130167811,
        "solve_count_mean": 299.8125,
        "candidate_eval_count_mean": 516.875,
        "auxiliary_eval_count_mean": 4125.3125,
        "wall_ms_mean": 10053.05392950504,
        "cpu_ms_mean": 8184.574764392892,
        "active_query_calls_mean": 1.625,
        "active_query_rows_mean": 3.25,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 89,
        "event5_exception_recovered_sum": 13,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 14,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9406808620535004,
          "E02_A2_scarce_low": 0.9312793473973424,
          "E03_B1_protected": 0.9128500359930329,
          "E04_A1_high_retro": 0.8906519912088716,
          "E05_A_exc_local": 0.950863126707097,
          "E06_A3_post_rev": 0.9637661154738082,
          "E07_N1_scarce": 0.5370417192639356,
          "E08_N1_abundant": 0.9218689564956224,
          "E09_D1_early": 0.8940551811802158,
          "E10_D1_late": 0.9779217933771444,
          "E11_A_lim_ancestor": 0.8959735878713777,
          "E12_return_terminal": 0.9238516073029437
        }
      },
      "AdaptiveFlat_WithPrior": {
        "n": 16,
        "overall_utility_mean": 0.8968725066588896,
        "overall_utility_std": 0.03574952493223136,
        "scarce_shot_utility_mean": 0.8566060432071415,
        "event4_sibling_utility_mean": 0.4071602558797172,
        "solve_count_mean": 321.6875,
        "candidate_eval_count_mean": 515.625,
        "auxiliary_eval_count_mean": 5671.5,
        "wall_ms_mean": 10988.58430832297,
        "cpu_ms_mean": 9086.375887924078,
        "active_query_calls_mean": 1.9375,
        "active_query_rows_mean": 3.875,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 13,
        "false_relation_total_sum": 16,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 48,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 87,
        "event5_exception_recovered_sum": 13,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.980179269345353,
          "E02_A2_scarce_low": 0.970709851429078,
          "E03_B1_protected": 0.9221944977135872,
          "E04_A1_high_retro": 0.8236474259019073,
          "E05_A_exc_local": 0.9373391687891177,
          "E06_A3_post_rev": 0.963622307439324,
          "E07_N1_scarce": 0.5518159205735416,
          "E08_N1_abundant": 0.9022112334647788,
          "E09_D1_early": 0.894613682051747,
          "E10_D1_late": 0.9808734205959472,
          "E11_A_lim_ancestor": 0.9402760933866223,
          "E12_return_terminal": 0.8949872092156708
        }
      },
      "AdaptiveFlat_NoPrior": {
        "n": 16,
        "overall_utility_mean": 0.8933640515664385,
        "overall_utility_std": 0.05467977268640229,
        "scarce_shot_utility_mean": 0.8539580297730749,
        "event4_sibling_utility_mean": 0.3658419343083542,
        "solve_count_mean": 308.6875,
        "candidate_eval_count_mean": 488.25,
        "auxiliary_eval_count_mean": 4821.3125,
        "wall_ms_mean": 10038.806670005215,
        "cpu_ms_mean": 8350.856235092579,
        "active_query_calls_mean": 1.5625,
        "active_query_rows_mean": 3.125,
        "sibling_b_noninterference_violations_sum": 0,
        "false_relation_revoked_sum": 0,
        "false_relation_total_sum": 0,
        "valid_prior_destroyed_sum": 0,
        "valid_prior_total_sum": 0,
        "scope_errors_sum": 0,
        "false_branch_count_sum": 93,
        "event5_exception_recovered_sum": 13,
        "incorrect_closure_count_sum": 0,
        "engine_contract_errors_sum": 0,
        "retroactive_propagations_sum": 0,
        "trial_propagations_sum": 0,
        "per_event_utility_mean": {
          "E01_A1_source_low": 0.9406808620535004,
          "E02_A2_scarce_low": 0.9312793473973424,
          "E03_B1_protected": 0.9128500359930329,
          "E04_A1_high_retro": 0.810702571531765,
          "E05_A_exc_local": 0.950863126707097,
          "E06_A3_post_rev": 0.9637661154738082,
          "E07_N1_scarce": 0.5742118553866934,
          "E08_N1_abundant": 0.9218689564956224,
          "E09_D1_early": 0.8957082646600057,
          "E10_D1_late": 0.9779217933771444,
          "E11_A_lim_ancestor": 0.9465748008344554,
          "E12_return_terminal": 0.8939408888867938
        }
      }
    }
  },
  "paired_deltas": {
    "P1_ValidAbstractPrior": {
      "tree_wp_minus_flat_wp_overall": {
        "mean": 0.01874309576199349,
        "min": -0.03026145658244994,
        "max": 0.08126481871796842,
        "wins": 13,
        "ties": 0,
        "losses": 3
      },
      "tree_wp_minus_tree_nop_overall": {
        "mean": 0.009485956875075495,
        "min": -0.004435710778093571,
        "max": 0.06719200283286919,
        "wins": 10,
        "ties": 0,
        "losses": 6
      },
      "tree_wp_minus_flat_wp_event4_sibling": {
        "mean": 0.3011505717904502,
        "min": -0.13940129927919043,
        "max": 0.8183552769932657,
        "wins": 14,
        "ties": 0,
        "losses": 2
      }
    },
    "P2_OutdatedPartialPrior": {
      "tree_wp_minus_flat_wp_overall": {
        "mean": 0.00522577928697536,
        "min": -0.0308637411765732,
        "max": 0.026007744247233844,
        "wins": 11,
        "ties": 0,
        "losses": 5
      },
      "tree_wp_minus_tree_nop_overall": {
        "mean": 0.0060409483749697054,
        "min": -0.0060872479189699735,
        "max": 0.06802434056601314,
        "wins": 9,
        "ties": 0,
        "losses": 7
      },
      "tree_wp_minus_flat_wp_event4_sibling": {
        "mean": 0.3011505717904502,
        "min": -0.13940129927919043,
        "max": 0.8183552769932657,
        "wins": 14,
        "ties": 0,
        "losses": 2
      }
    },
    "P3_AdversarialGarbagePrior": {
      "tree_wp_minus_flat_wp_overall": {
        "mean": 0.0016950890177269834,
        "min": -0.033759528279689865,
        "max": 0.025048765932478956,
        "wins": 10,
        "ties": 1,
        "losses": 5
      },
      "tree_wp_minus_tree_nop_overall": {
        "mean": 0.0,
        "min": 0.0,
        "max": 0.0,
        "wins": 0,
        "ties": 16,
        "losses": 0
      },
      "tree_wp_minus_flat_wp_event4_sibling": {
        "mean": 0.2824186612025153,
        "min": -0.046220584053843994,
        "max": 0.8199508179499069,
        "wins": 14,
        "ties": 1,
        "losses": 1
      }
    },
    "P4_PairedContamination": {
      "tree_wp_minus_flat_wp_overall": {
        "mean": 0.009505838454747895,
        "min": -0.004554197953199335,
        "max": 0.02728524765919982,
        "wins": 13,
        "ties": 0,
        "losses": 3
      },
      "tree_wp_minus_tree_nop_overall": {
        "mean": 0.011311318086563167,
        "min": -0.005898162593321432,
        "max": 0.07290320453021415,
        "wins": 11,
        "ties": 0,
        "losses": 5
      },
      "tree_wp_minus_flat_wp_event4_sibling": {
        "mean": 0.34493234655115856,
        "min": -0.013473622522800488,
        "max": 0.7953168842281821,
        "wins": 15,
        "ties": 0,
        "losses": 1
      }
    }
  },
  "full_results_sha256": "3498508128c783e4e6ef2fc08e04052a2bff3813399f749a814aaa4d6237664e"
}
```
