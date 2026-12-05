# Neon Mandatory Surgical Fix Contract — Hegel Machine U5 Phase-1 Post-Audit Hardening

- **Project Root**: `/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine`
- **Base Commit**: `59060ea0d` (branch `paper2/hegel-u5-tree-duality`)
- **Source Audit**: `workflow/03_diagnosis/batch_003_r3_u5_phase1_implementation_and_g0/02_codex_audit.md`
- **HARD SCOPE CONSTRAINTS (MANDATORY)**:
  1. **Allowed File Whitelist ONLY**:
     - `src/hegel_machine/u5/u5_coding_and_eb.py`
     - `src/hegel_machine/u5/u5_prior_quarantine.py`
     - `src/hegel_machine/u5/u5_benchmark_worlds.py`
     - `src/hegel_machine/u5/u5_gate_evaluator.py`
     - `src/hegel_machine/u5/u5_shared_proposer.py`
     - `src/hegel_machine/u5/u5_adaptive_flat.py`
     - `src/hegel_machine/u5/u5_tree_engine.py`
     - `scripts/run_u5_g0_receipts.py`
     - `tests/test_u5_foundation_g0.py`
     - `tests/test_u5_engines_g0.py`
  2. **HARD BAN**: Do NOT touch `workflow/ROADMAP.md`, `u5_manifest.py` core thresholds/gates, or ANY sealed U4 file (`m11_*`, `m12_*`, `u4_*`, `tests/test_u4_*`). Do NOT weaken `AdaptiveFlat_WithPrior` or invent off-roadmap requirements. Do NOT run `u5dev` or `u5conf` performance sweeps.

## Exact Approved Defects to Fix (All 4 P0s + All 6 P1s + All 3 AdaptiveFlat Fairness Fixes)

### P0 Fixes (Mandatory)
1. **P0-1 (`R2-P0-01` / `R2-P1-01` Complete Bitstream Reconstruction & Decode-Based Execution)**:
   - Encode EVERY piece of state executed by both predictors in the wire bitstream (`u5_coding_and_eb.py` + `u5_shared_proposer.py` + `u5_adaptive_flat.py` + `u5_tree_engine.py`):
     * Include explicit `role_perm` (variable role mapping) on every binding/branch;
     * Include ALL local gauge/frozen parameters (e.g. `loc_s`, `loc_a`, `loc_c`) and residual `local_ast` + residual params cleanly in the canonical wire IR;
     * Preserve exact overlapping-branch precedence order (do NOT sort bindings in a way that permutes precedence among overlapping branches on the same domain);
     * Execute predictions, scoring, and assessment strictly from the **decoded** wire IR (`decode_model_state(encode_model_state(ir, prior_pkg), prior_pkg)`), and ensure canonical tie-break sorting of `shared_defs` is 100% deterministic even on ties (no input-order dependence!).
   - Fix Flat's residual materialization (`u5_adaptive_flat.py:1195`) so residuals selected at Event 4 are genuinely serialized (never `local_ast=None`) and charged identically to Tree!
2. **P0-2 (`P0-06` Enforce Quarantine Authority & Exact Receipt Matching)**:
   - In BOTH `u5_adaptive_flat.py` and `u5_tree_engine.py`:
     * NEVER set `certified_closure=True` unless the underlying registry instance genuinely has `has_closure_authority(key) == True` (verified with receipt & support floor `n_target >= max(k_free + 2, 4)`) OR is an established non-prior verified incumbent;
     * NEVER commit a prior-backed candidate before assessment, and NEVER source a donor from live tables without checking `has_donor_authority(key)` (or verified non-prior concept status);
     * Preserve exact `(template_id, version)` identity during live lookup (do NOT resolve merely by first matching `template_id`).
   - In `u5_prior_quarantine.py`:
     * `promote_to_verified(key, receipt)` MUST cryptographically verify that `receipt.evidence_receipt_sha256` matches the exact frozen `params_decoded` digest of the grounded instance `record` (so a receipt generated for `p=1` is REJECTED if replayed against a re-grounded `p=9` instance under the same key!).
3. **P0-3 (`P0-01` Purge All Private Generator Metadata from Proposer Payload)**:
   - In `u5_benchmark_worlds.py` & `u5_shared_proposer.py`:
     * Replace `package_id` containing suite/lineage index with an opaque neutral hash/ID (cannot derive seed!);
     * Remove the true generator column permutation from `PriorRelationIR` (use neutral `(0, 1)` default or explicitly neutral candidate permutation uncorrelated with private truth!);
     * Replace Event-12 evidence IDs containing private `a1`/`b1` slot names with strictly neutral `ev_<step>_<idx>` / `d_XX` IDs!
     * Assert zero private metadata in `tests/test_u5_engines_g0.py`.
4. **P0-4 (`R2-P1-06` Strict Fixed-Cohort & Denominator Validation in Gate Evaluator)**:
   - In `u5_gate_evaluator.py`:
     * Enforce exact expected cohort size (`expected_n = 32` for confirmation, `16` for dev, or explicitly passed required `expected_n >= 8`) with **ZERO silent lineage dropping** and **ALL 4 primary arms present on EVERY lineage** (missing arms/lineages return `FAIL` with clear error reason, never silently intersect to 2 pairs!);
     * Require non-zero eligible denominators for G2 false-wormhole revocation and valid-prior destruction checks (zero eligible valid priors returns `FAIL` / `INVALID_DENOMINATOR`, never `0%` destruction = pass!).
     * Fix G3 `1.15x` aggregate resource comparison to exact integer/rational arithmetic (`100 * sum_prior <= 115 * sum_noprior`) so the exact legal boundary `115/100` passes cleanly!

### P1 Fixes (Mandatory)
5. **P1-1 (`R2-P1-01` Numerically Exact Extreme Huber Tails & CDF)**:
   - In `u5_coding_and_eb.py`: compute `z_lo, z_hi` via `z_mid = (y_obs - y_pred)/s_o`, `dz = 0.5 * bin_width / s_o`, using exact analytic exponential-tail log-bin probability `log(exp(-delta*(|z_mid| - dz)) - exp(-delta*(|z_mid| + dz)))` = `-delta*|z_mid| + log(2*sinh(delta*dz))` (with `log1p`/`expm1` stability for tiny `delta*dz`) whenever `|z_mid| - dz >= delta`! Eliminates float cancellation at `y=1e12` and overflow at `y=1e306`! Make `huber_cdf(-inf) == 0.0` and `huber_cdf(+inf) == 1.0` cleanly. Remove any density-times-width tail fallback in `u5_shared_proposer.py`.
6. **P1-2 (`R2-P1-02` EB Failed-Mode Rejection, Exact Analytic Prior Curvature & Transitive Provenance)**:
   - In `u5_coding_and_eb.py`: reject any `rho` candidate where `not fit.success` (cannot be accepted as a valid Laplace mode!); compute data-NLL Hessian by finite-differencing ONLY the data Huber NLL and adding the **exact analytic prior Hessian** `(1/sigma0^2) I + rho * R^T R` so known prior curvature is NEVER lost to float cancellation in large-residual regimes!
   - In `u5_adaptive_flat.py` and `u5_tree_engine.py`: propagate the **full transitive union** `source_provenance_ids | target_evidence_ids` whenever registering/updating a derived donor posterior in both registry and live donor tables, and enforce transitive overlap rejection in live donor transfer too!
7. **P1-3 (`R2-P1-03` Strictly Covariate/Index-Only Holdout Split BEFORE Cache & Mode-A Bank)**:
   - In `u5_shared_proposer.py`, `u5_adaptive_flat.py`, `u5_tree_engine.py`, and `test_u5_engines_g0.py`:
     * Make internal train/assessment split depend **ONLY on row index / covariate `x_mat`** (ZERO dependence on `y_vec`!);
     * Execute the split **BEFORE** cache reuse checks and **BEFORE** Mode-A common candidate bank construction/fitting so held-out assessment rows NEVER influence fitting, cache selection, or bank creation!
8. **P1-4 (`R2-P1-04` True AST-Derived Fragment Parameter Count)**:
   - In `u5_shared_proposer.py`: compute `new_param_count` directly from the actual free AST parameter coordinates introduced by the new fragment (never trust a caller's declared `new_param_count=0` when the AST introduces 7 free coordinates!).
9. **P1-5 (`R2-P1-05` Strict Hard Budget Enforcement & Single 3-Bit EB Charge)**:
   - In `u5_coding_and_eb.py`: enforce strict `nfev <= budget.max_nfev_per_solve` inside the objective wrapper (raising/terminating cleanly before exceeding `250` calls!);
   - In `u5_adaptive_flat.py` and `u5_tree_engine.py`: check remaining `eval_count`/`solve_count`/`verify_count` BEFORE every scoring/EB call and strictly honor `budget_exhausted` fallback (`keep_best_valid_incumbent_or_abstain` — never perform uncharged MDL evaluations or install an uncharged fresh model after exhaustion!); remove the duplicate 3-bit EB surcharge (since 3 bits are already encoded in the model bitstream!).
10. **P1-6 (Full 164 U4 Seeds Disjointness Check)**:
    - In `u5_benchmark_worlds.py`: expand ALL 164 sealed U4 seeds (including the 48 scale-offset seeds!) in `verify_u5_seed_and_digest_disjointness()`.

### Mandatory `AdaptiveFlat_WithPrior` Parity Fixes (Eliminate ALL 3 Flat Handicaps!)
11. **Fix ALL 3 Concrete Handicaps in `u5_adaptive_flat.py`**:
    - Allow `AdaptiveFlat` to mint an upgraded reusable shared concept when a candidate refines/extends an existing donor (exact parity with `U5TreeEngine`!);
    - Preserve `relation_id` on direct gauge and EB transfers identically to `U5TreeEngine`;
    - Wire real validated archived-domain retrieval on returning/reemergence episodes (matching `U4MemoryArchiveState`'s real capability — do NOT skip saved historical domain models while counting retrieval attempts!).
    - Also inspect `u5_tree_engine.py`'s Event-4 retroactive propagation to make sure gauge-scaled thresholds/parameters are mapped cleanly (no unintended coordinate bug when propagating an upgraded concept to a gauge-shifted sibling), strictly using public sibling gauge parameters (zero oracle leakage!).

## Mandatory Verification & Regression Hardening
1. Add explicit regression tests in `tests/test_u5_foundation_g0.py` and `tests/test_u5_engines_g0.py` reproducing EVERY SINGLE defect above (P0-1..4, P1-1..6, and Flat parity)!
2. Run BOTH:
   - `PYTHONPATH=src:scripts python3 -m pytest -q tests/test_u5_foundation_g0.py tests/test_u5_engines_g0.py tests/test_u4_core_contracts.py tests/test_u4_benchmark_worlds.py`
   - `PYTHONPATH=src:scripts python3 scripts/run_u5_g0_receipts.py`
3. Verify `git diff --name-only exp/hegel-u4-perf-t2400` touches ZERO sealed U4 files, and report exact changed files, test counts, and updated `g0_receipts.json` summary back to Neon!
