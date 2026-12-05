# Neon Surgical Fix Harness — Round 4 Finite Phase-1 Closure Pass (`R3-P1-01..07`)

- **Project Root**: `/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine`
- **Branch**: `paper2/hegel-u5-tree-duality` (merge-base `48a8a5bf59c8d9ceeb5abc5b564d621de7e40fe2`)
- **Authoritative Spec & Audit Sources** (read before editing):
  - `workflow/ROADMAP.md`
  - `workflow/03_diagnosis/batch_003_r3_u5_phase1_implementation_and_g0/03_web_diagnosis.md` (`6 Pro` Max audit)
  - `workflow/03_diagnosis/batch_003_r3_u5_phase1_implementation_and_g0/04_triage_decision.md` (Neon triage)
- **Strict Allowed File Scope (Whitelist)**:
  - `src/hegel_machine/u5/__init__.py`
  - `src/hegel_machine/u5/u5_manifest.py`
  - `src/hegel_machine/u5/u5_coding_and_eb.py`
  - `src/hegel_machine/u5/u5_prior_quarantine.py`
  - `src/hegel_machine/u5/u5_benchmark_worlds.py`
  - `src/hegel_machine/u5/u5_shared_proposer.py`
  - `src/hegel_machine/u5/u5_adaptive_flat.py`
  - `src/hegel_machine/u5/u5_tree_engine.py`
  - `src/hegel_machine/u5/u5_gate_evaluator.py`
  - `src/hegel_machine/u5/u5_runner.py` (NEW — locked stream-to-gate runner & record builder)
  - `scripts/run_u5_g0_receipts.py`
  - `tests/test_u5_foundation_g0.py`
  - `tests/test_u5_engines_g0.py`
- **HARD BANS**:
  1. Do **NOT** modify ANY sealed Paper-1 U4 file (`m11_*`, `m12_*`, `u4_*`, `test_u4_*`).
  2. Do **NOT** run `u5dev` (16-lineage) or `u5conf` (32-lineage) performance sweeps (`performance_sweeps_executed` must remain `False`).
  3. Do **NOT** change frozen seeds (`20610000+` / `20650000+`), G1–G4 statistical thresholds, or grammar depth/term/param limits (`depth<=4, terms<=5, new_params<=6, expanded_params<=12`).
  4. Do **NOT** weaken `AdaptiveFlat_WithPrior`, do **NOT** use `math.isclose` in `_encode_model_scalar` or `authorize_prior_candidate`/`closure_authorized` (must preserve exact 1-ULP `nextafter` fault rejection!), and do **NOT** commit/push git (Neon inspects diff & commits).

---

## Exact Specifications for All 7 Bounded Items (`R3-P1-01..07`)

### 1. `R3-P1-01` — Option B: Explicit Trial-Prediction vs Target-Authority Capability Split (Symmetric Tree & Flat)
Implement `6 Pro` Section 3 (A–F) completely:
- **A. Preserve identity & provenance**: Never erase `template_id`/`template_version` or copy a source receipt into a target domain's authority slot. Keep source donor key (`donor_prior_key`), source receipt SHA (`donor_receipt_sha256`), scope, and transitive provenance. Always verify donor authority AND disjointness (`donor_provenance_ids & target_ev_ids == empty`) AND that the target `PriorInstanceKey` is NOT retired.
- **B. Explicit capability split**:
  - Raw registered unverified external prior (`quarantined_prior`, no verified source donor): **still strictly forbidden** from deploying without target assessment (`n >= 16`).
  - Scarce-target (`len(assess_y) < 2`, i.e., `n < 16`) hypothesis transferred from an eligible verified source donor (`donor_has_authority == True` AND disjoint provenance AND target key not retired):
    - May deploy symmetrically in BOTH `U5TreeEngine` and `AdaptiveFlatEngine` with explicit metadata on the branch/node:
      - `permission_state = "trial_grounded"` (versus `"verified_active"` for assessed priors and `"learned_non_prior"` for non-prior fitted models — explicitly distinguish non-prior training-fit models from held-out-receipt-verified priors!)
      - `target_authority = False`
      - `certified_closure = False`
      - Record `registry.ground_trial(...)` (`s_c="trial_grounded"`, `a_c=0`, `assessment_receipt=None`).
    - **Prediction readers (`predict_domain_detailed` in BOTH Flat and Tree)**:
      - Allow `status="valid"` with `certified_closure=False` when a prior branch has `permission_state == "trial_grounded"` AND `target_authority is False` AND the target key is NOT retired AND its source donor still holds valid donor authority (`donor_has_authority`) AND its `prior_execution_sha256 == branch_execution_digest(branch)` AND the target registry record is `trial_grounded` with matching `frozen_params_decoded`!
      - Still abstain on any raw unverified prior, any tampered params/execution digest, or any retired target key.
    - **Strict Authority Denial for `trial_grounded`**:
      - `has_incumbent` in `step` MUST require `target_authority` (`prior_branch_has_authority` for prior branches) — so a `trial_grounded` branch NEVER triggers the verified-incumbent `cache_reuse` shortcut and is NEVER a protected incumbent fallback!
      - `trial_grounded` branches NEVER acquire `donor_has_authority`, NEVER get `certified_closure=True`, and NEVER qualify for `archived_reemergence_reuse`!
- **C. `PriorHeritageRegistry` (`u5_prior_quarantine.py`)**:
  - In `_resolve_verified_record(key, receipt_sha256)`: if `cur = self._instances.get(key)` currently has `cur.s_c in ("retired", "unsupported")` OR (`cur.s_c == "verified_active" and cur.a_c == 0`), return `None`! (So `set_structural_activation(key, 0)` cleanly revokes usable authority even across `_verified_receipts`.)
  - Ensure `prior_branch_has_authority` returns `False` immediately if `branch.get("permission_state") == "trial_grounded"` or `branch.get("target_authority") is False` (so a trial branch can never inherit target authority through an old receipt!).
- **D. Separate `WormholeEdge` status (`"trial_link"` vs `"validated"`) in `u5_tree_engine.py`**:
  - Installing a `trial_grounded` (`target_authority == False`) transferred branch creates `WormholeEdge(..., status="trial_link")` (NOT `"validated"`!).
  - Installing a verified/authorized target branch creates `WormholeEdge(..., status="validated")`.
  - In `_propagate_sublated_concept_across_blanket`:
    - When updating a sibling via a `"validated"` edge with valid target assessment (or established non-prior), keep it in `self.retroactive_propagations` (certified/validated propagation).
    - When updating a sibling via a `"trial_link"` edge on scarce data (`len(assess_y) < 2`), allow an explicit uncertified trial predictive update (`permission_state="trial_grounded"`, `target_authority=False`, `certified_closure=False`, edge remains `status="trial_link"`), charge all refits/evals normally, log it separately in `self.trial_propagations` (NOT counted in `self.retroactive_propagations`!), and NEVER remove unrelated siblings from `protected_domains`!
- **E. Preserve sample & assessment floors**: Keep `n_target >= max(k_free + 2, 4)` and `assessment_min_batch_rows = 16` for certified closure (no 4-point holdout/CV shortcuts!).
- **F. Mandatory Positive Revision + Protected Noninterference G0 Fixture**: Add a deterministic positive prior-derived sibling propagation test (with a legitimate `>= 16`-row sibling receiving a real certified update + a protected unrelated sibling verifying zero execution-closure drift + a separate uncertified `trial_link` case) in `tests/test_u5_engines_g0.py` and `scripts/run_u5_g0_receipts.py`!

### 2. `R3-P1-02` — Make ALL 6 P1 Valid-Prior Templates (and ALL P2/P3/P4 Templates) Reachable Under Unchanged `depth <= 4` Grammar
- In `u5_benchmark_worlds.py` (`_generic_prior_templates`), rewrite the 3 depth-violating P1 templates by absorbing unary `neg(...)` into signed parameters (bump their `version` from `1` -> `2`, update `expression`, `body_ast`, and `parameter_bounds` consistently):
  1. `tpl_quad_hinge_modifier` (`version=2`): `p0*pos_part(x0 + p1)^2` -> `("mul", ("param", 0), ("square", ("pos_part", ("add", ("var", 0), ("param", 1)))))` (max additive-term depth = 4 <= 4).
  2. `tpl_local_exc_modifier` (`version=2`): `p0*pos_part(x1 + p1)*x0^2` -> `("mul", ("param", 0), ("mul", ("pos_part", ("add", ("var", 1), ("param", 1))), ("square", ("var", 0))))` (max additive-term depth = 4 <= 4).
  3. `tpl_damped_wave_family` (`version=2`): `p0*sin(p1*x0)*exp(p2*x0) + p3*x1 + p4` -> `("add", ("add", ("mul", ("param", 0), ("mul", ("sin", ("mul", ("param", 1), ("var", 0))), ("exp", ("mul", ("param", 2), ("var", 0))))), ("mul", ("param", 3), ("var", 1))), ("param", 4))` (max additive-term depth = 4 <= 4).
- Check `tpl_lin_hinge_qdiag_modifier` and P3 templates too so **100%** of templates in ALL 4 regimes (`P1`, `P2`, `P3`, `P4`) have max additive-term depth `<= 4` AND survive `enumerate_generic_grammar_skeletons` (including modifier composition for `<= 3`-param templates) with **ZERO** `U5ProposerProtocolError` skips!
- Update `u5_shared_proposer.py` generic data-driven inits for modifier templates if needed (e.g., negative quantile init `-u_q_med` for additive hinge shift `p1` when `add(var, param)` has no `neg`, zero magic constants!).
- Add a mandatory **G0 package-to-proposer reachability check** in `scripts/run_u5_g0_receipts.py` AND `tests/test_u5_engines_g0.py` verifying 100% of declared templates in `P1`, `P2`, `P3`, and `P4` are actually produced by `enumerate_generic_grammar_skeletons`!

### 3. `R3-P1-03` — Single Canonical Integer-Tick Lattice (Zero Accidental 64-Bit Escapes, Preserving 1-ULP Fault Detection)
- In `u5_coding_and_eb.py`:
  - Implement canonical integer-tick conversion using `decimal.Decimal` (exact decimal arithmetic -> nearest binary64 float):
    ```python
    def canonical_tick_value(tick: int, step: float) -> float:
        if tick == 0:
            return 0.0
        return float(Decimal(int(tick)) * Decimal(str(step)))
    ```
  - Update `_bin_representative(idx, lo, hi, n_bins, step)` so that whenever `lo` lies on the integer-tick lattice (`lo == canonical_tick_value(round(lo / step), step)`), bin `idx` computes `tick = round(lo / step) + idx` and returns `canonical_tick_value(tick, step)` (bounded by `hi` at `idx == n_bins - 1`, and returning exact `0.0` never `-0.0`).
  - Update `quantize_guard_threshold` (`u5_shared_proposer.py`) to return `quantize_param(val, bounds, step=step)[1]` directly (NO divergent `round(..., 8)`!).
  - Do **NOT** use `isclose` in `_encode_model_scalar`, `authorize_prior_candidate`, or `closure_authorized`: exact `value == representative` and exact `_exact_guard_clauses` must remain intact so deliberate 1-ULP `nextafter` faults are STILL caught!
  - Add regression tests verifying `quantize_param(1.234, (-5.0, 5.0), 0.001)[1] == quantize_param(1.234, (-20.0, 20.0), 0.001)[1] == 1.234`, scalar bit-length of `1.234` on `(-20, 20)` is **16 bits** (NOT 80), and scalar bit-length of quantized guard `0.17` on `(-20, 20)` is **12 bits** (NOT 76), while `math.nextafter(1.234, 2.0)` still takes 80 bits (escape)!

### 4. `R3-P1-04` — Fixed Predeclared Measurement Bin Partition (`k = floor(y / bin_width)`) in Huber & Gaussian NLL
- Add `DATA_BIN_CONVENTION: str = "fixed_floor_partition"` to `u5_manifest.py` and include `"data_bin_convention": DATA_BIN_CONVENTION` in `manifest_dict()`.
- In `u5_coding_and_eb.py` (`huber_bin_log_prob_nats`):
  - Map raw `y_obs` onto the fixed partition `k_idx = np.floor(yo / bin_width)`, bin interval `[k_idx * bin_width, (k_idx + 1) * bin_width]`, canonical midpoint `y_bin_mid = (k_idx + 0.5) * bin_width`, half-width `dz = 0.5 * bin_width / s_o`, `z_mid = (y_bin_mid - yp) / s_o`.
  - Keep ALL extreme-tail stability (`1e12`, `1e306`, `tail_start >= delta`) intact!
  - Verify `gaussian_mixture_bin_nll_bits` uses the exact same `k_idx = np.floor(yo / bin_width)` fixed partition and handles extreme tails cleanly.
  - Add same-bin/same-code regression test (`y1 = 1.000001`, `y2 = 1.000099`, `bin_width = 1e-4`, `s = 0.024`, `y_hat = 0` -> exact `0.0` bit difference for BOTH Huber and Gaussian mixture!) while keeping normalization sum-to-1 and `1e306` tail tests passing!

### 5. `R3-P1-05` — Propagate Exact Conditional Robust Posterior Curvature into Both Engines (Remove Unweighted Gauss-Newton)
- In `u5_coding_and_eb.py`:
  - Add optional `ledger: U5ResourceLedger | None = None` to `estimate_posterior_prec_sqrt` and `_central_diff_hessian` so every central-difference call increments `ledger.auxiliary_eval_count`.
- In `u5_adaptive_flat.py` and `u5_tree_engine.py`:
  - Replace unweighted Gauss-Newton `estimate_source_precision_sqrt` with `estimate_conditional_robust_source_prec_sqrt(eval_fn, x_mat, y_vec, params, param_names, bounds, s_o, *, ledger=None)` that calls `u5_coding_and_eb.estimate_posterior_prec_sqrt(...)` on the actual `(x_mat, y_vec)` at fixed gauges!
    - Return `(r_mat, diag)` — if Laplace curvature is invalid (`boundary_mode`, `non_positive_definite_hessian`, `ill_conditioned_hessian`, etc.), return `(None, diag)` (NEVER fabricate unweighted Gauss-Newton!).
    - Keep `run_eb_rho_selection` returning `(selected_rho, params_decoded, fallback_reason_or_diag)` backward-compatible with existing monkeypatches, AND retain & propagate `eb_res.posterior_prec_sqrt` + validity/fallback diagnostics directly (e.g., via `run_eb_rho_selection_full` called by engines when `run_eb_rho_selection` is not monkeypatched, OR storing `last_eb_result` / returning `posterior_prec_sqrt` cleanly while preserving existing `monkeypatch.setattr(..., "run_eb_rho_selection", ...)` tests!). Specifically: keep `run_eb_rho_selection` returning `(rho, params, reason)` AND add an internal helper or have `select_empirical_bayes_rho`'s `posterior_prec_sqrt` returned cleanly — e.g., if `run_eb_rho_selection` returns a 3-tuple (monkeypatch), fall back to `estimate_conditional_robust_source_prec_sqrt(..., x_train, y_train, ...)` using the actual robust curvature (NEVER unweighted Gauss-Newton!), and when unpatched, propagate `eb_res.posterior_prec_sqrt` directly!
  - Document explicitly on concepts/branches that shared-shape `prior_precision_sqrt` computed with fixed gauges is **conditional robust posterior precision** (`precision_kind = "conditional_robust_posterior"` or `"eb_joint_robust_posterior"`), with `precision_valid: bool` and `precision_fallback_reason: str | None`.
  - Add `6 Pro`'s exact contaminated outlier unit test: `f(x) = theta`, `y = (-10, -10, 10, 10)`, `s = 0.024`, `sigma0 = 5.0` -> `R^T R == 0.04` (within `1e-5`), NOT `6944.48`!

### 6. `R3-P1-06` — Lock Production Cohort Sizes & Connect Real Stream-to-Gate Runner `u5_runner.py`
- In `u5_gate_evaluator.py`:
  - Lock production cohort sizes strictly to `manifest_n = U5_SUITE_SEEDS[suite]["n_lineages"]` (`dev=16`, `confirmation=32`).
  - Whenever `expected_n is not None and expected_n != manifest_n` (or `suite not in U5_SUITE_SEEDS`):
    - Set `is_primary_decision = False`, `verdict = "TEST_ONLY"`, `all_gates_passed = False` (while still reporting `diagnostic_all_gates_passed` and full `gates` dict so small-cohort tests remain informative without EVER issuing a formal primary `"PASS"`!).
  - Add regression test confirming `evaluate_u5_gates(records_8, suite="confirmation", expected_n=8, g0_passed=True)` returns `verdict == "TEST_ONLY"` and `is_primary_decision is False`, while full 32-lineage `confirmation` returns `verdict == "PASS"` and `is_primary_decision is True`.
- Create `src/hegel_machine/u5/u5_runner.py` (export key entry points in `src/hegel_machine/u5/__init__.py`):
  - `run_single_lineage_arm(world: U5LineageWorld, arm: str, *, eval_mode: str = PRIMARY_EVAL_MODE, budget: U5BudgetConfig = DEFAULT_U5_BUDGET, record_traces: bool = True) -> dict[str, Any]`
    - Executes all 12 events via `U5TreeEngine` or `AdaptiveFlatEngine`, collects exact per-event probe utilities (uniform event weight = mean across 12 events of mean probe utility in each event), canonical `scarce_shot_utility` over roles `("E02_A2_scarce_low", "E06_A3_post_rev", "E07_N1_scarce", "E11_A_lim_ancestor")`, canonical `event4_sibling_utility` strictly from role `E04_A1_high_retro`'s probe named `"A2_retroactive_high_field"`, exact `event5_exception_recovered` from role `E05_A_exc_local`, exact post-hoc G2 denominators via `prior_registry.audit_against_ground_truth(...)`, `sibling_b_noninterference_violations`, `scope_errors`, `false_branch_count`, `incorrect_closure_count`, complete resource ledger (incl. `auxiliary_eval_count` & `wall_ms_total`), hashes (`manifest_sha256`, `lineage_digest`), and per-event traces.
    - Constructs and returns a valid `U5LineageScoreRecord` in `result["record"]`.
  - `run_u5_suite(...)` production entry point locked to `suite in ("dev", "confirmation")` -> calls `evaluate_u5_gates(..., suite=suite, expected_n=None)`.
- Wire `scripts/run_u5_g0_receipts.py`:
  - Include `"u5_runner.py"` in `u5_module_sha256` (all 9 U5 modules!).
  - Exercise `u5_runner.run_single_lineage_arm` in G0 check #12 AND verify the produced `U5LineageScoreRecord`s feed cleanly into `evaluate_u5_gates` (on a small wiring check -> `TEST_ONLY`, NO `u5dev`/`u5conf` sweep!).
  - Add G0 check #13 (`13_package_to_proposer_reachability_and_option_b_positive_revision`) covering `R3-P1-02` reachability + `R3-P1-01` positive prior-derived revision & noninterference!

### 7. `R3-P1-07` — Complete Compute & Elapsed-Time Accounting
- In `u5_manifest.py`:
  - Add `auxiliary_eval_count: int = 0` and `wall_ms_total: float = 0.0` to `U5ResourceLedger` (and merge them in `merge_from`). Keep `cpu_ms` (optimizer elapsed ms) and all existing cap counters untouched!
- In `u5_coding_and_eb.py`:
  - In `u5_robust_fit`: count post-fit decoded/raw `eval_fn` calls (outside `minimize`) in `ledger.auxiliary_eval_count`.
  - In `estimate_posterior_prec_sqrt` & `_central_diff_hessian`: count every curvature `eval_fn` call in `ledger.auxiliary_eval_count`.
- In `u5_adaptive_flat.py` and `u5_tree_engine.py`:
  - Measure complete event wall-clock time `wall_ms_total` ONCE around each top-level `step()` / `process_event()` without double counting (exclude both `cpu_ms` and `wall_ms_total` from deterministic `state_digest()`!).
  - Count `auxiliary_eval_count` when calling `estimate_conditional_robust_source_prec_sqrt`.
- In `u5_gate_evaluator.py`:
  - Add `auxiliary_eval_count: int = 0`, `cpu_ms: float = 0.0`, `wall_ms_total: float = 0.0` defaults to `U5LineageScoreRecord` and report aggregate totals in G3 output while clearly labeling the `1.15x` gate as `preregistered_proxy_budget_ratio` (`solve_count`, `candidate_eval_count`) alongside full compute/wall-time telemetry.

---

## Mandatory Verification Before Returning Report
Run inside `/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine`:
1. `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts python3 -m pytest -q tests/test_u5_foundation_g0.py tests/test_u5_engines_g0.py tests/test_u4_core_contracts.py tests/test_u4_benchmark_worlds.py` -> **100% PASS**
2. `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts python3 scripts/run_u5_g0_receipts.py` -> **100% G0 PASS** (and copy refreshed `g0_receipts.json` to `workflow/03_diagnosis/batch_004_u5_phase1_closure_pass/g0_receipts.json` as well as default path)
3. Verify `git diff --name-only $(git merge-base HEAD exp/hegel-u4-perf-t2400)` touches **ZERO** sealed U4 files (`m11_*`, `m12_*`, `u4_*`, `test_u4_*`).

Return a concise, itemized closure report mapping `R3-P1-01..07` to exact files, line numbers, new regression tests, pytest counts, and G0 results.
