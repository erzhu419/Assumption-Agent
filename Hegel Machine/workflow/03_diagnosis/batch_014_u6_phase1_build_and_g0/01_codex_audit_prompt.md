# Tier-1 Read-Only Code & Numerical Verification Audit — Hegel Machine U6 Phase-1 Build (`batch_014_u6_phase1_build_and_g0`)

You are performing an independent **read-only** local code, numerical-enclosure, isolation, and G0 receipt verification audit for **Hegel Machine U6** at pushed commit:
- **Code Commit**: `b395a3e653547c7ebd35ed8b40c26ed962bb0d9e`
- **G0 Receipts Commit**: `8b7962bc1d74ec343fc1ffa34bf5775f2f05694b`
- **Branch**: `paper2/hegel-u6-budgeted-aufhebung`
- **Authoritative Spec**: `workflow/01_plan/U6_FROZEN_SPEC_v5.md`
- **Round-5 Blueprint Signoff (Binding Code-Stage Requirements, Section 5)**: `workflow/03_diagnosis/batch_013_u6_frozen_spec_v5/03_web_diagnosis.md`
- **Pinned G0 Receipts**: `workflow/02_implementation/u6_g0_receipts.json` (`sha256 = 9cc5b15832b70a01cb0c4bd49021db5133dccdef149dd5f7b9d85fc07b8b31c5`)

## Hard Verification Scope & Seed Restrictions
1. **Strictly `read-only`**: Do NOT edit files. You MAY execute read-only verification commands (`git status`, `git diff`, `pytest`, `python3 scripts/run_u6_g0_receipts.py`, and targeted pure-Python/sympy/mpmath/Fraction numerical spot-checks against declared `30450000+` public G0 fixtures).
2. **NEVER open performance or confirmation seeds**: Do NOT generate or run any `u6dev` (`30550000+`), `u6conf` (`30650000+`), or `u6real` (`30750000+`) lineages.
3. **Stay strictly focused on implementation fidelity to `U6_FROZEN_SPEC_v5.md`**: Do NOT propose strategy pivots or reopen blueprint decisions already signed off in Round 5. Report ONLY concrete, verifiable implementation defects, mathematical/numerical enclosure bugs, isolation/leakage violations, budget/accounting discrepancies, or test gaps.

## Required Verification Checklist (Audit Every File in `src/hegel_machine/u6/`, `scripts/run_u6_g0_receipts.py`, and `tests/test_u6_*.py`)

1. **Hard Double Isolation**:
   - Confirm `git diff` from base commit (`a65d8c169` / `dc3d2f424`) touches ZERO sealed Paper-1 U4 (`m11_*`, `m12_*`, `u4_*`, `test_u4_*`) or sealed Paper-2 U5 (`src/hegel_machine/u5/*`, `tests/test_u5_*`, `scripts/run_u5_*`, `workflow/03_diagnosis/batch_001..008/*`) files.
2. **Binding Requirement #1–#4 — Directed-Rounding Interval & Exact-Rational Certification Backend (`u6_interval_cert.py`)**:
   - Verify ZERO C-`libm` transcendental calls (`math.exp/tanh/sin/sqrt/log/asin`) exist anywhere in the certification path.
   - Verify EVERY elementary operation (`+`, `-`, `*`, `/`, `sqrt`, `sq`, `pow_pos_int`, `exp_point_div`, `exp_div`, `tanh_point_div`, `tanh_div`, `sin_point_div`, `sin_div`, `relke_factor_div`, `_ln_point_div`, `_asin_point_div`) genuinely encloses the exact real value using IEEE-754-2008 `Decimal(prec=40)` `ROUND_FLOOR`/`ROUND_CEILING` and proved Taylor-remainder bounds (including edge cases: negative inputs, stationary points of `sin`, `x=0`, large `|x|`, `x` near domain boundaries, `Fraction(float_val)` exact binary conversion).
   - Verify Path 1A exact rational polynomial projection (`8, 9, 11, 13, 21`), Path 1B kink-split `0.0` cell enclosure + exact rational `G^{-1}` + $2^k \le 8$ convex-corner maximization (`10, 12, 14, 15, 16, 17, 18, 19, 20, 22`), and all 15 Table C.2b Stage-2 uniform proofs (`verify_all_15_stage2_uniform_bounds`).
   - Verify acceptance compares squared lower bounds directly against exact `(301/1000)^2 = 90601/1000000` / `Decimal("0.090601")`, and `downward_sqrt_to_float` produces a float64 strictly `<= sqrt(val_sq_lo)`.
   - Verify `u6_benchmark_worlds.py` Two-Stage False-Prior Constructor calls `certify_stage1` / `get_stage2_uniform_cert` exclusively (NEVER raw GL16) and never resamples truth parameters.
3. **Binding Requirement #5 — Bit-Level Prefix-Free Wire Codec, Surrogate vs Decoded Optimizer, & Exact 5-Channel Accounting (`u6_manifest.py`, `u6_coding_and_eb.py`, `u6_shared_proposer.py`, `u6_adaptive_flat.py`, `u6_tree_engine.py`)**:
   - Verify exact 23-type / 179-primitive catalog formulas, parameter bounds, bit widths, zero-centered symmetric decoding `(q_k - N_k/2)/1000.0`, bit-identical `eval_primitive` vs `eval_primitive_and_jacobian`, and exact Table B.3b swap involutions $\mathcal{S}_t(\theta)$.
   - Verify `encode_bits` / `decode_bits` Kraft prefix-free structure, canonical sorting, multi-branch universal fallback, and all decoder rejections.
   - Verify `HardEvalBudget` (`<= 120` `(f,g)` calls/solve, `jac=True`), initializer `J_fit(H_init_dec)` charging/caching (`max_candidate_evals = 144`), exhaustive fail-closed 3-state `OK` / `OPT_TRUNCATED` / `OPT_FAILED` mapping (especially abnormal L-BFGS-B exits staying `UNASSESSED`).
   - Verify exact float64 literal byte-vector equality (`col_sig` + `col_bytes`), data-canonical semantic ordering, exact `math.fsum(sorted(vals)) / len(vals)` + `-0.0 -> +0.0` orbit prediction, and `|O| > 1 => certified_closure = False, can_be_donor = False`.
   - Verify ordinary `AdaptiveFlat` retains full `36 / 144 / 256 / 256` budget access on EVERY event, while `U6_Tree_*` and `AdaptiveFlat_WithPrior_MatchedRevision` obey the `32/128/256/224 + 4/16/0/32` bounded reservation policy ONLY on abundant events with `>= 1` eligible retroactive target, and NEVER reopen main search after `FRESH_ASSESS`.
4. **Binding Requirement #6 — Row Lifecycle Isolation, Quarantine, Scoped Revocation, & Non-Destructive Aufhebung (`u6_prior_quarantine.py`, `u6_tree_engine.py`, `u6_adaptive_flat.py`, `u6_gate_evaluator.py`, `u6_runner.py`)**:
   - Verify immutable `row_uid` SHA-256 2/3–1/3 split, strict `TRAIN`-only support-shift detection & `support_box_hash` (ZERO reads of `FRESH_ASSESS` covariates/labels before single-use consumption), single-use `FRESH_ASSESS -> SPENT_ASSESS` anti-adaptive-reuse guard, non-resetting pre-outcome `attempt_m`, and epoch/digest receipt invalidation (including `cache_reuse` / `incumbent_keep` never certifying without fresh holdout).
   - Verify registered-scope preservation (`public_min_epoch`, `public_max_epoch`, `registered_scope`) without private regime-label branching, 4-conjunct aligned Huber MDL revocation requiring `OK`, domain-and-epoch-scoped retirement, and exact valid-prior destruction accounting (exact + limiting-scope breakdown).
   - Verify non-destructive Aufhebung DAG acyclicity, preserved ancestor retention in `I_active`, protected-B noninterference during retroactive revision, and exact gate evaluator statistics (Family 1, Family 2, Family 3 `H_claim`, `P3` cert error inside `G3`, `CERT_SAFE_ALL_CELLS`, total `{PASS, FAIL, INCONCLUSIVE / NO_ESCALATION}`, Track-B Holm, separate `formally_false_p_in_receipts`).
5. **Binding Requirement #7 — G0 Receipts & Test Suite Authenticity (`scripts/run_u6_g0_receipts.py`, `tests/test_u6_*.py`)**:
   - Re-run `pytest -v tests/test_u6_foundation_g0.py tests/test_u6_engines_g0.py` and verify every G0 check tests the real production invariant genuinely (no tautologies, no mock shortcuts, exact `git_head_sha` & `manifest_sha256` binding).

## Output Format
Provide:
1. Verification summary table across items 1–5 with concrete commands/checks executed.
2. Any concrete findings strictly tagged `P0` (blocking bug / enclosure unsoundness / leakage / accounting violation / spec contradiction), `P1` (important implementation or test gap), or `P2` (minor), each with exact `file:line` and concrete reproduction.
3. End with the exact structured summary block:
```yaml
tier1_codex_audit: U6_PHASE1_BUILD_AND_G0
reviewed_code_commit: b395a3e653547c7ebd35ed8b40c26ed962bb0d9e
reviewed_receipts_commit: 8b7962bc1d74ec343fc1ffa34bf5775f2f05694b
p0_count: <int>
p1_count: <int>
p2_count: <int>
new_direction_proposed: no
disagreement_status: aligned
goal_achieved: no
verdict: <milestone_passed | needs_targeted_fix>
```
