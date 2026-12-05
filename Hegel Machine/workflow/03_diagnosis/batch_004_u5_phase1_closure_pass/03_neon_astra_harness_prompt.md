# Neon Surgical Closure Harness -> Codex `gpt-6.2-astra` (`ultra`, `workspace-write`)
# Round 4 Closure Pass (`batch_004_u5_phase1_closure_pass`) — Exact 2 P0 + 3 P1 Closure

You are executing a tightly scoped **surgical closure pass** on the U5 codebase in:
`/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine`
at current clean pushed `HEAD = cfd557c4b152d533919c6c87cbb9caefb7ca6d2f` (`paper2/hegel-u5-tree-duality`).

Fresh independent Tier-1 Codex `read-only` audit (`workflow/03_diagnosis/batch_004_u5_phase1_closure_pass/02_codex_audit.md`) verified that `R3-P1-02`, `R3-P1-03`, `R3-P1-04`, `R3-P1-05`, 154/154 pytest, 13/13 G0 replay, 9/9 module SHA-256 receipts, and 0 sealed U4 modifications are **RESOLVED**, and surfaced **2 P0s + 3 P1s**. Your sole job is to close all 5 findings cleanly, symmetrically, and with airtight adversarial regression tests.

## Hard Guardrails (Non-Negotiable)
1. **ZERO modifications to sealed Paper-1 U4 files** (`m11_*`, `m12_*`, `u4_*`, `tests/test_u4_*`). Verify `git diff --name-only $(git merge-base HEAD exp/hegel-u4-perf-t2400)` touches ONLY U5 files + U5 tests/scripts/workflow.
2. **NO performance sweeps**: Do **NOT** run `u5dev` (16-lineage) or `u5conf` (32-lineage) performance sweeps (`run_u5_suite`).
3. **File Whitelist**: Edit ONLY:
   - `src/hegel_machine/u5/u5_prior_quarantine.py`
   - `src/hegel_machine/u5/u5_benchmark_worlds.py`
   - `src/hegel_machine/u5/u5_runner.py`
   - `src/hegel_machine/u5/u5_adaptive_flat.py`
   - `src/hegel_machine/u5/u5_tree_engine.py`
   - `scripts/run_u5_g0_receipts.py`
   - `tests/test_u5_foundation_g0.py`
   - `tests/test_u5_engines_g0.py`
4. **No `git commit` or `git push`**: Leave edits cleanly applied in the working tree for Neon verification, commit, and fresh separate read-only audit. Run Python/pytest with `PYTHONDONTWRITEBYTECODE=1`.
5. **Preserve strict arm fairness**: Never weaken `AdaptiveFlat_WithPrior` or introduce Tree-only shortcuts; keep `U5TreeEngine` and `AdaptiveFlatEngine` completely symmetric on quarantine authority, sealed-boundary enforcement, scope-restricted retirement, and evaluation telemetry.

---

## Exact 5 Defects to Close

### P0-1: Deactivated Receipt Regains Certified Closure After Subsequent `trial_grounded`
**Evidence**: `u5_prior_quarantine.py:374-393, 530-545, 635-700`, `u5_tree_engine.py:583-615`, `u5_adaptive_flat.py:1096-1144`.
**Root Cause**:
- When a target key is verified (`s_c="verified_active", a_c=1`), a snapshot is cached in `self._verified_receipts[(key, receipt_sha)]`.
- Calling `set_structural_activation(key, 0)` sets `self._instances[key].a_c = 0`, but leaves `self._verified_receipts[(key, receipt_sha)]` untouched with `a_c = 1`.
- Subsequently deploying an eligible donor trial at the same `key` calls `ground_trial(key, ...)`, overwriting `self._instances[key]` with `s_c="trial_grounded", a_c=0, assessment_receipt=None`.
- `_resolve_verified_record(key, receipt_sha)` only rejected `cur.s_c in ("retired", "unsupported") or (cur.s_c == "verified_active" and cur.a_c == 0)`, missing `cur.s_c == "trial_grounded"` and missing deactivated receipt tracking, so it fell through to `_verified_receipts[(key, receipt_sha)]` and let `archived_reemergence_reuse` reactivate a deactivated receipt with `certified_closure=True` while the registry reported `trial_grounded, a_c=0`!

**Required Fix in `src/hegel_machine/u5/u5_prior_quarantine.py`**:
1. Add `self._deactivated_receipts: set[tuple[PriorInstanceKey, str]] = set()` in `PriorHeritageRegistry.__init__`.
2. In `set_structural_activation(self, key, a_c)`:
   - When `a_c == 0`: set `rec.a_c = 0`, AND mark **every** existing receipt for `key` (both `rec.assessment_receipt.evidence_receipt_sha256` if present AND all `(k, sha)` in `self._verified_receipts` where `k == key`) as deactivated: add `(key, sha)` to `self._deactivated_receipts` and set `hist.a_c = 0` on those cached entries.
   - When `a_c == 1` (after existing validation that `rec.s_c == "verified_active"` and `rec.assessment_receipt.matches_assessment(...)`): set `rec.a_c = 1`, discard ONLY `(key, rec.assessment_receipt.evidence_receipt_sha256)` from `self._deactivated_receipts`, and set `a_c = 1` ONLY on that exact `(key, sha)` entry in `self._verified_receipts` (NEVER re-enabling older deactivated receipts!).
3. In `retire_instance(self, key, ...)`: also add all `(k, sha)` for `k == key` in `self._verified_receipts` to `self._deactivated_receipts` and set `hist.a_c = 0`.
4. In `promote_to_verified(self, key, receipt, ...)`: ONLY discard `(key, receipt.evidence_receipt_sha256)` if that exact receipt is freshly promoted; do NOT clear `_deactivated_receipts` for other previously deactivated receipts on `key`.
5. In `_resolve_verified_record(self, key, receipt_sha256)`:
   - Return `None` immediately if `not receipt_sha256`.
   - Return `None` immediately if `(key, str(receipt_sha256)) in self._deactivated_receipts`.
   - Require `cur is not None and cur.s_c == "verified_active" and cur.a_c == 1` BEFORE checking either `cur` or historical `self._verified_receipts[(key, str(receipt_sha256))]`!
   - Thus whenever the live registry state for `key` is `None`, `"quarantined_prior"`, `"trial_grounded"`, `"unsupported"`, `"retired"`, OR `a_c == 0`, **NO** receipt (current or archived) can ever claim verified/donor/closure authority.
   - Preserve `test_archived_withprior_restoration_is_symmetric_and_invariant_to_heldout_y` (where Event 1 promotes `sha_1`, Event 2 promotes `sha_2` without deactivation so `cur.s_c == "verified_active"` and `cur.a_c == 1` and `(key, sha_1)` was never deactivated).
   - Keep `get_verified_receipt_provenance` preserving provenance IDs (even from `_verified_receipts` if deactivated/retired) so transitive provenance overlap is NEVER weakened.

**Mandatory Adversarial Regression Tests (both `U5TreeEngine` and `AdaptiveFlatEngine`)**:
- Reproduce Codex's exact counterexample: verify target `key` (`sha_1`), call `set_structural_activation(key, 0)`, deploy an eligible donor trial with 15 support rows (`s_c="trial_grounded", a_c=0`), optionally call `set_structural_activation(key, 0)` again, then run an ordinary engine step matching the archived branch -> MUST NOT return `archived_reemergence_reuse`, MUST NOT grant `certified_closure=True` via the deactivated receipt!
- Also verify the stronger variant: verify `sha_1` -> `set_structural_activation(key, 0)` -> verify a different `sha_2` (`s_c="verified_active", a_c=1`) -> `has_verified_receipt_authority(key, params_1, sha_1)` MUST STILL return `False` while `has_verified_receipt_authority(key, params_2, sha_2)` returns `True`!
- Also verify: verify `sha_1` -> directly `ground_trial(key, ...)` without deactivation (`s_c="trial_grounded", a_c=0`) -> `has_verified_receipt_authority(key, params_1, sha_1)` MUST return `False`!

---

### P0-2: Production Runner & Engine Oracle Expose Sealed Truth on the Input Boundary
**Evidence**: `u5_runner.py:99-103, 125-133`, `u5_benchmark_worlds.py:255-283, 289-309`, `u5_tree_engine.py:554-559`, `u5_adaptive_flat.py:1057-1061`.
**Root Cause (Two Breach Channels)**:
1. `u5_runner.py` passed the full `U5SealedProbe` (containing `y_clean`, `probe_name`, `tolerance`, `weight`) directly into `engine.predict_sealed_probe(probe)`.
2. `U5ActiveQueryOracle` retained `self._physics = physics` directly on the oracle held by `engine.oracle`, allowing zero-charge reproduction of all 32 clean targets via `engine.oracle._physics.evaluate_slot_clean(...)`.

**Required Fix**:
1. In `src/hegel_machine/u5/u5_benchmark_worlds.py`:
   - Add a frozen public dataclass `U5PublicProbeInput` with ONLY `domain_id: str` and `x_probe: np.ndarray` (NO `y_clean`, NO `probe_name`, NO `tolerance`, NO `weight`).
   - Add `U5SealedProbe.to_public_input(self) -> U5PublicProbeInput` returning `U5PublicProbeInput(domain_id=str(self.domain_id), x_probe=np.array(self.x_probe, dtype=np.float64, copy=True))` (read-only/defensive copy so mutating `x_probe` cannot corrupt the sealed probe either).
   - Encapsulate `U5ActiveQueryOracle` completely with `__slots__ = ("_metered_query", "_remaining_calls_fn", "_remaining_rows_fn")`:
     - ZERO `_physics`, `physics`, `_ledger`, `_budget`, `_noise_std`, `_tolerance`, or `_call_seq` attributes on `U5ActiveQueryOracle`!
     - Construct `U5ActiveQueryOracle` inside `U5LineageWorld.make_active_query_oracle(ledger, budget)` via a narrow metered query function that enforces ALL call/row caps, charges `ledger`, adds stateless noise, and returns ONLY `(y_noisy, ev_ids)` — never exposing a clean-target evaluator or latent physics object on the oracle instance.
     - Keep `remaining_calls`, `remaining_rows`, and `query(domain_id, x_query)` public interface identical so all existing oracle callers and budget checks work seamlessly. (Verify if any direct constructor call `U5ActiveQueryOracle(physics, ...)` exists anywhere — if we want defensive compatibility for `U5ActiveQueryOracle(physics, ledger=..., budget=...)`, make `__init__` build the narrow metered closures locally and NEVER bind `physics`, `ledger`, `budget`, `noise_std`, or `call_seq` onto `self`!)
2. In `src/hegel_machine/u5/u5_tree_engine.py` and `src/hegel_machine/u5/u5_adaptive_flat.py`:
   - Replace `predict_sealed_probe` with `predict_public_probe(self, probe: U5PublicProbeInput) -> dict[str, Any]` (taking ONLY `U5PublicProbeInput` — and explicitly raising `TypeError` if `not isinstance(probe, U5PublicProbeInput)` or `hasattr(probe, "y_clean")`, so passing a `U5SealedProbe` fails loudly!).
   - Remove `predict_sealed_probe` completely so engines have NO method accepting `U5SealedProbe`.
3. In `src/hegel_machine/u5/u5_runner.py`, `scripts/run_u5_g0_receipts.py`, and `tests/test_u5_engines_g0.py`:
   - Update ALL probe prediction calls to pass `probe.to_public_input()` to `engine.predict_public_probe(...)`!
   - Keep `probe.y_clean`, `probe.tolerance`, `probe.probe_name` strictly inside runner/test scoring code — NEVER crossing into engines.

**Mandatory Adversarial Regression Tests**:
- Assert `not hasattr(engine, "predict_sealed_probe")` for both `U5TreeEngine` and `AdaptiveFlatEngine`.
- Assert passing a `U5SealedProbe` directly to `engine.predict_public_probe(sealed_probe)` raises `TypeError`.
- Assert `probe.to_public_input()` has ONLY `domain_id` and `x_probe` (no `y_clean`, `probe_name`, `tolerance`, `weight`), and mutating `public.x_probe` does not mutate `probe.x_probe`.
- Assert `engine.oracle` (built via `world.make_active_query_oracle(...)`) has NO `_physics`, `physics`, `_ledger`, `_budget`, `_noise_std`, `_tolerance`, or `__dict__` (`hasattr` checks + `pytest.raises(TypeError, vars, oracle)`), and that `oracle.query(...)` enforces caps and returns noisy observations matching `oracle_ledger`.
- Spy test on `u5_runner.run_single_lineage_arm` confirming EVERY argument passed into `engine.predict_public_probe` across all 12 events is strictly `U5PublicProbeInput` with `not hasattr(arg, "y_clean")`.

---

### P1-1: G2 Valid-Prior Destruction Numerator Unreachable on Frozen Stream + Permutation-Equivariant High-Field Scope Guard
**Evidence**: `u5_runner.py:39-65, 190-207`, `u5_prior_quarantine.py:771-792`, `u5_tree_engine.py:2106-2111, 2147-2178`, `u5_adaptive_flat.py:2206-2207, 2239-2267`.
**Root Cause**:
1. `_valid_limiting_prior_keys(world)` defined `<=`-guarded keys for `A1`/`A2`, whereas live retirement paths emit ONLY unguarded (`global_unscoped`) keys or `>`-guarded high-field keys; and `A_lim` only receives 4 rows (`< 12` threshold). Thus retiring the global limiting prior on `A1` during Event 4 (20 rows) — which destroys the valid low-field prior on `A1`! — was NOT counted as valid-prior destruction, making `valid_prior_destroyed > 0` unreachable on the frozen stream!
2. Furthermore, look closely at `u5_tree_engine.py:2153` and `u5_adaptive_flat.py:2242`: both engines currently construct `high_u_guard = [{"feature_idx": 0, "op": ">", "threshold": float(np.median(x_train[:, 0]))}]`, hardcoding `feature_idx: 0`! Under coordinate permutation (`var_perm[0] != 0`), column `0` is `z` or `w`, NOT the high-field coordinate `u` — so `x[:, 0] > median` cuts RIGHT THROUGH the valid low-field region of `A1`!

**Required Fix**:
1. **Store canonical `scope_guards` on retired records (`u5_prior_quarantine.py`)**:
   - Add `scope_guards: tuple[dict[str, Any], ...] | None = None` to `PriorInstanceRecord`.
   - In `retire_instance(self, key, reason, evidence_receipt_sha256, *, scope_guards=None)`:
     - If `scope_guards is not None`: normalize/validate that `compute_scope_guard_digest(scope_guards) == key.scope_guard_digest` (raising `ValueError` on mismatch!) and store `rec.scope_guards = tuple(dict(g) for g in scope_guards)`.
     - Else if `key.scope_guard_digest == compute_scope_guard_digest(())`: automatically set `rec.scope_guards = ()` (explicitly global unscoped).
   - Update `registry_record_retirement` in `u5_adaptive_flat.py` to accept optional `scope_guards` and pass it to `registry.retire_instance(...)`.
2. **Region-Coverage G2 Audit (`u5_prior_quarantine.py` & `u5_runner.py`)**:
   - Add a clean dataclass `ValidPriorTruthUnit(template_id: str, version: int, domain_id: str, valid_x: np.ndarray, expected_scope_guard_digest: str | None = None)` (or pass `valid_prior_regions` into `audit_against_ground_truth`, keeping full backward compatibility for existing `valid_prior_keys` and `valid_template_scopes` callers!).
   - Define a helper `_guard_clauses_match_mask(guards: Sequence[Mapping[str, Any]], x_mat: np.ndarray) -> np.ndarray` supporting `<=`, `<`, `>=`, `>` (empty `guards == ()` matches ALL rows `np.ones(len(x_mat), dtype=bool)`!).
   - In `audit_against_ground_truth(..., valid_prior_regions=None, ...)`: when `valid_prior_regions is not None`, a truth unit `(tid, ver, dom, valid_x, expected_digest)` is **destroyed** iff there exists ANY retired record `rec` (`rec.s_c == "retired"`) with `(rec.key.template_id, rec.key.version, rec.key.domain_id) == (tid, ver, dom)` such that:
     - `rec.key.scope_guard_digest == compute_scope_guard_digest(())` (global unscoped retirement destroys the valid low-field prior!), OR
     - `rec.scope_guards is not None` and `bool(np.any(_guard_clauses_match_mask(rec.scope_guards, valid_x)))` (retired guard overlaps the valid low-field region!), OR
     - `rec.scope_guards is None` and `expected_digest is not None` and `rec.key.scope_guard_digest == expected_digest`.
   - In `u5_runner.py`: define `_valid_limiting_prior_units(world)` (independent of engine state/success) for `P2_OutdatedPartialPrior` and `P4_PairedContamination` (`()` for `P1`/`P3`), returning the 3 truth units for `(A1, A2, A_lim)` using the world's true latent saturation template (`tpl_sat_rational_core` if `variant == 0` else `tpl_sat_tanh_core`) and the sealed valid low-field probes (`A1_low_field.x_probe`, `A2_low_field.x_probe`, `A_lim_ancestor_full.x_probe`) + expected `<=` / unscoped digests. Pass `valid_prior_regions=_valid_limiting_prior_units(world) if has_prior else ()` to `audit_against_ground_truth`.
3. **Permutation-Equivariant Public High-Field Scope Guard (`u5_tree_engine.py` & `u5_adaptive_flat.py`)**:
   - Add a shared public helper (e.g. `_infer_high_field_retirement_guard(prev_x: np.ndarray, cur_x: np.ndarray) -> list[dict[str, Any]]`) used symmetrically by BOTH `U5TreeEngine` (`u5_tree_engine.py:2151-2165`) and `AdaptiveFlatEngine` (`u5_adaptive_flat.py:2241-2254`) when a previously verified prior template on `dom` fails on a newly arrived batch (`len(y_train) >= 12`, `pc.train_rmse > 2.5 * tol`):
     - Collect `prev_x` strictly from public prior observations in `self.domain_observations[dom][:-1]` (excluding the current newly failing batch!).
     - Strictly from `(prev_x, x_train)` (ZERO sealed info, ZERO hardcoded `feature_idx=0`!), inspect every coordinate `j in range(d)` and both directions (`>` above `max(prev_x[:, j])` and `<` below `min(prev_x[:, j])`):
       - Compute normalized separation margin between the newly arrived `x_train[:, j]` and `prev_x[:, j]` (e.g. for `>`, `(float(np.min(cur_x[:, j])) - float(np.max(prev_x[:, j]))) / scale` when cleanly separated, or fraction of `cur_x[:, j] > max(prev_x[:, j])` + median margin when partially overlapping; symmetrically for `<`).
       - Pick the `(j*, op*)` with maximum public separation from `prev_x`!
       - Choose a canonical `GUARD_GRID_STEP` threshold `thr` strictly on the non-overlapping side of `prev_x[:, j*]` (for `>`, smallest grid tick `>= max(prev_x[:, j*])` that is still `< max(cur_x[:, j*])`, e.g. midpoint snapped to `GUARD_GRID_STEP` clamped `>= max(prev_x[:, j*])`; symmetrically for `<`), so **ZERO** previously verified rows in `prev_x` satisfy the retired high-field guard!
     - Pass `scope_guards=high_u_guard` into `registry_record_retirement(...)` (and pass `scope_guards=pc_guards` into the `elif not pc.relation_id:` branch too!).

**Mandatory Adversarial Regression Tests**:
- **Positive destruction test (reachable on frozen stream!)**: Run a controlled P2 world (both `var_perm[0] == 0` AND a lineage where `var_perm[0] != 0`) where a destructive engine (or test harness invoking the live global retirement path on Event 4's 20-row batch on `A1`) retires global `(true_sat_tid, v1, global_unscoped, A1)` -> `valid_prior_destroyed == 1` (`1/3`)!
- **Wrong-axis high-field guard test**: On a lineage with `var_perm[0] != 0`, retiring `{"feature_idx": 0, "op": ">", "threshold": 0.0}` on `A1` overlaps `A1_low_field` -> `valid_prior_destroyed == 1` (`1/3`)!
- **True scope-isolated preservation test**: Retiring the properly separated high-field guard `x_{var_perm[0]} > thr` (with `thr >= max(A1_low_field[:, var_perm[0]])`) on `A1` -> `valid_prior_destroyed == 0` (`0/3`)!
- **Live both-arms equivariance test**: On a P2 lineage with `var_perm[0] != 0`, verify that `_infer_high_field_retirement_guard(prev_x, cur_x)` picks `feature_idx == var_perm[0]` with `0` overlap on `A1_low_field.x_probe`!
- **True-negative controls**: Retiring `N1` or retiring the wrong saturation variant (`variant ^ 1`) on `A1` -> `valid_prior_destroyed == 0`!
- Update `test_u5_engines_g0.py:1950-1958` to verify the new reachable region-coverage semantics cleanly.

---

### P1-2: Runner's Event-4 B1 Noninterference Check Misattributes Event-2 Changes on Odd Lineages
**Evidence**: `u5_runner.py:162-173`, `u5_benchmark_worlds.py:1100-1115`.
**Root Cause**:
- On odd lineages (`swap_23=True`), ordering is `E01 -> E03_B1_protected -> E02_A2_scarce_low -> E04_A1_high_retro`.
- Comparing `E03` snapshot to post-`E04` snapshot conflated changes occurring during Event 2 (`E02_A2_scarce_low`) with changes occurring during Event 4 (`E04_A1_high_retro`), causing both false positives (Event-2 mutation blamed on Event 4) and false negatives (Event-2 + Event-4 reverting mutations cancelling out).

**Required Fix in `src/hegel_machine/u5/u5_runner.py`**:
- Track `seen_protected_event = False`; set `True` when `role == "E03_B1_protected"`.
- Immediately **BEFORE** calling `engine.process_event(event)` when `world.event_roles[event.event_idx] == _EVENT4_ROLE`:
  - Assert `seen_protected_event` is `True` (else raise `ValueError("Missing preceding E03_B1_protected event before Event 4")`).
  - Locate the `_PROTECTED_PROBE` (`"B1_protected_full"`) in `world.sealed_event_probes[event.event_idx]`.
  - Snapshot `before_b` using a clean read-only helper `_protected_b_signature(engine, probe)` calling `engine.predict_public_probe(probe.to_public_input())` and (for `U5TreeEngine`) `engine.blanket.execution_closure_digest(engine, probe.domain_id)` (with `ledger=None` so it never mutates engine telemetry!).
- Run `engine.process_event(event)` on Event 4.
- Immediately **AFTER** Event 4, compute `after_b` on the exact same `_PROTECTED_PROBE` and increment `b_violations += int(after_b != before_b)`!

**Mandatory Adversarial Regression Tests (on an ODD lineage, e.g. `lineage_idx=3`, `swap_23=True`)**:
1. **Reverse control (no false positive)**: Inject a controlled B1 state mutation ONLY during `E02_A2_scarce_low` (between `E03` and `E04`), with Event 4 leaving B1 untouched -> `sibling_b_noninterference_violations == 0`!
2. **Forward control (no missed violation)**: Inject a controlled B1 mutation during `E02_A2_scarce_low` AND a reverting B1 mutation during `E04_A1_high_retro` (returning B1 to its E03 state) -> `sibling_b_noninterference_violations == 1`!

---

### P1-3: Full Evaluation Telemetry Omits Executed In-Event Predictions
**Evidence**: `u5_tree_engine.py:381-391, 1667-1672, 2095-2103`, `u5_adaptive_flat.py:600-610, 721-729`.
**Root Cause**:
- In-event `execution_closure_digest` predictions (Tree pre/post noninterference audits) did not charge `ev_ledger.auxiliary_eval_count`.
- `authorize_prior_candidate(..., not trial)` ran `predict_decoded_domain_with_masks(..., target_x)` for `support_masks` without charging `ledger.auxiliary_eval_count` (unlike the `trial` branch).
- `closure_authorized(...)` ran `predict_decoded_domain_with_masks(..., x_target)` without charging `ledger.auxiliary_eval_count`.
- Audit ALL remaining in-event prediction calls in `u5_tree_engine.py` and `u5_adaptive_flat.py` (`predict_domain_detailed`, `_candidate_prediction`, `predict_decoded_domain_with_masks`) so EVERY single prediction executed inside `step()` / `process_event()` increments one of `candidate_eval_count`, `verify_count`, or `auxiliary_eval_count`!

**Required Fix**:
1. In `u5_tree_engine.py`:
   - Add optional `ledger: U5ResourceLedger | None = None` to `MarkovBlanketGuard.execution_closure_digest(engine, domain, *, ledger=None)`. Whenever `engine.predict_domain_detailed(...)` actually executes inside `execution_closure_digest` and `ledger is not None`, increment `ledger.auxiliary_eval_count += 1`.
   - Pass `ledger=ev_ledger` at BOTH in-event audit sites (`u5_tree_engine.py:1669` and `2099`). Keep default `ledger=None` for read-only runner/test audits.
2. In `u5_adaptive_flat.py`:
   - In `authorize_prior_candidate`: charge `ledger.auxiliary_eval_count += 1` unconditionally for the `support_masks = predict_decoded_domain_with_masks(..., target_x)` call (both `trial` and `not trial`!).
   - In `closure_authorized`: add optional `ledger: U5ResourceLedger | None = None`; increment `ledger.auxiliary_eval_count += 1` when `predict_decoded_domain_with_masks(..., x_target)` executes and `ledger is not None`.
   - Pass `ledger=ev_ledger` (or `ledger=ledger`) at ALL 7 in-event call sites:
     - `u5_tree_engine.py`: `_try_historical_domain_reuse`, sibling retroactive propagation, incumbent-keep path, and main winner commit path.
     - `u5_adaptive_flat.py`: `_try_historical_domain_reuse`, incumbent-keep path, and main winner commit path.
3. Audit ALL OTHER in-event calls to `predict_domain_detailed`, `_candidate_prediction`, and `predict_decoded_domain_with_masks` in `u5_tree_engine.py` (around lines 1688, 1742, 1828, 1868) and `u5_adaptive_flat.py` (around lines 1897, 1952, 2029, 2069):
   - Any call executed inside `step()` / `process_event()` that does NOT already increment `candidate_eval_count` or `verify_count` MUST increment `ev_ledger.auxiliary_eval_count += 1`!
   - Verify carefully that `candidate_eval_count` (which is gated by `max_candidate_evals_per_event` and G3 proxy) is NOT inflated by auxiliary checks — keep `auxiliary_eval_count` strictly separate from `candidate_eval_count` and `verify_count`, while ensuring `total_evals = candidate_eval_count + verify_count + auxiliary_eval_count` accounts for **100%** of in-event predictions!
   - Double-check that deterministic digests and `test_u5_engines_g0.py` / `test_u5_foundation_g0.py` / `run_u5_g0_receipts.py` remain 100% green and parity-clean!

**Mandatory Adversarial Regression Tests**:
- Instrument BOTH `U5TreeEngine` and `AdaptiveFlatEngine` (wrapping `predict_domain_detailed`, `_candidate_prediction`, and `predict_decoded_domain_with_masks`) on BOTH the positive revision fixture (G0 #13) AND a multi-event lineage step: assert that EVERY executed in-event prediction call is accounted for (`instrumented_calls <= ledger.candidate_eval_count + ledger.verify_count + ledger.auxiliary_eval_count`, specifically exact match for auxiliary/closure/execution-closure calls: `delta_aux >= instrumented_closure_and_support_calls`), AND that read-only post-event `predict_public_probe` / `execution_closure_digest(engine, dom)` calls increment `0` ledger counters!

---

## Mandatory Verification Before Returning
Run ALL of the following with `PYTHONDONTWRITEBYTECODE=1`:
1. Full 4-suite pytest:
   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts python3 -m pytest -q tests/test_u5_foundation_g0.py tests/test_u5_engines_g0.py tests/test_u4_core_contracts.py tests/test_u4_benchmark_worlds.py
   ```
   Must be `100% PASS` (expect `165+` tests passing, 0 skipped, 0 failed).
2. Full 13/13 G0 verification harness:
   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts python3 scripts/run_u5_g0_receipts.py --out workflow/03_diagnosis/batch_004_u5_phase1_closure_pass/g0_receipts.json
   ```
   Must pass `13/13` checks cleanly.
3. Paper-1 U4 isolation check:
   ```bash
   git diff --name-only $(git merge-base HEAD exp/hegel-u4-perf-t2400)
   ```
   Must show **ZERO** sealed U4 files (`m11_*`, `m12_*`, `u4_*`, `tests/test_u4_*`).
4. Do NOT commit or push. Write a concise structured engineering report listing every modified file, exact fix per finding (`P0-1`, `P0-2`, `P1-1`, `P1-2`, `P1-3`), exact new tests added, and exact pytest + G0 replay results.
