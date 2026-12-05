# Neon Surgical Harness Prompt — Codex `gpt-6.2-astra` (`ultra`, `workspace-write`)
## Hegel Machine U6 Phase-1 Final P0/P1 Closure (`batch_014_u6_phase1_build_and_g0`)

**Escalation Basis**: 2 consecutive Tier-1 Codex `read-only` audits returned `P0 > 0` (Audit #1: `11 P0 / 7 P1 / 1 P2` -> Audit #2: `4 P0 / 5 P1 / 0 P2` on commit `92c259cad38344801170f5d1bc697ae02fc2eca3`). All numerical enclosures (`P0-1, P0-2, P2-1`), orbit/frozen-transfer equivariance (`P0-3, P0-4, P0-5`), sanitized learner boundary (`P0-9`), protected-B noninterference (`P0-10`), guarded singleton (`P1-1`), and full formal `p_in` audit (`P1-2`) are **VERIFIED CLOSED**.

Your mission under Neon's strict contract is to surgically close ALL **4 remaining P0s (`P0-6, P0-7, P0-8, P0-11`)** and ALL **5 remaining P1s (`P1-3, P1-4, P1-5, P1-6, P1-7`)** cleanly without regressing ANY already-closed item.

## Hard Constraints & Allowed File Whitelist
1. **Allowed files ONLY** (do NOT create or modify any other file):
   - `src/hegel_machine/u6/u6_prior_quarantine.py`
   - `src/hegel_machine/u6/u6_tree_engine.py`
   - `src/hegel_machine/u6/u6_adaptive_flat.py`
   - `src/hegel_machine/u6/u6_gate_evaluator.py`
   - `src/hegel_machine/u6/u6_manifest.py`
   - `src/hegel_machine/u6/u6_coding_and_eb.py`
   - `scripts/run_u6_g0_receipts.py`
   - `tests/test_u6_foundation_g0.py`
2. **HARD BAN**:
   - ZERO edits to sealed Paper-1 U4, sealed Paper-2 U5 (`src/hegel_machine/u5/*`, `tests/test_u5_*`, `scripts/run_u5_*`), `workflow/ROADMAP.md`, `workflow/01_plan/U6_FROZEN_SPEC_v5.md`, or `workflow/loop_state_code.json`.
   - Do NOT run `git commit` or `git push` (Neon will verify your diff, commit exact pins, regenerate `u6_g0_receipts.json`, and run the independent `read-only` verification pass).
   - NEVER open or run `u6dev` (`30550000+`), `u6conf` (`30650000+`), or `u6real` (`30750000+`) seeds.
   - Do NOT weaken or delete any existing test or relax any threshold in `U6_FROZEN_SPEC_v5.md`.

## Prior Attempt Post-Mortem & Exact Required Surgical Fixes

### 1. `P0-6` — Bind `attempt_certification` Strictly to the Single Active Consumed `FRESH_ASSESS` Block (`u6_prior_quarantine.py`)
- **Why prior fix left a hole**: Prior fix tracked `_used_cert_uids` by UID string only, so callers could (i) call `attempt_certification` on never-ingested UIDs before any consumption/reservation, or (ii) pass the exact same consumed `(X_val, y_val)` arrays a second time with relabeled UID strings (`renamed-*`) and mint a second certified receipt.
- **Required fix**:
  - In `DomainEvidenceStore.consume_fresh_assess_once(event_idx)`: record a single-use active consumption token storing exact `(ordered_uids, data_sha256)` where `data_sha256` hashes `X_val.tobytes()` and `y_val.tobytes()` (canonical float64 contiguous bytes) AND clear any stale token on new `ingest_batch`.
  - In `DomainEvidenceStore.attempt_certification(...)`:
    1. Immediately reject with `RuntimeError` if there is NO active unspent consumption token (`self._pending_assess_token is None`) — blocks calling `attempt_certification` before consumption AND blocks any second call after one receipt is issued!
    2. Verify `tuple(val_uids) == expected_uids` AND exact data byte hash matches `expected_data_sha256` — blocks relabeled UIDs and tampered arrays!
    3. Immediately invalidate `self._pending_assess_token = None` (and record `val_uids` in `_used_cert_uids`) BEFORE inspecting `y_val` or computing metrics.
    4. Also require `attempt_m` to have been pre-reserved via `reserve_next_attempt_m()` (or if a direct unit test calls `consume_fresh_assess_once` then `attempt_certification`, keep `reserve_next_attempt_m()` enforced in both engines and support either pre-reserved `m` or fresh `attempt_m += 1`, while ALWAYS enforcing the single-use `_pending_assess_token`!).
  - Add direct regression assertions in `G0 #6`: (a) certifying never-ingested UIDs before consumption raises `RuntimeError`, and (b) reusing the exact same `(X_val, y_val)` with `renamed-*` UIDs after certifying once raises `RuntimeError`.

### 2. `P0-7` — Live Dependency Existence Verification & Route/Dependency-Change Epoch Increment (`u6_tree_engine.py`, `u6_adaptive_flat.py`)
- **Why prior fix left two holes**:
  1. `predict_domain` checked `routing_table[domain_id]` / `domain_latest_concept_id[domain_id]`, but if the routed concept was removed from `self.nodes` (Tree) or `self.concepts` (Flat) while leaving the route pointer intact, `predict_domain` still returned `is_cert = True`.
  2. On consecutive zero-label abundant batches with distinct UIDs (identical `win_model`, zero support shift), certifying batch 3 minted a new concept ID (changing both `routing_digest` and `dependency_digests`) while `domain_epoch_id` remained `1`.
- **Required fix**:
  1. In `U6TreeEngine.predict_domain`: verify `live_cid is not None and live_cid in self.nodes` AND every ancestor in `self.sublates_edges.get(live_cid, ())` exists in `self.nodes` AND `self.nodes[live_cid].origin_receipt is dep.active_receipt` (if removed or altered, immediately return `is_cert = False`).
  2. In `AdaptiveFlatEngine.predict_domain`: verify `live_cid is not None and live_cid in self.concepts` (if removed from `self.concepts`, immediately return `is_cert = False`).
  3. In BOTH `U6TreeEngine.observe_event` and `AdaptiveFlatEngine.observe_event`: BEFORE calling `attempt_certification`, compute `planned_r_digest` and `planned_dep_digests`. If `prev_dep is not None` and `not support_shifted` and `not epoch_incremented_this_event`, check whether ANY bound deployment digest changed (`predictor_changed or planned_r_digest != prev_dep.routing_digest or planned_dep_digests != prev_dep.dependency_digests`) — if YES, call `store.increment_epoch(reset_train_window=False)` BEFORE `attempt_certification` (and note: handle `P0-8` below cleanly with respect to epoch timing!).
  - Add regression assertions in `G0 #6`: (a) deleting the routed concept from `nodes` / `concepts` while leaving the route entry intact causes `predict_domain` to return `is_cert = False`; (b) 3 consecutive zero-label abundant batches with distinct UIDs strictly increment `domain_epoch_id` on every certified route/dependency change (`0 -> 1 -> 2` or `1 -> 2 -> 3`, never stuck at `1`).

### 3. `P0-8` — Never Revoke a Relation Whose Scope Expired After an Epoch Transition (`u6_prior_quarantine.py`, `u6_tree_engine.py`, `u6_adaptive_flat.py`)
- **Why prior fix left a hole**: On an abundant event with no support shift, `propose_for_domain` ran at `epoch = 0` and fitted a relation whose target template had `public_max_epoch = 0`. Then predictor change incremented `domain_epoch_id` to `1` BEFORE `evaluate_relation_revocation` ran, yet both engines still revoked the expired relation at `epoch = 1`!
- **Required fix**:
  - Add `PriorQuarantineRegistry.is_relation_publicly_applicable(self, relation, domain_id: str, domain_epoch_id: int) -> bool` checking `relation.target_domain_hint == domain_id`, `domain_epoch_id >= relation.public_min_epoch`, `relation.relation_id not in self.revoked_relations`, AND target template `is_template_publicly_applicable(tgt_tmpl, domain_id, domain_epoch_id)` (enforcing BOTH `public_min_epoch` AND `public_max_epoch`!).
  - Inside `PriorQuarantineRegistry.evaluate_relation_revocation(...)` (AND before calling it in both engines): verify `self.is_relation_publicly_applicable(relation, relation.target_domain_hint, domain_epoch_id)`. If `False` (scope expired at current `domain_epoch_id`), DO NOT revoke — return `RevocationRecord(..., status="UNASSESSED", reason="relation_scope_expired_at_epoch")` and do NOT add to `revoked_relations` or `retired_template_scopes`!
  - Add Codex's exact reproduction to `G0 #6`: Type-15 relation on `(0, 1)` with `public_max_epoch = 0`, 6 zero-label rows on `[0.15, 0.65]` followed by 27 rows with labels `2.0` on same covariates -> epoch advances to `1`, and BOTH engines MUST NOT record `REVOKED` for the expired relation!

### 4. `P0-11` — Strictly Lock Frozen Sample Sizes, Bounded Counts, and Fail-Closed Type Validation (`u6_gate_evaluator.py`)
- **Why prior fix left holes**:
  1. `evaluate_track_a_gates` accepted `n = 33` with `expected_n = 33` -> `PASS`.
  2. `evaluate_track_b_secondary` accepted `n = 17` with `expected_n = 17` -> `valid = True`, lacked a `verdict` key, and raised `ValueError` on `"bad"` string inputs.
  3. `evaluate_track_a_gates` passed with impossible counts `p2_false_rel_revoked = 17, p2_false_rel_total = 16`.
- **Required fix**:
  1. In `evaluate_track_a_gates`: lock sample size STRICTLY to `32` (`FROZEN_TRACK_A_N == 32`), or strictly `16` ONLY when explicit `allow_dev_n=True` (reject ANY `expected_n != 32` in confirmation mode, including `33`, and reject ANY `expected_n != 16` in dev mode -> `verdict = "FAIL"`!).
  2. Validate ALL count pairs fail-closed: `0 <= revoked <= total` and `0 <= destroyed <= total` for both `P2` and `P4` (e.g., `17 > 16` -> `hard_fail_reasons` -> `verdict = "FAIL"`), and safely catch non-numeric/malformed fields without raising `ValueError`/`TypeError`.
  3. In `evaluate_track_b_secondary`: lock sample size STRICTLY to `16` (`FROZEN_TRACK_B_N == 16`; reject `expected_n != 16` including `17`!), wrap ALL `np.asarray(..., dtype=np.float64)` and scalar conversions in `try/except (ValueError, TypeError)` (never raise on `"bad"` strings!), and return an explicit `"verdict"` key (`"PASS"` when `valid` and Track-B noninf + Holm positive criteria pass, `"FAIL"` when invalid or hard-failed, else `"INCONCLUSIVE / NO_ESCALATION"`).
  - Add ALL four negative fixtures (`n=33` Track A, `17/16` revocations Track A, `n=17` Track B, `"bad"` vector Track B) to `G0 #12` and `tests/test_u6_foundation_g0.py`.

### 5. `P1-3` — Include ALL Executable Inputs in `manifest_dict()` / `manifest_sha256()` (`u6_manifest.py`)
- Add numeric `high_box`, numeric `low_box`, `U6_GUARD_MIN`, `U6_GUARD_MAX`, `U6_GUARD_STEP`, `U6_GUARD_LEVELS`, and `U6_PARAM_STEP` into `manifest_dict()`.
- Verify in `G0 #8` that mutating numeric `high_box` or `U6_GUARD_STEP` changes `manifest_sha256()`.

### 6. `P1-4` — Strengthen `G0 #1` to Mutate Private `domains` & Private `prior_package` Truth Metadata and Compare Full Learner State (`scripts/run_u6_g0_receipts.py`)
- Build `w2` with BOTH mutated private `domains` (altered private `high_params`/`low_params` AND mutated probe labels!) AND mutated private `prior_package` truth metadata (flipped `truth_is_valid`, altered `certified_false_rmse_lo`, altered private `package_id` — keeping `w2.prior_package.to_public() == w1.prior_package.to_public()` and identical public `ev.rows`).
- Run `make_u6_engine` directly (or inspect full engine state alongside `run_single_lineage_arm`) across all 5 arms and assert FULL learner state equality: every event's `winner_wire_bits`, `winner_wire_sha256`, `solves_used`, `candidate_evals_used`, `screen_evals_used`, `auxiliary_evals_used`, `surrogate_fg_evals_used`, every domain's final deployed `wire_sha256`, `domain_epoch_id`, `certified_closure`, `receipt_history` digests, `revocation_records`, `retired_template_scopes`, and `nodes`/`concepts` keys & quantized params!

### 7. `P1-5` — Strengthen `G0 #8` Canonical U5 & U4 Seed/Digest Isolation (`scripts/run_u6_g0_receipts.py`)
- Recursively extract ALL integer seeds from ALL dicts, lists, tuples, and sets in `hegel_machine.u5.u5_manifest` (catching suite dicts too, not only flat tuples/lists!).
- Inspect `hegel_machine.u5.u5_manifest` for its canonical manifest digest function (e.g. `manifest_sha256()` or canonical dict hash; inspect the actual `src/hegel_machine/u5/u5_manifest.py` file read-only to call its real canonical digest!) AND assert `u6_dig != u5_canonical_dig`.
- Also check sealed U4 canonical digest (e.g., hash of sealed U4 manifest/spec file in `src/hegel_machine/` or `tests/test_u4_*.py` found read-only in repo) != `u6_dig`.

### 8. `P1-6` — Add Genuine SciPy `ABNORMAL` Line-Search Control (`maxls=1`) in `G0 #11` (`u6_coding_and_eb.py`, `scripts/run_u6_g0_receipts.py`)
- In `u6_coding_and_eb.py`: add optional `max_ls_override: Optional[int] = None` to `fit_template_surrogate_and_decode` (passed as `"maxls": int(max_ls_override)` in L-BFGS-B `options` when provided) and add `last_optimizer_message: str = ""` to `FitResult` (defaulting to `""` so all callers stay backward-compatible).
- In `G0 #11`: run a real `max_ls_override=1` fit that genuinely triggers SciPy `res.success == False` with `"ABNORMAL"` in `fit.last_optimizer_message` (assert `"ABNORMAL" in fit_abn.last_optimizer_message.upper()`!), assert `fit_abn.status == "OPT_TRUNCATED"`, AND pass it directly into `evaluate_relation_revocation` verifying **`UNASSESSED`**! Keep existing `_BudgetExceeded`, `maxiter=1`, and `OPT_FAILED` revocation controls too!

### 9. `P1-7` — Assert Registered-Scope False-Relation & Valid-Prior Accounting + `C_low` Receipt Survival in `G0 #13` (`scripts/run_u6_g0_receipts.py`)
- Explicitly assert on Track-A P2 smoke:
  - `NoPrior` arms: `false_relation_total == 0`, `false_relation_revoked == 0`, `valid_prior_total == 0`, `valid_prior_destroyed == 0`.
  - `WithPrior` arms (`U6_Tree_WithPrior`, `AdaptiveFlat_WithPrior`, `AdaptiveFlat_WithPrior_MatchedRevision`): `false_relation_total == 2`, `false_relation_revoked == 2`, `valid_prior_total == 7`, `valid_prior_destroyed == 0`, `valid_exact_destroyed == 0`, `valid_limiting_destroyed == 0`, `valid_relations_revoked == 0`.
- Explicitly assert on Track-B P2 smoke:
  - `NoPrior` arms: `false_relation_total == 0`, `valid_prior_total == 0`.
  - `WithPrior` arms: `false_relation_total == 1`, `false_relation_revoked == 1`, `valid_prior_total == 7`, `valid_prior_destroyed == 0`.
- On `tree_anc` ancestor preservation check: run through `E05` AND `E06`, assert `c_low_id in tree_anc.nodes`, `tree_anc.nodes[c_low_id].origin_receipt.certified is True`, and `c_low_id` is addressable via `tree_anc._build_dictionary().active_index(c_low_id)`.

## Mandatory Verification Before Returning
Run with single-threaded BLAS (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src`):
1. `pytest -v tests/test_u6_foundation_g0.py tests/test_u6_engines_g0.py` — MUST pass `20/20` (or more if new unit tests added).
2. Run a direct targeted verification script proving ALL 9 Codex re-audit counterexamples (`P0-6, P0-7, P0-8, P0-11, P1-3, P1-4, P1-5, P1-6, P1-7`) now pass!
3. Check `git diff --stat` confirming ONLY files in the allowed whitelist were modified and ZERO sealed U4/U5 files were touched.
4. Report exact file changes, line-level summary of each fix, and exact command outputs back to Neon.
