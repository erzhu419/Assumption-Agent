# Neon Surgical Harness Prompt (Astra Cycle #2) — Codex `gpt-6.2-astra` (`ultra`, `workspace-write`)
## Closing Sole Remaining Edge Case: `P0-7` (`1 P0, 0 P1, 0 P2` -> `0 P0, 0 P1, 0 P2`)

**Status**: Independent Tier-1 Codex `read-only` confirmation (`10_codex_final_confirm_report.md` on `dd3560229` / `5344ea7a2`) closed **EVERY P1 (`0 P1`), EVERY P2 (`0 P2`), and 10/11 P0s**, leaving ONLY **ONE** concrete `P0-7` edge case!

## Hard Constraints & Strict 3-File Whitelist
1. **Allowed files ONLY** (do NOT touch any other file):
   - `src/hegel_machine/u6/u6_tree_engine.py`
   - `src/hegel_machine/u6/u6_adaptive_flat.py`
   - `scripts/run_u6_g0_receipts.py`
2. **HARD BAN**:
   - ZERO edits to sealed Paper-1 U4, sealed Paper-2 U5, `workflow/ROADMAP.md`, `U6_FROZEN_SPEC_v5.md`, or `workflow/loop_state_code.json`.
   - Do NOT run `git commit` or `git push` (Neon will verify, commit exact pins, regenerate receipts, and run the independent `read-only` confirmation pass).
   - NEVER open `u6dev` (`30550000+`), `u6conf` (`30650000+`), or `u6real` (`30750000+`) seeds.

## Exact Reproduction of the Sole Remaining `P0-7` Edge Case
From `10_codex_final_confirm_report.md`:
> Run three 27-row batches with distinct UIDs, identical covariates, and zero labels. Change only the third batch's nine assessment labels to `100`. Both engines fail the third certification and store a dependency on unminted concept `0003` while the live route remains `0002`. In Flat, the deployed wire is byte-identical and there is no support shift, yet epoch `1 → 2` causes an `OK` Type-15 fit scoped to epoch 1 to be marked `UNASSESSED` with `relation_scope_expired_at_epoch`. The engine advances the epoch from the planned route before assessment, then keeps that planned binding even when no concept is minted. See `u6_adaptive_flat.py:437` and `u6_tree_engine.py:507`.

## Neon's Approved Surgical Architecture (Fix BOTH Defects Cleanly in Both Engines!)

1. **Do NOT plan a duplicate new concept ID when the predictor & support did NOT change and an existing routed concept already represents this exact domain state**:
   - Let `prev_route_cid = self.routing_table.get(domain_id)` (in `U6TreeEngine`) / `self.domain_latest_concept_id.get(domain_id)` (in `AdaptiveFlatEngine`).
   - Check `can_reuse_existing_concept = (authority_eligible and prev_dep is not None and not predictor_changed and not support_shifted and prev_route_cid is not None and prev_route_cid in self.nodes/self.concepts)`.
   - If `can_reuse_existing_concept` is `True`:
     - Set `planned_cid = prev_route_cid` (REUSE the existing routed concept — do NOT allocate `concept_mint_counter + 1`!).
     - Compute `planned_r_digest` from `planned_cid` (and its existing `sublates` in Tree) and `planned_dep_digests = (planned_cid,)`.
     - Notice `planned_r_digest == prev_dep.routing_digest` AND `planned_dep_digests == prev_dep.dependency_digests` AND `predictor_changed == False` AND `support_shifted == False` -> **`domain_epoch_id` does NOT spuriously advance!** (So an `OK` relation scoped to the current epoch IS properly assessed instead of falsely expired!)
     - If `receipt.certified` is `True`: do NOT mint a duplicate concept; keep `minted_cid = prev_route_cid` (and in `U6TreeEngine`, update `self.nodes[prev_route_cid].origin_receipt = receipt` so live origin-receipt verification matches the newly certified receipt!).
   - Otherwise (when `authority_eligible` and `prev_dep is None or predictor_changed or support_shifted or prev_route_cid not in nodes/concepts`):
     - Allocate `planned_cid = f"tree_c_{self._concept_mint_counter + 1:04d}"` (or `flat_c_...`) as before!
     - Because `prev_dep is None` OR `predictor_changed` OR `support_shifted` OR `prev_route_cid` is missing, any genuine route/dependency change relative to `prev_dep` STILL increments `domain_epoch_id` before assessment!

2. **NEVER store an unminted `planned_cid` in `self.deployed[domain_id]` (or leave a stale `store.active_receipt`) when certification FAILS (`not receipt.certified`)**:
   - If `is_abundant` and `not receipt.certified`:
     - Immediately clear `store.active_receipt = None` (failing fresh assessment revokes any prior active deployment certification!).
     - Set `minted_cid = winner.concept_id` (an actually existing concept ID if `winner` referenced one, or `None` — NEVER the unminted `planned_cid`!).
     - Recompute `deployed_r_digest` and `deployed_dep_digests` strictly from ACTUAL existing state (e.g., `actual_cid = self.routing_table.get(domain_id)` / `self.domain_latest_concept_id.get(domain_id)` if `actual_cid` exists in `nodes`/`concepts`, else `minted_cid`; NEVER reference an unminted concept ID in `routing_digest`, `dependency_digests`, or `concept_id`!).
   - Verify invariant: at EVERY point after `observe_event`, for every `cid` in `dep.dependency_digests` (and `dep.concept_id` if not `None`), `cid` MUST exist in `self.nodes` (Tree) or `self.concepts` (Flat)!

3. **Update `G0 #6` (`scripts/run_u6_g0_receipts.py`)**:
   - Update the 3-batch repeated-zero-label test in `G0 #6` to test BOTH:
     - (a) 3rd batch PASSES cert -> route & dependency stay valid on `0002`, epoch does NOT drift without a real change (while genuine route/predictor changes from batch 1 -> batch 2 advance epoch `0 -> 1`, and a genuine predictor/concept change advances epoch `1 -> 2`!), AND live `predict_domain` returns `is_cert == True` (and `False` if `0002` is removed from `nodes`/`concepts`);
     - (b) Codex's exact reproduction: 3rd batch FAILS cert (`+100` on 9 assessment labels) with an epoch-1-scoped Type-15 relation registered -> in BOTH `U6TreeEngine` and `AdaptiveFlatEngine`:
       1. `epoch` stays `1` (NO false `1 -> 2` advance!),
       2. `dep.certified_closure is False`, `store.active_receipt is None`,
       3. NO unminted concept ID (`0003`) appears in `dep.concept_id` or `dep.dependency_digests` (every ID in `dep.dependency_digests` exists in `nodes`/`concepts`),
       4. The epoch-1-scoped Type-15 relation is ACTUALLY assessed (status != `"UNASSESSED"` with `relation_scope_expired_at_epoch`!)!

## Mandatory Verification Before Returning
Run with single-threaded BLAS (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src`):
1. `pytest -v -s -p no:cacheprovider tests/test_u6_foundation_g0.py tests/test_u6_engines_g0.py` -> ALL `21/21` PASS!
2. Direct check of Codex's exact 3-batch failed-3rd-assessment reproduction (with epoch-1-scoped Type-15 relation) on BOTH `U6TreeEngine` and `AdaptiveFlatEngine` -> PASS!
3. Confirm `git diff --stat` modifies ONLY the 3 whitelisted files and `git diff --check` exits `0`.
