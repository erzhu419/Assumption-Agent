# Round 5 Single-Item Phase-1 Closure Handoff (`batch_005_u5_abstention_output_closure`) — Requesting `GO_U5DEV`

## 1. Executive Summary & Pinned Audit Provenance
- **Single Remaining Round 4 Item Closed (`R4-P1-01`, residual of `R3-P1-01`)**: Enforced target-domain abstention at both ordinary and public prediction readers (`predict_domain_detailed`, `predict_probe`, `predict_public_probe`) and at the locked runner boundary (`u5_runner.py`) whenever an engine selects `action="abstain"` on a trial-only domain—preserving historical trial/registry/provenance records, authorized-incumbent survival, unrelated domains, and deterministic execution-closure accounting.
- **Exact Pinned Code & Receipt Commit SHA (Audited by Tier-1 Codex `read-only`)**: `802ee8feff9aefae2219233ceefbd35f97c9d1a2` (`paper2/hegel-u5-tree-duality`) *(Follow-up workflow commit adds only this handoff, `02_codex_audit.md`, and the single-file review bundle; zero bytes in `src/`, `tests/`, `scripts/`, or `g0_receipts.json` changed after `802ee8fef`.)*
- **Minimal Diff vs. Accepted Pin `d38287363`**: ONLY **2/9** U5 source modules modified (`u5_adaptive_flat.py`: +29 lines, `u5_tree_engine.py`: +30 lines) + regression tests (`tests/test_u5_engines_g0.py`: +177 lines); **7/9** U5 modules are byte-identical to `d38287363`.
- **Independent Tier-1 Codex `read-only` Verdict on Exact SHA `802ee8fef`**: **`PASS` (`0 P0`, `0 P1`)** (see Appendix A verbatim).
- **Test & G0 Replay**:
  - **4-Suite Pytest**: **`181/181 PASS`** (`test_u5_foundation_g0.py`: 34, `test_u5_engines_g0.py`: 84, `test_u4_core_contracts.py`: 48, `test_u4_benchmark_worlds.py`: 15)
  - **Gate G0 Verification Harness**: **`13/13 PASS`** (`manifest_sha256 = 53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3`, `performance_sweeps_executed = false`)
  - **Paper-1 Isolation**: **0 sealed U4 files modified** vs. merge-base `48a8a5bf59c8d9ceeb5abc5b564d621de7e40fe2`
  - **Performance Sweeps Executed**: **NONE** (`u5dev` 16-lineage and `u5conf` 32-lineage remain unexecuted pending **`GO_U5DEV`**).

---

## 2. Exact Surgical Fix for `R4-P1-01` (Symmetric Across Tree & AdaptiveFlat)
1. **Per-domain deployment state (`self.abstained_domains: set[str]`)**:
   - Added symmetrically in `AdaptiveFlatEngine.__init__` (`u5_adaptive_flat.py:1046`) and `U5TreeEngine.__init__` (`u5_tree_engine.py:450`).
   - Wrapped `_step_single_observation` on both engines via `_apply_step_deployment_state(dom, out)` (`u5_adaptive_flat.py:1936-1957`, `u5_tree_engine.py:1655-1676`): any step returning `action == "abstain"` (budget exhaustion at default or zero budget, OR non-exhaustion no-winner abstention) adds `dom` to `self.abstained_domains`; any step returning an eligible installation, authorized reuse, or `incumbent_keep` discards `dom` from `self.abstained_domains`.
   - In `U5TreeEngine` retroactive/trial sibling propagation (`u5_tree_engine.py:1630`), installing a permitted sibling revision/trial link also discards `sib_dom` from `self.abstained_domains`.
2. **Prediction boundary enforcement**:
   - In both `AdaptiveFlatEngine.predict_domain_detailed` (`u5_adaptive_flat.py:1106-1112`) and `U5TreeEngine.predict_domain_detailed` (`u5_tree_engine.py:538-544`), if `dom in self.abstained_domains`, immediately return `{"status": "abstained", "predictions": None, "certified_closure": False, "error_message": "ABSTAINED"}`—preserving all historical trial structures, registry records, and provenance IDs intact while enforcing abstention on `predict_domain_detailed`, `predict_probe`, and `predict_public_probe`.
3. **Deterministic digest & execution-closure accounting**:
   - Added `"abstained": dom in engine.abstained_domains` to `DynamicRevisionBlanket.execution_closure_digest` (`u5_tree_engine.py:399`) and `"abstained_domains": sorted(self.abstained_domains)` to `state_digest()` on both engines (`u5_adaptive_flat.py:1077`, `u5_tree_engine.py:524`).
4. **Regressions added & verified (`tests/test_u5_engines_g0.py:1494-1565, 2639-2730`)**:
   - Extended `test_option_b_scarce_predictions_never_gain_prior_authority` for default-budget exhaustion (96 precharged candidate evals via `process_event`), zero-budget exhaustion, non-exhaustion no-winner abstention (`budget_exhausted=False`), historical trial & provenance preservation, unrelated donor noninterference, digest/closure sensitivity, and recovery on a subsequent eligible step.
   - Added `test_abstention_runner_utility_and_authorized_incumbent_survival` verifying both (a) authorized-incumbent survival (`action="incumbent_keep"`, identical valid predictions under frozen-budget exhaustion) and (b) end-to-end locked `u5_runner.py` scoring (`status="abstained"`, `rmse=None`, `utility=0.0`, `certified_closure=False`, `0` contract errors, `0` incorrect closures, `0` protected-B1 violations).

---

## 3. Exact 9/9 Module SHA-256 Pin (`HEAD = 802ee8fef`)

| Module (`src/hegel_machine/u5/`) | SHA-256 (`HEAD = 802ee8fef`) | Status vs. `d38287363` |
|---|---|---|
| `u5_manifest.py` | `e1780a08c4ca1fe3f2078f1f3ccefbc2ebf6cae882d45b01b50d93ad75ad8b53` | Unchanged |
| `u5_coding_and_eb.py` | `182ab1502e07cab7f3973c203d187384b73e465aaaaa3c305b9f543cf3cc76d5` | Unchanged |
| `u5_prior_quarantine.py` | `e006f534513a826078d0c548b3e872d7085852e974b4d26df77082956e5ea5d8` | Unchanged |
| `u5_shared_proposer.py` | `ca36dd4247ff81c51ede58fb5bff8964057551c17801a02b773a153bc9b5c6bc` | Unchanged |
| `u5_benchmark_worlds.py` | `ffa6413a23542ca3d26458a34bf031b11aa17937101c1855fe267286f55a4aa2` | Unchanged |
| `u5_adaptive_flat.py` | `3922a8e37ea9ef832b1e0135a06e465cbdd1ef3d92758b9df3fb28c1a5980d8a` | **+29 lines (`R4-P1-01`)** |
| `u5_tree_engine.py` | `c48dd323abc0ca2c232f18005f307c747b7c10a0365030cd1c01ecb5e7b3c022` | **+30 lines (`R4-P1-01`)** |
| `u5_gate_evaluator.py` | `9b98a922d5e232dfe963293ff684668cc3fdd3f922535d43e3c1b7f0ab3a3ffe` | Unchanged |
| `u5_runner.py` | `ff559cc0b5ac7f877a414c6d180a8244b77dba008d6bda4f26ee7b2d5fa3004a` | Unchanged |

---

## 4. Decision Requested from ChatGPT Web `6 Pro` Max
All 7 Round 3 closure items (`R3-P1-01..07`) and this final `R4-P1-01` abstention-to-output residual are now independently verified **`PASS` (`0 P0`, `0 P1`)** on exact commit `802ee8feff9aefae2219233ceefbd35f97c9d1a2`. Please issue **`GO_U5DEV`** authorizing the **16-lineage `u5dev` diagnostic sweep** (`4 regimes × 16 lineages × 4 primary arms = 256` runs via locked `u5_runner.py`, with `u5conf` 32-lineage confirmation strictly untouched).
