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

---

# Appendix A: Verbatim Independent Tier-1 Codex `read-only` Sign-Off (`02_codex_audit.md`)

- **Audited commit SHA**: `802ee8feff9aefae2219233ceefbd35f97c9d1a2`
- **Overall Tier-1 audit verdict**: `PASS`
- **Remaining P0 count**: `0`
- **Remaining P1 count**: `0`

**R4-P1-01 is closed on both engines.** The same in-memory replay reproduced the original defect at `d38287363`: both engines returned `abstain` but still served the retained trial. At the audited pin, both readers withhold predictions without deleting the trial or its provenance. This resolves the finding in `workflow/03_diagnosis/batch_004_u5_phase1_closure_pass/03_web_diagnosis.md:14,36,47`.

| Check | Verified result | Evidence |
|---|---|---|
| Default-budget exhaustion | After installing a four-row `trial_grounded` branch, both engines returned `abstain` with `budget_exhausted=True` at 96 precharged candidate evaluations. Both readers returned `abstained`, `predictions=None`, and `certified_closure=False`. The retained trial and entire prior registry were unchanged. Both state digests and the affected Tree execution-closure digest changed. Unrelated predictions and Tree execution-closure digests were unchanged. | `tests/test_u5_engines_g0.py:1497,1512,1524`, `src/hegel_machine/u5/u5_adaptive_flat.py:1077,1107`, `src/hegel_machine/u5/u5_tree_engine.py:399,524,539` |
| Zero budget and no winner | Both engines suppressed the retained trial on both readers. `budget_exhausted` was `True` at zero candidate budget and `False` for the non-exhausted no-winner case. | `tests/test_u5_engines_g0.py:1533,1546` |
| Recovery | Both engines cleared abstention and restored valid predictions on both readers after `updated` and after authorized `archived_reemergence_reuse`. Tree also recovered through both validated retroactive and trial sibling propagation. | `tests/test_u5_engines_g0.py:1559`, `src/hegel_machine/u5/u5_adaptive_flat.py:1229,1954`, `src/hegel_machine/u5/u5_tree_engine.py:693,1630,1672` |
| Authorized incumbent | With `has_incumbent_authority=True`, both engines returned `incumbent_keep` with `budget_exhausted=True` under the frozen budget. Both readers preserved identical valid predictions and certification. | `src/hegel_machine/u5/u5_prior_quarantine.py:674`, `tests/test_u5_engines_g0.py:2674,2677` |
| Locked runner | Both trial-only abstentions scored `status="abstained"`, `rmse=None`, `utility=0.0`, and `certified_closure=False`. Both runs had **0** contract errors, **0** incorrect closures, and **0** protected-B1 violations. | `src/hegel_machine/u5/u5_runner.py:140,151,154,157,212,218,224`, `tests/test_u5_engines_g0.py:2714,2726` |
| Telemetry | Post-event scoring and protected-B1 reads added **0** ledger charges on either engine. In-event instrumentation reconciled with the recorded charges. | `src/hegel_machine/u5/u5_tree_engine.py:391`, `tests/test_u5_engines_g0.py:2548,2596,2601` |
| Pin and diff | `HEAD` and the local `origin/paper2/hegel-u5-tree-duality` ref matched the exact pin. `git status --short` was empty before and after. Only **2/9** U5 modules changed versus the accepted pin. The other seven were byte-identical. | `src/hegel_machine/u5/u5_adaptive_flat.py:1936`, `src/hegel_machine/u5/u5_tree_engine.py:1655` |
| Four-suite pytest | **181/181 passed**. `tests/test_u5_foundation_g0.py` 34, `tests/test_u5_engines_g0.py` 84, `tests/test_u4_core_contracts.py` 48, `tests/test_u4_benchmark_worlds.py` 15. Used a path-only `tmp_path` stand-in without changing test bodies or assertions. | `tests/test_u4_core_contracts.py:1210,1222` |
| In-memory G0 and receipt | **13/13 passed**. All **9/9** module hashes matched the `HEAD` blobs, and the committed receipt matched its `HEAD` blob byte-for-byte. The replay matched every non-timing field. | `scripts/run_u5_g0_receipts.py:610,634,672`, `workflow/03_diagnosis/batch_005_u5_abstention_output_closure/g0_receipts.json:5,6,138,150` |
| Paper-1 isolation | **0 sealed U4 files changed** from the confirmed merge-base `48a8a5bf59c8d9ceeb5abc5b564d621de7e40fe2`. | `workflow/ROADMAP.md:4,6` |

Manifest SHA-256 matched `53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3`. Both receipts reported `performance_sweeps_executed: false`. No repository files were modified, and neither `u5dev` nor `u5conf` was run.

---

# Appendix B: Verbatim Phase-1 Gate G0 Verification Receipt (`g0_receipts.json`)

```json
{
  "stage": "U5_Phase1_Implementation_and_G0_Verification",
  "generated_at_utc": "2026-12-05T08:51:03.962736+00:00",
  "elapsed_seconds": 46.626,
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
    "u5_coding_and_eb.py": "182ab1502e07cab7f3973c203d187384b73e465aaaaa3c305b9f543cf3cc76d5",
    "u5_prior_quarantine.py": "e006f534513a826078d0c548b3e872d7085852e974b4d26df77082956e5ea5d8",
    "u5_shared_proposer.py": "ca36dd4247ff81c51ede58fb5bff8964057551c17801a02b773a153bc9b5c6bc",
    "u5_benchmark_worlds.py": "ffa6413a23542ca3d26458a34bf031b11aa17937101c1855fe267286f55a4aa2",
    "u5_adaptive_flat.py": "3922a8e37ea9ef832b1e0135a06e465cbdd1ef3d92758b9df3fb28c1a5980d8a",
    "u5_tree_engine.py": "c48dd323abc0ca2c232f18005f307c747b7c10a0365030cd1c01ecb5e7b3c022",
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
      "U5_Tree_WithPrior": 0.8038961201601867,
      "U5_Tree_NoPrior": 0.804748572668271,
      "AdaptiveFlat_WithPrior": 0.8038961201601867,
      "AdaptiveFlat_NoPrior": 0.804748572668271,
      "RigidTopDown_Tree": 0.5682486798245832
    },
    "single_lineage_records": {
      "U5_Tree_WithPrior": {
        "lineage_idx": 0,
        "regime": "P2_OutdatedPartialPrior",
        "arm": "U5_Tree_WithPrior",
        "overall_utility": 0.8038961201601867,
        "scarce_shot_utility": 0.7279767195841043,
        "event4_sibling_utility": 0.31193395277745295,
        "solve_count": 243,
        "candidate_eval_count": 209,
        "sibling_b_noninterference_violations": 0,
        "false_relation_revoked": 0,
        "false_relation_total": 1,
        "valid_prior_destroyed": 0,
        "valid_prior_total": 3,
        "scope_errors": 0,
        "false_branch_count": 10,
        "event5_exception_recovered": false,
        "incorrect_closure_count": 0,
        "auxiliary_eval_count": 2066,
        "cpu_ms": 8477.471748919925,
        "wall_ms_total": 9550.504859013017
      },
      "U5_Tree_NoPrior": {
        "lineage_idx": 0,
        "regime": "P2_OutdatedPartialPrior",
        "arm": "U5_Tree_NoPrior",
        "overall_utility": 0.804748572668271,
        "scarce_shot_utility": 0.7196284995404558,
        "event4_sibling_utility": 0.35756017464285805,
        "solve_count": 223,
        "candidate_eval_count": 185,
        "sibling_b_noninterference_violations": 0,
        "false_relation_revoked": 0,
        "false_relation_total": 0,
        "valid_prior_destroyed": 0,
        "valid_prior_total": 0,
        "scope_errors": 0,
        "false_branch_count": 9,
        "event5_exception_recovered": false,
        "incorrect_closure_count": 0,
        "auxiliary_eval_count": 1632,
        "cpu_ms": 6906.439909624169,
        "wall_ms_total": 7872.133479919285
      },
      "AdaptiveFlat_WithPrior": {
        "lineage_idx": 0,
        "regime": "P2_OutdatedPartialPrior",
        "arm": "AdaptiveFlat_WithPrior",
        "overall_utility": 0.8038961201601867,
        "scarce_shot_utility": 0.7279767195841043,
        "event4_sibling_utility": 0.31193395277745295,
        "solve_count": 243,
        "candidate_eval_count": 209,
        "sibling_b_noninterference_violations": 0,
        "false_relation_revoked": 0,
        "false_relation_total": 1,
        "valid_prior_destroyed": 0,
        "valid_prior_total": 3,
        "scope_errors": 0,
        "false_branch_count": 10,
        "event5_exception_recovered": false,
        "incorrect_closure_count": 0,
        "auxiliary_eval_count": 1969,
        "cpu_ms": 9500.681084929965,
        "wall_ms_total": 10537.474120035768
      },
      "AdaptiveFlat_NoPrior": {
        "lineage_idx": 0,
        "regime": "P2_OutdatedPartialPrior",
        "arm": "AdaptiveFlat_NoPrior",
        "overall_utility": 0.804748572668271,
        "scarce_shot_utility": 0.7196284995404558,
        "event4_sibling_utility": 0.35756017464285805,
        "solve_count": 223,
        "candidate_eval_count": 185,
        "sibling_b_noninterference_violations": 0,
        "false_relation_revoked": 0,
        "false_relation_total": 0,
        "valid_prior_destroyed": 0,
        "valid_prior_total": 0,
        "scope_errors": 0,
        "false_branch_count": 9,
        "event5_exception_recovered": false,
        "incorrect_closure_count": 0,
        "auxiliary_eval_count": 1535,
        "cpu_ms": 4653.5093049751595,
        "wall_ms_total": 5131.284355942626
      },
      "RigidTopDown_Tree": {
        "lineage_idx": 0,
        "regime": "P2_OutdatedPartialPrior",
        "arm": "RigidTopDown_Tree",
        "overall_utility": 0.5682486798245832,
        "scarce_shot_utility": 0.6066227989081154,
        "event4_sibling_utility": 0.31193395277745295,
        "solve_count": 263,
        "candidate_eval_count": 169,
        "sibling_b_noninterference_violations": 0,
        "false_relation_revoked": 0,
        "false_relation_total": 1,
        "valid_prior_destroyed": 0,
        "valid_prior_total": 3,
        "scope_errors": 0,
        "false_branch_count": 15,
        "event5_exception_recovered": false,
        "incorrect_closure_count": 0,
        "auxiliary_eval_count": 2174,
        "cpu_ms": 6669.0329780685715,
        "wall_ms_total": 7301.883258012822
      }
    },
    "single_lineage_digest": "4c100cfe89494ee8e6e8f140ca4d0e4c5ff3c0c6adfb00b4e2300636ce0c0989",
    "single_lineage_gate_wiring_verdict": "TEST_ONLY",
    "single_lineage_retroactive_propagations": 0,
    "single_lineage_trial_propagations": 0,
    "single_lineage_noninterference_audits": 42,
    "single_lineage_noninterference_violations": 0,
    "single_lineage_revoked_false_relations": []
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
