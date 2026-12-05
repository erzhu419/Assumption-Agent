# Round 4 Finite Phase-1 Closure Handoff (`batch_004_u5_phase1_closure_pass`) — Requesting `GO_U5DEV`

## 1. Executive Summary & Pinned Audit Provenance
- **Project**: Hegel Machine U5 — *Bounded-Resource Living-Tree Grounding, Scope Restriction, and Provenance-Aware Sublation of Uncertain External Priors* (Route A)
- **Repository & Branch**: `https://github.com/erzhu419/Assumption-Agent` (`paper2/hegel-u5-tree-duality`)
- **Pinned Code & Receipt Commit SHA (Audited by Tier-1 Codex `read-only`)**: `d38287363ce273b877a3a31d0cfe78791e12efb6` *(Note: only this handoff and `04_codex_final_signoff.md` are added in the follow-up workflow commit; zero bytes in `src/`, `tests/`, `scripts/`, or `g0_receipts.json` changed after `d38287363`.)*
- **Paper-1 Sealed Merge-Base**: `48a8a5bf59c8d9ceeb5abc5b564d621de7e40fe2` (**0 sealed U4 files modified** across `m11_*`, `m12_*`, `u4_*`, `tests/test_u4_*`)
- **Independent Tier-1 Codex `read-only` Verdict on Exact SHA `d38287363`**: **`PASS` (`0 P0`, `0 P1`)** (see Section 2 of this bundle: verbatim `04_codex_final_signoff.md`)
- **Test & G0 Replay**:
  - **4-Suite Pytest**: **`179/179 PASS`** (`test_u5_foundation_g0.py`: 34, `test_u5_engines_g0.py`: 82, `test_u4_core_contracts.py`: 48, `test_u4_benchmark_worlds.py`: 15; `+39` new tests since Round 3's 140)
  - **Gate G0 Verification Harness**: **`13/13 PASS`** (`manifest_sha256 = 53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3`, `performance_sweeps_executed = false`)
  - **Performance Sweeps Executed**: **NONE** (`u5dev` 16-lineage and `u5conf` 32-lineage remain completely unexecuted pending your **`GO_U5DEV`** ruling).

---

## 2. Exact 9/9 Module SHA-256 Pin (Verified Byte-Identical to Commit `d38287363`)

| Module (`src/hegel_machine/u5/`) | SHA-256 (`HEAD = d38287363`) |
|---|---|
| `u5_manifest.py` | `e1780a08c4ca1fe3f2078f1f3ccefbc2ebf6cae882d45b01b50d93ad75ad8b53` |
| `u5_coding_and_eb.py` | `182ab1502e07cab7f3973c203d187384b73e465aaaaa3c305b9f543cf3cc76d5` |
| `u5_prior_quarantine.py` | `e006f534513a826078d0c548b3e872d7085852e974b4d26df77082956e5ea5d8` |
| `u5_shared_proposer.py` | `ca36dd4247ff81c51ede58fb5bff8964057551c17801a02b773a153bc9b5c6bc` |
| `u5_benchmark_worlds.py` | `ffa6413a23542ca3d26458a34bf031b11aa17937101c1855fe267286f55a4aa2` |
| `u5_adaptive_flat.py` | `fbaed0afdb2a4a08666bd7a7660971eb6fb155596501d5f0c7c84335874944f9` |
| `u5_tree_engine.py` | `abe083f3ed9620adc85d8978224ef04dd0dec7770efc70bb8f255d6bce5241f5` |
| `u5_gate_evaluator.py` | `9b98a922d5e232dfe963293ff684668cc3fdd3f922535d43e3c1b7f0ab3a3ffe` |
| `u5_runner.py` *(new locked stream-to-gate runner)* | `ff559cc0b5ac7f877a414c6d180a8244b77dba008d6bda4f26ee7b2d5fa3004a` |

---

## 3. Complete Closure of Round 3 Finite 7-Item Checklist (`R3-P1-01..07`) + Round 4 Audit Hardening

All 7 items from your Round 3 `OPTION_B_BEFORE_U5DEV` closure list—plus the 2 P0 and 3 P1 edge cases surfaced during our intermediate Round 4 Tier-1 audit on `cfd557c4b` and subsequently closed via `gpt-6.2-astra` @ `ultra`—are now verified `PASS` by fresh independent Tier-1 Codex `read-only` on `d38287363`:

| Item | Round 3 Requirement | Closure Implemented & Independently Verified on `d38287363` |
|---|---|---|
| **`R3-P1-01`** | **Option B Capability Split** (scarce-shot `trial_grounded` prediction vs. certified target/donor/closure authority) + positive revision G0 check | Both `U5TreeEngine` and `AdaptiveFlatEngine` deploy eligible donor-backed 4-row `trial_grounded` branches (`a_c=0`, no target receipt, no donor/incumbent/archive/closure authority) while blocking raw unverified priors and overlapping evidence. G0 #13 (`13_package_to_proposer_reachability_and_option_b_positive_revision`) proves 1 certified 20-row retroactive sibling update (`validated_propagations=1`, `max_probe_revision=3.0`) and 1 separate 4-row `trial_link` update (`trial_propagations=1`, `max_probe_revision=3.0`) with zero protected-sibling execution-closure drift. **Hardened against P0-1**: `PriorHeritageRegistry` now tracks `_deactivated_receipts` and requires live `cur.s_c == "verified_active" and cur.a_c == 1` in `_resolve_verified_record`, preventing any deactivated (`a_c=0`) or `trial_grounded` key from regaining `certified_closure=True` via archived reuse, while preserving transitive receipt provenance across all lifecycle transitions (`u5_prior_quarantine.py:402-417,459-483,583-615,705-783`). |
| **`R3-P1-02`** | **Live Package-to-Proposer Reachability** under unchanged grammar limits (`GRAMMAR_MAX_FRAGMENT_DEPTH=4`) | Rewrote `tpl_quad_hinge_modifier_v2`, `tpl_local_exc_modifier_v2`, and `tpl_damped_wave_family_v2` to fit strictly at depth `4` without raising any grammar cap. Live enumerator reaches all `6/2/3/2` direct templates (`P1/P2/P3/P4`) and all `6` eligible modifier compositions (`G0 #13`). |
| **`R3-P1-03`** | **Canonical Exact-Tick Lattice & 1-ULP Wire Enforcement** | Canonical `Decimal` integer-tick construction yields bit-identical `1.234` (`16` bits) across `(-5,5)` and `(-20,20)`, guard `0.17` (`12` bits), and `nextafter(1.234, +∞)` (`80` bits). Both `authorize_prior_candidate` and `closure_authorized` reject injected 1-ULP parameter and guard faults. |
| **`R3-P1-04`** | **Fixed Data-Independent Measurement Bins** (`fixed_floor_partition`, `DATA_BIN_WIDTH=1e-4`) | Replaced residual-shifted `[r - Δ/2, r + Δ/2]` bins with fixed floor-indexed measurement bins `[kΔ, (k+1)Δ)`. Same-bin pairs yield exact `0.0` bit difference in both Huber and Gaussian likelihoods; discrete PMFs sum to `1.0` within floating-point tolerance; `±1e306` remains finite (Huber) or `+∞` (Gaussian), never `NaN`. |
| **`R3-P1-05`** | **Conditional Robust Posterior Curvature & Selected EB Matrix Retention** | Shared `estimate_conditional_robust_source_prec_sqrt` computes Huber-NLL Fisher/Hessian curvature conditioned on the robust likelihood (`R^T R = 0.04` on contaminated outlier fixture), returns `None` on boundary or non-PD modes (`laplace_invalid_fallback_rho = 0.0`), and retains the selected EB matrix without recomputation on both arms. |
| **`R3-P1-06`** | **Locked Cohort Enforcement + Real End-to-End Stream-to-Gate Runner (`u5_runner.py`)** | `u5_gate_evaluator.py` strictly enforces `n=16` (`dev`) and `n=32` (`confirmation`) unless explicitly overridden (`TEST_ONLY`, `is_primary_decision=False`, non-primary). Locked `u5_runner.py` runs the full 12-event public stream, canonical weights, named Event-4 `A2_retroactive_high_field` endpoint, Event-5 dual-region check, oracle/engine query reconciliation, and feeds real `U5LineageScoreRecord`s into `evaluate_u5_gates` (G0 #12). **Hardened against P0-2, P1-1, P1-2**: (i) **Sealed input boundary (`P0-2`)**: `u5_runner.py` passes strictly `U5PublicProbeInput(domain_id, detached x_probe)` into `engine.predict_public_probe(...)`; `predict_sealed_probe` is removed and passing `U5SealedProbe`/any `y_clean`-bearing object raises `TypeError`; `U5ActiveQueryOracle` uses `__slots__` with metered closures and exposes zero `_physics`/`_ledger`/`_budget`/`_noise_std` attributes. (ii) **Reachable G2 valid-prior destruction + permuted high-field guard (`P1-1`)**: retired records store canonical `scope_guards` and `audit_against_ground_truth(valid_prior_regions=...)` scores overlap with valid `A1_low_field`/`A2_low_field`/`A_lim_ancestor_full` probes (global `A1` retirement or wrong-axis retirement on Event 4 scores `1/3`, while symmetric permutation-equivariant `_infer_high_field_retirement_guard` infers `var_perm[0]` with `0/32` low-field overlap and `0/3` destruction). (iii) **Exact Event-4 B1 attribution (`P1-2`)**: snapshots protected `B1_protected_full` immediately before and immediately after Event 4 (verified on odd lineage `lineage_idx=3` with `swap_23=True`: Event-2-only mutation scores `0`, Event-4-reverted mutation scores `1`). |
| **`R3-P1-07`** | **Complete In-Event Evaluation Telemetry & Non-Duplicated Elapsed Time** | Every in-event prediction across `predict_domain_detailed`, `_candidate_prediction`, `predict_decoded_domain_with_masks`, `execution_closure_digest` (Tree pre/post audits), `authorize_prior_candidate` (support masks in both trial and verified branches), `closure_authorized`, residual computations, and active-query disambiguation is charged to `(candidate_eval_count, verify_count, auxiliary_eval_count)` while post-event read-only calls mutate `0` counters (`P1-3` closed). Wall/CPU time is recorded once per event and excluded from deterministic digests. G3 enforces the labeled `1.15×` solve/eval proxy (`PASS` at `1.15×`, `FAIL` at `1.16×`) alongside full wall/CPU/auxiliary telemetry. |

---

## 4. Roadmap & Claim-Scope Alignment Confirmed
`workflow/ROADMAP.md` has been synchronized with all Round 3 methodological clarifications:
- **Finite mechanism library scope** (bounded grammar & finite template library; no claim of universal physical-law discovery).
- **Fixed measurement bin partition** (`fixed_floor_partition`, `DATA_BIN_WIDTH = 1e-4`).
- **Operational G0 receipt vs. Prop-1 statistical gate** (G0 checks protocol integrity, reachability, and Option B positive revision; comparative performance gates G1–G3 live strictly in `u5dev`/`u5conf`).
- **Exact canonical event row counts & locked cohort sizes** (`u5dev = 16`, `u5conf = 32`).

---

## 5. Specific Decision Requested from ChatGPT Web `6 Pro` Max
Please inspect this bundle (`01_handoff.md`, verbatim Tier-1 `04_codex_final_signoff.md` on `d38287363`, and verbatim `g0_receipts.json`) and issue one explicit gating verdict:
1. **`GO_U5DEV`**: Phase-1 closure is complete (`0 P0`, `0 P1`); authorize execution of the **16-lineage `u5dev` diagnostic sweep** via locked `u5_runner.py` (`4 regimes × 16 lineages × 4 primary arms = 256` runs, keeping `u5conf` 32-lineage confirmation strictly untouched until `u5dev` diagnosis & freeze).
2. **`REVISE_PHASE1_CODE`**: Only if a concrete, reproducible P0 or P1 defect remains on `d38287363` (please cite exact module/line and concrete failure condition).

---

# Appendix A: Verbatim Independent Tier-1 Codex `read-only` Sign-Off (`04_codex_final_signoff.md`)

**Audited commit SHA**: `d38287363ce273b877a3a31d0cfe78791e12efb6`  
**Overall Tier-1 audit verdict**: **PASS**  
**Remaining P0 count**: `0`  
**Remaining P1 count**: `0`

`HEAD` and `origin/paper2/hegel-u5-tree-duality` both matched the pin. `git status --short` was empty before and after the audit. No repository files were modified, and neither performance sweep was run.

| Item | Result | Verification and evidence |
|---|---|---|
| **P0-1 · Deactivated receipt authority** | PASS | On both engines, the eligible 15-row donor trial was `trial_grounded`, `a_c=0`, with no target receipt. All four matching steps, with and without a second deactivation, returned `updated`, never `archived_reemergence_reuse` or certified closure. The active-receipt control did reuse the archive with closure. Direct `ground_trial` blocked archive reuse, and promoting `sha_2` enabled it without reviving `sha_1`. Receipt provenance survived deactivation, trial grounding, unsupported status, and retirement. `src/hegel_machine/u5/u5_prior_quarantine.py:402–417,459–483,583–615,705–783`; `tests/test_u5_engines_g0.py:1490–1593`. |
| **P0-2 · Sealed-truth boundary** | PASS | Instrumented 104 probe calls across both engines, both evaluation modes, and all 12 events per run. Every argument held only `domain_id` and detached `x_probe`. Both engines lacked `predict_sealed_probe` and raised `TypeError` for sealed probes and objects carrying `y_clean`. The oracle exposed only `query`, `remaining_calls`, and `remaining_rows` as public operations. Forbidden attributes were absent. Noisy outputs, evidence IDs, call and row caps, and ledger charges matched. `src/hegel_machine/u5/u5_runner.py:74–83,133–153`; `src/hegel_machine/u5/u5_benchmark_worlds.py:255–277,302–393`; `src/hegel_machine/u5/u5_tree_engine.py:558–565`; `src/hegel_machine/u5/u5_adaptive_flat.py:1127–1133`. |
| **P1-1 · G2 retirement coverage** | PASS | On frozen Event 4, global A1 retirement scored `1/3`, as did wrong-axis retirement, which covered `16/32` A1 low-field rows. Both live paths inferred the permuted axis `var_perm[0] = 1`, with `0/32` low-field overlap and destruction `0/3`. Symmetric ties abstained in both column orders. N1 and alternate saturation retirements each scored `0/3`. `src/hegel_machine/u5/u5_adaptive_flat.py:324–386,2319–2322`; `src/hegel_machine/u5/u5_tree_engine.py:2161–2164`; `src/hegel_machine/u5/u5_prior_quarantine.py:824–846`. |
| **P1-2 · Event-4 B1 attribution** | PASS | On odd lineage 3, an Event-2-only B1 change produced `0` Event-4 violations. Reverting that change during Event 4 produced `1`. Both engines matched. `src/hegel_machine/u5/u5_benchmark_worlds.py:1103–1127`; `src/hegel_machine/u5/u5_runner.py:74–83,133–151`. |
| **P1-3 · Evaluation telemetry** | PASS | Instrumented all three prediction entry points and reconciled in-event work, including digest, authorization, closure support, residuals, and query disambiguation. G0 #13 `(candidate, verify, auxiliary)` totals were Tree `(17, 4, 184)` and Flat `(13, 3, 161)`. Across the 12-event P2 lineage, they were `(225, 4, 1294)` and `(248, 5, 2507)`. Post-event public predictions and ledger-free Tree digests changed no counters. `src/hegel_machine/u5/u5_tree_engine.py:388–393,702–713,1680–1683,2110–2114`; `src/hegel_machine/u5/u5_adaptive_flat.py:668–677,788–799,2027–2033,2141–2152`; `scripts/run_u5_g0_receipts.py:330–386`. |
| **R3-P1-01 · Trial authority** | PASS | Both four-row trials predicted with donor provenance but no target receipt, donor authority, closure, or archive shortcut. Raw unverified priors and overlapping evidence were blocked. G0 #13 produced one certified 20-row sibling revision and one four-row `trial_link` without protected-sibling drift. `tests/test_u5_engines_g0.py:1360–1484`; `scripts/run_u5_g0_receipts.py:330–386`. |
| **R3-P1-02 · Live proposer reachability** | PASS | The production enumerator reached `6/2/3/2` direct templates and all six eligible modifier compositions. All three rewritten v2 templates reached depth 4 under unchanged limits. `src/hegel_machine/u5/u5_manifest.py:67–72`; `src/hegel_machine/u5/u5_benchmark_worlds.py:696–751`; `src/hegel_machine/u5/u5_shared_proposer.py:1190–1306`. |
| **R3-P1-03 · Canonical ticks** | PASS | Both boxes produced exactly `1.234`. Parameter, guard, and one-ULP-off wire values used `16/12/80` bits. One-ULP parameter and guard faults failed both authorization and closure. `src/hegel_machine/u5/u5_coding_and_eb.py:257–278,587–612`; `src/hegel_machine/u5/u5_adaptive_flat.py:536–566,806–821`. |
| **R3-P1-04 · Fixed measurement bins** | PASS | Both likelihoods returned exactly `0.0` bits difference within a bin and normalized to one within floating-point tolerance. At `±1e306`, Huber stayed finite and Gaussian returned `+∞`, not NaN. `src/hegel_machine/u5/u5_coding_and_eb.py:1180–1187,1190–1255,1270–1330`. |
| **R3-P1-05 · Robust curvature** | PASS | Both engines shared the conditional robust curvature path. The contaminated fixture yielded \(R^\top R = 0.04\). Boundary and non-positive-definite modes returned `None`. Both reused the selected EB matrix without recomputing it. `src/hegel_machine/u5/u5_adaptive_flat.py:953–1004`; `src/hegel_machine/u5/u5_coding_and_eb.py:1670–1727`. |
| **R3-P1-06 · Locked cohorts and runner** | PASS | Synthetic confirmation `n=8` with an override was `TEST_ONLY` and non-primary. Without an override it failed. Complete synthetic `16/32` cohorts passed. Real lineage records matched event and scarce-role weights, the named Event-4 endpoint, both Event-5 regions, and oracle totals. G0 #12 ran the real records through the evaluator. `src/hegel_machine/u5/u5_gate_evaluator.py:221–243,315–346,558–578`; `src/hegel_machine/u5/u5_runner.py:170–218,234–254`; `scripts/run_u5_g0_receipts.py:554–576`. |
| **R3-P1-07 · Compute and elapsed time** | PASS | Post-fit work charged two auxiliary evaluations and conditional curvature charged four. Single- and multi-batch events each recorded elapsed time once, outside deterministic digests. G3 passed the solve/eval proxy at `1.15×` and failed at `1.16×`. `tests/test_u5_foundation_g0.py:590–644`; `src/hegel_machine/u5/u5_gate_evaluator.py:469–489,609–622`. |
| **Prior P0/P1 invariants** | PASS | Wire binding, exact receipts, positional evidence IDs, donor overlap rejection, authorized archive reuse, budget caps, neutral identifiers, and seed isolation passed. `tests/test_u5_foundation_g0.py:359–436,865–906,1015–1044,1468–1481`; `tests/test_u5_engines_g0.py:716–770,1833–1884,2078–2107`. |
| **Four-suite pytest** | **179/179** | `tests/test_u5_foundation_g0.py` **34**, `tests/test_u5_engines_g0.py` **82**, `tests/test_u4_core_contracts.py` **48**, and `tests/test_u4_benchmark_worlds.py` **15**. Four cases used a path-only `tmp_path` stand-in. No test bodies or assertions changed. `tests/test_u4_core_contracts.py:1204–1222`. |
| **G0 and SHA-256 pin** | **13/13 G0 · 9/9 modules** | The in-memory replay matched all non-timing receipt fields. All nine module files matched their recorded hashes and pinned Git blobs byte-for-byte, as did the committed receipt file against its own blob. `performance_sweeps_executed` was `false`. `scripts/run_u5_g0_receipts.py:610–673`; `workflow/03_diagnosis/batch_004_u5_phase1_closure_pass/g0_receipts.json:5–6,138–164`. |
| **Paper-1 U4 isolation** | **0 sealed files changed** | The diff from merge-base `48a8a5bf59c8d9ceeb5abc5b564d621de7e40fe2` contained 37 U5 or workflow paths and no sealed U4 paths. `workflow/ROADMAP.md:4`; `workflow/03_diagnosis/batch_004_u5_phase1_closure_pass/03_neon_astra_harness_prompt.md:190–194`. |

**Verified manifest SHA-256**: `53c99b4773fad7db5452e02c9c9ff544e81b5d9cd5a9e3c69d316ac7410446a3`

---

# Appendix B: Verbatim Phase-1 Gate G0 Verification Receipt (`g0_receipts.json`)

```json
{
  "stage": "U5_Phase1_Implementation_and_G0_Verification",
  "generated_at_utc": "2026-12-05T08:09:06.551490+00:00",
  "elapsed_seconds": 34.642,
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
    "u5_adaptive_flat.py": "fbaed0afdb2a4a08666bd7a7660971eb6fb155596501d5f0c7c84335874944f9",
    "u5_tree_engine.py": "abe083f3ed9620adc85d8978224ef04dd0dec7770efc70bb8f255d6bce5241f5",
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
      "RigidTopDown_Tree": 0.5978127896422502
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
        "cpu_ms": 5363.08807702153,
        "wall_ms_total": 6089.978281932417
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
        "cpu_ms": 4642.970708635403,
        "wall_ms_total": 5247.511550958734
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
        "cpu_ms": 5129.592328943545,
        "wall_ms_total": 5678.326714987634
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
        "cpu_ms": 4827.942864067154,
        "wall_ms_total": 5301.114977017278
      },
      "RigidTopDown_Tree": {
        "lineage_idx": 0,
        "regime": "P2_OutdatedPartialPrior",
        "arm": "RigidTopDown_Tree",
        "overall_utility": 0.5978127896422502,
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
        "false_branch_count": 17,
        "event5_exception_recovered": false,
        "incorrect_closure_count": 0,
        "auxiliary_eval_count": 2174,
        "cpu_ms": 5897.245249012485,
        "wall_ms_total": 6462.893930962309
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
