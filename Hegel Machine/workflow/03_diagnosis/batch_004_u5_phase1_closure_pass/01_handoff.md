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
