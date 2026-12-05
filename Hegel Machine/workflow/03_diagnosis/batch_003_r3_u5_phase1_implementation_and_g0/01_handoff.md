# Hegel Machine U5 — Round 3 Phase-1 Post-Build Code & G0 Audit Handoff

## 1. Repository & Clean Verification Anchor
- **GitHub Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Branch**: `paper2/hegel-u5-tree-duality` (isolated git worktree; branched from sealed Paper-1 `exp/hegel-u4-perf-t2400` merge-base `48a8a5bf59c8d9ceeb5abc5b564d621de7e40fe2`)
- **Clean Pushed Code Commit**: `cb25c1419be150c95966292f9073cc903c3b8dd8`
- **Paper-1 / U4 Isolation**: `git diff --name-only 48a8a5bf5` touches **23 U5-only paths and 0 sealed U4 files** (`m11_*`, `m12_*`, `u4_*`, `test_u4_*` are 100% untouched).
- **Zero Premature Sweeps**: **`performance_sweeps_executed: false`** — neither `u5dev` (16 lineages) nor `u5conf` (32 lineages) has been run. Per Round 2 `GO`, we request your **Post-Build Code & G0 Audit Sign-Off** before touching `u5dev`.

## 2. Frozen Manifest & Implemented Module Inventory (`cb25c1419`)
- **Frozen `manifest_sha256`**: `cd74a43afea886dca8530bc7cef27e543d14b93c0641bc925080b604d433c8e5`

| Module (`Hegel Machine/src/hegel_machine/u5/`) | Role & Round-2 Amendments Implemented | SHA-256 (`cb25c1419`) |
|---|---|---|
| `u5_manifest.py` | Frozen factorial arms, 4 regimes, Huber/EB/Kraft/budget constants, `R2-P1-05` unified ledger, `R2-P1-06` gate manifest | `4f5f875fea9983f7264f12e097c5e7a2a448602f92d0b5a931e312d0168927d1` |
| `u5_coding_and_eb.py` | `R2-P0-01` Kraft-valid prefix codec (`sin(sin(x))` vs `x+y` distinct; full wire role/gauge/override/residual/precedence/tie-break), exact Huber CDF bin NLL (`1e306` stable tails), `u5_robust_fit` hard `max_nfev` cap, Laplace EB `rho_C` with exact prior Hessian & 3-bit code charge | `3be84ea03a2ee3e3838ac2e09f069a685ca1b4a92e1e5df0f7b6e708500c7549` |
| `u5_prior_quarantine.py` | Isolated 5-state quarantine registry outside active tables, exact `(template_id, version, scope_guard_digest, domain_id)` authority, immutable `AssessmentReceipt` binding exact decoded params (`p=1` vs `p=9`/`nextafter` rejected), append-only `_verified_receipts` ledger (revoked on retirement), transitive provenance overlap blocker | `bc6954ad371de3996611d731d5a931d5a921c6587fbebea7c1fb5376a04a108b39b588` |
| `u5_shared_proposer.py` | Shared bounded-grammar proposer (`<=4` depth, `<=5` terms, `<=6` free params derived from AST, `<=12` expanded), zero-magic-constants data-driven inits, positional `assessment_split_indices` / `deterministic_assessment_split` (independent of `y`), `predict_decoded_domain_with_masks`, canonical `features`-indexed `local_ast`, per-solve exhaustion propagation | `e0253664c265a764c6ee543738eba0952a601209bc6bf44a5f64b33473f93f40` |
| `u5_benchmark_worlds.py` | 12-event balanced-order stream, 32-pt sealed probes, paired P2/P4 contamination, active query oracle with `<=6` calls / `<=24` rows cap, seed-invariant 64-hex `package_id` (3 catalog IDs across all 192 worlds), neutral role permutations & Event-12 IDs, programmatic disjointness against all **164** sealed U4 seeds | `a10c3f7107add206254e325b30a60cf433a6eb679068d2d8905653a7d7f71286` |
| `u5_adaptive_flat.py` | Strong equal-power `AdaptiveFlat_WithPrior` & `AdaptiveFlat_NoPrior`, wire-derived `authorize_prior_candidate` & `closure_authorized` (exact unrounded IEEE-754 guard & decoded parameter match, branch-executed positional row IDs), response-invariant verified archive restoration, newest-first shared donor ordering, shared upgrade minting, `relation_id` retention | `123ca74a0a160e49680d9422b906ae837c060c0f1127c4d3ebc3370ac4f6630e` |
| `u5_tree_engine.py` | `U5_Tree_WithPrior`, `U5_Tree_NoPrior`, `RigidTopDown_Tree`: explicit `TheoryNode`/`ConceptNode`/`WormholeEdge`, `DynamicRevisionBlanket` + Prop-3 execution-closure noninterference audit, selective blanket retroactive propagation (with sibling held-out provenance checks), `limiting_case_of` genealogy, symmetric historical-domain restoration, identical wire/budget/proposer/EB substrate as Flat | `bb8868e449acff1a3db08f69cdbe8d766209e6f341eb7f560b12c3a968badb53` |
| `u5_gate_evaluator.py` | `R2-P1-06` gate evaluator (fixed 32-lineage cohort requiring all 4 primary arms, zero-denominator guard, two-sided 95% paired-$t$ LCB, Holm step-down, exact `1.15x` aggregate G3 resource ratio, Clopper-Pearson diagnostic, Mode-A `DIAGNOSTIC_ONLY` lock) | `c251ab519d7744a730965f600625def082488d445c9806f1cdfbd72b3b5d6d48` |

## 3. Verification Receipts & Independent Tier-1 Codex Forensic Trail
- **Pytest Regression Suite**: **140/140 PASS** (`28` U5 foundation + `49` U5 engine/protocol + `48` sealed U4 core contracts + `15` sealed U4 benchmark worlds).
- **Programmatic G0 Receipt Suite (`scripts/run_u5_g0_receipts.py` -> attached `g0_receipts.json`)**: **12/12 PASS**:
  1. `1_hidden_truth_invariance`: PASS
  2. `2_domain_and_var_renaming_equivariance`: PASS
  3. `3_future_probe_invariance`: PASS
  4. `4_tree_equals_flat_semantic_and_coding`: PASS
  5. `5_empty_prior_recovers_noprior`: PASS
  6. `6_quarantine_zero_premature_authority`: PASS
  7. `7_kraft_prefix_codec_and_counterexample`: PASS (`kraft_sum_depth1 = 0.6201171875 <= 1`, `sin(sin(x))` vs `x+y` distinct, wire role/guard/precedence execution verified)
  8. `8_seed_and_digest_disjointness_vs_u4`: PASS (`164` U4 seeds checked, `0` overlaps with `48` U5 seeds)
  9. `9_grammar_representability_7_classes_and_macro_nonhiding`: PASS (all 7 mechanism classes exact to `~1e-15`, macro hiding rejected)
  10. `10_zero_magic_constants_static_audit`: PASS
  11. `11_synthetic_gate_evaluator_fixtures`: PASS (`PASS`, `FAIL`, `INCONCLUSIVE / NO_ESCALATION`, `DIAGNOSTIC_ONLY`)
  12. `12_single_lineage_5arm_functional_smoke`: PASS (all 5 arms complete 12 events cleanly with `48` noninterference audits and `0` violations)
- **Independent Tier-1 Codex `read-only` (`gpt-6.2-sol` @ `ultra`) Multi-Pass Audit Summary** (attached `07_codex_signoff_pass.md`; full trail `02`, `04b`, `05`, `06`, `07` committed on branch):
  - **Initial Pass (`02_codex_audit.md`)** flagged 4 P0s (incomplete wire encoding, unassessed prior bypasses, seed-derivable `package_id` & true permutation in relations, evaluator cohort/zero-denom/G3-ratio bugs), 6 P1s, and 3 `AdaptiveFlat` handicaps.
  - **Hardening + Independent Verification (`04b` -> `05` -> `06` -> `07_codex_signoff_pass.md`)**: Every P0 and P1 finding was driven to closure under adversarial fault-injection probes (1-ULP `nextafter(2.5, 3.0)` decoded guard fault, `p=4 -> p=1` decoded parameter fault on direct & `shared_ref`, aliased `x0/x0` + `x2` residual, 192-world `package_id` seed-invariance check, `ev_1_3` held-out donor overlap blocking all 6 EB solves, held-out response perturbation `1 -> 99` archive invariance, `max_nfev_per_solve=1` exhaustion reporting, and 8-solve newest-first donor parity).
  - **`07_codex_signoff_pass.md` on `a0627c06f`**: **0 P0 findings (`None (0 P0)`)**, 12/13 checklist items `Pass`, with 1 remaining P1 nit (synthetic non-generator input naming row 0 identically to the synthesized fallback tag `batch_d_01_s1#row_15`).
  - **Final Closure (`cb25c1419`)**: Added collision-avoidance nonce loop in `assessment_evidence_ids` + Case-3 regression test (`tests/test_u5_engines_g0.py`), re-ran `140/140` pytest + `12/12` G0 receipts (`g0_receipts.json` matches `HEAD` blob byte-for-byte).

## 4. Brutally Honest Pre-Sweep Diagnostic Observation (Zero Spin)
In `g0_receipts.json` check #12 (single `dev` lineage 0 under `P2_OutdatedPartialPrior` — purely a functional smoke check, NOT a benchmark claim), once the unassessed-prior bypass was sealed and Flat parity restored:
- `U5_Tree_WithPrior = 0.6827` | `AdaptiveFlat_WithPrior = 0.6827`
- `U5_Tree_NoPrior = 0.7280` | `AdaptiveFlat_NoPrior = 0.7280`
- `RigidTopDown_Tree = 0.2475`
- `single_lineage_retroactive_propagations = 0`, `noninterference_audits = 48 (0 violations)`, `revoked_false_relations = []`

**Why this happened (visible directly in code before running `u5dev`)**:
1. Under the current strict `authorize_prior_candidate` gating, ANY branch carrying `template_id != None` requires `len(assessment_y) >= 2` (which only occurs when an arriving batch has `n >= assessment_min_batch_rows = 16`). Consequently, on 4-shot transfer events (Events 2, 3, 6, 8, 9), `WithPrior` arms cannot even deploy an *uncertified* (`certified_closure = False`) prior-template candidate for 4-shot utility, whereas `NoPrior` arms can deploy a 4-shot transferred `ConceptNode` (`template_id = None`) cleanly! That creates an unintended penalty on `WithPrior` on scarce 4-shot events relative to `NoPrior` (and also prevents verified Event-1 prior concepts from forming validated wormholes on 4-shot Event 2, which in turn yields `retroactive_propagations = 0` on Event 4!).
2. Recall `U5_FROZEN_SPEC_v2` `R2-P1-04` explicitly separates **4-shot predictive utility (`certified_closure = False`)** from **certified closure / incumbent / donor authority (`certified_closure = True`, requiring `n_target >= max(k_free + 2, 4)` + scoped assessment receipt)**:
   - On 4-shot Event 2 (`n = 4 < 16`), a **previously verified & grounded donor concept** (already assessed & promoted with an immutable `AssessmentReceipt` on Event 1's 16-row batch on `A1`!) transferring via 2-DOF/3-DOF affine gauge to a scarce 4-shot sibling `A2` has `n_target = 4`: it should be allowed to produce a **4-shot predictive hypothesis (`certified_closure = False`, `a_C = 0` on `A2`, ZERO donor/closure authority on `A2`!)** — or alternatively should it require a smaller holdout / cross-validated assessment on `n >= 4` while still keeping `certified_closure = False` until `n_target >= max(k_free + 2, 4)` and full promotion receipt on `n >= 16`?

## 5. Specific Sign-Off Questions for `6 Pro` Max
Please audit our pushed code (`cb25c1419`) and attached receipts (`g0_receipts.json`, `07_codex_signoff_pass.md`) and give us a crisp verdict:
1. **Phase-1 Code & G0 Audit Verdict**: Do you issue **`GO_U5DEV`** (Phase-1 foundation/codec/quarantine/proposer/world/gate/G0 infrastructure signed off to enter `u5dev` diagnostic sweep), or are there any remaining **P0/P1** protocol/code defects to fix first?
2. **Ruling on 4-Shot `WithPrior` Handling (`R2-P1-03` vs `R2-P1-04`)**: Before or during `u5dev` diagnostic, what is the cleanest, strictly anti-cheating, Tree-and-Flat-symmetric rule for scarce 4-shot events (`n = 4 < 16`) when a prior-derived donor already verified on `A1` transfers to `A2`?
   - **(Option A)**: Run the 16-lineage `u5dev` diagnostic sweep first on `cb25c1419` as-is to inspect full per-event diagnostics across P1–P4 before touching any engine logic; OR
   - **(Option B)**: Allow a **trial-predictive (`trial_grounded`, `certified_closure = False`, `a_C = 0`, zero donor/closure/incumbent-protection authority)** deployment of an already-verified donor's transferred branch on scarce `n < 16` target domains symmetrically in BOTH `U5_Tree_WithPrior` and `AdaptiveFlat_WithPrior` (still forbidding unverified quarantined priors from raw package registration without `n >= 16` assessment, and still requiring full `n >= 16` held-out assessment before `certified_closure = True`, donor promotion, or incumbent authority)?
3. **Any Hidden Fairness or Confound Risks**: After inspecting the `u5_adaptive_flat.py` vs `u5_tree_engine.py` parity fixes (`cb25c1419`), do you spot any remaining structural advantage/handicap that violates the equal-power `AdaptiveFlat` contract?
