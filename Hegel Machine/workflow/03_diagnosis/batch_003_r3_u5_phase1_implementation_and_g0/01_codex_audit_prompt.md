# Targeted Local Forensic Code & Anti-Cheating Audit (Codex `read-only`) — Hegel Machine U5 Phase-1 Build

**Project Root**: `/home/erzhu419/mine_code/Asumption Agent/.worktrees/hegel-u5-tree-duality/Hegel Machine`
**Strict Role**: You are the Tier-1 local `read-only` forensic code & anti-cheating auditor. Do NOT judge high-level research strategy or invent off-roadmap requirements. Audit concrete code/math/fairness/leakage facts strictly against `workflow/ROADMAP.md`, `workflow/03_diagnosis/batch_002_r2_u5_frozen_spec_v2/01_handoff.md`, `workflow/03_diagnosis/batch_002_r2_u5_frozen_spec_v2/03_web_diagnosis.md` (Section 3: `R2-P0-01` and `R2-P1-01..06`), and `src/hegel_machine/u5/u5_manifest.py`.

## Files Under Audit
- `src/hegel_machine/u5/u5_manifest.py`
- `src/hegel_machine/u5/u5_coding_and_eb.py`
- `src/hegel_machine/u5/u5_prior_quarantine.py`
- `src/hegel_machine/u5/u5_benchmark_worlds.py`
- `src/hegel_machine/u5/u5_gate_evaluator.py`
- `src/hegel_machine/u5/u5_shared_proposer.py`
- `src/hegel_machine/u5/u5_adaptive_flat.py`
- `src/hegel_machine/u5/u5_tree_engine.py`
- `scripts/run_u5_g0_receipts.py`
- `tests/test_u5_foundation_g0.py`, `tests/test_u5_engines_g0.py`
- `workflow/03_diagnosis/batch_003_r3_u5_phase1_implementation_and_g0/g0_receipts.json`

## Mandatory Forensic Checks (Check Every Single Item Against Actual Code!)
1. **R2-P0-01 Prefix Codec Soundness (`u5_coding_and_eb.py`)**:
   - Verify context-conditioned AST production decoding (`encode_ast`/`decode_ast`), full framing (`encode_model_state`/`decode_model_state`), 3 actual bits for `RHO_GRID`, deterministic shared-def ordering, concatenated stream parsing, malformed-code/trailing-bit rejection, Kraft validity, and exact bit-length parity between semantically equivalent Tree & Flat canonical IRs.
2. **R2-P1-01 Exact Huber CDF Bin Likelihood & Decode-Based Execution**:
   - Verify `huber_cdf` and `huber_bin_nll_bits` use exact CDF differences with numerically stable tails (no density approximation, no unencoded trimming, no NaN/underflow in extreme outliers!).
   - Verify **BOTH** `u5_adaptive_flat.py` AND `u5_tree_engine.py` execute strictly with decoded quantized parameters/guards/gauges (`theta_tilde = Decode(Encode(theta_hat))`) for model selection, assessment, and deployed predictions — NO unquantized continuous parameter leakage!
3. **R2-P1-02 Exact Negative Log-Posterior Hessian Laplace & Transitive Provenance**:
   - Verify `select_empirical_bayes_rho` computes curvature of the negative log-posterior (data + `p_0` + transfer prior) over ALL integrated free coordinates (including integrated local gauge params with proper prior!), checks interior box margin / `min_eig` / `cond`, falls back cleanly to `rho = 0.0`, and enforces transitive `provenance_evidence_ids` overlap prevention.
4. **P0-02 / P1-01 Brutal Fairness Audit: `AdaptiveFlat_WithPrior` vs `U5_Tree_WithPrior` (CRITICAL!)**:
   - Inspect `u5_adaptive_flat.py` line-by-line against `u5_tree_engine.py`!
   - Is `AdaptiveFlat_WithPrior` genuinely receiving and utilizing the EXACT SAME `PriorHeritagePackage` (templates + relations), fitter, bounds, initializations, pooling, scoping, caching, rejection, and budget ceilings?
   - Flag ANY accidental crippling or hidden asymmetry (for instance, why did the 1-lineage diagnostic smoke give `AdaptiveFlat_WithPrior = 0.8233` vs `U5_Tree_WithPrior = 0.8979`? Trace whether that gap is 100% legitimate architectural difference—e.g. retroactive propagation / limiting-case genealogy—OR whether `AdaptiveFlat_WithPrior` has a bug or unfair handicap in prior utilization, pooling, or caching!).
5. **P0-01 / R2-P1-04 Proposer Non-Leakage & Grammar Honesty (`u5_shared_proposer.py`, `u5_benchmark_worlds.py`)**:
   - Verify ZERO hardcoded generator constants, ZERO private family labels, ZERO future-probe access, and honest proposal-fragment vs expanded-model DoF counting (no hidden solves/refits/macros).
6. **P0-06 Quarantine State Machine & R2-P1-03 Assessment Isolation (`u5_prior_quarantine.py`)**:
   - Verify `PriorHeritageRegistry` is truly outside active tables, zero premature incumbent/donor/closure rights, high-field retirement does NOT retire supported low-field instances, new children/versions do NOT inherit old receipts, and internal assessment NEVER touches sealed probes.
7. **R2-P1-05 & R2-P1-06 Resource Ledger, Seed Disjointness & Gate Evaluator**:
   - Verify `refit_count <= solve_count`, all `rho`-grid/restart solves counted, active query row caps (`<=6 calls, <=4 rows/call, <=24 rows`), Mode B primary gate Boolean logic, two-sided 95% paired t LCB, Clopper-Pearson LCB, Holm-Bonferroni, and 1.15x aggregate resource check.
8. **Isolation Check**: Confirm `git diff exp/hegel-u4-perf-t2400` shows ZERO edits to sealed U4 production files (`m11_*`, `m12_*`, `u4_*`).

## Output Format
Produce a crisp forensic report with:
- **Overall Tier-1 Verdict**: `PASS` or `FAIL`
- **Concrete P0 Findings** (if any: exact file:line, reproduction/proof, why it breaks contract)
- **Concrete P1 Findings** (if any: exact file:line, concrete impact)
- **Verified Clean Checks** (brief checklist with exact file:line evidence)
- **Explicit `AdaptiveFlat_WithPrior` Fairness Forensics** (exact diagnosis of any real or absent asymmetry vs `U5_Tree_WithPrior`).
