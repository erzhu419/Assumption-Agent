# Hegel Machine U6 — Frozen Design & Experimental Protocol Specification (`U6_FROZEN_SPEC_v2`)

- **Project**: Hegel Machine U6 — *Budget-Constrained Compositional Revision, Aligned Robust MDL Relation Revocation, and Calibrated Holdout Certification*
- **Branch / Namespace**: `paper2/hegel-u6-budgeted-aufhebung` (`src/hegel_machine/u6/`, `tests/test_u6_*`, `scripts/run_u6_*`)
- **Hard Isolation**:
  - **0** edits to sealed Paper-1 U4 (`m11_*`, `m12_*`, `u4_*`, `test_u4_*`).
  - **0** edits to sealed Paper-2 U5 (`src/hegel_machine/u5/*`, `tests/test_u5_*`, `scripts/run_u5_*`, `workflow/03_diagnosis/batch_001..008/*` pinned at `a10cff195` / `274730ce7`).
  - **Disjoint Seed Schedule**: Track A dev `30550000 + 1009 * lineage_idx` (`0..15`), Track A confirmation `30650000 + 1009 * lineage_idx` (`0..31`), Track B physics confirmation `30750000 + 1009 * lineage_idx` (`0..15`), verified programmatically disjoint from all U4 and U5 seeds/digests (`G0 #8`).

---

## 0. Defensible Core Thesis & Round-1 Finding Closure Matrix

> **U6 Core Thesis**: Under a prospectively fixed compositional search distribution and common computational limits ($|\mathcal{H}| = 179$ canonical skeletons vs $B_{\text{solve}} = 36$), we test whether (1) quarantined structural prior information improves prediction under budget constraints and passive cold-start scarce shots, (2) structured historical-model retention and blanket revision improve continual revision beyond both an ordinary adaptive flat archive and a capability-matched flat revision control, (3) an aligned robust MDL decision rule reliably revokes outdated relations without excessive destruction of valid priors, and (4) an exact distribution-free holdout coverage certificate paired with an empirical RMS screen controls erroneous certification at useful coverage.

All 17 Round-1 blueprint findings (`U6-R1-P0-01`, `U6-R1-P1-01..12`, `U6-R1-P2-01..04`) are closed at specification level in Appendices A–D:

| Round-1 ID | Severity | Exact Closure Location in `U6_FROZEN_SPEC_v2` |
|---|---|---|
| `U6-R1-P0-01` | P0 | **Appendix A.1**: Replaced invalid delta-method RMSE UCB with exact finite-sample distribution-free Clopper-Pearson in-tolerance coverage certificate (`p_0 = 0.50`, sequential $\alpha_m = 0.05/(m(m+1))$) + explicitly labeled empirical trimmed-RMS operational screen (`<= 0.85 * tol`). |
| `U6-R1-P1-01` | P1 | **Appendix A.2**: Complete row-level lifecycle (`UNSEEN -> TRAIN | FRESH_ASSESS -> SPENT_ASSESS -> ARCHIVED_TRAIN_ONLY`), cryptographic model-version receipts, strict single-use holdout ban against adaptive reuse. |
| `U6-R1-P1-02` | P1 | **Appendix A.3**: Independent stream-defined certificate-eligible opportunities, mandatory non-vacuous coverage floors (`>= 0.65` in P1/P2, `>= 0.45` in P4), mandatory per-arm & per-regime error tables, honest observed-fraction vs population-bound distinction. |
| `U6-R1-P1-03` | P1 | **Appendix B.1**: Retitled as prospectively fixed aligned robust MDL penalized-Huber rule (`tau_MDL = 6.644` bits, removed BF ≥ 100 & Empirical-Bayes claims) + complete Kraft prefix code specification $L_{\mathrm{pf}}(H \mid I)$. |
| `U6-R1-P1-04` | P1 | **Appendix B.2**: Explicit relation null hypothesis, exact zero-centered 20%-trimmed RMS definition, `UNASSESSED` status on optimizer failure/budget overflow (kept in denominator), scoped edge retirement vs template preservation. |
| `U6-R1-P1-05` | P1 | **Appendix B.3**: Completely frozen exact `179`-skeleton permutation-symmetric grammar (`20` template types across `4` covariates), permutation-equivariant screening & moment-signature tie-break, unconditioned truth distribution, fixed calibration fixtures for `G0 #14`. |
| `U6-R1-P1-06` | P1 | **Appendix B.4**: Frozen 3-phase interleaved scheduler, bounded public-screened prior probe cap ($\le 6$ solves), capped accounting across ALL compute channels (`solve`, `candidate_eval`, `screen_eval`, `auxiliary_eval`), `G3` framed strictly as falsifiable empirical gate. |
| `U6-R1-P1-07` | P1 | **Appendix B.5**: Data-fitted prediction-only `cold_trial_prediction` authority (`certified=False`, `can_be_donor=False`), identical weak ridge $\lambda_0 = 10^{-4}$ for NoPrior & WithPrior, pure 6-row pre-query passive scoring on `E02` & `E07` (`active_queries = 0`). |
| `U6-R1-P1-08` | P1 | **Appendix B.6**: Acyclic `sublates` DAG vs predictive routing, preserved ancestor scope/provenance without automatic target authority, exact Kraft-MDL competition, immediate certificate & execution-digest invalidation on routing/dependency edits. |
| `U6-R1-P1-09` | P1 | **Appendix B.7**: Full algorithmic contract for 5th arm `AdaptiveFlat_WithPrior_MatchedRevision` (matched historical records, matched `max_retro_targets=4` unstructured flat recheck, identical compute/authority rules) + binding hierarchy claim rule. |
| `U6-R1-P1-10` | P1 | **Appendix C.1**: Exact 6-row textbook physics manifest with legal common-grammar AST witnesses, explicit positive-margin supports (no singularity clipping), exact response targets, and typed correspondence scopes. |
| `U6-R1-P1-11` | P1 | **Appendix C.2**: Honest framing as separately implemented textbook-derived synthetic correspondence suite (`u6real_physics_suite`, overlap with common grammar disclosed), information-access table, complete executable 240-run protocol, locked simultaneously with Track A. |
| `U6-R1-P1-12` | P1 | **Appendix D.1–D.4**: Complete 8-contrast standalone Holm family (explicitly adding `P1_delta_prior_cold_start` and retiring `P2_event4_prior` to diagnostic), inferential `LCB_95(delta_arch_scarce) > -0.015`, exact run counts (`640` Track A + `240` Track B), explicit `PASS/FAIL/INCONCLUSIVE` rules, and complete 14-check G0 manifest. |
| `U6-R1-P2-01..04` | P2 | All trace-supported diagnoses labeled accurately (no deterministic implication arrows); exact algebra for identical predictors; all expected benefits phrased as prospective hypotheses; event IDs reconciled (`E05` revision, `E13` ancestor return, exact `Duffing` law). |

---

## 1. Trace-Supported Diagnoses from Sealed U5 (Motivation Only)

From sealed U5 (`a10cff195`, 512 confirmation runs, primary verdict `FAIL` with `G0 PASS` and `G3 PASS`), read-only trace forensics yielded four working mechanism hypotheses motivating U6 (none requiring reopening U5):
1. **Small-Library Compression Hypothesis**: U5's 17-skeleton library fit completely inside its 48-solve per-event cap ($17 < 48$); `Tree_NoPrior` reached `0.9041` (`0.9414` across 11/12 events), leaving compressed incremental prior headroom (`+0.0067`).
2. **Absolute-Cutoff Revocation Hypothesis**: All 8 missed `P2` revocations (`24/32 = 75%`) occurred on `E08_N1_abundant` (`rel_03`), where U5's fixed absolute cutoff `max(0.65*tol, winner_rob + 0.35*tol)` did not trigger when `winner_rob ≈ 0.02` vs `prior_rob ≈ 0.065 < 0.078`, or when local winner error inflated the relative offset.
3. **Destructive-Sublation Hypothesis**: In U5's tree engine, high-field sublation superseded the low-field ancestor concept, coinciding with a `-0.0490` (`P1`) / `-0.0532` (`P2`) deficit relative to `AdaptiveFlat_WithPrior` on limiting-case domain `E11`.
4. **Fast-Path Closure Promotion Fact**: Deterministic trace inspection confirmed that all 32 `E12_return_terminal` `B1_protected_full` false closures (`rmse = 0.123–0.129 > tol = 0.120`) occurred when `cache_reuse` / `incumbent_keep` certified closure without a fresh holdout verification gate.

---

## Appendix A — Evidence, Row Lifecycle, & Certification Contract (`P0-01`, `P1-01`, `P1-02`)

### A.1 Formal Distribution-Free In-Tolerance Certificate + Separate Empirical RMS Screen (`U6-R1-P0-01`)
We explicitly separate **(1) a mathematically valid finite-sample distribution-free certificate** from **(2) an empirical operational RMS screen** (eliminating any invalid delta-method RMSE confidence claim):

1. **Exact Target Estimand of the Formal Certificate**: For a fixed deployed predictor $f_d$ on domain $d$ (whose structure, parameters, routing, and scope guard are fixed prior to observing the fresh assessment block), let $(X, Y) \sim P_d$ denote an independent passive observation draw from domain $d$'s observation distribution at tolerance $\text{tol} = 0.12$. The formal certified quantity is the **in-tolerance probability**:
   $$p_{\text{in}}(f_d, P_d) = \mathbb{P}_{(X, Y) \sim P_d}\big(|Y - f_d(X)| \le \text{tol}\big).$$
   *(Distinction preserved explicitly: $p_{\text{in}}$ bounds noisy-observation in-tolerance probability on the domain's passive observation distribution; it is NOT claimed to be a finite-sample population RMSE UCB over unbounded noise or sealed probe grids!)*
2. **Exact Finite-Sample Distribution-Free Test with Sequential Alpha-Spending**:
   - On the $m$-th fresh assessment certification attempt ($m = 1, 2, \dots$) for domain $d$ using a never-before-used `FRESH_ASSESS` block $D_{\text{val}}^{(m)}$ of size $n_{\text{val}} \ge 9$ (produced by deterministic 2/3–1/3 split of any abundant passive batch $n = 27 \implies 18$ train + $9$ fresh assess):
   - Let $K = \sum_{(x_i, y_i) \in D_{\text{val}}^{(m)}} \mathbf{1}\big(|y_i - f_d(x_i)| \le \text{tol}\big)$ and allocate sequential significance $\alpha_m = \alpha / \big(m(m+1)\big)$ with $\alpha = 0.05$ ($\sum_{m=1}^\infty \alpha_m = 0.05$).
   - Compute the exact one-sided Clopper-Pearson binomial lower bound:
     $$p_{\text{LCB}}(K, n_{\text{val}}; \alpha_m) = \begin{cases} 0, & K = 0, \\ \text{Beta}^{-1}\!\left(\alpha_m;\, K,\, n_{\text{val}} - K + 1\right), & K \ge 1. \end{cases}$$
   - **Formal Certificate Condition**: $p_{\text{LCB}}(K, n_{\text{val}}; \alpha_m) \ge p_0 = 0.50$.
   - *Exact Verified Operating Points ($n_{\text{val}} = 9$)*:
     - Clean batch $K = 9/9$: $m=1 \implies 0.6637$, $m=2 \implies 0.5875$, $m=3 \implies 0.5439$ (all $\ge 0.50$).
     - 1-outlier batch $K = 8/9$ (`P4` 12% contamination; $\mathbb{P}(\le 1\text{ outlier}) = 70.4\%$): $m=1 \implies 0.5175 \ge 0.50$.
     - On `U6-R1-P0-01`'s point-mass counterexample ($P(R=0)=0.9, P(R=4\,\text{tol})=0.1$): $p_{\text{in}} = 0.90 \ge 0.50$ is genuinely TRUE; the certificate NEVER falsely claims $\sqrt{\mathbb{E}[R^2]} \le \text{tol}$!
3. **Separate Empirical Operational RMS Screen (Explicitly Labeled Heuristic, NOT a Confidence Bound)**:
   - To guard empirically against predictors that satisfy $p_{\text{in}} \ge 0.50$ while having marginal residual magnitude near $\text{tol}$ (such as U5's `E12` `rmse = 0.123–0.129 > 0.120`), we additionally require on the SAME fresh assessment block $D_{\text{val}}^{(m)}$:
     $$\text{robust\_residual\_scale}\!\left(y_{\text{val}} - f_d(x_{\text{val}})\right) \le 0.85 \cdot \text{tol},$$
     where `robust_residual_scale` is the exact zero-centered 20%-trimmed RMS defined in Appendix B.2.
4. **Combined Deployment Certification Rule**: `certified_closure = True` iff (i) all active branches hold valid execution-digest authority (`verified_non_prior` or `assessed_prior_receipt`), (ii) the fresh assessment block satisfies BOTH $p_{\text{LCB}}(K, n_{\text{val}}; \alpha_m) \ge 0.50$ AND the empirical operational screen $\text{robust\_residual\_scale}(r_{\text{val}}) \le 0.85 \cdot \text{tol}$, AND (iii) no subsequent modification to the domain's predictor, parameters, routing, or scope has occurred since the receipt was issued. **`cache_reuse` and `incumbent_keep` NEVER upgrade an uncertified predictor (`certified_closure = False`) to `True` without consuming a fresh `FRESH_ASSESS` block.**

### A.2 Row-Level Information-Flow & Anti-Adaptive-Reuse Lifecycle (`U6-R1-P1-01`)
Every public observation row $(x_i, y_i, \text{evidence\_id}_i)$ transitions monotonically through four audited states:
1. **`UNSEEN`** $\to$ **`SPLIT_ASSIGNED`**: Upon batch arrival on domain $d$:
   - If batch size $n < 18$ (scarce or cold-start batch): 100% of rows receive role **`TRAIN`** (`0` `FRESH_ASSESS` rows; scarce batches can NEVER issue a certificate).
   - If batch size $n \ge 18$ (abundant batch, $n = 27$ in Track A): deterministically assign $\lfloor 2n/3 \rfloor$ (`18`) rows to **`TRAIN`** and $n - \lfloor 2n/3 \rfloor$ (`9`) rows to **`FRESH_ASSESS`** via SHA-256 hash sort of `(domain_id, evidence_id)`.
2. **Strict Training Read Isolation**: Public feature screening, skeleton enumeration, greedy residual expansion, parameter optimization, local noise-scale estimation $\hat{\sigma}_W$, and winner selection read **ONLY** `TRAIN` and `ARCHIVED_TRAIN_ONLY` rows — NEVER `FRESH_ASSESS` rows (enforced by static/runtime guard and verified by `G0 #3/#6`).
3. **Single-Use Assessment Consumption (`FRESH_ASSESS` $\to$ `SPENT_ASSESS`)**:
   - After winner $W$ is fixed strictly from training rows, `FRESH_ASSESS` rows may be evaluated **AT MOST ONCE** during that event to (a) evaluate relation-revocation holdout corroboration for already-fitted candidates and (b) attempt certification of the fixed winner $W$ (issuing a cryptographic `AssessmentReceipt` binding `predictor_ast_sha256`, `decoded_params_sha256`, `scope_guard_digest`, `routing_digest`, `dependency_digests`, `row_evidence_ids`, `attempt_m`, `p_lcb`, `rob_rms_val`).
   - Immediately after that single event-end evaluation, all rows in $D_{\text{val}}^{(m)}$ transition permanently to **`SPENT_ASSESS`**.
   - **Zero Adaptive Reuse**: If relation revocation or any subsequent step alters the deployed predictor, the altered predictor **CANNOT** re-query the `SPENT_ASSESS` rows for certification; it remains `certified_closure = False` until a future event delivers a new `FRESH_ASSESS` block.
4. **`SPENT_ASSESS` $\to$ `ARCHIVED_TRAIN_ONLY`**: On strictly later events $t' > t$, spent assessment rows may join `ARCHIVED_TRAIN_ONLY` for future training fits, **permanently disqualified from ever serving as `FRESH_ASSESS` again**.

### A.3 Non-Vacuous Certificate Coverage & Mandatory Per-Arm / Per-Regime Denominators (`U6-R1-P1-02`)
- **Stream-Defined Eligible Opportunities ($N_{\text{elig}}$)**: A sealed evaluation probe on domain $d$ at event $t$ is **certificate-eligible** iff the public stream has delivered at least one abundant passive batch ($n \ge 18$, providing $n_{\text{val}} \ge 6$) on domain $d$ at or before event $t$. Eligibility is 100% independent of every arm's abstention or certification choices.
- **Mandatory Reporting Table (Every Arm × Every Regime, NEVER Pooled Alone)**:
  - `eligible_opportunities`, `issued_certificates`, `certificate_coverage = issued / eligible`;
  - `uncertified_valid_predictions`, `abstentions`;
  - `erroneous_certificates` (certified AND sealed-probe clean-truth $\text{RMSE} > \text{tol}$), `false_certificate_rate_among_issued = erroneous / max(issued, 1)`, and `affected_runs / 32` per individual `(regime, arm)` cell.
- **Binding Non-Vacuous Certification Criteria (`U6_Tree_WithPrior`, primary 512-run Track A)**:
  - **Coverage Floor (anti-vacuity)**: `certificate_coverage >= 0.65` in `P1` and `P2`, and `>= 0.45` in `P4` (accounting for $\mathbb{P}(\le 1\text{ outlier in }9\text{ rows}) = 70.4\%$ under 12% contamination).
  - **Observed Error Target (explicitly labeled observed count target at $n = 32$, NOT a universal population $\le 1\%$ theorem; note exact 0/32 binomial 95% UCB is `8.94%`)**: `erroneous_certificates / max(issued_certificates, 1) <= 0.03` in EVERY regime (`P1, P2, P3, P4`) AND `affected_runs <= 2 / 32` in EVERY individual `(regime, arm)` cell of the 512-run primary matrix.

---

## Appendix B — Algorithm, Search Fairness, Revocation, Aufhebung, & Matched-Revision Contract (`P1-03`–`P1-09`)

### B.1 Aligned Robust MDL Decision Rule & Complete Kraft Prefix Code Semantics (`U6-R1-P1-03`)
- **Honest Statistical Classification**: Pillar 2 is a **prospectively fixed, aligned robust MDL penalized-Huber decision rule** — **NOT** an exact Bayes factor and **NOT** Empirical Bayes (all "BF ≥ 100" and "Empirical Bayes" claims are removed!).
- **Exact Complete Kraft Prefix Code $L_{\mathrm{pf}}(H \mid I)$**:
  Every active model state $H$ on domain $d$ serializes deterministically to a self-delimiting binary wire string `encode_model_state(H, I)` with bit length $L_{\mathrm{pf}}(H \mid I) = 8 \cdot \text{len}(\text{bytes})$ (exact prefix-free decodability $\implies \sum_H 2^{-L_{\mathrm{pf}}(H \mid I)} \le 1$, verified mechanically by `G0 #7` Kraft-inequality & round-trip decode check):
  1. `branch_count` (Elias-gamma / unary-prefix integer);
  2. For each branch:
     - `scope_guard` (0-bit flag for universal scope, or clause count + feature index $\lceil \log_2 p \rceil$ + operator tag `1` bit + quantized threshold over public grid);
     - `source_tag` (prefix-free 2-bit tag: `00` = fresh AST from grammar, `01` = active verified `shared_concept` reference + $\lceil \log_2 |I_{\text{active}}| \rceil$ index + residual AST, `10` = quarantined `prior_template` reference + $\lceil \log_2 |I_{\text{prior}}| \rceil$ index);
     - `role_map` (permutation code over $p = 4$ public covariates);
     - `decoded_parameters` (for each free parameter $\theta_k \in [\ell_k, u_k]$, uniform fixed-grid quantization at public resolution $\delta_\theta = 10^{-3}$, costing $\lceil \log_2((u_k - \ell_k)/\delta_\theta + 1) \rceil$ bits — explicitly included in $L_{\mathrm{pf}}(H \mid I)$!).
  *(Noise scale $\hat{\sigma}_W$ is shared identically between compared models $W$ and $T_r$ on the same rows, so its additive encoding cost cancels in pairwise differences $\Delta J_{\text{tr}}(T_r, W)$.)*
- **Aligned Huber Penalized-Loss Score**: At common adaptive scale $\hat{\sigma}_W = \max(\text{robust\_residual\_scale}(r_W), 0.15 \cdot \text{tol})$ with standard 95%-efficiency Huber $\delta = 1.345$:
  $$\mathcal{L}_{\text{Huber}}(M; D, \hat{\sigma}_W) = \frac{1}{\ln 2} \sum_{(x,y) \in D} \rho_\delta\!\left(\frac{y - \hat{y}_M(x)}{\hat{\sigma}_W}\right), \qquad \rho_\delta(u) = \begin{cases} \frac{1}{2} u^2, & |u| \le \delta, \\ \delta(|u| - \frac{1}{2}\delta), & |u| > \delta. \end{cases}$$
  On `TRAIN` rows $D_{\text{tr}}$ and single-use `FRESH_ASSESS` rows $D_{\text{val}}$, define $\Delta J_{\text{tr}}(T_r, W) = [\mathcal{L}_{\text{Huber}}(T_r; D_{\text{tr}}, \hat{\sigma}_W) + L_{\mathrm{pf}}(T_r \mid I)] - [\mathcal{L}_{\text{Huber}}(W; D_{\text{tr}}, \hat{\sigma}_W) + L_{\mathrm{pf}}(W \mid I)]$ and $\Delta \mathcal{L}_{\text{val}}(T_r, W) = \mathcal{L}_{\text{Huber}}(T_r; D_{\text{val}}, \hat{\sigma}_W) - \mathcal{L}_{\text{Huber}}(W; D_{\text{val}}, \hat{\sigma}_W)$.

### B.2 Relation Null Hypothesis, Zero-Centered Trimmed RMS, Optimization Failure, & Scoped Retirement (`U6-R1-P1-04`)
1. **Exact Relation Null Hypothesis**: A prior relation $r = (T_{\text{src}} \to T_{\text{tgt}}, \text{target\_domain\_hint}=d, \text{scope\_hint})$ asserts that target domain $d$'s functional mechanism on its active observation support belongs to the **structural family $T_{\text{tgt}}$** (same AST form and variable arity, with continuous nuisance parameters $\theta \in [\ell, u]$ refitted strictly within $T_{\text{tgt}}$'s declared parameter bounds). Structural mismatch (wrong functional family or missing active covariate coupling) falsifies $r$ even after refitting nuisance parameters within $[\ell, u]$.
2. **Exact Zero-Centered Trimmed RMS (`robust_residual_scale`)**:
   $$\text{robust\_residual\_scale}(r) = \sqrt{\frac{1}{m} \sum_{i=1}^{m} |r|_{(i)}^2}, \qquad m = \max\big(1,\, \lfloor 0.80 \cdot n \rfloor\big),$$
   where $|r|_{(1)} \le \dots \le |r|_{(n)}$ are sorted magnitudes around **zero** (NOT centered MAD — constant residual bias is NEVER masked!). Zero-scale guard: $\hat{\sigma}_W = \max(\text{robust\_residual\_scale}(r_W), 0.15 \cdot \text{tol})$.
3. **Prospectively Fixed Revocation Decision Rule** (evaluated symmetrically in ALL `WithPrior` arms on abundant batches $n \ge 18$ when non-relation winner $W$ beats $T_r$):
   Revoke directed relation edge $r$ on domain $d$ iff **ALL FOUR** hold:
   - $T_r$ completed numerical fitting validly (`converged` / finite descent with zero budget truncation);
   - $\Delta J_{\text{tr}}(T_r, W) \ge \tau_{\text{MDL}} = 6.644$ bits (prospectively registered penalized-loss threshold);
   - Single-use holdout corroboration on $D_{\text{val}}$: $\Delta \mathcal{L}_{\text{val}}(T_r, W) > 1.0$ bit;
   - Aligned zero-centered relative scale separation: $\text{robust\_residual\_scale}(y_{\text{tr}} - \hat{y}_{T_r}) / \hat{\sigma}_W \ge 1.50$.
   *(Algebra check on identical predictors: $\Delta \mathcal{L}_{\text{val}} = 0 \not> 1.0$ and $\text{rob}(T_r)/\hat{\sigma}_W \le 1.0 < 1.50$, so identical predictors NEVER falsely revoke regardless of code-length differences or 12% outliers!)*
4. **Unassessed Handling & Scoped Retirement**:
   - If $T_r$ fails optimization (`non-finite`, failed descent) or cannot be fitted within event budget, mark $r$ as **`UNASSESSED`** (neither accepted nor revoked; **retained in the false-relation denominator** so budget skips cannot inflate revocation rate!).
   - Revoking edge $r$ blocks **only edge $r$ on target domain $d$**; it does **NOT** delete reusable templates $T_{\text{src}}$ or $T_{\text{tgt}}$ globally. Template retirement is strictly **domain-scoped** (`(template_id, domain_id, scope_guard_digest)`), so a valid low-field template failing on high-field data is never destroyed in its valid low-field scope (`valid_prior_destruction <= 5%` remains a falsifiable empirical target!).

### B.3 Completely Frozen Exact 179-Skeleton Permutation-Symmetric Grammar & Truth Distribution (`U6-R1-P1-05`)
Public covariate space: $p = 4$ covariates $(x_0, x_1, x_2, x_3)$ permuted uniformly at random per lineage (`4! = 24` permutations).
- **Exact Complete Frozen Catalog (`20` template types $\to$ `179` canonical feature-instantiated AST skeletons, depth $\le 3$, additive terms $\le 3$, free DOF $k \le 4$)**:
  - **Tier 1 (`8` types $\to$ `29` skeletons)**:
    1. `const` ($p_0$, `1` skeleton);
    2–8. `linear` ($p_0 x_i + p_1$), `quadratic` ($p_0 x_i^2 + p_1 x_i + p_2$), `rational_sat` ($\frac{p_0 x_i}{p_1 + |x_i|} + p_2$), `exp_decay` ($p_0 e^{-p_1 x_i} + p_2$), `sinusoidal` ($p_0 \sin(p_1 x_i) + p_2$), `tanh_sat` ($p_0 \tanh(p_1 x_i) + p_2$), `log_quad` ($p_0 \ln(1 + p_1 x_i^2) + p_2$) $\times 4$ covariates = `28` skeletons.
  - **Tier 2 (`11` types $\to$ `102` skeletons)**:
    - *5 unordered-pair symmetric types* ($\times \binom{4}{2} = 6 \implies 30$ skeletons):
      9. `bilinear` ($p_0 x_i x_j + p_1$);
      10. `sum_quad_pair` ($p_0 x_i^2 + p_1 x_j^2 + p_2$);
      11. `prod_tanh` ($p_0 \tanh(p_1 x_i)\tanh(p_2 x_j) + p_3$, $p_1 > 0, p_2 > 0$);
      12. `radiative_convective` ($p_0(x_i^4 - x_j^4) + p_1(x_i - x_j)$ with symmetric grammar bounds $p_0 \in [-2, 2], p_1 \in [-3, 3]$ so swapping $(i, j)$ spans the identical class $\implies 6$);
      13. `sum_rational_pair` ($\frac{p_0 x_i}{p_1 + |x_i|} + \frac{p_2 x_j}{p_3 + |x_j|}$).
    - *6 ordered-pair asymmetric types* ($\times (4 \times 3 = 12) \implies 72$ skeletons):
      14. `duffing_damped` ($p_0 x_i + p_1 x_i^3 + p_2 x_j$);
      15. `vdw_pressure` ($\frac{p_0 x_i}{x_j - p_1} - \frac{p_2}{x_j^2}$, valid guard $x_j > p_1 + 0.10$);
      16. `relativistic_ke` ($p_0 x_i [(1 - x_j^2)^{-1/2} - 1]$, valid guard $|x_j| \le 0.90$);
      17. `inhibited_michaelis` ($\frac{p_0 x_i}{p_1(1 + p_2 x_j) + x_i}$, valid guard $x_i \ge 0, x_j \ge 0$);
      18. `arrhenius_logistic_rate` ($p_0 e^{-p_1/(1 + x_i)} x_j (1 - p_2 x_j)$, valid guard $x_i > -0.8$);
      19. `damped_osc` ($p_0 e^{-p_1 |x_i|} \sin(p_2 x_j) + p_3$).
  - **Tier 3 (`4` symmetric-pair-plus-anchor 3-variable types $\to$ `48` skeletons; each selects 1 anchor $x_i$ and 1 unordered pair $\{x_j, x_k\}$ $\implies 4 \times \binom{3}{2} = 12$ skeletons per type)**:
    20. `rational_plus_bilin` ($\frac{p_0 x_i}{p_1 + |x_i|} + p_2 x_j x_k + p_3$, $p_1 > 0$);
    21. `exp_mod_lin_pair` ($e^{-p_0 |x_i|} (p_1 x_j + p_2 x_k) + p_3$, $p_0 \ge 0$, identifiable with no redundant outer scale);
    22. `duffing_plus_lin_pair` ($p_0 x_i + p_1 x_i^3 + p_2 x_j + p_3 x_k$);
    23. `tanh_plus_bilin` ($p_0 \tanh(p_1 x_i) + p_2 x_j x_k + p_3$, $p_1 > 0$).
  - **Total Exact Frozen Catalog**: `23` template types $\to$ **`29 + 102 + 48 = 179`** canonical feature-instantiated AST skeletons (100% invariant under the full $S_4$ variable-permutation group; bounded parameter supports pinned verbatim in `u6_manifest.py`!).
- **Exact Permutation-Equivariant Screening & Tie-Breaking**:
  - Public screening computes a fast zero-solve closed-form correlation/projection score $s_{\text{screen}}(H; X_{\text{tr}}, y_{\text{tr}})$ for every legal skeleton (capped at `max_screen_evals_per_event = 256` across ALL arms).
  - **Equivariant Tie-Breaking**: Ties within `1e-12` are broken strictly by canonical data-moment signatures of the skeleton's referenced covariate columns `tuple(round(mean(x), 8), round(std(x), 8), round(skew(x), 8))` — NEVER by raw column index or string name! On synthetic identical-column stress inputs, tied equivalence classes are ordered canonically by prediction digest, guaranteeing exact `G0 #2` column-permutation equivariance!
- **Unconditioned Track-A Truth Distribution**: Each Track-A lineage samples its latent domain mechanisms uniformly at random from the declared Tier-1/Tier-2/Tier-3 family pools (`A_low` from Tier 1; `A_high`, `C1`, `C2`, `B1`, `N1`, `D1` drawn uniformly without replacement from Tier 2 & Tier 3 families with uniformly sampled bounded parameters) — **NEVER conditioned on realized `NoPrior` failure or candidate rank**!
- **Fixed Calibration Fixtures for `G0 #14`**: `NoPrior` baseline strength (`>= 0.92` utility on Tier-1 laws) is verified on 8 separate fixed calibration fixtures (disjoint from `u6dev` and `u6conf`).

### B.4 Frozen Interleaved Scheduler & Complete Compute Accounting (`U6-R1-P1-06`)
Every arm shares identical per-event hard ceilings:
- `max_solves_per_event = 36` (nonlinear L-BFGS-B solves, `max_evals_per_solve = 120`, 2 deterministic restarts for $k \ge 3$, 1 restart for $k \le 2$);
- `max_candidate_evals_per_event = 96`;
- `max_screen_evals_per_event = 256` (metered screening evaluations — NO unbounded free screening!);
- `max_auxiliary_evals_per_event = 256` (metered holdout/revocation/retroactive predictions);
- `max_active_queries_per_lineage = 6`, `max_active_query_rows_per_lineage = 24`.

**Exact 3-Phase Deterministic Scheduler inside `propose(...)`**:
1. **Phase 1 (Shared Core & Active Transfers, up to `14` solves)**: Fit active domain-eligible `shared_concept` transfers (up to 4) + top-screened Tier-1 skeletons (up to 10). Early-exit Phase 1 iff a non-prior/verified candidate achieves `rob_err <= 0.30 * tol` AND no active untested prior relation targets domain $d$.
2. **Phase 2 (Public-Screened Interleaved Prior Probes — `WithPrior` ONLY, capped at `B_prior <= 6` solves)**:
   - Rank all non-retired, non-revoked prior templates whose domain predicate holds on `X_tr` by fast public screening score `s_screen` (prioritizing any untested active relation edge targeting domain $d$ first so relation coverage is maximized within budget!).
   - Fit at most `6` top-screened prior templates (stopping early inside Phase 2 once all active target relations are tested and no screened prior improves screening score).
   - *Overflow policy*: If event solve cap is reached before an active relation is tested, that relation stays `UNASSESSED` (kept in denominator!).
3. **Phase 3 (Shared Deep Compositional Search, remaining solves up to `36`)**: Fit remaining top-screened Tier-2 + Tier-3 skeletons + greedy 1-step residual expansions (adding a screened Tier-1 residual to the best Phase-1 candidate) until `solve_count == 36` or clean early-exit (`rob_err <= 0.28 * tol` AND all active domain relations tested).
- **`G0 #5` Empty-Prior Invariance**: When `prior_pkg` is empty, Phase 2 executes 0 solves and `WithPrior(empty)` matches `NoPrior` **bit-for-bit**.
- **Falsifiable `G3`**: We do NOT claim `G3` as a theorem of the 6-solve cap; `G3` (`LCB_95 > -0.01`, `solves_ratio <= 1.15x`, `evals_ratio <= 1.15x`, plus reported `screen_eval`, `auxiliary_eval`, and CPU/wall-ms ratios) remains a strictly falsifiable empirical outcome!

### B.5 Cold-Start Predictive Authority, Regularization, & Pre-Query Scoring (`U6-R1-P1-07`)
- **Definition of "Cold-Start" (`E02_C1_cold_scarce`, `E07_C2_cold_scarce`)**: Each cold-start domain uses a Tier-2 or Tier-3 mechanism family that has **never appeared as any abundant domain earlier in the lineage** (while legitimately sharing common grammar primitives).
- **Sample Size & Identifiability**: Cold-start batches contain **`n = 6` passive rows** (`100% TRAIN`, `0` `FRESH_ASSESS` rows). All candidates (BOTH `NoPrior` and `WithPrior`) optimize the **exact same ridge-regularized Huber loss**:
  $$\mathcal{J}_{\text{fit}}(\theta) = \mathcal{L}_{\text{Huber}}(\theta; D_{\text{tr}}, \text{tol}) + \lambda_0 \sum_{k=1}^{k_{\text{free}}} \left(\frac{\theta_k - \theta_{k,\text{mid}}}{(u_k - \ell_k)/2}\right)^2, \qquad \lambda_0 = 10^{-4},$$
  ensuring deterministic unique solutions on 3-to-4-parameter fits without favoring either arm!
- **Quarantined Cold-Start Authority (`permission_state = "cold_trial_prediction"`)**: A data-fitted cold-start prior candidate on $n < 18$ rows may output predictions on that domain ONLY, with `certified_closure = False`, `can_be_donor = False`, `can_be_incumbent_fallback = False`, and exact execution-digest verification.
- **Pure Pre-Query Scoring**: Active queries are **disabled (`0` queries)** on `E02_C1_cold_scarce` and `E07_C2_cold_scarce`, guaranteeing `P1_delta_prior_cold_start` measures pure 6-row passive generalization (active queries remain available symmetrically to all arms on `E03`, `E09`, `E13` and their exact call/row counts are logged!).

### B.6 Non-Destructive Aufhebung Tree Transitions & Invalidations (`U6-R1-P1-08`)
- **Acyclic Derivation DAG**: Concept nodes carry directed derivation pointers `sublates: C_high -> C_low` (strictly acyclic DAG checked on every mutation). Derivation edges are distinct from predictive routing tables.
- **Preserved Ancestor Contract**: When $C_{\mathrm{low}}$ is sublated into $C_{\mathrm{high}}$, $C_{\mathrm{low}}$ remains in the active concept pool with its **original provenance, original empirical covariate envelope (descriptive summary only), and original authority receipt** — retaining $C_{\mathrm{low}}$ NEVER grants it automatic authority or closure on a new domain!
- **Common Competition & Invalidation**: On any new domain (`E13_A_lim_ancestor`), BOTH $C_{\mathrm{low}}$ and $C_{\mathrm{high}}$ compete strictly by identical Kraft two-part MDL score (hypothesis to be tested empirically, not assumed guaranteed!). Any routing, sublation, or dependency change immediately invalidates cached execution digests and sets `certified_closure = False` until fresh assessment.

### B.7 Consequential Capability-Matched 5th Arm (`AdaptiveFlat_WithPrior_MatchedRevision`) & Binding Claim Rule (`U6-R1-P1-09`)
- **Exact Algorithmic Contract**: Identical to `AdaptiveFlat_WithPrior` (same proposer, Kraft code, quarantine registry, budgets, and revocation rule), upgraded with two matched capabilities (still WITHOUT tree blanket topology or directed `sublates` hierarchy):
  1. **Full Historical Predictor Retention**: Retains ALL previously validated domain models (both low-field and high-field) as unstructured flat archive entries available identically for cross-domain transfer;
  2. **Matched Unstructured Flat Retroactive Re-Check**: Whenever an abundant batch updates a domain with a new verified concept, performs unstructured flat retroactive re-checking on up to **`max_retro_targets = 4`** previously observed uncertified/scarce domains (ranked strictly by public recency + highest training residual, without blanket/parent-child graph structure), under the exact same `trial_link` prediction-only authority, protected-B noninterference check, and metered `auxiliary_eval_count` / `solve_count` ceilings!
- **Binding Consequential Hierarchy Claim Rule**:
  - Preregister the secondary contrast $\Delta_{\text{hier}} = U(\text{U6\_Tree\_WithPrior}) - U(\text{AdaptiveFlat\_WithPrior\_MatchedRevision})$ across `P1`, `P2`, `P2_E05_sibling`, and `P4`.
  - **Mandatory Claim Constraint**: *If `U6_Tree_WithPrior` fails to achieve `LCB_95(Delta_hier) > 0` on `P1`/`P2` overall or `P2_E05_sibling`, U6 may report superiority over ordinary `AdaptiveFlat_WithPrior` where supported, **but MUST NOT claim that hierarchical tree organization adds value beyond the matched flat revision procedure**. Because there is no 6th `MatchedRevision_NoPrior` arm, post-revision-matching architecture-by-prior interaction claims are explicitly excluded.*

---

## Appendix C — Exact Track-B Physics Correspondence Manifest & Protocol (`P1-10`, `P1-11`)

### C.1 Exact 6-Row Textbook Physics Representation Witness Manifest (`U6-R1-P1-10`)
Every family below is a **legal exact member of the shared 179-skeleton U6 grammar** (Appendix B.3, symmetrically available to ALL arms), evaluated on dimensionless public inputs with **strictly positive safety margins away from all singularities (zero silent clipping/abs hacks)** and **zero scaling by secret sampled parameters**:

| # | Physical Correspondence | Exact Response Target & Full Law | Public Domain Predicate (Safe Support) | Parameter Supports | Exact Common AST Witness (Tier 2) | Limiting-Case Scope & Typed Correspondence |
|---|---|---|---|---|---|---|
| 1 | **Hooke $\to$ Duffing Restoring Force** | Net restoring force $F(x, v) = \theta_1 x_a + \theta_2 x_a^3 + \theta_3 x_b$ | $x_a \in [-1.8, 1.8]$, $x_b \in [-1.5, 1.5]$ | $\theta_1 \in [-3, -0.5]$, $\theta_2 \in [-1.5, -0.2]$, $\theta_3 \in [-1.0, -0.1]$ | `duffing_damped` (`#14`) | $|x_a| \le 0.40$: linear Hooke-damped $\theta_1 x_a + \theta_3 x_b$; **Asymptotic approximation** ($O(|x_a|^3)$) |
| 2 | **Ideal Gas $\to$ van der Waals Pressure** | Pressure $P(T, V) = \frac{\theta_1 x_a}{x_b - \theta_2} - \frac{\theta_3}{x_b^2}$ | $x_a \in [1.0, 4.0]$, $x_b \in [1.5, 5.0]$ ($x_b - \theta_2 \ge 0.7 > 0$) | $\theta_1 \in [0.5, 2.0]$, $\theta_2 \in [0.1, 0.8]$, $\theta_3 \in [0.3, 2.0]$ | `vdw_pressure` (`#15`) | $x_b \in [3.5, 5.0]$: ideal gas $\theta_1 x_a / x_b$; **Asymptotic approximation** ($O(\theta_2/x_b, \theta_3/x_b^2)$) |
| 3 | **Newtonian $\to$ Relativistic Kinetic Energy** | Kinetic energy $K(m, \beta) = \theta_1 x_a [(1 - x_b^2)^{-1/2} - 1]$ ($\beta = v/c$) | $x_a \in [0.5, 2.0]$, $x_b \in [0.05, 0.85]$ ($1 - x_b^2 \ge 0.2775 > 0$) | $\theta_1 \in [0.8, 2.5]$ | `relativistic_ke` (`#16`) | $x_b \in [0.05, 0.25]$: Newtonian $\frac{1}{2}\theta_1 x_a x_b^2$; **Asymptotic approximation** ($O(\beta^4)$) |
| 4 | **Linear Kinetics $\to$ Inhibited Michaelis-Menten** | Reaction velocity $v(S, I) = \frac{\theta_1 x_a}{\theta_2(1 + \theta_3 x_b) + x_a}$ | $x_a \in [0.05, 4.0]$, $x_b \in [0.0, 2.0]$ | $\theta_1 \in [1.0, 4.0]$, $\theta_2 \in [0.4, 1.5]$, $\theta_3 \in [0.3, 1.5]$ | `inhibited_michaelis` (`#17`) | $x_a \in [0.05, 0.30],\, x_b \in [0.0, 0.05]$ (low-$S$, near-zero-$I$ scope): $(\theta_1/\theta_2) x_a$; **Asymptotic approximation on declared $(x_a, x_b)$ scope** |
| 5 | **Newton Cooling $\to$ Radiative-Convective Flux** | Heat flux $q(T, T_0) = \theta_1(x_a^4 - x_b^4) + \theta_2(x_a - x_b)$ | $x_a, x_b \in [0.8, 1.8]$ | $\theta_1 \in [0.15, 0.6]$, $\theta_2 \in [0.5, 2.0]$ | `radiative_convective` (`#12`) | $|x_a - x_b| \le 0.12,\, x_b \in [0.95, 1.05]$ (fixed ambient band $T_0 \approx 1$): $(4\theta_1 T_0^3 + \theta_2)(x_a - x_b)$; **Asymptotic approximation at fixed ambient band** |
| 6 | **Exponential $\to$ Arrhenius-Logistic Rate** | Instantaneous growth rate $r(T, N) = \theta_1 e^{-\theta_2/(1+x_a)} x_b (1 - \theta_3 x_b)$ | $x_a \in [0.2, 2.0]$, $x_b \in [0.05, 0.90]$ | $\theta_1 \in [1.5, 4.0]$, $\theta_2 \in [0.5, 2.0]$, $\theta_3 \in [0.3, 1.0]$ | `arrhenius_logistic_rate` (`#18`) | $x_b \in [0.05, 0.20],\, x_a \in [0.95, 1.05]$: $k_{\text{eff}} x_b$; **Asymptotic approximation on declared $(x_a, x_b)$ scope** |

### C.2 Honest Independence Boundary, Information Access, & Complete Track-B Protocol (`U6-R1-P1-11`)
- **Honest Framing**: Track B (`u6real_physics_suite`) is a **separately implemented, textbook-derived synthetic physical-correspondence suite** — NOT measured laboratory data and NOT out-of-grammar discovery (structural overlap with the common 179-skeleton grammar is explicitly disclosed, and valid textbook structures in `WithPrior` are explicitly treated as an intentional structural-prior information treatment with coefficients withheld!).
- **Information-Access Table**:
  - Public to all arms: dimensionless $(x_0, x_1, x_2, x_3)$ (permuted per lineage), noisy observations $y = f(x) + \epsilon$ ($\epsilon \sim \mathcal{N}(0, (0.2\,\text{tol})^2)$), `tol = 0.12`, domain IDs, and common grammar.
  - Available ONLY to `WithPrior` arms (quarantined): structural template ASTs + generic parameter bounds $[\ell, u]$ (ZERO sampled physical parameters, ZERO noise scale, ZERO hidden truth!).
  - Sealed from ALL arms: latent parameters, noiseless probe targets, regime labels (`P1`/`P2`/`P3`).
- **Complete Executable Track-B Protocol** (strictly unopened through development; frozen simultaneously with Track A before opening either confirmation suite):
  - **Role**: Confirmatory Secondary Generalization Suite (separate from Track A's conjunctive `G0–G4` verdict).
  - **Cohort**: $n = 16$ lineages (seeds `30750000 + 1009 * lineage_idx`), each sampling 4 distinct physical hierarchies without replacement from Table C.1 (12-event stream: low-field abundant $\to$ cold-start scarce $\to$ sibling scarce $\to$ protected domain $\to$ high-field Aufhebung $\to$ second cold-start $\to$ novel family scarce/abundant $\to$ limiting-case ancestor return $\to$ terminal check).
  - **Regimes × Arms**: `3` regimes (`P1` valid correspondence prior, `P2` partially outdated analogy, `P3` mismatched cross-family garbage prior) × `4` primary arms (`192` runs) + `1` 5th arm `MatchedRevision` (`48` runs) = **`240` Track-B runs**.
  - **Declared Multiplicity Family (Track B, $\alpha = 0.05$, $n = 16$ paired lineages)**: 3-contrast Holm-Bonferroni family (`TrackB_P1_delta_prior`, `TrackB_P1_delta_arch`, `TrackB_P2_sib_arch`) + `TrackB_P3` non-inferiority (`LCB_95 > -0.01`) + descriptive `Tree_WP - Flat_MatchedRevision` comparison.

---

## Appendix D — Complete Statistical, Run-Accounting, & 14-Check `G0` Manifest (`P1-12`)

### D.1 Utility, Weighting, & Exact Run Accounting
- **Utility Definition** (inherited identically from U5): $U = 1 - \min(10, \text{RMSE}/\text{tol})/10 \in [0, 1]$ with $\text{tol} = 0.12$; event utility = equal-weighted mean over sealed probes at that event; lineage `overall_utility` = equal-weighted mean over all `14` events (Track A) or `12` events (Track B).
- **Explicit Subsets (Track A)**:
  - `cold_start_subset` = `{E02_C1_cold_scarce, E07_C2_cold_scarce}` (pure 6-row passive, `0` active queries);
  - `source_backed_scarce_subset` = `{E03_A2_scarce_low, E08_A3_post_rev, E09_N1_scarce}`;
  - `ancestor_return_subset` = `{E13_A_lim_ancestor}`;
  - `scarce_shot_all` = union of all 6 scarce events (`{E02, E03, E07, E08, E09, E13}`), reported BOTH aggregated and by all three subsets!
- **Complete Run Accounting**:
  - Track A `u6dev` (diagnostic, $n = 16$): `16 × 4 × 4 = 256` primary runs + `64` 5th-arm runs = `320` dev runs.
  - Track A `u6conf` (primary confirmation, $n = 32$): `32 × 4 × 4 = 512` primary runs + `128` 5th-arm runs = **`640` Track-A runs**.
  - Track B `u6real` (secondary physics confirmation, $n = 16$): `16 × 3 × 4 = 192` primary runs + `48` 5th-arm runs = **`240` Track-B runs**.
- **Sample-Size Rationale**: $n = 32$ paired lineages in Track A matches sealed U5's statistical power (where SE for overall architectural contrasts was `~0.003–0.004`, giving >80% power for effects `>= 0.012` and >95% power for `>= 0.020`); fixed prospectively with ZERO seed extension allowed!

### D.2 Exact Multiplicity Families & Binding Track-A Primary Gates (`n = 32` Paired Lineages)
- **Family 1 — Standalone 8-Contrast Holm-Bonferroni Family ($\alpha = 0.05$, two-sided paired-t, `t_crit_95 = 2.039513`)**:
  1. `P1_delta_prior_overall` (`Tree_WP - Tree_NoP` on `P1`)
  2. `P1_delta_arch_overall` (`Tree_WP - Flat_WP` on `P1`)
  3. `P1_delta_prior_cold_start` (`Tree_WP - Tree_NoP` on `P1` `{E02, E07}` pre-query passive)
  4. `P2_delta_prior_overall` (`Tree_WP - Tree_NoP` on `P2`)
  5. `P2_delta_arch_overall` (`Tree_WP - Flat_WP` on `P2`)
  6. `P2_delta_arch_E05_sibling` (`Tree_WP - Flat_WP` on `P2` Event-5 `A2` sibling probe)
  7. `P4_delta_prior_overall` (`Tree_WP - Tree_NoP` on `P4`)
  8. `P4_delta_arch_overall` (`Tree_WP - Flat_WP` on `P4`)
  *(U5's former `P2_event4_prior` is explicitly retired from the primary 8-contrast family and retained as a reported descriptive diagnostic.)*
- **Family 2 — Separate 4-Regime 2×2 Interaction $\Gamma$ Holm Family ($\alpha = 0.05$)**: $\Gamma = (U_{\text{Tree,WP}} - U_{\text{Tree,NoP}}) - (U_{\text{Flat,WP}} - U_{\text{Flat,NoP}})$ across `P1, P2, P3, P4`.
- **Family 3 — Secondary 5th-Arm Hierarchy Attribution (`Tree_WP - Flat_MatchedRevision`)**: Reported on `P1`, `P2`, `P2_E05_sibling`, `P4` with binding claim constraint (Appendix B.7).
- **Frozen Conjunctive Primary Gates (`G0–G4`) & Verdict Rules**:
  - **`G0`**: `14/14` deterministic G0 checks PASS AND `0/512` primary engine contract errors.
  - **`G1` (`P1`)**: `LCB_95(P1_delta_prior_overall) > 0` AND `mean >= +0.025`; `LCB_95(P1_delta_arch_overall) > 0` AND `mean >= +0.020`; `LCB_95(P1_delta_prior_cold_start) > 0`; `LCB_95(P1_delta_arch_scarce_all) > -0.015` (proper inferential non-regression bound!); `Tree_WP` `certificate_coverage >= 0.65` AND `erroneous / max(issued, 1) <= 0.03`.
  - **`G2` (`P2`)**: `LCB_95(P2_delta_prior_overall) > 0`; `LCB_95(P2_delta_arch_overall) > 0`; `LCB_95(P2_delta_arch_E05_sibling) > 0`; `sibling_b_noninterference_violations == 0`; `false_relation_revoked / false_relation_total >= 0.90` (unassessed relations kept in denominator!); `valid_prior_destroyed / valid_prior_total <= 0.05`; `Tree_WP` `certificate_coverage >= 0.65` AND `erroneous / max(issued, 1) <= 0.03`.
  - **`G3` (`P3`)**: Non-inferiority `LCB_95(delta_cum_vs_tree_noprior) > -0.01`; bounded overhead `solves_ratio <= 1.15x` AND `evals_ratio <= 1.15x` (with `screen_eval`, `auxiliary_eval`, CPU/wall ratios reported transparently).
  - **`G4` (`P4`)**: `LCB_95(P4_delta_prior_overall) > 0`; `LCB_95(P4_delta_arch_overall) > 0`; `false_relation_revoked_p4 / false_relation_total_p4 >= 0.85`; `valid_prior_destroyed_p4 / valid_prior_total_p4 <= 0.05`; `Tree_WP` `certificate_coverage >= 0.45` AND `erroneous / max(issued, 1) <= 0.03`; AND `affected_runs <= 2 / 32` in EVERY individual `(regime, arm)` cell of the 512-run primary matrix.
  - **Strict Verdict Taxonomy**:
    - **`PASS`**: ALL `G0–G4` pass.
    - **`FAIL`**: ANY hard failure triggers (`G0` fail, `G1` effect floor not met, `G1` scarce-shot LCB $\le -0.015$, `G2`/`G4` revocation `< 0.90`/`0.85`, destruction `> 0.05`, protected-B violation `> 0`, `G3` noninferiority or compute ratio fail, or certification coverage/error criterion fail).
    - **`INCONCLUSIVE / NO_ESCALATION`**: Zero hard failures, and $\ge 1$ contrast `LCB_95` straddles zero (strict ban on seed extension!).

### D.3 Complete 14-Check Deterministic `G0` Verification Manifest
| # | G0 Check Name | Exact Deterministic Fixture & Acceptance Criterion |
|---:|---|---|
| 1 | `1_hidden_truth_invariance` | Mutating unseen private truth with fixed public stream yields bit-identical proposals & states across all 5 arms. |
| 2 | `2_domain_and_var_renaming_equivariance` | Renaming domains & permuting all 4 covariate columns (including tied-moment edge case) yields exact IEEE-754 prediction & code-length equivariance. |
| 3 | `3_future_probe_and_assess_row_isolation` | Mutating future probes/events AND mutating `FRESH_ASSESS` labels leaves training fits, screening, $\hat{\sigma}_W$, and winner selection bit-identical (`P1-01`). |
| 4 | `4_tree_equals_flat_semantic_and_coding` | Exact IR expansion, prediction, DOF, guard, and prefix code-length equivalence across `Tree`, `Flat`, and `Flat_MatchedRevision`. |
| 5 | `5_empty_prior_recovers_noprior` | `WithPrior(empty_pkg)` recovers `NoPrior` bit-for-bit in both `Tree` and `Flat`. |
| 6 | `6_quarantine_cold_start_and_anti_reuse` | Quarantined priors & `cold_trial_prediction` never acquire incumbent/donor/closure rights; spent `SPENT_ASSESS` rows raise error if re-queried for modified predictors; `cache_reuse` never upgrades uncertified incumbents (`P0-01`, `P1-01`, `P1-07`). |
| 7 | `7_kraft_prefix_codec_and_counterexample` | Complete wire codec (branches + guards + AST/refs + role map + quantized params) round-trips bit-for-bit and satisfies Kraft inequality $\sum 2^{-L} \le 1$ (`P1-03`). |
| 8 | `8_seed_and_digest_disjointness_vs_u4_u5` | Zero overlap of U6 dev/conf/real seeds and lineage digests against ALL sealed U4 and sealed U5 seeds/digests. |
| 9 | `9_grammar_representability_23_families_and_6_physics` | Exact AST witness verification for all 23 Track-A grammar types (`179` skeletons) AND all 6 Track-B physics laws on declared safe supports with zero singularity clipping (`P1-05`, `P1-10`). |
| 10 | `10_zero_magic_constants_static_audit` | Static AST/source audit confirming zero benchmark-tuned magic constants, zero sealed U4/U5 mutations, and zero regime-label branching in engines/proposer. |
| 11 | `11_revocation_and_cert_calibration_controls` | Verifies (a) identical predictor under 12% outliers never revokes, (b) 3.25× falsified relation revokes cleanly, (c) failed/budget-truncated optimizer stays `UNASSESSED`, (d) point-mass counterexample (`P0-01`) respects exact Clopper-Pearson coverage without invalid RMSE UCB claims (`P0-01`, `P1-04`). |
| 12 | `12_synthetic_gate_evaluator_fixtures` | Synthetic `PASS`, `FAIL` (vacuous coverage, floor fail, revocation fail, concentrated cell fail), and `INCONCLUSIVE` fixtures match exact gate evaluator outputs (`P1-02`, `P1-12`). |
| 13 | `13_single_lineage_5arm_and_aufhebung_dag_smoke` | End-to-end 1-lineage smoke across all 5 Track-A arms + 1 Track-B lineage confirming acyclic `sublates` DAG, preserved ancestor provenance, zero cap overruns (`solve/eval/screen/aux`), and exact truncation telemetry (`P1-06`, `P1-08`, `P1-09`). |
| 14 | `14_budget_exceeding_catalog_and_noprior_strength` | Verifies exact catalog size `179 > 36`, exact $S_4$ permutation symmetry, and `NoPrior` achieves `>= 0.92` mean utility on 8 separate fixed Tier-1 calibration fixtures (`P1-05`). |

### D.4 Simultaneous Freeze Boundary
Before opening **either** Track A `u6conf` (640 runs) **or** Track B `u6real` (240 runs), BOTH the engine (`src/hegel_machine/u6/`) AND both confirmation manifests must be frozen at one exact Tier-1 Codex `PASS` + Tier-2 `6 Pro` Max `GO_U6CONF` commit, with zero development observation of any confirmation seed on either track.
