# Hegel Machine U6 — Frozen Design & Experimental Protocol Specification (`U6_FROZEN_SPEC_v5`)

- **Project**: Hegel Machine U6 — *Budget-Constrained Compositional Revision, Aligned Robust MDL Relation Revocation, and Calibrated Holdout Certification*
- **Branch / Namespace**: `paper2/hegel-u6-budgeted-aufhebung` (`src/hegel_machine/u6/`, `tests/test_u6_*`, `scripts/run_u6_*`)
- **Hard Double Isolation**:
  - **0** edits to sealed Paper-1 U4 (`m11_*`, `m12_*`, `u4_*`, `test_u4_*`).
  - **0** edits to sealed Paper-2 U5 (`src/hegel_machine/u5/*`, `tests/test_u5_*`, `scripts/run_u5_*`, `workflow/03_diagnosis/batch_001..008/*`, pinned at `a10cff195` / `274730ce7`).
  - **Disjoint Seed Schedule** (verified programmatically disjoint from all U4 and U5 seeds/digests by `G0 #8`):
    - Public G0 / smoke / calibration fixtures: `30450000` (Track-A smoke), `30450001` (Track-B smoke), `30450010..30450017` (`8` Tier-1 `NoPrior` calibration fixtures), `30450100..30450199` (unit `G0 #1..#12` fixtures);
    - Track A `u6dev` diagnostic ($n = 16$): `30550000 + 1009 * lineage_idx` (`lineage_idx = 0..15`);
    - Track A `u6conf` primary confirmation ($n = 32$): `30650000 + 1009 * lineage_idx` (`lineage_idx = 0..31`);
    - Track B `u6real` secondary physics confirmation ($n = 16$): `30750000 + 1009 * lineage_idx` (`lineage_idx = 0..15`).

---

## 0. Defensible Core Thesis & Round-4 Final Closure Matrix

> **U6 Core Thesis**: Under a prospectively fixed, strictly closed **23-type / 179-skeleton primitive catalog** (with wire-encoded orbit ensembles and multi-branch wrappers over those 179 primitives) and a common `36`-solve per-event cap (full accessibility for ordinary Flat; prospectively fixed bounded reservation policy for retroactive-capable arms), we test whether (1) quarantined structural prior information improves prediction under budget constraints and pure 6-row passive cold-start shots, (2) non-destructive Aufhebung historical-model retention and blanket revision improve continual revision beyond both ordinary `AdaptiveFlat_WithPrior` and a capability-matched flat revision control (`AdaptiveFlat_WithPrior_MatchedRevision`), (3) an aligned robust MDL decision rule reliably revokes outdated relations without exceeding `5%` destruction of valid priors, and (4) an exact distribution-free holdout in-tolerance coverage certificate paired with an empirical trimmed-RMS screen controls erroneous certification at non-vacuous coverage.

All prior critical and Round-2/3 blockers (`U6-R1-P0-01`, `U6-R2-P1-01..08`, `U6-R3-P1-02..04`) were verified **CLOSED** by Round 4. The **sole remaining Round-4 P1 (`U6-R4-P1-01`)** and all routine Section-4 implementation notes are closed completely in this final standalone specification (`U6_FROZEN_SPEC_v5`):

| Round-4 Item | Severity | Exact Closure Location in `U6_FROZEN_SPEC_v5` |
|---|---|---|
| `U6-R4-P1-01` (Part 1: Certified Lower Enclosure vs GL16) | P1 | **Appendix C.2**: Strictly separates diagnostic estimates ($\widehat{\rho}_{\text{GL16}}$, NEVER used for acceptance!) from **certified mathematical lower enclosures $\underline{\rho}_{\text{cert}}$**; acceptance requires **$\underline{\rho}_{\text{cert}} \ge 0.301$**. Stage 1 uses **exact Python `fractions.Fraction` rational moments & matrix inversion** for polynomial truths (`8, 9, 11, 13, 21`) AND **outward-rounded (`math.nextafter`) kink-split cell-interval enclosures** with exact rational $G^{-1}$ and exact $2^k \le 8$ convex-corner maximization for non-polynomial truths (`10, 12, 14, 15, 16, 17, 18, 19, 20, 22`). |
| `U6-R4-P1-01` (Part 2: Uniform Stage-2 Proof Table) | P1 | **Appendix C.2 (Table C.2b)**: Supplies complete mathematical proof of uniform Stage-2 conditional-variance lower bound **$\underline{\rho}_{\text{uniform}}(t) \ge 0.3128 > 0.301$** over the **entire continuous true-parameter box** for ALL 15 mechanisms (`13` exact closed-form elementary analytic proofs + `2` pure-monotonicity outward-rounded 1D interval proofs for types `16` and `17`, zero unimodality assumptions!). Combined with Pigeonhole availability (`>= 6` unused 1/2-var universal-guard types), Stage-2 termination is proved universally. |
| `U6-R4-P1-01` (Part 3: Rational Counterexample in `G0 #9` & Scoped Ledger) | P1 | **Appendix C.2, C.3, & `G0 #9`**: Adds `6 Pro`'s `sum_rational_pair(1.3, 0.5, 1.3, 0.5)` vs `bilinear` fixture (`true_opt = 1.15587626`, raw GL16 `1.157061` banned as certificate, outward-interval `underline_rho_cert = 0.975190 <= 1.15587626` at `N=32` / `1.074078` at `N=64`, accepted via `underline_rho_cert >= 0.301`) alongside exact-rational `TB5(0.21, 0.70)` vs `Duffing` (`233006427225859/4748703500000000`, `0.22151157 < 0.301` rejected!). Explicitly carries each false relation's registered scope (`A1[S_high]`) into applicability & truth ledgers (`valid_prior_total = 0` in `P3` refers strictly to registered garbage-relation scopes). |
| Round-4 Section-4 Implementation Notes | Nonblocking | Explicitly charges `J_fit(H_init_dec)` to `candidate_eval_count` (cached when matching endpoint, reserved in loop guard); maps ALL abnormal non-convergent L-BFGS-B exits fail-closed (`OPT_TRUNCATED` / `OPT_FAILED`, relation `UNASSESSED`); confirms exact byte-vector equality after matching `col_sig` hash; normalizes `-0.0 -> +0.0` on outputs & uses zero-centered canonical grid offsets $q_k - N_k/2$ on symmetric bounds; adopts accurate Flat/retroactive budget wording; labels Table C.1/C.2 diagnostics explicitly as diagnostic estimates distinct from certificates. |

---

## 1. Trace-Supported Diagnoses from Sealed U5 (Motivation Only)

From sealed U5 (`a10cff195`, 512 confirmation runs, primary verdict `FAIL` with `G0 PASS` and `G3 PASS`), read-only trace forensics yielded four working mechanism hypotheses motivating U6 (without reopening U5):
1. **Small-Library Compression Hypothesis**: U5's 17-skeleton library fit within its 48-solve per-event cap ($17 < 48$); `Tree_NoPrior` reached `0.9041` (`0.9414` across 11/12 events), leaving compressed incremental prior headroom (`+0.0067`).
2. **Absolute-Cutoff Revocation Hypothesis**: All 8 missed `P2` revocations (`24/32 = 75%`) occurred on `E08_N1_abundant` (`rel_03`), where U5's fixed cutoff `max(0.65*tol, winner_rob + 0.35*tol)` missed 3–4× relative error ratios below `0.65*tol`.
3. **Destructive-Sublation Hypothesis**: In U5's tree engine, replacing the low-field ancestor concept during high-field revision coincided with a `-0.0490` (`P1`) / `-0.0532` (`P2`) deficit relative to `AdaptiveFlat_WithPrior` on limiting-case domain `E11`.
4. **Fast-Path Closure Promotion Fact**: Deterministic trace inspection confirmed all 32 `E12_return_terminal` `B1_protected_full` false closures (`rmse = 0.123–0.129 > tol = 0.120`) occurred when `cache_reuse` / `incumbent_keep` certified closure without a fresh holdout verification gate.

---

## Appendix A — Evidence, Distribution/Epoch Context, Row Lifecycle, & Certification Contract

### A.1 Formal Distribution-Free In-Tolerance Certificate, Epoch Context, & Empirical Screen
We strictly separate **(1) a finite-sample distribution-free in-tolerance coverage certificate** from **(2) a separate empirical trimmed-RMS operational screen**:

1. **Certified Pair & Observation-Context Estimand**:
   For a fixed deployed predictor $f_d$ on domain $d$ within public domain epoch $e = \text{domain\_epoch\_id}$, let $(X, Y) \sim P_{d,e}$ denote an independent passive observation draw from domain $d$'s epoch-$e$ observation distribution at tolerance $\text{tol} = 0.12$. The certified object is the pair $(f_d, P_{d,e})$ via:
   $$p_{\text{in}}(f_d, P_{d,e}) = \mathbb{P}_{(X, Y) \sim P_{d,e}}\big(|Y - f_d(X)| \le \text{tol}\big).$$
   *(Explicit boundary: $p_{\text{in}}$ bounds noisy-observation in-tolerance probability on $P_{d,e}$, NOT population RMSE over unbounded noise or sealed probe grids. Formally false $p_{\text{in}} < 0.50$ certificates and clean-RMSE operational failures `RMSE > tol` are distinct quantities and reported separately.)*
2. **Conditional i.i.d. Sampling & Independent Bernoulli Contamination**:
   - Within each stationary domain epoch $(d, e)$, passive rows are conditionally i.i.d. draws $(X_i, Y_i) \sim P_{d,e}$ with $X_i \stackrel{\text{iid}}{\sim} \text{Uniform}(S_{d,e})$ and $\epsilon_i \stackrel{\text{iid}}{\sim} \mathcal{N}(0, (0.2\,\text{tol})^2)$.
   - Under `P4`, each passive row independently receives a **Bernoulli(`0.12`)** outlier shock $Z_i \cdot \delta_i$ ($Z_i \stackrel{\text{iid}}{\sim} \text{Bernoulli}(0.12)$, $\delta_i \stackrel{\text{iid}}{\sim} \text{Uniform}(\{-1, +1\}) \cdot \text{Uniform}(4\,\text{tol}, 8\,\text{tol})$ — NEVER fixed-count or stratified).
   - Because the 2/3–1/3 split hashes only immutable opaque `row_uid`, the $n_{\text{val}} = 9$ `FRESH_ASSESS` rows are conditionally i.i.d. draws from $P_{d,e}$ given the pre-assessment predictor $f_d$.
3. **Exact One-Sided Clopper-Pearson Bound with Non-Resetting Sequential Alpha-Spending**:
   - Each domain $d$ maintains a **monotone non-resetting attempt counter** $m \in \{1, 2, \dots\}$ across ALL predictor changes and epochs; $m$ is assigned **BEFORE** inspecting assessment outcomes.
   - On attempt $m$ with never-before-used `FRESH_ASSESS` block $D_{\text{val}}^{(m)}$ ($n_{\text{val}} = 9$ from $n = 27$), compute $K = \sum_{(x_i,y_i)\in D_{\text{val}}^{(m)}} \mathbf{1}(|y_i - f_d(x_i)| \le \text{tol})$ and $\alpha_m = 0.05 / (m(m+1))$ ($\sum_{m \ge 1} \alpha_m = 0.05$):
     $$p_{\text{LCB}}(K, n_{\text{val}}; \alpha_m) = \begin{cases} 0, & K = 0, \\ \text{Beta}^{-1}(\alpha_m;\, K,\, n_{\text{val}} - K + 1), & K \ge 1. \end{cases}$$
   - **Formal Condition**: $p_{\text{LCB}}(K, n_{\text{val}}; \alpha_m) \ge p_0 = 0.50$.
   - *Exact Operating Points ($n_{\text{val}} = 9$)*: $m=1$: $9/9 \Rightarrow 0.663733$, $8/9 \Rightarrow 0.517503$ (`P4` $\mathbb{P}(\text{Bin}(9,0.12)\le 1) = 0.704884$); $m=2$: $9/9 \Rightarrow 0.587462$; $m=3$: $9/9 \Rightarrow 0.543916$; $m=4$: $9/9 \Rightarrow 0.513904$; $m \ge 5$: $9/9 \Rightarrow \le 0.491266 < 0.50$ (impossible from attempt 5 onward; every domain in Track A & Track B receives $\le 3$ abundant batches so $m \le 3 < 5$ without resetting $m$).
   - *Scope*: $\mathbb{P}(\exists m \ge 1 : \text{certified at } m \text{ while } p_{\text{in}}(f_{d,m}, P_{d,e_m}) < 0.50) \le 0.05$ per domain attempt sequence (not a study-wide simultaneous bound).
4. **Separate Empirical Operational RMS Screen (Heuristic, NOT a Confidence Bound)**:
   Additionally require on $D_{\text{val}}^{(m)}$: $\text{robust\_residual\_scale}(y_{\text{val}} - f_d(x_{\text{val}})) \le 0.85 \cdot \text{tol} = 0.102$.
5. **Public Context Binding, Transitive Isolation, & Epoch Invalidation**:
   - Each `AssessmentReceipt` binds `(predictor_ast_sha256, decoded_params_sha256, scope_guard_digest, routing_digest, dependency_digests, support_box_hash, domain_epoch_id, row_uids, attempt_m, p_lcb, rob_rms_val)`.
   - **Transitive Assessment Isolation**: BOTH `support_box_hash` AND the covariate support-shift detector read **EXCLUSIVELY `TRAIN` rows** (NEVER `FRESH_ASSESS` covariates or labels!). Upon batch arrival, split rows first by `row_uid`, then test support shift using ONLY the newly arrived batch's `TRAIN` rows against the active receipt's `TRAIN`-derived `support_box` padded by `5%` of axis span `+ 0.05` absolute floor.
   - `domain_epoch_id` starts at `0` per domain and increments by `+1` whenever (a) any bound predictor/parameter/routing/scope/dependency digest changes, OR (b) the new batch's `TRAIN` covariates fall outside the padded `support_box`.
   - **Historical vs Active Deployment Authorization**: A receipt authorizes `certified_closure = True` at event $t$ ONLY IF all bound digests AND `domain_epoch_id` remain identical AND the deployed predictor is NOT an unresolved symmetry orbit (`|O| == 1`). Any epoch increment immediately sets `certified_closure = False` until a new `FRESH_ASSESS` block is consumed. *Disclaimer: unobservable target-law drift with unchanged predictor and unchanged `TRAIN` covariate support is not covered by a pre-drift receipt.*
   - **`cache_reuse` and `incumbent_keep` NEVER upgrade `certified_closure = False` to `True` without consuming a new `FRESH_ASSESS` block.**

### A.2 Domain-Label-Independent Row Lifecycle & Anti-Adaptive-Reuse Guard
Every public observation row carries an immutable opaque `row_uid` (64-bit hex assigned at world generation, invariant under domain renaming and covariate permutation):
1. **`UNSEEN` $\to$ `SPLIT_ASSIGNED`**: If $n < 18$, 100% `TRAIN` (`0` `FRESH_ASSESS`). If $n \ge 18$ ($n = 27$), sort strictly by `SHA-256(row_uid.encode("ascii")).hexdigest()`: first $\lfloor 2n/3 \rfloor$ (`18`) $\to$ **`TRAIN`**, remaining `9` $\to$ **`FRESH_ASSESS`**.
2. **Strict Training Read Isolation**: Support-shift detection, screening, enumeration, optimization, $\hat{\sigma}_W$, and winner selection read ONLY `TRAIN` and `ARCHIVED_TRAIN_ONLY` rows — NEVER `FRESH_ASSESS` covariates or labels (`G0 #3` mutates BOTH covariates and labels of `FRESH_ASSESS`).
3. **Single-Use Assessment (`FRESH_ASSESS` $\to$ `SPENT_ASSESS`)**: After winner $W$ is fixed from training rows and `attempt_m` is assigned, `FRESH_ASSESS` rows are evaluated **AT MOST ONCE** in that event for (a) holdout revocation corroboration of already-fitted relation candidates and (b) certification of fixed $W$, then immediately transition permanently to **`SPENT_ASSESS`**. Any subsequent predictor modification CANNOT re-query `SPENT_ASSESS` (`RuntimeError` verified by `G0 #6`).
4. **`SPENT_ASSESS` $\to$ `ARCHIVED_TRAIN_ONLY`**: On strictly later events $t' > t$, spent rows may join `ARCHIVED_TRAIN_ONLY` for future training fits, permanently barred from `FRESH_ASSESS`.

### A.3 Unified Opportunity-Indexed Coverage & Mandatory Error Reporting
- **Common Opportunity Index**: $o = (\text{lineage}, \text{regime}, \text{arm}, \text{event}, \text{domain}, \text{probe})$.
- **Stream-Defined Eligible Set ($\mathcal{O}_{\text{elig}}$)**: $o \in \mathcal{O}_{\text{elig}}$ iff the public stream delivered $\ge 1$ abundant batch ($n \ge 18$) on `domain` at or before `event`.
- **Per-`(regime, arm)` Metrics** (NEVER pooled alone):
  - `authorized_cert(o) = 1` iff deployed model holds active non-invalidated receipt matching current digests & `domain_epoch_id`;
  - `certificate_coverage = sum_{o in O_elig} authorized_cert(o) / |O_elig|`;
  - `erroneous_cert(o) = 1` iff `authorized_cert(o) == 1` AND `clean_probe_RMSE(o) > tol`;
  - `operational_cert_error_rate = sum_o erroneous_cert(o) / max(sum_o authorized_cert(o), 1)`;
  - `affected_runs(regime, arm)` = lineages (out of 32) with $\ge 1$ `erroneous_cert(o) == 1`.
  - Reported alongside: `distinct_receipts_issued`, `uncertified_valid_predictions`, `abstentions`, and `formally_false_p_in_receipts` (evaluated separately on $P_{d,e}$).
- **Binding Primary Criteria (`U6_Tree_WithPrior`, 512-run primary Track A)**: Coverage `>= 0.65` (`P1, P2`), `>= 0.45` (`P4`); `operational_cert_error_rate <= 0.03` in ALL FOUR regimes (`P1, P2, P3, P4`, including `P3` in `G3`); AND `affected_runs <= 2 / 32` in ALL 16 primary `(regime, arm)` cells (`CERT_SAFE_ALL_CELLS`; observed count target at $n=32$, NOT a $\le 1\%$ population theorem).

---

## Appendix B — Exact Wire Codec, Closed 179-Primitive Catalog, Surrogate vs Decoded Optimizer, Orbit Equivariance, & Fair Budget Policy

### B.1 Exact Bit-Level Prefix-Free Wire Codec & Aligned Robust MDL Rule
Pillar 2 is a **prospectively fixed, aligned robust MDL penalized-Huber decision rule** (NOT a Bayes factor or Empirical Bayes).

**Exact Prefix-Free Bitstream `encode_bits(H, I) -> str` over `{0, 1}^*`**:
Define **$L_{\mathrm{pf}}(H \mid I) = \text{len}(\text{encode\_bits}(H, I))$** directly in **bits** (canonical storage bytes: `uint32_be(len_bits) || msb_first_zero_padded_bytes(bits)`). Single integer scheme: **Elias-gamma** $E_\gamma(n)$ ($n \ge 1$, length $2\lfloor \log_2 n \rfloor + 1$ bits).

| Field | Exact Bit Encoding | Width / Legality Rules |
|---|---|---|
| 1. `branch_count` $B$ | $E_\gamma(B)$ ($B \ge 1$) | If $B \ge 2$, branches execute in wire order and final branch MUST have `has_guard = 0` (universal fallback; otherwise rejected by decoder). |
| 2. `scope_guard` | `1`b `has_guard`: `0` = universal; `1` = $E_\gamma(C)$ + $C$ clauses sorted by `(feat_idx, op_bit, thr_idx)`, each `2`b `feat_idx` + `1`b `op` (`0`=`<=`, `1`=`>=`) + `11`b `thr_idx` | Wire branch guard threshold quantized on $[-10.0, 10.0]$ at $\delta_g = 0.01$ (`0..2000`; `2001..2047` rejected). Wire branch guards are distinct from mathematical generator support boxes (which may have finer bounds like `[0.996, 1.004]` and are NEVER silently rounded into guards claiming the original $\varepsilon$-bound). |
| 3. `source_tag` | `2`b: `00` = fresh primitive; `01` = active `shared_concept` ref; `10` = quarantined `prior_template` ref; `11` = rejected | `01` illegal if $|I_{\text{active}}| = 0$; `10` illegal if $|I_{\text{prior}}| = 0$. |
| 4. Template / Ref ID | `00`: `5`b `type_id` ($0..22$; `23..31` rejected). `01`: $\lceil \log_2 \max(|I_{\text{active}}|, 1) \rceil$b index into `I_active` (`concept_mint_seq` order). `10`: $\lceil \log_2 \max(|I_{\text{prior}}|, 1) \rceil$b index into `I_prior` (lexicographic `(template_id, template_version)` order). | Fixed width from snapshot $(I_{\text{active}}, I_{\text{prior}})$ (`0`b when $|I| = 1$). |
| 5. `orbit_and_roles` | `1`b `is_orbit_flag`: if `0` (singleton), emit `1` `role_map`; if `1` (unresolved orbit, $|\mathcal{O}| \ge 2$), emit $E_\gamma(|\mathcal{O}|)$ + $|\mathcal{O}|$ strictly increasing distinct sorted entries `(role_map[, swap_bit])` where `2u` and `3a` types include a fixed `1`b `swap_bit` (`0` = evaluate ascending-index pair with $\theta_{\text{wire}}$, `1` = evaluate with $\mathcal{S}_t(\theta_{\text{wire}})$ per Table B.3b; duplicate or unsorted entries rejected). | `role_map` widths: `0` (`const`) = `0`b; `1` = `2`b (`0..3`); `2u` = `3`b (`0..5`, `6..7` rejected); `2o` = `4`b (`0..11`, `12..15` rejected); `3a` = `2`b anchor + `2`b pair (`0..2`, `3` rejected) = `4`b. |
| 6. `refit_and_params` | If `01`: `1`b `refit_flag` (`0` = inherit concept $C$'s exact quantized params, `0` param bits; `1` = emit quantized params). If `00` or `10`: always emit quantized params. | Each $\theta_k \in [\ell_k, u_k]$ quantized on integer grid $\delta_\theta = 10^{-3}$ ($q_k \in \{0..N_k\}$, $N_k = \text{round}((u_k-\ell_k)/10^{-3})$), fixed width $\lceil \log_2(N_k + 1) \rceil$ bits (`> N_k` rejected). **Canonical symmetric decoding**: when $\ell_k = -u_k$ (even $N_k$), decode canonically as $\theta_{q,k} = (q_k - N_k/2) / 1000.0$ (zero-centered exact negation: `-(q - N/2)/1000.0 == ((N - q) - N/2)/1000.0` bit-for-bit, normalized `-0.0 -> +0.0`!). Otherwise decode as `round(lo_int + q_k) / 1000.0` using exact integer milli-units. |

- **Prefix-Free Proof & Surrogate-vs-Decoded Boundary**: Every field is Elias-gamma or fixed bit-width determined strictly by earlier decoded fields $\implies \sum_{H \in \mathcal{H}(I)} 2^{-L_{\mathrm{pf}}(H \mid I)} \le 1$ by construction (`G0 #7`). **Explicit Continuous-Fitting Exception**: Continuous surrogate evaluation of $\mathcal{J}_{\text{fit}}(\theta)$ with exact analytic gradients is permitted **strictly inside** the L-BFGS-B proposal optimizer (Appendix B.4). Outside the inner continuous optimizer, **ALL** final restart acceptance/selection, candidate ranking, winner selection, `L_pf` & MDL scoring ($\Delta J_{\text{tr}}, \Delta \mathcal{L}_{\text{val}}$), revocation checks, deployment predictions, holdout certification, and `AssessmentReceipt` digests MUST execute **strictly on the wire-decoded model `H_dec = decode_bits(encode_bits(H, I), I)`**.
- **Aligned Huber Penalized-Loss Score**: At common adaptive scale $\hat{\sigma}_W = \max(\text{robust\_residual\_scale}(r_W), 0.15 \cdot \text{tol})$ with $\delta = 1.345$:
  $$\mathcal{L}_{\text{Huber}}(M; D, \hat{\sigma}_W) = \frac{1}{\ln 2} \sum_{(x,y) \in D} \rho_\delta\!\left(\frac{y - \hat{y}_M(x)}{\hat{\sigma}_W}\right), \qquad \rho_\delta(u) = \begin{cases} \frac{1}{2} u^2, & |u| \le \delta, \\ \delta(|u| - \frac{1}{2}\delta), & |u| > \delta. \end{cases}$$
  On `TRAIN` $D_{\text{tr}}$ and single-use `FRESH_ASSESS` $D_{\text{val}}$:
  $$\Delta J_{\text{tr}}(T_r, W) = [\mathcal{L}_{\text{Huber}}(T_r; D_{\text{tr}}, \hat{\sigma}_W) + L_{\mathrm{pf}}(T_r \mid I)] - [\mathcal{L}_{\text{Huber}}(W; D_{\text{tr}}, \hat{\sigma}_W) + L_{\mathrm{pf}}(W \mid I)],$$
  $$\Delta \mathcal{L}_{\text{val}}(T_r, W) = \mathcal{L}_{\text{Huber}}(T_r; D_{\text{val}}, \hat{\sigma}_W) - \mathcal{L}_{\text{Huber}}(W; D_{\text{val}}, \hat{\sigma}_W).$$
  *(Both compared models are evaluated at the same adaptive scale $\hat{\sigma}_W$; equal additive log-normalizing constants would cancel if included, while the pairwise Huber loss difference itself scales with $\hat{\sigma}_W$, e.g., as $(\text{SSE}_{T_r} - \text{SSE}_W)/(2\hat{\sigma}_W^2 \ln 2)$ in the quadratic region.)*

### B.2 Unified Truth-Validity / Relation Null, Zero-Centered Trimmed RMS, & Scoped Retirement
1. **Unified $\varepsilon$-Validity & Relation Null Hypothesis**: A prior template or relation `(T, domain_d, scope_S)` is **truth-valid** on `(d, S)` iff $\exists \theta^* \in \Theta_{\text{grammar}}(T)$ such that $\sup_{x \in S} |f_T(x; \theta^*) - f^\star_d(x)| \le 0.35 \cdot \text{tol} = 0.042$ (exact structural membership is $\varepsilon = 0$; verified limiting-case correspondences satisfy $0 < \sup_{S_{\text{low}}} \le 0.042$ strictly on $S_{\text{low}}$ and are NOT valid on $S_{\text{high}}$). Every falsified relation in `P2`/`P3`/`P4` carries a **rigorously certified mathematical lower enclosure** $\underline{\rho}_{\text{cert}} \ge 0.301 > 0.30$ on its **registered target scope** (Appendix C.2). Valid-prior destruction counts both exact-match ($\varepsilon=0$) and scoped limiting-case ($0 < \varepsilon \le 0.042$ on $S_{\text{low}}$) valid priors, with separate breakdown reported in the ledger.
2. **Exact Zero-Centered Trimmed RMS**: $\text{robust\_residual\_scale}(r) = \sqrt{\frac{1}{m} \sum_{i=1}^{m} |r|_{(i)}^2}$ with $m = \max(1, \lfloor 0.80 n \rfloor)$ sorted around **zero**.
3. **Revocation Rule** (abundant batches $n \ge 18$, wire-decoded $W$ beats $T_r$ on the relation's registered scope): Revoke directed relation edge $r$ on domain $d$ iff **ALL FOUR** hold:
   - $T_r$ terminated with status **`OK`** (normal L-BFGS-B convergence with zero budget truncation and zero abnormal line-search exit — **`OPT_TRUNCATED` and `OPT_FAILED` NEVER revoke and mark $r$ as `UNASSESSED`**);
   - $\Delta J_{\text{tr}}(T_r, W) \ge \tau_{\text{MDL}} = 6.644$ bits;
   - Single-use holdout corroboration on $D_{\text{val}}$: $\Delta \mathcal{L}_{\text{val}}(T_r, W) > 1.0$ bit;
   - Aligned zero-centered relative scale separation: $\text{robust\_residual\_scale}(y_{\text{tr}} - \hat{y}_{T_r}) / \hat{\sigma}_W \ge 1.50$.
4. **Unassessed Handling & Scoped Retirement**: `OPT_TRUNCATED`, `OPT_FAILED`, or event-budget skip marks $r$ as **`UNASSESSED`** (retained in `false_relation_total`). Edge revocation blocks only edge $r$ on domain $d$; template retirement is strictly keyed by `(template_id, domain_id, scope_guard_digest)`.

### B.3 Strictly Closed 23-Type / 179-Primitive Catalog, Screening, Exact Float64 Orbit Equality, & Parameter Transport
Public covariates: $p = 4$ covariates $(x_0, x_1, x_2, x_3)$ permuted uniformly per lineage (`4! = 24`).
**Closed Primitive Catalog**: Every primitive across all 3 phases belongs to the exact **23-type / 179-skeleton primitive catalog** below (`depth <= 3`, `additive_terms <= 4`, `k <= 4`; Phase 3 NEVER constructs out-of-catalog sums; orbit ensembles and multi-branch states are explicit wire wrappers over these 179 primitives). Formulas below specify exact IEEE-754 parenthesization for zero-ULP swap invariance:

| ID | Template Name | Tier | Arity (`#Skel`) | Exact Parenthesized Formula | Exact Grammar Supports & Bit Widths ($\delta_\theta = 10^{-3}$) | Screening Midpoint Shape | Public Domain Guard | Fresh `L_pf` |
|---:|---|---:|---|---|---|---:|---|---:|
| 0 | `const` | 1 | `0` (`1`) | $p_0$ | $p_0 \in [-10,10]$ (`15`b) | linear | universal | `25`b |
| 1 | `linear` | 1 | `1` (`4`) | $p_0 x_i + p_1$ | $p_0, p_1 \in [-10,10]$ (`15`b×2) | linear | universal | `42`b |
| 2 | `quadratic` | 1 | `1` (`4`) | $(p_0 x_i^2 + p_1 x_i) + p_2$ | $p_0, p_1, p_2 \in [-6,6]$ (`14`b×3) | linear | universal | `54`b |
| 3 | `rational_sat` | 1 | `1` (`4`) | $\frac{p_0 x_i}{p_1 + |x_i|} + p_2$ | $p_0 \in [-6,6]$ (`14`b), $p_1 \in [0.2,4.0]$ (`12`b), $p_2 \in [-5,5]$ (`14`b) | $p_1=2.10$ | universal | `52`b |
| 4 | `exp_decay` | 1 | `1` (`4`) | $p_0 e^{-p_1 x_i} + p_2$ | $p_0 \in [-5,5]$ (`14`b), $p_1 \in [0.1,2.5]$ (`12`b), $p_2 \in [-5,5]$ (`14`b) | $p_1=1.30$ | $\min(x_i) \ge -2.50$ | `52`b |
| 5 | `sinusoidal` | 1 | `1` (`4`) | $p_0 \sin(p_1 x_i) + p_2$ | $p_0 \in [-5,5]$ (`14`b), $p_1 \in [0.3,3.0]$ (`12`b), $p_2 \in [-5,5]$ (`14`b) | $p_1=1.65$ | universal | `52`b |
| 6 | `tanh_sat` | 1 | `1` (`4`) | $p_0 \tanh(p_1 x_i) + p_2$ | $p_0 \in [-6,6]$ (`14`b), $p_1 \in [0.2,3.0]$ (`12`b), $p_2 \in [-5,5]$ (`14`b) | $p_1=1.60$ | universal | `52`b |
| 7 | `log_quad` | 1 | `1` (`4`) | $p_0 \ln(1 + p_1 x_i^2) + p_2$ | $p_0 \in [-5,5]$ (`14`b), $p_1 \in [0.2,4.0]$ (`12`b), $p_2 \in [-5,5]$ (`14`b) | $p_1=2.10$ | universal | `52`b |
| 8 | `bilinear` | 2 | `2u` (`6`) | $p_0 (x_i x_j) + p_1$ | $p_0, p_1 \in [-5,5]$ (`14`b×2) | linear | universal | `41`b |
| 9 | `sum_quad_pair` | 2 | `2u` (`6`) | $(p_0 x_i^2 + p_1 x_j^2) + p_2$ | $p_0, p_1, p_2 \in [-5,5]$ (`14`b×3) | linear | universal | `55`b |
| 10 | `prod_tanh` | 2 | `2u` (`6`) | $p_0 (\tanh(p_1 x_i) \cdot \tanh(p_2 x_j)) + p_3$ | $p_0, p_3 \in [-5,5]$ (`14`b), $p_1, p_2 \in [0.2,3.0]$ (`12`b) | $p_1=p_2=1.60$ | universal | `65`b |
| 11 | `radiative_convective` | 2 | `2u` (`6`) | $p_0(x_i^4 - x_j^4) + p_1(x_i - x_j)$ | $p_0 \in [-2,2]$ (`12`b), $p_1 \in [-3,3]$ (`13`b) | linear | universal | `38`b |
| 12 | `sum_rational_pair` | 2 | `2u` (`6`) | $\frac{p_0 x_i}{p_1 + |x_i|} + \frac{p_2 x_j}{p_3 + |x_j|}$ | $p_0, p_2 \in [-5,5]$ (`14`b), $p_1, p_3 \in [0.2,4.0]$ (`12`b) | $p_1=p_3=2.10$ | universal | `65`b |
| 13 | `duffing_damped` | 2 | `2o` (`12`) | $(p_0 x_i + p_1 x_i^3) + p_2 x_j$ | $p_0 \in [-6,6]$ (`14`b), $p_1 \in [-3,3]$ (`13`b), $p_2 \in [-4,4]$ (`13`b) | linear | universal | `54`b |
| 14 | `vdw_pressure` | 2 | `2o` (`12`) | $\frac{p_0 x_i}{x_j - p_1} - \frac{p_2}{x_j^2}$ | $p_0 \in [0.1,5.0]$ (`13`b), $p_1 \in [0.05,0.8]$ (`10`b), $p_2 \in [0,3.0]$ (`12`b) | $p_1=0.425$ | $\min(x_j) \ge 1.00$ | `49`b |
| 15 | `relativistic_ke` | 2 | `2o` (`12`) | $p_0 x_i [(1 - x_j^2)^{-1/2} - 1]$ | $p_0 \in [0.2,5.0]$ (`13`b) | linear | $\max(|x_j|) \le 0.92$ | `27`b |
| 16 | `inhibited_michaelis` | 2 | `2o` (`12`) | $\frac{p_0 x_i}{p_1(1 + p_2 x_j) + x_i}$ | $p_0 \in [0.5,8.0]$ (`13`b), $p_1 \in [0.2,3.0]$ (`12`b), $p_2 \in [0.1,3.0]$ (`12`b) | $p_1=1.60, p_2=1.55$ | $\min(x_i)\ge 0, \min(x_j)\ge 0$ | `51`b |
| 17 | `arrhenius_logistic_rate` | 2 | `2o` (`12`) | $p_0 e^{-p_1/(1 + x_i)} x_j (1 - p_2 x_j)$ | $p_0 \in [0.5,12.0]$ (`14`b), $p_1 \in [0.2,3.0]$ (`12`b), $p_2 \in [0.1,1.5]$ (`11`b) | $p_1=1.60, p_2=0.80$ | $\min(x_i) \ge -0.50$ | `51`b |
| 18 | `damped_osc` | 2 | `2o` (`12`) | $p_0 e^{-p_1 |x_i|} \sin(p_2 x_j) + p_3$ | $p_0 \in [-5,5]$ (`14`b), $p_1 \in [0.1,2.5]$ (`12`b), $p_2 \in [0.3,3.0]$ (`12`b), $p_3 \in [-3,3]$ (`13`b) | $p_1=1.30, p_2=1.65$ | universal | `65`b |
| 19 | `rational_plus_bilin` | 3 | `3a` (`12`) | $\frac{p_0 x_i}{p_1 + |x_i|} + (p_2 (x_j x_k) + p_3)$ | $p_0 \in [-5,5]$ (`14`b), $p_1 \in [0.2,4.0]$ (`12`b), $p_2 \in [-4,4]$ (`13`b), $p_3 \in [-3,3]$ (`13`b) | $p_1=2.10$ | universal | `66`b |
| 20 | `exp_mod_lin_pair` | 3 | `3a` (`12`) | $e^{-p_0 |x_i|}(p_1 x_j + p_2 x_k) + p_3$ | $p_0 \in [0.1,2.5]$ (`12`b), $p_1, p_2 \in [-4,4]$ (`13`b), $p_3 \in [-3,3]$ (`13`b) | $p_0=1.30$ | universal | `65`b |
| 21 | `duffing_plus_lin_pair` | 3 | `3a` (`12`) | $(p_0 x_i + p_1 x_i^3) + (p_2 x_j + p_3 x_k)$ | $p_0 \in [-6,6]$ (`14`b), $p_1 \in [-3,3]$ (`13`b), $p_2, p_3 \in [-4,4]$ (`13`b) | linear | universal | `67`b |
| 22 | `tanh_plus_bilin` | 3 | `3a` (`12`) | $p_0 \tanh(p_1 x_i) + (p_2 (x_j x_k) + p_3)$ | $p_0 \in [-5,5]$ (`14`b), $p_1 \in [0.2,3.0]$ (`12`b), $p_2 \in [-4,4]$ (`13`b), $p_3 \in [-3,3]$ (`13`b) | $p_1=1.60$ | universal | `66`b |

**Table B.3b — Exact Semantic Role-Swap Involution $\mathcal{S}_t(\theta)$ for ALL `2u` and `3a` Families** (exact involution $\mathcal{S}_t(\mathcal{S}_t(\theta)) = \theta$ preserving canonical zero-centered $10^{-3}$ wire grid and bit-widths identically):
- `8 (bilinear)`, `19 (rational_plus_bilin)`, `22 (tanh_plus_bilin)`: Identity $\mathcal{S}_t(\theta) = \theta$;
- `9 (sum_quad_pair)`: $(p_0, p_1, p_2) \mapsto (p_1, p_0, p_2)$;
- `10 (prod_tanh)`: $(p_0, p_1, p_2, p_3) \mapsto (p_0, p_2, p_1, p_3)$;
- `11 (radiative_convective)`: $(p_0, p_1) \mapsto (-p_0, -p_1)$;
- `12 (sum_rational_pair)`: $(p_0, p_1, p_2, p_3) \mapsto (p_2, p_3, p_0, p_1)$;
- `20 (exp_mod_lin_pair)`: $(p_0, p_1, p_2, p_3) \mapsto (p_0, p_2, p_1, p_3)$;
- `21 (duffing_plus_lin_pair)`: $(p_0, p_1, p_2, p_3) \mapsto (p_0, p_1, p_3, p_2)$.

**Exact Float64 Orbit Equality, Parameter Transport, & Symmetric Output**:
1. **Exact Canonical Byte Equality (Literal `iff` Verified!)**: Order training rows by `SHA-256(row_uid)`. Normalize signed zero (`v = 0.0 if v == 0.0 else float(v)`). Form canonical byte vector `col_bytes(j) = b"".join(struct.pack(">d", v_{r,j}) for r in sorted_train_rows)` and hash `col_sig(j) = SHA-256(col_bytes(j))`. Two columns are declared equivalent **iff** `col_sig(j1) == col_sig(j2)` AND explicit `col_bytes(j1) == col_bytes(j2)` confirms literal byte-vector identity!
2. **Data-Canonical Semantic Slot Order & Orbit Construction**: For every `2u` pair $\{j, k\}$ or `3a` pair $\{j, k\}$, order `(a, b)` by `(col_sig, col_bytes)`: if `col_bytes(j) == col_bytes(k)` include BOTH `(j, k)` and `(k, j)` in $\mathcal{O}$. Group primitives sharing identical `(type_id, canonical_col_sig_tuple, canonical_col_bytes_tuple)` into one orbit $\mathcal{O}$; fit ONE representative in data-canonical semantic order `(a, b)`, yielding wire-decoded $\theta^*$. Singleton (`|O|==1`) stores ascending `role_map` with $\theta^*$ if $a < b$ else $\mathcal{S}_t(\theta^*)$; orbit (`|O|>=2`) stores $\theta^*$ + sorted `(ascending_role_map, swap_bit)` entries.
3. **Exact Public Screening `s_screen(H; X_tr, y_tr)`** (`+1` `screen_eval_count <= 256` per legal primitive): Build canonical basis $\Phi_H$ in data-canonical semantic column order using Table B.3 midpoint shape params; compute $\hat{\beta}_H = (\Phi_H^\top \Phi_H + 10^{-4} I)^{-1} \Phi_H^\top y_{\text{tr}}$; return $-\text{robust\_residual\_scale}(y_{\text{tr}} - \Phi_H \hat{\beta}_H) - 0.002 \cdot k_{\text{free}}(H)$. Rank distinct orbits by `(-round(s_screen, 12), type_id, canonical_col_sig_tuple)`.
4. **Exact Symmetric Orbit Output**: On query $x$, evaluate `vals = [0.0 if v == 0.0 else float(v) for v in (f_o(x; theta_o) for o in orbit)]` (normalizing `-0.0 -> +0.0`!). If `len(set(vals)) == 1`, return `vals[0]`; otherwise ALWAYS return **`math.fsum(sorted(vals)) / len(vals)`** (normalized `-0.0 -> +0.0`). Any model with $|\mathcal{O}| > 1$ has `certified_closure = False` and `can_be_donor = False` unconditionally.

### B.4 Continuous Surrogate Optimizer, Exhaustive 3-State Termination, Hard Accounting, & Fair Budget Policy
- **Continuous Surrogate Objective with Exact Analytic Gradients**: Each restart minimizes smooth $\mathcal{J}_{\text{fit}}(\theta) = \mathcal{L}_{\text{Huber}}(\theta; D_{\text{tr}}, \text{tol}) + 10^{-4} \sum_k \left(\frac{\theta_k - \theta_{k,\text{mid}}}{(u_k - \ell_k)/2}\right)^2$ on $\prod_k [\ell_k, u_k]$ via SciPy L-BFGS-B with **exact analytic gradients `jac=True`** (zero finite-difference calls!).
- **Hard Objective-Evaluation Wrapper (`HardEvalBudget`) & Unified Solve Unit (`1 solve = 1 template fit`)**:
  Wrap `(f, g) = eval_fg(theta)` in a strict counter raising `_BudgetExceeded` immediately BEFORE the `(max_evals + 1)`-th call:
  - Linear-in-parameters types (`0, 1, 2, 8, 9, 11, 13, 15, 21`) & nonlinear $k \le 2$: `R = 1` restart (`max_evals = 120`, init = clipped $\hat{\beta}_H$ + midpoint shape) = **`1 solve`**.
  - Nonlinear $k \ge 3$: `R = 2` deterministic restarts (`max_evals = 60` each $\implies \le 120$ total `(f, g)` calls per solve) = **`1 solve`**:
    - Restart 1: clipped $\hat{\beta}_H$ (linear) + $\theta_{\text{mid}}$ (nonlinear shape);
    - Restart 2: $\theta_{\text{mid}}$ (linear) + $0.75\,\theta_{\text{mid}} + 0.25\,u$ (nonlinear shape, swap-invariant!).
- **Mandatory Wire-Decoded Finalization, Initializer Eval Charge, & Exhaustive Fail-Closed Termination Status**:
  - For each restart, evaluate the wire-decoded initializer `J_fit(H_init_dec)` (charging `+1` to `candidate_eval_count`, cached across identical decoded states) and evaluate the wire-decoded endpoint `J_fit(H_end_dec)` (charging `+1` to `candidate_eval_count` unless `H_end_dec == H_init_dec`). Thus a 1-restart solve needs at most `2` candidate evals and a 2-restart solve needs at most `4` candidate evals; every phase loop checks `solve_count < main_solve_cap` AND `candidate_eval_count + 2 * R_needed <= main_candidate_eval_cap` before launching a solve (`max_candidate_evals_per_event = 144`, strictly matching `36 * 4 = 144` so candidate-eval accounting never artificially starves a 36-solve run while remaining strictly capped across all 5 arms!).
  - **Exhaustive 3-State Termination Mapping** (covers EVERY possible SciPy L-BFGS-B exit code fail-closed!):
    1. **`OK`**: $\ge 1$ restart returned `res.success == True` with zero `_BudgetExceeded` AND finite wire-decoded $\mathcal{J}_{\text{fit}}(H_{\text{end,dec}}) \le \mathcal{J}_{\text{fit}}(H_{\text{init,dec}}) + 10^{-9}$. Pick the best `OK` restart minimizing $\mathcal{J}_{\text{fit}}(H_{\text{end,dec}})$ (ties within `1e-12` broken by smallest normalized $\ell_2$ to $\theta_{\text{mid}}$, then Restart 1).
    2. **`OPT_TRUNCATED`**: Zero restarts reached `OK`, AND $\ge 1$ restart terminated via `_BudgetExceeded` OR any non-convergent abnormal L-BFGS-B exit (`res.success == False`, e.g., `maxiter`, abnormal line search) while still producing finite wire-decoded $\mathcal{J}_{\text{fit}}(H_{\text{end,dec}}) \le \mathcal{J}_{\text{fit}}(H_{\text{init,dec}}) + 10^{-9}$. **Fail-Closed Rule**: `OPT_TRUNCATED` may compete for prediction, **but NEVER authorizes relation revocation** (relation $r$ MUST stay **`UNASSESSED`**!).
    3. **`OPT_FAILED`**: Every restart produced non-finite values, invalid domain-guard evaluation, or worsened beyond `J_fit(H_init_dec) + 1e-9`. Excluded from winner selection; relation $r$ stays **`UNASSESSED`**.
- **Common Per-Event Hard Ceilings & Fair Allocation Policy Across ALL 5 Arms**:
  Every arm shares the exact same hard ceilings: **`max_solves = 36`**, **`max_candidate_evals = 144`**, **`max_screen_evals = 256`**, **`max_auxiliary_evals = 256`**, `max_active_queries_per_lineage = 6` (`24` rows), plus logged `surrogate_fg_eval_count <= 120 * solves`.
  - **Full Budget Accessibility for Ordinary Flat (`AdaptiveFlat_NoPrior`, `AdaptiveFlat_WithPrior`)**: ZERO reserved solves — ALL `36 / 144 / 256 / 256` are directly accessible to main-event Phases 1–3 on **EVERY** event (both scarce and abundant).
  - **Prospectively Fixed Bounded Reservation Policy for Retroactive-Capable Arms (`U6_Tree_*`, `AdaptiveFlat_WithPrior_MatchedRevision`)**:
    - On scarce events ($n < 18$) OR abundant events with **zero eligible retroactive targets**: ZERO reserve — ALL `36 / 144 / 256 / 256` go to main Phases 1–3.
    - On abundant events with **$\ge 1$ eligible retroactive target**: reserve `4` solves / `16` candidate evals / `32` aux evals (`32 / 128 / 256 / 224` main search + up to `4 / 16 / 0 / 32` retroactive revision $\implies$ total ceiling identical at `36 / 144 / 256 / 256`). Event execution order is strictly: **(i) `TRAIN`-only support-shift check $\to$ (ii) Main Phases 1–3 $\to$ (iii) Winner Selection $\to$ (iv) Single-Use `FRESH_ASSESS` Revocation & Certification $\to$ (v) Retroactive Revision within reserved `4/16/32` sub-budget** (main search never reopens after `FRESH_ASSESS` consumption).
- **Exact 3-Phase Deterministic Main-Event Scheduler**:
  1. **Phase 1 (up to `14` solves)**: Active `shared_concept` transfers (up to 4) + top-screened Tier-1 orbits (up to 10); early-exit iff verified/non-prior `rob_err <= 0.30 * tol` AND no untested active relation targets domain $d$.
  2. **Phase 2 (`WithPrior` ONLY, capped at `B_prior <= 6` solves)**: Rank non-retired/non-revoked guard-eligible prior templates by `(is_untested_target_relation_for_d, round(s_screen, 12), type_id, canonical_col_sig_tuple)`; fit up to `6`; early-exit once all target relations for $d$ are tested and remaining priors score below best baseline.
  3. **Phase 3 (Closed Tier-2 & Tier-3 Primitive Search, remaining main solves up to `36` or `32`)**: Fit remaining unfitted Tier-2/Tier-3 catalog orbits strictly in descending `s_screen` order until cap reached or clean early-exit (`rob_err <= 0.28 * tol` AND all active domain relations tested).
- **`G0 #5` Empty-Prior Invariance**: Empty `prior_pkg` executes `0` Phase-2 solves $\implies$ `WithPrior(empty)` matches `NoPrior` bit-for-bit in both `Tree` and `Flat`. `G3` remains strictly falsifiable.

### B.5–B.7 Cold-Start Authority, Non-Destructive Aufhebung DAG, & Capability-Matched 5th Arm
- **Cold-Start (`E02, E07, TB02, TB06`)**: `n = 6` passive `TRAIN` rows, `allow_active_queries = False` (`0` queries). Data-fitted cold-start prior holds `permission_state = "cold_trial_prediction"` (`certified_closure = False`, `can_be_donor = False`, `can_be_incumbent_fallback = False`, wire-decoded execution digest).
- **Non-Destructive Aufhebung DAG**: Acyclic `sublates: C_high -> C_low` separated from predictive routing; `C_low` remains in `I_active` with original provenance/receipt (no automatic new-domain authority); any routing/sublation/dependency mutation increments `domain_epoch_id`, invalidates digests, and resets `certified_closure = False`.
- **5th Arm (`AdaptiveFlat_WithPrior_MatchedRevision`)**: Unstructured flat historical-model retention + flat retroactive re-check (`max_retro_targets = 4`, identical `4/16/32` reservation when $\ge 1$ target exists, identical `trial_link` & protected-B guard, zero tree/blanket topology). BOTH `U6_Tree` (blanket targets) and `MatchedRevision` (all observed uncertified/scarce domains) rank targets identically by `(-round(latest_train_rob_err, 6), -last_seen_event_idx, domain_creation_seq)`.
- **Binding Hierarchy Claim Boolean (IUT Conjunction)**:
  $$H_{\text{claim}} \equiv \big[\text{LCB}_{95}(\Delta_{\text{hier,P1}}) > 0\big] \land \big[\text{LCB}_{95}(\Delta_{\text{hier,P2}}) > 0\big] \land \big[\text{LCB}_{95}(\Delta_{\text{hier,P2,E05}}) > 0\big]$$
  (`P4` $\Delta_{\text{hier,P4}}$ reported separately; no post-matching interaction claim permitted).

---

## Appendix C — Complete Generator Manifests, Rigorously Certified False-Prior Constructor, & Track-A / Track-B Tables (`U6-R4-P1-01`)

### C.1 Track-B 6-Row Textbook Physics Correspondence Manifest (Exact Tier-1 $\to$ Tier-2 Catalog Witnesses)
Every full law and limiting low law is an exact Table B.3 primitive with strictly positive singularity margins and ZERO secret-parameter scaling (unused covariates $\stackrel{\text{iid}}{\sim} \text{Uniform}(0.1, 1.5)$; ground truth on $S_{\text{low}}$ always evaluates $f_{\text{full}}$; numerical columns below are diagnostic grid/GL16 estimates — formal separation certificates are governed strictly by Appendix C.2):

| ID | Correspondence | Full Law (`Tier-2`) & True-Param Box | High Box $S_{\text{high}}$ | Limiting Law (`Tier-1`) & Low Box $S_{\text{low}}$ | Diagnostic $\widehat{\sup}_{\text{low}}$ (grid+corners) & Fixed-Role GL16 Diagnostic $\widehat{\text{RMSE}}_{\text{high}}$ |
|---|---|---|---|---|---|
| `TB1` | **Hooke $\to$ Duffing** | `13` (`duffing_damped`): $\theta_1\in[-3,-0.5], \theta_2\in[-1.5,-0.4], \theta_3\in[-1,-0.3]$ | $[-1.8,1.8]\times[-1.5,1.5]$ | `1` (`linear`, $\theta_1 x_a$); $[-0.22,0.22]\times[-0.015,0.015]$ | $\widehat{\sup}_{\text{low}}=0.0310\le 0.042$; GL16 diag $=0.438$ |
| `TB2` | **Ideal Gas $\to$ vdW** | `14` (`vdw_pressure`): $\theta_1\in[1.4,2.2], \theta_2\in[0.1,0.35], \theta_3\in[0.3,0.9]$ | $[1.2,4.2]\times[1.2,4.5]$ | `1` (`linear`, $(\theta_1/8)x_a$); $[1,2]\times[7.95,8.05]$ | $\widehat{\sup}_{\text{low}}=0.0242\le 0.042$; GL16 diag $=0.562$ |
| `TB3` | **Newton $\to$ Rel. KE** | `15` (`relativistic_ke`): $\theta_1\in[1.8,3.0]$ | $[0.6,2.4]\times[0.05,0.88]$ | `2` (`quadratic`, $\frac{1}{2}\theta_1 x_b^2$); $[0.99,1.01]\times[0.05,0.24]$ | $\widehat{\sup}_{\text{low}}=0.0048\le 0.042$; GL16 diag $=0.354$ |
| `TB4` | **Linear $\to$ Inhib. MM** | `16` (`inhibited_michaelis`): $\theta_1\in[4.5,6.0], \theta_2\in[0.8,1.4], \theta_3\in[0.8,1.8]$ | $[0.05,4.5]\times[0.0,2.5]$ | `1` (`linear`, $(\theta_1/\theta_2)x_a$); $[0.005,0.025]\times[0,0.015]$ | $\widehat{\sup}_{\text{low}}=0.0103\le 0.042$; GL16 diag $=0.357$ |
| `TB5` | **Newton $\to$ Rad-Conv** | `11` (`radiative_convective`): $\theta_1\in[0.2,0.5], \theta_2\in[0.6,1.6]$ | $[0.8,1.8]^2$ | `1` (`linear`, $(4\theta_1+\theta_2)(x_a-1)$); $[0.92,1.08]\times[0.996,1.004]$ | $\widehat{\sup}_{\text{low}}=0.0346\le 0.042$; GL16 diag $=0.758$ |
| `TB6` | **Exp $\to$ Arrh-Logist** | `17` (`arrhenius_logistic_rate`): $\theta_1\in[7.5,9.5], \theta_2\in[0.7,1.3], \theta_3\in[0.65,0.92]$ | $[-0.3,2.5]\times[0.05,0.95]$ | `1` (`linear`, $\theta_1 e^{-\theta_2/2}x_b$); $[0.996,1.004]\times[0.01,0.055]$ | $\widehat{\sup}_{\text{low}}=0.0189\le 0.042$; GL16 diag $=0.318$ |

### C.2 Complete Track-A Generator Table (`types 8..22`) & Rigorously Certified Two-Stage False-Prior Constructor (`U6-R4-P1-01`)
1. **Complete 15-Row Authoritative Track-A Generator Table** (`±[a, b]` = uniform sign $\times \text{Uniform}[a, b]$; unused covariates $\stackrel{\text{iid}}{\sim} \text{Uniform}(-1.5, 1.5)$; uniform $S_4$ permutation per lineage; **ZERO truth resampling or conditioning**):

| Type ID | Template Name | Active Box $S_{\text{high}}$ | Exact True-Parameter Sampling Box (Strictly Inside Table B.3) | Coupled `TA` Pair (when sampled as `H_A`) |
|---:|---|---|---|---|
| 8 | `bilinear` | $[-1.7, 1.7]^2$ | $p_0 \sim \pm[0.8, 2.2],\; p_1 \sim [-1, 1]$ | non-coupled pool only |
| 9 | `sum_quad_pair` | $[-1.6, 1.6]^2$ | $p_0, p_1 \sim \pm[0.6, 1.8],\; p_2 \sim [-1, 1]$ | **`TA6`**: `quadratic` on $[-1.5,1.5]\times[-0.15,0.15]$ ($\widehat{\sup}_{\text{low}}=0.0405$; exact analytic $\inf_{\text{quad}}=0.4579$) |
| 10 | `prod_tanh` | $[-1.8, 1.8]^2$ | $p_0 \sim \pm[1.5, 3.0],\; p_1, p_2 \sim [0.6, 1.8],\; p_3 \sim [-1, 1]$ | non-coupled pool only |
| 11 | `radiative_convective` | $[0.8, 1.8]^2$ | $p_0 \sim [0.2, 0.5],\; p_1 \sim [0.6, 1.6]$ (same as `TB5`) | non-coupled pool only |
| 12 | `sum_rational_pair` | $[-2.0, 2.0]^2$ | $p_0, p_2 \sim \pm[1.2, 2.8],\; p_1, p_3 \sim [0.4, 1.6]$ | non-coupled pool only |
| 13 | `duffing_damped` | $[-1.8, 1.8]\times[-1.5, 1.5]$ | $p_0 \sim [-2.5, 2.5],\; p_1, p_2 \sim \pm[0.5, 1.5]$ | **`TA1`**: `linear` on $[-0.22,0.22]\times[-0.015,0.015]$ ($\widehat{\sup}_{\text{low}}=0.0385$; GL16 diag $=0.618$) |
| 14 | `vdw_pressure` | $[1.2, 4.2]\times[1.2, 4.5]$ | $p_0 \sim [1.4, 2.2],\; p_1 \sim [0.1, 0.35],\; p_2 \sim [0.3, 0.9]$ (same as `TB2`) | non-coupled pool only |
| 15 | `relativistic_ke` | $[0.6, 2.4]\times[0.05, 0.88]$ | $p_0 \sim [1.8, 3.0]$ (same as `TB3`) | non-coupled pool only |
| 16 | `inhibited_michaelis` | $[0.05, 4.5]\times[0.0, 2.5]$ | $p_0 \sim [4.5, 6.0],\; p_1 \sim [0.8, 1.4],\; p_2 \sim [0.8, 1.8]$ (same as `TB4`) | non-coupled pool only |
| 17 | `arrhenius_logistic_rate` | $[-0.3, 2.5]\times[0.05, 0.95]$ | $p_0 \sim [7.5, 9.5],\; p_1 \sim [0.7, 1.3],\; p_2 \sim [0.65, 0.92]$ (same as `TB6`) | non-coupled pool only |
| 18 | `damped_osc` | $[-1.8, 1.8]^2$ | $p_0 \sim \pm[1.5, 3.0],\; p_1 \sim [0.3, 1.2],\; p_2 \sim [0.8, 2.2],\; p_3 \sim [-1, 1]$ | non-coupled pool only |
| 19 | `rational_plus_bilin` | $[-2.0, 2.0]\times[-1.6, 1.6]^2$ | $p_0 \sim \pm[1.0, 3.0],\; p_1 \sim [0.4, 1.5],\; p_2 \sim \pm[0.8, 1.8],\; p_3 \sim [-1, 1]$ | **`TA3`**: `rational_sat` on $[-2,2]\times[-0.12,0.12]^2$ ($\widehat{\sup}_{\text{low}}=0.0259$; exact analytic $\inf_{h(x_a)}=0.6827$) |
| 20 | `exp_mod_lin_pair` | $[-2.0, 2.0]\times[-1.5, 1.5]^2$ | $p_0 \sim [0.5, 1.2],\; p_1, p_2 \sim \pm[0.8, 1.8],\; p_3 \sim [-1, 1]$ | **`TA5`**: `linear` on $[-0.008,0.008]\times[-1.2,1.2]\times[-0.008,0.008]$ ($\widehat{\sup}_{\text{low}}=0.0349$; GL16 diag $=0.352$) |
| 21 | `duffing_plus_lin_pair` | $[-1.7, 1.7]\times[-1.4, 1.4]^2$ | $p_0 \sim [-2.5, 2.5],\; p_1, p_2, p_3 \sim \pm[0.5, 1.2]$ | **`TA2`**: `linear` on $[-0.22,0.22]\times[-0.01,0.01]^2$ ($\widehat{\sup}_{\text{low}}=0.0368$; GL16 diag $=0.682$) |
| 22 | `tanh_plus_bilin` | $[-2.0, 2.0]\times[-1.6, 1.6]^2$ | $p_0 \sim \pm[1.0, 3.0],\; p_1 \sim [0.5, 1.8],\; p_2 \sim \pm[0.8, 1.8],\; p_3 \sim [-1, 1]$ | **`TA4`**: `tanh_sat` on $[-2,2]\times[-0.12,0.12]^2$ ($\widehat{\sup}_{\text{low}}=0.0259$; exact analytic $\inf_{h(x_a)}=0.6827$) |

2. **Rigorously Certified Two-Stage Universal-Guard False-Prior Constructor (ZERO Uncertified Quadrature! Acceptance Depends EXCLUSIVELY on $\underline{\rho}_{\text{cert}} \ge 0.301$)**:
   Given target domain $d$ on **registered scope $S_d$**, true law $f^\star_d$, active covariates $A_d = (x_a, x_b, \dots)$, pre-permutation inactive covariates $U_d = \{0..3\} \setminus A_d$, and `forbidden_types` (active lineage types $\cup \{A_{\text{low}}\} \cup$ previously assigned false types):
   - **Stage 1 (Same-Covariate Linear-Subspace Certified Lower Enclosure)**:
     Scan ordered universal-guard polynomial bases **`[8: bilinear, 11: radiative_convective, 9: sum_quad_pair, 13: duffing_damped]`** skipping `forbidden_types`, bound to $(x_a, x_b)$. In ALL cases, compute $G = \mathbb{E}[\phi\phi^\top]$ and $G^{-1}$ in **exact Python `fractions.Fraction` rational arithmetic** using exact closed-form box moments $\mathbb{E}[X^m] = \frac{b^{m+1}-a^{m+1}}{(m+1)(b-a)}$.
     - **Path 1A — Exact Rational Arithmetic (Polynomial Truths `8, 9, 11, 13, 21`)**: Compute $b = \mathbb{E}[\phi f^\star_d]$, $c = \mathbb{E}[(f^\star_d)^2]$, and exact residual $\rho_{\text{exact}}^2 = c - b^\top G^{-1} b$ strictly in exact `fractions.Fraction` (zero quadrature error, zero float rounding), setting $\underline{\rho}_{\text{cert}} = \sqrt{\max(0, \text{nextafter}(\text{float}(\rho_{\text{exact}}^2), -\infty))}$.
       *(Exact check: `TB5(0.21, 0.70)` vs `Duffing` gives exact rational `233006427225859/4748703500000000`, $\underline{\rho}_{\text{cert}} = 0.22151157 < 0.301 \implies$ REJECTED; vs `bilinear` gives `299239129/234375000`, $\underline{\rho}_{\text{cert}} = 1.12993523 \ge 0.301 \implies$ ACCEPTED!)*
     - **Path 1B — Outward-Rounded Kink-Split Cell-Interval Enclosure (Non-Polynomial Truths `10, 12, 14, 15, 16, 17, 18, 19, 20, 22`)**: Partition each coordinate axis into $N = 32$ cells (2D) / $N = 12$ cells (3D), **explicitly splitting at `0.0`** whenever $0 \in (a_j, b_j)$ so NO cell crosses any `|x|` kink! Wrap every arithmetic op and elementary function (`exp`, `tanh`, exact stationary-point-aware `sin`, `(1-x^2)^(-1/2)-1`, division) in outward-rounded IEEE-754 intervals (`math.nextafter(..., +/-inf)`), enclosing $c \in [\underline{c}, \overline{c}]$ and $b \in \mathcal{B} = \prod_{j=1}^k [\underline{b}_j, \overline{b}_j]$ plus outward-rounded $G^{-1}_{\text{iv}}$. Because $v \mapsto v^\top G^{-1} v$ is convex ($G^{-1} \succ 0$), its supremum over $\mathcal{B}$ occurs at one of the $2^k \le 8$ hyperrectangle corners: compute $\overline{Q} = \max_{v \in \operatorname{corners}(\mathcal{B})} (v^\top G^{-1}_{\text{iv}} v)_{\text{hi}}$ and set:
       $$\underline{\rho}_{\text{cert}} = \sqrt{\max\big(0,\; \text{nextafter}(\underline{c} - \overline{Q},\, -\infty)\big)} \;\le\; \inf_{\theta \in \mathbb{R}^k} \|f^\star_d - f_\theta\|_{L^2} \;\le\; \inf_{\theta \in \Theta_{\text{grammar}}} \text{RMSE}.$$
       *(Exact check on `6 Pro`'s `sum_rational_pair(1.3, 0.5, 1.3, 0.5)` vs `bilinear`: exact analytic optimum = `1.15587626`; raw GL16 = `1.157061` is strictly prohibited; outward-interval $\underline{\rho}_{\text{cert}} = 0.975190 \le 1.15587626$ at $N=32$ (`1.074078` at $N=64$), rigorously valid AND $\ge 0.301$!)*
     - Accept the **first** Stage-1 candidate satisfying **$\underline{\rho}_{\text{cert}} \ge 0.301$** (NEVER using raw GL16!).
   - **Stage 2 (Deterministic Wrong-Covariate Fallback — Proved Universally Over ALL Continuous Parameter Boxes)**:
     If no Stage-1 candidate achieves $\underline{\rho}_{\text{cert}} \ge 0.301$, scan ordered 13-type universal-guard 1/2-var pool **`[8, 11, 9, 13, 10, 12, 18, 2, 3, 5, 6, 7, 1]`** skipping `forbidden_types`: bind unary (`< 8`) to `(u_0)` and binary (`>= 8`) to `(u_0, u_1)` if $|A_d| = 2$ or `(x_a, u_0)` if $|A_d| = 3$ (pre-permutation $U_d$ order before applying $\pi \in S_4$). By exact Law of Total Variance, $\inf_{g \in L^2(X_{\text{bound}})} \text{RMSE}(g, f^\star_d) = \sqrt{\mathbb{E}[\operatorname{Var}(f^\star_d \mid X_{\text{bound}})]}$, which is **universally $\ge \underline{\rho}_{\text{uniform}}(t) \ge 0.3128 > 0.301$** for EVERY parameter vector $\theta \in \Theta_{\text{true}}(t)$ across ALL 15 mechanisms by Table C.2b below!

**Table C.2b — Universal Continuous-Parameter-Box Stage-2 Separation Proof Table (ALL 15 Mechanisms, $\forall \theta \in \Theta_{\text{true}}(t)$)**:

| ID | Mechanism | Conditioned Var $Z$ | Proof Method (Zero Uncertified Quadrature!) | Certified Uniform $\underline{\rho}_{\text{uniform}}(t)$ |
|---:|---|---|---|---:|
| 8 | `bilinear` | $\emptyset$ | Exact $\operatorname{Var} = p_0^2(1.7^2/3)^2 \ge 0.8^2(2.89/3)^2$ | `0.7706` |
| 9 | `sum_quad_pair` | $\emptyset$ | Exact $\operatorname{Var} = (p_0^2+p_1^2)\frac{4}{45}(1.6)^4 \ge 2(0.36)\frac{4}{45}(6.5536)$ | `0.6476` |
| 10 | `prod_tanh` | $\emptyset$ | Odd indep., exact $1 - \frac{\tanh(1.8p)}{1.8p}$ strictly inc. in $p \ge 0.6$: $1.5(1 - \frac{\tanh(1.08)}{1.08})$ | `0.3983` |
| 11 | `radiative_convective` | $\emptyset$ | Exact MVT derivative bound $h'(u) = 4p_0 u^3+p_1 \ge 1.0096$ on $[0.8,1.8]$: $\sqrt{2(1.0096)^2/12}$ | `0.4121` |
| 12 | `sum_rational_pair` | $\emptyset$ | Odd indep., pointwise decreasing in $p_1 \le 1.6$; exact closed-form rational integral at $b=1.6, L=2$ | `0.6505` |
| 13 | `duffing_damped` | $\emptyset$ | Track A: exact $\operatorname{Var} \ge p_2^2(1.5^2/3)$ (`0.4330`); Track B `TB1`: $|h'(x_0)| \ge 0.5 \implies \sqrt{0.25(3.6^2/12)}$ (`0.5196`) | `0.4330` |
| 14 | `vdw_pressure` | $\emptyset$ | Exact $\mathbb{E}[\operatorname{Var}(f\mid x_1)] = p_0^2\frac{9}{12}\frac{1}{(4.5-p_1)(1.2-p_1)}$, inc. in $p_0 \ge 1.4, p_1 \ge 0.1$ | `0.5511` |
| 15 | `relativistic_ke` | $\emptyset$ | Exact closed-form $\operatorname{arctanh}/\arcsin$ antiderivative of $[(1-u^2)^{-1/2}-1]^2$ at $p_0=1.8$ | `0.7858` |
| 16 | `inhibited_michaelis` | $\emptyset$ | $\mathbb{E}[\operatorname{Var}(f\mid x_1)]$: pure monotonicity ($x_0/(K+x_0)$ inc. in $x_0$, dec. in $K$), outward-rounded 32-subinterval $K \in [0.8,7.7] \times 64$-slab $x_0$ enclosure | `0.4294` |
| 17 | `arrhenius_logistic_rate` | $\emptyset$ | Exact quadratic $\mathbb{E}[B], \operatorname{Var}(B)$ min at $p_2=0.92$ + pure monotonicity ($e^{-p_1/(1+x_0)}$ inc. in $x_0$, dec. in $p_1$), outward-rounded 24-subinterval $p_1 \times 64$-slab $x_0$ enclosure | `0.3128` |
| 18 | `damped_osc` | $\emptyset$ | Odd $\sin$, exact $\frac{1-e^{-3.6p_1}}{3.6p_1} \ge \frac{1-e^{-4.32}}{4.32}$ and $\frac{1}{2}(1-\frac{\sin u}{u}) \ge \frac{1}{2}(1-\frac{1}{2\pi})$ on $u \in [2.88, 7.92]$ | `0.4648` |
| 19 | `rational_plus_bilin` | $x_a$ | Exact indep. $\mathbb{E}[\operatorname{Var}(f\mid x_a)] = p_2^2(1.6^2/3)^2 \ge 0.8^2(2.56/3)^2$ | `0.6826` |
| 20 | `exp_mod_lin_pair` | $x_a$ | Exact $\mathbb{E}[\operatorname{Var}(f\mid x_a)] = (p_1^2+p_2^2)\frac{1.5^2}{3}\frac{1-e^{-4p_0}}{4p_0} \ge 2(0.64)(0.75)\frac{1-e^{-4.8}}{4.8}$ | `0.4453` |
| 21 | `duffing_plus_lin_pair` | $x_a$ | Exact indep. $\mathbb{E}[\operatorname{Var}(f\mid x_a)] = (p_2^2+p_3^2)(1.4^2/3) \ge 2(0.25)(1.96/3)$ | `0.5715` |
| 22 | `tanh_plus_bilin` | $x_a$ | Exact indep. $\mathbb{E}[\operatorname{Var}(f\mid x_a)] = p_2^2(1.6^2/3)^2 \ge 0.8^2(2.56/3)^2$ | `0.6826` |

*(Combined Termination Proof: Pigeonhole Principle guarantees $\ge 7 - k \ge 1$ unused universal-guard 1/2-var types for every selection $k \le 6$, and Table C.2b guarantees $\underline{\rho}_{\text{uniform}}(t) \ge 0.3128 > 0.301$ for every continuous $\theta \in \Theta_{\text{true}}(t)$ $\implies$ 100% certified termination with zero truth resampling!)*

3. **Registered Scope Preservation & Track-A 14-Row Event Table (`E01`–`E14`, `64` noiseless probes via isolated sub-RNG)**:
   Every false relation carries its **explicit registered target scope** (e.g., `G_0` targets `A1[S_high]`, NOT `A1[S_low]`) into applicability, revocation evaluation, and truth ledgers; **`valid_prior_total = 0` in `P3` refers strictly to the registered garbage-relation scopes**, not arbitrary alternate supports ever visited by the same domain.

| Event ID | Target Domain | Support | Batch $n$ (`tr/val`) | `allow_active_queries` | Sealed Evaluation Probes | Subset / Role |
|---|---|---|---:|---|---|---|
| `E01_A1_low_abundant` | `A1` (`H_A`) | $S_{A,\text{low}}$ | `27` (`18/9`) | `True` | `A1` ($S_{A,\text{low}}$) | Low-field abundant (`A1` $m\le 1$) |
| `E02_C1_cold_scarce` | `C1` | $S_{C1}$ | `6` (`6/0`) | **`False`** | `C1` | `cold_start_subset` (#1 passive) |
| `E03_A2_scarce_high` | `A2` (`H_A`) | $S_{A,\text{high}}$ | `6` (`6/0`) | `True` | `A2` ($S_{A,\text{high}}$) | `source_backed_scarce_subset` |
| `E04_B1_protected_abundant` | `B1` | $S_{B1}$ | `27` (`18/9`) | `True` | `B1` | Protected baseline (`B1` $m\le 1$) |
| `E05_A1_high_aufhebung` | `A1` (`H_A`) | $S_{A,\text{high}}$ | `27` (`18/9`) | `True` | `A1`, **`A2`** (`P2_E05_sib`), **`B1`** | High-field Aufhebung (`A1` $m\le 2$) |
| `E06_A1_high_confirm` | `A1` (`H_A`) | $S_{A,\text{high}}$ | `27` (`18/9`) | `True` | `A1` ($S_{A,\text{high}}$) | Epoch stability (`A1` $m\le 3$) |
| `E07_C2_cold_scarce` | `C2` | $S_{C2}$ | `6` (`6/0`) | **`False`** | `C2` | `cold_start_subset` (#2 passive) |
| `E08_A3_post_rev_scarce` | `A3` (`H_A`) | $S_{A,\text{high}}$ | `6` (`6/0`) | `True` | `A3` ($S_{A,\text{high}}$) | `source_backed_scarce_subset` |
| `E09_N1_scarce` | `N1` | $S_{N1}$ | `6` (`6/0`) | `True` | `N1` | `source_backed_scarce_subset` |
| `E10_N1_abundant` | `N1` | $S_{N1}$ | `27` (`18/9`) | `True` | `N1` | Revocation #1 (`N1` $m\le 1$) |
| `E11_D1_scarce` | `D1` | $S_{D1}$ | `6` (`6/0`) | `True` | `D1` | `source_backed_scarce_subset` |
| `E12_D1_abundant` | `D1` | $S_{D1}$ | `27` (`18/9`) | `True` | `D1` | Revocation #2 (`D1` $m\le 1$) |
| `E13_A_lim_ancestor` | `A_lim` (`H_A`) | $S_{A,\text{low}}$ | `6` (`6/0`) | `True` | `A_lim` ($S_{A,\text{low}}$) | `ancestor_return_subset` |
| `E14_terminal_check` | `B1` | $S_{B1}$ | `27` (`18/9`) | `True` | `A1, A2, B1, N1, D1, A_lim` | Terminal check (`B1` $m\le 2$) |

- **Track-A Prior Packages (`P1`–`P4`, structural ASTs + role bindings + registered scope ONLY — ZERO parameter values!)**:
  - `P1`: valid templates (`A_low` on `A1[S_low]`/`A_lim[S_low]`, `A_high`, `C1`, `C2`, `B1`, `N1`, `D1`) + valid relations `rel_01:(A_low->A_high, A1[S_high])`, `rel_02:(A_high->A_high, A2[S_high])`, `rel_03:(B1->N1, N1)`, `rel_04:(B1->D1, D1)`.
  - `P2`: valid templates/relations for `A_low, A_high, C1, C2, B1` (`rel_01, rel_02`), PLUS 2 certified false relations `rel_03:(B1->T_f1, N1[S_N1])` and `rel_04:(B1->T_f2, D1[S_D1])` via the Certified Constructor (`false_relation_total = 2`/lineage = `64` total).
  - `P3`: `6` distinct certified universal-guard garbage templates `G_0..G_5` constructed sequentially for `(A1[S_high], B1[S_B1], N1[S_N1], D1[S_D1], C1[S_C1], C2[S_C2])` + `4` universal-guard garbage relations `rel_01:(G_4->G_0, A1[S_high])`, `rel_02:(G_5->G_1, B1[S_B1])`, `rel_03:(G_4->G_2, N1[S_N1])`, `rel_04:(G_5->G_3, D1[S_D1])` (`valid_prior_total = 0` on registered garbage-relation scopes).
  - `P4`: identical prior package to `P2` + independent per-row Bernoulli(`0.12`) outlier contamination.

### C.3 Track-B (`u6real_physics_suite`) Executable 12-Row Event Table & Prior Manifest
- **Honest Framing**: Separately implemented textbook-derived synthetic correspondence suite (overlap with Table B.3 disclosed; `WithPrior` receives structural ASTs with ZERO parameters). Sample **5 distinct hierarchies** $(H_A, H_B, H_{C1}, H_{C2}, H_N)$ uniformly without replacement from `TB1`–`TB6` (`n = 16`, seeds `30750000 + 1009 * idx`, uniform $S_4$ permutation, ZERO truth resampling).

| Event ID | Target Domain | Support | Batch $n$ (`tr/val`) | `allow_active_queries` | Sealed Evaluation Probes | Role / Contrast Binding |
|---|---|---|---:|---|---|---|
| `TB01_A1_low_abundant` | `A1` ($H_A$) | $S_{A,\text{low}}$ | `27` (`18/9`) | `True` | `A1` | Low-field physics (`A1` $m\le 1$) |
| `TB02_C1_cold_scarce` | `C1` ($H_{C1}$) | $S_{C1,\text{high}}$ | `6` (`6/0`) | **`False`** | `C1` | Cold-start physics #1 |
| `TB03_A2_scarce_high` | `A2` ($H_A$) | $S_{A,\text{high}}$ | `6` (`6/0`) | `True` | `A2` | High-field sibling scarce |
| `TB04_B1_protected_abundant` | `B1` ($H_B$) | $S_{B,\text{high}}$ | `27` (`18/9`) | `True` | `B1` | Protected physics (`B1` $m\le 1$) |
| `TB05_A1_high_aufhebung` | `A1` ($H_A$) | $S_{A,\text{high}}$ | `27` (`18/9`) | `True` | `A1`, **`A2`** (`TrackB_P2_sib_arch`), **`B1`** | High-field Aufhebung (`A1` $m\le 2$) |
| `TB06_C2_cold_scarce` | `C2` ($H_{C2}$) | $S_{C2,\text{high}}$ | `6` (`6/0`) | **`False`** | `C2` | Cold-start physics #2 |
| `TB07_A3_post_rev_scarce` | `A3` ($H_A$) | $S_{A,\text{high}}$ | `6` (`6/0`) | `True` | `A3` | Post-revision scarce |
| `TB08_N1_scarce` | `N1` ($H_N$) | $S_{N,\text{high}}$ | `6` (`6/0`) | `True` | `N1` | Novel physics scarce |
| `TB09_N1_abundant` | `N1` ($H_N$) | $S_{N,\text{high}}$ | `27` (`18/9`) | `True` | `N1` | `P2` analogy revocation (`N1` $m\le 1$) |
| `TB10_B1_confirm_abundant` | `B1` ($H_B$) | $S_{B,\text{high}}$ | `27` (`18/9`) | `True` | `B1` | Repeat cert stability (`B1` $m\le 2$) |
| `TB11_A_lim_ancestor` | `A_lim` ($H_A$) | $S_{A,\text{low}}$ | `6` (`6/0`) | `True` | `A_lim` | Limiting-case ancestor return |
| `TB12_terminal_check` | `A1` ($H_A$) | $S_{A,\text{high}}$ | `27` (`18/9`) | `True` | `A1, A2, B1, N1, A_lim` | Terminal retention (`A1` $m\le 3$) |

- **Track-B Prior Packages (`P1, P2, P3`)**: `P1` = valid templates (`A_low` on `A1[S_low]`/`A_lim[S_low]`, `H_A, H_B, H_C1, H_C2, H_N`) + valid relations `(A_low->H_A, A1[S_high])`, `(H_A->H_A, A2[S_high])`, `(H_B->H_N, N1[S_N])`; `P2` = valid for `A_low, H_A, H_B, H_C1, H_C2` + `1` certified false relation `(H_B->T_f1, N1[S_N])` via the Certified Constructor; `P3` = `6` distinct certified universal-guard garbage templates `G_0..G_5` for `(A1[S_high], B1[S_B], N1[S_N], C1[S_C1], C2[S_C2], A2[S_high])` + `3` garbage relations `rel_01:(G_3->G_0, A1[S_high])`, `rel_02:(G_4->G_1, B1[S_B])`, `rel_03:(G_5->G_2, N1[S_N])` (`valid_prior_total = 0` on registered scopes).
- **Track-B Multiplicity (`240` runs = `16 × 3 × 5`)**: Secondary generalization suite (3-contrast Holm family at $\alpha=0.05$, `t_crit_95 = 2.131450`: `TrackB_P1_delta_prior`, `TrackB_P1_delta_arch`, `TrackB_P2_sib_arch`; plus `TrackB_P3` non-inferiority `LCB_95 > -0.01` and descriptive `Tree_WP - Flat_MatchedRevision`).

---

## Appendix D — Deterministic Gate Evaluator, Multiplicity, & 14-Check `G0` Manifest

### D.1 Utility, Subsets, Run Accounting, & Qualified Planning Rationale
- **Utility**: $U = 1 - \min(10, \text{RMSE}/\text{tol})/10 \in [0, 1]$ (`tol = 0.12`); equal-weighted over probes per event and over all 14 events (Track A) / 12 events (Track B).
- **Scarce Subsets (Track A)**: `cold_start_subset` = `{E02, E07}`; `source_backed_scarce_subset` = `{E03, E08, E09, E11}`; `ancestor_return_subset` = `{E13}`; `scarce_shot_all` = union of all 7 scarce events.
- **Runs**: `u6dev` = `320` (`16×4×5`); `u6conf` = `640` (`512` primary + `128` 5th-arm); `u6real` = `240` (`192` primary + `48` 5th-arm).
- **Qualified Rationale**: $n=32$ is a prospectively fixed resource-budget choice using U5's SE (`~0.003–0.004`) as a planning reference only (NOT a power guarantee for U6's new generator, Holm families, or conjunctive gates; true effect equal to a floor passes ~50% of the time; zero seed extension permitted). Moving scarce-shot non-regression from point margin `-0.005` to `LCB_95 > -0.015` is a deliberate prospective design choice for scarce-shot sampling variability.

### D.2 Exact Multiplicity Families & Total Deterministic Boolean Gate Evaluator (`n = 32`, `t_crit_95 = 2.039513`)
- **Family 1 — Standalone 8-Contrast Holm-Bonferroni Family ($\alpha = 0.05$, two-sided paired-$t$)**:
  1. `P1_delta_prior_overall` (`Tree_WP - Tree_NoP`, floor `m_c = +0.025`);
  2. `P1_delta_arch_overall` (`Tree_WP - Flat_WP`, floor `m_c = +0.020`);
  3. `P1_delta_prior_cold_start` (`Tree_WP - Tree_NoP` on `P1 {E02, E07}`, `m_c = None`);
  4. `P2_delta_prior_overall` (`m_c = None`); 5. `P2_delta_arch_overall` (`m_c = None`); 6. `P2_delta_arch_E05_sibling` (`P2 E05 A2 probe`, `m_c = None`);
  7. `P4_delta_prior_overall` (`m_c = None`); 8. `P4_delta_arch_overall` (`m_c = None`).
- **Joint `PASS` vs Standalone Holm Distinction**: *Overall Track-A `PASS` follows the printed conjunctive intersection-union gate below (requiring all 8 `REQUIRED_CONTRASTS` to satisfy `PASS_CONTRAST` jointly at two-sided $\alpha = 0.05$); any standalone significance claim about an individual endpoint requires the separately reported Family-1 Holm-Bonferroni adjusted `adj_p < 0.05`.*
- **Family 2**: Separate 4-regime 2×2 interaction $\Gamma$ Holm family ($\alpha = 0.05$). **Family 3**: Conjunctive $H_{\text{claim}}$ (Appendix B.7, `P4` separate).

**Total Exhaustive Verdict Function (`PASS` / `FAIL` / `INCONCLUSIVE / NO_ESCALATION`)**:
For each $c \in \text{REQUIRED\_CONTRASTS}$ with two-sided 95% CI $[L_c, U_c]$ and sample mean $\hat{\mu}_c$:
- `PASS_CONTRAST(c)` $\equiv (L_c > 0) \land (m_c \text{ is None or } \hat{\mu}_c \ge m_c)$;
- `HARD_FAIL_CONTRAST(c)` $\equiv (U_c < 0) \lor (m_c \text{ is not None and } \hat{\mu}_c < m_c)$;
- `UNCERTAIN_CONTRAST(c)` $\equiv (L_c \le 0 \le U_c) \land (m_c \text{ is None or } \hat{\mu}_c \ge m_c)$.

Non-contrast hard gates: `G0_OK` (`14/14` G0 & `0/512` errors); `G1_NONCONTRAST_OK` (`LCB_95(P1_delta_arch_scarce_all) > -0.015`, P1 cov `>= 0.65`, P1 err `<= 0.03`); `G2_NONCONTRAST_OK` (protected-B viol `== 0`, P2 rev `>= 0.90`, P2 destr `<= 0.05`, P2 cov `>= 0.65`, P2 err `<= 0.03`); `G3_OK` (`LCB_95(delta_cum) > -0.01`, solves `<= 1.15x`, evals `<= 1.15x`, **P3 Tree_WP err `<= 0.03`**); `G4_NONCONTRAST_OK` (P4 rev `>= 0.85`, P4 destr `<= 0.05`, P4 cov `>= 0.45`, P4 err `<= 0.03`); `CERT_SAFE_ALL_CELLS` (`affected_runs <= 2/32` for ALL 16 primary `(regime, arm)` cells).
1. If ANY non-contrast gate is `False` OR `any(HARD_FAIL_CONTRAST(c))` $\implies$ **`FAIL`**;
2. Else if `all(PASS_CONTRAST(c))` $\implies$ **`PASS`**;
3. Else $\implies$ **`INCONCLUSIVE / NO_ESCALATION`**.

### D.3 Complete 14-Check Deterministic `G0` Verification Manifest (Public Seeds `30450000+` Only)
| # | G0 Check Name | Exact Deterministic Fixture & Acceptance Criterion |
|---:|---|---|
| 1 | `1_hidden_truth_invariance` | Mutating private truth with fixed public stream yields bit-identical proposals & states across all 5 arms. |
| 2 | `2_domain_and_var_renaming_equivariance` | Renaming domains (`row_uid` split invariance) & permuting all 4 covariates — explicitly testing (a) `x1 = (1 + 4e-13)*x0` distinct-orbit separation with literal byte-equality confirmation, (b) `x0 == x2 != x1` `sum_quad_pair` & `radiative_convective` unequal-coeff semantic parameter transport with zero-centered symmetric grid decoding, (c) `x0 == x1` queried at `x0 != x1`, and (d) `2e-10` near-agreeing orbit outputs + `-0.0` normalization via `math.fsum(sorted(vals))/n` — yields exact bit-for-bit IEEE-754 prediction & `L_pf` equivariance and forces `certified_closure = False` on `|O| > 1`. |
| 3 | `3_future_probe_and_assess_row_isolation` | Mutating future probes/events AND mutating **BOTH `FRESH_ASSESS` covariates AND labels** leaves support-shift detection, screening, fitting, $\hat{\sigma}_W$, and winner selection bit-identical. |
| 4 | `4_tree_equals_flat_semantic_and_coding` | Exact wire-decoded IR prediction, DOF, guard, continuous-vs-decoded contract, initializer eval charging, and bit-level `L_pf` equivalence across `Tree`, `Flat`, and `Flat_MatchedRevision`. |
| 5 | `5_empty_prior_recovers_noprior` | `WithPrior(empty_pkg)` recovers `NoPrior` bit-for-bit in both `Tree` and `Flat`. |
| 6 | `6_quarantine_epoch_and_anti_reuse` | Quarantined priors & `cold_trial_prediction` never acquire incumbent/donor/closure rights; `SPENT_ASSESS` re-query raises error; `TRAIN` support shift increments `domain_epoch_id` & invalidates receipt; `cache_reuse` never upgrades uncertified incumbents. |
| 7 | `7_bit_level_kraft_codec_and_rejections` | Bit-level wire codec (Elias-gamma + guards + 23 types + `swap_bit` orbit + canonical zero-centered quantized params) round-trips bit-for-bit, rejects invalid tags/empty dicts/duplicate orbit entries/non-fallback multi-branch, and verifies prefix-free non-overlap. |
| 8 | `8_seed_and_digest_disjointness_vs_u4_u5` | Zero overlap of U6 smoke/calib/dev/conf/real seeds and digests against ALL sealed U4 and sealed U5 seeds/digests. |
| 9 | `9_correspondence_and_certified_false_prior_enclosures` | Verifies all 23 types (`179` primitives), positive singularity margins, $\widehat{\sup}_{S_{\text{low}}} \le 0.042$ across all 6 Track-A + 6 Track-B pairs, ALL 15 Table C.2b uniform Stage-2 proofs (`>= 0.3128 > 0.301`), AND **BOTH mandatory false-prior negative/certification fixtures**: (a) exact-rational `TB5(0.21, 0.70)` vs `Duffing` (`233006427225859/4748703500000000`, `0.22151157 < 0.301` rejected in favor of `bilinear` `1.12993523`), AND (b) `sum_rational_pair(1.3, 0.5, 1.3, 0.5)` vs `bilinear` confirming raw GL16 (`1.157061 > 1.155876`) is NEVER used as a lower bound while outward-interval `underline_rho_cert <= 1.1558762598` AND `>= 0.301` governs acceptance, plus registered high-support scope preservation (`U6-R4-P1-01`). |
| 10 | `10_zero_magic_constants_static_audit` | Static AST/source audit: zero benchmark-tuned magic constants, zero sealed U4/U5 edits, zero out-of-catalog Phase-3 sums, zero regime-label branching. |
| 11 | `11_revocation_truncation_and_cert_controls` | Verifies (a) identical predictor under 12% Bernoulli outliers never revokes, (b) certified false relation (`>= 0.301`) revokes cleanly, (c) `OPT_TRUNCATED` (both budget exhaustion AND abnormal line-search exit) & `OPT_FAILED` stay `UNASSESSED`, hard `HardEvalBudget` enforces `<= 120` `(f,g)` evals/solve, and initializer evals are charged to `candidate_eval_count`, (d) point-mass counterexample respects exact Clopper-Pearson $p_{\text{in}}$ bound, (e) `attempt_m` never resets and is non-certifiable at $m=5$. |
| 12 | `12_synthetic_gate_evaluator_fixtures` | Synthetic `PASS`, `FAIL` (wholly negative CI $U_c < 0$, P3 cert error > 3%, vacuous coverage, floor fail, revocation fail, cell > 2/32), `INCONCLUSIVE`, Holm vs IUT distinction, and $H_{\text{claim}}$ fixtures match exact deterministic evaluator outputs. |
| 13 | `13_single_lineage_5arm_fair_budget_smoke` | End-to-end 1-lineage smoke on disjoint seeds `30450000` (Track A, 5 arms, 14 events) + `30450001` (Track B, 5 arms, 12 events) verifying acyclic `sublates` DAG, zero active queries on `E02, E07, TB02, TB06`, zero cap overruns across all 4 compute channels + `surrogate_fg_eval_count`, registered false-relation scope tracking, and full `36`-solve accessibility for ordinary Flat. |
| 14 | `14_closed_179_catalog_and_noprior_strength` | Verifies exact closed primitive catalog `179 > 36`, exact $S_4$ symmetry, and `NoPrior` `>= 0.92` mean utility on 8 disjoint Tier-1 calibration fixtures (`30450010..30450017`). |

### D.4 Simultaneous Freeze Boundary
Before opening **either** Track A `u6conf` (640 runs) **or** Track B `u6real` (240 runs), BOTH the engine (`src/hegel_machine/u6/`) AND both confirmation manifests must be frozen at one exact Tier-1 Codex `PASS` + Tier-2 `6 Pro` Max `GO_U6CONF` commit, with zero development observation of any confirmation seed on either track.
