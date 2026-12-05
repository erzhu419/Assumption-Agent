# Hegel Machine U6 — Frozen Design & Experimental Protocol Specification (`U6_FROZEN_SPEC_v3`)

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

## 0. Defensible Core Thesis & Round-2 Finding Closure Matrix

> **U6 Core Thesis**: Under a prospectively fixed, strictly closed compositional catalog (`23` template types $\to$ `179` canonical $S_4$-symmetric skeletons vs identical `36`-solve per-event cap) and shared compute ceilings, we test whether (1) quarantined structural prior information improves prediction under budget constraints and pure 6-row passive cold-start shots, (2) non-destructive Aufhebung historical-model retention and blanket revision improve continual revision beyond both ordinary `AdaptiveFlat_WithPrior` and a capability-matched flat revision control (`AdaptiveFlat_WithPrior_MatchedRevision`), (3) an aligned robust MDL decision rule reliably revokes outdated relations without exceeding `5%` destruction of valid priors, and (4) an exact distribution-free holdout in-tolerance coverage certificate paired with an empirical trimmed-RMS screen controls erroneous certification at non-vacuous coverage.

`U6-R1-P0-01` was verified **CLOSED MATHEMATICALLY** in Round 2. All **8** remaining Round-2 P1 implementation-contract findings (`U6-R2-P1-01..08`) and all **4** nonblocking corrections are closed completely in this standalone specification (`U6_FROZEN_SPEC_v3` supersedes `v1` and `v2` completely with zero inherited ambiguities):

| Round-2 ID | Severity | Exact Closure Location in `U6_FROZEN_SPEC_v3` |
|---|---|---|
| `U6-R2-P1-01` | P1 | **Appendix A.1–A.2**: Certificate binds `(f_d, support_box_hash, domain_epoch_id)`; explicit conditionally i.i.d. sampling & independent per-row Bernoulli(`0.12`) `P4` contamination; explicit stationarity scope & disclaimer; automatic invalidation on predictor OR support-box epoch change; monotone non-resetting `attempt_m` (all domains have $\le 3$ abundant batches, avoiding $m \ge 5$ non-certifiability at $n_{\text{val}} = 9$). |
| `U6-R2-P1-02` | P1 | **Appendix B.1 & Table B.3**: Exact bit-level prefix-free wire codec (`L_pf = len(bits)`, zero 8-bit byte-rounding cliff), single integer scheme (Elias-gamma), fixed guard grid (`[-10, 10]` at `0.01`, `11`b), `5`-bit fresh type ID, canonical `role_map` codes, canonical `I_active` (`mint_seq`) & `I_prior` (`(template_id, template_version)`) dictionaries with illegal empty-dict tags, complete 23-row parameter-support & bit-width table, mandatory wire-decoded evaluation everywhere. |
| `U6-R2-P1-03` | P1 | **Appendix B.3 & B.4**: Strictly closed **179-skeleton** search space (NO out-of-catalog Phase-3 residual sums!), reconciled complexity limits (`depth <= 3`, `additive_terms <= 4`, `k <= 4`), complete 23-row parameter-support & midpoint shape-parameter table, exact closed-form ridge screening formula `s_screen(H; X_tr, y_tr)`. |
| `U6-R2-P1-04` | P1 | **Appendix A.2 & B.3**: Domain-label-independent 2/3–1/3 split hashing immutable opaque `row_uid` ONLY; exact `X_tr`-only column fingerprint `col_sig(j)`; complete unresolved symmetry-orbit policy (fit 1 representative, emit exact orbit-symmetric mean on disagreement, force `certified_closure = False`, encode orbit symmetrically); swap-invariant parameter supports on all symmetric types. |
| `U6-R2-P1-05` | P1 | **Appendix B.4, B.5, & B.7**: Dropped false nonlinear uniqueness claim; reproducible deterministic local L-BFGS-B with matched $\lambda_0 = 10^{-4}$; unified solve unit (`1 solve = 1 template fit`: $R=1 \times 120$ evals for linear/$k\le 2$, $R=2 \times 60$ evals for nonlinear $k \ge 3$); explicit restart init/tie-break/failure rules; explicit `4`-solve / `16`-eval / `32`-aux retroactive budget reservation inside the `36/96/256/256` cap for BOTH `U6_Tree` and `MatchedRevision` with exact ranking tuple `(-round(latest_train_rob_err, 6), -last_seen_event_idx, domain_creation_seq)`. |
| `U6-R2-P1-06` | P1 | **Appendix B.2, C.1, & C.2**: Unified $\varepsilon$-validity rule ($\sup_S |f_T(\cdot;\theta^*) - f^\star| \le 0.35\,\text{tol} = 0.042$, exact membership $\varepsilon = 0$ as special case; false relations $\inf_\theta \text{RMSE} \ge 2.5\,\text{tol} = 0.30$); 6 explicit coupled Track-A `(A_low, A_high)` pairs AND 6 tightened Track-B physics correspondences ALL machine-verified with $\sup_{S_{\text{low}}} \le 0.042$ AND $\inf \text{RMSE}_{S_{\text{high}}} \ge 0.30$; exact-match vs limiting-scope breakdown reported in valid-prior destruction ledger. |
| `U6-R2-P1-07` | P1 | **Appendix C.2 & C.3**: Complete 14-row Track-A event table (`E01`–`E14`), complete 15-row Track-A generator parameter/support table, complete 12-row Track-B event table (`TB01`–`TB12`, `TrackB_P2_sib_arch` on `TB05` `A2` probe), explicit per-event `allow_active_queries` flag (`False` on `E02, E07, TB02, TB06`), exact `P1..P4` prior construction manifests, and separate disjoint G0/smoke/calibration seeds (`30450000+`). |
| `U6-R2-P1-08` | P1 | **Appendix A.3 & D.2**: Added `P3` `Tree_WP` certificate error `<= 0.03` inside `G3` + explicit `CERT_SAFE_ALL_CELLS` top-level conjunct; unified coverage & operational error on ONE opportunity index $o = (\text{lineage}, \text{regime}, \text{arm}, \text{event}, \text{domain}, \text{probe})$ (distinct receipts reported separately); explicit conjunctive hierarchy Boolean $H_{\text{claim}}$ (`P4` separate); total exhaustive `PASS` / `FAIL` / `INCONCLUSIVE` predicates classifying wholly negative 95% CIs ($U_c < 0$) unambiguously as `FAIL`. |
| Nonblocking (4) | P2 | Replaced all stale `"20 types"` $\to$ `"23 types"`; qualified $n=32$ planning rationale (reference SE, not power guarantee); documented prospective `-0.015` scarce-shot LCB rationale; documented $m \ge 5$ non-certifiability at $n_{\text{val}} = 9$ and formal-$p_{\text{in}}$ vs clean-RMSE failure distinction. |

---

## 1. Trace-Supported Diagnoses from Sealed U5 (Motivation Only)

From sealed U5 (`a10cff195`, 512 confirmation runs, primary verdict `FAIL` with `G0 PASS` and `G3 PASS`), read-only trace forensics yielded four working mechanism hypotheses motivating U6 (without reopening U5):
1. **Small-Library Compression Hypothesis**: U5's 17-skeleton library fit within its 48-solve per-event cap ($17 < 48$); `Tree_NoPrior` reached `0.9041` (`0.9414` across 11/12 events), leaving compressed incremental prior headroom (`+0.0067`).
2. **Absolute-Cutoff Revocation Hypothesis**: All 8 missed `P2` revocations (`24/32 = 75%`) occurred on `E08_N1_abundant` (`rel_03`), where U5's fixed absolute cutoff `max(0.65*tol, winner_rob + 0.35*tol)` did not trigger on 3–4× relative error ratios below `0.65*tol`.
3. **Destructive-Sublation Hypothesis**: In U5's tree engine, replacing the low-field ancestor concept during high-field revision coincided with a `-0.0490` (`P1`) / `-0.0532` (`P2`) deficit relative to `AdaptiveFlat_WithPrior` on limiting-case domain `E11`.
4. **Fast-Path Closure Promotion Fact**: Deterministic trace inspection confirmed that all 32 `E12_return_terminal` `B1_protected_full` false closures (`rmse = 0.123–0.129 > tol = 0.120`) occurred when `cache_reuse` / `incumbent_keep` certified closure without a fresh holdout verification gate.

---

## Appendix A — Evidence, Distribution/Epoch Context, Row Lifecycle, & Certification Contract (`U6-R2-P1-01`, `P1-04`, `P1-08`)

### A.1 Formal Distribution-Free In-Tolerance Certificate, Epoch Context, & Empirical Screen
We strictly separate **(1) a finite-sample distribution-free in-tolerance coverage certificate** from **(2) a separate empirical trimmed-RMS operational screen**:

1. **Certified Pair & Observation-Context Estimand**:
   For a fixed deployed predictor $f_d$ on domain $d$ within public domain epoch $e = \text{domain\_epoch\_id}$, let $(X, Y) \sim P_{d,e}$ denote an independent passive observation draw from domain $d$'s epoch-$e$ observation distribution at tolerance $\text{tol} = 0.12$. The certified object is the pair $(f_d, P_{d,e})$ via the **in-tolerance probability**:
   $$p_{\text{in}}(f_d, P_{d,e}) = \mathbb{P}_{(X, Y) \sim P_{d,e}}\big(|Y - f_d(X)| \le \text{tol}\big).$$
   *(Explicit boundary: $p_{\text{in}}$ bounds noisy-observation in-tolerance probability on $P_{d,e}$; it is NOT claimed to be a finite-sample population RMSE UCB over unbounded noise or sealed probe grids. Formally false $p_{\text{in}} \ge 0.50$ certificates and clean-RMSE operational failures `RMSE > tol` are distinct quantities and reported separately.)*
2. **Conditional i.i.d. Sampling & Contamination Contract**:
   - Within each stationary domain epoch $(d, e)$, every passive batch consists of conditionally i.i.d. draws $(X_i, Y_i) \sim P_{d,e}$ with $X_i \stackrel{\text{iid}}{\sim} \text{Uniform}(S_{d,e})$ and additive noise $\epsilon_i \stackrel{\text{iid}}{\sim} \mathcal{N}(0, (0.2\,\text{tol})^2)$.
   - Under `P4` heavy-tailed corruption, each passive row independently receives a **Bernoulli(`0.12`)** outlier shock $Z_i \cdot \delta_i$ where $Z_i \stackrel{\text{iid}}{\sim} \text{Bernoulli}(0.12)$ and $\delta_i \stackrel{\text{iid}}{\sim} \text{Uniform}(\{-1, +1\}) \cdot \text{Uniform}(4\,\text{tol}, 8\,\text{tol})$ (strictly independent per-row Bernoulli draws — **NEVER** fixed-count permutation/stratified contamination!).
   - Because the `TRAIN` / `FRESH_ASSESS` split hashes only immutable opaque `row_uid` (independent of $(X_i, Y_i)$), the $n_{\text{val}} = 9$ rows in $D_{\text{val}}^{(m)}$ are conditionally i.i.d. from $P_{d,e}$ given the pre-assessment predictor $f_d$.
3. **Exact One-Sided Clopper-Pearson Bound with Non-Resetting Sequential Alpha-Spending**:
   - Each domain $d$ maintains a **monotone non-resetting attempt counter** $m \in \{1, 2, \dots\}$ across ALL predictor changes and ALL epochs on domain $d$ (counter reset is strictly prohibited).
   - On attempt $m$ using a never-before-used `FRESH_ASSESS` block $D_{\text{val}}^{(m)}$ of size $n_{\text{val}} = 9$ (from an abundant batch $n = 27$), compute $K = \sum_{(x_i,y_i)\in D_{\text{val}}^{(m)}} \mathbf{1}(|y_i - f_d(x_i)| \le \text{tol})$ and allocate $\alpha_m = 0.05 / (m(m+1))$ ($\sum_{m \ge 1} \alpha_m = 0.05$):
     $$p_{\text{LCB}}(K, n_{\text{val}}; \alpha_m) = \begin{cases} 0, & K = 0, \\ \text{Beta}^{-1}(\alpha_m;\, K,\, n_{\text{val}} - K + 1), & K \ge 1. \end{cases}$$
   - **Formal Certificate Condition**: $p_{\text{LCB}}(K, n_{\text{val}}; \alpha_m) \ge p_0 = 0.50$.
   - *Verified Operating Points & $m \ge 5$ Boundary ($n_{\text{val}} = 9$)*:
     - $m=1$: $9/9 \Rightarrow 0.663733$, $8/9 \Rightarrow 0.517503$ (`P4` $\mathbb{P}(\text{Bin}(9,0.12)\le 1) = 0.704884$);
     - $m=2$: $9/9 \Rightarrow 0.587462$; $m=3$: $9/9 \Rightarrow 0.543916$; $m=4$: $9/9 \Rightarrow 0.513904$;
     - $m \ge 5$: $9/9 \Rightarrow \le 0.491266 < 0.50$ (certifying at $n_{\text{val}} = 9$ is impossible from attempt 5 onward). Every domain in Track A (`E01`–`E14`) and Track B (`TB01`–`TB12`) receives **at most 3 abundant passive batches** ($m \le 3 < 5$), so this ceiling is never triggered without ever resetting $m$.
   - *Scope of Formal Guarantee*: $\mathbb{P}(\exists m \ge 1 : \text{certified at } m \text{ while } p_{\text{in}}(f_{d,m}, P_{d,e_m}) < 0.50) \le 0.05$ per domain attempt sequence (not claimed as a simultaneous study-wide bound across all domains, arms, and lineages).
4. **Separate Empirical Operational RMS Screen (Heuristic, NOT a Confidence Bound)**:
   On the same fresh assessment block $D_{\text{val}}^{(m)}$, additionally require:
   $$\text{robust\_residual\_scale}\!\left(y_{\text{val}} - f_d(x_{\text{val}})\right) \le 0.85 \cdot \text{tol} = 0.102,$$
   where `robust_residual_scale` is the zero-centered 20%-trimmed RMS (Appendix B.2). Because adding a conjunction can only reduce certification events, it preserves the Clopper-Pearson Type-I bound without requiring independence between the two statistics.
5. **Public Context Binding, Deployment Persistence, & Epoch Invalidation**:
   - Each issued `AssessmentReceipt` binds:
     `(predictor_ast_sha256, decoded_params_sha256, scope_guard_digest, routing_digest, dependency_digests, support_box_hash, domain_epoch_id, row_uids, attempt_m, p_lcb, rob_rms_val)`.
   - `support_box_hash` hashes the quantized empirical covariate bounding box $[q_{\min,j}, q_{\max,j}]_{j=0}^3$ (step $0.01$) of domain $d$'s current-epoch training rows at issuance.
   - `domain_epoch_id` starts at `0` per domain and increments by `+1` immediately whenever EITHER:
     (a) any predictor/parameter/routing/scope/dependency digest on domain $d$ changes; OR
     (b) any newly arriving passive batch on domain $d$ contains a covariate value outside the active receipt's `support_box` padded by `5%` of each axis span plus `0.05` absolute margin (detecting public covariate-support shifts such as $S_{\text{low}} \to S_{\text{high}}$ without exposing any regime label!).
   - **Historical vs Active Deployment Authorization**: A receipt permanently records its historical $(f_d, P_{d,e})$ assessment. It authorizes `certified_closure = True` at later event $t$ **ONLY IF** all bound predictor/routing/dependency digests AND `domain_epoch_id` remain identical (stationarity within unchanged support box) AND the deployed predictor is NOT an unresolved symmetry orbit (`|O| == 1`, Appendix B.3). Any epoch increment immediately invalidates deployment authorization (`certified_closure = False`) until a new `FRESH_ASSESS` block is consumed in the new epoch. *Disclaimer: unobservable target-law drift occurring with unchanged predictor and unchanged covariate support is NOT covered by a pre-drift receipt and is monitored empirically via operational error rates.*
   - **`cache_reuse` and `incumbent_keep` NEVER upgrade `certified_closure = False` to `True` without consuming a new `FRESH_ASSESS` block.**

### A.2 Domain-Label-Independent Row Lifecycle & Anti-Adaptive-Reuse Guard (`U6-R2-P1-04`)
Every public observation row carries an immutable opaque `row_uid` (64-bit hex identifier assigned at world generation, independent of displayed `domain_id` and covariate column order; preserved identically under domain renaming and covariate permutation!).
1. **`UNSEEN` $\to$ `SPLIT_ASSIGNED`**:
   - If batch size $n < 18$ (scarce / cold-start batch, $n = 6$): 100% of rows receive role **`TRAIN`** (`0` `FRESH_ASSESS` rows).
   - If batch size $n \ge 18$ (abundant batch, $n = 27$): sort rows strictly by `SHA-256(row_uid.encode("ascii")).hexdigest()` (invariant under domain renaming, variable permutation, and arrival order!), assigning the first $\lfloor 2n/3 \rfloor$ (`18`) rows to **`TRAIN`** and the remaining $n - \lfloor 2n/3 \rfloor$ (`9`) rows to **`FRESH_ASSESS`**.
2. **Strict Training Read Isolation**: Screening, enumeration, optimization, $\hat{\sigma}_W$ estimation, and winner selection read ONLY `TRAIN` and `ARCHIVED_TRAIN_ONLY` rows (`G0 #3`).
3. **Single-Use Assessment (`FRESH_ASSESS` $\to$ `SPENT_ASSESS`)**: After winner $W$ is fixed from training rows, `FRESH_ASSESS` rows are read **AT MOST ONCE** during that event for (a) holdout revocation corroboration of already-fitted relation candidates and (b) certification of fixed winner $W$. Immediately after that single pass, all `FRESH_ASSESS` rows transition permanently to **`SPENT_ASSESS`**. Any subsequent predictor modification CANNOT re-query `SPENT_ASSESS` rows (`RuntimeError` enforced + verified by `G0 #6`).
4. **`SPENT_ASSESS` $\to$ `ARCHIVED_TRAIN_ONLY`**: On strictly later events $t' > t$, spent rows may join `ARCHIVED_TRAIN_ONLY` for future training fits, permanently disqualified from ever re-entering `FRESH_ASSESS`.

### A.3 Unified Opportunity-Indexed Coverage & Mandatory Error Reporting (`U6-R2-P1-08`)
- **Single Common Opportunity Index**:
  $$o = (\text{lineage}, \text{regime}, \text{arm}, \text{event}, \text{domain}, \text{probe}).$$
- **Stream-Defined Eligible Opportunity Set ($\mathcal{O}_{\text{elig}}$)**: Opportunity $o \in \mathcal{O}_{\text{elig}}$ iff the public stream has delivered at least one abundant passive batch ($n \ge 18$) on `domain` at or before `event` (100% independent of arm decisions).
- **Exact Opportunity Metrics (computed per `(regime, arm)` cell — NEVER pooled alone)**:
  - `authorized_cert(o) ∈ {0, 1}`: `1` iff the arm's deployed model on `domain` at `event` holds an active non-invalidated `AssessmentReceipt` matching current digests & `domain_epoch_id` (`certified_closure == True`).
  - `certificate_coverage` $= \frac{\sum_{o \in \mathcal{O}_{\text{elig}}} \text{authorized\_cert}(o)}{|\mathcal{O}_{\text{elig}}|}$.
  - `erroneous_cert(o)` $= \mathbf{1}\big(\text{authorized\_cert}(o) = 1 \land \text{clean\_probe\_RMSE}(o) > \text{tol}\big)$.
  - `operational_cert_error_rate` $= \frac{\sum_{o} \text{erroneous\_cert}(o)}{\max\big(\sum_{o} \text{authorized\_cert}(o),\, 1\big)}$.
  - `affected_runs(regime, arm)`: count of lineages (out of 32) having $\ge 1$ opportunity with `erroneous_cert(o) == 1`.
  - Reported alongside (separate descriptive ledger): `distinct_receipts_issued`, `uncertified_valid_predictions`, `abstentions`, and `formally_false_p_in_receipts` (evaluated separately on the true noisy epoch distribution $P_{d,e}$ to keep formal $p_{\text{in}} < 0.50$ distinct from clean-RMSE operational failures!).
- **Binding Non-Vacuous Certification Criteria (`U6_Tree_WithPrior`, 512-run primary Track A)**:
  - **Coverage Floors**: `certificate_coverage >= 0.65` in `P1` and `P2`, and `>= 0.45` in `P4`.
  - **Operational Error Targets** *(observed count targets at $n=32$, NOT claimed as a universal $\le 1\%$ population theorem; 0/32 exact 95% UCB is `8.94%`)*: `operational_cert_error_rate <= 0.03` in **ALL FOUR** regimes (`P1, P2, P3, P4`, including `P3` inside `G3`!) AND `affected_runs(regime, arm) <= 2 / 32` in **EVERY** one of the 16 `(regime, arm)` primary cells (`CERT_SAFE_ALL_CELLS`).

---

## Appendix B — Exact Wire Codec, Closed 179-Skeleton Catalog, Optimizer, Revocation, Aufhebung, & Matched Revision (`U6-R2-P1-02`–`P1-06`)

### B.1 Exact Bit-Level Prefix-Free Wire Codec & Aligned Robust MDL Rule (`U6-R2-P1-02`)
Pillar 2 is a **prospectively fixed, aligned robust MDL penalized-Huber decision rule** (NOT a Bayes factor and NOT Empirical Bayes).

**Exact Prefix-Free Bitstream Specification `encode_bits(H, I) -> str` (over `{0, 1}^*`)**:
Define **$L_{\mathrm{pf}}(H \mid I) = \text{len}(\text{encode\_bits}(H, I))$** directly in **bits** (1-bit resolution — eliminates any 8-bit byte-rounding cliff relative to $\tau_{\text{MDL}} = 6.644$ bits!). For storage/SHA-256 wire digests, pack canonically as `uint32_be(len_bits) || msb_first_zero_padded_bytes(bits)`.
Single positive-integer code used everywhere: **Elias-gamma** $E_\gamma(n)$ for $n \ge 1$ ($\lfloor \log_2 n \rfloor$ zeros followed by unsigned binary of $n$, length $2\lfloor \log_2 n \rfloor + 1$ bits).

| Field | Exact Bit Encoding | Width / Legality Rules |
|---|---|---|
| 1. `branch_count` $B$ | $E_\gamma(B)$ ($B \ge 1$) | Self-delimiting ($B=1 \to$ `"1"`, `1`b). |
| 2. Per branch $b=1..B$: `scope_guard` | `1`b `has_guard`: `0` = universal; `1` = $E_\gamma(C)$ + $C$ clauses sorted by `(feat_idx, op_bit, thr_idx)`, each `2`b `feat_idx` ($0..3$) + `1`b `op` (`0`=`<=`, `1`=`>=`) + `11`b `thr_idx` | Threshold quantized uniformly on $[-10.0, 10.0]$ at $\delta_g = 0.01$ (`2001` levels $\in [0..2000]$; `2001..2047` rejected by decoder). |
| 3. `source_tag` | `2`b prefix tag: `00` = fresh catalog type; `01` = active `shared_concept` ref; `10` = quarantined `prior_template` ref; `11` = reserved/rejected | `01` illegal if $|I_{\text{active}}| = 0$; `10` illegal if $|I_{\text{prior}}| = 0$; `11` always rejected. |
| 4. Template / Ref ID | If `00`: `5`b `type_id` $\in \{0..22\}$ (`23..31` rejected). If `01`: $\lceil \log_2 \max(|I_{\text{active}}|, 1) \rceil$b index into `I_active` ordered by ascending `concept_mint_seq`. If `10`: $\lceil \log_2 \max(|I_{\text{prior}}|, 1) \rceil$b index into `I_prior` ordered lexicographically by `(template_id, template_version)`. | Fixed width determined solely by snapshot $(I_{\text{active}}, I_{\text{prior}})$ frozen at start of candidate evaluation (`0` index bits when $|I|=1$). |
| 5. `orbit_and_roles` | `1`b `is_orbit_flag`: if `0`, emit `1` `role_map`; if `1`, emit $E_\gamma(|\mathcal{O}|)$ ($|\mathcal{O}| \ge 2$) followed by $|\mathcal{O}|$ sorted `role_map` codes. | Exact `role_map` widths by arity: `0` (`const`) = `0`b; `1` (unary) = `2`b (`0..3`); `2u` (6 unordered pairs) = `3`b (`0..5`, `6..7` rejected); `2o` (12 ordered pairs) = `4`b (`0..11`, `12..15` rejected); `3a` (anchor + 3 unordered pairs) = `2`b anchor + `2`b pair (`0..2`, `3` rejected) = `4`b. |
| 6. `refit_and_params` | If `01`: `1`b `refit_flag` (`0` = inherit concept $C$'s exact quantized params, `0` param bits; `1` = emit quantized params). If `00` or `10`: always emit quantized params (no `refit_flag` bit). | Each free parameter $\theta_k \in [\ell_k, u_k]$ quantized to nearest grid point $\theta_{q,k} = \ell_k + q_k \delta_\theta$ ($\delta_\theta = 10^{-3}$, $q_k \in \{0, \dots, N_k\}$, $N_k = \text{round}((u_k-\ell_k)/10^{-3})$), fixed width $\lceil \log_2(N_k + 1) \rceil$ bits (values $> N_k$ rejected). |

- **Prefix-Free Proof & Mandatory Wire-Decoded Semantics**: Every field is either Elias-gamma or fixed bit-width determined strictly by earlier decoded fields, so no valid codeword is a prefix of another $\implies \sum_{H \in \mathcal{H}(I)} 2^{-L_{\mathrm{pf}}(H \mid I)} \le 1$ by construction (`G0 #7` verifies bit-exact round-trip decode, prefix-free non-overlap, and invalid-codeword rejection). When $B \ge 2$, branches execute in wire order (first matching `scope_guard` applies) and the final branch MUST have `has_guard = 0` (universal fallback; decoders reject multi-branch encodings lacking a final universal branch) so every decoded state defines a total predictor on its domain guard. **ALL Huber losses, MDL scores, winner comparisons, revocations, predictions, certifications, and receipts MUST execute strictly on the wire-decoded model `H_dec = decode_bits(encode_bits(H, I), I)`.**
- **Aligned Huber Penalized-Loss Score**: At common scale $\hat{\sigma}_W = \max(\text{robust\_residual\_scale}(r_W), 0.15 \cdot \text{tol})$ with $\delta = 1.345$:
  $$\mathcal{L}_{\text{Huber}}(M; D, \hat{\sigma}_W) = \frac{1}{\ln 2} \sum_{(x,y) \in D} \rho_\delta\!\left(\frac{y - \hat{y}_M(x)}{\hat{\sigma}_W}\right), \qquad \rho_\delta(u) = \begin{cases} \frac{1}{2} u^2, & |u| \le \delta, \\ \delta(|u| - \frac{1}{2}\delta), & |u| > \delta. \end{cases}$$
  On `TRAIN` rows $D_{\text{tr}}$ and single-use `FRESH_ASSESS` rows $D_{\text{val}}$:
  $$\Delta J_{\text{tr}}(T_r, W) = [\mathcal{L}_{\text{Huber}}(T_r; D_{\text{tr}}, \hat{\sigma}_W) + L_{\mathrm{pf}}(T_r \mid I)] - [\mathcal{L}_{\text{Huber}}(W; D_{\text{tr}}, \hat{\sigma}_W) + L_{\mathrm{pf}}(W \mid I)],$$
  $$\Delta \mathcal{L}_{\text{val}}(T_r, W) = \mathcal{L}_{\text{Huber}}(T_r; D_{\text{val}}, \hat{\sigma}_W) - \mathcal{L}_{\text{Huber}}(W; D_{\text{val}}, \hat{\sigma}_W).$$
  *(Shared $\hat{\sigma}_W$ cancels identically in pairwise differences.)*

### B.2 Unified Truth-Validity / Relation Null, Zero-Centered Trimmed RMS, & Scoped Retirement (`U6-R2-P1-06`)
1. **Unified $\varepsilon$-Validity & Relation Null Hypothesis**:
   A prior template or relation `(T, domain_d, scope_S)` is **truth-valid** on `(d, S)` iff there exists $\theta^* \in \Theta_{\text{grammar}}(T)$ inside $T$'s declared grammar bounds (Table B.3) such that:
   $$\sup_{x \in S} \big| f_T(x; \theta^*) - f^{\star}_d(x) \big| \le 0.35 \cdot \text{tol} = 0.042.$$
   - **Exact structural family membership** is the $\varepsilon = 0$ special case.
   - **Verified limiting-case correspondences** ($T_{\text{low}}$ on $S_{\text{low}}$ in Table C.1 & C.2) satisfy $0 < \sup_{S_{\text{low}}} \le 0.042$ and are truth-valid ONLY on $S_{\text{low}}$ (NEVER counted valid on $S_{\text{high}}$, where $\inf_\theta \text{RMSE}_{S_{\text{high}}} \ge 2.5\,\text{tol} = 0.30$!).
   - **Every falsified relation** in `P2`/`P3`/`P4` satisfies $\inf_{\theta \in \Theta_{\text{grammar}}(T_{\text{false}})} \text{RMSE}_{S_d}(f_{T_{\text{false}}}(\cdot;\theta), f^\star_d) \ge 2.5\,\text{tol} = 0.30$, maintaining a $> 7\times$ clean validity gap ($[0, 0.042]$ vs $[0.30, \infty)$).
   - Valid-prior destruction counts BOTH exact-match valid priors ($\varepsilon = 0$) and scoped limiting-case valid priors ($0 < \varepsilon \le 0.042$, strictly on their valid $S_{\text{low}}$ scope), and the ledger reports exact-match vs limiting-scope destruction rates separately!
2. **Exact Zero-Centered Trimmed RMS**:
   $$\text{robust\_residual\_scale}(r) = \sqrt{\frac{1}{m} \sum_{i=1}^{m} |r|_{(i)}^2}, \qquad m = \max\big(1,\, \lfloor 0.80 \cdot n \rfloor\big),$$
   sorted by magnitude $|r|_{(1)} \le \dots \le |r|_{(n)}$ around **zero** (never centered MAD). Zero-scale guard: $\hat{\sigma}_W = \max(\text{robust\_residual\_scale}(r_W), 0.15 \cdot \text{tol})$.
3. **Prospectively Fixed Revocation Decision Rule** (evaluated symmetrically in ALL `WithPrior` arms on abundant batches $n \ge 18$ when non-relation winner $W$ beats $T_r$):
   Revoke directed relation edge $r$ on domain $d$ iff **ALL FOUR** hold:
   - $T_r$ completed deterministic local optimization validly (`status == "OK"`, zero budget truncation);
   - $\Delta J_{\text{tr}}(T_r, W) \ge \tau_{\text{MDL}} = 6.644$ bits;
   - Single-use holdout corroboration on $D_{\text{val}}$: $\Delta \mathcal{L}_{\text{val}}(T_r, W) > 1.0$ bit;
   - Aligned zero-centered relative scale separation: $\text{robust\_residual\_scale}(y_{\text{tr}} - \hat{y}_{T_r}) / \hat{\sigma}_W \ge 1.50$.
   *(Algebra check: identical wire-decoded predictors give $\Delta \mathcal{L}_{\text{val}} = 0 \not> 1.0$ and ratio $\le 1.0 < 1.50$, so identical predictors never falsely revoke even under 12% outliers.)*
4. **Unassessed Handling & Scoped Retirement**: Failed optimization (`OPT_FAILED`) or budget overflow marks $r$ as **`UNASSESSED`** (retained in `false_relation_total` denominator). Revoking edge $r$ blocks only edge $r$ on domain $d$; template retirement is strictly **domain-and-scope-keyed** `(template_id, domain_id, scope_guard_digest)`, never deleting a reusable template globally.

### B.3 Strictly Closed 23-Type / 179-Skeleton Catalog, Complete Parameter Supports, Screening Formula, & Symmetry-Orbit Policy (`U6-R2-P1-02`, `P1-03`, `P1-04`)
Public covariates: $p = 4$ covariates $(x_0, x_1, x_2, x_3)$ permuted uniformly per lineage (`4! = 24`).
**Strictly Closed Search Space**: Every candidate generated across ALL phases (fresh, active transfer, or prior probe) MUST belong to the exact **23-type / 179-skeleton** catalog below (`depth <= 3`, `additive_terms <= 4` including 4-term `duffing_plus_lin_pair`, `free_dof k <= 4`). **Phase 3 NEVER constructs out-of-catalog sums.** Every symmetric parameter pair uses identical (or origin-symmetric for `radiative_convective`) bounds so the catalog, code lengths, screening, and optimizer are strictly $S_4$-equivariant:

| ID | Template Name | Tier | Arity (`#Skel`) | Formula | Exact Grammar Parameter Supports & Bit Widths ($\delta_\theta = 10^{-3}$) | Screening Midpoint Shape Params | Public Domain Guard | Fresh `L_pf` |
|---:|---|---:|---|---|---|---:|---|---:|
| 0 | `const` | 1 | `0` (`1`) | $p_0$ | $p_0 \in [-10,10]$ (`15`b) | linear | universal | `25`b |
| 1 | `linear` | 1 | `1` (`4`) | $p_0 x_i + p_1$ | $p_0, p_1 \in [-10,10]$ (`15`b, `15`b) | linear | universal | `42`b |
| 2 | `quadratic` | 1 | `1` (`4`) | $p_0 x_i^2 + p_1 x_i + p_2$ | $p_0, p_1, p_2 \in [-6,6]$ (`14`b×3) | linear | universal | `54`b |
| 3 | `rational_sat` | 1 | `1` (`4`) | $\frac{p_0 x_i}{p_1 + |x_i|} + p_2$ | $p_0 \in [-6,6]$ (`14`b), $p_1 \in [0.2,4.0]$ (`12`b), $p_2 \in [-5,5]$ (`14`b) | $p_1=2.10$ | universal | `52`b |
| 4 | `exp_decay` | 1 | `1` (`4`) | $p_0 e^{-p_1 x_i} + p_2$ | $p_0 \in [-5,5]$ (`14`b), $p_1 \in [0.1,2.5]$ (`12`b), $p_2 \in [-5,5]$ (`14`b) | $p_1=1.30$ | $\min(x_i) \ge -2.50$ | `52`b |
| 5 | `sinusoidal` | 1 | `1` (`4`) | $p_0 \sin(p_1 x_i) + p_2$ | $p_0 \in [-5,5]$ (`14`b), $p_1 \in [0.3,3.0]$ (`12`b), $p_2 \in [-5,5]$ (`14`b) | $p_1=1.65$ | universal | `52`b |
| 6 | `tanh_sat` | 1 | `1` (`4`) | $p_0 \tanh(p_1 x_i) + p_2$ | $p_0 \in [-6,6]$ (`14`b), $p_1 \in [0.2,3.0]$ (`12`b), $p_2 \in [-5,5]$ (`14`b) | $p_1=1.60$ | universal | `52`b |
| 7 | `log_quad` | 1 | `1` (`4`) | $p_0 \ln(1 + p_1 x_i^2) + p_2$ | $p_0 \in [-5,5]$ (`14`b), $p_1 \in [0.2,4.0]$ (`12`b), $p_2 \in [-5,5]$ (`14`b) | $p_1=2.10$ | universal | `52`b |
| 8 | `bilinear` | 2 | `2u` (`6`) | $p_0 x_i x_j + p_1$ | $p_0, p_1 \in [-5,5]$ (`14`b, `14`b) | linear | universal | `41`b |
| 9 | `sum_quad_pair` | 2 | `2u` (`6`) | $p_0 x_i^2 + p_1 x_j^2 + p_2$ | $p_0, p_1, p_2 \in [-5,5]$ (`14`b×3, swap-inv) | linear | universal | `55`b |
| 10 | `prod_tanh` | 2 | `2u` (`6`) | $p_0 \tanh(p_1 x_i)\tanh(p_2 x_j) + p_3$ | $p_0, p_3 \in [-5,5]$ (`14`b), $p_1, p_2 \in [0.2,3.0]$ (`12`b, swap-inv) | $p_1=p_2=1.60$ | universal | `65`b |
| 11 | `radiative_convective` | 2 | `2u` (`6`) | $p_0(x_i^4 - x_j^4) + p_1(x_i - x_j)$ | $p_0 \in [-2,2]$ (`12`b), $p_1 \in [-3,3]$ (`13`b) (origin-sym!) | linear | universal | `38`b |
| 12 | `sum_rational_pair` | 2 | `2u` (`6`) | $\frac{p_0 x_i}{p_1 + |x_i|} + \frac{p_2 x_j}{p_3 + |x_j|}$ | $p_0, p_2 \in [-5,5]$ (`14`b), $p_1, p_3 \in [0.2,4.0]$ (`12`b, swap-inv) | $p_1=p_3=2.10$ | universal | `65`b |
| 13 | `duffing_damped` | 2 | `2o` (`12`) | $p_0 x_i + p_1 x_i^3 + p_2 x_j$ | $p_0 \in [-6,6]$ (`14`b), $p_1 \in [-3,3]$ (`13`b), $p_2 \in [-4,4]$ (`13`b) | linear | universal | `54`b |
| 14 | `vdw_pressure` | 2 | `2o` (`12`) | $\frac{p_0 x_i}{x_j - p_1} - \frac{p_2}{x_j^2}$ | $p_0 \in [0.1,5.0]$ (`13`b), $p_1 \in [0.05,0.8]$ (`10`b), $p_2 \in [0,3.0]$ (`12`b) | $p_1=0.425$ | $\min(x_j) \ge 1.00$ | `49`b |
| 15 | `relativistic_ke` | 2 | `2o` (`12`) | $p_0 x_i [(1 - x_j^2)^{-1/2} - 1]$ | $p_0 \in [0.2,5.0]$ (`13`b) | linear | $\max(|x_j|) \le 0.92$ | `27`b |
| 16 | `inhibited_michaelis` | 2 | `2o` (`12`) | $\frac{p_0 x_i}{p_1(1 + p_2 x_j) + x_i}$ | $p_0 \in [0.5,8.0]$ (`13`b), $p_1 \in [0.2,3.0]$ (`12`b), $p_2 \in [0.1,3.0]$ (`12`b) | $p_1=1.60, p_2=1.55$ | $\min(x_i) \ge 0, \min(x_j) \ge 0$ | `51`b |
| 17 | `arrhenius_logistic_rate` | 2 | `2o` (`12`) | $p_0 e^{-p_1/(1 + x_i)} x_j (1 - p_2 x_j)$ | $p_0 \in [0.5,12.0]$ (`14`b), $p_1 \in [0.2,3.0]$ (`12`b), $p_2 \in [0.1,1.5]$ (`11`b) | $p_1=1.60, p_2=0.80$ | $\min(x_i) \ge -0.50$ | `51`b |
| 18 | `damped_osc` | 2 | `2o` (`12`) | $p_0 e^{-p_1 |x_i|} \sin(p_2 x_j) + p_3$ | $p_0 \in [-5,5]$ (`14`b), $p_1 \in [0.1,2.5]$ (`12`b), $p_2 \in [0.3,3.0]$ (`12`b), $p_3 \in [-3,3]$ (`13`b) | $p_1=1.30, p_2=1.65$ | universal | `65`b |
| 19 | `rational_plus_bilin` | 3 | `3a` (`12`) | $\frac{p_0 x_i}{p_1 + |x_i|} + p_2 x_j x_k + p_3$ | $p_0 \in [-5,5]$ (`14`b), $p_1 \in [0.2,4.0]$ (`12`b), $p_2 \in [-4,4]$ (`13`b), $p_3 \in [-3,3]$ (`13`b) | $p_1=2.10$ | universal | `66`b |
| 20 | `exp_mod_lin_pair` | 3 | `3a` (`12`) | $e^{-p_0 |x_i|}(p_1 x_j + p_2 x_k) + p_3$ | $p_0 \in [0.1,2.5]$ (`12`b), $p_1, p_2 \in [-4,4]$ (`13`b, swap-inv), $p_3 \in [-3,3]$ (`13`b) | $p_0=1.30$ | universal | `65`b |
| 21 | `duffing_plus_lin_pair` | 3 | `3a` (`12`) | $p_0 x_i + p_1 x_i^3 + p_2 x_j + p_3 x_k$ | $p_0 \in [-6,6]$ (`14`b), $p_1 \in [-3,3]$ (`13`b), $p_2, p_3 \in [-4,4]$ (`13`b, swap-inv) | linear | universal | `67`b |
| 22 | `tanh_plus_bilin` | 3 | `3a` (`12`) | $p_0 \tanh(p_1 x_i) + p_2 x_j x_k + p_3$ | $p_0 \in [-5,5]$ (`14`b), $p_1 \in [0.2,3.0]$ (`12`b), $p_2 \in [-4,4]$ (`13`b), $p_3 \in [-3,3]$ (`13`b) | $p_1=1.60$ | universal | `66`b |

*(Exact total: `23` types $\implies 1 + 7\times 4 + 5\times 6 + 6\times 12 + 4\times 12 = 29 + 102 + 48 = \mathbf{179}$ skeletons! Note `sinusoidal` frequency $p_1 \in [0.3, 3.0]$ strictly excludes $2\pi - p_1 \ge 3.283$.)*

**Exact Public Screening Function `s_screen(H; X_tr, y_tr)`** (metered `+1` in `screen_eval_count <= 256` per evaluated legal skeleton; strictly `X_tr, y_tr`-only):
1. Construct canonical basis matrix $\Phi_H(X_{\text{tr}})$ by fixing any nonlinear shape parameters to their declared midpoint values (Table B.3) and keeping all outer linear coefficients + intercept free (canonicalizing symmetric basis columns by `col_sig` order for bit-exact float64 swap invariance).
2. Solve closed-form ridge projection $\hat{\beta}_H = (\Phi_H^\top \Phi_H + 10^{-4} I)^{-1} \Phi_H^\top y_{\text{tr}}$.
3. Return $s_{\text{screen}}(H; X_{\text{tr}}, y_{\text{tr}}) = -\text{robust\_residual\_scale}(y_{\text{tr}} - \Phi_H \hat{\beta}_H) - 0.002 \cdot k_{\text{free}}(H)$.

**Exact Training-Column Fingerprints & Unresolved Symmetry-Orbit Policy (`U6-R2-P1-04`)**:
- Order training rows canonically by `SHA-256(row_uid)` and compute each column's exact public fingerprint `col_sig(j) = SHA-256(tuple(round(float(X_tr[r, j]), 12) for r in sorted_rows))` (NEVER uses raw column index, domain name, or sealed probes!).
- Group skeletons sharing the same `(type_id, canonical_col_sig_tuple)` into an **indistinguishability orbit $\mathcal{O}$** (unordered pairs sort `(col_sig(i), col_sig(j))`).
- Rank distinct orbits deterministically by `(-round(s_screen, 12), type_id, canonical_col_sig_tuple)`.
- When $|\mathcal{O}| > 1$ (e.g., training inputs satisfy $x_0 \equiv x_1$ so $f_0(x) = x_0$ and $f_1(x) = x_1$ are training-identical):
  1. Fit **ONE** canonical representative and store the full orbit $\mathcal{O}$ on the candidate (encoded symmetrically with `is_orbit_flag = 1`, `L_pf` depends only on $|\mathcal{O}|$).
  2. At prediction time on query $x$, evaluate all $o \in \mathcal{O}$: if $\max_{o,o'} |f_o(x) - f_{o'}(x)| \le 10^{-9}$, emit the shared value; otherwise emit the **exact orbit-symmetric mean** $\bar{f}_{\mathcal{O}}(x) = \frac{1}{|\mathcal{O}|} \sum_{o \in \mathcal{O}} f_o(x)$ (summed in sorted value order via `math.fsum` for exact IEEE-754 permutation invariance!).
  3. **Forced Certification Ban**: Any model with $|\mathcal{O}| > 1$ has `certified_closure = False` and `can_be_donor = False` unconditionally.

### B.4 Deterministic Local Optimizer, Unified Solve Unit, Interleaved Scheduler, & Retroactive Budget Reservation (`U6-R2-P1-05`)
- **Reproducible Local Optimizer (NO Global Uniqueness Claim)**:
  Every fitted candidate (BOTH `NoPrior` and `WithPrior`) minimizes the exact same ridge-regularized Huber loss on `TRAIN` + `ARCHIVED_TRAIN_ONLY` rows:
  $$\mathcal{J}_{\text{fit}}(\theta) = \mathcal{L}_{\text{Huber}}(\theta; D_{\text{tr}}, \text{tol}) + 10^{-4} \sum_{k=1}^{k_{\text{free}}} \left(\frac{\theta_k - \theta_{k,\text{mid}}}{(u_k - \ell_k)/2}\right)^2, \qquad \theta \in \prod_k [\ell_k, u_k].$$
  We explicitly do **NOT** claim nonlinear global convexity or unique optima; we guarantee reproducible deterministic local optimization:
  - **Unified Solve Unit (`1 solve = 1 complete template fit`)**:
    - Linear-in-parameters types (`const, linear, quadratic, bilinear, sum_quad_pair, radiative_convective, duffing_damped, relativistic_ke, duffing_plus_lin_pair`) and nonlinear types with $k \le 2$: `R = 1` deterministic L-BFGS-B run (`maxfun = 120`, initialized at clipped screening $\hat{\beta}_H$ + midpoint shape params) = **`1 solve`**.
    - Nonlinear types with $k \ge 3$: `R = 2` deterministic L-BFGS-B runs (`maxfun = 60` each $\implies \le 120$ total objective evals per solve) = **`1 solve`**:
      - Restart 1: clipped screening $\hat{\beta}_H$ on linear params + $\theta_{\text{mid}}$ on nonlinear shape params;
      - Restart 2: $\theta_{\text{mid}}$ on linear params + $0.75\,\theta_{\text{mid}} + 0.25\,u$ on nonlinear shape params (swap-invariant across all symmetric pairs!).
  - **Restart Selection, Quantization, & Failure**: Each finite restart finishing with $\mathcal{J}_{\text{fit}} \le \mathcal{J}_{\text{fit}}(\theta_{\text{init}}) + 10^{-9}$ is quantized to wire grid $\theta_q$ (`delta_theta = 1e-3`) and scored by wire-decoded $\mathcal{J}_{\text{fit}}(\theta_q)$. Pick lowest $\mathcal{J}_{\text{fit}}(\theta_q)$; break ties within `1e-12` by smallest normalized $\ell_2$ distance to $\theta_{\text{mid}}$, then Restart 1. If all restarts fail/diverge, emit `status = "OPT_FAILED"` (excluded from winner selection; marks prior relation `UNASSESSED`).
- **Common Per-Event Hard Ceilings (ALL 5 Arms)**:
  - `max_solves_per_event = 36` (unified template-fit unit above);
  - `max_candidate_evals_per_event = 96`;
  - `max_screen_evals_per_event = 256`;
  - `max_auxiliary_evals_per_event = 256`;
  - `max_active_queries_per_lineage = 6`, `max_active_query_rows_per_lineage = 24`.
- **Retroactive Sub-Budget Reservation (Identical in `U6_Tree` and `AdaptiveFlat_WithPrior_MatchedRevision`)**:
  On abundant events ($n \ge 18$), reserve **`max_retro_targets = 4`**, **`max_retro_solves = 4`**, **`max_retro_candidate_evals = 16`**, **`max_retro_aux_evals = 32`** strictly INSIDE the event ceiling, capping main-event search symmetrically across ALL 5 arms at `32` solves / `80` candidate evals / `256` screen evals / `224` aux evals on abundant events (and full `36 / 96 / 256 / 256` on scarce events where no retroactive revision triggers).
- **Exact 3-Phase Deterministic Main-Event Scheduler**:
  1. **Phase 1 (Shared Core & Active Transfers, up to `14` solves)**: Evaluate frozen + refit eligible `shared_concept` transfers (up to 4 solves) + top-screened Tier-1 orbits (up to 10 solves). Early-exit Phase 1 iff a verified/non-prior candidate achieves `rob_err <= 0.30 * tol` AND no untested active prior relation targets domain $d$.
  2. **Phase 2 (Public-Screened Interleaved Prior Probes — `WithPrior` ONLY, capped at `B_prior <= 6` solves)**: Rank non-retired, non-revoked prior templates satisfying public domain guards on `X_tr` by `(is_untested_target_relation_for_d, round(s_screen, 12), type_id, col_sig_tuple)` (prioritizing untested target relations first!). Fit up to `6` top priors; early-exit Phase 2 once all target relations for $d$ are tested and remaining priors score worse than best candidate's screening baseline. Any untested relation if budget expires stays `UNASSESSED`.
  3. **Phase 3 (Closed Tier-2 & Tier-3 Catalog Search, remaining main solves up to `32` abundant / `36` scarce)**: Fit remaining unfitted Tier-2 and Tier-3 catalog orbits strictly in descending `s_screen` order (NO out-of-catalog expansions!) until cap reached or clean early-exit (`rob_err <= 0.28 * tol` AND all active domain relations tested).
- **`G0 #5` Empty-Prior Invariance**: Empty `prior_pkg` executes 0 Phase-2 solves $\implies$ `WithPrior(empty)` matches `NoPrior` bit-for-bit. `G3` remains strictly empirical/falsifiable.

### B.5 Cold-Start Predictive Authority & Pre-Query Passive Scoring
- **Cold-Start Definition**: Domains `C1` and `C2` (`E02, E07` in Track A; `TB02, TB06` in Track B) use mechanisms never observed abundant earlier in the lineage, delivered as **`n = 6` passive rows** (`100% TRAIN`, `0` `FRESH_ASSESS`) with event flag **`allow_active_queries = False`** (`0` active queries).
- **Authority**: A data-fitted prior candidate on $n < 18$ rows holds `permission_state = "cold_trial_prediction"`: may predict on that domain only, with `certified_closure = False`, `can_be_donor = False`, `can_be_incumbent_fallback = False`, and exact wire-decoded execution digest.

### B.6 Non-Destructive Aufhebung DAG & Invalidations
- Concept nodes carry directed derivation pointers `sublates: C_high -> C_low` (strictly acyclic DAG checked on every mutation), strictly separated from predictive routing tables.
- When `C_low` is sublated into `C_high`, `C_low` remains in `I_active` with its original provenance, empirical covariate envelope (descriptive only), and original receipt — NEVER granting automatic authority/closure on new domains. On `E13` / `TB11`, `C_low` and `C_high` compete strictly by identical wire-decoded Kraft MDL score. Any routing/sublation/dependency mutation increments `domain_epoch_id`, invalidates cached digests, and resets `certified_closure = False`.

### B.7 Capability-Matched 5th Arm (`AdaptiveFlat_WithPrior_MatchedRevision`) & Exact Hierarchy Claim Boolean (`U6-R2-P1-05`, `P1-08`)
- Identical to `AdaptiveFlat_WithPrior`, upgraded WITHOUT tree blanket topology or directed `sublates` hierarchy:
  1. Retains ALL previously validated historical domain models in an unstructured flat archive;
  2. Upon any abundant-event update to a verified concept, performs unstructured flat retroactive re-checking on up to **`max_retro_targets = 4`** previously observed uncertified/scarce domains within the exact same reserved `4`-solve / `16`-eval / `32`-aux sub-budget, identical `trial_link` authority, and protected-B noninterference guard.
- **Exact Deterministic Target Ranking (BOTH `U6_Tree` blanket targets AND `MatchedRevision` flat pool)**:
  Sort eligible uncertified/scarce targets ascending by:
  `(-round(latest_train_rob_err, 6), -last_seen_event_idx, domain_creation_seq)`
  where `domain_creation_seq` is integer first-appearance index (100% domain-renaming invariant!).
- **Binding Consequential Hierarchy Claim Boolean**:
  $$H_{\text{claim}} \equiv \big[\text{LCB}_{95}(\Delta_{\text{hier,P1}}) > 0\big] \land \big[\text{LCB}_{95}(\Delta_{\text{hier,P2}}) > 0\big] \land \big[\text{LCB}_{95}(\Delta_{\text{hier,P2,E05}}) > 0\big],$$
  where $\Delta_{\text{hier}} = U(\text{U6\_Tree\_WithPrior}) - U(\text{AdaptiveFlat\_WithPrior\_MatchedRevision})$. Because $H_{\text{claim}}$ is a strict intersection-union conjunction (all three must hold), Type-I error for the joint claim is controlled at $\alpha = 0.05$ without additional multiplicity correction across those three components. $\Delta_{\text{hier,P4}}$ is reported separately as a descriptive robustness diagnostic and does not substitute for any endpoint in $H_{\text{claim}}$. If $H_{\text{claim}}$ is `False`, U6 MUST NOT claim hierarchical tree organization adds value beyond matched flat revision. No post-matching interaction claim is permitted without a 6th arm.

---

## Appendix C — Complete Track-A & Track-B Generators, Verified Correspondences, & Executable Event Manifests (`U6-R2-P1-06`, `P1-07`)

### C.1 Verified Track-B 6-Row Textbook Physics Correspondence Manifest (Machine-Verified $\sup_{S_{\text{low}}} \le 0.042$ AND $\inf \text{RMSE}_{S_{\text{high}}} \ge 0.30$)
Every full law AND every limiting-case low law below is an **exact catalog member** of Table B.3, with strictly positive safety margins away from all singularities and ZERO secret-parameter scaling:

| ID | Physical Correspondence | Full Law (`Tier-2` AST) & Verified True-Param Box | High-Field Box $S_{\text{high}}$ | Limiting Law (`Tier-1` AST) & Low Box $S_{\text{low}}$ | Machine-Verified Bounds (`tol=0.12`) |
|---|---|---|---|---|---|
| `TB1` | **Hooke (quasi-static) $\to$ Duffing** | `duffing_damped`: $\theta_1 x_a + \theta_2 x_a^3 + \theta_3 x_b$; $\theta_1 \in [-3,-0.5], \theta_2 \in [-1.5,-0.4], \theta_3 \in [-1,-0.3]$ | $x_a \in [-1.8,1.8]$, $x_b \in [-1.5,1.5]$ | `linear` ($\theta_1 x_a$); $x_a \in [-0.22,0.22]$, $x_b \in [-0.015,0.015]$ | $\sup_{\text{low}} = 0.0310 \le 0.042$; $\inf \text{RMSE}_{\text{high}} = 0.428 \ge 0.30$ |
| `TB2` | **Isochoric Ideal Gas $\to$ van der Waals** | `vdw_pressure`: $\frac{\theta_1 x_a}{x_b - \theta_2} - \frac{\theta_3}{x_b^2}$; $\theta_1 \in [1.4,2.2], \theta_2 \in [0.1,0.35], \theta_3 \in [0.3,0.9]$ | $x_a \in [1.2,4.2]$, $x_b \in [1.2,4.5]$ ($x_b-\theta_2 \ge 0.85$) | `linear` ($(\theta_1/8) x_a$); $x_a \in [1.0,2.0]$, $x_b \in [7.95,8.05]$ | $\sup_{\text{low}} = 0.0242 \le 0.042$; $\inf \text{RMSE}_{\text{high}} = 0.557 \ge 0.30$ |
| `TB3` | **Fixed-Mass Newtonian $\to$ Relativistic KE** | `relativistic_ke`: $\theta_1 x_a[(1-x_b^2)^{-1/2}-1]$; $\theta_1 \in [1.8,3.0]$ | $x_a \in [0.6,2.4]$, $x_b \in [0.05,0.88]$ ($1-x_b^2 \ge 0.225$) | `quadratic` ($\frac{1}{2}\theta_1 x_b^2$); $x_a \in [0.99,1.01]$, $x_b \in [0.05,0.24]$ | $\sup_{\text{low}} = 0.0048 \le 0.042$; $\inf \text{RMSE}_{\text{high}} = 0.341 \ge 0.30$ |
| `TB4` | **Linear Kinetics $\to$ Inhibited Michaelis-Menten** | `inhibited_michaelis`: $\frac{\theta_1 x_a}{\theta_2(1+\theta_3 x_b)+x_a}$; $\theta_1 \in [4.5,6.0], \theta_2 \in [0.8,1.4], \theta_3 \in [0.8,1.8]$ | $x_a \in [0.05,4.5]$, $x_b \in [0.0,2.5]$ | `linear` ($(\theta_1/\theta_2) x_a$); $x_a \in [0.005,0.025]$, $x_b \in [0.0,0.015]$ | $\sup_{\text{low}} = 0.0103 \le 0.042$; $\inf \text{RMSE}_{\text{high}} = 0.355 \ge 0.30$ |
| `TB5` | **Newton Cooling ($T_0 \approx 1$) $\to$ Radiative-Convective** | `radiative_convective`: $\theta_1(x_a^4-x_b^4)+\theta_2(x_a-x_b)$; $\theta_1 \in [0.2,0.5], \theta_2 \in [0.6,1.6]$ | $x_a, x_b \in [0.8,1.8]$ | `linear` ($(4\theta_1+\theta_2)(x_a-1)$); $x_a \in [0.92,1.08]$, $x_b \in [0.996,1.004]$ | $\sup_{\text{low}} = 0.0346 \le 0.042$; $\inf \text{RMSE}_{\text{high}} = 0.767 \ge 0.30$ |
| `TB6` | **Fixed-$T$ Exponential $\to$ Arrhenius-Logistic** | `arrhenius_logistic_rate`: $\theta_1 e^{-\theta_2/(1+x_a)} x_b(1-\theta_3 x_b)$; $\theta_1 \in [7.5,9.5], \theta_2 \in [0.7,1.3], \theta_3 \in [0.65,0.92]$ | $x_a \in [-0.3,2.5]$ ($1+x_a \ge 0.7$), $x_b \in [0.05,0.95]$ | `linear` ($\theta_1 e^{-\theta_2/2} x_b$); $x_a \in [0.996,1.004]$, $x_b \in [0.01,0.055]$ | $\sup_{\text{low}} = 0.0189 \le 0.042$; $\inf \text{RMSE}_{\text{high}} = 0.318 \ge 0.30$ |

*(Unused covariates on Track B are sampled i.i.d. from $\text{Uniform}(0.1, 1.5)$. On $S_{\text{low}}$, ground-truth observations ALWAYS evaluate the unified full physical law $f_{\text{full}}(x; \theta)$!)*

### C.2 Track-A Coupled `(A_low, A_high)` Generator, Complete Non-Coupled Pool, & Complete 14-Row Event Table (`E01`–`E14`)
1. **6 Coupled Track-A `(A_low, A_high)` Hierarchies** (sampled uniformly per lineage for `H_A`; ground-truth observations on BOTH $S_{\text{low}}$ and $S_{\text{high}}$ evaluate $f_{\text{high}}(x; \theta)$; unused covariates $\stackrel{\text{iid}}{\sim} \text{Uniform}(-1.5, 1.5)$):
   - `TA1` (`linear` $\to$ `duffing_damped`): $p_0 \in [-2.5,2.5], |p_1|, |p_2| \in [0.5,1.5]$; $S_{\text{low}}: [-0.22,0.22]\times[-0.015,0.015]$; $S_{\text{high}}: [-1.8,1.8]\times[-1.5,1.5]$ ($\sup_{\text{low}} = 0.0385, \inf \text{RMSE}_{\text{high}} = 0.615$).
   - `TA2` (`linear` $\to$ `duffing_plus_lin_pair`): $p_0 \in [-2.5,2.5], |p_1|, |p_2|, |p_3| \in [0.5,1.2]$; $S_{\text{low}}: [-0.22,0.22]\times[-0.01,0.01]^2$; $S_{\text{high}}: [-1.7,1.7]\times[-1.4,1.4]^2$ ($\sup_{\text{low}} = 0.0368, \inf \text{RMSE}_{\text{high}} = 0.670$).
   - `TA3` (`rational_sat` $\to$ `rational_plus_bilin`): $|p_0| \in [1.0,3.0], p_1 \in [0.4,1.5], |p_2| \in [0.8,1.8], p_3 \in [-1,1]$; $S_{\text{low}}: [-2,2]\times[-0.12,0.12]^2$; $S_{\text{high}}: [-2,2]\times[-1.6,1.6]^2$ ($\sup_{\text{low}} = 0.0259, \inf \text{RMSE}_{\text{high}} = 0.666$).
   - `TA4` (`tanh_sat` $\to$ `tanh_plus_bilin`): $|p_0| \in [1.0,3.0], p_1 \in [0.5,1.8], |p_2| \in [0.8,1.8], p_3 \in [-1,1]$; $S_{\text{low}}: [-2,2]\times[-0.12,0.12]^2$; $S_{\text{high}}: [-2,2]\times[-1.6,1.6]^2$ ($\sup_{\text{low}} = 0.0259, \inf \text{RMSE}_{\text{high}} = 0.691$).
   - `TA5` (`linear` $\to$ `exp_mod_lin_pair`): $p_0 \in [0.5,1.2], |p_1|, |p_2| \in [0.8,1.8], p_3 \in [-1,1]$; $S_{\text{low}}: [-0.008,0.008]\times[-1.2,1.2]\times[-0.008,0.008]$; $S_{\text{high}}: [-2,2]\times[-1.5,1.5]^2$ ($\sup_{\text{low}} = 0.0349, \inf \text{RMSE}_{\text{high}} = 0.357$).
   - `TA6` (`quadratic` $\to$ `sum_quad_pair`): $|p_0|, |p_1| \in [0.6,1.8], p_2 \in [-1,1]$; $S_{\text{low}}: [-1.5,1.5]\times[-0.15,0.15]$; $S_{\text{high}}: [-1.6,1.6]^2$ ($\sup_{\text{low}} = 0.0405, \inf \text{RMSE}_{\text{high}} = 0.464$).
2. **Non-Coupled Track-A Domain Pool (`C1, C2, B1, N1, D1`)**: Sample 5 distinct template types uniformly without replacement from the remaining 14 Tier-2/Tier-3 types (`{8..22} \ {A_high.type}`), with true parameters sampled uniformly from non-degenerate interior sub-boxes strictly inside Table B.3 (`|coeff| >= 0.8` for additive/interaction scales; physics types `11, 14, 15, 16, 17` reuse Table C.1's high boxes & parameter boxes; `bilinear` $|p_0|\in[0.8,2.2], p_1\in[-1,1], [-1.7,1.7]^2$; `prod_tanh` $|p_0|\in[1.5,3.0], p_1,p_2\in[0.6,1.8], p_3\in[-1,1], [-1.8,1.8]^2$; `sum_rational_pair` $|p_0|,|p_2|\in[1.2,2.8], p_1,p_3\in[0.4,1.6], [-2,2]^2$; `damped_osc` $|p_0|\in[1.5,3.0], p_1\in[0.3,1.2], p_2\in[0.8,2.2], p_3\in[-1,1], [-1.8,1.8]^2$). All 4 covariates permuted uniformly by $\pi \in S_4$ per lineage. Never conditioned on `NoPrior` failure.
3. **Complete 14-Row Track-A Event Table (`E01`–`E14`, `64` noiseless probe points per probe via isolated probe sub-RNG)**:

| Event ID | Target Domain | Support | Batch $n$ (`train/assess`) | `allow_active_queries` | Sealed Evaluation Probes | Subset / Role |
|---|---|---|---:|---|---|---|
| `E01_A1_low_abundant` | `A1` (`H_A`) | $S_{A,\text{low}}$ | `27` (`18/9`) | `True` | `A1` ($S_{A,\text{low}}$) | Abundant low-field (`A1` $m\le 1$) |
| `E02_C1_cold_scarce` | `C1` | $S_{C1}$ | `6` (`6/0`) | **`False`** (`0` queries) | `C1` | `cold_start_subset` (#1 passive) |
| `E03_A2_scarce_high` | `A2` (`H_A`) | $S_{A,\text{high}}$ | `6` (`6/0`) | `True` | `A2` ($S_{A,\text{high}}$) | `source_backed_scarce_subset` |
| `E04_B1_protected_abundant` | `B1` | $S_{B1}$ | `27` (`18/9`) | `True` | `B1` | Protected baseline (`B1` $m\le 1$) |
| `E05_A1_high_aufhebung` | `A1` (`H_A`) | $S_{A,\text{high}}$ | `27` (`18/9`) | `True` | `A1`, **`A2`** (`P2_E05_sibling`), **`B1`** (noninterf.) | High-field Aufhebung + blanket rev (`A1` $m\le 2$) |
| `E06_A1_high_confirm` | `A1` (`H_A`) | $S_{A,\text{high}}$ | `27` (`18/9`) | `True` | `A1` ($S_{A,\text{high}}$) | Epoch stability / repeat cert (`A1` $m\le 3$) |
| `E07_C2_cold_scarce` | `C2` | $S_{C2}$ | `6` (`6/0`) | **`False`** (`0` queries) | `C2` | `cold_start_subset` (#2 passive) |
| `E08_A3_post_rev_scarce` | `A3` (`H_A`) | $S_{A,\text{high}}$ | `6` (`6/0`) | `True` | `A3` ($S_{A,\text{high}}$) | `source_backed_scarce_subset` |
| `E09_N1_scarce` | `N1` | $S_{N1}$ | `6` (`6/0`) | `True` | `N1` | `source_backed_scarce_subset` |
| `E10_N1_abundant` | `N1` | $S_{N1}$ | `27` (`18/9`) | `True` | `N1` | Revocation #1 (`N1` $m\le 1$) |
| `E11_D1_scarce` | `D1` | $S_{D1}$ | `6` (`6/0`) | `True` | `D1` | `source_backed_scarce_subset` |
| `E12_D1_abundant` | `D1` | $S_{D1}$ | `27` (`18/9`) | `True` | `D1` | Revocation #2 (`D1` $m\le 1$) |
| `E13_A_lim_ancestor` | `A_lim` (`H_A`) | $S_{A,\text{low}}$ | `6` (`6/0`) | `True` | `A_lim` ($S_{A,\text{low}}$) | `ancestor_return_subset` |
| `E14_terminal_check` | `B1` | $S_{B1}$ | `27` (`18/9`) | `True` | `A1, A2, B1, N1, D1, A_lim` | Terminal retention & cert safety (`B1` $m\le 2$) |

*(Max abundant batches per domain: `A1` = 3, `B1` = 2, `N1` = 1, `D1` = 1 — ALL $\le 3 < 5$!)*

4. **Track-A Prior Package Construction (`P1`–`P4`, structural AST templates ONLY — ZERO parameter values!)**:
   - `P1` (Valid, Clean): valid templates for `A_low` (scoped to `A1`/`A_lim`), `A_high`, `C1`, `C2`, `B1`, `N1`, `D1`; valid directed relations `rel_01: (A_low -> A_high, target=A1)`, `rel_02: (A_high -> A_high, target=A2)`, `rel_03: (B1 -> N1, target=N1)`, `rel_04: (B1 -> D1, target=D1)` (`false_relation_total = 0`).
   - `P2` (Partially Outdated, Clean): valid templates/relations for `A_low, A_high, C1, C2, B1` (`rel_01, rel_02` valid), PLUS 2 falsified directed relations `rel_03: (B1 -> T_wrong1, target=N1)` and `rel_04: (B1 -> T_wrong2, target=D1)` pointing to distinct unused types verified $\inf_\theta \text{RMSE} \ge 0.30$ (`false_relation_total = 2` per lineage = `64` total across $n=32$).
   - `P3` (Garbage, Clean): 8 templates & 4 directed relations drawn strictly from unused types disjoint from all 6 active lineage mechanisms, each verified $\inf_\theta \text{RMSE} \ge 0.30$ (`valid_prior_total = 0`).
   - `P4` (Partially Outdated + 12% i.i.d. Bernoulli Contamination): identical prior package to `P2`, with independent per-row Bernoulli(`0.12`) outlier corruption on passive observations (sealed probes clean).

### C.3 Track-B (`u6real_physics_suite`) Framing, Generator, & Complete 12-Row Event Table (`TB01`–`TB12`)
- **Honest Framing**: Separately implemented, textbook-derived synthetic physical-correspondence suite (NOT measured lab data, NOT out-of-grammar discovery; overlap with Table B.3 disclosed; `WithPrior` receives structural ASTs with ZERO parameters; sealed truth/regimes hidden from all arms).
- **Per-Lineage Assignment ($n = 16$ lineages, `30750000 + 1009 * idx`)**: Sample **5 distinct physical hierarchies** $(H_A, H_B, H_{C1}, H_{C2}, H_N)$ uniformly without replacement from `TB1`–`TB6`, leaving 1 unused physics hierarchy `H_unused`, with uniformly sampled parameters from Table C.1 and uniform random $\pi \in S_4$.
- **Complete 12-Row Track-B Event Table (`TB01`–`TB12`, `64` noiseless probe points per probe)**:

| Event ID | Target Domain | Support | Batch $n$ (`train/assess`) | `allow_active_queries` | Sealed Evaluation Probes | Role / Contrast Binding |
|---|---|---|---:|---|---|---|
| `TB01_A1_low_abundant` | `A1` ($H_A$) | $S_{A,\text{low}}$ | `27` (`18/9`) | `True` | `A1` ($S_{A,\text{low}}$) | Low-field physics (`A1` $m\le 1$) |
| `TB02_C1_cold_scarce` | `C1` ($H_{C1}$) | $S_{C1,\text{high}}$ | `6` (`6/0`) | **`False`** (`0` queries) | `C1` | Cold-start physics #1 (passive) |
| `TB03_A2_scarce_high` | `A2` ($H_A$) | $S_{A,\text{high}}$ | `6` (`6/0`) | `True` | `A2` ($S_{A,\text{high}}$) | High-field sibling scarce |
| `TB04_B1_protected_abundant` | `B1` ($H_B$) | $S_{B,\text{high}}$ | `27` (`18/9`) | `True` | `B1` | Protected physics (`B1` $m\le 1$) |
| `TB05_A1_high_aufhebung` | `A1` ($H_A$) | $S_{A,\text{high}}$ | `27` (`18/9`) | `True` | `A1`, **`A2`** (**`TrackB_P2_sib_arch`**), **`B1`** | High-field Aufhebung (`A1` $m\le 2$) |
| `TB06_C2_cold_scarce` | `C2` ($H_{C2}$) | $S_{C2,\text{high}}$ | `6` (`6/0`) | **`False`** (`0` queries) | `C2` | Cold-start physics #2 (passive) |
| `TB07_A3_post_rev_scarce` | `A3` ($H_A$) | $S_{A,\text{high}}$ | `6` (`6/0`) | `True` | `A3` ($S_{A,\text{high}}$) | Post-revision scarce sibling |
| `TB08_N1_scarce` | `N1` ($H_N$) | $S_{N,\text{high}}$ | `6` (`6/0`) | `True` | `N1` | Novel physics scarce |
| `TB09_N1_abundant` | `N1` ($H_N$) | $S_{N,\text{high}}$ | `27` (`18/9`) | `True` | `N1` | `P2` analogy revocation (`N1` $m\le 1$) |
| `TB10_B1_confirm_abundant` | `B1` ($H_B$) | $S_{B,\text{high}}$ | `27` (`18/9`) | `True` | `B1` | Repeat cert stability (`B1` $m\le 2$) |
| `TB11_A_lim_ancestor` | `A_lim` ($H_A$) | $S_{A,\text{low}}$ | `6` (`6/0`) | `True` | `A_lim` ($S_{A,\text{low}}$) | Limiting-case ancestor return |
| `TB12_terminal_check` | `A1` ($H_A$) | $S_{A,\text{high}}$ | `27` (`18/9`) | `True` | `A1, A2, B1, N1, A_lim` | Terminal retention (`A1` $m\le 3$) |

- **Track-B Prior Packages (`P1`, `P2`, `P3`)**: `P1` = valid templates (`A_low` on `A1`/`A_lim`, `H_A, H_B, H_C1, H_C2, H_N`) + valid directed relations `(A_low -> H_A, target=A1)`, `(H_A -> H_A, target=A2)`, `(H_B -> H_N, target=N1)`; `P2` = valid for `A_low, H_A, H_B, H_C1, H_C2` + falsified directed relation `(H_B -> H_unused, target=N1)` verified $\inf_\theta \text{RMSE} \ge 0.30$; `P3` = mismatched templates/relations from `H_unused` + non-matching Tier-2/3 catalog types (each verified $\inf_\theta \text{RMSE} \ge 0.30$).
- **Track-B Protocol & Multiplicity (`240` runs = `16 × 3 × 5`)**: Confirmatory Secondary Generalization Suite (separate from Track A's conjunctive `G0–G4`); 3-contrast Holm-Bonferroni family ($\alpha = 0.05$, $n=16$ paired lineages, `t_crit_95 = 2.131450`): `TrackB_P1_delta_prior`, `TrackB_P1_delta_arch`, `TrackB_P2_sib_arch` (`TB05` `A2` probe), plus `TrackB_P3` non-inferiority (`LCB_95 > -0.01`) and descriptive `Tree_WP - Flat_MatchedRevision`.

---

## Appendix D — Deterministic Boolean Gate Evaluator, Multiplicity, & 14-Check `G0` Manifest (`U6-R2-P1-08`)

### D.1 Utility, Subsets, Run Accounting, & Qualified Planning Rationale
- **Utility**: $U = 1 - \min(10, \text{RMSE}/\text{tol})/10 \in [0, 1]$ (`tol = 0.12`); event utility = equal-weighted mean across probes at that event; lineage `overall_utility` = equal-weighted mean over all `14` events (Track A) or `12` events (Track B).
- **Track-A Scarce Subsets**: `cold_start_subset` = `{E02, E07}`; `source_backed_scarce_subset` = `{E03, E08, E09, E11}`; `ancestor_return_subset` = `{E13}`; `scarce_shot_all` = union of all 7 scarce events (`{E02, E03, E07, E08, E09, E11, E13}`), reported aggregated AND per subset.
- **Run Accounting**: `u6dev` = `320` runs (`16 × 4 × 5`); `u6conf` = `640` runs (`512` primary `2×2` + `128` 5th-arm); `u6real` = `240` runs (`192` primary + `48` 5th-arm).
- **Qualified Planning Rationale & Scarce-Shot Margin Choice**:
  - $n = 32$ paired lineages in Track A is a prospectively fixed resource-budget decision informed by sealed U5's observed SE (`~0.003–0.004`) as a **planning reference only — NOT a power guarantee** for U6's new generator, Holm families, or conjunctive gates (noting explicitly that if a true effect equals a point-estimate floor, passing that floor has ~50% probability under symmetric sampling). Seed extension after opening confirmation is strictly prohibited.
  - Replacing v1's point-margin `-0.005` with the inferential 95% lower-confidence-bound criterion `LCB_95(P1_delta_arch_scarce_all) > -0.015` is a deliberate prospective U6 design choice accounting for scarce-shot sampling variability (~`2*SE ≈ 0.010` below `-0.005`), rather than a mathematical restatement of `-0.005`.

### D.2 Exact Multiplicity Families & Total Deterministic Boolean Gate Evaluator (`n = 32`, `t_crit_95 = 2.039513`)
- **Family 1 — Standalone 8-Contrast Holm-Bonferroni Family ($\alpha = 0.05$, two-sided paired-t)**:
  1. `P1_delta_prior_overall` (`Tree_WP - Tree_NoP` on `P1`, floor `m_c = +0.025`)
  2. `P1_delta_arch_overall` (`Tree_WP - Flat_WP` on `P1`, floor `m_c = +0.020`)
  3. `P1_delta_prior_cold_start` (`Tree_WP - Tree_NoP` on `P1 {E02, E07}`, `m_c = None`)
  4. `P2_delta_prior_overall` (`Tree_WP - Tree_NoP` on `P2`, `m_c = None`)
  5. `P2_delta_arch_overall` (`Tree_WP - Flat_WP` on `P2`, `m_c = None`)
  6. `P2_delta_arch_E05_sibling` (`Tree_WP - Flat_WP` on `P2 E05 A2 probe`, `m_c = None`)
  7. `P4_delta_prior_overall` (`Tree_WP - Tree_NoP` on `P4`, `m_c = None`)
  8. `P4_delta_arch_overall` (`Tree_WP - Flat_WP` on `P4`, `m_c = None`)
  *(All 8 are the required positive contrasts `REQUIRED_CONTRASTS`; U5's former `P2_event4_prior` is retired to descriptive diagnostics.)*
- **Family 2 — Separate 4-Regime 2×2 Interaction $\Gamma$ Holm Family ($\alpha = 0.05$)**: $\Gamma = (U_{\text{Tree,WP}} - U_{\text{Tree,NoP}}) - (U_{\text{Flat,WP}} - U_{\text{Flat,NoP}})$ across `P1, P2, P3, P4`.
- **Family 3 — Secondary 5th-Arm Hierarchy Attribution**: $H_{\text{claim}}$ Boolean defined in Appendix B.7 (`P4` reported separately).

**Single Total Deterministic Gate Evaluator (Every Input Maps Uniquely to `{PASS, FAIL, INCONCLUSIVE / NO_ESCALATION}`)**:
For each $c \in \text{REQUIRED\_CONTRASTS}$ with two-sided 95% paired-$t$ interval $[L_c, U_c]$ and sample mean $\hat{\mu}_c$:
- `PASS_CONTRAST(c)` $\equiv (L_c > 0) \land (m_c \text{ is None or } \hat{\mu}_c \ge m_c)$;
- `HARD_FAIL_CONTRAST(c)` $\equiv (U_c < 0) \lor (m_c \text{ is not None and } \hat{\mu}_c < m_c)$;
- `UNCERTAIN_CONTRAST(c)` $\equiv (L_c \le 0 \le U_c) \land (m_c \text{ is None or } \hat{\mu}_c \ge m_c)$.

Non-contrast hard gate conjuncts (`ALL` must be `True`, else `HARD_FAIL_NONCONTRAST = True`):
- **`G0_OK`**: `14/14` deterministic G0 checks PASS AND `0/512` primary engine contract errors;
- **`G1_NONCONTRAST_OK`**: `LCB_95(P1_delta_arch_scarce_all) > -0.015` AND `P1 Tree_WP certificate_coverage >= 0.65` AND `P1 Tree_WP operational_cert_error_rate <= 0.03`;
- **`G2_NONCONTRAST_OK`**: `sibling_b_noninterference_violations == 0` AND `P2 false_relation_revoked / false_relation_total >= 0.90` AND `P2 valid_prior_destroyed / valid_prior_total <= 0.05` AND `P2 Tree_WP certificate_coverage >= 0.65` AND `P2 Tree_WP operational_cert_error_rate <= 0.03`;
- **`G3_OK`**: `LCB_95(P3_delta_cum_vs_tree_noprior) > -0.01` AND `P3 solves_ratio <= 1.15` AND `P3 evals_ratio <= 1.15` AND **`P3 Tree_WP operational_cert_error_rate <= 0.03`** (plus screen/aux/wall ratios reported);
- **`G4_NONCONTRAST_OK`**: `P4 false_relation_revoked / false_relation_total >= 0.85` AND `P4 valid_prior_destroyed / valid_prior_total <= 0.05` AND `P4 Tree_WP certificate_coverage >= 0.45` AND `P4 Tree_WP operational_cert_error_rate <= 0.03`;
- **`CERT_SAFE_ALL_CELLS`**: `affected_runs(regime, arm) <= 2` (out of 32) for EVERY one of the 16 primary `(regime, arm)` cells.

**Exact Exhaustive Verdict Function**:
1. If `not (G0_OK and G1_NONCONTRAST_OK and G2_NONCONTRAST_OK and G3_OK and G4_NONCONTRAST_OK and CERT_SAFE_ALL_CELLS)` OR `any(HARD_FAIL_CONTRAST(c) for c in REQUIRED_CONTRASTS)` $\implies$ **`FAIL`**.
2. Else if `all(PASS_CONTRAST(c) for c in REQUIRED_CONTRASTS)` $\implies$ **`PASS`**.
3. Else (zero hard failures AND $\ge 1$ `UNCERTAIN_CONTRAST`) $\implies$ **`INCONCLUSIVE / NO_ESCALATION`**.

### D.3 Complete 14-Check Deterministic `G0` Verification Manifest (Public Seeds `30450000+` Only)
| # | G0 Check Name | Exact Deterministic Fixture & Acceptance Criterion |
|---:|---|---|
| 1 | `1_hidden_truth_invariance` | Mutating unseen private truth with fixed public stream yields bit-identical proposals & states across all 5 arms. |
| 2 | `2_domain_and_var_renaming_equivariance` | Renaming domains (testing `row_uid` split invariance!) & permuting all 4 covariates (including $x_0 \equiv x_1$ tied-column orbit test queried at $x_0 \ne x_1$!) yields exact IEEE-754 prediction & `L_pf` equivariance and forces `certified_closure = False` on unresolved orbits (`P1-04`). |
| 3 | `3_future_probe_and_assess_row_isolation` | Mutating future probes/events AND mutating `FRESH_ASSESS` labels leaves training fits, screening, $\hat{\sigma}_W$, and winner selection bit-identical. |
| 4 | `4_tree_equals_flat_semantic_and_coding` | Exact wire-decoded IR prediction, DOF, guard, and bit-level `L_pf` equivalence across `Tree`, `Flat`, and `Flat_MatchedRevision`. |
| 5 | `5_empty_prior_recovers_noprior` | `WithPrior(empty_pkg)` recovers `NoPrior` bit-for-bit in both `Tree` and `Flat`. |
| 6 | `6_quarantine_epoch_and_anti_reuse` | Quarantined priors & `cold_trial_prediction` never acquire incumbent/donor/closure rights; `SPENT_ASSESS` re-query raises error; covariate-support shift increments `domain_epoch_id` & invalidates prior receipt; `cache_reuse` never upgrades uncertified incumbents (`P1-01`). |
| 7 | `7_bit_level_kraft_codec_and_rejections` | Complete bit-level wire codec (Elias-gamma + guards + 23 types + orbit + quantized params) round-trips bit-for-bit, rejects invalid tags/empty dicts/out-of-range indices, and verifies prefix-free non-overlap (`P1-02`). |
| 8 | `8_seed_and_digest_disjointness_vs_u4_u5` | Zero overlap of U6 smoke/calib/dev/conf/real seeds and lineage digests against ALL sealed U4 and sealed U5 seeds/digests. |
| 9 | `9_correspondence_and_grammar_bounds` | Verifies exact AST witnesses for all 23 types (`179` skeletons), strictly positive singularity margins, AND programmatically verifies $\sup_{S_{\text{low}}} \le 0.042$ and $\inf \text{RMSE}_{S_{\text{high}}} \ge 0.30$ across all 6 Track-A pairs AND all 6 Track-B physics laws (`P1-06`). |
| 10 | `10_zero_magic_constants_static_audit` | Static AST/source audit confirming zero benchmark-tuned magic constants, zero sealed U4/U5 edits, zero out-of-catalog Phase-3 expansions, and zero regime-label branching in engines/proposer (`P1-03`). |
| 11 | `11_revocation_and_cert_calibration_controls` | Verifies (a) identical predictor under 12% i.i.d. Bernoulli outliers never revokes, (b) falsified relation ($\ge 0.30$) revokes cleanly, (c) `OPT_FAILED`/overflow stays `UNASSESSED`, (d) point-mass counterexample respects exact Clopper-Pearson $p_{\text{in}}$ bound without invalid RMSE UCB claim, (e) `attempt_m` never resets and is non-certifiable at $m=5$. |
| 12 | `12_synthetic_gate_evaluator_fixtures` | Synthetic `PASS`, `FAIL` (wholly negative CI $U_c < 0$, P3 cert error > 3%, vacuous coverage, floor fail, revocation fail, cell > 2/32), `INCONCLUSIVE`, and $H_{\text{claim}}$ fixtures match exact deterministic evaluator outputs (`P1-08`). |
| 13 | `13_single_lineage_5arm_smoke_disjoint_seeds` | End-to-end 1-lineage smoke on disjoint public seeds `30450000` (Track A, 5 arms, 14 events) + `30450001` (Track B, 5 arms, 12 events) verifying acyclic `sublates` DAG, zero active queries on `E02, E07, TB02, TB06`, zero cap overruns across all 4 compute channels, and exact retro reservation (`P1-05`, `P1-07`). |
| 14 | `14_closed_179_catalog_and_noprior_strength` | Verifies exact closed catalog size `179 > 36`, exact $S_4$ symmetry, and `NoPrior` achieves `>= 0.92` mean utility on 8 disjoint Tier-1 calibration fixtures (`30450010..30450017`). |

### D.4 Simultaneous Freeze Boundary
Before opening **either** Track A `u6conf` (640 runs) **or** Track B `u6real` (240 runs), BOTH the engine (`src/hegel_machine/u6/`) AND both confirmation manifests must be frozen at one exact Tier-1 Codex `PASS` + Tier-2 `6 Pro` Max `GO_U6CONF` commit, with zero development observation of any confirmation seed on either track.
