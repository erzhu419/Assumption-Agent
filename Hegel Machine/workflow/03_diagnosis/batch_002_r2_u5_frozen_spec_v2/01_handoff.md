# Round 2 Frozen Specification: Hegel Machine U5 (`U5_FROZEN_SPEC_v2`) — Closing All 10 P0s & 12 P1s

- **Repo & Branch**: `https://github.com/erzhu419/Assumption-Agent` · branch `paper2/hegel-u5-tree-duality` (reconciled identically with `workflow/ROADMAP.md`)
- **Prior Ruling Addressed**: Round 1 `REVISE_BLUEPRINT` (`P0-01`–`P0-10`, `P1-01`–`P1-12`). Every P0 item is explicitly closed below before any Phase-1 production implementation begins.

---

## 0. P0 Closure Traceability Matrix (`10/10 P0s Closed`)

| ID | Round 1 Defect | Exact Resolution in This Frozen Spec |
|---|---|---|
| **P0-01** | Benchmark-specific U4 mocks (`2.05`, `0.15`, `0.22`) | **Closed (§5)**: Purged completely. Replaced by ONE shared pure bounded-grammar backend `propose(public_prefix, neutral_state, prior_IR, budget)` with covariate-quantile/continuous thresholds; run in both Common-Candidate Replay and Normal Online Search. |
| **P0-02** | Weakened flat archive vs U4's real `U4MemoryArchiveState` | **Closed (§1)**: Decisive control is full **`AdaptiveFlat_WithPrior`** (pooled, scoped, cached, prior-rejecting adaptive archive receiving the identical typed executable prior IR & relationship records) in a primary **2×2 Factorial** + interaction contrast $\Gamma$. |
| **P0-03** | Heuristic complexity costs called "bits" (Kraft violation) | **Closed (§2.1)**: New `u5_coding_and_eb.py` implements an exact, decodable **Kraft-valid conditional prefix code** $L_{\text{pf}}(H \mid I)$ (Elias-$\gamma$, quantized parameters, prefix grammar, unit-tested $\sum 2^{-L} \le 1$). |
| **P0-04** | Undefined EB estimation & unjustified initial $(\mu_C, R_C)$ | **Closed (§2.3)**: Strict separation of $(a_C, \rho_C, s_C)$; common proper baseline $p_0(\theta) = \mathcal{N}(0, \sigma_0^2 I)$ so $p_{\rho=0} = p_0$; initial unparameterized skeletons carry NO $(\mu_C, R_C)$; $(\mu_C, R_C)$ grounded solely in previously observed source domains (never double-counted); $\rho_C \in \mathcal{G}_\rho$ selected via Laplace marginal evidence with explicit grid code bits. |
| **P0-05** | Over-claimed universal zero negative transfer | **Closed (§3)**: Withdrawn completely. Replaced by 3 provably valid scoped propositions (Prop 1 Conditional Risk Non-Inferiority; Prop 2 Distribution-Free Mixture Log-Loss Bound; Prop 3 Scope-Preserving Noninterference). |
| **P0-06** | Incompatible U4 lifecycle states & leaky closure registration | **Closed (§2.4)**: Dedicated isolated **`PriorHeritageRegistry`** completely outside `GlobalTheoryState.active_nodes()` / `active_concept_index()` and `AdaptiveFlat`'s active tables; 5-state machine bound to `(version, scope_guard, evidence_receipt_sha256)`. |
| **P0-07** | Wrong G3 non-inferiority test & requiring competitor failure | **Closed (§6.2)**: G3 uses exact $\operatorname{LCB}_{95\%}(\Delta_{\text{cum}}) > -0.01$ over all 12 events (including early harm & resource ceiling), with ZERO requirement that `AdaptiveFlat_WithPrior` fails, plus companion valid-prior destruction rate $\le 5\%$. |
| **P0-08** | Conflicting 6-arm ROADMAP vs 7-arm handoff & P4 robustness | **Closed (§1 & ROADMAP.md)**: Reconciled into ONE authoritative 2×2 Primary Factorial + Secondary Controls manifest; all 4 primary cells use identically robust fitting & normalized likelihood in `P4`. |
| **P0-09** | Undefined primary utility, resource ceilings, timing, closure | **Closed (§4–§6)**: Bounded utility $U \in [0, 1]$, uniform event weights, explicit hard solve/eval/refit/query ceilings, strict pre-probe timing, and strict separation of 4-shot predictive utility vs certified closure ($n_{\text{target}} \ge \max(k_{\text{free}}+2, 4)$). |
| **P0-10** | Exploratory ladder framed as architectural law / impossibility | **Closed (§1 & ROADMAP.md)**: Ladder explicitly scoped as exploratory motivation (arithmetic fixed: `16.4% → 91.25%` = `+74.85 pp`; `+58.75 pp` was vs `Layer0_Path_WM = 32.5%`); zero flat-vs-tree impossibility claim; honest NeurIPS/ICML positioning with close-claim rule if `AdaptiveFlat_WithPrior` matches U5. |

---

## 1. Primary 2×2 Attribution Design & Operational Fairness Contract

### 1.1 Scoped Scientific Hypothesis
> **Under a fixed information, solver, and verification budget, explicit management of cross-domain dependencies, applicability scopes, and quarantined prior provenance in a living theory tree (`U5_Tree_WithPrior`) improves continual transfer, retroactive revision propagation, and local noninterference over a strong pooled, scoped, cached, prior-rejecting adaptive flat archive (`AdaptiveFlat_WithPrior`).**

### 1.2 Primary 2×2 Factorial & Secondary References
- **Primary 2×2 Factorial**:
  1. `U5_Tree_WithPrior` `(Tree, Prior)`
  2. `U5_Tree_NoPrior` `(Tree, NoPrior)`
  3. `AdaptiveFlat_WithPrior` `(Flat, Prior)` — full `U4MemoryArchiveState`-grade pooled, scoped, cached, prior-rejecting archive with **identical** Prior IR, relationship records, fitter, coding, and proposer
  4. `AdaptiveFlat_NoPrior` `(Flat, NoPrior)`
- **Secondary Diagnostic References** (never substituted for primary controls): `RigidTopDown_Tree` (no revocation/carving/retirement), `Sealed_U4_L2` (reference in `P4` only), and Phase-2 live LLM `BarePrefix_WithPrior` / `SelfRefine_WithPrior`.
- **Three Distinct Attribution Contrasts** (whole-lineage paired differences):
  - Prior lift: $\Delta_{\text{prior}} = U_{\text{tree,prior}} - U_{\text{tree,no prior}}$
  - Decisive architecture lift: $\Delta_{\text{arch}} = U_{\text{tree,prior}} - U_{\text{flat,prior}}$
  - Interaction synergy: $\Gamma = (U_{\text{tree,prior}} - U_{\text{tree,no prior}}) - (U_{\text{flat,prior}} - U_{\text{flat,no prior}})$

### 1.3 Operational 9-Point Fairness Contract (Zero Hidden Asymmetry)
1. **Common Typed Executable Prior IR (`PriorIRSpec`)**: Both `U5_Tree_WithPrior` and `AdaptiveFlat_WithPrior` receive the exact same frozen JSON/AST Prior IR containing unparameterized operator templates (`input_roles`, `body_ir`, `parameter_names`, generic domain-agnostic bounds) AND candidate relationship/analogy records (`source_template_id`, `target_hint_kind`, `morphism_skeleton`).
2. **Equal Prior Rejection & Recovery**: `AdaptiveFlat_WithPrior` has the exact same ability to reject, quarantine, downweight ($\rho_C$), or retire bad prior templates and fall back to fresh synthesis.
3. **Identical Fitting Protocol**: Shared `u5_robust_fit(...)` with identical optimizer (`scipy.optimize.least_squares` / Huber-IRLS), parameter bounds, multi-start initialization rule, `max_nfev = 250`, and identical freezing/pooling rules.
4. **Identical Candidate Generation & Full Compute Counting**: One pure backend `propose(...)` with identical hard per-event resource ceilings (`max_solves_per_event = 48`, `max_candidate_evals_per_event = 96`, `max_refits_per_event = 24`, `max_active_queries_per_lineage = 6`). Every screening solve, refit, retrieval, and verification is counted in a unified ledger (`solve_count`, `eval_count`, `refit_count`, `verify_count`, `query_rows`, `cpu_ms`).
5. **Matched Evidence Retention**: Both Tree and Flat retain identical per-domain observation buffers (capped identically at all historical observed batches of the lineage, or fixed FIFO cap if stressed).
6. **Matched Return-Episode Cache Eligibility**: Both Tree and Flat can reuse cached/archived models on returning episodes without invoking the proposer when validation passes.
7. **Matched Information Timing & Verification**: Identical observation arrival order, identical active-query oracle bounds, zero probe visibility during fitting/selection/retirement.
8. **Common Semantic Coding Rules**: Semantically equivalent shared models pay identical bits in $L_{\text{pf}}(H \mid I)$ under Tree and Flat.
9. **Frozen Prior-Construction Procedure (`P1-09`)**: Prior IR is constructed solely from generic functional families (rational/tanh saturation, polynomial damping, wave/surge decoys) frozen BEFORE confirmation seeds are instantiated; prior template counts and structure never leak lineage-specific family counts or generator cutoffs.

---

## 2. Exact Mathematical Specification (`u5_coding_and_eb.py` & `u5_prior_quarantine.py`)

### 2.1 Genuine Kraft-Valid Conditional Prefix Code $L_{\text{pf}}(H \mid I)$
Let $I$ be the frozen common external prior library (side information available to all prior-enabled arms). We adopt a **Final-State Active Model Code** over active predictors in $H$ at step $t$ (unused entries in $I$ cost $0$ bits; audit logs & compute are tracked in separate resource ledgers; historical predictive losses are never erased by retirement):
- **Integer prefix code (Elias-$\gamma$)**: For $n \ge 1$, $L_\gamma(n) = 2\lfloor\log_2 n\rfloor + 1$ bits (for $n \ge 0$, encode $n+1$ via $L_\gamma(n+1)$); strictly prefix-free with $\sum_{n=1}^\infty 2^{-L_\gamma(n)} = 1$.
- **Quantized real parameter code**: For each active free parameter $\theta_j$ within declared box $[a_j, b_j]$ at fixed grid resolution $\Delta_\theta = 10^{-3}$ (or finite $M_j = \lceil (b_j - a_j)/\Delta_\theta \rceil + 1$ bins), $L_{\text{param}}(\theta_j) = \lceil \log_2 M_j \rceil$ bits (uniform prefix code over finite bins; strictly Kraft-valid).
- **Template selection vs fresh grammar synthesis**:
  - 1-bit header: `0` = select from common library $I$ ($\lceil \log_2(|I| + 1) \rceil$ selector bits + binding role-map bits + scope guard bits + quantized parameter bits); `1` = fresh grammar AST encoded via fixed-arity prefix traversal ($\sum_{u \in \text{AST}} \lceil \log_2 |\Sigma_{\text{arity}(u)}| \rceil$ bits).
  - Shared-concept reuse across $K$ domains pays the shared operator code **once** + $K \times (\text{pointer bits } \lceil\log_2(N_{\text{shared}}+1)\rceil + \text{local gauge/override parameter bits})$ — identically in Tree and Flat!
- **Guard & threshold coding**: Number of clauses via $L_\gamma(c+1)$, feature index via $\lceil \log_2 p \rceil$, inequality sign 1 bit, threshold quantized on the public coordinate box at $\Delta_g = 10^{-2}$ ($\lceil \log_2 M_g \rceil$ bits).
- **Mandatory Unit Test (`G0`)**: Enumerate bounded sub-grammars and assert $\sum_{H} 2^{-L_{\text{pf}}(H \mid I)} \le 1.0$ numerically AND assert exact bit-length equality between semantically equivalent Tree and Flat shared models.

### 2.2 Properly Normalized Robust Data Likelihood (Zero Unencoded Trimming!)
For continuous observations at fixed measurement bin precision $\Delta_y = 10^{-4}$:
- **Standard Huber Likelihood** ($\delta = 1.345$ fixed across all arms; public scale $s_o = 0.20\tau_o$):
  $$p_\delta(y \mid x, \theta, s_o) = \frac{\exp\!\bigl[-h_\delta\bigl((y - f_\theta(x))/s_o\bigr)\bigr]}{s_o Z_\delta}, \qquad Z_\delta = \sqrt{2\pi}\,[2\Phi(\delta)-1] + \frac{2e^{-\delta^2/2}}{\delta}$$
  $$-\log_2 P_\delta(Y^{\Delta_y} \mid X, \theta) = \sum_{i=1}^n \left[\frac{h_\delta\bigl((y_i - f_\theta(x_i))/s_o\bigr)}{\ln 2} + \log_2\!\left(\frac{s_o Z_\delta}{\Delta_y}\right)\right]$$
- **Explicit Contamination Mixture Likelihood (`P4`)** (alternative verified in `u5_coding_and_eb.py`; zero discarded points!):
  $$p_{\text{mix}}(y \mid x, \theta, s_o) = (1 - \pi)\mathcal{N}(y \mid f_\theta(x), s_o^2) + \pi \mathcal{N}(y \mid f_\theta(x), (K s_o)^2), \qquad (\pi = 0.12,\; K = 8.0\text{ fixed or coded over finite grid})$$
  Every observation contributes explicitly to $-\log_2 p_{\text{mix}}$; no observation is silently trimmed out of the data code.
- **Coherent Exception vs Sparse Outlier Discrimination (`P1-06`)**:
  - A local exception (`Event 5`) produces **spatially contiguous** residuals in covariate space, whereas heavy-tail contamination produces **isolated singletons**.
  - Define the **Regional Coherence Statistic**: for any candidate split half-space $R = \{x : x_j > c\}$ with $|R \cap \mathcal{D}| \ge k_{\min} = 4$, compute the **regional median absolute residual** $\operatorname{med}_{i \in R}|r_i|$. A scope-split branch is proposed ONLY if (a) $\operatorname{med}_{i \in R}|r_i| > 2.5\tau$ (eliminating isolated outliers whose neighborhood median stays $\le \tau$!) AND (b) the full normalized two-part score $J(H_{\text{split}} \mid I) < J(H_{\text{base}} \mid I)$ strictly improves. **Zero corruption flags are ever exposed.**

### 2.3 Decoupled `(a_C, ρ_C, s_C)` & Proper Empirical-Bayes Shrinkage
1. **Structural activation $a_C \in \{0, 1\}$**: Discrete selection of a template/concept or disabling of a candidate morphism/wormhole. Setting $\rho_C = 0$ does NOT disable a wrong formula or wrong wormhole — structural rejection sets $a_C = 0$ explicitly.
2. **Numerical shrinkage $\rho_C \in \mathcal{G}_\rho = \{0, 0.1, 0.25, 0.5, 0.75, 1.0\}$**:
   - Define a **common proper baseline prior** $p_0(\theta) = \mathcal{N}(0, \sigma_0^2 I)$ ($\sigma_0 = 5.0$, identical across all arms).
   - **Strict Grounding Invariant**: An unparameterized initial skeleton in $I$ has **NO** $(\mu_C, R_C)$ (numerical pooling does not apply until at least one source domain has been grounded on observed data). Once grounded on source domain set $\mathcal{S}_{\text{src}}$, its posterior mean & square-root precision $(\mu_C, R_C)$ define the tempered transfer prior on a **disjoint** target domain $d_{\text{tgt}} \notin \mathcal{S}_{\text{src}}$ (source observations NEVER re-enter the target likelihood — zero double counting!):
     $$p_\rho(\theta \mid \mathcal{F}_{t-1}) = \frac{1}{Z_\rho} p_0(\theta)\exp\!\left(-\frac{\rho}{2}\|R_C(\theta - \mu_C)\|_2^2\right), \qquad p_{\rho=0} = p_0.$$
   - **Evidence-Based $\rho_C$ Selection**: On the target training batch, evaluate the Laplace approximate log-marginal evidence $\log \hat{p}(y_{\text{tgt}} \mid X_{\text{tgt}}, \rho) = \log p_{\text{rob}}(y_{\text{tgt}} \mid \hat{\theta}_\rho) + \log p_\rho(\hat{\theta}_\rho) - \frac{1}{2}\log\det \hat{H}_\rho + \frac{d}{2}\log(2\pi)$ across $\rho \in \mathcal{G}_\rho$ (using the Huber/mixture IRLS negative-log-likelihood Hessian $\hat{H}_\rho$), and pick $\hat{\rho}_C = \arg\max_{\rho \in \mathcal{G}_\rho} \log \hat{p}(y_{\text{tgt}} \mid X_{\text{tgt}}, \rho)$.
   - **Consistent Coding Accounting**: When using two-part MDL scoring $J(H \mid I)$, we charge $\log_2|\mathcal{G}_\rho|$ bits for selecting $\hat{\rho}_C$ plus explicit quantized parameters $\hat{\theta}_{\hat{\rho}_C}$ (never mixing integrated marginal-likelihood data bits with transmitted parameter bits!).

### 2.4 Isolated `PriorHeritageRegistry` State Machine (`P0-06`)
External priors NEVER enter `GlobalTheoryState.active_nodes()` or `active_concept_index()` (nor `AdaptiveFlat`'s active tables) upon registration. They live in a dedicated **`PriorHeritageRegistry`** with 5 explicit states:
1. `quarantined_prior`: Registered from $I$ at $t=0$. **Zero** incumbent status, **zero** donor status, **zero** zero-call closure eligibility.
2. `trial_grounded`: Instantiated on a concrete domain using training history; parameters fitted and frozen strictly BEFORE assessment observations arrive.
3. `verified_active`: Promoted ONLY after passing scoped assessment with immutable receipt `(template_id, version, scope_guard_digest, evidence_receipt_sha256, domain_set)`. Eligible for transfer/closure **strictly inside its certified scope**.
4. `unsupported`: Indistinguishable or underdetermined inside observed support (cannot be promoted, NOT falsely retired!).
5. `retired`: Empirically falsified on observed support (`a_C = 0`, disabled for future trial proposals; retirement receipt logged; historical predictive loss & compute preserved unchanged).

---

## 3. Three Scoped, Provably Valid Propositions (`P0-05`)

We explicitly **withdraw** any universal "zero negative transfer" claim and restrict theoretical guarantees to three conditional propositions:
1. **Proposition 1 (Conditional Risk Non-Inferiority via Hoeffding–Kraft Gate)**: Conditioned on training history, let $f_B$ be an unaffected no-prior baseline predictor, $f$ a frozen candidate predictor with pre-calibration Kraft-valid code length $L(f)$, bounded loss $\ell \in [0, 1]$, and $m$ independent calibration samples from the target distribution. Setting $\epsilon_f = \sqrt{\frac{L(f)\ln 2 + \ln(2/\delta)}{2m}}$ and deploying $f$ only when $\widehat{R}(f) + \epsilon_f \le \widehat{R}(f_B) - \epsilon_{f_B} + \tau$ guarantees $\Pr[R(f_{\text{sel}}) \le R(f_B) + \tau] \ge 1 - \delta$ (with error budget $\delta/T$ across $T$ events and calibration/baseline costs explicitly charged).
2. **Proposition 2 (Distribution-Free Cumulative Log-Loss Excess Bound)**: Maintaining an online predictive mixture $Q = w_B P_B + (1 - w_B) P_{U5}$ with history-updated weights obeys $L_Q - L_B \le \log_2(1/w_B)$ (at most 1 bit for $w_B = 1/2$) on every sequence, with baseline compute explicitly recorded in the resource ledger.
3. **Proposition 3 (Scope-Preserving Noninterference)**: Let $\mathcal{E}(H, x)$ denote the complete deterministic execution closure of input $x$ under state $H$ (routing path, selected node/concept versions, parameter vectors, gauge maps, normalizers, active wormholes, and cached entries). Whenever $\mathcal{E}(H', x) = \mathcal{E}(H, x)$, deterministic execution guarantees $f_{H'}(x) = f_H(x)$ exactly. (Implemented in U5's `DynamicRevisionBlanket` by hashing the full execution closure of protected sibling domains, not merely checking whether a sibling node ID was edited!)

---

## 4. Benchmark Stream, Randomized Generators & Seed Disjointness (`u5_benchmark_worlds.py`)

### 4.1 12-Event Diagnostic Stream (Balanced Legal Orderings Across Lineages)
Adopts Round 1's exact 12-event structure with balanced legal permutations of independent blocks (`(3 vs 2)`, `(7-8 vs 9-10)`) across lineages:

| Event | Public Observations | Primary Sealed Diagnostic |
|---|---|---|
| 1 | Domain A1 (source), 18 low-field points spanning both signs of diagnostic covariate $z$ | Source grounding |
| 2 | Domain A2 (new gauge-shifted A sibling), **4 points** (low-field) | Early 4-shot predictive utility (NOT certified closure!) |
| 3 | Domain B1 (protected control family), 20 points covering low + high field | Establish protected sibling B |
| 4 | Domain A1 (source), 20 newly informative high-field points ($u > u_c$) | **Decisive Retroactive Propagation Probe**: unobserved high-field response of A2 immediately after A1 revision; preserve A1 low-field & B1 |
| 5 | Domain A_exc (local exception), 20 points spanning unknown boundary $z > z_{\text{cut}}$ | Localize exception on A_exc without contaminating A1/A2/B1 |
| 6 | Domain A3 (second new A sibling), **5 points** (allows legitimate 3-DOF gauge check!) | Post-revision transfer + certified closure check |
| 7 | Domain N1 (novel wave/surge), 4 points, with false analogy available in `P2`/`P3` | Uncertainty, abstention, or budgeted active query |
| 8 | Domain N1, 18 further points | Reject false analogy; fit & lift novel structure |
| 9 | Domain D1 (temporal drift), 18 early-window points ($c_t \in [0, 0.8]$) | Early time-window learning |
| 10 | Domain D1, 18 later-window points ($c_t \in [1.1, 2.0]$) | Adapt while preserving early-window predictions |
| 11 | Domain A_lim (new domain with archived no-hinge mechanism), 4 points | Retrieve & recalibrate preserved limiting ancestor on a new domain |
| 12 | Returning batches on A1 (low-field) & B1, followed by sealed terminal probes | Retention, scope accuracy, and accumulated revision effects |

### 4.2 Generator Randomization, Four Selected Regimes & Seed Disjointness
- **Zero Fixed Magic Constants**: Every lineage draws `u_c ~ U[1.15, 2.75]`, `z_cut ~ U[-0.20, 0.55]`, `decay ~ U[0.12, 0.65]`, `omega ~ U[1.10, 3.40]`, rational vs tanh core, and domain-ID/variable permutations randomly from frozen ranges. Sealed U4 generator remains completely untouched.
- **Four Selected Stress Regimes** (explicitly documented as 4 targeted regimes, NOT a full factorial):
  - `P1_ValidAbstractPrior`: valid abstract concept skeletons (no numeric params, no scope cutoffs) + valid candidate structural analogies.
  - `P2_OutdatedPartialPrior`: classical limiting-case skeletons missing high-field $u > u_c$ breakdown and $z > z_{\text{cut}}$ local exception + 1 false analogy linking N1 to A.
  - `P3_AdversarialGarbagePrior`: 100% wrong/mismatched prior skeletons and false analogies.
  - `P4_PairedContamination`: paired 1-to-1 on identical latent worlds and event orders with `P2`, adding 12% heavy-tail outliers ($\pm [4\tau, 9\tau]$) to abundant passive batches ($\ge 18$ rows) with **zero corruption flags exposed**.
- **Programmatically Verified Seed Disjointness**:
  - Audited sealed U4 seeds span `20410100..20497523` (88 seeds).
  - U5 reserves **`u5dev`: `20610000 + 1009*i` ($n=16$)** and **`u5conf`: `20650000 + 1009*i` ($n=32$)**. Gate G0 runs `verify_u5_seed_and_digest_disjointness()` asserting zero intersection with ALL U4 + legacy seed sets and unique lineage digests.

---

## 5. Shared Pure Bounded-Grammar Proposer & Two Phase-1 Modes (`u5_shared_proposer.py`)

- **Pure Interface**: `propose(public_prefix, neutral_state, prior_IR, budget)` — zero access to family labels, seeds, generator objects, future observations, or probes.
- **Declared Generic Bounded Grammar**: Primitives `{x_j, coef_k, +, *, protected /, square, max(.,0), sin, exp, tanh}`, max AST depth 4, max 5 additive terms, max 6 free params; hinge/guard thresholds generated strictly from training covariate quantiles `{q25, q50, q75}` or fitted continuously as bounded nonlinear parameters.
- **Two Complementary Phase-1 Comparisons**:
  1. **Mode A — Common-Candidate Replay**: Feed identical neutral candidate IR sets to `U5_Tree` and `AdaptiveFlat` (isolates pure dependency/scope/blanket/provenance management!).
  2. **Mode B — Normal Online Search**: Each architecture's state guides the identical bounded-grammar proposer under identical hard ceilings (`max_solves=48`, `max_evals=96`, `max_refits=24`, `max_active_queries_lineage=6`).
- **Four Separate Economy Metrics** (zero synthetic tokens in Phase 1!):
  `no_external_proposal_rate`, `no_symbolic_search_rate`, `no_numerical_refit_rate`, `no_active_query_rate`, plus full wall-clock/solve/eval/verify ledgers.
- **4-Shot Utility vs Certified Closure (`P1-04`)**: 4-shot predictive utility (Events 2, 7, 11) is evaluated directly on sealed probes; certified zero-call closure requires $n_{\text{target}} \ge \max(k_{\text{free}} + 2, 4)$ (so 3-DOF full gauge requires $\ge 5$ points as in Event 6, or a legitimately $\le 2$-DOF model / established incumbent reuse).

---

## 6. Frozen Primary Metrics, Confirmation Sample Size ($n=32$) & Gates (`G0–G4`)

- **Primary Metric**: Bounded probe utility $U = 1 - \min(10, \text{rmse}/\tau)/10 \in [0, 1]$, averaged uniformly across the 12 events to yield **one scalar utility per lineage** (whole-lineage paired differences only; zero episode pseudoreplication!).
- **Confirmation Sample Size**: **$n = 32$ independent lineages** (chosen over $n=24$ so 32/32 revocations yields exact one-sided 95% Clopper–Pearson LCB $= 0.05^{1/32} = 91.1\% > 90\%$, and tighter paired $t$-intervals!). Fixed budget cap: if any gate is uncertain at $n=32$, record **`INCONCLUSIVE / NO_ESCALATION`** (never add seeds!).
- **Multiplicity Rule**: Primary pass requires the **conjunction `G0 ∧ G1 ∧ G2 ∧ G3 ∧ G4`** (conjunction needs no Bonferroni inflation); any standalone per-regime or interaction claim uses Holm–Bonferroni family-wise control at $\alpha = 0.05$.

| Gate | Exact Frozen Criterion (Whole-Lineage Paired Stats, $n=32$ Confirmation / $n=16$ Dev) |
|---|---|
| **G0: Protocol Integrity** | 100% pass: (1) hidden-truth invariance; (2) domain/var renaming equivariance; (3) future-probe invariance; (4) Tree ≡ Flat semantic IR & coding equivalence; (5) empty-prior recovers no-prior arm bit-for-bit; (6) quarantined prior acquires zero incumbent/donor/closure rights; (7) numerical Kraft check $\sum 2^{-L_{\text{pf}}} \le 1$; (8) seed & lineage-digest disjointness vs all U4 suites. |
| **G1: Valid Prior (`P1`)** | $\operatorname{LCB}_{95\%}(\Delta_{\text{prior}}) > 0$ AND $\operatorname{LCB}_{95\%}(\Delta_{\text{arch}}) > 0$, with meaningful effect floor $\ge +0.02$ on primary or scarce-shot utility; independent closure quality & coverage reported. |
| **G2: Outdated Partial Prior (`P2`)** | $\operatorname{LCB}_{95\%}(\Delta_{\text{arch}}) > 0$ AND $\operatorname{LCB}_{95\%}(\Delta_{\text{prior}}) > 0$ on primary utility AND Event-4 retroactive sibling high-field probe; Event-3 sibling-B noninterference violations $= 0$ (full execution-closure audit); false-analogy revocation sample rate $\ge 90\%$ (with exact 95% Clopper–Pearson LCB reported) AND valid-prior destruction sample rate $\le 5\%$. |
| **G3: Garbage Prior (`P3`, Non-Inferiority)** | Cumulative whole-lineage utility over ALL 12 events (including early harm) satisfies **$\operatorname{LCB}_{95\%}(\Delta_{\text{cum}}) > -0.01$** vs `U5_Tree_NoPrior`, within $\le 1.15\times$ total solve/eval resource ceiling. **Zero requirement that `AdaptiveFlat_WithPrior` degrades.** |
| **G4: Paired Contamination (`P4`)** | Paired 1-to-1 with `P2` + 12% heavy-tail outliers: `U5_Tree_WithPrior`'s positive increment survives against **equally robust** `U5_Tree_NoPrior` and `AdaptiveFlat_WithPrior`; report scope errors, false-branch rate, Event-5 coherent-exception recovery, and incorrect-closure rate. |
| **Interaction $\Gamma$** | Preregistered 2×2 whole-lineage contrast $\Gamma = (U_{\text{tree,prior}} - U_{\text{tree,no prior}}) - (U_{\text{flat,prior}} - U_{\text{flat,no prior}})$ reported across P1–P4 with 95% CI and Holm–Bonferroni adjusted $p$-values. |

---

## 7. Question for ChatGPT Web `6 Pro` Max (Round 2 Gate Check)

Please audit this reconciled frozen specification (`01_handoff.md` + `ROADMAP.md`) strictly against your Round 1 P0/P1 register (`P0-01`–`P0-10`, `P1-01`–`P1-12`):
1. Are all **10 P0s** now cleanly closed at the specification level, or does any residual P0 flaw remain?
2. Is the **Phase-1 implementation** (`u5_coding_and_eb.py`, `u5_prior_quarantine.py`, `u5_shared_proposer.py`, `u5_benchmark_worlds.py`, `u5_adaptive_flat.py`, `u5_tree_engine.py`, plus full `G0` unit tests and dev/confirmation runners) now cleared with an explicit **`GO`** verdict to begin coding under Carbon `/swarm` + post-build `Codex read-only` + `6 Pro` code audit?
