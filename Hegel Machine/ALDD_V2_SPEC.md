# ALDD-v2 Frozen Mathematical Specification (`Gate 0 — Zero-P0 Spec Freeze`)

- **Project**: Hegel Machine v3 — Adaptive Lift–Dock–Descend Semantic Abstraction Structure (`ALDD-v2`)
- **Branch / Isolation**: `feat/dynamic-lift-dock-tree` (Paper 1 `feat/dpdt-v2-scoped-transport` @ `11cd12141` permanently frozen & untouched)
- **Status** — Round 6 (ALDD-v2.4) freezes the finite-kernel guards and the executable native G2-1 protocol. The confirmation cohort remains sealed.
- **Core Principle**: *"Tree is the computational structure to be tested; Lift–Dock–Descend over evidence-driven semantic abstractions with proof-carrying scoped transport is the core mechanism to preserve."*

---

## 1. Strict Decoupling of Four Mathematical Layers

Every node $u \in \mathcal{V}_t$ in the dynamic semantic abstraction poset $\mathcal{G}_t = (\mathcal{V}_t, \mathcal{E}_t)$ (supporting BOTH strict laminar **`ALDD-Tree`** and general partial-order **`ALDD-DAG`**) explicitly separates four orthogonal objects:

$$u \;=\; \big(\Omega_u,\; \phi_u,\; [\underline{F}_u, \overline{F}_u],\; I_u,\; E_u,\; Q_u,\; P_u,\; Z_u\big)$$

| Component | Exact Semantics | Hard Invariant |
| :--- | :--- | :--- |
| **1. Semantic Abstraction & Scope** $(\Omega_u, \phi_u, [\underline{F}_u, \overline{F}_u])$ | Applicability scope $\Omega_u$; abstraction morphism $\phi_u : \mathcal{X} \to \mathcal{Z}_u$ with compositional refinement $\phi_u = \pi_{v \to u} \circ \phi_v$ whenever $v \prec u$ ($\Gamma_v(z_v) \subseteq \Gamma_u(z_u)$); certified bidirectional feasibility envelope $\underline{F}_u(z) \le F(x) \le \overline{F}_u(z)$ with 3-valued logic (`PROVED`, `REFUTED`, `UNKNOWN`). | Monotonicity (`ALDD-T1`, `ALDD-T2`): $\underline{F}_u \le \underline{F}_v \le \overline{F}_v \le \overline{F}_u$ and uncertainty width $W_v \le W_u$. Single positive proves $\overline{F}_u(z)=1$ (refutes universal necessity of stripped attribute); single negative proves $\underline{F}_u(z)=0$ (NEVER authorizes hard pruning $\overline{F}_u(z)=0$). |
| **2. Statistical Belief & Sharing Hypothesis** $(I_u, Q_u)$ | Candidate group-sharing mask $I_u \subseteq \{1,\dots,G\}$ and conditional predictive posterior $Q_u(\theta \mid E_u)$ trained **strictly on unrefuted observations ($R=0$)** with 3-valued group status (`SHARED_SUPPORTED`, `PRIVATE_SUPPORTED`, `UNRESOLVED`). | Exact zero direct main-likelihood gradient & Fisher info on $R=1$ (`Paper-1 Nullity`). Preserves multi-component mixture covariance (NEVER collapses mixture into a single averaged-mean/precision refit!). |
| **3. Immutable Evidence Ledger** ($E_u$) | Set of immutable `evidence_id` references pointing into a global append-only `EvidenceLedger` storing `(evidence_id, task_id, scope_id, contract_version, x, r, y, sigma2, proof_witness, content_digest, canonical_digest)`. | Zero double-counting (`ALDD-T7`): any likelihood factor referenced by both parent and child or merged into an LCA is deduplicated by `evidence_id` (`E_pool = E_A ∪ E_B`, never multiplying duplicated priors or overlapping samples!). |
| **4. Proof-Carrying Authorization Store** ($P_u$) | Set of certified refutation predicates $\Gamma_c = [\forall (s,a) \in S_c,\, c_s(a)=1 \Rightarrow F_s(a)=0]$ attached ONLY where formally certified valid, plus version/dependency metadata $Z_u = (\text{birth\_id } j,\, b_j,\, \text{parent\_ids},\, \text{creation\_reason})$. | **HARD RED LINE**: Statistical docking weight $\pi_t(u)$ or Bayes Factor **NEVER** authorizes hard pruning or certificate promotion! Hard pruning executes iff $(s,a) \in S_c \land \mathrm{Valid}(\Gamma_c, s) = 1 \land c_s(a) = 1$. |

---

## 2. Repaired Theoretical Guarantees (Closing All 4 P0s!)

### Theorem 1 (Repaired) — Birth-Time Specialist Prequential Regret with Reserved Root Mass
Fix root prior reserve $\rho_0 = \rho \in (0, 1)$ (default $\rho = 0.25$) and pre-allocated summable birth-slot masses for dynamically born experts $j = 1, 2, \dots$:
$$\rho_j \;=\; (1 - \rho)\,\frac{1}{j(j+1)}, \qquad \rho_0 + \sum_{j=1}^{\infty} \rho_j \;=\; 1.$$
Each node $j$ receives an **immutable birth index $j$ and birth time $b_j$** (never reset on reparenting) and a predictable awake indicator $a_{j,t} \in \{0,1\}$ (with $a_{0,t} \equiv 1$ for Root and $a_{j,t} = 0$ for all $t < b_j$). At each causal step $t$ (strictly BEFORE observing $y_t$), the executed predictor is the **exact awake predictive mixture**:
$$p_t(x_t) \;=\; \frac{\sum_{j} a_{j,t} w_{j,t} p_{j,t}(x_t)}{\sum_{j} a_{j,t} w_{j,t}}, \qquad w_{j,1} = \rho_j.$$
Setting asleep predictions $\tilde{p}_{j,t} = p_t(x_t)$ (specialist abstention) and updating $w_{j,t+1} = w_{j,t}\exp(-\eta\,\ell(\tilde{p}_{j,t}, y_t))$ for any $\eta$-exp-concave proper loss $\ell$ (standard Bernoulli log-loss $\eta = 1$, or Brier loss $\eta = 1/2$, or Gaussian squared loss with bounded residual):
1. **Exact Future-Only Specialist Regret** (`ALDD-T4`, `ALDD-T5`): For every expert $j \ge 0$ (using log-space Gaussian predictive-density mixture scoring to prevent IEEE-754 underflow, and consistent pre-mix component clipping for Bernoulli log-loss):
   $$\sum_{t : a_{j,t}=1} \big[\ell(p_t(x_t), y_t) - \ell(p_{j,t}(x_t), y_t)\big] \;\le\; \frac{\ln(1 / \rho_j)}{\eta}.$$
   Under immutable role-reserved slot budgets $\rho_{r, j_r} = (1 - \rho_0)\frac{\pi_r}{j_r(j_r+1)}$ ($\sum_r \pi_r = 1$), $\rho_0 + \sum_{r, j_r} \rho_{r, j_r} = 1$ holds identically and the exact same bound applies with $\rho_j \leftarrow \rho_{r, j_r}$.
   Registration checks the exact sum of the binary64 initial masses against the inclusive cap `<= 1.0` before assigning a birth slot. The kernel stores each log weight relative to cumulative aggregate loss. A birth starts at $\log \rho_j$, a sleeping weight stays fixed, and an awake weight gains $\eta(\ell_{\rm agg}-\ell_j)$. Bernoulli mixtures use both log probabilities. Gaussian scoring converts each finite binary64 mean, positive variance and observation with `Decimal.from_float`. It computes the NLLs, subtracts their common minimum, and takes both weighted log-sum-exps in a local decimal context at precision 80, with additional digits for extreme magnitudes. The mixture density is independent of the learning rate. The learning rate scales the excess loss added to the shifted log weight. The Gaussian density-mixture regret bound applies for $0 < \eta \le 1$, with conserved awake mass at $\eta=1$. Decimal log weights and active regret remain authoritative across births and score updates. The float views support reporting. Gaussian NLL uses the supplied variance by default.
2. **Unconditional Executed-Root Protective Floor & Exact Time-Scope Contract**:
   - Single persistent aggregator across the full stream: $\sum_{t=1}^{T} [\ell(p_t, y_t) - \ell(p_{0,t}, y_t)] \le \frac{\ln(1/\rho_0)}{\eta}$.
   - Episodic aggregator reset across $E$ known episode boundaries: $\sum_{e=1}^{E} \sum_{t \in e} [\ell(p_t, y_t) - \ell(p_{0,t}, y_t)] \le E \cdot \frac{\ln(1/\rho_0)}{\eta}$ strictly against the **executed Root expert $p_{0,t}$** (note $\rho_0$ is immutable *initial* prior mass, NOT a per-step posterior lower bound).
3. **Explicit Scope Disclaimer (Honoring `P0-01`)**: This bounds **cumulative proper-loss predictive regret on the realized causal query sequence** relative to fixed awake experts. It is **NOT** a distribution-free `Solve@B` guarantee, MSE noninferiority bound, or counterfactual search-trajectory regret bound; search `Solve@B` noninferiority is evaluated empirically via pre-registered margins $\mathrm{LCB}_{1-\alpha}(\Delta) > -\delta$.

### Lemma 2 (Repaired) — Exact Selective-Sharing Risk Decomposition (Gaussian Base Mechanism)
Under orthogonal Gaussian group observations $z_g \mid \theta_{\tau,g} \sim \mathcal{N}(\theta_{\tau,g}, V_{t,g})$ with $V_{t,g} = \frac{\sigma^2}{n_t} I_{|g|}$ and total target group variance $A_g = \mathrm{tr}(V_{t,g}) = \frac{|g|\sigma^2}{n_t}$, and an independent unbiased source estimator $m_{s,g} \sim \mathcal{N}(\theta_{s,g}, V_{s,g})$ around fixed source truth $\theta_{s,g}$ with true shift $\Delta_g^2 = \|\theta_{s,g} - \theta_{\tau,g}\|^2$ and $C_g = \mathrm{tr}(V_{s,g}) + \Delta_g^2$:
- Each group's linear pooling risk is $R_g(w_g) = A_g(1 - w_g)^2 + C_g w_g^2$, minimized at $w_g^\star = \frac{A_g}{A_g + C_g}$.
- Forcing one global transfer weight $w$ across all groups incurs exact excess risk relative to groupwise selective sharing:
  $$R_{\mathrm{global}}^\star - R_{\mathrm{selective}}^\star \;=\; \sum_{g=1}^{G} (A_g + C_g)\,(w^\star - w_g^\star)^2 \;\ge\; 0, \qquad w^\star = \frac{\sum_g A_g}{\sum_g (A_g + C_g)}.$$
- **Favorable Dimensional Regime**: Relative to target-only Root ($R_{\mathrm{root}} = \sum_g A_g$), large sample-efficiency gains arise when **a large fraction of groups are shared ($d - k \ll d$, i.e. few shifted groups)** or predictive energy concentrates on shared groups — NOT when $k \ll d$ with uniform variance.
- **Explicit Scope Disclaimer (Honoring `P0-02`)**: Lemma 2 is a **statistical selective-sharing foundation** that also applies to `Flat_Centered_GroupARD` (`K1`). Structural discovery and reuse value beyond flat selective transfer MUST be tested empirically via **unknown-mask discovery cost, recurrent-domain reuse (`W4/W8`), and representation/query efficiency (`H1–H5`)**!

### Theorem 3 (Repaired) — Proof-Carrying Scoped Certificate Soundness & Canonical Maximal Laminar Cover
1. **Soundness-Preservation Invariant (`ALDD-T9`, `ALDD-T10`, `ALDD-T12..T14`)**: Define certificate validity $\Gamma_c = [\forall (s,a) \in S_c,\, c_s(a)=1 \Rightarrow F_s(a)=0]$. Each declarative `rule_id` binds the typed SHA-256 identity of the operator, immutable parameters, checker version, contract digest and schema version, together with any declared predicate hash. The versioned interpreter evaluates that predicate. Native hard pruning requires a canonical predicate and a verifier token bound to the certificate. Native C0 assigns each authority a fresh 256-bit secret by default. Each proof scope binds one contract version, public batch digest and digest of the obligations overwritten by both GlobalRefactor and LocalPatch. Rebinding a scope raises an error. Every pruning query supplies the live state and batch and must match this binding. The signed scope context and the canonical action predicate have separate identities, so independently certified matching predicates may promote across their covered scopes. Coverage operates on built-in sets of plain string IDs. Derived certificates carry `dependency_cert_ids` with transitive validity.
   $$\mathrm{Valid}(c, \nu) \;=\; \mathrm{LocalValid}(c, \nu) \;\land\; \bigwedge_{d \in \mathrm{Deps}(c)} \mathrm{Valid}(d, \nu).$$
   Under structural operations:
   - *Node Creation / Reparenting*: Never widens $S_c$; every certificate retains its explicit proven guard $S_c$.
   - *Certified Promotion (Coverage Rule)*: Certificate $c$ may be attached to ancestor region $B$ iff $B \subseteq \bigcup_{i=1}^m B_i$ where every $B_i$ carries a currently valid formal proof of the **exact same canonical predicate**. Revoking any base certificate $d \in \mathrm{Deps}(c)$ immediately invalidates $c$.
   - *Scope Boundary vs Soundness Halt*: If a positive $x^+$ arrives **outside** $S_c$ with $c(x^+)=1$, $c$ is NOT promoted (remains valid on $S_c$); if a verified positive $x^+$ arrives **inside** $S_c$ with $c(x^+)=1$, raise an immediate **Hard Soundness Violation Halt** (`SoundnessViolationError`, never silent demotion!).
2. **Canonical Maximal Laminar Subtree Cover Lemma**: On a laminar scope tree whose leaves $\mathcal{L}$ partition the finite domain, let $A \subseteq \mathcal{L}$ be the set of leaves formally certified for barrier $c$. Marking node $u$ certified iff $\mathcal{L}(u) \subseteq A$, the set $\mathcal{M}(A)$ of **maximal** certified nodes is the **unique canonical exact subtree cover** $A = \biguplus_{u \in \mathcal{M}(A)} \mathcal{L}(u)$ (and unique minimum-cardinality exact subtree cover whenever the tree contains no redundant unary chains). Ancestor-counter updates per leaf certification/revocation cost **$O(h)$**; explicit cover materialization cost is reported separately ($O(|\text{visited}|)$).

---

## 3. Exact LIFT / DOCK / DESCEND Mechanics (Zero-P0 Coherent Implementation)

### 3.1 Exact Gaussian Groupwise Shared-vs-Private Deviation Bayes Factor (`LIFT` Statistical Signal)
For each group $g \in \{1,\dots,G\}$ with independent source posterior $\mathcal{N}(m_{s,g}, V_{s,g})$ and target sufficient statistic $z_g \mid \theta_{\tau,g} \sim \mathcal{N}(\theta_{\tau,g}, V_{t,g})$ (computed strictly from disjoint `evidence_id`s!), model the source–target shift $\delta_g = \theta_{\tau,g} - \theta_{s,g}$ under two competing hypotheses ($Q_g^{\text{share}} \preceq Q_g^{\text{local}}$, e.g. $Q_g^{\text{share}} = 0$ vs $Q_g^{\text{local}} = \kappa^2 I$):
$$V_{\text{share}} = V_{t,g} + V_{s,g} + Q_g^{\text{share}}, \qquad V_{\text{local}} = V_{t,g} + V_{s,g} + Q_g^{\text{local}},$$
$$\log \mathrm{BF}_{\text{local:share}}(g) \;=\; \frac{1}{2}\log\frac{\det V_{\text{share}}}{\det V_{\text{local}}} \;+\; \frac{1}{2}(z_g - m_{s,g})^\top \big(V_{\text{share}}^{-1} - V_{\text{local}}^{-1}\big)(z_g - m_{s,g}).$$
- **3-Valued Statistical Status**:
  - $\log \mathrm{BF}_{\text{local:share}}(g) > +\gamma$ $\implies$ `PRIVATE_SUPPORTED` (candidate to strip / split on group $g$);
  - $\log \mathrm{BF}_{\text{local:share}}(g) < -\gamma$ $\implies$ `SHARED_SUPPORTED` (pool group $g$);
  - $|\log \mathrm{BF}_{\text{local:share}}(g)| \le \gamma$ $\implies$ `UNRESOLVED` (preserve soft posterior uncertainty!).
- The frozen thresholds are `sequential_gamma_split = 1.75` and `w8_aldd_structure_gamma = 0.75`. Backward verification removes retained groups classified as `PRIVATE_SUPPORTED` conditional on the other retained groups.
- **Exact Sequential Prequential Commitment**: Structural node creation (spawning a new LCA $u_{\text{LCA}}$ with stripped mask $I_u \setminus S_{\text{viol}}$ and specialized child $v_\tau$) happens ONLY strictly causally AFTER past observations justify it; the new node enters the specialist pool at birth time $b_j$ with pre-allocated mass $\rho_j$ and is scored ONLY on future observations $t \ge b_j$ (zero hindsight leakage!).
- **Topology Rule (`ALDD-Tree` vs `ALDD-DAG`)**:
  - In **`ALDD-DAG`** (general semantic abstraction poset): If $I(p) = \{a,b\}$ and $I(u) = \{a,b,c\}$ and $b$ is stripped yielding $I_{\text{new}} = \{a,c\}$, attach $I_{\text{new}}$ cleanly as a parent of $u$ and child of the maximal existing ancestor(s) whose mask is a strict subset of $\{a,c\}$ (preserving exact subset poset inclusion $\phi_p = \pi_{v \to p} \circ \phi_v$ without nesting contradictions!).
  - In **`ALDD-Tree`** (strict laminar tree comparator): Maintain strict single-parent laminar nesting by lifting above any ancestor violating subset inclusion (exposing directly in `W7_NonLaminarOverlapping` whether strict tree loses cross-cutting sharing compared to `ALDD-DAG`!).

### 3.2 Exact Outer Predictive Mixture & Full-Joint Linear-Gaussian Node Posteriors (`DOCK` + `DESCEND`)
- **NEVER** replace the outer awake predictive mixture with a single refitted model around $(\bar\mu, \bar\Lambda)$!
- Each active graph node $u \in \mathcal{V}_t$ maintains its exact predictive distribution $p_{u,t}(y \mid x)$ computed strictly from the **full-joint linear-Gaussian shared-private model** over the globally deduplicated union of its own and its parents' `evidence_id` sets (preserving full cross-group covariance and ensuring every `evidence_id` factor appears AT MOST ONCE across single-parent and overlapping multi-parent DAGs — verified to $\le 10^{-10}$ against an independent full-joint solver in `ALDD-T11`!).
- The finite kernel freezes `local_adjacent_evidence` at every generation. A node uses its own evidence IDs and the explicit evidence IDs of its immediate non-root parents. An own row enters once as a target observation. For each parent-only row, the union of applicable parent masks intersected with the target mask selects its shared coordinates. Each remaining coordinate has a task-private parameter. A grandparent contributes only through evidence IDs explicitly present at the node or an immediate parent. Transitive parameter-identity closure lies outside this model.
- A root-adjacent LCA fits a shared target with task-private coordinates for its stripped groups. An LCA with a non-root parent uses the same adjacent-evidence fit as a specialized node. Each fit records the node’s own evidence IDs, mask and extra variance, and the IDs, evidence sets and masks of its immediate non-root parents. LCA reuse refreshes every direct child. Both linear and probit prediction validate the dependency tuple before reading the fit. K2 reconstructs fits from its flat entries, and both representations use the supplied observation variance in the linear predictive variance.
- Both fits use float64 QR of the whitened observation and prior rows at ordinary scales. A nonfinite condition estimate or an estimate above `1e4` selects a decimal solve with at least 80 digits of precision. The fallback builds the precision matrix and natural parameter from the original rows and reciprocal variances before solving by Gaussian elimination with partial pivoting. When the model adds shared transfer variance, the kernel adds it on covered coordinates of the parent-only marginal covariance before conditioning on own rows.
- **DESCEND** creates a new predictably born specialist child $v_\tau$ (slot $\rho_j$ or role-reserved slot $\rho_{r, j_r}$) whose full-joint shared-private posterior inherits shared groups from its parent(s) (preserving cross-group covariance and zero double-counting) and diffuse $\mathcal{N}(0, \tau_0^{-1} I)$ on uncovered groups, updating online strictly causally and entering the exact outer predictive mixture!

---

## 4. Gate 0.5 / Gate 1.5 — Mathematical & Protocol Invariant Tests (`ALDD-T1..T32`)

Every single test MUST pass with deterministic precision (`1e-10` numerical tolerance; exact `0` logical violations) before running Gate 1.5 confirmation:
- **`ALDD-T1`**: Compositional abstraction mapping $\phi_u = \pi_{v \to u} \circ \phi_v$ & poset monotonicity ($\Gamma_v \subseteq \Gamma_u$, $\underline{F}_u \le \underline{F}_v \le \overline{F}_v \le \overline{F}_u$, $W_v \le W_u$).
- **`ALDD-T2`**: Bidirectional envelope discipline — positive witness proves $\overline{F}_u(z)=1$ only; single negative witness proves $\underline{F}_u(z)=0$ only and NEVER authorizes hard pruning.
- **`ALDD-T3`**: Exact Gaussian groupwise `log BF_{local:share}` matches 128-pt Gauss-Hermite quadrature to $\le 10^{-10}$ + exact selective-sharing Pythagoras identity.
- **`ALDD-T4`**: Birth-time mass conservation (both standard & role-reserved slots sum to `1.0`) — creating `M = 100` new nodes NEVER dilutes Root prior mass $\rho_0$.
- **`ALDD-T5`**: Causal prequential specialist regret verified strictly across Bernoulli (including extreme 15-positive boundary probe), Brier, and log-space Gaussian NLL (including extreme `(0,0,3)` underflow probe!), plus mixed `R=1`/`R=0` causal clock advancement & stale-`t` query rejection!
- **`ALDD-T6`**: Exact predictive mixture variance preserves between-component disagreement term $\sum_u \pi_u (\mu_u - \bar\mu)(\mu_u - \bar\mu)^\top$ (bimodal $+m / -m$).
- **`ALDD-T7`**: Unique `evidence_id` deduplication — exact `0.0` extra likelihood from duplicated IDs.
- **`ALDD-T8`**: Representation Parity on Bernoulli causal stream (`ALDDGraph` vs `FlatDynamicScopedBank`, `<= 1e-10`).
- **`ALDD-T9`**: Scoped certificate transport, Canonical Maximal Laminar Cover $\mathcal{M}(A)$ exactness + $O(h)$ counter updates, non-unary uniqueness check, and immediate `SoundnessViolationError` halt.
- **`ALDD-T10`**: Exhaustive small-world soundness (`0` false certified prunings) + exact `0.0` direct main-likelihood gradient & Fisher info on `R=1`.
- **`ALDD-T11`**: **Full-Joint Linear-Gaussian Oracle Parity (`<= 1e-10`)** — single-parent correlated (`GPT-6 Pro` exact 3D counterexample!), overlapping multi-parent DAG, task-private nuisance marginalization, DAG secondary-mask cycle/refinement guard, and backward-verified `sequential_group_strip_bf` stopping invariant (`GPT-6 Pro` `G=3, n=3` counterexample!).
- **`ALDD-T12`**: **Certificate Predicate Conflict Rejection** — same `rule_id` with different predicates (`x==0` vs `x==1`) rejected at registration and promotion!
- **`ALDD-T13`**: **Transitive Certificate Dependency Revocation** — revoking base cert `c_B` immediately invalidates promoted `c_AB` and nested `c_ABC`!
- **`ALDD-T14`**: **Version & Reparenting Scope Safety** — contract version change or structural reparenting never widens authorization scope!
- **`ALDD-T15`**: **Immutable EvidenceLedger Content Identity** — duplicate `evidence_id` with differing `sigma2` or `proof_witness` raises `ValueError`!
- **`ALDD-T16`**: **Full-Trajectory `K2_IndependentFlatReplay` Parity (`<= 1e-10`) + NaN-Corruption Proof** — `K2` independently reconstructs posteriors & predictions from structural events + ledger (corrupting `graph` posteriors leaves `K2` intact; corrupting `K2` breaks parity!).
- **`ALDD-T17`**: **`W8` Candidate-Order Invariance & Zero Hidden-`fam` Leakage** — permuting candidate pools leaves `ALDD` / `NoLearn_C0_RandomOrder` free of oracle-order shortcuts, and `W8` auth guards use zero hidden `fam`!
- **`ALDD-T18`**: **Group-Permutation Invariance of `K4_CompleteMask_BMA`** — permuting group indices leaves `K4` predictions invariant to `<= 1e-10`!
- **`ALDD-T19`** checks positional and keyword default identity, canonical evaluation and coverage promotion.
- **`ALDD-T20`** rejects mutable predicate state at registration.
- **`ALDD-T21`** verifies native registration requires a declarative predicate and a trusted verifier token.
- **`ALDD-T22`** checks 108 and 10,000 identical Bernoulli forecasts, two-round extreme Gaussian regret and fixed/dynamic prior mass.
- **`ALDD-T23`** checks the analytic small-noise posterior at $\sigma^2=10^{-12}$, anchor freshness and adjacent evidence in non-root LCA fits.
- **`ALDD-T24`** checks rejected splits preserve graph state and birth slots, and generated IDs avoid collisions.
- **`ALDD-T25`** checks exact variance identity, caller digest identity and finite observation content.
- **`ALDD-T26`** checks that rejecting an observation preserves the ledger, clock and current prediction.
- **`ALDD-T27`** rejects forged signatures, mismatched live proof contexts, scope rebinding and uncovered promotion through a set subclass.
- **`ALDD-T28`** checks alternating large losses against exact mass and root regret, near-tied symmetric means over 20 rounds, heteroscedastic log odds, tiny variance and strict prior budgets.
- **`ALDD-T29`** checks shared means and covariance against an analytic reference for collinear, inconsistent observations at low noise.
- **`ALDD-T30`** checks the posterior of a third-task sibling after LCA reuse, lazy freshness and low-noise graph/K2 predictive parity.
- **`ALDD-T31`** checks the system SHA-256 identity over feature shape, canonical big-endian binary64 features, label, variance and exact task, scope, contract, refutation and witness metadata. Signed zero has one encoding. Reusing an evidence ID requires equality of both the system identity and the optional caller digest.
- **`ALDD-T32`** checks atomic online observation in graph and flat replay. The causal step, event ID, ledger compatibility and Bernoulli label are validated before scoring. Loss callbacks, weight updates, prediction costs and any lazy refits are staged. A successful commit records the event ID once per learner. An archived row may be scored online once, and an `R=1` observation advances only the scoring clock and event accounting.

- **`ALDD-T33`** checks the unconditional QR 2-norm condition guard using a 32-dimensional bidiagonal design. The stiff solve budgets Decimal precision for features, variances, priors and signed labels. Both label orders in the large-cancellation example must recover the same posterior mean. Extreme mixture losses and subnormal specialist priors have defined log-domain results.
- **`ALDD-T34`** checks the system identity of exact Python Unicode codepoint sequences, including explicit surrogates. On admission the ledger recomputes each record's system digest and rejects a forged cached identity.
- **`ALDD-T35`** checks reentrant finite and NaN loss callbacks against both graph representations. Structural and specialist mutations during an observation raise before changing state. The commit checks the expected mutation sequence and next birth ID, and a rejected update permits a clean retry.

---

## 5. Gate 1 — Revised `W0–W8` Mechanism Kill-Screen & 5 Falsifiable Hypotheses (`H1–H5`)

### 5.1 Nine Controlled Exact Finite Worlds (`G = 6..8` Groups, Exact Ground Truth & Oracles)
- **`W0_StationarySparseNull`**: Zero real conflict, sparse samples — measures false splitting, node proliferation, and variance harm.
- **`W1_CreamStripping`**: 3-stage sequential subdomain shift (`ice cream` $\to$ `sun cream` $\to$ `shoe cream`) with truly shared semantic attributes, spuriously correlated origin attributes, and hidden counterexamples; tests necessity falsification vs statistical correlation.
- **`W2_PivotExpansion_TrueVsSpurious`**: Contains BOTH genuine common abstraction (`pivot` sharing invariant core) AND homonymous/unrelated domain pair (empty true intersection!) — tests preventing forced fake LCAs!
- **`W3_SpikeVsUniform_Multimodal`**: Unimodal spike vs bimodal separated feasible regions ($+m$ & $-m$) — verifies mixture preserves multimodality and avoids mistaking precision for truth.
- **`W4_RecurrentMultiDepth_ABACBC`**: Recurrent task stream $A \to B \to A \to C \to B \to C$ drawn from multiple depths — directly tests **revisit non-forgetting** and **recurrent branch reuse**!
- **`W5_SparseAdversarialShift`**: Two worlds with identical sparse history but opposite optimal target decisions — verifies identifiability limits & graceful Root fallback (measured by registered noninferiority, NOT fake zero regret!).
- **`W6_ScopedBarrierConflict`**: Valid certificates, out-of-scope invalidation, contract-version expiry, and non-adjacent sibling reuse (`A ∪ C` excluding `B`) — `0` false prunings, exact legal retention!
- **`W7_NonLaminarOverlapping`**: Cross-cutting sharing $A=\{g_1,g_2\}$, $B=\{g_2,g_3\}$, $C=\{g_1,g_3\}$ — explicitly pits `ALDD-Tree` vs `ALDD-DAG` vs `K6_MultiSource_EB_Bank` vs `K1_Flat_Centered_GroupARD`!
- **`W8_SemanticEvidenceReuse`** measures search and held-out prediction on recurrent families. The prior precision is `tau_0 = 0.35` in W8 and `tau_0 = 0.25` in the sequential worlds. W8a shares shuffled pools across the learning arms. W8b draws candidate features independently of family before testing solvability. After 50 unsuccessful draws, it selects two distinct uniform positions in the last pool, sets their required bits and labels both feasible. `W8_SymbolicDominant` prefers exact bit-set matches, falling back to candidates containing every required bit, and labels up to the two highest continuous scores feasible. `W8_StatisticalResidual` gives every unrefuted candidate the same symbolic attributes.

### 5.2 Mandatory Killer Controls + `2×2` Attribution Matrix
- **Core Methods**: `ALDD_DAG` (general semantic abstraction poset), `ALDD_Tree` (strict laminar tree).
- **Killer Controls**:
  - `K1_Flat_Centered_GroupARD` (exact groupwise source-centered EB shrinkage without hierarchy!)
  - `K2_IndependentFlatReplay` (flattened identical causal knowledge objects — parity $\le 10^{-10}$, measures pure computational/update/query efficiency!)
  - `K3_Online_Stacking_FixedDepths` (identical Root-reserved specialist aggregation over fixed depth models!)
  - `K4_PermutationInvariant_CompleteMask_BMA` (pre-enumerates all $2^G$ valid masks on small $G=6$, charging full $O(2^G)$ compute/memory cost!)
  - `K5_ExactMatchedRandomStrip` (exact matched node birth times & mask sizes, random stripped group selection!)
  - `K6_MultiSource_EB_Bank` (non-tree overlapping latent-basis / multi-source shared-private pooling!)
  - `IncrementalCluster_BMA` fits a bank of incrementally learned clusters.
  - In W8, `PositiveIntentBank` retains positive symbolic intents and their intersections. `K7b_FlatConceptIndexedModelBank` indexes statistical models by observed intent.
  - `Unscoped_Barrier_NegControl` (W6 soundness negative control ONLY!)
- **Clean `2×2` Mechanism Decomposition** (shared likelihood, root-reserve, causal budget):
  - `M00` (Static + Global Sharing), `M01` (Static + Groupwise Selective Sharing), `M10` (Dynamic + Global Sharing), `M11` (Dynamic + Groupwise Selective Sharing).
- **Separated Oracles**: `Oracle_KnownMask_FiniteData` (knows $I^*$, estimates params from same finite samples) vs `Oracle_Hindsight_BestBeta` (diagnostic upper bound).

### 5.3 Binding Falsification Stop Rules (`H1–H5`)
- **`H1` (Dynamic Discovery vs Flat Selective)**: Does `ALDD` beat `K1_Flat_Centered_GroupARD` on recurrent/multi-branch worlds (`W1, W4, W8`)? If NOT, drop claim of statistical superiority over flat selective transfer!
- **`H2` (Dynamic Generation vs Static Complete Masks)**: Does `ALDD` match `K4_PermutationInvariant_CompleteMask_BMA` at dramatically lower compute/memory (`O(nodes)` vs `O(2^G)`)?
- **`H3` (Pivot-Driven Stripping vs Random Matched Strip)**: Does `ALDD` beat `K5_ExactMatchedRandomStrip`?
- **`H4`** has three frozen Round-3 verdicts. `H4_prediction_parity = PASS` records exact independent K2 agreement. `H4_laminar_range_compression = PASS` records six certified W6 leaves represented by two branch ranges. `H4_structured_computational_superiority = NOT_ESTABLISHED` reflects the flat hash set’s lower lookup and revocation costs.
- **`H5` (Tree vs DAG Topology)**: On `W7_NonLaminarOverlapping`, honestly accept `ALDD_DAG` over `ALDD_Tree` if laminar restriction degrades overlapping sharing!
- **HARD HALT**: If `H1`, `H2`, and `H3` ALL fail simultaneously on Gate 1, STOP and close/re-scope before touching any 3-domain native harness!

## 6. Native program G2-0 preflight

Witness 1 records two unrefuted paid actions and executes a graph split on P2. A fresh branch revisit retrieves the leaf and LCA evidence with one factor per ID and zero additional gate queries. Witness 2 enumerates all 384 target actions and requires a unique feasible `LocalPatch:abs__read_shift2`, with the P2 and P5 projections independently matching the respective source branches. Witness 3 checks signed scope coverage and transitive revocation.

Stream metrics use the `oracle_opportunity_trajectory_only` protocol. `full_sig_novel_marginals_seen_steps` counts steps with novel feasible full signatures and previously seen marginals. `strict_unseen_p2_p5_pair_any_steps` requires at least one unseen feasible pair with both marginals seen. `strict_unseen_p2_p5_pair_all_steps` additionally requires every feasible pair to be unseen. Each step is scored before adding its feasible actions to history. `positives_mixed_bucket_rate` measures the fraction of positive examples in buckets containing both labels. The six G2-0 checks yield `G2_0_REPRESENTABILITY_AND_AUTHORITY_CLEARED` on success.

## 7. Native program G2-1 dual-mode qualification harness

The runner loads the frozen `aldd_v2_g2_1_manifest.json` beside its module and includes the SHA-256 of those exact bytes in each study result. The manifest specifies the cohort, arms, regimes, endpoints and decision thresholds.

**Models and controls.** The prospective primary candidate is `ALDD_DAG_LCAComputeOnly`. The four primary comparators are K7c, K7d, M10 and PositiveIntentBank. `ALDD_DAG` is the allocation ablation. K7b, Frozen_SignedPrior, both NoLearn order policies and independent K2 replay provide the additional controls.

The Bernoulli arms fit Newton–IRLS MAP and Laplace covariance on paid, unrefuted queries over the six public feature groups. Prediction integrates uncertainty with the MacKay approximation. Cavity evidence IDs for group $g$ are exactly the union of covering parents' evidence IDs minus the child's own IDs. The transferred prior is a diagonal empirical-Bayes approximation from the cavity fit's marginal variances and means. The outer specialist mixture uses Bernoulli log loss.

ALDD selects groups using semantic compatibility and Laplace marginal evidence. M10 compares a prior sharing all six groups with its anchor against an isolated prior on the same new branch data. A log marginal likelihood difference (isolated minus shared) at or below the frozen strip threshold creates or reuses a global LCA. A larger difference attaches the branch directly to Root. K7b fits exact-intent heads independently. `Frozen_SignedPrior_plus_C0` fixes the signed prior, fits the native policy on the offline archive and refits after each paid online query.

**Pairing, safety and costs.** All arms and both modes receive the same full 384-action priority permutation per world and step, filtered to surviving actions. The OriginalOrder policy selects by original catalog rank. Reset rebuilds both learner and C0 authority for each world. Continual retains paid evidence, learned structure and legal proof state. Both start each world with an empty native theory state.

The runner verifies certificate identity against each live pruning context, offline/online observation disjointness, clock progression, retention and cumulative stale refits. Each arm and mode has a separate exhaustive C0 gate audit. The per-block verifier cache includes the full batch, installed modules, obligations and action, including the private gate inputs. The timed trajectory uses the ordinary paid gate and the eight registered wall-cost fields.

The primary endpoint remains non-reused-step Solve@B. Supplementary cells report total exogenous steps, reused steps, ReuseRate and `J_all = (reused_steps + n_solved_steps) / total_exogenous_steps`. The mode summaries expose pooled counts and rates and equal-regime mean rates. A separate parity run compares every scored candidate. For the representation-cost ratio, both native DAG and independent K2 replay the same recorded structural edits, paid query positions and candidate matrices. The study separately reports live discovery-plus-fit divided by K2 replay and each timed arm's end-to-end wall cost.

**Confirmation and decisions.** Access to seeds 6000–6031 is sealed by default. An enabled confirmation request must specify all 32 distinct seeds, the six registered regimes in order, all ten timed arms, and six offline and six online worlds. Validation precedes world generation. A dev study carries `DEV_NONCONFIRMATORY_ONLY` at the top level with a separate diagnostic preview.

The formal evaluator first requires explicit zero values for all five safety counters and finite all-candidate parity error at most $10^{-10}$. A safety failure yields `STOP_SAFETY_FAILURE`. Missing or invalid paired tracks yield `INVALID_OR_INCOMPLETE_INPUT`. Formal inference requires 32 independent paired blocks. Individual primary Solve@B contrasts report two-sided Holm-adjusted p-values.

Statistical qualification requires the registered gains against all four primaries, positive reuse DiD against K7c and K7d, and T3 noninferiority against M10 and Frozen_SignedPrior. Computational qualification requires Solve@B noninferiority against all four, T3 noninferiority and upper cost ratio bounds below 0.80 on all four total-wall comparisons and matched K2 replay. After both qualification paths fail, `CLOSE_INDEPENDENT_ALDD_CLAIM` requires a total-wall ratio lower bound of at least 0.80 against at least one primary, together with either significant inferiority against any primary or a solve-difference upper bound below +0.02 against the primary with the highest mean Continual solve rate. Other complete results yield `INCONCLUSIVE_CLOSE_FIXED_BUDGET`.

| Regression | Contract |
| --- | --- |
| ALDD-G2-1-T1 through T6 | Seed seal, Bernoulli fit and cavity exclusion, independent K2 parity, mode isolation, all-arm dev execution and billing |
| ALDD-G2-1-T7 | Fail-closed safety and paired inputs, Holm adjustment and terminal predicates |
| ALDD-G2-1-T8 | Atomic failure and retry of queried and offline evidence across all three Bernoulli learner implementations |
| ALDD-G2-1-T9 | Cohort validation before generation, cumulative Reset counters and exhaustive C0 auditing across both modes and every arm |
| ALDD-G2-1-T10 | Global all-or-nothing pooling, shared catalog priority and per-world Reset authority |
| ALDD-G2-1-T11 | Matched discovery-free representation replay, fixed-denominator endpoints and manifest hash binding |
