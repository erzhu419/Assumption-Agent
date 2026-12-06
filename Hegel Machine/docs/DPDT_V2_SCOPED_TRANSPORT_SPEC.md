# Dual-Pivot Dialectical Tree v2 (DPDT v2): Scoped Bidirectional Knowledge Transport — Frozen Specification & Implementation Contract

**Date:** 2026-12-07  
**Branch:** `feat/dpdt-v2-scoped-transport` (branched cleanly off frozen Step-1 commit `8b4cfc328`)  
**Status:** FROZEN IMPLEMENTATION & FALSIFICATION CONTRACT (Pre-Gate 0 / Gate 0.5)  
**Audit Lineage:** Incorporates all 9 Pre-Code Conditions from ChatGPT `6 Pro (max)` (`CONDITIONAL_PASS`) and the full theoretical reconstruction from GPT-6.2 Extra High (`RECONSTRUCT_THEN_PROTOTYPE`).

---

## 1. Core Research Problem & Non-Negotiable Scope Boundaries

DPDT v2 does **not** claim unconditional $O(d)$ sample complexity, universal superiority of $d_{\text{strip}} = 1$ queries over group testing, or automatic promotion of empirical predicate relaxation into verified variable abstraction.

Instead, DPDT v2 formalizes **Scoped Bidirectional Knowledge Transport** inside `Hegel Machine` (`PhilosophicalForest` V16.6 + Step-1 `CertifiedRefutationScreener`):

> Given a continual stream of related task scopes where rules are initially discovered inside accidental discovery contexts ($c_0$), how can a system learn **when** a rule holds ($\mathcal{D}_h^\star$), **which directional knowledge relations** (positive feasibility transport vs. negative infeasibility transport) generalize across scopes vs. fail on local exceptions, **when** current evidence is insufficient or unidentifiable under current probe access, and **how** to choose high-value probes while strictly preserving `C0` proof-checked refutation soundness?

### Three-Level Pivot Taxonomy
A **Pivot** is any typed witness that alters the system's knowledge of applicability conditions, transport relations, or representational adequacy:
1. **Level 1 — Boundary Pivot**: Eliminates inconsistent hypotheses or resolves missing interaction corners within a fixed hypothesis family $\mathcal{H}_v$.
2. **Level 2 — Transport Pivot**: Witness $p = (s, t, x, T_e(x), y_s, y_t, e, \text{scope}, \text{provenance})$ supporting or refuting a directional cross-scope relation $e$ (`Positive Transport` vs `Negative Transport`).
3. **Level 3 — Representation Pivot**: Deterministic contradiction $\Phi(x^+) = \Phi(x^-)$ with $F(x^+) \neq F(x^-)$ (under verified observation, label, and contract alignment), proving $\nexists g : F = g \circ \Phi$ and triggering explicit `MODEL_INADEQUATE` / representation revision.

---

## 2. Typed Semantics, Quantifiers, and Five Core Data Objects

### 2.1 Explicit Label & Evidence Quantifiers (Fixes P0-1 / P0-3)
Every observation MUST declare its exact learning target and evidence quantifier so single failed executions, candidate-family infeasibility, and universal predicate necessity are never conflated:

- `label_target` $\in$ `{"fixed_execution_success", "candidate_exists_success", "policy_success_probability"}`
- `evidence_kind` $\in$ `{`
  - `"positive_execution_witness"` (establishes $V_C(s, \mathrm{Exec}(a, \theta_0)) = 1$, hence existential $F(s, C, a) = 1$),
  - `"negative_execution_witness"` (establishes failure at a single $\theta_0$ ONLY; **never** implies $F(s, C, a) = 0$),
  - `"exhaustive_candidate_failure"` (establishes $F(s, C, a) = 0$ over finite enumerated $\Theta_a$),
  - `"checked_universal_refutation"` (`C0` proof via `CertifiedRefutationScreener`: $\forall \theta \in \Theta_a,\, V_C(s, \mathrm{Exec}(a, \theta)) = 0$),
  - `"checked_region_implication"` (explicitly quantified scope theorem $\forall x \in D,\, \text{antecedent}(x) \implies \text{consequent}(x)$)
  `}`

### 2.2 Five Core Schema Objects
1. **`EvidenceRecord`** *(Global deduplicated evidence ledger — enforces G0-5)*:
   - `evidence_id` (globally unique), `source_group_id`, `scope_key`, `contract_digest`, `observation_digest`, `basis_version`, `learning_target`, `evidence_kind`, `x_key`, `predicate_values` (`TRUE | FALSE | UNKNOWN`), `observed_result`, `proof_ref | None`, `dependency_refs`.
   - **No Double-Counting Invariant (`G0-5`)**: Multiple nodes or relations may cite the same `evidence_id`, but joint likelihoods multiply each unique `evidence_id` at most **once**.
2. **`ScopeKnowledgeState`** *(Node empirical/version-space state — enforces G0-1, G0-4)*:
   - `node_id`, `scope_key`, `model_epoch`, `hypothesis_family`, `model_assumptions`, `inference_exactness` (`"exact" | "bounded_committee"`).
   - **Complete Inferential State**:
     - For realizable conjunctions: `positive_constraints` ($B_t = \bigcap_{i: y_i = 1} T(x_i)$) AND **`negative_joint_clauses`** ($E_i = B_t \cap \{j : \phi_j(x_i) = \text{FALSE}\}$ for each negative observation).
     - For general finite/interacting families (e.g., `W3` missing-corner $\neg x_1 \lor x_2$ or `W1–W2` hierarchical sharing): explicit joint hypothesis belief $\Pi_v(h)$ over $\mathcal{H}_v$ with full-support working likelihood $\tilde{p}_h(y \mid x) \in \{\epsilon_0, 1 - \epsilon_0\}$ when $\eta > 0$.
   - **Derived Read-Only Summaries**: `derived_predicate_status` (`locked`, `unpivoted`, `stripped`), `empirical_relaxations` (strictly distinct from `ScaleMap.verified_scale_discards`!), `proposed_guards` (never auto-locked!), `contradiction_state` (`"OK" | "MODEL_INADEQUATE" | "CONTRADICTORY_EVIDENCE"`).
3. **`TransportRelation`** *(Directional cross-scope knowledge edge — enforces G0-3)*:
   - `relation_id`, `source_scope`, `target_scope`, `semantic_map` ($T_e: D_e \subseteq D_s \to D_t$), `applicability_scope`, `observation_compatibility`, `contract_compatibility`.
   - **Strictly Directional Statuses**:
     - `positive_transport_status` for $\forall x \in D_e,\; F_s(x) \le F_t(T_e(x))$
     - `negative_transport_status` for $\forall x \in D_e,\; F_t(T_e(x)) \le F_s(x)$
     - Status values: `"UNVERIFIED" | "EMPIRICALLY_SUPPORTED" | "CERTIFIED" | "REFUTED" | "STALE"`.
   - `empirical_sharing_state`, `positive_witness_refs`, `negative_witness_refs`, `checked_implication_refs`, `transitive_dependencies`, `revision_epoch`.
4. **`ProbeObligation`** *(Active acquisition / challenge descriptor)*:
   - `obligation_id`, `scope_key`, `probe_action`, `challenged_claim_or_relation`, `competing_explanations`, `expected_usage_risk_reduction`, `generation_cost`, `verification_cost`, `reachable`, `unresolved_reason`.
5. **`CertifiedJudgment`** *(Independent Layer-1 safety object — enforces G0-6, G0-7)*:
   - `proposition`, `quantifier`, `actual_contract_digest`, `candidate_digest`, `parameter_domain_digest`, `scope_key`, `proof_ref`, `transitive_dependency_refs`, `authorization_epoch`.
   - **Zero Empirical Forgery Invariant (`G0-7`)**: Empirical components (`ScopeKnowledgeState`, `TransportRelation`, `ProbeObligation`) have zero write path into `CertifiedJudgment` or `ScaleMap.verified_scale_discards`.

---

## 3. Exact Mathematical Definitions & Invariants

### 3.1 Proposition 1A′ — Exact Noiseless Conditioning & Joint CNF Envelopes (`G0-1`)
For a finite hypothesis class $\mathcal{H}_v$ with strictly positive prior $\pi_0(h) > 0$, complete Boolean observations, and nonempty version space $\mathcal{V}_t = \{h \in \mathcal{H}_v : \forall i \le t,\; f_h(x_i) = y_i\} \neq \varnothing$:
- At $\eta = 0$ (and the $\eta \downarrow 0$ limit), $\pi_{t,0}(h) \propto \pi_0(h)\,\mathbb{I}[h \in \mathcal{V}_t]$, with exact inner/outer input sets:
  $$S_t^{\mathrm{VS}} = \bigcap_{h \in \mathcal{V}_t} F_h = \{x : q_{t,0}(x) = 1\}, \qquad G_t^{\mathrm{VS}} = \bigcup_{h \in \mathcal{V}_t} F_h = \{x : q_{t,0}(x) > 0\}.$$
- For monotone conjunctions with complete observations and no empty clause $E_i$:
  $$S_t(x) = \bigwedge_{j \in B_t} \phi_j(x), \qquad G_t(x) = \bigwedge_{i : y_i = 0} \left(\bigvee_{j \in E_i} \phi_j(x)\right).$$
- If $\mathcal{V}_t = \varnothing$ (or any $E_i = \varnothing$), enter explicit `MODEL_INADEQUATE` / `CONTRADICTORY_EVIDENCE` state; never evaluate empty intersections/unions as valid operational boundaries (`G0-4`).
- Under partial observations (`UNKNOWN` predicates), evaluate conservative completion bounds over permissible completions $\mathcal{C}(x)$:
  $$q^-(x) = \inf_{z \in \mathcal{C}(x)} q(z), \qquad q^+(x) = \sup_{z \in \mathcal{C}(x)} q(z).$$
- Under noise $\eta \in (0, 1/2)$, $\mathrm{supp}(\pi_{t,\eta}) = \mathcal{H}_v$; use full-support working likelihood $\tilde{p}_h(y \mid x) \in \{\epsilon_0, 1 - \epsilon_0\}$, distinguish clean feasibility $q_t(x)$ from observed-label probability $\eta + (1 - 2\eta) q_t(x)$, and compute exact KL updates $D_{\mathrm{KL}}(\pi_{t+1} \| \pi_t) = \mathbb{E}_{\pi_{t+1}}[\log L_y(H)] - \log \mathbb{E}_{\pi_t}[L_y(H)]$.

### 3.2 Directional Knowledge Transport & Hierarchical Sharing (`G0-3`)
- **Positive Transport** ($F_s(x) \le F_t(T_e(x))$): holds if a witness lift $L_e$ transforms any valid source witness $\theta \in \Theta_s(x)$ into a valid target witness $L_e(\theta) \in \Theta_t(T_e(x))$. A confirmed observation $(y_s=1, y_t=0)$ refutes positive transport.
- **Negative Transport** ($F_t(T_e(x)) \le F_s(x)$): requires excluding new target success paths (e.g., reverse witness projection). A confirmed observation $(y_s=0, y_t=1)$ refutes negative transport.
- **Cross-Task Hierarchical Sharing Model (Empirical Layer for Multi-Task Conjunctions)**:
  For scope $s \in \mathcal{S}$ grouped in shared family $g$ and predicate $j \in \{1,\dots,d\}$:
  $$N_{sj} = \begin{cases} Z_{gj}, & M_{sj} = 1 \\ U_{sj}, & M_{sj} = 0 \end{cases}, \qquad f_s(x) = \bigwedge_{j : N_{sj} = 1} \phi_{sj}(x).$$
  Joint Bayesian inference updates $\Pi(Z, M, U \mid \mathcal{E})$ over unique `evidence_id` records:
  - True sharing (`W1`): evidence in tasks $A, B, C$ concentrates $Z_{gj}$, slashing verification queries on task $D$ from $m(d+k)$ toward $d + mk$ ($\Delta N = (m-1)d$).
  - Local exception (`W2`): a contradiction in task $D$ lowers $P(M_{Dj}=1 \mid \mathcal{E})$ and activates private $U_{Dj}$ **without** corrupting $Z_{gj}$ or source tasks $A, B, C$!

### 3.3 Usage-Domain Relative Pivot Completeness (`G0-4`, `W5`)
Define use-equivalence $h \sim_{\mathrm{use}} g \iff \forall x \in D_v^{\mathrm{use}},\; f_h(x) = f_g(x)$.
- **Node Decision Ambiguity** (replaces non-monotone entropy ratio and gameable predicate count):
  $$A_v := \int_{D_v^{\mathrm{use}}} \mathbb{I}\!\left[\exists h, g \in \mathcal{V}_v : f_h(x) \neq f_g(x)\right] d\mu_v(x)$$
  (or posterior disagreement rate $\int_{D_v^{\mathrm{use}}} \mathbb{I}[\delta < q_v(x) < 1 - \delta]\,d\mu_v(x)$ in soft committee mode). Under fixed realizable $\mathcal{V}_{t+1} \subseteq \mathcal{V}_t$, $A_{t+1} \le A_t$ monotonically.
- **Forest Weighted Ambiguity**: $A_{\mathrm{forest}} = \sum_v w_v A_v$ ($\sum_v w_v = 1$, $w_v$ predeclared by reuse frequency / downstream risk).
- **Access Identifiability Diagnostic (`W5`)**: If $\exists h, g \in \mathcal{V}_v$ such that $h \not\sim_{\mathrm{use}} g$ yet $\forall q \in Q_{\mathrm{reachable}},\; f_h(q) = f_g(q)$, report explicit status `UNIDENTIFIABLE_UNDER_CURRENT_ACCESS`.

### 3.4 `PivotScore_v2`: Expected Usage-Risk Reduction + Executable Probe Graph + 3-Mode Non-Starving Probing
- **Decision Usage Risk (Strictly Proper Brier/Log-Loss Repair from Gate 0.5)**:
  $$\mathcal{L}_{\text{Brier}}(\Pi) = \sum_{s \in \mathcal{S}} w_s \int q_s(x)(1 - q_s(x))\, d\mu_s(x)$$
  *(Gate-0.5 empirical finding: piecewise-linear 0–1 Bayes risk $\min\{c_{\mathrm{FP}}(1 - q_s), c_{\mathrm{FN}} q_s\}$ suffers myopic 1-step VoI zero-gradient plateaus whenever a single query cannot flip $q_s(x)$ across `0.5`, stalling `Independent + Utility` at `96.88%` vs `100%` for strictly concave Brier Usage Risk!)*
- **Executable Probe Graph** $\mathcal{G}_s = (X_s, E_s)$ with shortest-path reachability + generation + verification cost $C(a)$ ($+\infty$ if unreachable).
- **Acquisition Score** (NO heuristic $d_{\text{strip}}$ penalty; cost-sensitive BALD $\frac{I(H; Y_a \mid \mathcal{E})}{C(a)}$ is the mandatory baseline comparator):
  $$\mathrm{PivotScore}_{v2}(a) = \frac{\mathcal{L}(\Pi_t) - \mathbb{E}_{Y_a}\!\left[\mathcal{L}(\Pi_{t+1}^{Y_a})\right]}{C(a)}.$$
- **3-Mode Non-Starving Policy** (fixes credible-band starvation under high-confidence spikes):
  $$P_t(a) = (1 - \epsilon_t - \zeta_t) P_t^{\mathrm{utility}}(a) + \epsilon_t P_t^{\mathrm{explore}}(a) + \zeta_t P_t^{\mathrm{challenge}}(a)$$
  where:
  - `Utility` maximizes $\mathrm{PivotScore}_{v2}(a)$ over all reachable unrefuted candidates;
  - `Explore` maintains nonzero support over reachable unrefuted candidates ($G_v^{\text{cert}}$);
  - `Challenge` explicitly targets **high-confidence claims/relations lacking out-of-discovery-context witness coverage** (breaking conservative spikes like the villager's well water and testing optimistic uniformity like raw meat).

### 3.5 Proof-Preservation Firewall Theorem (`G0-6`, `G0-7`)
1. Every actual Tier-4 hard pruning event passes through `CertifiedRefutationScreener` (`C0`) evaluated on the current actual state, contract, candidate, parameter domain, and scope.
2. Empirical components (`ScopeKnowledgeState`, `TransportRelation`, `ProbeObligation`) cannot mutate trusted contracts or mint `CertifiedJudgment` / `verified_scale_discards`.
3. Any transported negative refutation must either be re-verified on the target contract or backed by a `CERTIFIED` negative transport implication bound to all transitive dependency versions.
4. Cached proofs bind transitive dependency digests and revalidate version consistency at pruning commit time (`G0-6`).
$\implies$ Arbitrary empirical learning, ranking, transfer, or revision preserves `C0` (`0` certified false exclusions).

---

## 4. Staged Verification & Falsification Protocol

### Stage 1 — Gate 0: Exhaustive Math & Architectural Invariants (`G0-1` .. `G0-8`)
All 8 gates are hard pass/fail prerequisites:
- **`G0-1`**: Joint evidence exactness ($S_t^{\mathrm{DPDT}} = S_t^{\mathrm{exact}}$, $G_t^{\mathrm{DPDT}} = G_t^{\mathrm{exact}}$ via brute-force enumeration over small Boolean classes, including multibit negatives like `(1,1)->1, (0,0)->0`).
- **`G0-2`**: Label quantifier isolation (failed single execution never upgrades to `exhaustive_candidate_failure` / `checked_universal_refutation`).
- **`G0-3`**: Directional transport enforcement (positive vs negative transport verified independently; refuting one never illegally flips or validates the other).
- **`G0-4`**: Empty version space / model inadequacy (`MODEL_INADEQUATE` triggered on contradiction; `proposed_guards` never auto-locked).
- **`G0-5`**: Global `evidence_id` deduplication (citing 1 witness across 5 nodes yields identical posterior to 1 observation, zero likelihood inflation).
- **`G0-6`**: Transitive version invalidation (contract/scope/parent mutation invalidates downstream cached proofs before pruning commit).
- **`G0-7`**: Strict permission firewall (`empirical_relaxations` never sets `verified_scale_discards`; empirical belief never mints `CertifiedJudgment`).
- **`G0-8`**: Exact `Tree` vs `Flat-Equivalent` replay identity ($q_{\mathrm{Tree}}(x) = q_{\mathrm{Flat}}(x)$ and $a_{\mathrm{Tree}}^\star = a_{\mathrm{Flat}}^\star$ bit-for-bit under identical evidence stream, tie-breaking, and exact inference).

### Stage 2 — Gate 0.5: Six Minimal Mechanism Kill-Screens (`W1`–`W6`)
| World | Design | Kill Condition / Pass Criterion |
| :--- | :--- | :--- |
| **`W1` True Sharing** | Tasks $A, B, C, D$ share invariant core $Z$ with differing accidental discovery contexts & private attributes | `Scoped Transfer` strictly reduces task-$D$ probes vs `Independent Scoped`, matching theoretical sharing savings |
| **`W2` False Sharing (Veto Test)** | Identical source histories $A, B, C$ as `W1`, but target task $D$ has a critical local exception ($M_{Dj}=0$) | Must isolate exception in $D$ rapidly with zero corruption of source tasks $A,B,C$ and low negative-transfer regret |
| **`W3` Missing Corner** | Positives `(1,1,1)`, `(1,0,1)`, `(1,0,0)` compatible with both $h_1 = P$ and $h_2 = P \land (\neg E \lor W)$ | Retains both hypotheses prior to query, selects corner `(1,1,0)`, revises cleanly on `(1,1,0) -> -` while preserving all 3 positives |
| **`W4` Sparse Group Testing** | $d = 16$, single necessary attribute, under 3 probe-graph regimes: (a) unrestricted, (b) local-only, (c) costed multibit | Unrestricted cost-aware BALD/Utility achieves $\approx \log_2 d$ ($\ll d-1$ singleton); costed/local regimes adapt automatically via graph cost $C(a)$ without heuristic $d_{\text{strip}}$ hack |
| **`W5` Unidentifiable Access** | Reachable probes $Q = \{(0,0), (1,1)\}$, hypotheses $h_1 = x_1, h_2 = x_2$, use-point `(1,0)` | Explicitly outputs `UNIDENTIFIABLE_UNDER_CURRENT_ACCESS` with nonzero $A_v$; resolves immediately once probe access expands |
| **`W6` `prog` Directional Transport + Drift** | Real `prog` integer/parity/nonneg contracts: $C_{\text{weak}}=\{\text{parity}\}$, $C_{\text{strict}}=\{\text{parity},\text{nonneg}\}$, AST rewrite $x \mapsto x + 2k$, mid-stream contract drift | Permits `strict+ -> weak+` and `weak- -> strict-`, blocks illicit reverse transports, achieves `0` certified conflicts, and invalidates stale edges/proofs immediately on drift |

### Stage 3 — Qualification (`prog` Reconstructed $2\times 2$ + Strong Controls)
Only after Gate 0 (`8/8`) and Gate 0.5 (`W1–W6`) pass:
- Core $2\times 2$: `Independent Scoped` vs `Scoped Mechanism Transfer` $\times$ `Cost-Sensitive BALD` vs `Expected Usage-Risk Reduction (Utility)` (+ `Transfer + Local Utility`, `Full_NormReg`, `S_SignedPrior`, and `Flat-Equivalent` incremental-maintenance cost benchmark).
- Primary endpoint: Held-out task success under matched total wall/CPU budget ($C_{\mathrm{gen}} + C_{\mathrm{pred}} + C_{\mathrm{inf}} + C_{\mathrm{trans}} + C_{\mathrm{rev}} + C_{\mathrm{verif}}$).
