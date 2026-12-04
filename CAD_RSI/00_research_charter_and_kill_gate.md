# Research Charter & Minimal Kill-Gate Specification (v1.0)

**Working Title**: *Constructive–Admissibility Duality for Recursive Scientific Discovery: Bidirectional Evolution of Human Scientific Knowledge and Living Theory Trees*  
**Chinese Working Title**: 《递归科学发现中的构造–可容许性对偶：人类科学理论与经验驱动的活体理论树双向演化》  
**Branch / Isolation**: `paper2/constructive-admissibility-rsi` under `.worktrees/cad-rsi-paper2/CAD_RSI/` (strictly isolated from frozen Paper 1 `Hegel Machine` U4 on `exp/hegel-u4-perf-t2400`).  
**Web Review Thread**: `hegel-next-gen-gpt` (ChatGPT Web `6 Pro` Max, 3 completed pre-build collision rounds).

---

## 1. Intellectual Lineage & First-Principles Origin

This project synthesizes two independent research threads developed by the author:

1. **From `Hegel Machine` U4 (Paper 1)**:
   - Established that a living, lineage-tracked theory tree $\mathcal{H}_t = (V_t, E_t, \mathcal{C}_t, \mathcal{W}_t, \mathcal{D}_t)$ with dialectical revision (Negation / Preservation / Elevation) outperforms flat memory ($\Delta U = +0.2416$, 24/24 lineages, $p = 1.19 \times 10^{-7}$).
   - **Boundary**: U4 primarily tests *data-to-tree* induction and simulated cross-environment transfer. It does not address how established human scientific theories and paradigm-shift histories act as first-class, fallible, scope-conditioned, bidirectionally revisable objects inside an RSI system.
2. **From `KG_op` (`SC-OLH-KG` & `Bidirectional_Meta_Pruner`)**:
   - Introduced the **Stalactite–Stalagmite (钟乳石–石笋)** bidirectional search geometry: top-down exclusion ($R(C)$) meeting bottom-up construction ($Q(\cdot \mid C)$).
   - **Critical Empirical Discipline (Study 1 & Study 2)**: 11,520 pre-registered runs falsified the naive assumption that dynamic bidirectional coupling always wins; Study 2 ($p = 2.67 \times 10^{-20}$) instead revealed **structural regime dependence** (localization wins in predictable regimes, retrieval/warm-start wins in high-uncertainty regimes) and the necessity of **four separate guarantee accounts** (`Retention / Discovery / Certification / Recovery`) plus **physically isolated baseline budget $B_0 = \lfloor \eta_B B \rfloor$**.
   - **Qualitative Leap in `CAD_RSI`**: In OR, problem physics constraints are fixed ground truth; in scientific RSI, **the constraints themselves are fallible human theories** that must be diagnosed, scoped, preserved on valid subdomains $\Omega_{\mathrm{in}}$, negated on falsified subdomains $\Omega_{\mathrm{out}}$, and elevated into higher-order laws.

### Dual-Model Collision Settlements (3 Rounds with ChatGPT `6 Pro`)

1. **Rejected Naive "Meta-Duality"**: Single-axis *"low purity $\to$ constraints, high purity $\to$ objective"* is **falsified** by three counterexamples (corrupted outliers break hard constraints; high-precision theorems like $x^2+y^2 \ge 0$ exclude without identifying an objective; abundant structured noisy comparisons can recover utility $U_\theta$).
2. **Adopted 3D Information Quality Model**: Every evidence/knowledge source is characterized by three orthogonal properties (never naively multiplied into one scalar):
   - $q_{\mathrm{sel}} \in [0, 1]$: **Selection / Optimality Information** (does it reveal what is optimal/preferred?);
   - $q_{\mathrm{fid}} \in [0, 1]$: **Measurement / Epistemic Fidelity** (noise variance, outlier contamination, bias);
   - $q_{\mathrm{id}} \in [0, 1]$: **Structural Identifiability** (regime coverage / ability to separate competing mechanisms).
3. **Separated Shadow Price $\lambda_k$ from Epistemic Validity $z_k(\Omega)$**: Bounded dual multipliers $\lambda_k$ saturate rather than releasing bad priors. Optimization shadow price $\lambda_k$ serves ONLY as a Stage-1 tension alarm; actual theory adoption/release is governed by a scope-conditioned epistemic validity state $z_k(\Omega) \in \{\text{Applicable}, \text{Inapplicable}, \text{Unknown}\}$ with posterior $P(z_k(\Omega)=1 \mid \mathcal{D}_{1:t})$ updated **strictly from independent real observations** (never from theory-generated synthetic data).
4. **Honest Literature Positioning**: Cannot claim "first to combine human scientific knowledge with RSI" given **Inventa (2026)**, **THEORIZER (ACL 2026)**, **AI-Descartes (2023)**, **AI Feynman (2020)**, and **Google AI Co-Scientist (2026)**. True differentiation:
   - Structured bidirectional operators $\mathfrak{G}_t = (\mathcal{G}_t^\downarrow, \mathcal{G}_t^\uparrow, \pi_t)$ over a single living theory tree;
   - **Layer 1 (Inverse Theory Grammar)** + **Layer 2 (Expert Dialectical Revision Trajectories)** tested against strict **Anti-Memorization Gates A/B/C**;
   - Joint $(M, z)$ active experimentation + 3-stage conflict diagnosis + scope-splitting Hegelian Aufhebung with physically isolated $B_0$ recovery.

---

## 2. Formal Bi-Level Mathematical Architecture (v1.0 Minimal Core)

### 2.1 Operators & Derived Views on Living Theory Tree $\mathcal{H}_t$

Rather than building a parallel tree, we define two coupled operator views over $\mathcal{H}_t = (V_t, E_t, \mathcal{C}_t, \mathcal{W}_t, \mathcal{D}_t)$:
- **Constructive Distribution (Stalagmite)**: $Q_t^{\mathrm{seed}} = (1-\epsilon) Q_{\mathrm{expert}}(\mathcal{G}_t^\uparrow) + \epsilon Q_{\mathrm{explore}}$ with strictly positive exploration support everywhere on finite active candidate space $\mathcal{H}_t$.
- **Scoped Admissibility Constraints (Stalactite)**: Non-negative violation functionals $g_{k,t}(h; \Omega_k) \ge 0$ (no signed-residual cancellation!) indexed by external theories $k = 1, \dots, K$ and scope partition $\Omega = \bigcup_{j=1}^J \Omega_j$.

### 2.2 Inner Level: Constrained Variational / Gibbs Optimization

Given an active validity configuration $z \in \{0,1\}^{K \times J}$ (where $z_{k,j}=1$ activates theory $k$ on scope $\Omega_j$):

$$Q_t^\star(\cdot \mid z) = \arg\min_{Q \in \Delta(\mathcal{H}_t)} \; \mathbb{E}_Q\big[\mathcal{L}_t(h; \mathcal{D}_{\mathrm{real}})\big] + \beta_t D_{\mathrm{KL}}\!\big(Q \,\|\, Q_t^{\mathrm{seed}}\big) \quad \text{s.t. } \mathbb{E}_Q\big[g_{k,t}(h; \Omega_j)\big] \le \epsilon_{k,j,t}, \;\; \forall (k,j): z_{k,j}=1$$

- Whenever feasible on finite $\mathcal{H}_t$ with $Q_t^{\mathrm{seed}} > 0$ and $\beta_t > 0$, the strictly convex KL term guarantees a unique Gibbs solution $Q_t^\star(h \mid z, \lambda) \propto Q_t^{\mathrm{seed}}(h)\exp\!\left(-\frac{1}{\beta_t}\big[\mathcal{L}_t(h) + \sum_{z_{k,j}=1}\lambda_{k,j} g_{k,t}(h;\Omega_j)\big]\right)$ with optimal shadow prices $\lambda_{k,j}^\star \ge 0$.
- **Dual-Layer $B_0$ Recovery Protection** (rejecting probability-only internalization):
  1. *Model-level floor*: $P_t(z = \mathbf{0}) \ge \eta_0 > 0$, where $Q_t^0 = \arg\min_Q \mathbb{E}_Q[\mathcal{L}_t] + \beta_t D_{\mathrm{KL}}(Q \| Q_t^{\mathrm{explore}})$;
  2. *Resource-level physical isolation*: Reserve $B_0 = \lfloor \eta_B B \rfloor$ dedicated observations/evaluations strictly for the unconstrained branch with isolated state and evidence ledger;
  3. *Verified outcome comparison*: Compare constrained vs. unconstrained winners only after independent validation.

### 2.3 Outer Level: Joint Active Experimentation, 3-Stage Diagnosis & Aufhebung

1. **Myopic Joint Information-Cost Acquisition**:
   $$x_t^\star = \arg\max_{x \in \mathcal{X}_{\mathrm{safe}}} \frac{I\big((M, z);\; Y_x \mid \mathcal{D}_t\big)}{c_{\mathrm{exp}}(x)}$$
   - Log $I(M; Y_x \mid \mathcal{D}_t)$, $I(z; Y_x \mid \mathcal{D}_t)$, and $I((M, z); Y_x \mid \mathcal{D}_t)$ separately to guard against double-counting.
   - $\mathcal{X}_{\mathrm{safe}}$ is determined ONLY by independently confirmed safety bounds, NEVER by unverified candidate theories.
   - **Strict Provenance Law**: `THEORY_SIMULATION` data is permitted ONLY for planning/disagreement prediction, NEVER for empirical likelihood $\mathcal{L}_t$ or validity update $P(z \mid \mathcal{D}_{1:t})$.
2. **Three-Stage Conflict Resolution**:
   - **Stage 1 (Tension Alarm)**: Persistent empirical residual beyond noise floor AND elevated shadow price $\lambda_{k,j}^\star$ trigger investigation (never immediate refutation).
   - **Stage 2 (5-Cause Diagnosis)**: Sequentially rule out (a) implementation error, (b) variable/role mapping error, (c) measurement bias/outliers, (d) scope exceedance vs. (e) genuine refutation.
   - **Stage 3 (Sequential Validity Update & Hegelian Aufhebung)**: On each scope tile $\Omega_j$, run a sequential log-likelihood ratio / e-process test with multiplicity-controlled $\sum_{k,j} \alpha_{k,j} \le \alpha_{\mathrm{total}}$:
     - **Preservation**: Retain $z_{k,j}=1$ on $\Omega_{\mathrm{in}} = \bigcup_{j:\text{retain}}\Omega_j$;
     - **Negation**: Release constraint ($z_{k,j}=0$) on $\Omega_{\mathrm{out}} = \bigcup_{j:\text{reject}}\Omega_j$;
     - **Elevation**: Propose higher-order composite mechanism explaining BOTH $\Omega_{\mathrm{in}}$ and $\Omega_{\mathrm{out}}$, verified on held-out evidence.
3. **Interpretable Meta-Scheduler $\pi_t$ (v1)**:
   Estimate unit-cost marginal held-out information gains $(S_t^\uparrow, S_t^\downarrow, S_t^{\leftrightarrow})$ and select:
   $$\pi_t = \begin{cases} \uparrow, & S_t^\uparrow > S_t^\downarrow + \delta \\ \downarrow, & S_t^\downarrow > S_t^\uparrow + \delta \\ \leftrightarrow, & S_t^{\leftrightarrow} > \max(S_t^\uparrow, S_t^\downarrow) + \delta \\ \text{abstain}, & \text{insufficient evidence} \end{cases}$$

### 2.4 Core Theorem Prototypes (Basic Correctness Contracts)

- **Theorem 1 (Exploration Retention Under Arbitrary Bad Priors — Anti-Closure)**: With physically isolated $B_0$ exploration having conditional discovery-and-validation floor $\eta p_0 r_0 > 0$, $P(\text{No Validated Discovery by } N) \le (1-\eta p_0 r_0)^N \le e^{-N \eta p_0 r_0}$.
- **Theorem 2 (Sequential Scoped Falsification & Preservation — Anti-Rigidity)**: Under multiplicity-controlled sequential SPRT / e-process testing across $\Omega = \bigcup_{j=1}^J \Omega_j$ with KL separation $\Delta > 0$, false revision on valid scopes is bounded by $\alpha_{\mathrm{total}}$ while local invalidity on $\Omega_{\mathrm{out}}$ is detected in expected observations $O(\log(1/\alpha_{k,j})/\Delta)$, preserving $\Omega_{\mathrm{in}}$.
- *(Static $\kappa/\rho$ density gain from `KG_op` Electronic Companion Prop. 1 is retained ONLY as a single-round diagnostic reference, not claimed as a general adaptive theorem.)*

---

## 3. One-Week Minimal Kill-Gate Experimental Design

### 3.1 Three Deterministic Ground-Truth Microworlds

All ground truths are defined by deterministic Python simulators (zero LLM memorization ground truth):
1. **World A — Dynamics & Dissipation**: Base $\dot{x}=v,\; \dot{v}=-\omega^2 x - \gamma v$; regimes/hidden mechanisms add nonlinear cubic restoring ($-\alpha x^3$), quadratic drag ($-\beta v|v|$), external harmonic forcing ($A\cos(\Omega_d t)$), and regime-dependent damping switches across scope tiles $\Omega_1$ (small amplitude / low velocity), $\Omega_2$ (high velocity), $\Omega_3$ (large displacement / driven).
2. **World B — Equation of State & Interaction**: Base Ideal Gas $P = nRT/V$; hidden mechanisms include van der Waals excluded volume & attraction $P = \frac{nRT}{V-nb} - \frac{an^2}{V^2}$, third-order virial correction, and counterfactual repulsive-high-density / modified-scaling worlds across $\Omega_1$ (low density / high $T$), $\Omega_2$ (moderate density), $\Omega_3$ (high density / near-condensation).
3. **World C — Growth, Saturation & Feedback**: Base Logistic $\dot{x} = rx(1 - x/K)$; hidden mechanisms include Allee threshold $(x/A - 1)$, nonlinear saturation $(1 - (x/K)^\theta)$, seasonal/time-varying capacity $K(t)$, and external harvesting/shock across $\Omega_1$ (mid-density), $\Omega_2$ (low-density near Allee threshold), $\Omega_3$ (high-density / time-forced).

### 3.2 Orthogonal 3D Data Matrix & Prior Quality Matrix

- **4 Orthogonal Fidelity × Selectivity Conditions** (plus explicit Identifiability $q_{\mathrm{id}}$ sweep via scope coverage):
  - `HH`: High $q_{\mathrm{fid}}$, High $q_{\mathrm{sel}}$;
  - `HL`: High $q_{\mathrm{fid}}$, Low $q_{\mathrm{sel}}$ (clean but non-optimal/mixed trajectories);
  - `LH`: Low $q_{\mathrm{fid}}$, High $q_{\mathrm{sel}}$ (noisy/biased expert samples);
  - `LL`: Low $q_{\mathrm{fid}}$, Low $q_{\mathrm{sel}}$ (noisy chaotic data with outliers).
- **5 Prior Qualities**: `CORRECT_IN_SCOPE`, `CORRECT_OUT_OF_SCOPE`, `WRONG_PLAUSIBLE`, `OUTDATED`, `INCOMPLETE`.

### 3.3 Seven Strictly Equal-Budget Arms

Every arm receives the **exact same `BudgetLedger`** (`max_obs_budget`, `max_candidate_evals`, `max_verification_calls`, with hard cap enforcement):
- `A_PURE_DATA`: Pure data-driven U4-style inductive search;
- `B_FORMULA_RAG`: Surface textbook formula retrieval + fitting;
- `C_STATIC_CONSTRAINTS`: Top-down human constraints only (no release/Aufhebung);
- `D_EXPERT_GRAMMAR`: Layer 1 constructive structural grammar only;
- `E_EXPERT_TRAJECTORY`: Layer 2 dialectical revision policy only;
- `F_FULL_BIDIRECTIONAL`: Full CAD-RSI (inner Gibbs + dual-layer $B_0$ + joint $(M,z)$ MI acquisition + 3-stage diagnosis & SPRT/e-process Aufhebung + Layer 1 + Layer 2 + meta-scheduler $\pi_t$);
- `F_MINUS_TRAJECTORY`: Full CAD-RSI **without** Layer 2 trajectory policy (isolating exact Layer 2 marginal gain).

### 3.4 Three Pre-Registered Anti-Memorization Gates

- **Gate A (`GATE_A_FORMULA_STRIPPED`)**: Strip all formula names, scientist names, and exact equations; pass only anonymized variable roles, structural primitives, scope templates, and abstract invariants.
- **Gate B (`GATE_B_COUNTERFACTUAL_HISTORY`)**: Flip the true world's anomaly outcome relative to textbook history (e.g., high-density regime stays linear or shifts sign); test whether `E` and `F` adapt their revision operator rather than blindly replaying historical transitions.
- **Gate C (`GATE_C_UNSEEN_COMPOSITION`)**: Construct test ground truths combining 3 mechanism primitives that NEVER co-occurred in training/expert libraries; test compositional generalization.

### 3.5 Four Hard Quantitative Kill Gates (Go / Kill Decision Rules)

1. **Kill Gate 1 (No Independent Bidirectional Gain)**: Under equal total budget, if `F_FULL_BIDIRECTIONAL` fails to improve cost-adjusted validated discovery over the **best single-sided baseline** (`max(A, B, C, D, E)`) by at least `+10%` with paired bootstrap 95% CI excluding `0` in at least the complementary phase regimes, **STOP claiming general bidirectional synergy** (either kill or pivot strictly to regime-conditioned discovery).
2. **Kill Gate 2 (Bad-Prior Rejection Failure)**: Under `WRONG_PLAUSIBLE`, `OUTDATED`, and `CORRECT_OUT_OF_SCOPE` priors, if `F_FULL_BIDIRECTIONAL` does not achieve significantly higher `prior_rejection_recall` than `C_STATIC_CONSTRAINTS` AND maintain `retention_good_theory` / `recovery_under_bad_prior` (no collapse), **KILL dynamic revision claims**.
3. **Kill Gate 3 (Grammar = Memorization)**: Under Gate A (`GATE_A_FORMULA_STRIPPED`) and Gate C (`GATE_C_UNSEEN_COMPOSITION`), if `D_EXPERT_GRAMMAR` collapses to `B_FORMULA_RAG` / fails to beat `A_PURE_DATA`, **KILL transferable Expert Grammar claim**.
4. **Kill Gate 4 (Trajectory Fails Counterfactual Adaptation)**: Under Gate B (`GATE_B_COUNTERFACTUAL_HISTORY`), if `E_EXPERT_TRAJECTORY` / `F` blindly replays historical operators or `F` fails to beat `F_MINUS_TRAJECTORY` on valid adaptation without higher false revision, **DROP scientific-history IRL as a core claim**.
5. **Global Integrity Gate**: Zero `provenance_violations` (theory-simulated points never enter real likelihood/SPRT), identical budget ledgers across all arms, and `F` must NOT rely on removing $B_0$ or inflating verification calls.
