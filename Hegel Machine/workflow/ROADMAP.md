# Hegel Machine U5 — Authoritative Research Roadmap (v2 Frozen Spec)

- **Project**: **Hegel Machine U5 — Bounded-Resource Living-Tree Grounding, Scope Restriction, and Provenance-Aware Sublation of Uncertain External Priors**
- **Repo & Branch**: `https://github.com/erzhu419/Assumption-Agent` · branch `paper2/hegel-u5-tree-duality` (isolated worktree `.worktrees/hegel-u5-tree-duality`, branched off sealed Paper 1 `exp/hegel-u4-perf-t2400` at `48a8a5bf5`)
- **Hard Isolation Boundaries**:
  - Paper 1 (`exp/hegel-u4-perf-t2400`, `48a8a5bf5`) and archived `CAD_RSI` (`paper2/constructive-admissibility-rsi`, `45a6e9333`) remain **100% FROZEN / UNTOUCHED**.
  - Route B (`Probe 3D` Dual-Channel High-Dim BO) is cleanly handed off to the separate `KG_op` project.
- **Target Venues**: NeurIPS / ICML (scoped honestly as a standalone empirical + formal systems contribution **if and only if** `U5_Tree_WithPrior` demonstrates a verified, confound-free increment over the equally capable `AdaptiveFlat_WithPrior` control under matched resources; otherwise scope down to a U4 extension or close the tree-superiority claim cleanly).

---

## 1. Scoped Central Hypothesis (Replaces Over-Broad Cross-Layer Law)

Exploratory multi-domain diagnostics (`Probe 1–3D`, `Test A`, `Test B v2`) motivated lifting prior–data coupling from pointwise/flat layers to structured state representations (e.g., `+74.85 pp` on `SafePointNav R1` vs Probe 1 L0, `+58.75 pp` vs identical-WM `Layer0_Path_WM`; `1.64×–2.09×` NMSE reduction in synthetic 12-episode tree probes). Those probes are strictly **exploratory motivation**, not a proven cross-layer law.

Our **falsifiable U5 hypothesis** is strictly bounded:

> **Under a fixed information, solver, and verification budget, within a declared finite mechanism library, explicit living-tree management of cross-domain dependencies, applicability scopes, and quarantined prior provenance improves continual fitting, transfer, retroactive revision propagation, and local noninterference over a strong pooled, scoped, cached, prior-rejecting adaptive flat archive (`AdaptiveFlat_WithPrior`).**

Differentiation from prior work (`U4`, `DreamCoder`, `LILO`, MacKay Empirical Bayes, `ABL-PDE` NeurIPS 2025, `PG-SR` 2026 preprint): U5 does **not** re-claim U4's living graphs, MAP contracts, or wormholes; its distinct contribution is a **precise, quarantined online procedure for grounding uncertain external structural heritage, carving/revoking its scope online under contamination, and propagating revisions selectively inside an execution-closed dependency blanket under matched resources**.

---

## 2. Authoritative 2×2 Primary Factorial + Secondary Controls (Single Reconciled Spec)

All four primary cells share **100% identical** numerical fitter, parameter bounds, initializations, iteration budgets, Kraft-valid conditional prefix code, normalized robust likelihood, bounded-grammar proposer, evidence retention limits, cache eligibility, and verification/query budgets:

| Primary 2×2 Cell | Architecture | External Prior IR $I$ | Role |
|---|---|---|---|
| **`U5_Tree_WithPrior`** | Living Dependency Tree $\mathcal{H}_t$ + Blanket + Quarantine Registry | Typed executable Prior IR (incl. relation records) | **Treatment** |
| **`U5_Tree_NoPrior`** | Identical U5 Tree Engine + Robust Fitter + Kraft Code | $\emptyset$ | **No-Prior Tree Control** ($\Delta_{\text{prior}}$) |
| **`AdaptiveFlat_WithPrior`** | Full `U4MemoryArchiveState`-grade pooled, scoped, cached, prior-rejecting adaptive flat archive | **Identical** typed executable Prior IR + relation records | **Decisive Equal-Power Control** ($\Delta_{\text{arch}}$) |
| **`AdaptiveFlat_NoPrior`** | Identical Adaptive Flat Archive + Robust Fitter + Kraft Code | $\emptyset$ | **2×2 Factorial Anchor** ($\Gamma$) |

- **Secondary Diagnostic Controls** (reported separately, never replacing primary controls): `RigidTopDown_Tree` (no scope carving / revocation / retirement), `Sealed_U4_L2` (reference in `P4` only), and Phase-2 live LLM `BarePrefix_WithPrior` / `SelfRefine_WithPrior`.
- **Three Separate Attribution Contrasts** (whole-lineage paired differences):
  1. Prior lift: $\Delta_{\text{prior}} = U_{\text{tree,prior}} - U_{\text{tree,no prior}}$
  2. Architecture lift (decisive): $\Delta_{\text{arch}} = U_{\text{tree,prior}} - U_{\text{flat,prior}}$
  3. Interaction synergy: $\Gamma = (U_{\text{tree,prior}} - U_{\text{tree,no prior}}) - (U_{\text{flat,prior}} - U_{\text{flat,no prior}})$

---

## 3. Formal Scoring, Decoupled Prior State Machine & Scoped Propositions

1. **Kraft-Valid Conditional Prefix Code $L_{\text{pf}}(H \mid I)$** (`u5_coding_and_eb.py`):
   - Final-state active-model prefix code satisfying $\sum_H 2^{-L_{\text{pf}}(H \mid I)} \le 1$ (Elias-$\gamma$ integers, single canonical integer-tick lattice quantization $\Delta_\theta = 10^{-3}$ and guard tick $\Delta_g = 10^{-2}$ via `round(tick * step, 10)` across all boxes, fixed-arity grammar productions).
   - Unused templates in common side-information library $I$ cost $0$ bits; activating/instantiating a template pays exact selector + binding + guard + parameter bits identically in Tree and Flat.
2. **Normalized Fixed-Bin Robust Likelihood**:
   - Fixed predeclared measurement-bin partition $k = \lfloor y / \Delta_y \rfloor$, $I_k = [k\Delta_y, (k+1)\Delta_y]$ ($\Delta_y = 10^{-4}$), scored identically for both primary Huber density ($Z_\delta = \sqrt{2\pi}[2\Phi(\delta)-1] + 2e^{-\delta^2/2}/\delta$, $\delta = 1.345$, $s = 0.20\tau$) and the alternative Gaussian likelihood. **Zero unencoded trimming/dropping of observations.**
   - Coherent local exceptions (`Event 5`) are distinguished from scattered outliers via regional covariate neighborhood median residuals ($\ge k_{\min} = 4$ contiguous points exceeding $2.5\tau$), with **zero corruption flags exposed**.
3. **Decoupled `(a_C, ρ_C, s_C)` & Isolated `PriorHeritageRegistry` + Option-B Trial/Authority Split** (`u5_prior_quarantine.py`):
   - Structural activation $a_C \in \{0, 1\}$, numerical shrinkage $\rho_C \in \mathcal{G}_\rho = \{0, 0.1, 0.25, 0.5, 0.75, 1.0\}$, and execution/lifecycle state $s_C \in \{\texttt{quarantined\_prior}, \texttt{trial\_grounded}, \texttt{verified\_active}, \texttt{unsupported}, \texttt{retired}\}$ are strictly separate.
   - **Option-B Capability Split (symmetric across Tree & Flat)**:
     - Raw registered external priors (`quarantined_prior`) have **ZERO** predictive, incumbent, donor, or closure permission.
     - A scarce-target (`n < 16`) hypothesis transferred from an eligible verified source donor (`source_provenance` disjoint from target) may deploy as an explicitly uncertified **`trial_grounded`** prediction (`certified_closure = False`, `target_authority = False`, `a_C = 0`, NEVER promoted to verified donor, NEVER triggers verified-incumbent cache shortcut, NEVER installs `WormholeEdge(status="validated")` — uses `status="trial_link"` separately).
     - Operational assessment receipts bind exact decoded parameters, exact unrounded IEEE-754 guards, scope, version, and branch-executed positional row IDs; they serve as provenance and permission certificates (distinct from Prop 1's conditional Hoeffding–Kraft statistical risk gate).
   - Proper baseline prior $p_0(\theta) = \mathcal{N}(0, \sigma_0^2 I)$ common across arms gives $p_\rho(\theta \mid \mathcal{F}_{t-1}) = Z_\rho^{-1} p_0(\theta) \exp(-\frac{\rho}{2}\|R_C(\theta-\mu_C)\|^2)$ with $p_{\rho=0} = p_0$. Source precision $R_C$ is the **conditional robust posterior curvature** at fixed gauges computed from actual source `(x, y)` via `estimate_posterior_prec_sqrt` (or returned directly by Laplace EB), with explicit validity/fallback handling (`None` on invalid curvature; zero unweighted Gauss–Newton fabrication). $\rho_C$ is selected on $\mathcal{G}_\rho$ by Laplace marginal evidence (paying $\log_2|\mathcal{G}_\rho| = 3$ bits).
4. **Three Scoped Provable Propositions** (no universal zero-negative-transfer claim):
   - **Prop 1 (Conditional Risk Non-Inferiority)**: Hoeffding–Kraft gate on bounded loss $\ell \in [0, 1]$ over $m$ calibration points gives $\Pr[R(f_{\text{sel}}) \le R(f_B) + \tau] \ge 1 - \delta$.
   - **Prop 2 (Distribution-Free Online Mixture Log-Loss Bound)**: Predictive mixture $Q = w_B P_B + (1-w_B) P_{U5}$ obeys $L_Q - L_B \le \log_2(1/w_B)$ (≤ 1 bit at $w_B = 1/2$), with baseline compute explicitly ledgered.
   - **Prop 3 (Scope-Preserving Noninterference)**: Exact $f_{H'}(x) = f_H(x)$ whenever full execution closure (routing, versions, parameters, gauges, normalizers, wormholes, caches) on protected input $x$ is invariant.

---

## 4. Shared Non-Leaky Proposer, 12-Event Stream & Corrected Gates (`G0–G4`)

- **Shared Pure Proposer (`u5_shared_proposer.py`)**: `propose(public_prefix, neutral_state, prior_IR, budget)` using generic bounded grammar (`+`, `*`, protected `/`, square, `maximum(.,0)`, `sin`, `exp`, `tanh`; max depth 4, max 5 terms, max 6 free params; covariate-quantile or continuously fitted thresholds — ZERO generator constants!). Run in **two complementary modes**: (A) Common-Candidate Replay; (B) Normal Online Search under hard per-event budgets (`max_solves=48`, `max_evals=96`, `max_refits=24`, `max_queries_lineage=6`), logging every solve/eval/refit/verify/query.
- **12-Event Continual Stream (`u5_benchmark_worlds.py` & `u5_runner.py`)**: Balanced legal event-order variations across lineages (canonical roles: `A1` initial source = 18 rows, `A3` = 5 rows, scarce `A2`/`N1`/transfer roles = 4 rows; abundant revision/exception/drift roles = 16–24 rows; public ordering varies), randomized thresholds/constants (`u_c ~ U[1.15,2.75]`, `z_cut ~ U[-0.20,0.55]`, `decay ~ U[0.12,0.65]`, `omega ~ U[1.10,3.40]`), strict seed disjointness (`u5dev: 20610000+` $n=16$, `u5conf: 20650000+` $n=32$, verified disjoint from all **164** sealed U4 seeds and lineage digests). Four selected stress regimes (`P1_ValidAbstractPrior`, `P2_OutdatedPartialPrior`, `P3_AdversarialGarbagePrior`, `P4_PairedContamination` paired 1-to-1 with `P2` + 12% heavy-tail outliers).
- **Primary Utility, Resource Accounting & Closure Semantics**: Bounded probe utility $U = 1 - \min(10, \text{rmse}/\tau)/10 \in [0, 1]$, uniform event weights, **whole-lineage paired differences** computed via the locked stream-to-gate runner `u5_runner.py`. Strictly separate **scarce-shot trial predictive utility (`certified_closure = False`)** from **certified closure** ($n_{\text{target}} \ge \max(k_{\text{free}} + 2, 4)$ + valid target assessment receipt). Preregistered G3 $1.15\times$ ratio bounds the aggregate `solve_count` & `candidate_eval_count` proxy counters, while `auxiliary_eval_count` and non-double-counted event `wall_ms_total` report full algorithm compute alongside.
- **Hard Gates** (production cohort locked to `dev=16`, `confirmation=32`; any `expected_n` override returns `TEST_ONLY`, `is_primary_decision=False`):
  - **G0 (Protocol Integrity)**: 100% pass on all 8 leakage/equivariance/equivalence/quarantine/Kraft/seed-disjointness tests.
  - **G1 (`P1`)**: Whole-lineage $\operatorname{LCB}_{95\%}(\Delta_{\text{prior}}) > 0$ AND $\operatorname{LCB}_{95\%}(\Delta_{\text{arch}}) > 0$ with meaningful effect floor $\ge +0.02$ on primary or scarce-shot utility; independent closure quality/coverage audit.
  - **G2 (`P2`)**: Positive $\Delta_{\text{arch}}$ & $\Delta_{\text{prior}}$ on primary utility and Event-4 retroactive sibling probe; Event-3 sibling-B noninterference verified; report BOTH false-wormhole revocation rate ($\ge 90\%$ sample rate + Clopper–Pearson 95% LCB) AND valid-prior destruction rate ($\le 5\%$).
  - **G3 (`P3` Non-Inferiority)**: Cumulative whole-lineage utility over ALL 12 events satisfies $\operatorname{LCB}_{95\%}(\Delta_{\text{cum}}) > -0.01$ vs `U5_Tree_NoPrior` within $\le 1.15\times$ compute ceiling (NO requirement that competitors fail!).
  - **G4 (`P4` Contamination)**: Positive increment survives against **equally robust** `U5_Tree_NoPrior` and `AdaptiveFlat_WithPrior`; report scope errors, false branches, Event-5 coherent-exception recovery, and incorrect closures.
  - **Interaction $\Gamma$**: Preregistered 2×2 contrast with Holm–Bonferroni control for per-regime claims. If uncertainty prevents a pass at fixed $n=32$, record **`INCONCLUSIVE / NO_ESCALATION`** (never add seeds!).
