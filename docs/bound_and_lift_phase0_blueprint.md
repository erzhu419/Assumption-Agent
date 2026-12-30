# Bound-and-Lift Phase-0 Blueprint: Relaxation Upper-Bound Pruning × Violation-Driven Structural Lifting

**Date**: 2026-12-30  
**Status**: Pre-Build Mathematical & Anti-Strawman Stress-Test (Phase-0)  
**Target**: A principled, falsifiable bidirectional optimization paradigm that replaces heuristic reverse blacklists with **sound relaxation upper-bound pruning** and **violation-certificate-driven structural lifting**, screened across **three real-physics engineering arenas** (Modal/Thermoacoustic Dynamics, Analog Op-Amp Compensation, and Nonlinear AC Power-Grid Stability).

---

## 1. Repository Provenance & Sibling Isolation (Anchor 1)

- **GitHub Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/bound-and-lift-phase0`
- **Base Commit**: `60ccfe5b4ed5f7c991e60fafd3db139d23230287` (`feat/hegel-2d-hybrid`)
- **Worktree**: `/home/erzhu419/mine_code/Asumption Agent/.worktrees/bound-and-lift`
- **Strict Zero-Touch Isolation (`0` bytes diff guaranteed)**:
  - `Hegel Machine/` (`feat/hegel-2d-hybrid @ 60ccfe5b4`, frozen 61-page unified monograph) — untouched.
  - `.worktrees/hegel-2d-v2` (`feat/hegel-2d-v2 @ f97ed70d28d8e38c59b8911dd12b0dd0f5aa219c`, *When Faults Cancel*, post-deployment online non-stationary maintenance & active sensing) — untouched and completely orthogonal.
  - Archived branches: `feat/hegel-bidir-llm @ b10928cb5` (negative study on prompt failure memory), `feat/hegel-rrht-geist @ ea5987c8d` (`DiscoverPhysics` single-tree `STOP`), `feat/hegel-2d-dualprior @ fcdb5f205` (offline ODE search `STOP`).
- **Reusable Local Assets**: None required from `Hegel Machine/` runtime code; Phase-0 will live cleanly under a standalone package `bound_and_lift/` and `tests/bound_and_lift/` so zero legacy dependencies leak into the benchmark.
- **Compute Environment (Pre-checked)**: Local WSL runs Python 3.10.12 (no `ngspice` installed locally yet); heavy sweeps will run exclusively on remote HPC cluster nodes (`jtl110cpu`, `jtl110cpu2`, `node001..node007`, `49–470 GB` free RAM per node) via `scheduler` / Slurm. Package availability (`cvxpy`, `scipy`, `control`, `pandapower`, `ngspice`, etc.) will be checked/staged directly on remote nodes during Phase-0 build.

---

## 2. Original Conception, Genesis Arc & Root-Cause Post-Mortem of Prior Failures (Anchor 2)

- **Direct Inspiration**: User's first-principles reflection anchored in the 3-turn technical discussion at `https://share.google/aimode/hsPOkCwhDfI33tiul` (2026-12-30), contrasting two iconic engineering optimization paradigms:
  1. **Saturn V — Relaxation-First / Target-Reachability Pruning + Lifting (`Bound-and-Lift`)**:
     - *Top-down elimination (Abe Silverstein Committee, late 1959)*: Wernher von Braun initially favored mature kerosene/alcohol upper stages and resisted liquid hydrogen (LH2) due to explosion/cryogenic risks. Silverstein used the rocket-equation orbital-mechanics ledger to compute a **hard upper bound** proving that alcohol/kerosene upper stages could not meet lunar $\Delta v$ within buildable mass limits—even if combustion stability were magically perfected. That lossless bound eliminated entire propellant classes without building a test stand.
     - *Bottom-up lifting (F-1 injector baffles & bomb tests)*: Once RP-1/LOX (Stage 1) and LH2/LOX (Stages 2–3) were locked in, violent high-frequency acoustic combustion instability destroyed test-stand F-1 engines. Rather than *projecting back* to a mild, underpowered fuel inside the fixed space $x$, NASA **lifted** the design space $(x) \to (x, z)$ by adding copper injector baffles and validating stability recovery with small in-chamber explosive charges ("bomb tests").
  2. **Tokamak / Single-Crystal Aero-Engine Blades / Hypersonic Vehicles / EUV Lithography — Primal-Feasible / Stability-First**:
     - In magnetic confinement fusion (ITER/EAST), single-crystal turbine alloys (F119/F135), Mach-5+ hypersonic waveriders, and 13.5 nm EUV optics, stepping outside the stability boundary causes **catastrophic, irreversible loss** (first-wall burnout, mid-air disintegration, multi-hundred-million-dollar optics contamination). Therefore, engineers must construct a pre-screened stable manifold first and optimize performance strictly inside it.
- **Why 25 Earlier Bidirectional Prototypes Failed (Exact Diagnosis)**:
  1. In small formula/ODE/MILP benchmarks with cheap forward proxies (`Flat-BMD`, `Successive Halving`, tight-LP warm starts), maintaining an auxiliary reverse tree had negative net ROI.
  2. Heuristic reverse trees (LLM failure summaries, empirical blacklists) conflated two fundamentally different infeasibilities:
     - **Law-level infeasibility** (alcohol upper stages cannot reach lunar $\Delta v$ under conservation laws) — safe for **permanent class fathoming**.
     - **Representation-level infeasibility** (LH2/F-1 explodes *without* baffles $z = \varnothing$) — **fatal to blacklist!** It is actually the prime signal to trigger structural lifting $(x, \varnothing) \to (x, z)$.
  3. Our recently frozen companion paper `Hegel-2D v2` (*When Faults Cancel*, `f97ed70d2`) intentionally stepped back from bidirectional design/search into **post-deployment online maintenance** (decoupling alerts from permanent writes under simultaneous cancellation). `Bound-and-Lift` returns to the **true bidirectional design/synthesis problem** with rigorous mathematical teeth on both sides.

---

## 3. Formal Mathematical Framework: Liftable Constrained Optimization (LCO) & Three Hardcore Arenas (Anchor 3)

### 3.1 General LCO Formulation

Consider a family of discrete base classes (architectures/topologies/materials) $k \in \{1, \dots, K\}$, base continuous/discrete parameters $x \in \mathcal{X}_k$, and optional **structural lifting operators** $z \in \mathcal{Z}_k(x)$ (with null lift $\varnothing \in \mathcal{Z}_k(x)$ and lift cost $c_{\text{lift}}(z) \ge 0$, $c_{\text{lift}}(\varnothing) = 0$):

$$\max_{k \in [K],\; x \in \mathcal{X}_k,\; z \in \mathcal{Z}_k(x)} \; J(k, x, z) := f(k, x, z) - \lambda\, c_{\text{lift}}(z)$$
$$\text{subject to}\quad h_k(x, z) \in \mathcal{H}_k \quad (\text{hard immutable physical/conservation laws}),$$
$$\phantom{\text{subject to}}\quad g_k(x, z) \le 0 \quad (\text{liftable stability/safety/feasibility constraints}).$$

**Crucial distinction from standard projection**: If $(k, x, \varnothing)$ violates $g_k(x, \varnothing) > 0$, standard feasibility projection moves $x$ backward to some safe $x' \in \mathcal{X}_k$ (typically sacrificing $f$ — returning to kerosene). **Lifting** keeps the high-potential base $x$ (or optimizes jointly near $x$) and augments it with $z \in \mathcal{Z}_k(x) \setminus \{\varnothing\}$ so that $g_k(x, z) \le 0$ becomes satisfied while preserving most of $f(k, x, \varnothing)$.

### 3.2 Closed-Loop Bidirectional Architecture (`Bound-and-Lift`)

Maintain global incumbent feasible objective $L_{\text{best}} = \max_{(k,x,z) \in \mathcal{F}_{\text{seen}}} J(k,x,z)$ and class-level upper bounds $U_k$:

1. **Top-Down Sound Relaxation Bound (Silverstein Cut)**:
   Drop liftable constraints $g_k$ (and optionally relax nonconvexities of $h_k$) to solve a cheap relaxation yielding a **sound upper bound**:
   $$U_k \ge \sup_{\substack{x \in \mathcal{X}_k,\; z \in \mathcal{Z}_k(x) \\ h_k(x,z) \in \mathcal{H}_k,\; g_k(x,z) \le 0}} \big[ f(k, x, z) - \lambda\, c_{\text{lift}}(z) \big].$$
   *Lossless Fathoming Rule*: Permanently prune class $k$ **if and only if** $U_k \le L_{\text{best}}$. *(Important subtlety flagged in Q1 below: if a lift $z$ can strictly increase $f$ beyond $f(k, x, \varnothing)$ — e.g., by shifting power/mass limits — then $U_k$ must bound the lifted problem, not merely $z = \varnothing$!)*
2. **Seed Selection & Unlifted Evaluation**:
   Select highest-potential unfathomed candidate $(k, x)$ maximizing relaxation score (or optimistic acquisition $U_k(x)$). Evaluate $(k, x, \varnothing)$ on the high-fidelity evaluator.
   - If $g_k(x, \varnothing) \le 0$: update $L_{\text{best}} \leftarrow \max(L_{\text{best}}, J(k, x, \varnothing))$ immediately (tightens top-down pruning!).
   - If $g_k(x, \varnothing) > 0$: **NEVER blacklist $(k, x)$ or class $k$!** Extract a structured **violation certificate** $\psi(k, x)$.
3. **Bottom-Up Certificate-Driven Lifting (F-1 Baffle Step)**:
   Map $\psi(k, x)$ to a targeted, low-dimensional compatible lift subset $\mathcal{Z}_{\text{compat}}(\psi) \subseteq \mathcal{Z}_k(x)$ via physics-based controllability/stabilizability/sensitivity criteria (e.g., modal participation, Jacobian eigenvalue sensitivity $\partial \operatorname{Re}(\lambda_i) / \partial z_j < 0$, pole-zero residue, or voltage-collapse tangent vector). Optimize $z \in \mathcal{Z}_{\text{compat}}(\psi)$ (or co-adjust local $(x, z)$) inside a budgeted lift sub-loop.
   - If feasible $(k, x', z)$ is found: update $L_{\text{best}} \leftarrow \max(L_{\text{best}}, J(k, x', z))$, which **immediately feeds back upward** to fathom remaining classes with $U_{k'} \le L_{\text{best}}$.
   - If the lift budget is exhausted or a dual infeasibility certificate proves no $z \in \mathcal{Z}_k(x)$ can repair $(k, x)$: tighten $U_k(x)$ locally (or add a valid optimality/feasibility cut for that exact certificate region).

### 3.3 Candidate Phase-Boundary Hypothesis (Saturn V vs. Tokamak)

Define four dimensionless problem descriptors:
- $c_{\text{fail}} \ge 0$: irreversible cost per infeasible high-fidelity evaluation (`0` or moderate for ground test stands; $\infty$ or huge for tokamak wall burnout / flight failure).
- $\delta_{\text{rel}} := \max_k [U_k - J_k^*] \ge 0$: tightness gap of the relaxation upper bound (small for rocket equation; huge for unconstrained ideal fusion reactor).
- $c_{\text{lift}}^*$: minimum lift cost required to stabilize the relaxed optimum $x_{\text{rel}}^*$.
- $\Delta_{\text{island}} := J_{\text{global}}^* - \sup_{(k,x):\, g_k(x,\varnothing)\le 0} J(k, x, \varnothing)$: performance deficit of staying inside the unlifted "kerosene island".

We conjecture a sharp phase diagram:
- **Saturn V Regime** (low $c_{\text{fail}}$, small $\delta_{\text{rel}}$, large $\Delta_{\text{island}} > \lambda c_{\text{lift}}^*$, high lift-space branching factor $|\mathcal{Z}_k| \gg |\mathcal{Z}_{\text{compat}}(\psi)|$): `Bound-and-Lift` dominates both `Feasible-First` (trapped in kerosene island) and `Flat Joint` (wastes budget tuning lifts on dead classes and incompatible lift operators).
- **Tokamak Regime** ($c_{\text{fail}} \to \infty$ or catastrophic risk threshold, or huge $\delta_{\text{rel}}$ creating mirage optima unliftable by any $z$): `Primal-Feasible / Interior-First` dominates.

---

### 3.4 Three Hardcore Real-Physics Phase-0 Arenas (All Three To Be Screened)

We explicitly screen **all three** domains rather than betting on one toy system:

#### Arena 1 — Dynamical, Flexible-Structure & Thermoacoustic Modal Co-Design *(Primary Mathematical Anchor)*
- **Sub-problem 1A — Rijke / Galerkin Thermoacoustic Combustor (Direct F-1 Acoustic Instability Analog)**:
  - Multi-mode Galerkin ODE / state-space model with distributed heat-release flame transfer function (Crocco $n$–$\tau$ time-lag model) across candidate fuel/geometry classes $k$ (differing in specific energy, flow velocity, chamber aspect ratio, wall mass).
  - *Hard law $h_k$*: mass/energy/volume budget, thrust/power lower bound, adiabatic/enthalpy limits.
  - *Objective $f$*: thrust-to-weight or specific-impulse-weighted combustion efficiency (minus lift mass/pressure-drop penalty $\lambda c_{\text{lift}}(z)$).
  - *Liftable constraint $g_k$*: spectral abscissa $\max_i \operatorname{Re}(\lambda_i) \le -\gamma_{\text{req}} < 0$ (all thermoacoustic modes damped with margin; plus optional time-domain bomb-test transient decay).
  - *Relaxation upper bound $U_k$*: exact analytical/convex optimization over steady-state performance dropping the dynamic eigenvalue constraint (sound whenever lifts add strictly nonnegative mass/drag and do not exceed upper fuel-energy bounds).
  - *Violation certificate $\psi(x)$*: unstable eigenpair(s) $(\lambda_i, v_i, w_i)$ (right/left eigenvectors), dominant frequency $\omega_i = \operatorname{Im}(\lambda_i)$, acoustic pressure antinode locations, and exact analytical first-order eigenvalue sensitivity $\partial \operatorname{Re}(\lambda_i) / \partial z_j = \operatorname{Re}(w_i^\top \frac{\partial A}{\partial z_j} v_i)$ (for nonzero simple eigenvalues).
  - *Lifting operators $z$*: discrete/continuous choice of acoustic baffles (location & depth blocking transverse/axial modes), Helmholtz resonators (position & tuning frequency $f_H$), porous acoustic liners, or active phase-shift/notch compensators.
- **Sub-problem 1B — Euler-Bernoulli FEM Flexible Wing / Truss Flutter & Buckling Co-Design**:
  - Multi-material / cross-section discrete classes $k$ (heavy isotropic aluminum, stiff-but-heavy steel, ultra-light composite families, hollow sections).
  - *Objective $f$*: minimize structural mass (maximize payload ratio) or maximize lift-to-weight ratio.
  - *Liftable constraint $g_k$*: aeroelastic flutter/divergence margin ($\max_i \operatorname{Re}(\lambda_i(V_{\text{req}})) \le -\gamma$) and fundamental frequency / buckling factor.
  - *Relaxation upper bound $U_k$*: convex static-compliance / yield-stress / minimum-weight lower bound (negating objective $\Rightarrow$ sound upper bound on payload ratio).
  - *Violation certificate $\psi(x)$*: critical flutter/buckling mode shape $\phi_i$, modal strain/kinetic energy distribution, and sensitivity $\partial \lambda_i / \partial z_j$.
  - *Lifting operators $z$*: localized stiffener ribs, tuned mass dampers (TMDs) placed at high modal amplitude, ply-angle patch reinforcements, or active wing-root lead-lag dampers.

#### Arena 2 — Analog Multi-Stage Op-Amp Topology & Frequency-Compensation Synthesis
- **Physical System**: Multi-topology CMOS operational amplifiers targeting high DC gain $A_0$, high unity-gain bandwidth (GBW), low power $P$, bounded area, and stability constraint **phase margin $\mathrm{PM} \ge 60^\circ$** (and gain margin $\mathrm{GM} \ge 10\,\mathrm{dB}$) driving load $C_L$.
- **Base Classes $k$**: 1-stage OTA (low-gain "alcohol/kerosene" class), telescopic/folded cascode, 2-stage Miller-family OTA, 3-stage nested-amplifier topology (ultra-high-gain "LH2" class — violently unstable without compensation!).
- **Hard law $h_k$**: supply voltage $V_{DD}$, quiescent current/power cap, overdrive/saturation region validity, load capacitance $C_L$, transistor count/area limit.
- **Liftable constraint $g_k$**: closed-loop stability ($\mathrm{PM} \ge 60^\circ$, $\mathrm{GM} \ge 10\,\mathrm{dB}$, no RHP poles, bounded settling overshoot).
- **Relaxation Upper Bound $U_k$ (Key Open Theoretical Challenge — See Q1!)**: Under linearized/square-law or $g_m/I_D$ physics envelopes (e.g., intrinsic gain $(g_m r_o)_{\max}^s$, GBW bounded by $g_{m,\max}/(2\pi C_{\text{min}})$, power floor), can we construct a **provably sound** upper bound $U_k$? Under full nonlinear BSIM4/`ngspice` verification, Phase-0 must test whether a **2-stage analytical-envelope bound + safety margin** stays lossless (0 false fathoms) or reveals a fundamental gap where `Bound-and-Lift` fails soundness.
- **Violation Certificate $\psi(x)$**: AC small-signal pole-zero table from Modified Nodal Analysis (MNA) / `ngspice` (`pz`, `ac`): dominant/non-dominant pole frequencies $\{p_i\}$, RHP zero locations $\{z_j\}$ causing phase lag, unity-gain crossover $\omega_u$, and exact phase deficit $\Delta \phi$.
- **Lifting Operators $z$**: Miller compensation capacitor $C_c$ across high-gain interstage, nulling resistor $R_z$ canceling RHP zero, nested Miller / reversed nested Miller capacitors, damping-factor-control (DFC) branch, or feed-forward transconductance path $g_{mf}$ introducing LHP zero.
- **Simulators**: Fast exact symbolic/MNA small-signal + EKV/$g_m/I_D$ Python evaluator for Phase-0 sweeps on HPC, plus optional `ngspice` (if installable on HPC user conda/prefix) for nonlinear validation of top designs.

#### Arena 3 — Nonlinear AC Power-Grid Small-Signal & Voltage-Stability Co-Design
- **Physical System**: Modified IEEE 14- / 30- / 39-bus (New England) AC networks with discrete base expansion/dispatch classes $k$ (e.g., compact low-cost topologies, generator commitment / renewable inverter-penetration classes).
- **Explicit Anti-Benders Design**: We intentionally include **nonlinear AC power-flow equations + generator swing-equation linearized small-signal damping ($\min_i \zeta_i \ge \zeta_{\text{req}}$) + PV/QV voltage-collapse loading margin** under N-1 contingencies, so the problem does **NOT** collapse into standard linear Benders decomposition or linear C&CG!
- **Objective $f$**: maximize economic surplus / minimize total annualized generation + dispatch + lift CapEx cost.
- **Hard law $h_k$**: nodal power balance (exact AC equations), generator active/reactive limits, base thermal limits.
- **Liftable constraint $g_k$**: N-1 contingency post-fault AC feasibility, voltage-collapse margin ($\ge \mu_{\text{req}}$), and small-signal electromechanical eigenvalue damping ratio ($\zeta_{\min} \ge 0.05$).
- **Relaxation Upper Bound $U_k$**: Fast convex DC-OPF / Copper-Plate / SOCP-Jabr AC-OPF relaxation (dropping N-1 dynamic damping and stability constraints) — **mathematically sound lower bound on cost = sound upper bound on $-cost$!** (Note: check carefully in Q1 whether adding a transmission line or PSS changes the feasible set of the relaxation; SOCP with fixed candidate line corridors already handles it or bounds by allowing free lines up to budget!)
- **Violation Certificate $\psi(x)$**: The worst violating N-1 outage $e^*$, unstable electromechanical swing eigenmode $(\lambda_i, v_i, w_i)$ with generator **participation factors** $p_{g,i} = \operatorname{Re}(w_{g,i} v_{g,i})$, or critical bus voltage-collapse right eigenvector (tangent sensitivity at nose point).
- **Lifting Operators $z$**: Power System Stabilizers (PSS) / virtual-inertia grid-forming inverter dampers placed at top participation-factor generators, shunt/STATCOM/FACTS reactive compensators placed at weakest voltage-collapse buses, or targeted tie-line reinforcement on congested N-1 cutsets.

---

## 4. Verified Prior-Work & Mechanism Contrasts (Anchor 4 — Zero Bare Name-Drops)

1. **`SCBO` — Scalable Constrained Bayesian Optimization** (Eriksson & Poloczek, *UAI 2021*, `https://arxiv.org/abs/2002.08526`): Uses trust-region Thompson sampling with independent GP surrogates for objective and constraints to handle high-dimensional black-box feasibility. Treats the design space and constraint representation as fixed: cannot perform lossless class fathoming via physical relaxations or lift an infeasible high-potential base via structural operators.
2. **`BE-CBO` — Boundary Exploration for Constrained Bayesian Optimization** (IBM / *ICML 2024–2025*, `https://icml.cc` / `BE-CBO` literature summary): Trains neural-network ensemble classifiers to accurately map sharp feasible/infeasible boundaries where constrained optima sit. Improves boundary sampling inside a fixed feasible domain $\mathcal{F}$, but still lacks sound relaxation upper bounds and violation-driven design-space lifting.
3. **`2-OPT-C` — Lookahead Constrained Bayesian Optimization** (*NeurIPS 2024–2025*, `https://proceedings.neurips.cc`): Performs multi-step non-myopic lookahead over inequality-constrained black-box spaces to avoid overly conservative behavior near boundaries. Does not distinguish law-level vs. representation-level infeasibility or expand the variable space $(x) \to (x, z)$ upon violation.
4. **Physical Bounds & Duality in Inverse Design (`Bounds as Blueprints`)** (Molesky, Chao, Jin, Rodriguez et al., 2020–2026; e.g., `https://arxiv.org/abs/2406...` / JOSA B inverse-design assessments and scattering $T$-operator SDP bounds): Derives rigorous convex/SDP performance ceilings from Maxwell conservation laws and infers blueprints from dual variables. Excels at the top-down bound half (Silverstein's knife) for continuous field objectives, but does not couple dual violation certificates to discrete/structural stabilizing lifts across heterogeneous unstable classes.
5. **Monotone Co-Design Problems (`MCDP`)** (Censi, *IEEE Robotics and Automation Letters 2016*, and interval/online extensions 2024–2026 `https://arxiv.org/abs/...`): Models coupled subsystem functionality–resource maps as posets and uses optimistic lower/upper bounds for safe elimination and infeasibility certificates. Requires monotonicity over fixed interconnection graphs; non-monotone spectral/oscillatory stability constraints (flutter, thermoacoustic combustion, phase margin, swing damping) violate poset monotonicity and require modal/pole-zero lifting.
6. **`CEGAR` — Counterexample-Guided Abstraction Refinement** (Clarke, Grumberg, Jha, Lu, Veith, *JACM 2003*): Uses abstract models to check specs and refines the abstraction whenever a spurious counterexample occurs. Conceptual ancestor of our certificate feedback loop, except classical CEGAR refines a *verification model* of a fixed system rather than optimizing a physical objective by coupling **sound objective upper bounds** with **physical design-space lifting** $(x) \to (x, z)$.
7. **Automated Analog Sizing & Topology Synthesis (`PVTSizing` DAC 2024, `AutoCircuit-RL` 2025, `AnalogCoder-Pro` TCAD 2026, `HRL-Topo` DAC 2026)**: Combine TuRBO-RL batching, LLM+RL topology generation, and diagnosis-and-repair feedback loops with SPICE metrics (including phase margin). Rely on learned reward shaping or heuristic repair loops without formal soundness guarantees against prematurely dropping high-gain unstable architectures or proving lossless class pruning.
8. **Classical Benders Decomposition & Column-and-Constraint Generation (C&CG)** (Benders 1962; Zeng & Zhao, *OR Letters 2013*): Alternating master relaxation + feasibility/optimality cuts for two-stage convex/MILP problems. Exact mathematical special case of `Bound-and-Lift` when constraints are linear/convex and the design space is fixed; `Bound-and-Lift` targets **non-convex spectral/dynamic stability constraints** where failures trigger **variable-space lifting** rather than pure linear hyperplane cuts in fixed coordinates.

*(Note: During paper drafting, exact arXiv IDs/DOIs for all 2024–2026 references will be verified through the 3-layer DBLP/CrossRef audit.)*

---

## 5. Phase-0 Falsification Protocol, 6 Equal-Budget Arms & 5 Sharp Offensive Questions (Anchor 5)

### 5.1 Equal Full-Cost Accounting (Zero Hidden Cheating!)
Every arm receives the **exact same total wall-clock/compute-unit budget** $B_{\text{total}}$, billing:
- every relaxation / upper-bound solve (`c_rel`),
- every unlifted base evaluation (`c_eval_base`),
- every violation certificate extraction (`c_cert`, e.g., eigensolve / `pz` analysis / participation factor),
- every lifted high-fidelity evaluation (`c_eval_lift`),
- optimizer overhead where non-negligible.

### 5.2 Complete 6-Arm 2×2 Comparator Matrix (Same Seeds, Same Budgets, Same Problem Instances)
1. **`B1_FeasibleFirst_Base`** (Tokamak baseline): Primal-feasible constrained optimizer (`SCBO`-style / interior penalty) starting inside feasible/safe regions; tests whether feasible-first search gets stuck in low-performing "kerosene islands."
2. **`B2_FlatJoint_CMAES_TPE`** (Primary anti-strawman rival): Strong modern black-box optimizer searching directly over the full joint space $(k, x, z)$ (no relaxation pruning, no modal certificate routing). Also consider adding **strong domain-specific optimizer** per arena (Q2 below!).
3. **`B3_NaiveReverseBlacklist`** (Legacy failure-memory baseline): Mirrors our earlier heuristic reverse-blacklist prototypes by penalizing/banning base classes or neighborhoods after unlifted stability failures. Expected to prematurely kill "liquid hydrogen."
4. **`A1_BoundOnly_BlindLift`** (Top-down ablation): Uses exact Silverstein relaxation upper bounds $U_k$, but selects lifting operators $z$ blindly/randomly or via generic joint search (no violation certificate $\psi(x)$).
5. **`A2_CertLiftOnly_NoBound`** (Bottom-up ablation): Uses full violation-certificate-driven lifting $\psi(x) \to \mathcal{Z}_{\text{compat}}(\psi)$, but drops relaxation upper-bound pruning (wastes budget trying to stabilize "alcohol" classes).
6. **`M_BoundAndLift_Full`** (Proposed method): Full closed-loop coupling of sound $U_k$ pruning + $\psi(x)$-targeted lifting + $L_{\text{best}}$ feedback tightening.

### 5.3 Pre-Registered Phase-0 Pass / Kill-Switch Criteria (Per Arena)
- **Soundness Check**: `0` false fathoms across all benchmark instances (every fathomed class verified offline against exhaustive/oracle lifted best).
- **2×2 Synergy Gate**: `M_BoundAndLift_Full` beats **all 5 comparators** (`B1`, `B2`, `B3`, `A1`, `A2`) on final feasible objective (or certified budget-to-target) with paired 95% CI strictly $> 0$ across $\ge 20$ random problem instances/seeds on the Saturn V regime.
- **Phase-Boundary Gate**: Increasing failure penalty $c_{\text{fail}}$ (and/or loosening $\delta_{\text{rel}}$) flips the winner from `M_BoundAndLift_Full` to `B1_FeasibleFirst_Base` cleanly, verifying the Saturn V ↔ Tokamak crossover empirically.
- **Brutal Kill-Switch**: Any arena where `B2_FlatJoint` or a single-sided arm (`A1` or `A2`) matches or beats `M_BoundAndLift_Full` under full-cost accounting is **archived honestly** (no goalpost shifting!).

---

## 6. Five Sharp Offensive Questions for `6.3 Astra Pro` (Pre-Build Stress-Test)

Please respond in **English** with ruthless mathematical precision — attack weak spots **before** we write a single line of simulator code, AND help us design the sharpest possible version that can actually break through:

1. **Airtight Upper-Bound Soundness (Especially Lifts That Affect $f$ & Arena 2 Nonlinearity)**:
   - Under what exact mathematical conditions is $U_k \ge \sup_{\text{feasible } (x,z)} [f(k,x,z) - \lambda c_{\text{lift}}(z)]$ **provably lossless** in each of Arenas 1, 2, and 3?
   - Specifically catch the trap where a lifting operator $z$ can *improve* $f$ (e.g., adding a tie-line in Arena 3 reduces congestion cost, or adding a feed-forward path in Arena 2 raises GBW), so relaxing $g_k$ at $z = \varnothing$ is **NOT** a valid upper bound! Give exact valid relaxation formulations for all 3 arenas (and honestly tell us if Arena 2 needs a restricted lift class or EKV/convex-envelope formulation to stay 100% sound).
2. **Strongest Unbeatable Domain-Specific Baselines We Missed**:
   - An ICML/NeurIPS/Operations-Research reviewer will say `CMA-ES`/`TPE` over flat $(k,x,z)$ is too weak if a domain has a cheap gradient/adjoint/LMI solver. For **each** of Arenas 1, 2, and 3, name the **single most dangerous domain-specific baseline** (e.g., adjoint eigenvalue optimization, branch-and-bound with SDP relaxation, multi-start Sequential Quadratic Programming / homotopy continuation, `gm/Id` lookup + local sizing, AC-OPF + PSS tuning) and specify how Phase-0 benchmarks `Bound-and-Lift` fairly against it — **or** redesign the problem feature (e.g., discrete structural lifting choices + nonconvex switching) where `Bound-and-Lift` genuinely holds an unfair structural advantage!
3. **The Sharpest Non-Tautological Theorem (Saturn V vs Tokamak Phase Boundary + Complexity Separation)**:
   - Draft the cleanest, strongest **theorem statement** (not a trivial tautology!) giving: (a) **exponential/multiplicative sample-complexity separation** between `Bound-and-Lift` and `A1` (`BoundOnly`), `A2` (`CertLiftOnly`), and `B2` (`FlatJoint`) in terms of class count $K$, unstable-class fraction, lift-operator branching factor $|\mathcal{Z}|$ vs certificate-compatible size $|\mathcal{Z}_{\text{compat}}|$, and active unstable modes $m$; and (b) the exact **Saturn V ↔ Tokamak crossover threshold** in $(c_{\text{fail}}, \delta_{\text{rel}}, c_{\text{lift}}^*, \Delta_{\text{island}})$.
4. **Exact Minimal Simulator Specs & Ranking for All 3 Arenas (24–48h HPC Phase-0)**:
   - Give concrete, implementable, zero-handwaving equations/sizes for **Arena 1A (Rijke thermoacoustic)**, **Arena 1B (FEM beam/wing flutter)**, **Arena 2 (multi-stage op-amp MNA)**, and **Arena 3 (IEEE 14/30/39-bus AC-OPF + swing Jacobian)** so our Codex workers build physically faithful, bug-free Phase-0 benchmarks on the first shot — including explicit "anti-cheat" safeguards ensuring the instance generator doesn't artificially manufacture a gap.
5. **Principled Certificate-to-Lift Map $\mathcal{Z}_{\text{compat}}(\psi(x))$ (Zero Heuristic Leaks)**:
   - Formulate the exact mathematical operator mapping $\psi(x)$ to $\mathcal{Z}_{\text{compat}}(\psi(x))$ across all 3 arenas (e.g., first-order eigenvalue sensitivity screening, participation-factor support, RHP-zero cancellation condition, or certified non-stabilizability cut when $\max_{z \in \mathcal{Z}_k} \text{sens}(\lambda_i, z) \le 0$). Specifically explain **what happens when first-order sensitivity is blind** (e.g., repeated/defective eigenvalues, mode veering, nonlinear jump to limit cycle, or mode spillover where damping mode 1 destabilizes mode 2!).
