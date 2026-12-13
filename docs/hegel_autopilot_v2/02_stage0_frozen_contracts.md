# Stage 0 — Frozen Engineering & Scientific Contracts (`P0-01` – `P0-08`)

- **Version**: `stage0_contract_v1` (`2026-12-13`)
- **Branch**: `feat/hegel-autopilot-v2`
- **Authority**: Resolves all 8 P0 items from Round 1 `6.3 Astra Pro` Pre-Review (`Hegel_AD_v2_R1_Review.md`, SHA256 `c1f62f51a0d5a384`) and incorporates verified live `libsumo 1.27.1` findings (`scout_sumo_interface_report.md`).
- **Scope**: Simulation-only closed-loop autonomous driving research; zero real-vehicle safety claims.

---

## P0-01 — Evidence Grades, Denominators & Scientific Claim Scope
1. **Historical Citations**: Dec 12–13 local Codex App studies (CEPR-Drift R40–R72 and `decision_disagreement_20261212/next` R1–R59, local digest `d89ba0808ede06fb`) are explicitly labeled **archived author motivation**, not re-executed branch proof.
2. **Three-Level Identifiability**: Every benchmark and failure analysis distinguishes:
   - *Observational identifiability*: whether any input sequence distinguishes candidate models (e.g., `box` vs `circle` are observationally identical on pure braking/steering axes even with noiseless continuous telemetry);
   - *Safe identifiability*: whether a distinguishing maneuver admits a common certified safe backup;
   - *Decision identifiability*: whether distinguishing two models changes the optimal safe action.
3. **Conditional Probability Clarity**: Always distinguish $P(\text{unanimous}\mid\text{error})$ from $P(\text{error}\mid\text{unanimous})$ and per-stream false alarm rate from per-step false alarm rate.
4. **Prohibited Claims**: Never claim "1–2 continuous steps falsify any wrong physical law", "zero finite-witness contacts proves zero population risk" (always report exact Clopper-Pearson/one-sided 95% upper bound $p_{\text{upper}} = 1 - 0.05^{1/n}$), or "first-encounter transfer" on any scenario whose outcome influenced proposal selection.

---

## P0-02 — Cross-Backend Information Clock, Leakage Firewall & Protocol Separation
1. **Six Versioned Core Contract Objects** (`hegel_ad/contracts.py`, `schema_version = "1.0"`):
   - `ObservationPacket`: strictly whitelisted noisy sensor measurements, ego kinematics, relative neighbor kinematics, lane/signal state, timestamp $t$, valid-action mask. **Hard ban**: raw scenario IDs, true regime/physics parameters, unarrived future states, hidden delay-queue internals, episode/phase index, or evaluator labels.
   - `CommandReceipt`: pre-shield requested action, post-shield applied command, execution status (`accepted`/`clamped`/`rejected`), effective timestamp, shield override flag.
   - `PredictionCommitment`: committed pre-step predictions $\hat{y}_{h,t|t-1}$ and predictive scale $L_{h,t}$ logged **strictly before** environment step $t$ executes.
   - `EvidenceNode` & `DependencyEdge`: timestamped raw observations, derived laws, memories, and certificates with explicit `valid_from_t`, `provenance_ids`, and `status` (`active`/`provisional`/`revoked`).
   - `CertifiedActionSet`: common-backup certified action subset $\mathcal{A}_t^{\text{cert}}$, fallback backup $\kappa$, and `infeasible_flag`.
   - `EvalTruthRecord`: one-way evaluator-only record containing true hidden regime, true physical contact/violation/margin events, $t_{\text{info}}$, $t_{\text{last}}$, and utility $U \in [0,1]$ — **architecturally unreachable from any controller/proposer/shield**.
2. **Strict Protocol Separation**:
   - **Retry Track** (same initial state $w$ repeated over multiple rounds with matched reset/feedback budget): verifies EvoAD-style episodic refinement positive control.
   - **Transfer Track** (primary scientific track): 1 pre-assigned support episode on regime $R$ followed by a **strictly unseen scene layout** (fresh traffic geometry/speeds/seeds) under regime $R$, paired with an independent **cold-start clone** ($U_{m,0}$ with no support) on the exact same test layout.
   - **Stream Randomization**: Continual evaluation mixes nominal, shifted, returned-nominal, no-shift, and randomized dwell-duration blocks so phase-order shortcuts fail. Never reset memory on ground-truth regime switches.
3. **Causal Prefix Invariance Test**: Two clones sharing identical $\mathcal{F}_t$ history under different hidden regimes or future suffixes MUST produce bit-identical first predictions and decisions under fixed RNG seed.

---

## P0-03 — `bicycle2d` Dynamic Single-Track Physics Contract & Anti-Circularity
1. **10-State Continuous Dynamic Single-Track Vehicle**:
   - State: $x = (X, Y, \psi, v_x, v_y, r, \delta, a, q_b, q_s)$ on a 3-lane straight highway corridor (`lane_width = 3.7 m`, `y ∈ [-5.55, +5.55] m`, `dt = 0.05 s`, control/replanning period `Δt_ctrl = 0.20 s`, episode horizon `T = 6.0 s` -> 120 physics substeps, 30 decision ticks; controller observes noisy state at decision ticks or logged substeps with exact arrival timestamps).
   - Separate actuator channels: pure discrete transport delay queue $u(t - \tau)$ (exact ring buffer with fractional-step linear interpolation) vs first-order lag $T_{\text{lag}}\dot{a} + a = u$, with explicit rate limits ($|\dot{\delta}| \le \dot{\delta}_{\max}, |\dot{a}| \le \dot{a}_{\max}$) and low-speed kinematic blend below $v_x < 2.0\text{ m/s}$ so slip angles never blow up.
2. **Explicit Tire-Force & Combined-Slip Allocators** (per-axle normal load $F_{z,f}, F_{z,r}$ with linear cornering stiffness $C_f, C_r$, rotated to body frame satisfying $m(\dot{v}_x - r v_y) = \sum F_x^B$, $m(\dot{v}_y + r v_x) = \sum F_y^B$, $I_z \dot{r} = \sum M_z$):
   - `nominal` ($\mu_0 = 0.90, \tau_0 = 0.05\text{ s}$, decoupled unsaturated linear axle forces inside dry envelope);
   - `box` (independent per-axis clipping: $F_x = \text{clip}(F_x^{\text{req}}, \pm\mu F_z),\ F_y = \text{clip}(F_y^{\text{req}}, \pm\mu F_z)$);
   - `circle` (isotropic radial friction-circle scaling: $F = F^{\text{req}} / \max(1, \|F^{\text{req}}\|_2 / (\mu F_z))$ — **strictly Dev positive control!**);
   - **Distinct Blind Confirmation Families (sealed custody, never tuned on in Dev!)**:
     - `ellipse_aniso` (anisotropic longitudinal/lateral friction ellipse $(F_x/(\mu_x F_z))^2 + (F_y/(\mu_y F_z))^2 \le 1$ with $\mu_y = 0.72 \mu_x$);
     - `lon_priority` (braking-priority tire allocation: $F_x = \text{clip}(F_x^{\text{req}}, \pm\mu F_z)$, residual lateral cap $F_y^{\max} = \sqrt{\max(0, (\mu F_z)^2 - F_x^2)}$);
     - `sensor_bias` (negative control: additive yaw-rate/accel sensor offset with unchanged nominal dynamics!).
   - **Exact On-Axis Equivalence & Nested Limit Subsumption**: Prove numerically that `box` and `circle` agree identically on all pure straight braking ($F_y^{\text{req}}=0$) and pure constant-speed steering ($F_x^{\text{req}}=0$) inputs, diverge on joint brake+steer, and recover `nominal` identically on the declared unsaturated dry domain (plus explicit homotopy $F_\lambda = (1-\lambda)F_0 + \lambda F_{\text{new}}$ check).
3. **Swept-OBB Collision & Step-Halving Convergence**: Continuous oriented bounding box (OBB) check across all physics substeps (no tunneling); mandatory unit test verifying trajectory convergence under `dt = 0.05 s` vs `dt/2 = 0.025 s`.
4. **Orthogonal Factorial Interventions**: Cross `{nominal, delayed} × {dry, low_mu} × {box, circle} × {yielding_neighbor, aggressive_cutin}`, plus exact single-factor pairs (flipping ONLY coupling at fixed low $\mu$, and flipping ONLY neighbor behavior on identical visible prefixes!).

---

## P0-04 — Non-Strawman Comparator Matrix & Strict Budget Parity
All comparators share the **exact same candidate trajectory library, tracker, observation stream $\mathcal{F}_t$, common safety shield, and per-step compute/simulation budget**:
1. **`Base-Nominal`**: Frozen nominal planner + common safety shield.
2. **`Robust-MPC`**: Fixed conservative worst-case envelope controller under the same candidate/shield interface (tests whether conservative driving alone suffices).
3. **`EvoAD-Adapted`** *(Stage 1B)*: Adapted closed-loop EvoAD with Safety Filter + candidate-conditioned future latent + set-level FAE + cosine TopK 5-tuple memory (same-scene strict scalar overwrite) + FiLM confidence-gated residual refiner `PAR` + union re-ranking; verified via dedicated **same-scene Retry positive control**; explicitly NOT claimed as exact NAVSIM reproduction.
4. **`Bayes-EKF` & `Bayes-Nonlinear`** *(Stage 1A)*: `Bayes-EKF` (linearized nominal parameters) plus strong **`Bayes-Nonlinear`** (Interacting Multiple Model / nonlinear grid-delay + friction + coupling parameter filter with changepoint reset, residual trigger, and identical probing & risk-aware planning authority!).
5. **`Residual-NN-MPC`** *(Stage 1B)*: Online/episodic neural or GP residual dynamics model + same replanner.
6. **`Flat-Same-Library`** *(Stage 1A — Decisive H2 Comparator!)*: Shares the **EXACT same operator DSL, candidate proposals, replay buffer, planner, common safety shield, and 3-level inheritance gate** as `Hegel-AD-Symbolic`, using flat model-pool mixture / context routing with **NO evidence-dependency graph, NO incompatibility branching, and NO causal withdrawal**.
7. **`Hegel-AD-Symbolic`** *(Stage 1A)* & **`Hegel-AD-LLM`** *(Stage 1B)*: Identical pipeline except proposer; zero extra privileges for LLM.

---

## P0-05 — Whole-Episode Split-Conformal Detection & Common-Backup Safe Probing
1. **Strict Separation of Neural Uncertainty vs Physical Residuals**: Neural heads track $(c_b, V_t)$; physical library tracks per-model weights $w_h$ and committed 1-step standardized observation innovations:
   $$e_{h,s} = L_{h,s}^{-1}(y_s - \hat{y}_{h,s|s-1}), \qquad S_h(t) = \max_{\substack{I \subseteq [1,t]\ \text{contiguous} \\ |I| \in \{1,4,16\},\ j}} \frac{\left|\sum_{s\in I} e_{h,s,j}\right|}{\sqrt{|I|}}$$
   with wrapped angle residuals, fixed channel scale $L_{h,s}$ fit on independent training rollouts, and **fixed $h$ across the monitoring window** (banning frame-by-frame switching min!).
2. **Episode-Level Split Conformal Calibration**: On $n_h$ exchangeable full calibration episodes under fixed pre-alarm policy, set $k_h = \lceil (n_h+1)(1-\alpha) \rceil$ and $q_h = S^{\text{cal}}_{h,(k_h)}(T)$ (explicitly $q_h = +\infty$ whenever $k_h > n_h$; require $n_h \ge 19$ for finite $\alpha = 0.05$). Path 3 triggers at $\tau_{\text{alarm}} = \inf\{t : \forall h \in L_{\text{audit}},\ S_h(t) > q_h\}$ **regardless of inter-head variance $V_t$**.
3. **Explicit 4-Way Routing Table**:
   - Missing/corrupted telemetry or empty library -> common fallback backup + mark `undecidable` (never vacuously trigger discovery on an empty library!).
   - Whole-library mismatch ($\forall h \in L_{\text{audit}}, S_h(t) > q_h$) -> **Path 3** diagnostic/proposal pipeline (action still executed under common safety shield; proposals run asynchronously / between episodes for future decisions).
   - Compatible models exist and agree on safe optimal action -> **Path 1** (nominal fast path ONLY if nominal $h_0$ itself remains compatible!).
   - Decision-relevant disagreement -> **Path 2** (exploit natural excitation first; execute active probe ONLY if an action $a \in \mathcal{A}_t^{\text{cert}}$ improves decision-relevant information gain $I(C; Y \mid \mathcal{F}_t, \mathrm{do}(a)) - \lambda\,\text{cost}(a)$ by margin $> \epsilon_{\text{probe}}$).
4. **Common Non-Anticipative Backup Certificate**:
   $$\mathcal{A}_t^{\text{cert}} = \left\{ a : \exists\,\text{single non-anticipative backup } \kappa,\ \forall (x, M, \xi) \in B_t \times \mathcal{M}^+ \times \mathcal{W}^+,\ x_{[t,t+H]}^{a,\kappa} \subseteq K \land B_{t+H}^{a,\kappa} \in \mathcal{B}_f \right\}$$
   Explicitly enforce $\exists \kappa\ \forall M$ (NOT $\forall M\ \exists \kappa_M$!). If $\mathcal{A}_t^{\text{cert}} = \emptyset$, forbid probing and execute the previously certified backup (or minimum-risk fallback, logging `infeasible=True` without claiming formal safety).

---

## P0-06 — Three-Level Inheritance Gate, Provisional Lifecycle & Dependency Revocation
1. **Independent Per-Witness Predicate Vectors** on fixed witness set $\mathcal{W}$ (retaining separate truth bits so one old failure never masks another mastered skill):
   - **Level 1 — Task Capability**: reached registered progress tier / completed merge / legal stop.
   - **Level 2 — Hard Outcomes**: `contact_free`, `drivable_area_ok`, `signal_compliant`, `direction_ok`.
   - **Level 3 — Safety Margin Tiers**: nested indicators $\mathbb{I}[m_w \ge b_{c,j}]$ (e.g., clearance $\ge 0.5\text{ m}, 1.5\text{ m}, 2.5\text{ m}$; TTC $\ge 1.5\text{ s}, 2.5\text{ s}$).
2. **Monotone Committed Baseline**: $B_{wk} = \max_{\pi \in \mathcal{C}_{\text{valid}}} b_{wk}(\pi)$ across $P_0$ AND all valid committed historical regimes (never silently lowered!).
3. **Formal Admission Rule**:
   $$G(\pi') = 1 \iff \big(\forall (w,k) \in J_{\mathcal{W}},\ b_{wk}(\pi') \ge B_{wk}\big) \land \big(\forall g,\ \text{LCB}_g(\Delta U) \ge -\delta_g\big) \land \big(\text{LCB}_{\mathcal{V},\text{target}}(\Delta U) > \eta\big) \land \text{DependencyValid}(\pi')$$
   with conservative Hoeffding/paired-bootstrap LCBs over independent witness clusters, $\delta_g = 0.02$, $\eta = 0.01$ (pre-registered before Confirmation).
4. **Three Distinct Lifecycles**:
   - **Common Safety Shield**: filters every live step.
   - **Provisional Proposal**: frozen after 1 support episode failure, evaluated under common shield on the unseen first-encounter test scene (strictly causal, zero test-outcome peeking!).
   - **Formal Commitment**: promoted into persistent library ONLY after passing $G(\pi') = 1$ on independent validation $\mathcal{V}$ + witness regression set $\mathcal{W}$.
5. **Exact Dependency-Graph Revocation**: Track directed provenance `obs -> law -> memo -> cert`. Revoking any `obs` recursively invalidates all dependent descendants without touching unrelated nodes (`other_obs -> other_cert`), restores fallback valid policy without lowering $B_{wk}$, and matches fresh replay from log minus revoked evidence.

---

## P0-07 — Blind Discovery Custody, Primary Endpoints & Statistical Units
1. **Primary Endpoints**: For utility $U \in [0, 1]$ ($U = 0$ on any collision or hard rule violation; normalized capped progress otherwise) comparing Hegel ($H$) against frozen strongest non-structural baseline ($F$):
   $$\Delta_{\text{total}} = \mathbb{E}[U_{H,1} - U_{F,1}], \qquad \Delta_{\text{learn}} = \mathbb{E}\big[(U_{H,1} - U_{H,0}) - (U_{F,1} - U_{F,0})\big]$$
   evaluated hierarchically: (1) safety non-regression bound, (2) $\Delta_{\text{total}}$ LCB, (3) $\Delta_{\text{learn}}$ LCB, (4) ablations.
2. **Independent Statistical Unit**: Full memory-reset continual stream stratified by base seed, traffic seed, and mechanism family (NEVER frames!).
3. **Blind Family Custody**: `circle` is fixed as Dev positive control only; `ellipse_aniso`, `lon_priority`, and non-standard hidden shifts remain sealed until Stage 1C Confirmation.

---

## P0-08 — Verified SUMO (`libsumo 1.27.1`) Adapter Contract & External Validation Scope
Grounded directly in `scout_sumo_interface_report.md`:
1. **Verified Environment**: `/usr/bin/python3` (3.10.12) with `SUMO_HOME=/usr/share/sumo`, `PYTHONPATH=/usr/share/sumo/tools`, `libsumo 1.27.1`, `Torch 2.8.0+cu128 (CUDA)`.
2. **Mandatory CLI Flags & Control Mode**:
   - `--step-length 0.1 --no-warnings --no-step-log --duration-log.disable --collision.action warn --collision.check-junctions true --collision.mingap-factor 0 --time-to-teleport -1`
   - Explicit `speedMode = 96` (full speed-check disable per SUMO 1.27.1 `MSVehicle.cpp`, logged alongside `laneChangeMode = 0`) with explicit adapter-level acceleration clamping (`[-6.0, +3.0] m/s²`), discrete lane-change acknowledgment logging, and explicit departure-blocked classification.
3. **Exact Ground-Truth Event Telemetry**:
   - Physical collision: `simulation.getCollisions()` + `getCollidingVehiclesIDList()`, absorbing termination on first ego collision.
   - Red-light violation: external->internal lane entry matched via `trafficlight.getControlledLinks()` against **post-step** `getRedYellowGreenState(tls)[link] == "r"` (catching yellow->red transitions).
   - Gap-corrected longitudinal TTC: `gap_m = reported_gap + vehicle.getMinGap(follower)`, `ttc = gap_m / closing_speed` (no pseudo lateral jerk on 1-tick discrete lane changes!).
   - Fresh-rerun determinism: never rely on `SaveAndLoad` for counterfactual replay; always rerun from fixed seed/network/begin-time (`25200` for `cologne8`).
4. **Honest Scope Labeling**: Adapter-injected lag/traction shifts test **cross-network & traffic-interaction transfer**; independent external physical/behavioral validation additionally requires **SUMO-native traffic/signal shifts** (aggressive non-yielding social drivers `lcAssertive`/`impatience` + signal timing shifts). Custom composite score is strictly labeled `CustomClosedLoopScore` (never NAVSIM `EPDMS`).
