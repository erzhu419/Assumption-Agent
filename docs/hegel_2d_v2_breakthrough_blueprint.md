# Breakthrough Blueprint — Hegel-2D v2: Safe Non-Stationary Two-Axis Epistemic Maintenance

**Date**: 2026-12-30  
**Posture**: **Offensive Sequel Blueprint** (targeting a flagship `ICML` / `NeurIPS` / `JMLR` / `TMLR` contribution extending the 61-page `Hybrid-2D` monograph). We explicitly want sharp mathematical attacks, hidden failure traps, and concrete upgrades that make this **break out**, NOT defensive narrowing!

---

## 1. Repository Provenance, Reusable Assets & Sibling Differentiation (Anchor 1)

- **GitHub Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active Branch**: `feat/hegel-2d-v2` (branched cleanly from frozen `feat/hegel-2d-hybrid @ 60ccfe5b4ed5f7c991e60fafd3db139d23230287`)
- **Zero-Touch Frozen Parent (`0` bytes diff enforced in `Hegel Machine/`)**:
  - `Hegel Machine/paper/hegel_unified_2d/main.pdf` (61-page unified monograph; `ORIGIN_GENESIS.md`, `PAPER_PLAN.md`, `sections/05_synthesis_related_limitations_conclusion.tex`)
  - Reusable frozen code references inside `Hegel Machine/scripts/` and `src/hegel_machine/cognition/`:
    - `m13_real_science_guard.py` (public request boundary, convex simplex risk weighting, `CVaR90` & `R^2` metrics, frozen V1 real-science lineages: TU Delft Yacht, NASA Airfoil, NOAA, C-MAPSS `FD003`)
    - `m13_m2_environments.py`, `m13_m2d_compiler.py`, `m13_m2d_journal.py`, `m13_pilot_arms.py`
    - `hegel_machine/cognition/m13_observation_design.py` (`ProspectiveRisk`, `RiskLimits`, `RiskSnapshot`)
- **Strict Non-Overlap Across All 8 Sibling Branches (`0` cross-branch edits)**:

| Sibling Branch | Scope | Why `feat/hegel-2d-v2` Is Completely Distinct |
| :--- | :--- | :--- |
| `feat/hegel-2d-hybrid @ 60ccfe5b4` | Frozen 61-p monograph (static linear calibration, manual guards, separate H/V suites, `4.61×` CPU overhead) | `Hegel-2D v2` directly resolves its 3 major open limitations in ONE coupled non-stationary closed loop |
| `feat/hegel-o2o-universal` | `Qwen3-4B` RLVR weight internalization + discrete ATMS schema lifts on `node007` | Zero LLM training; continuous physical dynamics, conformal safety envelopes & state-space Kalman filtering |
| `feat/hegel-bidir-llm @ b10928cb5` | Frozen `FROZEN_NEGATIVE` study on text failure memory inside LLM prompts | Zero prompt blacklists; mathematical guards & state-space resets |
| `feat/hegel-rrht-geist @ ea5987c8d` | Archived Track A/B + `DiscoverPhysics` 10-law single-tree `STOP` | No static single-tree precision claim against `Flat-BMD` |
| `feat/hegel-2d-dualprior @ 0760f605a` | Archived Domain A/B Exp 1 `STOP` (+ Track C stiff-ODE test running separately) | Leaves *from-scratch offline ODE search* completely; focuses on *continual online safe deployment, calibration & consolidation* |
| `feat/hegel-cepr-drift` | Jacobian-free software/planning DAGs (`IN_SUPPORT/OUT_OF_SUPPORT/REFUTED`) | Continuous physical laws + conformal coverage guarantees + coupled state-space Kalman-vs-regime attribution |
| `feat/dpdt-v2-transport @ 11cd12141` | Offline counterexample pivot discovery / scoped attribute transport | Online non-stationary deployment maintenance with coupled H/V fault disambiguation |
| `feat/hegel-dq-science` / `feat/hegel-2d-bprr` | Physical lab optical interrupts / Lean `v4.15.0` formal theorem maintenance | General continual physical/scientific deployment loops |

---

## 2. Original Conception, Evolution Arc & Exact `Hybrid-2D` Gaps Attacked (Anchor 2)

From `Hegel Machine/paper/hegel_unified_2d/ORIGIN_GENESIS.md` and the user's three first-principles intuitions (2026-12-29), we learned a decisive empirical lesson across 5 earlier prototypes (`hegel-bidir-llm`, `Track A`, `DiscoverPhysics 10-law`, `Domain A`, and `Domain B Exp 1`):
> **Where these 3 ideas fail**: Inside *from-scratch static search* where a cheap direct forward proxy exists (`Flat-BMD` for small pools; `Successive Halving` for smooth non-stiff ODEs).  
> **Where these 3 ideas belong — and have NO `Successive Halving` competitor**: Inside **long-horizon continual deployment of already-discovered scientific laws** under simultaneous *covariate extrapolation*, *gradual sensor drift*, *abrupt instrument faults*, and *physical regime shifts* — literally the **exact three open limitations** published in `Hybrid-2D` (`05_synthesis_related_limitations_conclusion.tex`, Limitations 4, 5, 6, and 8)!

| `Hybrid-2D v1` Published Weakness | User's Original Intuition | **`Hegel-2D v2` Breakthrough Pillar** |
| :--- | :--- | :--- |
| Unguarded passive V1 extrapolated to **`CVaR90 = 47.73`** (`R² = -150 / -1625`); `M2b` selective routing still relied on ad-hoc risk features without formal online coverage guarantees | **Reverse tree extracted from forward tree + adaptive robustness** (*"exclude the impossible/delusion zone; adapt uncertainty sets per regime"*) | **Pillar 1 — Reverse-Extracted Conformal Delusion Guards $g_m^-(x)$** |
| Vertical calibration in `Hybrid-2D` assumed static/linear parameters (and separate horizontal vs. vertical testbeds — Limitation 8!); abrupt faults lacked state-space dynamics | **Geist/Kalman convex prior blending + contradiction-triggered unloading** (*"smoothly blend with priors under noise; unload immediately on contradiction"*) | **Pillar 2 — Coupled Vertical Change-Point Kalman Calibration & 2-Axis Attribution** |
| Limitation 4: **`4.61×` Python CPU (`4.51×` wall)** bookkeeping overhead vs. lightweight Flat FIFO, causing Flat FIFO to beat Hegel 2D on `8/12`–`12/12` cells | **Periodic retrospective re-branching** (*"periodically review where earlier splits should have been made or merged"*) | **Pillar 3 — Sleep-Phase Retrospective Consolidation & Compiled Vectorized Guard Dispatch** |

---

## 3. Core Architecture: The Coupled Three-Pillar Loop

Let the active deployed system maintain a library of executable physical law nodes $\mathcal{H}_t = \{(f_m, \theta_m, \Sigma_m, g_m^-, \alpha_m)\}_{m=1}^{M_t}$ (horizontal axis) coupled with a live vertical sensor/observation-contract state $(\mathbf{b}_t, \mathbf{P}_t)$ (affine gain/bias/scale/delay drift parameters $\mathbf{b}_t \in \mathbb{R}^d$, covariance $\mathbf{P}_t \succ 0$):

$$\hat{y}_t = \mathcal{C}(\mathbf{b}_t) \circ f_{m_t}(x_t; \theta_{m_t})$$

### Pillar 1 — Reverse-Extracted Conformal Delusion Guards $g_m^-(x)$
For each forward law $f_m$ with local applicability support, we **reverse-extract** its executable **Delusion Set** $g_m^-(x) \in [0, 1]$ (risk of unsafe extrapolation) by combining three zero-label, model-intrinsic signals:
1. **Structural/Mechanism Boundary Risk**: analytic singularity proximity, non-physical sign/domain violation, high Jacobian sensitivity / leverage $h_m(x)$, and cross-family disagreement against limiting-case siblings / wormhole transfers $\max_{k \in \mathcal{N}(m)} |f_m(x) - f_k(x)|$.
2. **Per-Regime Online Conformal Envelope (Retrospective-ACI-style)**: Each law $m$ maintains its own **regime-conditional nonconformity score quantile** $q_{m,t}(\alpha)$ updated online with retrospective residual adjustment (avoiding blind global inflation when only *one* regime shifts!).
3. **Structured Routing (Key Advantage Over Single-Model Conformal Abstention!)**:
   - Standard online conformal (`OnlineSCI`, `Retrospective-ACI`) only has two choices at a shift: **widen intervals blindly** or **abstain**.
   - `Hegel-2D v2` uses the **family of per-law delusion guards $\{g_m^-(x)\}$** to execute **4-way safe routing**:
     - `DEPLOY(m)` if $x \in \mathrm{Safe}(m)$,
     - `SWITCH_SIBLING(k)` if $g_m^-(x)$ fires AND a preserving limiting-case/wormhole sibling $k$ satisfies $x \in \mathrm{Safe}(k)$,
     - `FALLBACK_CONSENSUS` if all local laws are in their delusion zones (preventing `CVaR90 = 47.73` blowups!),
     - `DIAGNOSTIC_PROBE / LOCAL_REPAIR` if uncertainty value exceeds remaining-horizon diagnostic cost.

### Pillar 2 — Vertical State-Space Kalman Calibration + Contradiction Reset + **Coupled 2-Axis Attribution**
This is the **flagship unifying thesis** directly closing `Hybrid-2D` Limitation 8!
- **True State-Space Sensor Model** (finally answering the earlier *"no Kalman without dynamics"* requirement!):
  $$\mathbf{b}_{t+1} = F \mathbf{b}_t + \mathbf{w}_t, \quad \mathbf{w}_t \sim \mathcal{N}(0, Q_t), \qquad y_t = \mathcal{C}(\mathbf{b}_t)(f_{m_t}(x_t)) + \mathbf{v}_t, \quad \mathbf{v}_t \sim \mathcal{N}(0, R_t)$$
  Smooth drift is tracked via exact Extended/Unscented Kalman updates (**convex precision-weighted blending** between prior/previous state $\mathbf{b}_{t|t-1}$ and innovation $\tilde{y}_t$).
- **Contradiction-Triggered Covariance Reset**: When the Normalized Innovation Squared (NIS) $\gamma_t = \tilde{y}_t^\top S_t^{-1} \tilde{y}_t$ crosses a sequential change-point alarm (Page-CUSUM / GLR on innovations), reset covariance $P_t \leftarrow P_{\text{reset}}$ (unloading the stale sensor prior immediately!).
- **THE BREAKTHROUGH — Coupled 2-Axis Fault Attribution (`Vertical Calibration Shift` vs. `Horizontal Physical Regime Shift`)**:
  When predictive surprise fires at time $t$, a **standalone Kalman filter (`BRPC`/`SKF`)** corrupts sensor state $\mathbf{b}_t$ trying to absorb a new physical law, while a **standalone conformal/regime switcher (`OnlineSCI`/`MPS`)** discards a valid physical law just because a sensor drifted or swapped polarity!
  `Hegel-2D v2` **explicitly tests the factored residual signature** across the library $\mathcal{H}_t$ and observation contract $\mathcal{C}(\mathbf{b})$:
  1. **Cross-Law Covariant Innovation** (all laws sharing sensor $s$ suddenly show the same structured residual transform $\mathcal{C}_{\text{fault}}$, OR residual correlates with *sensor channel / timestamp* rather than *physical regime coordinate $x$*) → **Diagnose `VERTICAL_SHIFT`**: reset Kalman covariance $P_t$ (or switch calibration mode: drift/bias/gain/polarity), **PRESERVE all horizontal laws $f_m$ untouched!**
  2. **Covariate-Localized Delusion Excursion** (residual correlates with $x$ crossing $g_m^-(x)$ while *unrelated control channels / in-support anchor probes* stay calibrated under $\mathbf{b}_t$) → **Diagnose `HORIZONTAL_SHIFT`**: route to sibling/limiting-case $f_k$ (or branch new law), **PRESERVE vertical Kalman state $\mathbf{b}_t$ untouched!**
  3. **Ambiguous / Coupled Simultaneous Shift** (both signatures overlap!) → trigger **minimal discriminating check** (active anchor probe vs. regime boundary probe) using Value-of-Information gating, strictly beating both blind vertical reset and blind horizontal branching!

### Pillar 3 — Sleep-Phase Retrospective Consolidation & Compiled Vectorized Guard Dispatch
Directly solves `Hybrid-2D`'s disclosed **`4.61×` CPU / `4.51×` wall-time overhead**:
- **Sleep-Phase Graph Consolidation (every `K` steps on buffered history, zero extra oracle calls)**:
  - Merge redundant sibling branches whose predictions agree within conformal tolerance across observed support,
  - Re-cut mis-placed early split boundaries $g_m(x)$ using the full buffered residual stream (true retrospective re-branching!),
  - Demote dead high-error branches to zero-cost archived limiting cases, keeping the active graph compact ($M_{\text{active}} \ll M_{\text{total}}$).
- **Compiled Flat Vectorized Runtime**: Compile active law guards, conformal quantiles, and Kalman matrices into contiguous NumPy arrays (rebuilt *only* on structural Sleep-Phase commits, never per query!) while keeping the full lineage DAG in cold audit metadata — aiming to cut runtime overhead vs. `Flat-FIFO-Margin` from **`4.61×` → `<= 1.3×`**.

---

## 4. Proposed Coupled Benchmark Suite (Anchor 3)

### Suite 1 — Real Physical Data Lineages (`Hegel Machine/data/`, Zero Synthetic Tricks!)
Reuse `Hybrid-2D`'s exact 4 public scientific dataset families (`m13_real_science_guard.py`):
- **TU Delft Yacht Hydrodynamics** (`R1`), **NASA Airfoil Self-Noise** (`R2`), **NOAA GML Atmospheric Trace Gases** (`L3`), and **NASA C-MAPSS `FD003`** (`L2`) — under **realistic non-stationary deployment streams**: natural covariate extrapolation across Froude/frequency/cycle regimes + injected physical sensor faults (gradual calibration drift, step bias, gain scale jump, polarity flip, noisy dropouts).

### Suite 2 — Coupled 2-Axis Non-Stationary Stress Benchmark (Exact Attribution Ground Truth)
Controlled nonlinear multi-regime physical systems (e.g., piecewise/smoothly switching drag, reaction-yield, thermal-damping, and sensor-coupled oscillators) across **6 hard regimes**:
1. `R1_GradualSensorDrift`: smooth random-walk sensor gain/bias drift, fixed physics.
2. `R2_AbruptSensorFault`: sudden bias jump / gain jump / polarity flip, fixed physics.
3. `R3_PhysicalRegimeShift`: covariate enters new physical regime crossing $g_m^-(x)$, clean sensor.
4. `R4_SimultaneousBoth`: abrupt sensor fault **AND** covariate extrapolation occur within 3 steps of each other!
5. `R5_RepeatedRevisit`: system leaves Regime A → visits B → returns to A (tests preservation of uncorrupted horizontal laws + memory vs. forgetting!).
6. `R6_LongHorizonScale`: `T = 2,000` steps with `M = 64 -> 16` consolidated active laws + overlapping downstream decision margins (tests Pillar 3's `4.61× -> <= 1.3×` speed & memory consolidation!).

### Hard Anti-Strawman Comparators (All Equal-Power, Same Data/Budget/Observations!)
1. **`Frozen Hybrid-2D v1`** (re-implemented adapter / original `m13_real_science_guard` logic)
2. **`Retrospective-ACI`** (Ohn et al., `2511.04275` — standalone online conformal with retrospective adjustment, no Kalman attribution or sibling routing)
3. **`BRPC / SKF Standalone`** (standalone change-point Kalman / switching Kalman filter without horizontal delusion-guard routing)
4. **`Flat-FIFO-Margin`** (the exact strong flat baseline that beat `Hybrid-2D v1` on `8/12`–`12/12` cells at `4.61×` faster CPU!)
5. **`Joint-FullReset`** (resets both sensor state and refits/branches laws on any alarm — measures cost of missing 2-axis attribution!)
6. **`Uncoupled-H+V`** (runs Pillar 1 conformal guard + Pillar 2 Kalman independently **without** factored 2-axis attribution — exact ablation of the unifying thesis!)
7. **Component Ablations**: `V2-NoConformalGuard`, `V2-NoKalmanReset`, `V2-NoConsolidation` (uncompiled graph bookkeeping to measure exact wall-time speedup!).

---

## 5. Verified 2024–2026 Literature & Mechanism Contrasts (Anchor 4)

1. **`OnlineSCI`** (Roquain et al., Aug 2025, `https://arxiv.org/abs/2508.10336`): Online selective conformal inference controlling false coverage proportion under adaptive scores/abstention. Single-model selective abstention; cannot disambiguate sensor drift vs. physical regime shifts or route across limiting-case laws.
2. **`ExAUL`** (Lee et al., Jun 2025, `https://arxiv.org/abs/2506.14067`): Online conformal abstention under non-stationary adversarial bandit feedback. Handles abstention risk, not coupled calibration state tracking or law-graph consolidation.
3. **`MPS` — Online Conformal Model Selection** (Li & Zheng, Jun 2025, `https://arxiv.org/abs/2506.05544`): Maintains a conformal confidence set covering the best forecasting model under non-stationarity. Does not maintain a vertical state-space Kalman sensor contract or perform 2-axis fault attribution / graph consolidation.
4. **`RetroAdj` — Retrospective Online Conformal** (Jun & Ohn, Nov 2025, `https://arxiv.org/abs/2511.04275`): Algorithm 1 (`RetroAdj`) uses leave-one-out retrospective regression adjustment to cut online conformal lag under shift. Directly adopted as baseline `A2` (explicitly marking delay & safety-ledger adaptations); differs from rescoring arbitrary Kalman residuals and lacks horizontal law routing or vertical sensor dynamics.
5. **`COP` — Conformal Optimistic Prediction** (Hu et al., Dec 2025, `https://arxiv.org/abs/2512.07770`): Distribution-informed online conformal prediction avoiding overly conservative bands. Complementary to Pillar 1; lacks coupled Kalman calibration and compiled theory-graph consolidation.
6. **`BRPC` — Online Bayesian Calibration under Gradual & Abrupt Changes** (Xu & Park, May 2026, `https://arxiv.org/abs/2605.06612`): Actively addresses calibration/discrepancy confounding and predictive-evidence restart under smooth drift and sudden jumps. Direct prior-art neighbor for Pillar 2 (corrected from earlier draft mis-citation).
7. **`CASA-KalmanNet`** (Jul 2026, `https://arxiv.org/abs/2607.13387`): AI-aided Kalman filter with neural change-point detection for unmodeled drift. Requires neural CPD training and does not reason over multi-law horizontal scientific graphs.
8. **`SKF` — Switching Kalman Filter for Sensor Corruption** (Mustaev et al., Dec 2024, `https://arxiv.org/abs/2412.06601`): Concurrent observation models for online fault onset detection and correction. Strong inspiration for baseline `A3`; lacks covariate-driven horizontal delusion guards and certified sleep-phase graph consolidation.
9. **`Streaming VB Online CPD`** (Oct 2026, `https://arxiv.org/abs/2610.15309`): Retention-and-reset variational Bayes for linear regression with autoregressive errors. Complementary streaming CPD machinery; lacks coupled multi-law conformal safety routing.
10. **`CPTC` — Conformal Prediction for Time-Series Change** (NeurIPS 2025, `https://proceedings.nips.cc/paper_files/paper/2025/file/12271b64c483ad8f6192eb6aaa102044-Paper-Conference.pdf`) & **`SAMOCP`** (NeurIPS 2024, `https://proceedings.neurips.cc/paper_files/paper/2024/file/d705dd6e77decdc399162d6d5b92f6e8-Paper-Conference.pdf`) & **`COMA`** (Gasparin et al., PMLR v337, `https://proceedings.mlr.press/v337/gasparin26a.html`): Combine switching dynamics, model ensembles, and online conformal prediction; motivate treating `A3: Flat Joint Active IMM + Online Conformal` as the primary rival.
11. **`Heydari, Nyarko & Alam`** (Array 2026, `https://doi.org/10.1016/j.array.2026.101450`): Calibrates adaptive diagnostic supervisors at the stopped-transcript level under exchangeability; localizes our novelty to feasible hidden histories, paid disambiguation under simultaneous cancellation (`R4-Silent`), and certificate-preserving consolidation.
12. **`Sale & Ramdas`** (`https://arxiv.org/abs/2503.16809`) & **`Liu` — Hard Coverage** (`https://arxiv.org/abs/2611.22646`): Adaptive, groupwise, and hard-budget coverage guarantees in distinct settings; contextualize Proposition D's pathwise one-sided group ledger and §1.7 feasible-history DP.
13. **Classic Hybrid Estimation & Active Diagnosis**: **Hofbaur & Williams (2004)** (`https://groups.csail.mit.edu/mers/old-site/papers/Hof-Wil-04-hybridDiagnosis.pdf`) and **de Freitas (2002)** (`https://www.cs.ubc.ca/~nando/papers/aeropf.pdf`) establish conditional Kalman mode estimation and fault diagnosis; our focus is decision-dependent preservation, cancellation lower bounds, and certified consolidation.
14. **`Hybrid-2D` Frozen Monograph** (`feat/hegel-2d-hybrid @ 60ccfe5b4`): Establishes horizontal *Aufhebung* + vertical margin renewal + static guard `CVaR90 = 47.73 -> 3.65`, while disclosing separate H/V suites and `4.61×` Python CPU overhead.

---

## 6. Sharp Breakthrough Questions & Phase-1 Gates (Anchor 5)

### Phase-1 Zero-LLM Breakthrough Gates (Pre-Registered Before Coding!)
1. **Safety & Tightness (Pillar 1 vs. `Hybrid-2D v1` & `Retrospective-ACI`)**: Match or exceed target conformal coverage (`1 - alpha = 0.90`) on real physical lineages AND Suite 2 **while achieving strictly narrower intervals (or higher coverage-weighted utility) and lower `CVaR90` tail risk** than standalone `Retrospective-ACI` and blind fallback.
2. **2-Axis Attribution & Retention (Pillar 2 vs. `Uncoupled-H+V`, `BRPC/SKF`, `Joint-FullReset`)**: Achieve **`>= 85%` fault-type attribution accuracy** across `R1–R4`, **faster post-fault recovery** (`>= 30%` lower regret in the 20 steps post-shift), and **lower collateral forgetting on `R5_RepeatedRevisit`** (preserving uncorrupted laws during sensor faults!).
3. **Runtime Breakthrough (Pillar 3 vs. `V2-NoConsolidation` & `Flat-FIFO-Margin`)**: Achieve **`<= 1.3×` wall-clock runtime** vs. `Flat-FIFO-Margin` on `R6_LongHorizonScale` (`T = 2,000`), crushing `Hybrid-2D v1`'s `4.61×` overhead while matching or beating `Flat-FIFO-Margin`'s net utility!

### Specific Offensive Questions for `6.3 Astra Pro` (Break Through — Do NOT Shrink!)
1. **The Core Theorem Opportunity**: What is the **cleanest, strongest theoretical theorem** we can prove for **Coupled 2-Axis Identifiability & Conformal Safety**? Specifically: under what minimal observability condition (e.g., anchor-vs-regime Fisher angle, or shared-sensor multi-channel rank condition) is a `VERTICAL_SHIFT` provably distinguishable from a `HORIZONTAL_SHIFT` in $O(1)$–$O(k)$ probes, and what finite-sample/pathwise coverage guarantee holds for **per-regime conformal routing + fallback** (avoiding the classic *selection-bias / post-routing coverage breach* when you switch from $m$ to $k$!)?
2. **Strongest Possible Unbeatable Baseline**: Beyond `Retrospective-ACI`, `BRPC/SKF`, and `Flat-FIFO-Margin`, what is the **single most dangerous modern baseline** (e.g., a *single joint SKF+Conformal wrapper* with flat model averaging, or *MPS + Online Kalman*) that an ICML/NeurIPS reviewer would demand we beat — and how do we ensure our benchmark genuinely tests where `Hegel-2D v2` beats it (rather than getting surprised later like we did with `Race-SuccessiveHalving`)?
3. **Real-World Identifiability Trap (`R4_SimultaneousBoth`)**: On `TU Delft Yacht` / `NASA Airfoil` / `NOAA` / `FD003`, what realistic sensor fault vs. physical regime shift pairs cleanly expose Pillar 2 without circular assumptions (and without leaking ground-truth sensor metadata)?
4. **Sleep-Phase Consolidation Math**: What exact merge/split/archive rule guarantees consolidation **never introduces silent regression** on previously certified safe regions while genuinely shrinking active node count $M_t$ and accelerating wall-clock dispatch?
5. **Fastest Decisive Phase-1 Prototype**: Give us the **leanest, sharpest 1-week zero-LLM Phase-1 prototype** (exact equations, exact 6–8 arms, exact primary metrics & kill-switch) so we verify all 3 pillars in ONE clean pass before investing in live LLM expansion or paper writing!
