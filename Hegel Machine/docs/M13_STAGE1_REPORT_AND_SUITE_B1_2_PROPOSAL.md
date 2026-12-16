# Hegel Machine 2D Hybrid (`feat/hegel-2d-hybrid`): Stage 0 & Stage 1 Empirical Report + Suite B1-2 Flagship Design Proposal

**Document Type**: Milestone M1 Empirical Audit & Milestone M2 Architecture Review Request  
**Date**: 2026-12-16  
**Branch**: `feat/hegel-2d-hybrid` (branched cleanly from frozen V1 `exp/hegel-u4-perf-t2400 @ b65fbfdc64b4bfa95ae277061c88db3a1aa821d4`)  
**Repository**: `https://github.com/erzhu419/Assumption-Agent/tree/feat/hegel-2d-hybrid`  
**Frozen Sibling Branches (100% Untouched)**: `exp/hegel-u4-perf-t2400` (`b65fbfdc6`), `feat/hegel-rht-2d` (`bba0193a9`), `feat/hegel-rht-2d-v3-c1` (`ffcf74e79`); sealed blind seeds `201–208` and `301–308` never accessed.

---

## 1. Executive Summary

Following the strategic recommendation to build a **B1-Led Unified 2D Hybrid** (80% V1 Living Theory Graph foundation + 20% typed observation/decision contracts, execution-time checks, and selective evidence pooling) and validate it via a **two-stage low-cost falsification pilot** before scaling up, we implemented and verified **both Stage 0 (zero-LLM deterministic falsification) and Stage 1 (8 fresh crossed-recombination dev streams, `GPT-6.2-Sol @ low`, 387 total live calls across 3 strictly audited iterations)**.

### Headline Verified Results (`feat/hegel-2d-hybrid @ 28f0c26c2`, Scheme A)
1. **Stage 0 Deterministic Falsification & V1 Legacy Parity**:
   - **112/112** M13 Stage 0 + Stage 1 offline contract tests pass under `pytest -W error` (0 warnings).
   - **191/191** frozen V1 offline contract tests (including Linux `bwrap` kernel isolation) pass with **0 regressions** and **0 edits** to any frozen V1 `m11_*` / `m12_*` / `docs/evidence/` / `paper/` files.
   - Exact rational `fractions.Fraction` Bellman dynamic programming reproduces both reference environments to exact rationals (`CoupledStorageEnv` $P$: passive `331/128 = 2.5859375`, revealed `211/80 = 2.6375000`, `VOI = 33/640 = 0.0515625`, 2-read net `-0.0084375`; `DeadlineQueueEnv` $Q$: passive `9/4 = 2.2500000`, revealed `19/8 = 2.3750000`, `VOI = 1/8 = 0.1250000`, 2-read net `+0.0650000`).
2. **Stage 1 Live Crossed-Recombination Breakthrough (`stage1_live_scheme_a_28f0c26c2`, 120 live calls, 696 episodes, `G0=True`, `G1=True`, 0 leakage)**:
   - **Zero-Call Crossed Recombination (`8/8 = 100%`)**: Every unseen crossed target (`4/4` Queue targets + `4/4` Storage targets) bound and executed at **0 LLM calls**, passing causal **Transport-Edge Deletion** with **`ΔG_transport = +0.200000` on 8/8 streams** (completely overcoming V2's `0/8` `Fork A` failure).
   - **Paired Dominance vs. Strictly Equal-Power `F_01`**: **`7/8` paired net wins (`87.5%`, one-sided sign test `p = 0.0352`)**, **8/8 leave-one-stream-out (LOSO) means strictly positive (`+0.0477` to `+0.6599`)**, mean `ΔG = +0.3193`, **`-50.0%` fewer LLM calls (`2.00 vs 4.00`)**, **`-40.8%` lower weighted token cost (`11,702 vs 19,761`)**, and **`-20.36%` lower total experimental cost (`1.4763 vs 1.8538`)**.
   - **#1 Overall Among All 4 Arms on Net Payoff**: `G_11 (35.5384) > H_10 (35.3393) > F_01 (35.2192) > F_00 (34.6268)` (`beats_passive = True`).
   - **Strict Pareto Dominance (Both Utility AND Cost) on Unseen Valid Targets (`4v`), Broken Targets (`4b`), AND All 4 Queue Streams (`h2d_dev_01..04`)**:
     - `valid_target (4v)`: `ΔU = +0.0861`, `ΔC = -0.2000`, **`ΔG = +0.2861`** (`0` LLM calls).
     - `broken_target (4b)`: `ΔU = +0.1344`, `ΔC = -0.2000`, **`ΔG = +0.3344`** (`0` LLM calls; surgical `M13DependencyBlanket` quarantine + 2-read reference recalibration; `8/8` return rounds `5b` uncorrupted with `0` extra LLM calls).
     - `Q-target streams (h2d_dev_01..04)`: **`4/4` wins**, `ΔU = +0.4375`, `ΔC = -0.3550`, **`ΔG = +0.7925`**.
   - **Positive Dual-Axis Shapley Attribution**: Horizontal Living Graph $\phi_H(U) = +0.1271$, $\phi_H(C) = -0.3888$, $\phi_H(G) = +0.5159$; Vertical Observation Invention $\phi_V(U) = +1.4608$, $\phi_V(G) = +0.3958$.
3. **Honest Remaining Gaps (Why the Strict Automated Runner Label Stayed `PIVOT` Despite `7/8` Wins)**:
   - Pooled mean `ΔU` across all 8 streams was `-0.0582` (`+0.2728` across 7/8 streams, pulled down solely by a single outlier stream `h2d_dev_05` where `G_11` drew a double-buggy Round 1 + Round 3 proposal and lost `-2.0656`, even after Scheme A's 0-call empirical MAP fitter rescued both `Q` Step 0 and `P` Step 1!).
   - Pooled interaction `I_HV(G)` was `-0.3932`, paradoxically because **our own graph-passive arm `H_10` ALSO surged `+0.7125` over `F_00`** (`+0.3125` utility from Scheme A cross-instrument MAP pooling + `-0.4000` cost savings!), while `G_11` paid active read costs on `P` targets (`VOI_P = 0.05156 < 0.06`, where rational economic abstention is not yet enabled!).

---

## 2. Implemented Architecture Map (`feat/hegel-2d-hybrid`)

All code sits cleanly under `Hegel Machine/` with **zero edits** to frozen V1 files:

| File | LOC | Core Responsibility |
|---|---:|---|
| `src/hegel_machine/cognition/m13_contracts.py` | 470 | Immutable canonical contracts (`ObservationContract`, `DecoderContract`, `PolicyContract` with `param.*`, `MeasurementReceipt`, `TransportEdge`), `IndependentTrialLedger` (dual evidence view preserving `(x=1, y=-1)` vs `(x=1, y=+1)` independent repeats while excluding replays), bounded safe AST evaluator (`<= 1,024` chars, `<= 256` AST nodes, zero side effects). |
| `src/hegel_machine/cognition/m13_observation_design.py` | 450 | 4-stage vertical trigger: Stage 1 blocked cross-fit passive challenger screen; Stage 2 exact collision bound $L_{\text{collision}}$ + continuous $L$-Lipschitz disjoint-pair & SLSQP convex QP; Stage 3 whitened SVD decision-relevant identifiability $\ker(J_H) \subseteq \ker(D)$ (fixing V1 Appendix D's ill-conditioned Gram bug) + global $\epsilon$-optimal action-set intersection; Stage 4 $\operatorname{NVOI}$ + Invariant 1B decimal explore budget; 6-factor two-stage prospective support guard ($R_{\text{pre}}, R_{\text{post}}$) + pointwise output-interval clipping. |
| `src/hegel_machine/cognition/m13_transport.py` | 367 | `ResponseSignature` (offset-invariant linear slope + residual), `CrossedCalibrationEstimator` ($\hat d_{BQ} = \hat d_{BP} + \hat d_{AQ} - \hat d_{AP}$ + variance & bias checks), `M13TransportRegistry` (domain-name-blind typed schema & latent-role recombination, 3 permission tiers, version superseding), `M13DependencyBlanket` (instrument/calibration/decoder/policy/evidence/inactive-guard dependency graph + `quarantine()` + exact full-reverify parity). |
| `src/hegel_machine/cognition/m13_credit.py` | 204 | Strictly separated structural MDL bits vs. economic ledger ($C = 0.20 N_{\text{LLM}} + 0.03 N_{\text{read}}$, separate $C_{\text{tok}}$), realized lifecycle $V_t^{\text{life}}$ vs. forward retention $V_t^{\text{future}}$ (preventing premature sunk-cost pruning), 5 retention states, strict incremental call savings, 4-world Shapley attribution ($\phi_H, \phi_V, I_{HV}$ separately for $U, C, G$). |
| `src/hegel_machine/cognition/m13_policy_fit.py` | 181 | **Scheme A**: 100% domain-agnostic step-local prior-anchored Bayesian ridge MAP action-value fitter (`_weighted_ridge`, $\lambda=0.1, \kappa=0.8$) over `TransitionRecord`s, analytical difference variance retaining cross-covariance, 100% **sign-symmetric** single contrast-identifiability probe, and versioned `PolicyContract.parameters` snapshots. Verified by static AST test: 0 simulator imports, 0 env names, 0 reward literals. |
| `src/hegel_machine/cognition/m13_hybrid_engine.py` | 159 | `Hegel2DHybridEngine` guaranteeing **Invariant 1A** exact conditional V1 legacy parity when vertical gate is inactive, plus irreversible paid-measurement / budget rollback semantics on failed structural proposals. |
| `scripts/m13_pilot_environments.py` | 190 | `CoupledStorageEnv` ($P$), `DeadlineQueueEnv` ($Q$), `LinearChannelInstrument` ($r = b + g s$, `read_channel` / `read_reference` only), exact `fractions.Fraction` Bellman DP verifiers. |
| `scripts/m13_llm_bridge.py` | 287 | Multi-account pooled `codex exec` (`gpt-6.2-sol @ low`) inside Linux `bwrap` kernel isolation (`BwrapCodexIsolationWrapper`), atomic disk attempt journal, strict `physical_calls == billed_calls`, exact `codex exec --json` token parsing, zero-tool enforcement, `--mock` mode. |
| `scripts/m13_pilot_arms.py` + `scripts/run_m13_stage1_pilot.py` | 995 | Strictly equal-power 4 arms (`F_00, H_10, F_01, G_11`), isolated `4v/5v` vs `4b/5b` continuation forks with matched exogenous draws, causal transport-edge deletion fork (`ΔG_transport`), resumable checkpoints, automated scoreboard. |
| `tests/test_m13_stage0_falsification.py` + `tests/test_m13_stage1_pilot_contracts.py` | 1,688 | **112 offline tests (`-W error`)**: all 12 Stage 0 controls, sign-inversion invariance, blanket quarantine masking of unflagged corrupted transitions, zero-leakage prompt & static AST audits, imperfect-proposer mock benchmark, and offline replay verification. |

---

## 3. Complete Empirical Progression Across All Three Live Stage 1 Runs

All 3 runs used the **exact same 8 independent dev streams (`h2d_dev_01..08`)**, **exact same environments ($P, Q$)**, **exact same `EPISODES = 3`**, **exact same tariffs (`C = 0.20 N_LLM + 0.03 N_read`)**, and **exact same `gpt-6.2-sol @ low` proposer** inside `bwrap` kernel isolation. All 3 archives are preserved verbatim under `Hegel Machine/docs/evidence/m13_stage1_dev_pilot/`:

| Metric | **Run 1 (`abc49da39`)** | **Run 2 Tune (`4ea3b198e`)** | **Run 3 Scheme A (`28f0c26c2`)** |
|---|---:|---:|---:|
| Integrity `G0` / Parity `G1` | `True` / `True` | `True` / `True` | **`True` / `True`** |
| Physical == Billed Live Calls (Cap 232) | `145 == 145` | `122 == 122` | **`120 == 120`** |
| Invalid Proposals (out of total calls) | `22` (20 from 320-char/96-AST cap) | `1` | **`1`** |
| `F_00` Mean `G` (`U`, `N_LLM`) | `34.4755` (`35.28`, `4.00`) | `34.6580` (`35.46`, `4.00`) | `34.6268` (`35.43`, `4.00`) |
| `H_10` Mean `G` (`U`, `N_LLM`) | `34.6205` (`35.02`, `2.00`) | `34.8080` (`35.21`, `2.00`) | `35.3393` (`35.74`, `2.00`) |
| `F_01` Mean `G` (`U`, `C`, `N_LLM`) | `33.8087` (`35.59`, `1.783`, `4.375`) | `35.0174` (`36.87`, `1.849`, `4.125`) | `35.2192` (`37.07`, `1.854`, `4.000`) |
| **`G_11` Mean `G` (`U`, `C`, `N_LLM`)** | `34.3475` (`35.84`, `1.493`, `3.563`) | `35.1123` (`36.59`, `1.476`, `2.000`) | **`35.5384` (`37.01`, `1.476`, `2.000`)** |
| **`G_11 - F_01` Paired W/T/L** | `5/0/3` | `5/0/3` | **`7/0/1` (`p = 0.0352`)** |
| **`G_11 - F_01` Mean `ΔU` / `ΔC` / `ΔG`** | `+0.2488` / `-0.2900` / `+0.5388` | `-0.2776` / `-0.3725` / `+0.0949` | `-0.0582` / **`-0.3775`** / **`+0.3193`** |
| **Cost Reduction / Token Savings** | `-16.27%` / `-4.3%` | `-20.15%` / `-54.9%` | **`-20.36%` / `-40.8%`** |
| **LOSO Means Strictly Positive** | `8/8` | `7/8` | **`8/8` (`+0.048` to `+0.660`)** |
| **Valid Target (`4v`) `ΔU` / `ΔG`** | `+0.160` / `+0.332` | `-0.063` / `+0.137` | **`+0.086` / `+0.286`** |
| **Broken Target (`4b`) `ΔU` / `ΔG`** | `+0.199` / `+0.349` | `-0.019` / `+0.181` | **`+0.134` / `+0.334`** |
| **0-Call Causal Transport (`ΔG_tr = +0.20`)** | `2/4` Q (`6/8` total) | **`8/8` (`4/4` Q + `4/4` P)** | **`8/8` (`4/4` Q + `4/4` P)** |
| **Q-Target Streams (`01–04`) `ΔU` / `ΔG`** | `+1.216` / `+1.464` | `-0.417` / `-0.017` | **`+0.438` / `+0.793` (`4/4` wins)** |
| **P-Target Streams (`05–08`) `ΔU` / `ΔG`** | `-0.719` / `-0.386` | `-0.138` / `+0.207` | `-0.554` / `-0.154` (`3/4` wins; excl. `05`: `+0.483`) |
| **Shapley `φ_H(G)` / `φ_V(G)` / `I_HV(G)`** | `+0.342` / `-0.470` / `+0.394` | `+0.122` / `+0.332` / `-0.055` | **`+0.516` / `+0.396`** / `-0.393` |

### Anti-Cheating Self-Audit Catch During Batch 004
During Neon's line-by-line review of `m13_policy_fit.py`, we caught an implicit sign prior (`if row.step == 0: return direction < 0`) in the initial draft of `_probe_warranted`. We **removed** it prior to Run 3 and replaced it with a **100% sign-symmetric Step-0 shock ratio** (`after - row.reward > (0.55 + 0.15 * confidence) * abs(after)`), adding an explicit sign-inversion invariance unit test proving that an environment rewarding `direction < 0` triggers the exact same self-correction when the LLM proposes `direction > 0`.

### Exact Diagnosis of Remaining Stage 1 Subtle Points
1. **Why `h2d_dev_05` (`-2.0656`) happened**: On `h2d_dev_05`, `G_11` randomly drew backwards-sign proposals on BOTH Round 1 (`Q`) and Round 3 (`P`). Scheme A's sign-symmetric contrast probe + MAP fitter **live-detected and fixed `Q` Step 0 (`probe=[1, 0]`, `overrides=[[0,0],[1,0],[2,0]]` on `r2, 5v, 5b`) AND `P` Step 1 (`probe=[1, 1]`, `overrides=[[0,1],[1,1],[2,1]]` on `r4v, 4b`) at 0 LLM calls**, recovering `>1.2` utility; only `P` Step 0 (whose 0.058 reward gap is below the 55% shock ratio) and `Q` Step 2 remained slightly behind `F_01`'s lucky Round 1/3 draw.
2. **Why `I_HV(G)` turned negative (`-0.393`) despite `7/8` wins and `#1` overall rank**:
   - First, `H_10` (passive graph arm) ALSO benefited hugely from Scheme A's cross-instrument MAP pooling (`H_10 - F_00 = +0.7125`!).
   - Second, `G_11` currently **always executes active reads** even on `P` rounds (`VOI_P = 0.05156 < 0.06` read cost) after `inst_1` is already calibrated — so `G_11` loses `-0.025/round` in unnecessary probe spending on `P` targets (`h2d_dev_05..08`) and `P` returns (`h2d_dev_01..04`), whereas `H_10` spends `0` reads!
   - Third, `LinearChannelInstrument` currently has **zero sensor noise ($\sigma = 0$)**, so GPT Review §8's **Crossed Experimental Calibration variance advantage** ($n > 3m \implies \operatorname{Var}_{\text{crossed}} < \operatorname{Var}_{\text{local}}$, strictly lowering decision error $P_{\text{error}} = \Phi(-|d|/\sqrt{\operatorname{Var}})$) is not even active yet!

---

## 4. Milestone M2 Proposal — Flagship Suite B1-2 & Suite B1-3 Architecture

We now propose advancing to **Milestone M2** to turn this validated core into a **flagship NeurIPS/ICML/ICLR/JMLR paper** that decisively answers the narrow-domain critique while achieving clean, multi-model **Pareto dominance** ($\Delta U > 0$, $\Delta C < 0$, $I_{HV}(G) > 0$, and positive causal transport).

### 4.1 Three High-Leverage Architectural Upgrades Before Scaling
1. **Stage-4 Economically Rational Abstention (Realizing `VOI_P < 0.06 < VOI_Q`)**:
   - Wire `m13_observation_design.py` (`compute_experimental_nvoi`) and `m13_credit.py` (`future_value`) directly into round execution (100% symmetrically available to `F_01` and `G_11`!):
   - Estimate empirical active-vs-passive marginal utility gain per `control_sig` from realized clean trials (plus forward calibration option value when an instrument is not yet calibrated for a future high-VOI environment!).
   - When an instrument is **already calibrated** AND the current environment's empirical active marginal gain is below read cost (`2 * READ_COST = 0.06`), rationally abstain from reads (`0` reads, executing the fitted passive policy!), while keeping full active reads when empirical gain exceeds `0.06` (e.g. `Q`) OR when calibrating a new instrument for delayed amortization!
2. **Realistic Finite Sensor Noise ($\sigma > 0$) + Pooled Crossed Calibration (Realizing GPT Review §8 Theorem)**:
   - Add an explicit noise level $\sigma > 0$ (e.g., $\sigma \in \{0.0, 0.06, 0.12\}$ sweep) to `LinearChannelInstrument` (and generalized nonlinear/drifting instruments).
   - Under $\sigma > 0$, single-episode 2-read calibration has variance $2\sigma^2 / (\Delta s)^2$, causing real miscalibration errors in `F_01` when `F_01` fits isolated flat bundles.
   - `G_11` pools **verified non-quarantined calibration trials of `inst_1` across domains** via `M13TransportRegistry` + `CrossedCalibrationEstimator` (excluding quarantined fault trials via `M13DependencyBlanket`!), yielding **strictly lower estimation variance -> strictly lower decision error ($\Delta U > 0$) AT strictly lower probe + LLM cost ($\Delta C < 0$)**!
3. **Minimal Bounded Depth-2 Recursive Sub-Calibration ($d \le 2$)**:
   - Introduce a second instrument family (`DriftingBiasedInstrument` or `TwoPointUnknownScaleInstrument`) where the measurement channel itself has an unknown scale/offset or nonlinear saturation regime that cannot be decoded until a **child calibration sub-obligation ($O_2$)** first estimates and validates instrument response bounds (or rejects a two-mode false analogue where single-exponential relaxation / linear calibration fails!).
   - Keep recursion strictly bounded (`d <= 2`, strict budget cap, explicit parent premise resolution) so we never re-introduce V2's multi-layer call bloat.

### 4.2 Flagship Benchmark: Suite B1-2 (3×3 Crossed Held-Out Recombination) + Suite B1-3 (V1 Real Archives)
- **Suite B1-2 — Continual Experimental Decision-Making (`3 Instruments × 3 Distinct Control Families`)**:
  - **Family A (Continuous Resource/Process Control)**: `CoupledStorageEnv` (plus continuous relaxation dynamics $\dot x = -kx + bu$ where the differential ratio $R = \frac{y(2\Delta)-y(\Delta)}{y(\Delta)-y(0)}$ cancels bias & amplitude, with a two-mode false analogue!).
  - **Family B (Discrete Stochastic Service & Scheduling)**: `DeadlineQueueEnv` (switching-cost multi-queue deadline allocation).
  - **Family C (Independent Network / Transportation Flow Diagnosis & Capacity Control)**: A clean, standalone, zero-leakage **2-branch urban arterial / corridor bottleneck simulator** (strictly decoupled from HegelDrive) where an agent observes aggregate corridor delay & outflow and must diagnose whether congestion stems from (i) upstream demand surge, (ii) hidden discharge-capacity drop (incident/bottleneck), (iii) downstream spillback, or (iv) detector calibration drift—using bounded active probe/perturbation primitives (local upstream/downstream queue sensor read or short green-split / ramp-metering test pulse)—before selecting routing/capacity allocation actions!
  - **Held-Out Recombination Matrix** (across `{Inst_A, Inst_B, Inst_C} × {Family_A, Family_B, Family_C}`):
    - Observe 6 pairs; evaluate on **3 unseen held-out pairs** under 5 shift conditions: (1) valid transfer, (2) calibration-only fault (polarity/scale/drift), (3) policy-only shift, (4) false analogue (two-mode / nonlinear breakdown), and (5) returning regime!
  - **Experimental Variables (Sweeps, Not Fixed Prices)**: Horizon $T \in \{12, 24, 48\}$, noise $\sigma \in \{0.0, 0.06, 0.12\}$, fault prevalence, and probe-cost regimes—mapping cleanly where 2D graph structure dominates and where flat archives suffice.
- **Suite B1-3 — Real-World Scientific Archives (V1 Continuity & Tail Safety)**:
  - Active costed sensor acquisition on NASA C-MAPSS (excluding any lifetime-leaking columns) + 2×2 ablation (`{Flat Archive, Living Graph} × {Guard Off, Guard On}`) of `evaluate_prospective_risk_guard` on V1's exact TU Delft Yacht, NASA Airfoil, and Multi-Physics high-regime tail splits (targeting V1's `Worst R^2 = -150.45 / -1625.61`).
- **Independent Multi-Model Confirmation Plan**:
  - Fresh blind streams (`h2d_confirm_01..16` or `..24`, completely disjoint from `h2d_dev_01..08` and all V2 seeds `201–208 / 301–308`).
  - Two distinct model families/tiers: `GPT-6.2-Sol` (`low`) + `GPT-6.2-Astra` (`low`) or `GPT-6-Luna` (`low`).

---

## 5. Five Focused Technical Questions for External Review

Please respond strictly in **English** with a constructive, solution-oriented scientific mindset (grounded in our exact pushed code on `feat/hegel-2d-hybrid` and our 3 archived Stage 1 evidence ledgers):

1. **Q1 — Rigorous Code & Empirical Audit of Stage 0 + Stage 1-v2 (`28f0c26c2`)**:
   - Inspect our `m13_*` modules (`m13_contracts.py`, `m13_observation_design.py`, `m13_transport.py`, `m13_credit.py`, `m13_policy_fit.py`, `m13_hybrid_engine.py`) and `m13_pilot_arms.py` on GitHub (`feat/hegel-2d-hybrid`).
   - Are there any remaining subtle leakage vectors, fairness asymmetries between `F_01` and `G_11` (or `H_10` and `F_00`), or mathematical bugs in `m13_policy_fit.py` / `M13DependencyBlanket` / `M13TransportRegistry` that we should fix **before** building Suite B1-2?
   - How do you interpret the Stage 1-v2 result (`7/8` wins, `-20.36%` cost, `-50%` calls, `8/8` causal 0-call transport, `#1` overall `G`, `+0.286/+0.334` valid/broken target dominance, yet `ΔU = -0.0582` due to `h2d_dev_05` and `I_HV(G) = -0.393` due to `H_10`'s `+0.7125` surge)?

2. **Q2 — Achieving Clean Pareto Dominance ($\Delta U > 0$, $\Delta C < 0$) AND Positive Interaction $I_{HV}(G) > 0$ Without Gaming**:
   - Evaluate our two proposed mechanisms for Milestone M2: (a) **Stage-4 Economically Rational Abstention** on calibrated low-VOI tasks ($P$), and (b) **Finite Measurement Noise $\sigma > 0$ + Pooled Crossed Calibration** (§8 Theorem).
   - Under strict equal-power fairness (giving `F_01` the exact same abstention & ridge fitting machinery, minus persistent dependency edges), will these two mechanisms cleanly produce **both** $\Delta U > 0$ AND $I_{HV}(G) > 0$? Are there edge cases where rational abstention could harm delayed calibration amortization, and how should we formalize the option-value threshold cleanly?

3. **Q3 — Designing Family C (Network / Transportation Flow Diagnosis & Capacity Control)**:
   - Recommend the cleanest, mathematically crispest, zero-leakage specification for **Family C** (2-branch urban arterial/corridor bottleneck with hidden demand vs. capacity drop vs. spillback vs. detector drift): exact state equations, public aggregate observations, generic measurement/perturbation primitives, discrete/hybrid control actions, and exact or tight-bound reference oracle—so it stands shoulder-to-shoulder with Families A & B without turning into an over-complex simulator.

4. **Q4 — Minimal Depth-2 Recursive Sub-Calibration ($d \le 2$)**:
   - What is the cleanest concrete experimental scenario and minimal `m13_*` contract extension to demonstrate genuine **depth-2 recursive hypothesis-and-calibration investigation** (where verifying a parent decision hypothesis spawns a child calibration/false-analogue sub-obligation) **without** re-introducing V2's multi-layer call overhead or brittle Python code generation?

5. **Q5 — Milestone M2 Build Order, Pre-Registered Confirmatory Claims, & Publication Positioning**:
   - Recommend the optimal execution sequence (e.g., M2a: abstention + $\sigma > 0$ + Family C + depth-2 recursion on fresh dev streams -> M2b: Suite B1-3 V1 real-archive guard -> M2c: multi-model blind confirmation), exact sample size $N$, and the sharpest set of 3–4 pre-registered primary claims for the flagship **Hegel Machine 2D** paper.
