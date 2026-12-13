# Round 1 — Dec 12–13 Baseline Forensics (`RESULTS_READY`) & Hegel-AD v2 Closed-Loop Architecture Blueprint

- **Project**: Hegel Machine — Autonomous Driving Dialectical Evolution (`hegel-autopilot-v2`)
- **Isolated Branch / Worktree**: `feat/hegel-autopilot-v2` (cleanly branched from `e82f389e1`; concurrent `hegel-cepr-drift` worktree kept strictly read-only)
- **Baseline Source**: Local Codex App campaign `黑格尔机自动驾驶` (`2026-12-12 20:07` – `2026-12-13 02:57`, 59 rounds in `decision_disagreement_20261212/next/`, independently re-verified `verify_study.py PASS` in `2.12 s`, digest `d89ba0808ede06fb`) + EvoAD (`arXiv:2610.23886v1`, Yang et al., Sep 2026)

---

## 1. Executive Summary of Dec 12–13 Verified Results (`RESULTS_READY`)

Over Dec 12–13, a local offline campaign explored how Hegel Machine's dialectical revision relates to **EvoAD** (test-time trajectory refinement via BEV episodic memory + FiLM confidence-gated residual refiner `PAR` + frozen Future-Aware Evaluator `FAE`) and **multi-head per-head confidence + variance-triggered LLM/Hegel takeover**.

### 1.1 Key Verified Empirical Findings (All Independently Re-Checked)
| Study Layer | Setup | Verified Quantitative Result | Honest Boundary / Failure Exposed |
| :--- | :--- | :--- | :--- |
| **1. Residual Revision & Capability Retention (R40–R72)** | CEPR-Drift synthetic histories (`5,800` histories, `29,000` scored sites) | Keeping failure feedback improves accuracy **+5.22 pp** (`82.89% -> 88.11%`); on first-refutation failures **+14.69 pp** (`75.53% -> 90.22%`); synchronous historical reinterpretation needed in **4,026/5,800** histories. | Retaining feedback also regressed `1,033` previously right cases without inheritance gating; `124` laws remained unidentifiable under existing observations. |
| **2. Active Feedback Selection under Disagreement (R1–R11)** | `29,000` successor decisions, matched `5+1` budget, `<=1` recoverable swap | Baseline `25,182` -> Random `+75.5` -> Variance `+107` -> Waiting for high variance **`+152` (`25,334`)**, `0` regressions vs baseline. Withdrawal check: failing to revoke invalidated support leaves `24` stale advance certs & `91` stale slot rights. | Waiting (`+152`) beats earlier version (`+107`) by `+62/-17` (losing `17` previously solved cases when old improvements are also protected). |
| **3. 5-Head Neural Car-Following + NYC Taxi (R12–R22)** | 3 seeds × 5-head MLP on 1D open-loop 4s constant-braking (`5` actuator `(delay, gain)` styles, `2,500` reg / `2,500` shift) + `2,928`h NYC taxi | **Outcome/Safety Inheritance discovery**: on `shift` ep `439` scene `25`, misclassified old draft (class 3) kept **`1.837 m`** clearance; naive label-only revision caused **`-0.080 m` collision**; 3-level inheritance (class + non-contact + 2m buffer) gave **`2.708 m`**. Active swap under 3-level inheritance gained **`+67.7` reg / `+38.7` shift** with **`0` regressions & `0` new contacts**. | (a) Neural variance swap tied same-time uniform random (`+4.67 [-2.17, 11.83]` reg, `-2.00 [-9.00, 4.50]` shift); (b) **NYC taxi**: **92% (`697/759`)** of errors occurred when **all 5 heads unanimously agreed and were wrong**; (c) **64-card LLM blind test**: LLM scored `55/64` (heads) and `58/64` (with physics table), tying flat Bayesian pool (`55/64`) and simple plurality (`58/64`). |
| **4. Routing & Omitted-Regime Stress Test (R23–R59)** | Leave-one-style-out across `75,000` scored sites (`15,000` omitted-truth); `852` wrong legacy consensuses | At `351` fixed slots, prior contradiction memory adds **`+63`** correct (`101 -> 38` errors, `0` regressions). Dual-unknown regime test: forced single-law merge caused `6` wrong edits + `3` collisions; **evidence-incompatibility branching** gained **`+30`** with `0` regressions. | (a) On `852` erroneous legacy consensuses, **`730` stayed compatible** with surviving wrong laws, `27` ambiguous under continuous $(\tau,\gamma)$, `36` quota-blocked -> conditional ceiling **`59/852`** (`25` low-variance!); (b) full early takeover vs unprotected 5-head `hard` had `487` losses & `45` contacts; (c) `8` harmful edits from R28 remained unrecoverable under anonymous 1-bit evidence. |

---

## 2. Forensic Root-Cause Analysis: Why the Dec 12–13 Toy Hit 4 Structural Ceilings

Our read-only code forensics of `next/{neural,routing,regime}/` pinpointed the **exact mathematical reasons** behind every negative result at R59:

1. **Why `730/852` erroneous consensuses remained invisible (1-bit open-loop aliasing)**:
   - `drive_source.py` is **1D open-loop constant-braking classification** (`ACTIONS=[0, 1.5, 3.0, 4.5, 6.0] m/s²`, 41 grid points), returning ONLY a coarse **1-bit threshold** $\mathbb{I}[y \ge u]$ per prefix scene.
   - In real closed-loop driving, executing a trajectory produces **continuous kinematic rollout residuals** $(\Delta s(t), \Delta v(t), \Delta \psi(t), \Delta a_x(t), \Delta a_y(t))$, which falsify an omitted physical law (delay $\tau$, friction $\mu$, tire saturation) in 1–2 steps even when all neural heads unanimously agree!
2. **Why `hard` vs early takeover had `487` regressions & `45` contacts, and why `8` harmful edits occurred (Training-Set Leakage into Base Heads)**:
   - In `heads.py`, each head $h \in \{0..4\}$ was directly supervised on **known style $h$'s conditional label $y(x,h)$ — including the style later "omitted" from the symbolic table!**
   - Consequently, unprotected `hard` vote illegally possessed oracle knowledge of the deleted 5th style, creating an artificial conflict whenever the 4-style symbolic filter overrode `hard`. And because `341/449` (`75.9%`) regular and `329/438` (`75.1%`) shift swappable episodes had **only 1 valid threshold partition (`|opts|=1`)**, variance selection was mathematically forced to tie uniform random draw!
3. **Why LLM blind tests tied flat Bayesian voting (`55 vs 55`, `58 vs 58`)**:
   - On `44/64` cards, the 20 prefix bits already left a singleton hypothesis; on the remaining `20`, all sufficient statistics (`pool`, `conditional`) over a closed uniform-prior 5-class bank were explicitly handed to the LLM, making `argmax(pool)` / plurality **Bayes-optimal under 0–1 loss**!
   - An LLM/structural proposer cannot beat Bayes on a closed 5-class lookup table — its genuine scientific role is **open-world hypothesis / latent-dimension proposal when realized physical residuals falsify the entire existing hypothesis bank**.
4. **Why EvoAD (`2610.23886v1`) has never yet been implemented or compared head-to-head**:
   - EvoAD (`93.36` PDMS on NAVSIM v1, `91.5` EPDMS on NAVSIM v2, but only **`31.31 -> 41.37` EPDMS on closed-loop reactive NavHard**) relies on frozen `SF`/`LatentWM`/`FAE` + static BEV cosine memory (scalar PDMS overwrite) + black-box FiLM coordinate nudge `PAR` ($\bar{y} = y^w + g_t \Delta y_t$).
   - None of the Dec 12–13 experiments actually built closed-loop driving or implemented a faithful `EvoAD` comparator!

---

## 3. Proposed Hegel-AD v2 Architecture & Experimental Protocol (For `6.3 Astra Pro` Stress-Test)

We have verified immediate access to **local RTX 4060 GPU (CUDA) + 32-thread CPU**, **Eclipse SUMO 1.27.1 + C++ `libsumo`**, calibrated real urban multi-lane maps (**RESCO `cologne8`/`ingolstadt21`** and **Changsha 5G signalized multi-lane corridor**), plus idle remote cluster nodes (`jtl110gpu` 2×12GB GPU, `jtl110cpu/cpu2` 256 CPUs).

### 3.1 Dual Zero-Leakage Closed-Loop Driving Testbeds

#### Testbed A (Mechanistic & Analytical Subsumption Core): **`bicycle2d` — 2D Coupled Dynamic-Bicycle Multi-Lane Highway/Merge**
- **Closed-loop simulation**: Continuous 2D dynamic bicycle ego (`x, y, v, yaw, yaw_rate, steering, accel`, `dt = 0.05 s`, closed-loop replanning every `0.2 s` over `T = 6.0 s` episodes) interacting with multi-lane reactive IDM/MOBIL traffic (3 lanes, braking leads, cut-ins).
- **Strict Zero-Leakage Nominal Training ($P_0$)**: Base 5-head neural trajectory-scoring/dynamics planner trained **exclusively on nominal dry-road linear/decoupled dynamics** ($\mu_0 = 0.90$, actuator delay $\tau_0 = 0.05\text{ s}$, no friction-circle coupling).
- **4 Unseen Out-of-Library Test Regimes (Never Seen in $P_0$ Training!)**:
  1. $R_\tau$ (**Actuator Lag**): Pure longitudinal brake/steer lag $\tau \in [0.25, 0.50]\text{ s}$.
  2. $R_\mu$ (**Low-Friction Wet/Ice**): Traction cap $\mu \in [0.25, 0.45]$ during straight braking/steering.
  3. $R_{\tau\mu}$ (**Coupled Tire Friction-Ellipse Evasive Maneuver — Nonlinear Interaction $H_\alpha$**): Simultaneous emergency braking + swerving under $\sqrt{F_x^2 + F_y^2} \le \mu F_z$ + lag $\tau$.
     - *Exact scientific discriminator*: Pure straight braking ($v \ne 0, w = 0$) and pure dry lane change ($v = 0, w \ne 0$) look **additive** ($\alpha = 0$), where EvoAD's coordinate nudge `PAR` and additive learners succeed; on **evasive brake-while-steer** ($vw \ne 0$), linear/additive residual nudges exceed the friction circle and collide/spin out, whereas **dimensional lifting** to coupled friction-ellipse dynamics recovers exact nominal $H_{\text{old}}$ as $(\tau, \mu) \to (\tau_0, \mu_0)$ and generalizes zero-shot to unseen $(v, w)$ combinations!
  4. $R_{\text{adv}}$ (**Identical-Geometry Opposite-Mechanism Aliasing**): Matched initial scene geometry $(x_0, y_0, v_0, \text{neighbors})$ paired across opposite hidden dynamics (dry aggressive cut-in vs icy yielding lead) to directly test static scene-embedding aliasing vs causal hypothesis scoping.

#### Testbed B (External Real-Network Independent Physics Benchmark): **`sumo_ego` — Closed-Loop Urban Multi-Lane Ego Driving in C++ `libsumo`**
- **Independent simulator** (`libsumo 1.27.1`, zero shared dynamics equations with our Python agents): Ego controlled directly in closed loop (`speedMode=0`, `laneChangeMode=0` so collisions, TTC violations, red-light violations, and comfort/jerk are genuine) on calibrated real multi-lane urban networks (`RESCO cologne8` and/or `Changsha 5G signalized corridor`).
- **Sequential Continual Stream** (strict chronological no-leakage evaluation, separating same-scene retry from unseen-scene first encounter!):
  `Nominal P0 -> First Failure (Shift A: brake lag/friction cap) -> Unseen Shift A -> Alias Opposite-Mechanism Shift B (aggressive non-yielding cut-in / yellow-light dilemma) -> Return to Nominal P0 (Regression Check) -> Unseen Joint Shift A+B`.
- **NAVSIM-Aligned Metrics**: `NC` (No-Collision), `DAC` (Lane/Red-Light Compliance), `TTC` ($\ge 1.5\text{ s}$), `Comfort` (jerk/accel), `EP` (Ego Progress), composite `EPDMS`, **plus**:
  - **Paired $P_0$ 3-Level Inheritance** ($\Delta \text{EPDMS}_{P_0}$, $\Delta \text{NC}_{P_0} \ge 0$, **zero new collisions on previously collision-free $P_0$ episodes**, even where nominal trajectory had imperfect progress/comfort!);
  - **Unseen Same-Mechanism Transfer** (first-encounter gain after 1 failure episode);
  - **Counterfactual Withdrawal Attribution** (revoking discovered hypothesis reverts transfer gain and exposes stale safety certificates).

### 3.2 Hegel-AD 3-Path Architecture & Fair Competing Hypotheses

All methods start from the **exact same frozen $P_0$-trained 5-head neural planner + candidate trajectory generator** (`K` kinematic trajectories scored by 5 diverse bootstrapped/calibrated heads maintaining decomposed uncertainty: intra-head calibrated confidence $p_h$, Bayesian hypothesis reliability $P(h|\mathcal{D})$, and inter-head epistemic disagreement $\text{Var}_h$):

1. **`Base-Nominal`**: Frozen 5-head planner + nominal safety filter.
2. **`EvoAD-Faithful`**: Faithful closed-loop implementation of EvoAD (`2610.23886v1`): Safety Filter + frozen `LatentWM`/`FAE` + scene-embedding cosine episodic memory (strictly overwritten on scalar EPDMS) + offline-trained FiLM confidence-gated residual refiner (`PAR`: $\bar{y}_t = y_t^w + g_t \Delta y_t$) re-ranked by `FAE`.
3. **`Bayes-Flat-Closed` (Strong Non-Dialectical Control)**: Calibrated 3-quantity uncertainty + online recursive parameter estimation (EKF/RLS over the **nominal** linearized dynamics parameters) + variance-gated conservative fallback. *(Honest benchmark: tests how much calibrated Bayes/online-sysID achieves WITHOUT open-world structural lifting or 3-level inheritance.)*
4. **`Hegel-AD` (3-Path Dialectical Aufhebung)**:
   - **Path 1 — Verified Nominal**: Fast base planner execution when realized trajectory residual $R_{\min}(t) = \min_{h \in L} \mathcal{L}_{\text{kin}}(\hat{\tau}_h, \tau_{\text{obs}}) \le \epsilon_{\text{cal}}$ and epistemic disagreement is low.
   - **Path 2 — High Epistemic Disagreement (In-Library Conflict)**: Safe discriminating micro-probe (constrained inside the intersection of surviving hypotheses' safety envelopes!) + Bayesian belief update + **3-Level Inheritance Gate**.
   - **Path 3 — Unanimous-Error / Whole-Library Falsification (Open-World Aufhebung)**:
     - Triggered **even when inter-head variance $= 0$** whenever realized physical rollout residuals exceed calibrated noise floor across ALL surviving hypotheses ($R_{\min} > \epsilon_{\text{cal}}$).
     - **Earliest-Divergence Localization**: Identifies exact step $t^*$ and kinematic channel where nominal dynamics failed.
     - **Open-World Residual Proposal (Head-to-Head Competing Proposers)**:
       - `Hegel-AD-Symbolic`: Sparse structured physical residual discovery over candidate nonlinear/lag/saturation operators (zero LLM cost).
       - `Hegel-AD-LLM` (strictly isolated anonymized residual prompt; run only on verified OOD falsification events after `check-pre-experiment`!): Proposes novel latent physical variables/residual dynamics & discriminating predictions **beyond pre-tabulated classes**, verified in sandboxed kinematic replay before admission!
     - **Dialectical Revision & Historical Reinterpretation**:
       - Chooses **Recalibrate** vs **Conditioned Branch** (with falsifiable entry/exit guard $S$ when evidence is mutually incompatible) vs **Dimensional Lift ($z$)** (requiring **limit subsumption** $H_{\text{lifted}}(z \to z_0) = H_{\text{old}}$ + out-of-axis validation gain).
       - **Zero-Leakage Historical Replay**: Partitions past episodes into `(exact-z, interval-z, unknown-z)` without outcome-label backfilling.
       - **3-Level Inheritance Gate**: Candidate revision is admitted **iff** it achieves zero capability/safety regression on a frozen $P_0$ witness set (no new collisions, no DAC violations, no mastered-EP loss), and supports exact **Counterfactual Withdrawal** (`revoke(h)`).
5. **Mandatory Ablations (Prune Any Non-Contributing Module)**:
   - `w/o Path 3 Residual Audit` (variance-only trigger);
   - `w/o 3-Level Outcome Inheritance` (scalar EPDMS overwrite);
   - `w/o Incompatibility Branching` (forced single-law merge);
   - `w/o Historical Reinterpretation` (future-only update);
   - `w/o Counterfactual Withdrawal`.

---

## 4. Specific Questions for `6.3 Astra Pro` (Adversarial Pre-Build Critique)

Please conduct a ruthless, concrete, publication-grade review of both the Dec 12–13 baseline forensics and our v2 blueprint:
1. **Fatal Flaw / Reviewer-Kill Check on `bicycle2d` & `sumo_ego`**: Are there any subtle leakage, identifiability, or circularity flaws (e.g., making `Hegel-AD-Symbolic`'s operator library unfairly tailored to `bicycle2d`'s friction circle while handicapping `EvoAD-Faithful` or `Bayes-Flat-Closed`)? How do we make **`EvoAD-Faithful`** and **`Bayes-Flat-Closed`** maximally strong, non-strawman controls?
2. **Exact Formulation of the 3-Level Inheritance Gate in Closed-Loop Continuous Control**: In discrete braking, pointwise non-regression over 3 binary predicates (`label`, `g_min>0`, `g_min>=2`) was exact. In continuous closed-loop driving (`bicycle2d` & `sumo_ego`), what is the cleanest, non-trivial, mathematically sound formulation of **Capability + Outcome/Safety Inheritance** (and how should it avoid collapsing to an overly conservative "freeze everything" policy)?
3. **Unanimous-Error Trigger Calibration & Safe Active Probing**: How should we calibrate the whole-library residual threshold $\epsilon_{\text{cal}}$ (e.g., conformal prediction / split-conformal calibration on $P_0$ rollouts) so Path 3 catches unanimous OOD failures with bounded false-alarm rate under observation noise, AND how should Path 2's active probing stay provably safe?
4. **LLM vs Symbolic Proposer Fair Test**: What exact experimental design distinguishes genuine **open-world hypothesis proposal** by an LLM (`Hegel-AD-LLM`) from `Hegel-AD-Symbolic` without rigging the operator dictionary in either direction (e.g., blind hidden dynamics outside a fixed polynomial basis, or natural-language/structured physical diagnosis)?
5. **Execution Priority & Scope Check**: Should we build and prove `bicycle2d` first (Stage 1: full closed-loop + EvoAD + Bayes-EKF + Hegel-AD + ablations on Dev, audited before Confirmation) and then run `sumo_ego` (`libsumo` `cologne8`/Changsha 5G) as Stage 2 external validation — or tighten the joint contract right from Stage 1? Identify any P0 design defects we must fix BEFORE dispatching coding to Codex `gpt-6.3-astra @ ultra`.
