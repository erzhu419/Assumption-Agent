# HegelDrive-Contingency — Locked Architecture & Theory Contract (Post-Turn-2)

**Baseline Commit:** `516823d672d61e7826fe8b6e9247c83d1c335c98` (frozen V1 `HegelDrive-2D` CoRL manuscript + engine; **0 bytes diff permitted** outside `Hegel Machine/{src,tests,scripts,docs}/hegel_contingency/`).
**Active Branch:** `feat/hazard-contingency-carla`
**Working Title:** *Learning When to Preserve Maneuverability from Real-World Crash Videos: Selective Hazard Anticipation and Rear-Aware Contingency Planning for Closed-Loop Autonomous Driving*
**Central Research Question:** *Can a driving system learn from other drivers' accidents to recognize when waiting another half-second will destroy its own most valuable remaining safety options?*

---

## 1. Mandatory Narrative & Technical Corrections Locked From Turn 2

Four prior assertions from V3 are **permanently retired** and replaced with rigorous formulations:

1. **Retired:** *"The 559/680 `horizon_censored` cells in V1 E6 prove Bilibili clips lack 2s pre-impact footage."*
   - **Locked Replacement:** Code inspection of `e6_bilibili.py:307-315 -> arena/world.py:231-237 -> arena/rollout.py:164-177 -> scenarios.py:24` proves `559/680` were unresolved 7.2 s simulated rollouts induced by `rear_observed=False`. Real causal pre-incident video survival (`2s / 3s / 4s` duration, clock, 16-frame 10 Hz `grid_ok`, and pre-reveal $S_h^{\mathrm{hidden}}$) is measured directly on the Bilibili corpus (`space.bilibili.com/539418077`) in Stream 1.
2. **Retired:** *"Raw $\Delta A_t = A_t - A_{t+\Delta t}^{\pi_0}$ is mathematically identical to the advisor's steepest safety-boundary gradient."*
   - **Locked Replacement (Proposition 1 — Utility-Level Feasibility & Exact Delay Value):** Because raw $\Delta A_t$ suffers from changing-denominator and redundant-option counterexamples, we fix a terminal maneuver contract grid $Q$ and nested causal policy families $\Pi_{d_2}(h) \subseteq \Pi_{d_1}(h)$ ($d_1 \le d_2$), defining:
     - Utility-level feasibility curve: $A_d(z \mid h) = \sum_{q \in Q} \nu(q)\mathbf{1}\{U_d(q \mid h) \ge z\}$;
     - Exact delay value (Proposition 1): $\mathrm{VoP}_d(h) = J_0(h) - J_d(h) = \int_0^1 \mathbf{1}\{A_0(z \mid h) > 0,\ A_d(z \mid h) = 0\}\,dz$;
     - Total value over base planner: $\mathrm{VoP}_{B0}(h) = J_0(h) - U(\pi_0 \mid h)$;
     - Dual runtime gate: $\mathrm{Activate} = \mathbf{1}[\widehat{\mathrm{VoP}}_{B0} > \gamma_B \land \widehat{\mathrm{VoP}}_d > \gamma_D \land \mathcal{G}(h) = 1]$ evaluated across $d \in \{0.25, 0.5, 1.0\}\text{ s}$.
   - **Advisor's Safety-Boundary Gradient (Unified Without False Equivalence):** Realized rigorously via density-weighted normal boundary displacement $\nabla_u M(u) = \int_{m(\theta,u)=0} f(\theta)\frac{\nabla_u m(\theta,u)}{\|\nabla_\theta m(\theta,u)\|}\,dS(\theta)$, cost-metric optimal step $v^* = R^{-1}g / \sqrt{g^\top R^{-1}g}$ under protected non-regression constraints $g_r^\top v \ge 0$, estimated via paired forward perturbation experiments in CARLA.
   - **Hegelian Non-Regressive Frontier Expansion:** $\Delta M_r = \mu_r(\mathcal{W}_r) - \mu_r(\mathcal{L}_r)$ where $\mathcal{W}_r = \mathcal{S}_r(\pi_{k+1}) \setminus \mathcal{S}_r(\pi_k)$ and $\mathcal{L}_r = \mathcal{S}_r(\pi_k) \setminus \mathcal{S}_r(\pi_{k+1})$, certified independently on root-disjoint confirmation families.
3. **Retired:** *"Our archived TM falsification invalidates all backward/feasibility-guided scenario generation (COSTER, ScenePilot, FREA)."*
   - **Locked Replacement:** The archived TM study (`140971a20`) falsifies detached terminal-state inverse generation as evidence of natural risk under its tested contract; ScenePilot-style recoverable-boundary discovery remains a respected comparator/DEV sampler.
4. **Retired:** *"The architecture already establishes superiority over the 2026 competitive landscape."*
   - **Locked Replacement:** All comparative claims are strictly empirical and gated by matched-budget baselines (`B0`, `B1`, `B1+`, `B2`, `B3`, `Bsim`, `B4a/b/c`, `B5`, `Bforward`, `Bretrieval`) plus the decisive **`G0`–`G6` trigger-signal ablation** (`G0` geometry/TTC, `G1` threat rank, `G2` raw feasible-set shrinkage, `G3` latest feasible deadline, `G4` threat × shrinkage, `G5` pure delay value $\mathrm{VoP}_d$, `G6` video-conditioned $\mathrm{VoP}_d$ + full certification).

---

## 2. Locked Engineering Contracts Across All Four Streams

- **Stream 1 (Bilibili `space.bilibili.com/539418077` Media, Survival & Leak-Free `N1/N2`):**
  - Host provenance receipt (`source_receipt.json`) linking `jtl110gpu2` G1/G5a/G5b/dual-queue ledgers and script hashes.
  - Strict denominator separation (`42,932` raw G1 clips, `26,973` canonical deduplicated population, `3,933` prioritized `ego_front`, `500` representative, `109` R2 historical reference — never summing `3,933 + 26,973`).
  - `16`-frame endpoint-inclusive `10 Hz` (`1.5 s`) causal history (`3.5 / 4.5 / 5.5 s` intact shots for `2 / 3 / 4 s` leads; `40 / 60 / 80 ms` tolerance sensitivity).
  - Enumerate opportunities causally at `0.5 s` cadence BEFORE attaching outcome labels; match `N1/N2` across distinct connected roots with equal clean follow-up (`h + 0.5 s`); enforce 10 operational placebo screens (`position-only AUROC <= 0.55`).
- **Stream 2 (CARLA 0.9.15 + Bench2Drive Firewall + 3 Execution Tracks):**
  - Pin Bench2Drive evaluator & official 220-route XML (`v0.0.4` firewall: ZERO tuning/selection on official 220 routes or `Halos-366`).
  - Mandatory independent evaluator-only raw collision sensor logger (`CollisionLog`, catching `< 0.1 m/s` stopped rear impacts and multi-actor contact chains dropped by Bench2Drive's `CollisionTest`).
  - Three execution tracks: `Track S` (primary observable-state classical planner), `Track P` (privileged `PDM-Lite` reference), `Track N` (sensor-only `VAD` pre-PID trajectory interception + applied-command history update).
  - Eight mandatory live integrity fixtures (`F01`–`F08`) before counting any rescue.
- **Stream 3 (Backward Boundary, Nested 24-Candidate Library, Differential Forward Verifier & `G0`–`G6`):**
  - Nested policy library $\Pi_0^{\mathrm{test}} = \Pi_{\mathrm{imm}} \cup \Pi_{0.25} \cup \Pi_{0.5} \cup \Pi_{1.0}$ sharing immutable policy IDs, common absolute horizon $T$, and identical uncertainty realizations.
  - Analytical inverse $I(D, h; b, \rho)$ + full-horizon rear-gap minimum + finite-width moving conflict corridors + jerk/accel limits (`1.875 d/T`, `60|l|/T^3`) + tracking uncertainty + direct-forward comparator (`Bforward`) with 0 false-safe discrepancies.
- **Stream 4 (4-Command Receipts, Joint Conflict Discovery, Regularized Guard & Multi-Confidence Certification):**
  - Four distinct command receipts $(u_t^{\mathrm{base}}, u_t^{\mathrm{proposed}}, u_t^{\mathrm{selected}}, u_t^{\mathrm{applied}})$; first-divergence $\tau_A = \inf\{t : u_t^{D,\mathrm{applied}} \ne u_t^{B0,\mathrm{applied}}\}$; exposure theorem $P(H) \le P(A)P(H\mid A) + P(C^c)$.
  - Joint conflict discovery detecting 3+ way empty intersections ($\rho(\mathcal{W}) > \epsilon$ even when every pairwise intersection is nonempty) + observable predicate split gain $\mathrm{Gain}(p)$ on frozen physical groupings.
  - Regularized categorical + shrunk covariance `KnowledgeGuard` ($\widehat{\Sigma}_b^{\mathrm{reg}} = (1-\lambda_b)\widehat{\Sigma}_b + \lambda_b D_b + \epsilon I$) with separate `enter`/`exit` hysteresis and maneuver-state-aware safe recovery handoff (physical safety always overrides statistical proximity).
  - General-confidence exact Clopper-Pearson bounds (supporting `97.5%` Bonferroni joint exposure bounds + `95%` marginal bounds), 5-regime ($E, N, R, E_R, T$) independent-root confirmation, `B5` rescue retention $\ge 70\%$, and zero-observed protected harm gate.
