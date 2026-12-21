# Turn-2 Merged Master Blueprint (V3): *Learning When to Preserve Maneuverability from Real-World Crash Videos* (`HegelDrive-Contingency` / CARLA 0.9.15)

> **Purpose of Turn 2**: Integrate ALL 6 mandatory architectural revisions (`P0-01`–`P0-06`) and `HegelDrive_Gate0_Protocol.md` from Turn 1, AND supply the complete, freshly pushed (`HTTP/2 200`) GitHub repository context (`516823d67`), exact Bilibili source channel & corpus provenance (`https://space.bilibili.com/539418077?spm_id_from=333.337.0.0`), complete PI + advisor original intellectual genesis, and updated 2025–2026 competitive positioning (`CrashTransfer`, `VLM-AutoDrive`, `Adversa-Plan`, `VLAAD`, `Zheng et al.`, Shuo Feng) for final code-grounded lock-in before Day-1 implementation.

---

## 0. Verified Live GitHub Repository, Branches, Commits & Source Map (`HTTP/2 200` Verified Now)

In Turn 1, `516823d67` and `feat/hazard-contingency-carla` had not yet been pushed to `origin`. Both are now pushed and verified `HTTP/2 200` on GitHub:

- **Repository**: `https://github.com/erzhu419/Assumption-Agent`
- **Active New Branch**: `https://github.com/erzhu419/Assumption-Agent/tree/feat/hazard-contingency-carla`
- **Sealed Parent Commit**: `https://github.com/erzhu419/Assumption-Agent/commit/516823d672d61e7826fe8b6e9247c83d1c335c98`
- **Sealed V1 Manuscript Branch (`feat/hegel-drive-2d @ 516823d67`)**:
  - Sealed CoRL manuscript (8.00p main body, 20p total, 6 vector PDFs, 12 auto-generated tables, 23 verified citations): `Hegel Machine/paper/hegel_drive_2d/main.pdf`, `04_revision_log.md`, `ORIGIN_GENESIS.md`.
  - Reusable / upgradeable V1 engine files (all frozen intact under V1; new CARLA system will build a clean versioned package `hegel_contingency/` reusing/adapting verified primitives without mutating frozen V1):
    - `Hegel Machine/src/hegel_drive_2d/predicate_dsl.py` (`PrefixInvarianceVerifier`, conflict-graph predicate discovery)
    - `Hegel Machine/src/hegel_drive_2d/runtime_policy.py` (`KnowledgeGuard`, `ActionSafetyShield`, `RuntimePolicy`)
    - `Hegel Machine/src/hegel_drive_2d/layer15/bridge_e8.py` (multi-regime bridge certification, Hájek trip-clustered SE, `B0/B1` vetoes)
    - `Hegel Machine/src/hegel_drive_2d/layer15/continuation.py` (4\,s 10\,Hz hybrid continuation)
    - `Hegel Machine/src/hegel_drive_2d/experiments/e6_bilibili.py`, `e6_bridges.py`, `e6_shooting.py`, `e6_tabs.py`
- **Archived Terminal-Manifold Falsification Branch (`feat/hegel-tm-gate0 @ 140971a20`)**:
  - `https://github.com/erzhu419/Assumption-Agent/commit/140971a2067b4ec6199253b56cb689bd26d182db` (`Hegel Machine/src/hegel_drive_tm/` — 428/428 pytest, `P0=0` read-only Codex audit).
- **Wild Bilibili Extraction & Media-Audit Pipeline (`main` / `data_pipelines/crash_extract/`)**:
  - `data_pipelines/crash_extract/g1_media_audit/` (`temporal_audit.py`, `event_dedup.py`, `cross_era_audit.py`)
  - `data_pipelines/crash_extract/g2_vision_geom/` (`stage1_vlm_triage.py`, `stage2a_fast_geom.py`, `stage2b_vlm_sam_partial.py`, `static_bg_vo.py`, `regrade_r2_r3.py`)
  - `data_pipelines/crash_extract/g3_calibration/` (`benchmark_navtrain.py`, `hud_wild_validator.py`)
  - Original advisor–student discussion record: `md/Discuss_with_supervisor_self_drive.md`

---

## 1. Complete Original Intellectual Genesis (PI + Advisor) & Convergence With Turn 1

Our research trajectory evolved through four explicit intellectual sparks — and Turn 1's mathematical formulation ($\mathrm{VoP}(z, r)$ + **Loss of Future Feasibility $\Delta A_t = A_t - A_{t+\Delta t}^{\pi_0}$**) remarkably unifies ALL FOUR sparks into one coherent scientific story:

1. **Spark 1 — Non-Regressive Sublation (*Aufhebung*) & Black-Box Safety-Boundary Hyperplane with Steepest Marginal Return (`md/Discuss_with_supervisor_self_drive.md`)**:
   - Unifying **EvoAD** (`arXiv:2610.23886`) and **The Hegel Machine** (`arXiv:2612.13350`): post-hoc fixes to a frozen autonomous planner must push the **entire safety Pareto frontier outward monotonically** — never fixing scenario A while silently degrading scenario B.
   - **Advisor's Black-Box Hyperplane & Steepest-Gradient Insight**: Treat an end-to-end driving stack as a black box probed indirectly via external physical scenario parameters (e.g., occluded dart-out distance, cut-in gap, speed). Locate the **safe-vs.-unsafe boundary hyperplane** inside the physical parameter hypercube and identify where its **gradient is steepest** — where marginal intervention yields the highest expansion of safe volume ($\Delta \mathrm{SafeVol}$).
   - **Exact Theoretical Convergence With Turn 1**: Turn 1's **Loss of Future Feasibility $\Delta A_t = A_t - A_{t+\Delta t}^{\pi_0}$** (measuring how rapidly continuing along the nominal base planner collapses the normalized feasible contingency parameter set $A_t = \mu(\mathcal{Q}_t^{\mathrm{feas}})/\mu(\mathcal{Q}_t^{\mathrm{reach}})$) is the exact online, causal, dynamic realization of the advisor's steepest safety-boundary gradient!
2. **Spark 2 — Three-Factor Physical-vs.-Behavioral-vs.-Algorithmic Decomposition, Shuo Feng's NADE/D2RL, and PI's Relaxed Terminal-Collision Distribution + Backward Dynamics**:
   - **Advisor's Three-Factor Decomposition**: Physical constraints live in the dynamical transition equations; human road users occupy a bounded **rule-deviation parameter domain $\delta_{\mathrm{rule}}$**; yet in many real crashes, failure is not purely human misbehavior — static and dynamic scene geometry/visibility prevent timely perception and response (*when you detect, how far you see, when you act*).
   - **PI's Relaxed Parameter-Boundary + Backward Dynamics Insight**: Rather than forcing a globally continuous 1-to-1 parameter map over entire multi-second trajectories, anchor on the collision-contact boundary and invert dynamics backward to map reachable failure boundaries in parameter space.
3. **Spark 3 — Honest Empirical Diagnosis of Prior Negative Controls (All on 100% Extreme Cases, `P0 = 0`)**:
   - **Bilibili Wild Crash Corpus (`https://space.bilibili.com/539418077?spm_id_from=333.337.0.0`)**: `1,990` episodes, `215 GB` downloaded on `jtl110gpu2`, `42,932` raw segments / `26,973` deduplicated population / `3,933` prioritized `ego_front` clips (`16 GB` audited under `g5b_geom_v1`).
     - *Controlled data-vs.-model audit (`G3` clean `navtrain` vs. `G1 + G5b` wild Bilibili)*: Upstream funnel collapse (`3,933 -> 109 R2`, `G_pose = 48/3,933 = 1.22%`) was ~60–70% local monocular depth/VO weakness (`DA3METRIC-LARGE` wild HUD `MAE = 79.5%`, `UniDepth-v2` `MAE = 73.7%` vs. `4.7%–9.6%` on clean `navtrain`; `1,085/3,933 = 27.6%` recovered rotation + relative translation yet failed metric scale; upgrading CPU tracking/SAM alone jumped `G_object` 42× `19 -> 797`) + ~30–40% uploader editing (`95,513` jump cuts, `81,933` slow-mo, `32,777` interstitial cards, `46.3%` uncertain/corrupted clocks).
     - *Downstream `109 -> 0/109` collapse in `E6`*: ~100% irreducible missing physical variables (`109/109` front-only `rear_observed = False` locking shield braking to `2 m/s²`, plus `559/680 = 82.2%` horizon-censored cells).
   - **Detached Terminal-Contact Backward ODE Inversion (`hegel_drive_tm @ 140971a20`, 47,040 runs, `P0 = 0`)**: Detached inverse search lost to forward shallow-contact search across all 3 objectives (`H_S 192 < F_S 258`, `F_D 116 < F_S 258` on 24/24 parents, merge 4-history fibers `5/36`) due to visibility-prefix loss, Jacobian prior distortion, and reactive-traffic dissolution.
   - **Sealed `HegelDrive-2D` V1 (`516823d67`)**: Proved strong harm suppression (`44 -> 2` NC failures, `+0.316 pt` over `M_10`, `4.88×–5.61×` rescue enrichment), yet tiny direct gain (`+0.015 pt`) because frozen 256-anchor reranking cannot execute upstream continuous preventive maneuvers.
4. **Spark 4 — PI's Human-Cognitive Decoupling Breakthrough ("Mental Imagination / 脑补 + Decoupling")**:
   - Humans learn powerful defensive driving from incomplete, edited, front-only Bilibili dashcams because they **(a) decouple front-view pre-incident hazard anticipation (`2–4 s` early) from live 360° deployment state (rear mirror & side clearance)**, **(b) mentally imagine bounded latent threats selectively ONLY on high-risk precursors** (shattering the Phantom-Agent Conservatism Dilemma), and **(c) act upstream to preserve future maneuverability** rather than attempting millimeter-exact `0.5 s` emergency miracles.

---

## 2. Updated 2025–2026 Competitive Landscape & Exact Scientific Positioning

Integrating Turn 1's freshly identified 2026 competitors alongside `CrashTransfer` and `VLM-AutoDrive`:

| Competitor | Core Capability | Exact Limitation / Differentiation for `HegelDrive-Contingency` |
| :--- | :--- | :--- |
| **`CrashTransfer`** (Nakamura et al., `arXiv:2612.03058`, Dec 2026) | Transfers dashcam crashes into fleet scenes & 3DGS (`Halos-366`) for closed-loop **evaluation** against replayed peers. | Stops at evaluation; does not learn selective deployment decisions or reactive-rear-aware contingency policies. We use `Halos-366` paired crash-vs.-nominal (`source_clip_id`) twins strictly as `EVAL_ONLY` external transfer evidence. |
| **`VLM-AutoDrive`** (Bhat et al., NVIDIA, `arXiv:2603.18178`, Mar 2026) | Post-trains Cosmos-Reason1-7B (CoT/VQA) on Nexar dashcams for open-loop rare collision **detection/recall**. | Open-loop detection only; no closed-loop `10–20 Hz` control, no 360° rear decoupling, no conservatism/non-regression certification. |
| **`Adversa-Plan`** (`arXiv:2612.03231`, Dec 2026) | Extracts crash knowledge from real egocentric videos into evolving crash memory + counterfactual optimization. | Broad "first real-video-to-policy" claim is off the table; we explicitly include a **`Bretrieval` crash-memory baseline** and differentiate via **Value-of-Preparation $\mathrm{VoP}$ + causal maneuverability-preservation boundary $\Delta A_t$ + exposure-factorized multi-regime certification**. |
| **`VLAAD`** (`arXiv:2603.25946`, Dec 2026) | Learns collision-aware representations from CARLA failures to improve closed-loop neural planners. | Simulator-only failures; we explicitly include **`Bsim` (CARLA-only learned prior)** to isolate real-video (`Bilibili` + `Nexar/DADA`) incremental & sample-efficiency value. |
| **`Zheng et al.`** (`arXiv:2502.06359`), **`What's Hidden Matters`** (`arXiv:2607.00283`), **`Safe Driving in Occluded Env.`** (`arXiv:2510.13114`) | Phantom velocity boundaries, occlusion-importance ranking, probabilistic latent-risk contingency planning in CARLA. | Hand-specified or simulator-only risk priors without real-crash temporal-conjunction transfer or composed multi-regime release certification; we add **`B1+` (Risk-Aware Phantom Contingency)** as a strong robotics baseline. |
| **Shuo Feng et al.** (`NADE` 2021, `D2RL` 2023, *Nature Comm.* 2026) | Naturalistic-adversarial rare-event criticality & dense learning. | Assumes known forward traffic criticality model rather than uncalibrated wild dashcams + decoupled 360° execution. |
| **`Adv-BMT` (NeurIPS 2025), `COSTER` (`arXiv:2609.06433`), `FREA` (CoRL 2024), `ScenePilot` (`arXiv:2605.21168`)** | Backward crash generation & feasibility-guided adversarial scenarios. | Detached terminal synthesis (falsified in our `hegel_drive_tm @ 140971a20`); we replace it with **prefix-anchored causal backward feasibility boundaries** verified forward. |
| **`EvoAD` (`arXiv:2610.23886`) & `HegelDrive-2D` V1 (`516823d67`)** | Post-hoc memory refinement & two-axis empirical certification on frozen rerankers. | Frozen 256-anchor reranking ceilings (`+0.015 pt`); we upgrade `HegelDrive-2D` into **composed closed-loop proactive contingency certification** with exposure factorization $P(H)=P(A)P(H\mid A)$ and $\ge 70\%$ rescue retention. |

---

## 3. Adopted V3 Architecture (Locking In ALL Six Turn-1 Mandatory Revisions `P0-01`–`P0-06`)

We fully adopt Turn 1's central thesis (*"Learning When to Preserve Maneuverability from Real-World Crash Videos"*) and ALL six architectural revisions:

1. **Pillar 1 (`P0-01` Adopted) — Locus-Level `B3`-Residual Temporal Prior & 4-Pool Negative Design**:
   - Prediction unit: observable **candidate hazard loci** $\mathcal{L}_t = \{\ell_1, \dots, \ell_K\}$ with causal `1.5 s @ 10 Hz` history $z_{\ell, t} = (G, K, H, M, Q)$ separated into 3 invariance tiers (topology/order, clock-validated optical features, deployment metric variables).
   - **Residual-over-`B3` learning**: Freeze strong zero-video LLM rule ensemble $s^{(3)}_{\ell,m} = f_{\text{LLM-rule}}(z_{\ell,t})$; train compact temporal encoder $\delta_\theta(z_{\ell, t-1.5:t})$ on Bilibili (`space.bilibili.com/539418077`) + Nexar/DADA to learn **temporal conjunctions, spatial locus prioritization, and uniform-speed-invariant relative emergence phase** $\phi = (t_{\text{reveal}}-t_{\text{cue}})/(t_{\text{ref}}-t_{\text{cue}})$ via matched risk-set ranking loss + interval-censored phase loss.
   - **4 Negative Pools**: `N1` same-source normal, **`N2` context-matched benign lookalikes** (2–4 per positive), `N3` within-event non-conflict loci, `N4` CARLA identical-prefix twins; plus full 12-test shortcut & temporal-equivariance placebo suite.
   - **Physical support vs. video weighting strictly separated**: $\mathcal{U}_m^{\text{phys}}(x)$ from live geometry/dynamics vs. video-informed priority weights $w_m(\xi \mid z)$ (operational envelope $\mathcal{U}_m^{\text{op}} \subseteq \mathcal{U}_m^{\text{phys}}$ with excluded tails still stress-tested!).
2. **Pillar 2 (`P0-02` Adopted) — Causal Nonanticipative Backward Feasibility Boundary & Loss of Future Feasibility ($\Delta A_t$)**:
   - Quantify over **causal policies** $\Pi_T(q \mid H_0)$ (`V_{m,T}(q | H_0)`), NOT anticipatory `max-min`.
   - Use Turn 1's numerically verified piecewise closed-form inverse speed function $I(D, h; b, \rho)$ (`1.42e-14 m/s` max error) with sorted interval unions **preserving disconnected feasible speed components** (pass-before vs. yield-after), intersected with **full-horizon rear-follower relative trajectory protection** $d_R + S_E(h) - S_R(h) - s_R \ge 0$ (catching the `-1.817 m` delayed rear impact!) and analytical stopping/clearance tail verification (`< 2 ms` p99).
   - Activate preventive preparation via **Loss of Future Feasibility $\Delta A_t = A_t - A_{t+\Delta t}^{\pi_0}$** (plus latest verified feasible intervention time margin), directly implementing the advisor's steepest safety-boundary gradient!
   - Include **`Bforward`** (forward-only candidate verifier on the identical lattice at equal compute budget) to prove backward-boundary computational/control value.
3. **Pillar 3 (`P0-03` & `P0-04` Adopted) — Observation-Dependent 360° Contingency Lattice & 3-Track CARLA 0.9.15 Execution**:
   - Observation-dependent branching $\sigma + \rho$ with continuous receding-horizon replanning (commit tick 0 only), quintic smooth prefixes (`T in {1.5, 2.5} s`, `d in {0, 1, 2, 3} m/s`, `l in {-0.4, 0, 0.4} m`) with **exact total acceleration (`1.875 d/T` + base), lateral jerk (`60|l|/T^3`), curvature & tire-friction checks**, lexicographic feasibility $\to$ CVaR risk $\to$ minimal intervention + switching hysteresis, and explicit unavoidable-mitigation fallback.
   - **Three execution tracks**: `Track P` (original privileged `PDM-Lite` reference), **`Track S` (observable-state classical planner — primary controlled mechanism track)**, and **`Track N` (sensor-only `VAD` from Bench2DriveZoo, introduced directly in Gate 0B!)**.
   - **Decoupled rear vs. lateral ablation**: `B4a` (no rear, no lat), `B4b` (rear, no lat), `B4c` (no rear, lat), `D-execution` (both).
   - **Day-1 CARLA Integrity Suite**: Independent evaluator-only raw CARLA collision logger (bypassing `Bench2Drive` `atomic_criteria.py` `< 0.1 m/s` low-speed rear-collision filter!), exogenous fixed-world-time hazard twins alongside native triggers, and all 8 Day-1 acceptance tests (`HegelDrive_Gate0_Protocol.md` §2).
4. **Pillar 4 (`P0-05` & `P0-06` Adopted) — Composed Closed-Loop Certification, Exposure Factorization & Strict Firewall**:
   - Certify the **entire frozen composed policy** $\Pi = (h_\theta, \Gamma, \mathcal{U}, \mathcal{A}, \mathcal{G}, \mathcal{R}, \mathcal{F})$ on fresh independent confirmation splits across 5 regimes ($E, N, R, E_R, T$).
   - **Exposure-Factorized Certification** $P(H) = P(A)P(H \mid A)$ (shadow-run on large `B0` routes for $P(A)$, paired closed-loop confirmation on intervention-positive routes for $P(H \mid A)$ + conditional harm cap) + explicit **Anti-Abstention $\mathrm{Retention}_D \ge 70\%$** of `B5`'s valid rescues.
   - **Upgraded `KnowledgeGuard`**: Categorical compatibility + continuous Mahalanobis distance over 13D state $q$ + three-way handoff (`pre-activation -> B0`, `mid-maneuver -> controlled recovery`, `emergency -> mitigation`).
   - **Strict Firewall (`P0-06`)**: Official 220 Bench2Drive XML + `Halos-366` paired (`source_clip_id`) twins remain **100% sealed** throughout Gate 0A/0B; all Gate 0 experiments run on freshly generated DEV encounters (`12 -> up to 48` independent root families, `48` crossed trials / `336+` runs in Wave 1).
   - **Infrastructure Update**: On `jtl110gpu2`, native `CARLA_0.9.15.tar.gz` (`1.9 / 8.0 GB` downloaded and progressing cleanly) + `AdditionalMaps_0.9.15.tar.gz` + `Bench2Drive` are actively downloading right now.

---

## 4. Four Focused Turn-2 Questions for Code-Grounded Final Lock-In

Now that `feat/hazard-contingency-carla @ 516823d67` and `data_pipelines/crash_extract/` are live (`HTTP/2 200`) on GitHub and we have adopted all six Turn-1 revisions:

1. **Direct Code-Level Refactor & Reuse Audit (`516823d67` + `data_pipelines/crash_extract/`)**: Inspecting the now-accessible `Hegel Machine/src/hegel_drive_2d/` (`predicate_dsl.py`, `runtime_policy.py`, `layer15/bridge_e8.py`) and `data_pipelines/crash_extract/g1_media_audit/` on GitHub, which exact classes/contracts should be directly wrapped vs. cleanly re-implemented inside a new versioned package (e.g., `Hegel Machine/src/hegel_contingency/`) so frozen V1 stays 0-bytes-modified while maximizing code reliability and test velocity?
2. **Maximizing Real Signal From `https://space.bilibili.com/539418077?spm_id_from=333.337.0.0` (Prefix Survival & `N2` Benign Lookalikes)**: Given the real structure of Chinese dashcam crash compilations on this channel (short clips, jump cuts, slow-mo already audited in `g1_media_audit`), what is the sharpest, least-biased Day-1 extraction recipe to (a) quantify exact `2 s / 3 s / 4 s` intact prefix survival across our `3,933` prioritized `ego_front` clips (and full `26,973` segments), and (b) construct clean same-source **`N1` / `N2` benign lookalikes** (e.g., earlier non-incident cruising segments from the same episodes + `Nexar` normal/near-miss pairing) without introducing temporal-position shortcuts (like "beginning of clip = always normal, end of clip = always crash")?
3. **Theoretical Unification (`Steepest Safety-Boundary Gradient` $\leftrightarrow$ $\Delta A_t$ / $\mathrm{VoP}$)**: Can we tighten the mathematical link between the advisor's original *safety-boundary hyperplane steepest gradient* (`md/Discuss_with_supervisor_self_drive.md`), Turn 1's *Loss of Future Feasibility* $\Delta A_t$, and *Hegelian non-regressive frontier expansion* into one crisp, reviewer-proof theorem/proposition (or clean formalism) that anchors the entire paper above `Adversa-Plan`, `VLAAD`, `CrashTransfer`, `VLM-AutoDrive`, and `Zheng et al.`?
4. **Exact Day-1–Day-2 Implementation Blueprint & Go-Ahead**: Please validate (or sharpen) our exact Day-1–Day-2 executable deliverables across the 4 parallel streams (Stream 1: Bilibili `space.bilibili.com/539418077` prefix-eligibility & locus extractor audit on `jtl110gpu2`; Stream 2: CARLA 0.9.15 Day-1 8-fixture harness + independent raw collision logger + `Track S` observable planner & `VAD` wrapper skeleton on `jtl110gpu2`/`jtl110gpu`; Stream 3: vectorized closed-form backward boundary kernel + `-1.817 m` rear-impact regression fixture; Stream 4: versioned `hegel_contingency` composed-policy contract + `PrefixInvarianceVerifier` + `KnowledgeGuard` v2 tests).
