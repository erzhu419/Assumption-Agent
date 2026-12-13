# Stage 0 — Frozen Engineering & Scientific Contracts (`P0-01` – `P0-08`, `stage0_contract_v2` Erratum)

- **Version**: `stage0_contract_v2` (`2026-12-13`, Prospective Erratum prior to Phase `1B.0`)
- **Branch**: `feat/hegel-autopilot-v2`
- **Authority**: Incorporates Round 1 `6.3 Astra Pro` Pre-Review (`c1f62f51a0d5a384`), Round 2 3-cycle local Codex forensic closure (`d54800c4e`), and Round 2 `6.3 Astra Pro` Post-Build Review (`39cb76b7770cdf65`, closing `P0-R2-01` – `P0-R2-05`, Shield scope/Q4, and `P1-01` – `P1-06`).
- **Scope**: Simulation-only closed-loop autonomous driving research; zero real-vehicle safety claims.

---

## P0-01 — Evidence Grades, Denominators & Scientific Claim Scope
1. **Historical Citations**: Dec 12–13 local Codex App studies (CEPR-Drift R40–R72 and `decision_disagreement_20261212/next` R1–R59, digest `d89ba0808ede06fb`) are explicitly labeled **archived author motivation**, not re-executed branch proof.
2. **Four-Tier Identifiability & Witness Reporting** *(amended v2 — `P1-01`)*: Separate and report independently:
   - `full_grid_witness_ticks`: ticks where some pair in the full 16-model grid is observationally / safely / decision-distinct;
   - `active_set_witness_ticks`: ticks where some pair in the controller's active library is distinct;
   - `eligible_path2_witness_ticks`: ticks on `path2` where surviving conformal-compatible hypotheses have distinct certified optima and distinguishable predictions;
   - `executed_probe_ticks`: ticks where an active probe actually executed.
3. **Finite-Noise Ambiguity & Mode Labeling** *(amended v2 — `P1-02`, `P1-03`)*: Distinguish exact point identification from finite-noise ambiguity (e.g., `box` vs `circle` differing by `< 0.25 σ` on 3/30 ticks so both survive). Label social-behavior parameter selection explicitly as `social_mode_selection` (distinct from tire-coupling `dimensional_lift`).
4. **Prohibited Claims**: Never claim "1–2 continuous steps falsify any wrong physical law", "zero finite-witness contacts proves zero population risk" (always report exact one-sided 95% upper bound $p_{\text{upper}} = 1 - 0.05^{1/n}$), "first-encounter transfer" when test outcomes influenced proposal selection, or "formal 10-state plant recursive invariance" from the finite reduced-order surrogate shield.

---

## P0-02 — Cross-Backend Information Clock, Leakage Firewall & Independent Seeding
1. **Six Versioned Core Contract Objects** (`hegel_ad/contracts.py`, `schema_version = "1.0"`):
   - `ObservationPacket`: strictly whitelisted noisy sensor telemetry, ego kinematics, fixed-role relative neighbor kinematics, lane bounds, cross-backend valid-action mask, arrived `CommandReceipt`s, plus optional structured `next_tls` (`present, dist_m, state_char`) and `lane_max_speed_mps` for signalized backends. **Hard ban**: raw scenario IDs, true regime/physics parameters, unarrived future states, hidden delay-queue internals, episode/phase index, vehicle IDs, future signal schedules, or evaluator labels.
   - `CommandReceipt`, `PredictionCommitment`, `EvidenceNode`, `DependencyEdge`, `CertifiedActionSet`, `EvalTruthRecord`.
   - **`EvalTruthRecord` Completeness** *(amended v2 — `P0-F2`, `P1-06`)*: Carries strict boolean hard-outcome flags (`contact`, `drivable_area_violation`, `wrong_way`, `red_light_violation`) enforcing `utility_u == 0` on any hard violation, PLUS strict boolean `valid_trial: bool = True`. Invalid/blocked trials (e.g., SUMO `departure_blocked=True`) MUST set `valid_trial=False` and are **prohibited from earning witness or margin credit**!
2. **Domain-Separated Independent Seeding** *(amended v2 — `P0-R2-03`)*:
   - Ban additive seed formulas (`seed + i`, `seed + 1000 + i`) that cause stream overlap!
   - All randomness derives from deterministic BLAKE2b/SHA-256 domain-separated seeds keyed by `(split, stream_id, episode_id, actor, channel)`. Paired comparator clones on the identical `(split, stream_id, episode_id)` share bit-identical exogenous tapes; distinct streams/splits are assertion-verified to have zero seed collisions.
3. **Causal Prefix Invariance Test**: Two clones sharing identical $\mathcal{F}_t$ history under different hidden regimes or future suffixes MUST produce bit-identical first predictions and decisions under fixed RNG seed.

---

## P0-03 — `bicycle2d` Dynamic Single-Track Physics Contract & Holdout Custody
1. **10-State Continuous Dynamic Single-Track Vehicle**: unchanged physics (`dt = 0.05 s`, `Δt_ctrl = 0.20 s`, horizon `T = 6.0 s`, 120 physics substeps / 30 decision ticks, fractional transport delay ring buffer, separate actuator lag + rate limits, low-speed kinematic blend, swept-OBB collision, step-halving convergence).
2. **Explicit Tire-Force Allocators & Honest Custody Separation** *(amended v2 — `P0-R2-05`)*:
   - Dev allocators: `nominal`, `box`, `circle` (Dev positive control), plus exposed Dev negative control `sensor_bias`.
   - **Declared Unexecuted Holdouts**: `ellipse_aniso` and `lon_priority` remain unexecuted until Stage 1C Confirmation, labeled honestly as **registered unexecuted holdouts** (NOT "blind unknown mechanisms", since their equations appear in contract v1 and module source).
   - **Open-World Blind Discovery** *(Stage 1C+)*: Any claim of blind mechanism discovery requires commissioning genuinely hidden mechanisms inside a separate private evaluator module never imported by policy code, locked by a committed evaluator manifest.

---

## P0-04 — Non-Strawman Comparator Matrix & Strict Budget Parity
All comparators share identical observations $\mathcal{F}_t$, candidate actions, common safety shield, independent validation protocol, and per-step prediction budget:
1. **Core Baselines**: `Base-Nominal`, `Robust-MPC`, `Bayes-EKF`, `Bayes-Nonlinear` (IMM/grid filter w/ hazard + jump reset + Path-2 surviving-weight probing).
2. **Five-Comparator Non-Strawman H2 Matrix** *(amended v2 — Round 2 `Q2` ruling)*:
   - `Flat-Original`: restricted ablation (no graph, no deletion, no `0.9` group guard).
   - `Flat-Grouped`: no persistent graph, identical support grouping and `0.9` context cutoff as Hegel.
   - **`Flat-Rebuild`**: no persistent graph, receives **identical source-invalidation notices**, deletes affected raw observations, and rebuilds from scratch over retained logs — evaluated under BOTH unrestricted rebuild compute and matched equal-deadline replay budgets!
   - `Hegel-No-Guard`: dependency graph + surgical revocation, with `0.9` group cutoff disabled.
   - `Hegel-Full`: full dependency graph + `0.9` group context routing + surgical revocation + selective rebuild of affected subgraphs only.
3. **Stage 1B.2+ Neural / Residual / LLM Comparators**: $P_0$-only 5-head neural planner, `EvoAD-Adapted` (verified via dedicated same-scene Retry positive control), `Residual-NN-MPC`, and fair 3-track `Hegel-AD-LLM` (with `No-Data`, `Shuffled-Time`, `Anonymous-Channel` controls; HOLD until independent hidden evaluator + prechecks).

---

## P0-05 — Whole-Episode Split-Conformal Detection & Finite Surrogate Common-Backup Shield
1. **Fixed-$h$ Prequential Innovation Audit**: unchanged wrapped-angle standardized residuals over contiguous windows $|I| \in \{1, 4, 16\}$ with episode-level split-conformal calibration (`n_h >= 19`, `q_h = +∞` if $k > n$). Explicitly disclose the **known-library prior** whenever calibration runs simulated rollouts of each grid model (`P1-04`).
2. **Strict Path-2 Surviving-Weight Probing**: ALL probing-capable methods probe ONLY on `safe and path == "path2"` using normalized conformal-compatible surviving weights for information gain, probe opportunity costs, and Hegel branch selection (uniform fallback if surviving mass is zero).
3. **Finite Reduced-Order Surrogate Common-Backup Certificate** *(amended v2 — Round 2 Section 3B & `Q4`)*:
   - Explicitly enforce $\exists\kappa\;\forall M$ (single non-anticipative backup across all enumerated surrogate scenarios).
   - **Honest Scope**: The 2 s reduced-order surrogate provides a **finite surrogate feasibility certificate** (NOT a formal recursive robust invariance proof for the 10-state plant!).
   - **Surrogate Traffic Braking Parity**: Include traffic hard-braking down to `-5.0 m/s²` (matching plant bounds, closing the `-2.0` vs `-5.0 m/s²` mismatch!).
   - **Executable Previous-Backup Persistence**: Retain the previous tick's certified backup witness `(prev_cert, prev_action, start_packet)` so when `cert.infeasible_flag` triggers on tick $t$, the controller executes the previously certified backup continuation (`backup_action(...)`, while remaining within valid action mask) before falling back to minimum-risk `hard_brake`, logging `fallback_source` (`certified_backup` vs `minimum_risk`)!
   - **Three-Arm Shield Protocol (Stage 1B.1)**: `S0-Fixed` (primary P0 engineering envelope), `S1-Full` (16-model conservative envelope), `S2-Adaptive` (common causal-monitor adaptive shield, never owned exclusively by proposing method).

---

## P0-06 — Three-Level Inheritance Gate, Validation Provenance, Prospective Power & Rollback Qualification
1. **Independent Per-Witness Predicate Vectors** (`PredicateVector`, `P0-F1`, `P0-F2`, `P1-06`):
   - **Invalid Trial Guard**: Calling `predicates(record)` when `record.valid_trial is False` raises `ValueError` (or marks all capability/safety predicates `False` and is rejected by `admit()`); blocked/invalid trials NEVER earn witness credit!
   - **Level 1**: `task_capability`.
   - **Level 2**: `contact_free`, `drivable_area_ok`, `direction_ok` (`not record.wrong_way`), `signal_compliant` (`not record.red_light_violation`).
   - **Level 3**: Separate independent nested boolean vectors: `clearance_tier_{1,2,3}` (`>= 0.5, 1.5, 2.5 m`) and `ttc_tier_{1,2}` (`>= 1.5, 2.5 s`).
2. **Prospective Finite-Sample Admission Rule (Resolving `P0-R2-04` Before Stage 1B.0)**:
   - Pre-registered fixed rule (NO post-hoc bound selection!):
     - **Attempt-Budget Alpha Spending**: For sequential formal validation attempts in a continual stream, allocate prospective family-wise error $\alpha_{\text{total}} = 0.05$ either uniformly across a pre-registered fixed attempt cap $M_{\max}$ ($\alpha_m = 0.05 / M_{\max}$) or geometrically ($\alpha_m = 0.05 / 2^m$ for attempt $m = 1, 2, \dots$; single-attempt fixture $M_{\max}=1 \implies \alpha_1 = 0.05$), split equally across $|G| + 1$ simultaneous bounds ($\alpha_{m,j} = \alpha_m / (|G|+1)$).
     - **Unified Exact Permutation-Invariant Mixture-Supermartingale LCB (`mixture_martingale_lcb`)**: Map paired deltas $D_i \in [-1, 1]$ to $X_i = (D_i + 1)/2 \in [0, 1]$ and evaluate the pre-registered $K = 10$ fixed grid $\mathcal{U} = (0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.92, 0.99)$:
       $$W_n(m) = \frac{1}{K}\sum_{u \in \mathcal{U}} \prod_{i=1}^n \left(1 - u + u \frac{X_i}{m}\right), \qquad \text{LCB}(D_{1:n}; \alpha_{m,j}) = 2 \sup\{m \in (0,1] : W_n(m) \ge 1/\alpha_{m,j}\} - 1.$$
       Because $1 - u + u X_i / m \ge 1 - u > 0$ is strictly decreasing in $m$, permutation-invariant, and satisfies $\mathbb{E}[W_n(\mu)] \le 1$ whenever $\mathbb{E}[X] \le \mu$, Markov/Ville guarantees $\mathbb{P}(\text{LCB} > \mathbb{E}[D]) \le \alpha_{m,j}$ **non-asymptotically for every distribution on $[-1,1]$ and every $n \ge 1$**. Under zero nominal change ($D \equiv 0$, $\alpha = 0.025$), this reduces the required sample count for $\delta_g = 0.02$ from `18,445` (Hoeffding) to `~300`, while also providing sharp power for realistic `+0.05` target utility gains and crash-avoidance tails.
     - `hoeffding_lcb` remains exported as an immutable reference option (`bound="hoeffding"` at gate construction; never switched post-hoc).
3. **Validation Provenance & Re-Evaluation on Withdrawal** *(amended v2 — `P0-R2-01`)*:
   - Every validation stream ID used in `commit()` (`group_deltas`, `target_deltas`) is persisted as a typed `val` evidence node (`kind="val"`) linked to `cert:<support_id>`, alongside the stored per-stream delta ledger for that certificate.
   - Calling `invalidate(val_id)` marks `val_id` revoked, removes it from every dependent certificate's validation ledger, and **re-evaluates all affected LCB bounds** on surviving validation samples! If any bound fails (or sample count drops below minimum), the affected `cert:<support_id>` and ALL its descendants are immediately revoked!
4. **Raw Observation Persistence, Explicit Rebuild & Rollback High-Water Qualification** *(amended v2 — `P0-R2-02`)*:
   - Store raw support observation traces separately (`raw_traces[support_id]`) from derived `law/memo/cert` artifacts; revoking `obs_1` invalidates derived artifacts depending on `obs_1` WITHOUT deleting unaffected raw trace `obs_2`!
   - Provide explicit `rebuild_from_surviving()` to reconstruct candidate hypotheses from retained unaffected raw observations; rebuilt proposals start strictly as `provisional` and require **fresh independent validation** (never auto-restoring revoked certificates!).
   - Record each committed proposal's verified witness predicates. On revocation/rollback, check whether the latest surviving ancestor dominates the irreversible high-water `gate.baseline`. If it does, restore it as `qualified`; if not (e.g., only the revoked descendant achieved a mastered witness bit), mark the restored policy explicitly as **`degraded_fallback` (uncertified)** while retaining the full `gate.baseline` obligation!

---

## P0-07 — Primary Endpoints, Continual Withdrawal Estimand & Statistical Units
1. **Transfer Endpoints**: $\Delta_{\text{total}} = \mathbb{E}[U_{H,1} - U_{F,1}]$, $\Delta_{\text{learn}} = \mathbb{E}[(U_{H,1}-U_{H,0})-(U_{F,1}-U_{F,0})]$.
2. **Continual Withdrawal Estimand** *(added v2 — Round 2 `Q2`)*:
   $$\Delta_{\text{withdraw}} = \mathbb{E}\big[(U_{H,1} - U_{F,1}) - (U_{H,0} - U_{F,0})\big]$$
   where $r=1$ is timely source correction and $r=0$ is delayed correction on matched exogenous tapes within each independent memory-reset stream. All clones of a stream count as **one independent statistical unit**. Never filter primary endpoints to branched-only or committed-only streams!

---

## P0-08 — Verified SUMO (`libsumo 1.27.1`) Adapter & Cross-Backend Conformance
1. Preserves all verified Stage 1A telemetry invariants (`speedMode=96`, `laneChangeMode=0`, `--collision.action warn --collision.mingap-factor 0`, multi-connector post-step red-entry detection, evaluator-side `_evaluation_margins()` with reciprocal `getLeader`, `getDrivingDistance` zero-clipping guard, multi-connector pending target-lane reachability, speed-adaptive `max(200 m, 5v)` lookup, `closing > 0.0`, collision `clearance = TTC = 0.0`).
2. **Cross-Backend Conformance** *(amended v2 — `P1-05`, `P1-06`)*:
   - Configurable `HEGEL_SUMO_CFG` env var / portable Cologne8 fallback alongside local path.
   - `SumoEvalTruth.to_contract_dict()` sets `valid_trial = not self.departure_blocked` (prohibiting blocked departures from earning infinite-margin witness credit!).
   - `SumoObservation.to_contract_dict(receipts=...)` emits a 7-entry cross-backend `valid_action_mask` aligned with `bicycle2d`'s 7 modes (`hold`, `mild_brake`, `hard_brake`, `left`, `right`, `brake_left`, `brake_right`), propagates `next_tls`, `lane_max_speed_mps`, fixed-role neighbor kinematics, and typed `CommandReceipt`s (`CrossBackendAction` with `duration_s = DT = 0.1`), and provides a clean `action_to_sumo(CrossBackendAction) -> SumoAction` mapper so Stage 1A controllers run cleanly on converted SUMO observations without vacuous `undecidable` fallback!
