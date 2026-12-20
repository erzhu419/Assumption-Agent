# HegelDrive-2D Fast Gate 2 Engineering & Verification Contract (V3.2.1 Frozen)

- **Authoritative 2D Hegel Core**: `feat/hegel-2d-hybrid @ 60ccfe5b4` (`Hegel Machine/src/hegel_machine/cognition/{m11_*, m13_*}`).
- **Immutability Rule**: `Hegel Machine/src/hegel_machine/` MUST remain 100% untouched (zero modified bytes). All driving modules live in sibling package `Hegel Machine/src/hegel_drive_2d/` with strictly unidirectional dependency `hegel_drive_2d -> hegel_machine.cognition`.
- **Obsolete Branch Guard**: Do NOT import from or reference `feat/hegel-rht-2d`.

---

## 1. Sibling Package Architecture (`Hegel Machine/src/hegel_drive_2d/`)

1. **`theory_graph.py`** (`DrivingTheoryGraph`):
   - Composes `Hegel2DHybridEngine` (`m13_hybrid_engine.py`), `GlobalTheoryState`, `ConceptContract`, `M13DependencyBlanket`, and `IncrementalRecertificationIndex`.
   - Manages version-qualified dependency chains `sensor@v -> decoder@v -> predicate@v -> assumption@v -> bridge@v -> decision@v`.
   - Stages driving-owned indices atomically alongside `hybrid.apply_proposal_transaction()`, restoring structural state on rollback while preserving acquired evidence, adverse verdicts, and realized economic costs.
   - Verifies selective invalidation/reverification parity via `blanket.verify_blanket_parity_with_full_reverify()`.

2. **`predicate_dsl.py`** (`DrivingPredicate`, `ConflictGraphDiscoverer`, `PrefixInvarianceVerifier`):
   - Sandboxed, typed, side-effect-free causal Python expression DSL operating ONLY over pre-decision observable prefixes $h_{\le t}$.
   - Compiles compatible scalar expressions into frozen `DecoderContract` / `PolicyContract` while preserving full driving provenance.
   - Defines actionable driving regret on admissible action sets:
     $$\mathcal{A}_\epsilon(z) = \{a \in \mathcal{A}_{\mathrm{adm}}(z) : L(z, a) \le \min_{b \in \mathcal{A}_{\mathrm{adm}}(z)} L(z, b) + \epsilon\}, \qquad \rho_{\mathrm{drive}}(C) = \min_{a \in \mathcal{A}} \max_{z \in C}\bigl[L(z, a) - \min_{b \in \mathcal{A}} L(z, b)\bigr].$$
   - Implements missing-navigation 3-way routing (`INTENT_ROBUST`, `PRIOR_DETERMINED`, `AMBIGUOUS_CONDITIONAL`) via $\bigcap_{g \in \mathcal{G}_i} \mathcal{A}_\epsilon(x_i, g)$.
   - Builds the formal **Decision Conflict Graph $E_{\mathcal{I}}$** on the full allowed decision interface $\mathcal{I}_t = (Q(h_{\le t}), \mathcal{Y}_t, s_t, M_t^{\mathrm{allowed}})$, optimizes monotone submodular weighted conflict-edge coverage $F(S) / (c_{\mathrm{probe}} + \lambda c_{\mathrm{online}} + \varepsilon)$, and validates every candidate predicate on a **frozen** compatible-world bank via independent Information Decision Value Gain $G_\rho(f; C) = \rho_{\mathcal{I}}(C) - \max_k \rho_{\mathcal{I}\oplus f}(C_k^f) \ge 0$.
   - Enforces bit-exact **`Prefix Invariance`**: identical prefixes with mutated future suffixes and stripped terminal metadata MUST yield identical predicate values, guard state, scores, and action outputs.

3. **`bridges.py`** (`DrivingBridgeVerifier`, `TripleBridgeVerdict`, `BurdenStatus`):
   - Explicit conjunction $B_{\mathrm{obs}} \land B_{\mathrm{do}} \land B_{\mathrm{exec}}$ (never relying on `M13DependencyBlanket.is_eligible()` alone).
   - **$B_{\mathrm{obs}}$**: strict separation of `fit` vs `held` evidence (`T36`), fixed proposal budget so scaling proposals `64 -> 2048` never implicitly promotes quality (`T37`), multi-chart compatible world sets $\Theta_i^{\mathrm{pre}}$ vs $\Theta_i^{\mathrm{retro}}$ (`T31a/T31b/T35`), 5 explicit terminal states (`COMPATIBLE_SET_AVAILABLE | PARTIALLY_IDENTIFIED | INFERENCE_BUDGET_EXHAUSTED | STRUCTURAL_MODEL_MISMATCH | INSUFFICIENT_OBSERVATION`), explicit `state_origin`, and optional certified local Lipschitz pruning (`T39`, never pruning valid worlds where a candidate collides `T40`).
   - **$B_{\mathrm{do}}$** — **three strictly independent verdict fields**:
     1. `effect_direction`: `SUPPORT | REFUTE | SUSPENDED_NEUTRAL | SUSPENDED_NONNEGATIVE_WITH_TIES | SUSPENDED_MIXED_SIGN | SUSPENDED_INSUFFICIENT_MARGIN | UNRESOLVED`.
     2. `safety_veto`: per-actor-pair new severe collision substitution `H_p` (`T22`), material severity escalation, unaccommodated discretionary-intrusion failure `V_cooperation` (`T23`), and **3-valued `BurdenStatus`** (`PASS` if upper bound $U_j \le 1$, `FAIL` if certified lower bound $L_j > 1$, `UNKNOWN` otherwise, tagging finite-library failure as `LIBRARY_SCREEN_FAIL` rather than certified necessity `T38`). A valid severe veto ALWAYS overrides missing cells (`T27`).
     3. `release_decision`: deterministic priority `valid_veto -> BLOCK` > `incomplete_or_duplicate_coverage / unresolved_obs_exec / unresolved_burden -> HOLD` (`T26`) > `min_mandatory_gain < 0 -> BLOCK` > `lcb_pop_or_dual_anchor_fail -> NO_RELEASE` > `PASS_WITHIN_DECLARED_SCOPE`. Enforces nested-bank monotonicity on true extrema (`T28`), distinguishes paired harm/rescue from identical marginals (`T34`), and requires online-observable scope for Core-only automatic deployment.
   - **$B_{\mathrm{exec}}$**: evaluates disconnected feasible intervention-time windows $\mathcal{T}_{\mathrm{feasible}}(\theta, q)$ by connected component so a late feasible window never certifies an intervening unsafe gap (`T30`).

4. **`counterexample_store.py`** (`CounterexampleStore`):
   - Three-layer counterexample tree $\mathcal{N}_t$ (permanent witness / revisable explanation / retractable scope + `SUSPENDED` rollback).
   - Uses `IndependentTrialLedger` for measurement deduplication; preserves unsafe valid worlds (`T40`); tracks `event_id`, `split_group`, `parent_drive_id`, `state_origin`, `affected_certificate_ids`.

5. **`runtime_policy.py`** (`RuntimePolicy`, `KnowledgeGuard`, `ActionSafetyShield`):
   - Unified cross-layer online interface $a_t = \mathcal{F}_{\mathcal{R}}(\hat{z}_t, \mathcal{Y}_t, s_t)$.
   - **`G_knowledge`**: rule-specific low-dimensional **non-convex union of local supports** with hysteresis; `GRAY` / out-of-support **STRICTLY abstains to frozen base $\pi_0$** (never phantom brakes). Active rules intersect admissible sets $\mathcal{A}_{\mathrm{allowed}} = \bigcap_{k \in \mathcal{K}_{\mathrm{active}}} \mathcal{A}_k$ with explicit conflict record & risk-minimizing fallback on empty intersection.
   - **Action Regimes**: `A0` (frozen base), `A1` (reranking within existing candidates $\mathcal{Y}_t$), `A2` (bounded parametric kinematic expansion: time-scaling, speed profile, bounded lateral offset checked by unified kinematic checker), `A3` (shared independent fallback).
   - **`G_action`**: all-arm-shared deployable safety shield reading ONLY allowed observation prefixes (never peeking at hidden `B0/B1/B2` types, `T29`), plus separate clearly marked diagnostic `OracleSafetyShield`.

6. **`amortization.py`** (`DrivingAmortizationTracker`):
   - Wraps `M13CreditLedger`, `AssetKey`, `StructuralBits`, `EconomicEntry`, `Payoff`, `Attribution` (`compute_four_world_attribution`).
   - Tracks paired cognitive cost savings $\Delta_\kappa$ with completion rate $P(T_C \le B)$, break-even $N^* = C_{\mathrm{compile}} / (C_{\mathrm{slow}} - C_{\mathrm{fast}})$, and full TABS proposal/rejection/yield ledger (`T48`). Economic profitability NEVER overrides validity or safety gates.

---

## 2. Layer 1 Controllable Closed-Loop Counterfactual Arena (`hegel_drive_2d/arena/`)

1. **Three Core High-Risk Mechanisms**:
   - `occluded_crossing`: large static/slow occluder hiding emerging vulnerable road user + nested **`occluded_intersection`** subtype eligible for `B2-H`.
   - `lateral_cut_in`: sustained lateral encroachment / discretionary cut-in.
   - `coupled_lead_rear`: lead sudden braking coupled with rear follower (collision substitution + `HORIZON_CENSORED` testbed).
   - Every mechanism supports `Positive`, `Hard Negative`, `Boundary`, `Ambiguous`, hidden `B0/B1` twin negative controls (`T29`), and vector rule deviation $\boldsymbol\delta_j = (\delta^{\mathrm{speed}}, \delta^{\mathrm{gap}}, \delta^{\mathrm{priority}}, \delta^{\mathrm{lane}})$ with explicit compliant visibility-limited slice $\boldsymbol\delta_{\mathrm{rule}} = 0$.

2. **Delayed-State Reactive Unavoidability & 6-Tier Visibility Taxonomy**:
   - Physical clock chain $t_{\mathrm{geo}} \le t_{\mathrm{pixel}} \le t_{\mathrm{detect}} \le t_{\mathrm{available}} \le t_{\mathrm{effective}}$.
   - Rolls reference policy + pending queue forward to $S_{T_r}^r$ before evaluating reactive unavoidability; outputs tri-valued `REACTIVE_AVOIDABLE_WITNESS | REACTIVE_UNAVOIDABLE_CERTIFIED | REACTIVE_UNKNOWN` and frozen reference 6-tier taxonomy (`P-UNAVOIDABLE | VISIBILITY-LIMITED | LATENCY-LIMITED | REACTIVE-AVOIDABLE | NO-EXPOSURE | UNKNOWN`).
   - Exact analytic check (`T46`): `14 m` exposure, `12 m/s`, `6 m/s^2` braking, `0.4 s` delay -> immediate margin `+2.0 m`, delayed margin `-2.8 m`.

3. **Three-Track Rollout Engine, Behavior Envelopes, Coordinate-Invariant `SafeVol`, and TABS Primitives**:
   - Separate `Factual / Reference / Candidate` tracks; deterministic indexed exogenous RNG $\mathrm{RNG}(\mathrm{worldID}, \mathrm{actorID}, t, \mathrm{channel}, k)$ ensuring actor-permutation invariance (`T20`).
   - Complete fork snapshot $S_{t_0} = (X_{t_0}, M_{t_0}, U_{\mathrm{pending}}, Z_{\mathrm{latent}}, \mathrm{RNG}_{\mathrm{keys}})$ (`T17`, `T18`).
   - Terminal horizon contract emitting **`HORIZON_CENSORED`** when closing conflict remains unresolved at horizon end (`T41`: rear follower braking with $\tau = 0.8\text{ s}$ detects collision at `2.4 s` or flags `HORIZON_CENSORED`).
   - Four behavior envelopes: `B0-Log`, `B0-Intent`, `B1` (independent causal opponent cue + delay sweep $\tau \in [0.4, 1.2]\text{ s}$, `T19`), and frozen 6-state **`B2-H`** (`COMMITTED -> CUE_PENDING -> HESITATING -> RELEASE_PENDING -> RESUMED / DEADLOCK`, reading only previous-tick state, pre-intervention eligibility $E_{ij}^H$, liveness check `T24`, `T25`).
   - Role-factored mandatory joint cells `C1–C5` with dynamic complete-root allocation $\sum_{x \in X_i} K_x \le B_i$.
   - Coordinate-invariant `SafeVol` reference measures $\mu_c(dz) = p_c^{\mathrm{ref}}(z)\,dz$ with Jacobian transform (`T42`).
   - Lightweight TABS proposal primitives: terminal preimage feasibility (`T43`), independent forward causal reconstruction (`T44`), terminal detachment after takeover (`T45`), terminal metadata isolation (`T47`), and proposal/evaluation separation + cost ledger (`T48`).

---

## 3. Mandatory G6 CI Regression Suite (`T17–T32, T34–T48`, `pytest -W error`)

Note: **`T33`** (official NAVSIM v2 rear-axle vs IDM center offset audit) is already verified live in `data_pipelines/fast_gate1/t33_navsim_rear_axle_audit.py` (`offset = -1.461 m`, `IoU = 0.55974`).

| Fixture | Required Deterministic CPU Invariant |
|---|---|
| **T17** | No-op intervention: identical controllers & exogenous inputs yield identical trajectories |
| **T18** | Earlier/later branching preserves pre-existing controller memory & pending action queue |
| **T19** | Occluded response cue & clock rescaling: zero response before observable cue + declared delay |
| **T20** | Actor iteration permutation invariance |
| **T21** | Unknown rear vs observed-empty rear: unknown rear never silently becomes empty road |
| **T22** | Front-to-rear collision substitution: new severe actor-pair contact triggers veto |
| **T23** | Aggressive discretionary merge relying on forced priority-holder yielding detected |
| **T24** | B2-H eligibility & commitment bounds: ineligible scenes never trigger B2-H; eligible respect bounds |
| **T25** | Mutual stopping / hesitation deadlock fails progress/liveness gate |
| **T26** | Missing or duplicated mandatory behavioral cell cannot receive release approval (`HOLD`) |
| **T27** | Positive gain with ties & mixed-sign severe harm: direction, veto, release computed independently (`BLOCK` wins) |
| **T28** | Nested behavioral banks: adding worlds cannot improve minimum or reduce maximum |
| **T29** | Hidden `B0/B1` response-mode twins: identical policy decisions before legitimate observable cue |
| **T30** | Disconnected intervention-time windows: late feasible time cannot certify intervening unsafe gap |
| **T31a** | Prospective suffix invariance: mutating raw suffix preserves features, guard state, scores, decision, prospective $\Theta_i^{\mathrm{pre}}$ |
| **T31b** | Frozen-world counterfactual isolation: mutating unused factual suffix leaves frozen-world reference/candidate rollouts identical |
| **T32** | Outcome-dependent cohort filtering forbidden: compared methods retain identical initial event eligibility |
| **T34** | Equal marginal risks under different couplings: distinguish net risk change from paired harm & rescue |
| **T35** | Two intentions producing identical visible trajectory & opposite intervention effects: both survive or event unresolved |
| **T36** | Replacing held evidence while preserving fitted evidence leaves fitted hypotheses unchanged before validation |
| **T37** | Scaling world proposals `64 -> 2048` causes zero implicit promotion via best-of-many matching |
| **T38** | Inserting omitted mild maneuver into burden library proves earlier `LIBRARY_SCREEN_FAIL` was never certified necessity |
| **T39** | Narrow feasible interval hidden between infeasible samples: no uncertified Lipschitz pruning |
| **T40** | Valid geometric world causing candidate collision remains in evidence ledger (never pruned) |
| **T41** | Rear-follower braking with $\tau = 0.8\text{ s}$: collision detected at `2.4 s` or `HORIZON_CENSORED` recorded |
| **T42** | Reparameterization $x = u^2$ with transformed reference measure: weighted `SafeVol` invariant within numerical tolerance |
| **T43** | Terminal preimage boundary: fixed $v_0 = 15\text{ m/s}$, $d = 10\text{ m}$, $a_{\max} = 5\text{ m/s}^2$, $v_f = 11.2\text{ m/s}$ feasible vs $11.1\text{ m/s}$ infeasible |
| **T44** | Forward causal reconstruction: reverse shot omitting already-triggered `B1/B2-H` reaction or queued command is rejected or regenerated consistently |
| **T45** | Terminal detachment: candidate avoiding original collision and shifting terminal pose remains a valid paired rollout |
| **T46** | Delayed visibility: `14 m` exposure, `12 m/s`, `6 m/s^2` braking, `0.4 s` delay -> immediate margin `+2.0 m`, delayed margin `-2.8 m` |
| **T47** | Terminal metadata isolation: removing anchor, collision time, future-contact metadata leaves online execution bit-identical |
| **T48** | Proposal & evaluation separation: injecting rejected shot, duplicated descendant, held-out donor, or candidate-dependent selection produces accurate cost ledger & rejects invalid evaluation membership |
