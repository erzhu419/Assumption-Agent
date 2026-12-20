# Architecture Scout — Frozen Hegel Machine → HegelDrive-2D V3.2.1

**Verified baseline:** `feat/hegel-2d-hybrid` at `60ccfe5b4ed5f7c991e60fafd3db139d23230287`.

All eight `m13_*` modules and the inspected `m11_*` entrypoints match the frozen commit. The engine sources also have zero diff against the experimental freeze `9dd4abbd9`.

**Recommendation:** Use composition around `Hegel2DHybridEngine`, preserving the horizontal theory revision machinery and vertical evidence-maintenance machinery. Implement driving semantics, intervention validity, and execution authorization in a sibling Python package.

The local `workflow/ROADMAP.md` confirms the two-axis architecture but contains no HegelDrive V3.2.1 specification. Accordingly, the frozen APIs below are exact, while the driving interfaces are proposed mappings using the names in your request. The roadmap itself is Git-ignored.

---

## 1. Exact frozen public primitives

All module paths below share the prefix:

```text
Hegel Machine/src/hegel_machine/cognition/
```

Python import prefix is `hegel_machine.cognition`.

### 1.1 `m13_contracts.py` — Immutable executable contracts

| Frozen primitive | Key interface and semantics |
|---|---|
| `EvidenceVerdict` | `VERIFIED`, `UNRESOLVED`, `REJECTED` |
| `ContractLifecycle` | `PROPOSED`, `CALIBRATED`, `VALIDATED`, `PROMOTED` |
| `TransportPermission` | `CANDIDATE`, `EMPIRICALLY_VALIDATED`, `CERTIFIED` |
| `AssetRetentionStatus` | `ACTIVE`, `PROVISIONAL`, `DORMANT`, `QUARANTINED`, `RETIRED` |
| `MeasurementReceipt` | Immutable acquisition provenance, versions, trial, trajectory, intervention history, telemetry, cost, optional target. `is_exact_replay()` |
| `IndependentTrialLedger` | `append()`, `receipts`, `independent_trials`, `targets`, `target_clusters`, `clustered_variance()` |
| `ObservationContract` | `execute(primitives)`, `mdl_bits()`. Typed observation protocol with declared operations and side effects. |
| `DecoderContract` | `dependencies(namespace)`, `ast_signature()`, `decode(public_view, raw_telemetry) → (z_hat, z_var, valid)` |
| `PolicyContract` | `public_dependencies()`, `action_scores(public_view, z_hat, z_var) → dict[str, float]` |
| `TransportEdge` | Versioned source identities, role mappings, calibration dependencies, permission, error budget, `total_eps_q()` |

The five immutable record types expose `to_dict()`, `from_dict()` and `digest()`.

**Important constraint:** The decoder emits one scalar latent. The policy supports multiple named latent roles and arbitrary named action scores.

Source: `m13_contracts.py:21–213,314–511`.

### 1.2 `m13_observation_design.py` — Vertical investigation and prospective risk

| Frozen primitive | Key interface |
|---|---|
| `PassiveScreen` | `screen_passive_misspecification()` |
| `LipschitzBound` | `compute_exact_collision_bound()`, `compute_lipschitz_collision_bound()`, `lag_one_correlation()` |
| `LocalWitness` | `check_decision_relevant_identifiability()` tests \(\ker(J)\subseteq\ker(D)\) |
| `GlobalWitness` | `check_global_decision_ambiguity()` finds common acceptable actions across plausible models |
| `Experiment` | `compute_experimental_nvoi()` |
| `VerticalTriggerDecision` | `evaluate_vertical_trigger()` |
| `RiskSnapshot`, `RiskLimits`, `RiskAssessment`, `ProspectiveRisk` | `evaluate_prospective_risk_guard()`, `may_acquire`, `may_deploy_passive`, `may_deploy_after_measurement` |
| `ExperimentalOption`, `ExperimentalDecision` | `select_experimental_option()`, `within_explore_budget()`, `compute_continuation_option_value()` |
| `CalibrationExperiment`, `TwoStageBayesianExperimentPlanner` | `kalman_update()`, `variance_reduction()`, `shortlist()`, `v0()`, `v1()`, `envoi()` |
| `MechanismUncertaintyFilter` | `update()`, `decision_risk()`, `diagnostic_evsi()` |
| `AdaptiveChannelReader`, `AdaptiveRead`, `AdaptiveProtocolValue` | `read()`, `remaining_voi()`, `evaluate_adaptive_channel_protocol()` |

The standard vertical trigger screens passive alternatives, excess ambiguity, decision relevance, and positive budget-feasible experimental value. Calibration and sufficiently valuable continuation can bypass earlier stages.

Source: `m13_observation_design.py:35–499,502–884,888–end`.

### 1.3 `m13_transport.py` — Executable transport and selective invalidation

| Frozen primitive | Key interface |
|---|---|
| `ResponseSignature` | `from_readings()`, `compatible()` |
| `CrossedEstimate` | `advantage`, `bias_squared()`, `consistent()` |
| `CrossedCalibrationEstimator` | `estimate()`, `estimate_correlated()` |
| `Binding` | `(domain, lens, decoder, policy, response)`, `key()` |
| `M13TransportRegistry` | `register()`, `recombine()`, `validate()`, `certify()`, `score()`, `invalidate_posterior()`, `edge_sources()`, `is_eligible()`, `is_pair_eligible()`, `allows_candidate()` |
| `M13DependencyBlanket` | `add_dependency()`, `add_obligation()`, `add_binding()`, `add_route()`, `compute_impacted_set()`, `quarantine()`, `reverify()`, `is_eligible()`, `eligible_obligations()`, `live_dependents()`, `verify_blanket_parity_with_full_reverify()` |

`CrossedTransportRegistry` is an alias of `M13TransportRegistry`.

The frozen transport certificate requires empirical validation, a sufficient calibration bound, and an action margin exceeding \(2\epsilon_Q\). `score()` rechecks the margin and requires exactly one transported latent role.

**`M13DependencyBlanket` is the strongest directly reusable driving primitive.** Its nodes are version-qualified string identifiers, independent of sensor or vehicle physics.

Source: `m13_transport.py:27–126,142–449,452–572`.

### 1.4 `m13_calibration_graph.py` — Calibration and decision renewal

| Frozen primitive | Key interface |
|---|---|
| `SensorModelFamily` | `SHARED_GAIN`, `ADDITIVE_CROSSED`, `NONLINEAR_DRIFTING` |
| `CalibrationCellObservation`, `CellPosterior`, `CycleDiagnostic` | Independent slope measurements, posterior provenance and additivity diagnostics |
| `BipartiteCalibrationGraph` | `add_observation()`, `posterior()`, `partial_pool_cell()`, `diagnose_cycles()`, `quarantine_cell()`, `laplacian()`, `variance()` |
| `DecisionMarginCertificate` | Action margin, versioned dependencies, sensitivities, uncertainty bounds, rival margins, posterior IDs, `priority` |
| `IncrementalRecertificationIndex` | `register()`, `propagate_update()`, `drain_priority_queue()`, `certificates`, `pending_queue_len` |
| `AcquisitionCandidate`, `LaplacianExperimentPlanner` | `as_experimental_option()`, `variance_reduction()`, `rank()`, `select()` |
| `PredictiveRegret` | `expected_binary_regret()`, `expected_multi_action_regret()`, `posterior_predictive_regret_from_slope()` |

`DecisionMarginCertificate` supports `posterior_sign` and `robust_bounded` guarantees. Unchecked affected decisions immediately lose eligibility through `NEEDS_RECERTIFICATION`.

Source: `m13_calibration_graph.py:25–329,535–934,934–1157`.

### 1.5 `m13_credit.py` — Structural and economic accounting

- `StructuralBits.total` separates hypothesis, observation and conditional decoder description lengths.
- `EconomicEntry` records realized utility, probe costs, LLM costs, token costs and call counts.
- `Payoff.G` computes \(U-C\).
- `Attribution`, `compute_four_world_attribution(x00, x10, x01, x11)` calculate horizontal, vertical and interaction contributions.
- `AssetKey(asset_id, version, scope, calibration_version)` identifies reusable assets.
- `M13CreditLedger` exposes `record()`, `payoff()`, `incremental_call_savings()`, `register_asset()`, `record_gain()`, `lifecycle_value()`, `future_value()`, `retention()`, `structural_snapshot()`, `restore_structure()`.

Structural rollback preserves already incurred economic events.

Source: `m13_credit.py:18–204`.

### 1.6 `m13_policy_fit.py` — Empirical action-value fitting

- `TransitionRecord.is_verified` filters stamped transition evidence.
- `ActionValueFit.theta`, `predict()`, `predict_contrast()` expose centered ridge estimates and uncertainty.
- `compute_contrast_evsi()` estimates the value of learning a Gaussian action gap.
- `EmpiricalPolicyFitter.update_policy_parameters()` and `select_action()` implement step-local fitting and uncertainty-gated overrides.

**Driving limitation:** `TransitionRecord` enforces binary integer actions. `select_action()` explicitly accesses `"0"` and `"1"` and can flip the preferred action for exploration.

Source: `m13_policy_fit.py:15–113,154–238`.

### 1.7 `m13_investigation.py` — Bounded recursive investigations

- `InvestigationStatus` provides `RESOLVED`, `REFUTED`, `UNRESOLVED`, `BUDGET_EXHAUSTED`.
- `InvestigationObligation`, `InvestigationResult`, `InvestigationFrame`, `InvestigationRun` represent investigation lineage, budgets, receipts and results.
- `RecursiveInvestigationExecutor` exposes `reserve_child_budget()`, `read()`, `finish()`, `frame`, `reads`, `elapsed_time`, `cost`, `receipt_ids`.
- `InvestigationExecutor` aliases `RecursiveInvestigationExecutor`.
- Specialized components include `NoisyShapePosterior`, `LocalNonlinearInstrument`, `ExponentialRelaxationInstrument`, `BenchmarkScore`, `infer_noisy_shape_posterior()`, `run_depth2_nonlinear_investigation()`, `run_local_nonlinear_investigation()`, `run_adaptive_flat_nonlinear_planner()`, `enumerate_local_nonlinear_benchmark()`, `test_single_exponential_joint_residual()` and `run_exponential_relaxation_investigation()`.

The executor accepts shared credit and trial ledgers. It enforces depth ≤2, deterministic zero-LLM investigation, and one scalar read per clock tick.

Source: `m13_investigation.py:22–229,232–end`.

### 1.8 `m13_hybrid_engine.py` — Actual integration boundary

```python
Hegel2DHybridEngine(
    engine=None,
    theory=None,
    *,
    vertical_enabled=False,
    explore_budget=0,
    verification_budget=None,
    incremental_calibration=True,
)
```

The instance owns `engine`, `theory`, `trials`, `blanket`, `registry`, `calibration_graph`, `credit`, and `contracts`.

Public entrypoints:

```python
step(obs, *, experiment=None, diagnostics=None, propose=None, validate=None)
plan_experiment(options, *, diagnostics)
bind_calibration(binding_id, family_id, *, model_family=...)
register_contract(contract)
charge_llm_call(event_id, match_id, *, cost, token_cost=0)
measure(request, acquire)
run_metered_adaptive_read(reader, request, read_channel, *, risk=None, binding_id=None)
execute_protocol(lens, request, primitives)
apply_proposal_transaction(propose, validate)
```

`apply_proposal_transaction()` stages the registry, blanket, contracts and calibration graph alongside the M11 theory transaction. Rejection restores structural state while retaining acquired evidence, incurred costs and adverse validation information.

Source: `m13_hybrid_engine.py:48–270`.

### 1.9 Exact M13 → M11 hooks

| M11 module | Actual connection |
|---|---|
| `m11_contracts.py:235–249` | `FORBIDDEN_OBSERVATION_KEYS`, `canonical_json_hash()` underpin M13 contract validation and identity. |
| `m11_contracts.py:332,2126` | `WorldObservation` enters the hybrid step. `M11StepReport` is its return type. |
| `m11_dialectical_engine.py:1259,11988` | `DialecticalRevisionEngine.hegel_step(theory, obs)` performs horizontal revision. |
| `m11_theory_state.py:3463,3522,7683` | `GlobalTheoryState.transaction() → RevisionTransaction`, with `commit()` and `rollback()`. |

Additional useful M11 adapter entrypoints are `ConceptContract`, `GlobalTheoryState.register_concept_node()`, `revise_concept_version()`, `predict_rows_detailed()` and module-level `evaluate_scope_guard_mask()`.

The actual orchestration is:

```text
Hegel2DHybridEngine.step(WorldObservation)
    ├── Optional vertical trigger and proposal transaction
    └── DialecticalRevisionEngine.hegel_step(theory, obs)
            └── M11StepReport
```

**Critical distinction:** `M11StepReport.chosen_action` describes a theory revision operation. It carries no vehicle-control authorization.

---

## 2. Mapping to HegelDrive-2D V3.2.1

The following driving class and method names are proposed adapter interfaces.

| Driving module | Frozen components to wrap | Driving-specific responsibility |
|---|---|---|
| `theory_graph.py` | `GlobalTheoryState`, `ConceptContract`, `Hegel2DHybridEngine`, `M13DependencyBlanket`, `IncrementalRecertificationIndex` | Versioned driving assumptions, scope, evidence dependencies, selective invalidation and renewal. |
| `predicate_dsl.py` | `DecoderContract`, `PolicyContract`, `evaluate_scope_guard_mask()` | Typed scene predicates, temporal operators, geometry, units, missing evidence and applicability. |
| `bridges.py` | `ObservationContract`, `MeasurementReceipt`, `Binding`, `TransportEdge`, `M13DependencyBlanket` | Separate observation, intervention and execution validity checks. |
| `counterexample_store.py` | `IndependentTrialLedger`, `MeasurementReceipt`, `EvidenceVerdict`, M11 obligations | Persistent scenario failures, replay lineage, falsification witnesses and affected version IDs. |
| `runtime_policy.py` | `PolicyContract`, `ProspectiveRisk`, `GlobalWitness`, `DecisionMarginCertificate`, `IncrementalRecertificationIndex` | Implement `G_knowledge`, A0–A3 dispatch and independent `G_action` authorization. |
| `amortization.py` | `M13CreditLedger`, `AssetKey`, `StructuralBits`, `EconomicEntry`, `Payoff`, `Attribution` | Matched reuse gains, verification costs, maintenance forecasts and asset retention. |

### 2.1 `theory_graph.py`

```python
class DrivingTheoryGraph:
    def __init__(self, hybrid: Hegel2DHybridEngine):
        self.hybrid = hybrid
        self.recertification = IncrementalRecertificationIndex()

    def register_assumption(self, assumption): ...
    def revise_assumption(self, proposal): ...
    def invalidate(self, changed_versions): ...
    def reverify(self, changed_versions, budget): ...
```

Keep `hybrid.theory` authoritative for M11-compatible hypotheses. Attach driving dependencies to `hybrid.blanket` using version-qualified IDs.

```text
sensor@v → decoder@v → predicate@v → assumption@v
                                      ↓
                                bridge@v → decision@v
```

Use `apply_proposal_transaction()` for structural changes. Stage driving-owned indexes separately because the frozen transaction only covers its explicitly managed structures. Resolve `hybrid.blanket` dynamically inside callbacks because transactions replace staged objects.

### 2.2 `predicate_dsl.py`

```python
class DrivingPredicate:
    def dependencies(self): ...
    def evaluate(self, scene, history): ...
    def compile_scalar_contract(self): ...
```

Compile compatible scalar expressions into `DecoderContract.ast_expr` or `PolicyContract.action_evaluator`.

Compute lane geometry, actor relations, trajectory history, visibility and temporal predicates in the driving adapter. Preserve predicate versions and evidence provenance even when only the resulting scalar enters M13.

### 2.3 `bridges.py` — \(B_{\mathrm{obs}}\land B_{\mathrm{do}}\land B_{\mathrm{exec}}\)

| Bridge | Reusable foundation | New verification responsibility |
|---|---|---|
| \(B_{\mathrm{obs}}\) | Observation and decoder contracts, receipts, calibration provenance | Sensor-to-scene correspondence, freshness, uncertainty and observability. |
| \(B_{\mathrm{do}}\) | Intervention history, interventional `WorldObservation`, investigation obligations | Intervention semantics, relevant support and independently validated counterfactual or simulator evidence. |
| \(B_{\mathrm{exec}}\) | Versioned obligations, policy contracts, margin certificates | Planner/controller compatibility, vehicle feasibility, execution constraints and timing. |

```python
class DrivingBridgeVerifier:
    def verify_obs(self, claim, scene): ...
    def verify_do(self, claim, intervention): ...
    def verify_exec(self, claim, candidate): ...
    def verify_all(self, claim, scene, candidate): ...
```

Register each bridge as a separate dependency and register their conjunction as the decision obligation.

`M13DependencyBlanket.is_eligible()` checks the requested node's cached verdict and ancestor revocations/guards. It does **not** automatically conjunct every ancestor's verification verdict. The driving verifier must explicitly enforce all three bridge results.

### 2.4 `counterexample_store.py`

Maintain an append-only driving record containing:

```text
scenario_id, trajectory_id, measurement_id, replay_ancestry
assumption_id, assumption_version, predicate_versions
failed_bridge, proposed_action, observed_outcome
evidence_refs, verdict, affected_certificate_ids
```

Reuse `IndependentTrialLedger` for measurement deduplication. Store richer trajectories and counterfactual traces externally, referenced by stable IDs.

On verified falsification, quarantine the affected version, compute impacted obligations, and selectively reverify. Retain the counterexample even if its proposed repair is rejected.

### 2.5 `runtime_policy.py`

```text
Public scene + history
    ↓
Predicate evaluation and version checks
    ↓
G_knowledge
    ├── Scope and evidence eligibility
    ├── Observation/intervention/execution bridge verdicts
    ├── Decision ambiguity and prospective risk
    └── Current certificate eligibility
    ↓
A0 / A1 / A2 / A3 dispatch
    ↓
G_action(candidate, current_scene, execution_constraints)
    ↓
Authorized execution or independently defined fallback
```

Preserve the V3.2.1 meanings of A0–A3 in the adapter. Their individual definitions are absent from the inspected frozen sources.

Use `GlobalTheoryState.predict_rows_detailed(..., allow_extrapolation=False)` and check `PredictionResult.is_valid_in_scope` when consulting M11 predictions.

Keep online inference separate from labeled theory revision. `WorldObservation` requires one finite scalar target per row. Never manufacture future targets to invoke `step()` during runtime.

### 2.6 `amortization.py`

Wrap `hybrid.credit` directly.

- Register reusable driving assets by ID, version, scope and calibration version.
- Journal each realized acquisition or computation cost once.
- Record matched incremental gains using `record_gain()`.
- Evaluate accumulated and prospective returns using `lifecycle_value()` and `future_value()`.
- Use `retention()` for economic lifecycle management, subject to independent validity and safety checks.

Economic profitability must never authorize an otherwise ineligible driving action.

---

## 3. Domain-specific gaps and reuse boundaries

| Component | Reuse decision | Reason |
|---|---|---|
| M11 theory transactions and versioning | **Verbatim** | Structural commit/rollback and evidence preservation generalize. |
| `M13DependencyBlanket` | **Verbatim** | Generic directed dependencies, guards, quarantine and selective verification. |
| `IndependentTrialLedger` | **Verbatim with adapter** | Generic provenance and deduplication, scalar telemetry/targets. |
| `M13CreditLedger` | **Verbatim** | Generic economic events and asset accounting. |
| Decision identifiability and ambiguity | **Verbatim with inputs** | Driving supplies Jacobians, plausible models and aligned action utilities. |
| `IncrementalRecertificationIndex` | **Conditional reuse** | Requires defensible driving-specific sensitivity and uncertainty bounds. |
| `ProspectiveRisk` | **Conditional reuse** | Useful statistical support guard. Physical acquisition safety is caller-supplied. |
| Observation and decoder execution | **Adapt** | Fixed scalar grammar and restricted protocol operations. |
| Crossed calibration and transport | **Specialized reuse only** | Linear response signatures, additive slope contrasts and scalar transported latents. |
| `EmpiricalPolicyFitter` | **Replace for driving** | Binary actions, fixed scalar features and exploratory action flipping. |
| Recursive investigation executor | **Adapt where compatible** | Depth-two scalar acquisition with fixed per-read accounting. |
| Nonlinear benchmark solvers | **Exclude from runtime** | Specialized polynomial residual tests and instrument models. |

Two particularly important boundaries:

1. The \(r=b+gs\) instrument and exact rational DP reference verifier belong to the pilot environments identified in `workflow/ROADMAP.md:37`. They are not mandatory dependencies of `Hegel2DHybridEngine`.
2. `compute_exact_collision_bound()` measures an empirical prediction-error floor caused by identical public views with differing targets. It has no vehicle-collision semantics.

---

## 4. Recommended branching and packaging

Create a separate worktree from the completed monograph commit when implementation begins.

```bash
git worktree add -b feat/hegel-drive-2d ../hegel-drive-2d 60ccfe5b4
```

Recommended layout:

```text
Hegel Machine/
├── pyproject.toml
├── src/
│   ├── hegel_machine/                 # Frozen, untouched
│   └── hegel_drive_2d/
│       ├── __init__.py
│       ├── theory_graph.py
│       ├── predicate_dsl.py
│       ├── bridges.py
│       ├── counterexample_store.py
│       ├── runtime_policy.py
│       ├── amortization.py
│       └── adapters/
│           ├── __init__.py
│           ├── scene.py
│           ├── simulator.py
│           └── execution.py
├── tests/
│   └── hegel_drive_2d/
│       ├── test_frozen_engine_parity.py
│       ├── test_bridge_conjunction.py
│       ├── test_counterexample_invalidation.py
│       ├── test_runtime_gates.py
│       └── test_amortization.py
└── scripts/
    └── run_hegel_drive_2d.py
```

The existing `pyproject.toml` already discovers packages under `src/`, so this sibling package requires no changes to frozen engine sources.

**Dependency direction:** `hegel_drive_2d → hegel_machine.cognition`, exclusively.

Initial acceptance tests should establish frozen-engine parity, replay deduplication, bridge conjunction, selective/full reverification equivalence, stale-certificate rejection, structural rollback with retained costs, and independent action authorization.

Because `workflow/` is locally Git-ignored, preserve any driving-specific architecture contract in a tracked location such as `Hegel Machine/docs/hegel_drive_2d/`.

---

## Bottom line

Reuse the frozen engine for **theory evolution, executable evidence provenance, selective invalidation, bounded investigation, decision renewal and amortized credit**.

The driving contribution is the explicit semantics connecting scene evidence to intervention validity and executable decisions. That boundary belongs entirely in `hegel_drive_2d/`.

**Inspection complete.** No files edited, no branches created, and no tests or live experiments executed.