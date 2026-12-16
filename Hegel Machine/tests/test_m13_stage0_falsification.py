"""Stage 0 deterministic architecture controls. No live proposer or private probe."""
from dataclasses import asdict, replace
from fractions import Fraction as F
import json

import numpy as np
import pytest

from hegel_machine.cognition.m11_contracts import EvaluationProbe, TheoryNode, WorldObservation
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState, _unique_input_support
from hegel_machine.cognition.m13_contracts import (
    AssetRetentionStatus as Status, ContractLifecycle, DecoderContract,
    IndependentTrialLedger, MeasurementReceipt, ObservationContract, PolicyContract,
    TransportPermission,
)
from hegel_machine.cognition.m13_credit import (
    AssetKey, EconomicEntry, M13CreditLedger, Payoff, StructuralBits, compute_four_world_attribution,
)
from hegel_machine.cognition.m13_hybrid_engine import Hegel2DHybridEngine
from hegel_machine.cognition.m13_observation_design import (
    Experiment, RiskLimits, RiskSnapshot, check_decision_relevant_identifiability,
    check_global_decision_ambiguity, compute_exact_collision_bound, compute_experimental_nvoi,
    compute_lipschitz_collision_bound, evaluate_prospective_risk_guard, evaluate_vertical_trigger,
    lag_one_correlation, screen_passive_misspecification,
)
from hegel_machine.cognition.m13_transport import (
    Binding, CrossedCalibrationEstimator, M13DependencyBlanket,
    M13TransportRegistry, ResponseSignature,
)
from m13_pilot_environments import (
    CoupledStorageEnv, DeadlineQueueEnv, LinearChannelInstrument, READ_COST,
    solve_exact_dp_queue, solve_exact_dp_storage,
)


STREAM = "h2d_dev_01"
SIGN = Experiment([0.5, 0.5], [[1, -1], [-1, 1]], [[1, 0], [0, 1]], 0.03)


def _receipt(i, target=None, **changes):
    return replace(MeasurementReceipt(
        f"r{i}", "lens", "instrument", 1, 1, f"trial{i}", "reset", "trajectory",
        i, None, (), {"x": 1}, {}, target, 0.03, False,
    ), **changes)


def _legacy_trace(mode):
    rng = np.random.default_rng(int.from_bytes(STREAM.encode(), "big"))
    calls, proposals, trace = [], [], []

    def oracle(domain, features, rows, intervention, var):
        calls.append((domain, features, rows, intervention, var))
        return [float(4 * t[0] / (1 + t[0])) for t in rows]

    def proposer(state, obs, diagnosis, blanket):
        proposals.append((state.full_checkpoint_digest(), obs.to_dict(), asdict(diagnosis), asdict(blanket)))

    engine = DialecticalRevisionEngine(
        active_query_oracle=oracle, external_proposer=proposer,
        tie_margin=0.25, active_query_selection_strategy="matched_random",
    )
    theory = GlobalTheoryState()
    wrapper = Hegel2DHybridEngine(engine, theory, vertical_enabled=mode == "inactive")
    initial_rng = engine._active_query_rng.bit_generator.state
    for t, x in enumerate((np.linspace(0.02, 0.08, 12), np.linspace(0.15, 0.34, 14))):
        y = 4*x/(1+x) + rng.normal(0, (0.008, 0.010)[t], size=len(x))
        obs = WorldObservation(f"batch{t}", t, "kinetics", ("x",), tuple((v,) for v in x),
                               tuple(y), (0.03, 0.04)[t])
        if mode == "legacy":
            report = engine.hegel_step(theory, obs)
        else:
            report = wrapper.step(obs, experiment=SIGN, propose=lambda _: pytest.fail("Unexpected probe"))
            if mode == "inactive":
                assert not wrapper.last_decision.should_trigger
        prediction = theory.predict_observation_detailed(obs)
        trace.append((theory.full_checkpoint_digest(), np.asarray(prediction.values).tobytes(),
                      prediction.to_dict(), engine._active_query_rng.bit_generator.state,
                      asdict(replace(report, elapsed_ms=0))))
    assert calls and proposals and initial_rng != trace[-1][3]
    assert not wrapper.credit.events and not wrapper.trials.receipts
    return calls, proposals, trace


@pytest.mark.parametrize("mode", ["disabled", "inactive"])
def test_01_invariant_1a_exact_conditional_v1_parity(mode):
    assert _legacy_trace(mode) == _legacy_trace("legacy")


def test_02_steep_nonlinear_passive_no_false_vertical():
    x = np.linspace(-3, 3, 120)
    y = 50 * x**2
    for ids in (None, np.repeat(np.arange(6), 20)):
        result = screen_passive_misspecification(x[:, None], y, trajectory_ids=ids, tolerance=1e-9)
        assert result.rmse["linear"] > 50
        assert result.rmse["quadratic"] < 1e-10
        assert result.passive_sufficient and result.explained_excess > 0.999
        decision = evaluate_vertical_trigger(SIGN, explore_budget=1, passive=result)
        assert not decision.should_trigger and decision.stage_reached == 1

    rng = np.random.default_rng(int.from_bytes(STREAM.encode(), "little"))
    rows = rng.normal(size=(120, 2))
    groups = np.repeat(np.arange(6), 20)
    lag = np.roll(rows[:, 0], 1)
    lag[::20] = 0
    for family, y in (("interaction", rows.prod(axis=1)), ("lag", lag), ("cubic", rows[:, 0]**3)):
        screen = screen_passive_misspecification(rows, y, tolerance=1e-9, trajectory_ids=groups)
        assert screen.rmse[family] < 1e-10
    x = np.tile(np.arange(-4, 5), 5)
    screen = screen_passive_misspecification(x[:, None], np.abs(x), tolerance=1e-9,
                                             trajectory_ids=np.repeat(np.arange(5), 9))
    assert screen.rmse["spline"] < 1e-10


def test_03_dual_evidence_ledger_preserves_collision():
    ledger = IndependentTrialLedger([_receipt(1, -1), _receipt(2, 1), _receipt(3, 1, replay_ancestry="r2")])
    assert len(ledger.receipts) == 3 and len(ledger.independent_trials) == 2
    assert _receipt(5, -1, replay_ancestry="").is_exact_replay()
    assert compute_exact_collision_bound(ledger) == 1
    _, pooled, _ = _unique_input_support([[1], [1]], np.array([-1.0, 1.0]))
    assert pooled.tolist() == [0]
    ledger.append(_receipt(4, 1))
    assert compute_exact_collision_bound(ledger) == pytest.approx(8/9)
    with pytest.raises(ValueError):
        ledger.append(_receipt(4, 1))

    result = compute_lipschitz_collision_bound([[0], [0.1], [3], [3.1]], [-1, 1, -1, 1], 2,
                                                solve_qp=True)
    assert len({i for pair in result.pairs for i in pair}) == 4
    assert result.lower_bound == pytest.approx(0.81)
    assert result.optimum == pytest.approx(0.81)
    overlap = compute_lipschitz_collision_bound([[0], [0], [1]], [-1, 1, 2], 1, solve_qp=True)
    assert overlap.lower_bound == pytest.approx(2/3)
    assert overlap.optimum == pytest.approx(8/9)
    flat = compute_lipschitz_collision_bound([[0], [1], [2]], [-1, 1, 0], 0, solve_qp=True)
    assert flat.optimum == pytest.approx(2/3)


def test_04_redundant_parameters_no_false_schur_trigger_and_svd_stability():
    x = np.array([1, 2, 3])
    j = np.column_stack((x, x))
    nuisance = check_decision_relevant_identifiability(
        j, [[1, 1]], noise_scales=[1, 2, 3], parameter_scales=[2, 0.5], decision_scales=[4],
    )
    assert nuisance.identifiable and nuisance.nullity == 1
    same_action = replace(SIGN, utilities=[[2, 1], [3, 1]])
    d = evaluate_vertical_trigger(same_action, local=nuisance, explore_budget=1)
    assert d.stage_reached == 3 and not d.should_trigger
    assert not check_decision_relevant_identifiability(j, [[1, -1]]).identifiable

    appendix = [[1, 0, 0], [0, 1e-5, 1]]
    stable = check_decision_relevant_identifiability(appendix, [[0, 1e-5, 1]])
    assert stable.rank == 2 and stable.nullity == 1 and stable.identifiable
    assert stable.decision_residual < 1e-12
    assert not check_decision_relevant_identifiability(appendix, [[0, 0, 1]]).identifiable
    assert check_decision_relevant_identifiability([[1, 0], [0, 1e-5]], [[0, 1]]).rank == 2


def test_05_global_decision_ambiguity_catches_sign_symmetry():
    theta = np.array([-1, 1])
    assert np.unique(theta**2).size == 1
    models = theta[:, None] * theta
    for value in theta:
        local = check_decision_relevant_identifiability([[2 * value]], [[2]])
        assert local.identifiable
        d = evaluate_vertical_trigger(replace(SIGN, utilities=models), local=local, explore_budget=1)
        assert d.should_trigger and d.ambiguity_witness.ambiguous
        assert d.nvoi == pytest.approx(0.97)
    assert not check_global_decision_ambiguity(models, epsilon=2).ambiguous
    # Each pair has a common action but no single action works for all three.
    assert check_global_decision_ambiguity([[1, 1, 0], [0, 1, 1], [1, 0, 1]]).ambiguous
    noisy = replace(SIGN, likelihood=[[0.7, 0.3], [0.3, 0.7]], validation_cost=0.01,
                    synthesis_cost=0.1, delay_cost=0.02)
    assert compute_experimental_nvoi(noisy) == pytest.approx(0.24)
    blind = replace(SIGN, likelihood=[[1, 0], [1, 0]])
    assert not evaluate_vertical_trigger(blind, explore_budget=1).should_trigger


def test_06_correlated_noise_and_identical_passive_twins_budget():
    residuals = np.repeat([-1, 1, -1, 1], 20)
    assert lag_one_correlation(residuals) > 0.9
    correlated = evaluate_vertical_trigger(SIGN, collision_bound=1, residuals=residuals, explore_budget=1)
    assert not correlated.should_trigger and correlated.stage_reached == 2
    calibrated = evaluate_vertical_trigger(SIGN, collision_bound=1, noise_variance=1, explore_budget=1)
    assert not calibrated.should_trigger and calibrated.stage_reached == 2
    assert lag_one_correlation([0, 1, 0, 1, 0, 1], [0, 0, 1, 1, 2, 2]) == 0

    # Both worlds present the same distribution of Y. Only a paid reading
    # distinguishes a latent predictor from an unrelated noise channel.
    y = np.array([-1, 1, 1, -1])
    traces = []
    for channel in ([-1, -1, 1, 1], y):
        engine = Hegel2DHybridEngine(explore_budget=0.06, vertical_enabled=True)
        trace = []
        for i, target in enumerate(y):
            d = evaluate_vertical_trigger(SIGN, explore_budget=engine.explore_budget,
                                          explore_spent=engine.credit.explore_spent,
                                          collision_bound=float(y.var()))
            trace.append(d.should_trigger)
            if d.should_trigger:
                engine.measure(_receipt(i, float(target)), lambda: {"r": float(channel[i])})
        traces.append(trace)
        assert engine.credit.explore_spent == 0.06
        with pytest.raises(ValueError, match="budget"):
            engine.measure(_receipt(10), lambda: pytest.fail("Over-budget read executed"))
    assert traces[0] == traces[1] == [True, True, False, False]


ERRORS = dict(eps_law=0.01, L_z=2, eps_lens=0.01, eps_calibration=0.01, eps_dynamics=0.01)
CONTROL = {"service_capacity": 2, "switch_capacity": 1, "loss": "expiration"}


def _response(gain):
    return ResponseSignature.from_readings([0, 0.5, 1], [4, 4+gain/2, 4+gain])


def _binding(name, gain, control, role):
    validated = ContractLifecycle.VALIDATED
    lens = ObservationContract(
        f"lens{name}", 1, {"inputs": {"total": "count"}, "outputs": {role: "fraction"},
                           "allowed_ops": ("read_channel", "read_reference")},
        ({"op": "read_channel", "args": [0], "out": "x"},
         {"op": "read_reference", "args": [0], "out": "zero"}),
        f"decoder{name}", {"invariance": "offset"}, ("cal-run",), 0.03, False, validated,
    )
    decoder = DecoderContract(lens.decoder_id, 1, f"instr{name}", {"gain": gain}, [[0.0]],
                              {"z_hat": "(raw.x - raw.zero) / cal.gain", "z_var": "0",
                               "valid": "cal.gain != 0"}, {"z_hat": [0, 1]}, validated)
    policy = PolicyContract(
        f"policy{name}", 1, "unlabeled", (role,), {"scale": 2.0},
        {"left": f"param.scale * z.{role}", "right": f"param.scale * (1 - z.{role})"},
        {"roles": {role: "fraction"}, "control": control}, validated,
    )
    return Binding("opaque", lens, decoder, policy, _response(gain))


def _sources():
    return (_binding("17", -2, {"drain": 0.5}, "share"),
            _binding("93", 3, CONTROL, "load"))


def _registry(*bindings):
    registry = M13TransportRegistry()
    for binding in bindings:
        registry.register(binding)
    return registry


def _match(registry, **changes):
    params = dict(target_domain="unseen", inputs={"total": "count"}, control=CONTROL,
                  response=_response(-2), error_budget=ERRORS)
    return registry.recombine(**(params | changes))


def _estimate(n=7):
    return CrossedCalibrationEstimator.estimate([0.5] * n, [0.3] * n, [0.1] * n,
                                                 sigma_squared=4, m=2)


def test_07_crossed_calibration_and_zero_call_recombination():
    assert not _estimate(6).advantage and _estimate(7).advantage
    estimate = _estimate()
    assert estimate.mean == pytest.approx(0.7)
    assert estimate.variance == pytest.approx(12/7) and estimate.local_variance == 2
    uneven = CrossedCalibrationEstimator.estimate([1, 3], [2, 4, 6], [1], sigma_squared=2, m=3)
    assert uneven.mean == 5 and uneven.variance == pytest.approx(2 * (1/2 + 1/3 + 1))

    source, policy = _sources()
    engine = Hegel2DHybridEngine()
    registry = engine.registry
    for binding in (source, policy):
        registry.register(binding)
    edge = _match(registry)
    assert edge == _match(_registry(policy, source))
    assert edge.source_decoder_id == source.decoder.decoder_id
    assert edge.source_policy_id == policy.policy.policy_id
    assert edge.latent_map_r == {"share": "load"}
    assert edge.permission == TransportPermission.CANDIDATE
    assert edge.total_eps_q() == pytest.approx(0.05)
    with pytest.raises(ValueError):
        registry.certify(edge.edge_id, action_margin=1)
    valid = registry.validate(edge.edge_id, estimate, [0.69, 0.71], observed=_response(-2),
                              max_bias_squared=1e-5)
    assert valid.permission == TransportPermission.EMPIRICALLY_VALIDATED
    with pytest.raises(ValueError):
        registry.certify(edge.edge_id, action_margin=2 * valid.total_eps_q())
    # R8 requires the estimate itself to support the calibration allocation.
    # A large action margin cannot make SE sqrt(12/7) fit a 0.01 error budget.
    with pytest.raises(ValueError):
        registry.certify(edge.edge_id, action_margin=0.5)
    precise = CrossedCalibrationEstimator.estimate(
        [0.5] * 7, [0.3] * 7, [0.1] * 7, sigma_squared=1e-6, m=2,
    )
    registry.validate(edge.edge_id, precise, [0.69, 0.71], observed=_response(-2),
                      max_bias_squared=1e-5)
    certified = registry.certify(edge.edge_id, action_margin=0.5)
    assert certified.permission == TransportPermission.CERTIFIED
    scores = registry.score(edge.edge_id, {"total": 4}, {"x": 0.5, "zero": 2})
    assert scores == {"left": 1.5, "right": 0.5}
    with pytest.raises(ValueError, match="margin"):
        registry.score(edge.edge_id, {"total": 4}, {"x": 1, "zero": 2})
    assert not engine.credit.events

    # Changing provenance labels cannot establish or defeat compatibility.
    relabeled = _registry(replace(source, domain="a"), replace(policy, domain="b"))
    assert _match(relabeled, target_domain="other").source_decoder_id == edge.source_decoder_id

    # Versioning one decoder invalidates its old certificate without rebuilding
    # the unchanged protocol or the policy from the other binding.
    updated = replace(source, decoder=replace(source.decoder, version=2))
    registry.register(updated)
    assert registry.edges[0].status == Status.DORMANT
    with pytest.raises(ValueError):
        registry.score(edge.edge_id, {"total": 4}, {"x": 0.5, "zero": 2})
    with pytest.raises(ValueError):
        registry.register(source)
    fresh = _match(registry)
    assert fresh.edge_id != edge.edge_id and fresh.permission == TransportPermission.CANDIDATE
    assert fresh.source_policy_id == edge.source_policy_id


def test_08_broken_calibration_and_false_analogue_rejection():
    source, policy = _sources()
    for observation, gain in ((0.8, -2), (0.7, 2), (0.7, -2.5)):
        registry = _registry(source, policy)
        edge = _match(registry)
        rejected = registry.validate(edge.edge_id, _estimate(), [observation],
                                     observed=_response(gain), max_bias_squared=1e-4)
        assert rejected.status == Status.QUARANTINED
        with pytest.raises(ValueError):
            registry.score(edge.edge_id, {"total": 4}, {"x": 0.75, "zero": 0})
    registry = _registry(source, policy)
    edge = _match(registry)
    # This passes the loose empirical test but violates the declared error allocation.
    assert registry.validate(edge.edge_id, _estimate(), [0.72], observed=_response(-2),
                             max_bias_squared=0.01).status == Status.QUARANTINED
    assert _match(registry, inputs={"total": "seconds"}) is None
    assert _match(registry, response=_response(2)) is None
    assert _match(registry, control={"service_capacity": 9}) is None
    # The right policy can consume the left decoder's typed output even if
    # its own decoder or acquisition order differs.
    changed = replace(policy.decoder, ast_expr={**policy.decoder.ast_expr, "z_hat": "raw.x * cal.gain"})
    reordered = replace(policy.lens, protocol_ops=policy.lens.protocol_ops[::-1])
    for alternate in (replace(policy, decoder=changed), replace(policy, lens=reordered),
                      replace(policy, response=ResponseSignature(3, 0.1))):
        matched = _match(_registry(source, alternate))
        assert matched.source_decoder_id == source.decoder.decoder_id
        assert matched.source_policy_id == policy.policy.policy_id

    # A different unit or an unavailable acquisition primitive still blocks transfer.
    schema = policy.lens.schema_spec
    other_units = replace(policy.lens, schema_spec={**schema, "outputs": {"load": "seconds"}})
    other_policy = replace(policy.policy, support_envelope={"roles": {"load": "seconds"}, "control": CONTROL})
    assert _match(_registry(source, replace(policy, lens=other_units, policy=other_policy))) is None
    restricted = replace(policy.lens, schema_spec={**schema, "allowed_ops": ["read_channel"]},
                         protocol_ops=(policy.lens.protocol_ops[0],
                                       {"op": "read_channel", "args": [1], "out": "zero"}))
    assert _match(_registry(source, replace(policy, lens=restricted))) is None
    other_inputs = replace(policy.lens, schema_spec={**schema, "inputs": {"total": "seconds"}})
    reads_total = replace(policy.policy, action_evaluator={"left": "public.total", "right": "0"})
    assert _match(_registry(source, replace(policy, lens=other_inputs, policy=reads_total))) is None
    with pytest.raises(ValueError, match="Unbound"):
        _registry(replace(source, lens=replace(source.lens, protocol_ops=source.lens.protocol_ops[:1])))
    assert not _response(-2).compatible(ResponseSignature.from_readings([0, 0.5, 1], [2, 1.2, 0]), 0.01)


def test_09_observation_blanket_inactive_guard_and_selective_invalidation():
    blanket = M13DependencyBlanket()
    blanket.add_binding("instrument", "c1", "d1", "r1", "p1", "o1", protocol="probe")
    blanket.add_binding("instrument", "c2", "d2", "r2", "p2", "o2")
    blanket.add_binding("other", "c3", "d3", "r3", "p3", "o3")
    blanket.add_dependency("p1", "routed")
    blanket.add_route("threshold", "routed", active=False)
    assert blanket.compute_impacted_set({"instrument"}) == {"o1", "o2"}
    for node in ("c1", "d1", "probe"):
        assert blanket.compute_impacted_set({node}) == {"o1"}
    update = {"threshold": True}
    assert blanket.compute_impacted_set(set(), guard_updates=update) == {"routed"}
    old = {"o1": True, "o2": True, "o3": True}
    new = dict(old, o1=False, routed=False)
    assert blanket.verify_blanket_parity_with_full_reverify(
        {"c1"}, old, new.__getitem__, guard_updates=update,
    )
    # Deliberately omitting an edit must be detected by the independent full pass.
    assert not blanket.verify_blanket_parity_with_full_reverify(set(), old, new.__getitem__)
    checked = []
    def verify(key):
        checked.append(key)
        return new[key]

    assert blanket.reverify({"c1"}, old, verify, guard_updates=update) == new
    assert checked == ["o1", "routed"]
    assert blanket.compute_impacted_set({"probe"}) == {"o1", "routed"}
    assert blanket.verify_blanket_parity_with_full_reverify(
        set(), new, new.__getitem__, guard_updates={"threshold": False},
    )
    assert blanket.reverify(set(), new, verify, guard_updates={"threshold": False}) == dict(old, o1=False)


def test_10_failed_paid_transaction_preserves_cost_and_telemetry():
    engine = Hegel2DHybridEngine(vertical_enabled=True, explore_budget=0.26)
    source, policy = _sources()
    key = AssetKey("pending", 1, "local", 1)
    physical = []

    def propose(h):
        h.registry.register(source)
        h.registry.register(policy)
        assert _match(h.registry)
        h.blanket.add_binding("a", "b", "c", "d", "e", "f")
        h.theory.upsert_node(TheoryNode("pending", "new", "mid_mechanism", "Provisional"))
        for contract in (source.lens, source.decoder, policy.policy):
            h.register_contract(contract)
        h.credit.register_asset(key, StructuralBits(1, 2, 3), built_at=0, build_cost=0.2)
        h.charge_llm_call("synthesis", "trial1", cost=0.20, token_cost=0.12)
        def acquire():
            physical.append(1)
            return {"r": 0.75}
        h.measure(_receipt(1, state_changed=True), acquire)

    obs = WorldObservation("public", 0, "new", ("x",), ((1,),), (1,), 0.05)
    engine.step(obs, experiment=replace(SIGN, synthesis_cost=0.2), propose=propose, validate=lambda _: False)
    assert engine.last_decision.should_trigger and engine.last_committed is False
    assert engine.elapsed_steps == 1 and physical == [1] and "pending" not in engine.theory.nodes
    assert not engine.contracts and not engine.registry.bindings and not engine.registry.edges
    assert not engine.blanket.compute_impacted_set({"a"}) and engine.credit.structural_mdl_bits == 0
    assert engine.trials.receipts[0].raw_telemetry == {"r": 0.75}
    assert engine.trials.receipts[0].state_changed
    assert engine.credit.payoff().G == pytest.approx(-0.23)
    assert engine.credit.payoff(token_tariff=True).G == pytest.approx(-0.15)
    assert engine.credit.explore_spent == pytest.approx(0.23)
    assert sum(e.llm_calls for e in engine.credit.events) == 1

    def abort(h):
        h.register_contract(source.lens)
        h.measure(_receipt(2), lambda: {"r": 0.25})
        raise RuntimeError("failed validation")

    with pytest.raises(RuntimeError, match="validation"):
        engine.apply_proposal_transaction(abort, lambda _: True)
    assert not engine.contracts and len(engine.trials.receipts) == 2
    assert engine.credit.explore_spent == pytest.approx(0.26)
    assert engine.apply_proposal_transaction(lambda h: h.register_contract(source.decoder), lambda _: True)
    assert tuple(engine.contracts.values()) == (source.decoder,)
    with pytest.raises(ValueError, match="budget"):
        engine.measure(_receipt(3), lambda: pytest.fail("Free probe"))


def test_rollback_restores_existing_asset_gains_and_status_but_keeps_payment():
    engine = Hegel2DHybridEngine(explore_budget=0.2)
    ledger = engine.credit
    key = AssetKey("existing", 1, "local", 1)
    ledger.register_asset(key, StructuralBits(1, 2, 3), built_at=1, build_cost=1)
    ledger.record_gain(key, step=1, delta_g=2)
    forecast = [(1, 1)]
    assert ledger.retention(key, t=1, forecast=forecast) == Status.ACTIVE

    def revise(h):
        h.credit.record_gain(key, step=2, delta_g=-4)
        assert h.credit.retention(key, t=2, valid=False) == Status.QUARANTINED
        h.charge_llm_call("revision", "trial", cost=0.2, token_cost=17)

    assert not engine.apply_proposal_transaction(revise, lambda _: False)
    assert ledger.lifecycle_value(key, 2) == 1
    assert ledger.retention(key, t=2, forecast=forecast) == Status.ACTIVE
    ledger.record_gain(key, step=2, delta_g=3)
    assert ledger.lifecycle_value(key, 2) == 4
    assert ledger.explore_spent == 0.2 and ledger.payoff(token_tariff=True).C == 17


def test_11_forward_option_value_and_separated_ledgers():
    ledger = M13CreditLedger(gamma=0.5)
    asset = AssetKey("decoder", 1, "pilot", 1)
    ledger.register_asset(asset, StructuralBits(10, 4, 6), built_at=2, build_cost=5)
    ledger.record_gain(asset, step=3, delta_g=2)
    forecast = [(0.5, 4), (1, 2)]
    assert ledger.lifecycle_value(asset, 3) == -4
    assert ledger.future_value(forecast, maintenance=0.25) == 1.25
    assert ledger.retention(asset, t=3, forecast=forecast) == Status.PROVISIONAL
    ledger.record_gain(asset, step=4, delta_g=20)
    assert ledger.retention(asset, t=4, forecast=forecast) == Status.ACTIVE
    assert ledger.retention(asset, t=4, forecast=forecast, valid=False) == Status.QUARANTINED
    assert ledger.retention(asset, t=4, forecast=forecast) == Status.QUARANTINED
    updated = replace(asset, calibration_version=2)
    ledger.register_asset(updated, StructuralBits(1, 1, 1), built_at=4, build_cost=0.1)
    assert ledger.retention(updated, t=4) == Status.DORMANT
    assert ledger.retention(updated, t=4, retire=True) == Status.RETIRED
    assert ledger.structural_mdl_bits == 23
    factual = EconomicEntry("control", "pair", utility=1.5, c_probe=0.03)
    ledger.record(factual)
    assert ledger.structural_mdl_bits == 23 and ledger.payoff().G == pytest.approx(1.47)
    other = M13CreditLedger()
    with pytest.raises(ValueError, match="matched"):
        ledger.incremental_call_savings(other, match_id="pair")
    other.record(factual)
    assert ledger.incremental_call_savings(other, match_id="pair") == 0
    other.record(EconomicEntry("paid", "pair", c_llm=0.2, llm_calls=1))
    assert ledger.incremental_call_savings(other, match_id="pair") == 1
    assert other.incremental_call_savings(ledger, match_id="pair") == -1
    ledger.record(EconomicEntry("return", "later", utility=2, c_probe=0.1, step=3))
    assert ledger.payoff(discounted=True).G == pytest.approx(1.47 + 0.25 * 1.9)

    worlds = [Payoff(1, 1), Payoff(3, 3), Payoff(2, 2), Payoff(8, 1)]
    effects = compute_four_world_attribution(*worlds)
    for metric, expected in {"U": (4, 3, 4), "C": (0.5, -0.5, -3), "G": (3.5, 3.5, 7)}.items():
        e = effects[metric]
        assert (e.phi_H, e.phi_V, e.interaction) == expected
        assert e.phi_H + e.phi_V == getattr(worlds[3], metric) - getattr(worlds[0], metric)


def test_12_stage1_exact_rational_dp_economics_and_zero_leakage():
    p, q = solve_exact_dp_storage(), solve_exact_dp_queue()
    assert (p.passive, p.revealed, p.voi, p.net) == (F(331, 128), F(211, 80), F(33, 640), F(-27, 3200))
    assert (q.passive, q.revealed, q.voi, q.net) == (F(9, 4), F(19, 8), F(1, 8), F(13, 200))
    assert 0 < p.voi < 2 * READ_COST < q.voi
    for env_type, total in ((CoupledStorageEnv, 1), (DeadlineQueueEnv, 4)):
        assert {sum(state[:2]) for state in env_type.initial} == {total}
        instrument = LinearChannelInstrument(-2.5, seed=STREAM + "/device")
        env = env_type(instrument, seed=STREAM + "/system")
        offsets, observed_splits = set(), set()
        for _ in range(16):
            start = env.reset()
            assert start == {"step": 0, "total": total}
            offset = instrument.read_reference(0)
            gain = instrument.read_reference(1) - offset
            assert gain == pytest.approx(-2.5)
            offsets.add(offset)
            split = (instrument.read_channel(0) - offset) / gain
            other = (instrument.read_channel(1) - offset) / gain
            assert split + other == pytest.approx(1)
            observed_splits.add(round(split, 8))
            assert instrument.cost == F(3, 25) and env.public_view() == start
            with pytest.raises(RuntimeError):
                instrument.read_reference(0)
        assert len(offsets) == 16 and observed_splits == {0.25, 0.75}
        env.reset()
        for t, action in enumerate([0, 1, 0], start=1):
            view, reward, done = env.step(action)
            assert set(view) == {"step", "total"} and view["step"] == t
            assert isinstance(reward, F) and done == (t == 3)
            with pytest.raises(RuntimeError):
                instrument.read_channel(0)
        with pytest.raises(RuntimeError):
            env.step(1)
        assert instrument.cost == 0

    levels, reward = CoupledStorageEnv.transition((F(1, 4), F(3, 4)), 0, (F(1, 8), F(3, 8)))
    assert levels == (F(1, 8), 1)
    assert reward == 1 - F(1647, 2750) * F(1, 8) - F(29, 250) * F(9, 8)
    queues, reward = DeadlineQueueEnv.transition((0, 2, 2, 0, 0), 1, (0, 2))
    assert queues == (2, 0, 0, 2, 1) and reward == F(3, 4)


def test_contract_roundtrip_immutability_and_safe_execution():
    engine = Hegel2DHybridEngine(vertical_enabled=True)
    private = EvaluationProbe("p", "transition_ood", "heldout", ("x",), ((0.0,),), (0.0,), 0.05)
    with pytest.raises(TypeError, match="public"):
        engine.step(private, experiment=SIGN)
    assert engine.elapsed_steps == 0 and not engine.theory.obligations
    source, target = _sources()
    edge = _match(_registry(source, target))
    for record in (_receipt(1, 2), source.lens, source.decoder, target.policy, edge):
        encoded = json.dumps(record.to_dict(), allow_nan=False)
        restored = type(record).from_dict(json.loads(encoded))
        assert restored == record and restored.digest() == record.digest()
        assert len(record.digest()) == 64
    public = {"x": [{"reading": 1}]}
    receipt = _receipt(1, public_view=public)
    public["x"].clear()
    assert receipt.public_view["x"][0]["reading"] == 1
    with pytest.raises(TypeError):
        receipt.public_view["x"][0]["reading"] = 2
    for bad in ({"nested": [{"oracle_action": "left"}]}, {"arg": float("nan")}):
        with pytest.raises(ValueError):
            _receipt(2, public_view=bad)
    with pytest.raises(ValueError):
        _receipt(2, target=float("inf"))
    with pytest.raises(ValueError):
        replace(edge, error_budget={"eps_law": -1})
    with pytest.raises(ValueError):
        replace(source.lens, protocol_ops=({"op": "exec", "args": [], "out": "x"},))
    with pytest.raises(ValueError):
        replace(target.policy, action_evaluator={"bad": "z.__class__"})
    for invalid in ("open('file')", "__import__('os')", "1e999", "cal.gain.real"):
        with pytest.raises(ValueError):
            replace(source.decoder, ast_expr={**source.decoder.ast_expr, "z_hat": invalid})
    with pytest.raises(ValueError):
        replace(source.decoder, calibration_cov=[[-1]])
    with pytest.raises(ValueError):
        replace(source.decoder, calibration_params={"wrong": 1})

    assert source.lens.mdl_bits() == replace(source.lens, cost_per_call=1).mdl_bits()
    instrument = LinearChannelInstrument(-2, seed=STREAM)
    env = CoupledStorageEnv(instrument, seed=STREAM)
    data = source.lens.execute({"read_channel": instrument.read_channel,
                                "read_reference": instrument.read_reference})
    z, variance, valid = source.decoder.decode(env.public_view(), data)
    assert valid and variance == 0 and round(z, 8) in (0.25, 0.75)
    revised = replace(source.decoder, calibration_params={"gain": 0}, version=2)
    assert not revised.decode(env.public_view(), data)[2]
    assert source.decoder.decode(env.public_view(), data)[2]
    assert instrument.cost == 2 * READ_COST


def test_two_stage_prospective_guard_and_conditional_projection():
    limits = RiskLimits(max_distance=1, max_leverage=1, max_disagreement=0.2, max_age=2, ridge=1)
    base = RiskSnapshot(
        support=[[0], [1]], point=[0], design=[[1, 0], [1, 1]], features=[1, 0],
        weights=[2, 1], predictions=[1.2, 1.3], action_scores=[[2, 1], [3, 0]],
    )
    pending = evaluate_prospective_risk_guard(base, limits=limits)
    assert pending.pre.prediction == 1.2 and not pending.can_deploy
    assert pending.pre.leverage == pytest.approx(2/7)
    good = evaluate_prospective_risk_guard(base, base, limits=limits, physical_interval=(0, 1))
    assert good.can_deploy and good.post.prediction == 1
    for truth in np.linspace(0, 1, 101):
        assert abs(good.post.prediction - truth) <= abs(base.predictions[0] - truth)

    for factor, change in (
        ("geometry", dict(point=[10])),
        ("leverage", dict(features=[1, 10])),
        ("domain", dict(denominators=[0])),
        ("domain", dict(log_arguments=[-1])),
        ("domain", dict(fractional_bases=[-0.1])),
        ("disagreement", dict(predictions=[1, 2])),
        ("measurement", dict(saturated=True)),
        ("measurement", dict(calibration_age=3)),
        ("measurement", dict(measurement_valid=False)),
        ("decision", dict(action_scores=[[2, 1], [1, 2]])),
    ):
        risky = replace(base, **change)
        for before, after in ((base, risky), (risky, base)):
            result = evaluate_prospective_risk_guard(before, after, limits=limits, physical_interval=(0, 1))
            assert not result.can_deploy
            assert result.pre.failed_factors | result.post.failed_factors == {factor}
    with pytest.raises(ValueError):
        evaluate_prospective_risk_guard(base, limits=limits, physical_interval=(2, 1))


def test_real_protocol_partial_acquisition_and_rollback():
    source, _ = _sources()
    instrument = LinearChannelInstrument(-2, seed=STREAM)
    env = CoupledStorageEnv(instrument, seed=STREAM)
    lens = source.lens
    primitives = {"read_channel": instrument.read_channel, "read_reference": instrument.read_reference}
    request = _receipt(1, protocol_id=lens.lens_id, instrument_id=source.decoder.instrument_id,
                       public_view=env.public_view())
    h = Hegel2DHybridEngine(vertical_enabled=True, explore_budget=0.09)

    def propose(engine):
        engine.register_contract(lens)
        data = engine.execute_protocol(lens, request, primitives)
        assert source.decoder.decode(request.public_view, data)[2]

    assert not h.apply_proposal_transaction(propose, lambda _: False)
    assert not h.contracts and h.credit.explore_spent == float(instrument.cost) == 0.06
    assert len(h.trials.receipts) == 2
    with pytest.raises(ValueError, match="budget"):
        h.execute_protocol(lens, replace(request, receipt_id="next"), primitives)
    assert h.credit.explore_spent == float(instrument.cost) == 0.09
    assert len(h.trials.receipts) == 3 and not h.trials.targets
    assert h.trials.receipts[-1].intervention_history == ('["read_channel",0]',)
    # The fourth reading is still available on the instrument itself.
    assert instrument.read_reference(0) == h.trials.receipts[1].raw_telemetry["read_reference"]
    assert evaluate_vertical_trigger(replace(SIGN, probe_cost=0.1, validation_cost=0.2),
                                     explore_budget=0.3).should_trigger
