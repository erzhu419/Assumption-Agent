"""Offline M2a-0 regressions for evidence, quarantine, acquisition and fair comparison."""
import ast
from dataclasses import replace
from math import fsum
from pathlib import Path

import numpy as np
import pytest

from hegel_machine.cognition.m11_contracts import WorldObservation
from hegel_machine.cognition.m13_contracts import (
    AssetRetentionStatus, ContractLifecycle, EvidenceVerdict, IndependentTrialLedger,
    MeasurementReceipt, ObservationContract, PolicyContract, TransportPermission,
)
from hegel_machine.cognition.m13_hybrid_engine import Hegel2DHybridEngine
from hegel_machine.cognition.m13_observation_design import (
    Experiment, RiskLimits, RiskSnapshot, compute_experimental_nvoi,
    evaluate_prospective_risk_guard, evaluate_vertical_trigger,
)
from hegel_machine.cognition.m13_policy_fit import (
    EmpiricalPolicyFitter, TransitionRecord, _features, compute_contrast_evsi,
)
from hegel_machine.cognition.m13_transport import (
    CrossedCalibrationEstimator, M13DependencyBlanket, M13TransportRegistry,
)
from m13_llm_bridge import Bridge
import m13_pilot_arms as pilot
from test_m13_stage0_falsification import ERRORS, _match, _receipt, _registry, _response, _sources


def test_scan_flat_matches_graph_under_unlimited_resources():
    bridge = Bridge(mock=True, limit=232)
    assert pilot.Agent("F_01_scan").graph is pilot.Agent("F_00_scan").graph is None
    for name in pilot.STREAMS:
        for flat, indexed in (("F_00_scan", "H_10"), ("F_01_scan", "G_11")):
            scan = pilot.run_arm(name, flat, bridge)
            graph = pilot.run_arm(name, indexed, bridge)
            assert scan["rounds"].keys() == graph["rounds"].keys()
            for label, row in scan["rounds"].items():
                other = graph["rounds"][label]
                for metric in pilot.WORK:
                    assert all(type(r[metric]) is int and r[metric] >= 0 for r in (row, other))
                # Compare proposals, routes, repairs, evidence, fits, actions and payoffs.
                keys = row.keys() - {"id", *pilot.WORK}
                assert keys == other.keys() - {"id", *pilot.WORK}
                assert {k: row[k] for k in keys} == {k: other[k] for k in keys}
            assert scan["rounds"]["4v"]["route"] == ("crossed" if flat == "F_01_scan" else "horizontal")
            if flat == "F_01_scan":
                assert any(r["route"] == "template_transfer" for r in scan["rounds"].values())
                assert scan["score"]["bindings_scanned"] > graph["score"]["bindings_scanned"] > 0
                assert scan["score"]["obligations_reverified"] > graph["score"]["obligations_reverified"]
    assert bridge.physical_calls == 0


def test_exact_storage_reversal_with_repeated_ambiguity(monkeypatch):
    """Both storage alignments produce identical public feedback on this schedule."""
    for arm in ("F_01_bundle", "F_01_scan", "G_11"):
        agent, stream = pilot.Agent(arm), pilot.Stream("h2d_dev_01")
        pair = stream.initial
        assert pair[1] == pilot.P
        bridge = Bridge(mock=True, limit=1)
        # Stop after two paid reference episodes to isolate the first ambiguous reuse.
        with monkeypatch.context() as patch:
            patch.setattr(pilot, "EPISODES", 2)
            agent.run_round(pair, stream.world(pair, round_idx=1), bridge, "source")
        support = agent.monitor.support
        assert support[pilot.P, 1] == support[pilot.P, -1]
        stream.gains[pair[0]] *= -1
        row = agent.run_round(pair, stream.world(pair, round_idx=5), bridge, "return")
        assert row["route"] == "exact" and row["repairs"] == ["ambiguous"]
        assert [ep["verdict"] for ep in row["episodes"]] == ["UNRESOLVED", "VERIFIED", "UNRESOLVED"]
        assert [ep["N_read"] for ep in row["episodes"]] == [2, 4, 2]
        assert row["evidence_counts"] == [6, 0, 3] and row["calibration_version"] == 2
        old, new = agent.archive
        assert not old.usable and all(r.quarantined for r in old.transitions)
        assert all(r.verdict == EvidenceVerdict.UNRESOLVED for r in new.transitions[-3:])
        assert agent.clean_transitions(pair) == new.transitions[3:6]
        assert row["pending_check"] == "ambiguous"
        followup = agent.run_round(pair, stream.world(pair, round_idx=6), bridge, "next")
        assert followup["episodes"][0]["reference_check"] == "ambiguous"
        assert followup["evidence_counts"][0] == 3 and not followup["N_LLM"]


def test_duplicate_measurement_cannot_inflate_independent_trials():
    original = _receipt(1, 1)
    assert original.measurement_id == original.receipt_id
    assert original.experimental_unit_id == original.trial_id
    same_unit = replace(_receipt(2, 3), experimental_unit_id=original.experimental_unit_id)
    other_unit = _receipt(3, 6)
    ledger = IndependentTrialLedger([original, same_unit, other_unit])
    assert ledger.clustered_variance() == 4  # independent unit means 2 and 6
    ledger.append(replace(original, receipt_id="copy", trial_id="renamed",
                          experimental_unit_id="fresh", replay_ancestry=None))
    ledger.append(replace(other_unit, receipt_id="replay", measurement_id="new",
                          replay_ancestry=other_unit.receipt_id))
    assert len(ledger.receipts) == 5
    assert ledger.independent_trials == (original, same_unit, other_unit)
    assert ledger.target_clusters == {"trial1": (1, 3), "trial3": (6,)}
    assert ledger.clustered_variance() == 4
    with pytest.raises(ValueError):
        IndependentTrialLedger([original, same_unit]).clustered_variance()
    with pytest.raises(ValueError):
        replace(original, measurement_id="")


def test_public_executor_has_no_private_reward_constants():
    tree = ast.parse(Path(pilot.__file__).read_text(encoding="utf-8"))
    assert "reward_check" not in {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    numbers = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
               and type(n.value) in (int, float)}
    assert not numbers.intersection({0.116, 1647, 2750, 22000, 0.25, 0.5, 0.75, 1.125, 1.25, 1.375})
    for cls in (pilot.Agent, pilot.PredictiveConsistencyMonitor):
        body = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls.__name__)
        assert not {n.attr for n in ast.walk(body) if isinstance(n, ast.Attribute)}.intersection(
            {"_state", "_gain", "_channels", "transition", "initial", "shocks"})
        assert not {n.id for n in ast.walk(body) if isinstance(n, ast.Name)}.intersection(
            {"P", "Q", "CoupledStorageEnv", "DeadlineQueueEnv"})


def test_partial_measurement_failure_preserves_payment():
    lens = pilot._protocol("inst_0", "decoder", "read_channel", [0, 1])
    for budget, failure, expected in ((0.03, ValueError, 1), (0.06, RuntimeError, 2)):
        agent = pilot.Agent("F_01_scan", explore_budget=budget)
        calls = []

        def acquire(i):
            calls.append(i)
            assert agent.credit.explore_spent == pytest.approx(len(calls) * lens.cost_per_call)
            if i:
                raise RuntimeError("Second scalar failed")
            return 0.8

        with pytest.raises(failure, match="budget|Second scalar"):
            agent.read(lens, 1, "trial", {"step": 0}, {"read_channel": acquire})
        assert calls == list(range(expected))
        assert len(agent.credit.events) == expected
        assert agent.credit.payoff().C == budget
        receipt, = agent.trials.receipts
        assert receipt.raw_telemetry == {"read_channel": 0.8}
        assert receipt.probe_cost == 0.03 and receipt.experimental_unit_id == "trial"
        assert receipt.intervention_history == ('["read_channel",0]',)


def test_policy_invariant_to_constant_reward_translation():
    """Translate every reward, lagged reward and remaining stage of every return."""
    policy = PolicyContract("vote", 1, "control", (), {}, {"0": "0", "1": "1"},
                            {}, ContractLifecycle.VALIDATED)
    rows = []
    for i in range(24):
        actions = [i % 2, i // 2 % 2, i // 4 % 2]
        z = (1 if i % 3 else -1) * (3 + i % 2) / 8
        rewards = [z * (1 - 2 * actions[0]), (i % 5) / 8, (i % 7 - 3) / 4]
        for h, action in enumerate(actions):
            rows.append(TransitionRecord(
                f"trial{i}", "instrument", 1, "control", h, 1 + h * (i % 4) / 8,
                actions[h - 1] if h else -1, rewards[h - 1] if h else 0,
                z, action, rewards[h], fsum(rewards[h:]),
            ))

    def translate(row, c):
        return replace(row, reward=row.reward + c, prev_reward=row.prev_reward + (c if row.step else 0),
                       return_to_go=row.return_to_go + (3 - row.step) * c)

    def fit(block):
        fitter = EmpiricalPolicyFitter()
        fitter.update_policy_parameters(policy, block)
        return fitter

    reference = fit(rows)
    for h, model in reference.fits.items():
        block = [row for row in rows if row.step == h]
        residuals = []
        for row in block:
            state = row.total, row.previous, row.prev_reward, row.z_hat
            a, b = _features(*state, 0), _features(*state, 1)
            np.testing.assert_array_equal(a[4:], -b[4:])
            residuals.append(row.return_to_go - model.predict((a, b)[row.action])[0])
        rss = fsum(error**2 for error in residuals)
        assert 0 < model.effective_dof < len(block)
        assert model.noise_variance == pytest.approx(
            max(1e-4, rss / (len(block) - model.effective_dof))
        )

    scores = {"0": 0, "1": 1}
    for shift in (-512, 0, 37.125):
        shifted = fit([translate(row, shift) for row in rows])
        for h, model in reference.fits.items():
            other = shifted.fits[h]
            assert other.weights[0] - model.weights[0] == pytest.approx((3 - h) * shift)
            np.testing.assert_allclose(other.weights[1:], model.weights[1:], atol=1e-11, rtol=1e-11)
            assert other.noise_variance == pytest.approx(model.noise_variance, abs=1e-11)
            old, new = rows[h], translate(rows[h], shift)
            predictions, decisions = [], []
            for fitter, row in ((reference, old), (shifted, new)):
                predictions.append(fitter.fits[h].predict_contrast(
                    row.total, row.previous, row.prev_reward, row.z_hat,
                ))
                public = dict(step=h, total=row.total, previous=row.previous, reward=row.prev_reward)
                decisions.append(fitter.select_action(scores, public, row.z_hat))
            assert predictions[0] == pytest.approx(predictions[1], abs=1e-11)
            assert decisions[0] == decisions[1]

        # One verified direction still merits acquisition when the archive is
        # nonempty. Neither ambiguous nor rejected counterexamples fill the gap.
        one = translate(rows[0], shift)
        opposite = replace(one, trial_id="opposite", action=1, return_to_go=-1e6)
        unresolved = replace(opposite, verdict=EvidenceVerdict.UNRESOLVED)
        rejected = replace(opposite, quarantined=True)
        assert not unresolved.is_verified and not unresolved.quarantined
        assert rejected.verdict is EvidenceVerdict.REJECTED
        assert replace(opposite, verdict=EvidenceVerdict.REJECTED).quarantined
        assert not fit([unresolved, rejected]).fits
        sparse = fit([one, unresolved, rejected])
        assert sparse.fits[0].noise_variance == 1e-4
        assert sparse.fits[0].weights[0] == pytest.approx(one.return_to_go)
        view = dict(step=0, total=one.total, previous=-1, reward=0)
        assert sparse.select_action({"0": 1, "1": 0}, view, one.z_hat) == 1
        assert sparse.probe_used
    assert compute_contrast_evsi(0, 1) > compute_contrast_evsi(1, 1) > 0
    assert compute_contrast_evsi(1, 0) == 0


def test_quarantine_survives_guard_reactivation():
    blanket = M13DependencyBlanket()
    blanket.add_binding("sensor", "cal/1", "decoder/1", "role/1", "use/1", "old")
    blanket.add_dependency("use/1", "guarded")
    blanket.add_route("gate", "guarded", active=False)
    blanket.add_binding("sensor", "cal/2", "decoder/2", "role/2", "use/2", "fresh")
    cached = {"old": True, "guarded": True, "fresh": True}
    assert blanket.eligible_obligations(cached) == {"old", "fresh"}
    revoked = blanket.quarantine("cal/1", cached)
    assert revoked == {"old": False, "fresh": True}
    assert blanket.eligible_obligations(cached) == {"fresh"}

    # Support added while the route is dormant also depends on the cut.
    blanket.add_dependency("guarded", "late")
    expected = {"old": False, "guarded": False, "fresh": True}
    assert blanket.reverify({"sensor"}, revoked, lambda _: True, guard_updates={"gate": True}) == expected
    assert blanket.reverify(set(), cached, lambda _: True) == expected
    assert not blanket.is_eligible("late", {"late": True})
    assert "late" not in blanket.live_dependents("sensor")
    assert blanket.verify_blanket_parity_with_full_reverify({"sensor"}, expected, lambda _: True)

    # A stale certificate cannot authorize scoring through the revoked source.
    left, right = _sources()
    registry = M13TransportRegistry(blanket)
    registry.register(left)
    registry.register(right)
    key = _match(registry).edge_id
    estimate = CrossedCalibrationEstimator.estimate_correlated([0.7, 0, 0], np.zeros((3, 3)), 1)
    registry.validate(key, estimate, [0.7], observed=left.response, max_bias_squared=0)
    registry.certify(key, action_margin=1)
    blanket.quarantine(left.decoder.digest(), {left.key(): True, right.key(): True})
    assert not registry.is_eligible(left.key()) and registry.is_eligible(right.key())
    assert _match(registry) is None
    with pytest.raises(ValueError):
        registry.score(key, {"total": 4}, {"x": 0.5, "zero": 2})


def test_rejected_binding_cannot_revive_by_budget_change():
    left, right = _sources()
    registry = _registry(left, right)
    edge = _match(registry)
    larger = dict(ERRORS, eps_calibration=0.1)
    alias = _match(registry, target_domain="other", error_budget=larger)
    estimate = CrossedCalibrationEstimator.estimate_correlated([0.7, 0, 0], np.eye(3) * 1e-6, 1)
    registry.validate(alias.edge_id, estimate, [0.7], observed=left.response, max_bias_squared=0)
    registry.certify(alias.edge_id, action_margin=1)
    registry.validate(edge.edge_id, estimate, [0.7], observed=_response(2), max_bias_squared=0)

    assert all(e.status == AssetRetentionStatus.QUARANTINED for e in registry.edges)
    assert _match(registry) is None
    assert _match(registry, error_budget=larger) is None
    with pytest.raises(ValueError):
        registry.validate(edge.edge_id, estimate, [0.7], observed=left.response, max_bias_squared=0)
    with pytest.raises(ValueError):
        registry.score(alias.edge_id, {"total": 4}, {"x": 0.5, "zero": 2})

    # Rewrapping the same decoder in a different binding must also fail.
    registry.register(replace(left, response=replace(left.response, max_residual=1e-10)))
    assert _match(registry, target_domain="new", error_budget=larger) is None
    assert len(registry.edges) == 2
    registry.register(replace(left, decoder=replace(left.decoder, version=2)))
    fresh = _match(registry, error_budget=larger)
    assert fresh.permission == TransportPermission.CANDIDATE
    assert fresh.edge_id not in (edge.edge_id, alias.edge_id)

    # Even the proposal fallback can reconstruct the exact rejected sources.
    # Recheck them before the first primitive, preserving the proposal tariff.
    agent, stream = pilot.Agent("G_11"), pilot.Stream("h2d_dev_02")
    bridge = Bridge(mock=True, limit=3)
    for idx, pair in enumerate(stream.sources):
        agent.run_round(pair, stream.world(pair), bridge, f"round{idx}")
    registry = agent.graph.registry
    handle, control = stream.target
    donor, = [r.program for r in agent.archive if r.handle == handle]
    edge = registry.recombine(target_domain=control, inputs=pilot.INPUTS,
                              control=pilot._schema(control), response=donor.response,
                              error_budget=ERRORS)
    registry.validate(edge.edge_id, estimate, [4], observed=donor.response, max_bias_squared=0)
    row = agent.run_round(stream.target, stream.world(stream.target), bridge, "reproposed")
    assert row["status"] == "invalid_proposal" and row["route"] == "fallback"
    assert row["N_read"] == 0 and row["N_LLM"] == 1 and not row["utility_valid"]


def test_crossed_estimator_accounts_for_shared_measurements():
    estimate = CrossedCalibrationEstimator.estimate_correlated
    means = [0.5, 0.3, 0.1]
    # The first and third means share their full measurement error, which cancels.
    cancel = estimate(means, [[1, 0, 1], [0, 2, 0], [1, 0, 1]], 3)
    assert cancel.mean == pytest.approx(0.7)
    assert cancel.variance == 2 and cancel.advantage
    # Sharing the first two errors instead increases uncertainty.
    amplified = estimate(means, [[1, 1, 0], [1, 1, 0], [0, 0, 1]], 4)
    assert amplified.variance == 5 and not amplified.advantage
    for invalid in (np.eye(2), np.diag([1, 1, np.nan]),
                    [[1, 2, 0], [2, 1, 0], [0, 0, 1]],
                    [[1, 1, 0], [0, 1, 0], [0, 0, 1]]):
        with pytest.raises(ValueError):
            estimate(means, invalid, 1)

    registry = _registry(*_sources())
    key = _match(registry).edge_id
    valid = registry.validate(key, amplified, [amplified.mean], observed=_response(-2), max_bias_squared=0)
    assert valid.permission == TransportPermission.EMPIRICALLY_VALIDATED
    with pytest.raises(ValueError, match="uncertainty"):
        registry.certify(key, action_margin=100)


def test_calibration_only_option_preserves_future_value():
    engine = Hegel2DHybridEngine(vertical_enabled=True, explore_budget=0.06)
    future = engine.credit.future_value([(0.6, 0.2)], maintenance=0.01)
    calibration = Experiment(
        [0.5, 0.5], [[0.04, 0], [0, 0.04]], [[1, 0], [0, 1]], probe_cost=0.06,
        option="calibrate_only", future_value=future,
    )
    both = replace(calibration, option="calibrate_and_measure", probe_cost=0.12)
    # Current information is worth 0.02. Two additional channel reads cost 0.06.
    assert compute_experimental_nvoi(calibration) == pytest.approx(0.05)
    assert compute_experimental_nvoi(both) == pytest.approx(0.01)
    assert not evaluate_vertical_trigger(calibration, explore_budget=0.05).should_trigger
    assert not evaluate_vertical_trigger(replace(calibration, future_value=0),
                                         explore_budget=0.06).should_trigger

    limits = RiskLimits(1, 1, 0.2, 2, ridge=1)
    safe = RiskSnapshot([[0], [1]], [0], [[1, 0], [1, 1]], [1, 0], [1, 1], [[0, 1], [0, 1]])
    unsafe = replace(safe, point=[4], predictions=[1, 5])
    pending = evaluate_prospective_risk_guard(unsafe, limits=limits)
    assert pending.may_acquire and not pending.may_deploy_passive
    assert not pending.may_deploy_after_measurement
    resolved = evaluate_prospective_risk_guard(unsafe, safe, limits=limits)
    assert resolved.may_deploy_after_measurement and not resolved.may_deploy_passive
    blocked = evaluate_prospective_risk_guard(safe, safe, limits=limits, acquisition_safe=False)
    assert blocked.may_deploy_passive and not blocked.may_acquire
    assert not blocked.may_deploy_after_measurement
    assert not evaluate_vertical_trigger(calibration, explore_budget=1, risk=blocked).should_trigger

    def protocol(op):
        return ObservationContract(
            "lens", 1, {"inputs": {"total": "count"}, "outputs": {"balance": "fraction"},
                        "allowed_ops": [op]},
            tuple({"op": op, "args": [v], "out": f"x{v}"} for v in (0, 1)),
            "decoder", {}, (), 0.03, False, ContractLifecycle.PROPOSED,
        )

    request = MeasurementReceipt(
        "receipt", "lens", "instrument", 1, 1, "trial", "reset", "trajectory", 0, None,
        (), {"total": 1}, {}, None, 0.03, False,
    )

    def propose(h):
        with pytest.raises(ValueError, match="Calibration-only"):
            h.measure(request, lambda: pytest.fail("Unrestricted acquisition"))
        with pytest.raises(ValueError, match="Calibration-only"):
            h.execute_protocol(protocol("read_channel"), request,
                               {"read_channel": lambda _: pytest.fail("Current channel read")})
        assert not h.credit.events and not h.trials.receipts
        data = h.execute_protocol(protocol("read_reference"), request,
                                  {"read_reference": lambda x: 3 + 2 * x})
        assert data == {"x0": 3, "x1": 5}

    obs = WorldObservation("public", 0, "new", ("x",), ((1,),), (1,), 0.05)
    engine.step(obs, experiment=calibration, diagnostics={"risk": pending, "collision_bound": 0},
                propose=propose, validate=lambda _: True)
    assert engine.last_committed and engine.credit.explore_spent == 0.06
    assert engine.last_decision.nvoi == pytest.approx(0.05)
    assert {r.measurement_id for r in engine.trials.independent_trials} == {"receipt/1", "receipt/2"}
    assert {r.experimental_unit_id for r in engine.trials.receipts} == {"trial"}
