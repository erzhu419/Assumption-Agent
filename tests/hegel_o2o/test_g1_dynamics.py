"""Parametric regressions for quarantine, exact replay and witness pricing."""

from dataclasses import replace
from fractions import Fraction as F

import pytest

from hegel_o2o._g1_dynamics import _fixture, dynamics_program
from hegel_o2o.g1_env import make_episode, make_family_spec
from hegel_o2o.kernel import BudgetExceeded
from hegel_o2o.schema_lift import BinOp, Const, Field, IfElse, SchemaAST
from hegel_o2o.types import (
    ActionVerb as V, LiftCandidate, NodeStatus, WireAction, format_wire_action, parse_wire_actions,
)


CHAIN = {"joint.readout", "forecast", "controller"}
TARGETS = (("mechanism", "law.memoryless"), ("sensor_shift", "sensor.zero"))


def _send(episode, action):
    text = format_wire_action(action, compact=True)
    assert len(text.encode()) <= 384 and parse_wire_actions(text) == (action,)
    result = episode.step_wire(text)
    assert episode.kernel.full_rebuild_verify()
    return result


def _handle(episode, key):
    handle = episode.handle(key)
    if handle not in {n.handle for n in episode.public_state().frontier}:
        _send(episode, WireAction(V.ROUTE_TREE, handle))
    return handle


def _probes(episode):
    return sorted(episode.public_state().probes, key=lambda q: q.inputs[2])


def _candidate(spec):
    p = spec.params
    if spec.regime == "sensor_shift":
        return LiftCandidate("patch", p["sensor_bias"])
    return LiftCandidate("schema_lift", dynamics_program(p["alpha"], p["gamma"], p["beta"]))


@pytest.mark.parametrize("regime,target", TARGETS)
@pytest.mark.parametrize("seed", [2, 7])
def test_paid_trials_localize_then_renew_the_exact_readout_chain(regime, target, seed):
    spec = make_family_spec("D3", regime, seed=seed, extra_nodes=5)
    episode = make_episode(spec)
    k = episode.kernel
    first, _, second = _probes(episode)
    _send(episode, first.action())
    assert k.nodes.keys() - k.grounded == CHAIN
    assert k.nodes["joint.readout"].status is NodeStatus.SUSPECT
    _send(episode, second.action())
    assert k.nodes[target].status is NodeStatus.REFUTED
    assert k.journal.spent == 2 * spec.tariffs.probe
    assert "fallback.client" in k.grounded
    handle = _handle(episode, target)
    before = k.journal.spent
    assert _send(episode, WireAction(V.AUFHEBUNG_LIFT, handle, _candidate(spec)))
    assert k.journal.spent - before == (
        spec.tariffs.verify + (spec.tariffs.schema_lift if regime == "mechanism" else 0))
    for name in CHAIN | {target}:
        assert name in k.grounded and k.nodes[name].version == 2
    assert k.proof_bindings["joint.readout"][target] == 2
    assert k.proof_bindings["forecast"]["joint.readout"] == 2
    assert k.proof_bindings["controller"]["forecast"] == 2
    assert k.nodes["law.zero_lag"].version == 1
    for probe in _probes(episode):
        _send(episode, probe.action())
        assert "controller" in k.grounded


def test_applied_lag_only_visible_after_paying_and_quarantine_upgraded_on_completion():
    episodes = [make_episode(make_family_spec("D3", regime, seed=5)) for regime in
                ("mechanism", "stationary", "sensor_shift", "confounded")]
    episode = episodes[-1]
    assert all(e.public_state() == episode.public_state() for e in episodes)
    k = episode.kernel
    joint = k.nodes["joint.readout"].binding
    lags = set()
    for index, probe in enumerate(_probes(episode)):
        previous, x, _, _ = _send(episode, probe.action())
        lags.add(x - previous)
        assert k.nodes.keys() - k.grounded == CHAIN
        assert k.nodes["joint.readout"].binding == joint
        assert k.nodes["joint.readout"].status is (
            NodeStatus.REFUTED if index == 2 else NodeStatus.SUSPECT)
    assert len(lags) == 1


@pytest.mark.parametrize("regime,target", TARGETS)
def test_lift_replays_unpaid_baseline_with_zero_tolerance(monkeypatch, regime, target):
    spec = make_family_spec("D3", regime)
    episode = make_episode(spec)
    for probe in _probes(episode)[::2]:
        _send(episode, probe.action())
    actual = episode._trial

    def shifted(name):
        t = actual(name)
        return replace(t, observed=t.observed + F(1, 2**32)) if name == "baseline" else t

    monkeypatch.setattr(episode, "_trial", shifted)
    assert not _send(episode, WireAction(V.AUFHEBUNG_LIFT, _handle(episode, target), _candidate(spec)))
    assert episode.kernel.nodes[target].version == 1
    assert CHAIN.isdisjoint(episode.kernel.grounded)


def test_correct_one_step_predictions_do_not_certify_a_broken_rollout():
    spec = make_family_spec("D3", "mechanism", seed=0)
    episode = make_episode(spec)
    for probe in _probes(episode)[::2]:
        _send(episode, probe.action())
    # The unprobed reset step visits a state outside the one-step suite.
    baseline = episode._trial("baseline")
    program = _candidate(spec).artifact
    poisoned = replace(program, root=IfElse(
        BinOp("==", Field("x"), Const(baseline.observed)), Const(0), program.root))
    assert _fixture(episode._model).verify(poisoned)
    assert not episode.kernel.lift("law.memoryless", LiftCandidate("schema_lift", poisoned))
    assert episode.kernel.full_rebuild_verify()


def test_sensor_admission_rejects_inexact_readings_and_disabled_channel():
    spec = make_family_spec("D3", "sensor_shift")
    for allow in (True, False):
        episode = make_episode(spec, allow_sensor_patch=allow)
        for probe in _probes(episode)[::2]:
            _send(episode, probe.action())
        value = spec.params["sensor_bias"] + (F(1, 1024) if allow else 0)
        action = WireAction(V.AUFHEBUNG_LIFT, _handle(episode, "sensor.zero"),
                            LiftCandidate("patch", value))
        assert not _send(episode, action)
        assert episode.kernel.nodes["sensor.zero"].version == 1
        assert CHAIN.isdisjoint(episode.kernel.grounded)


@pytest.mark.parametrize("regime,target", TARGETS)
def test_broken_latent_sentinel_blocks_both_revision_paths(regime, target):
    spec = make_family_spec("D3", regime)
    episode = make_episode(spec)
    for probe in _probes(episode)[::2]:
        _send(episode, probe.action())
    k = episode.kernel
    broken = replace(k.nodes["law.zero_lag"], version=2, artifact=SchemaAST(Const(-911)))
    assert k.certify(broken, lambda _: True)
    assert not _send(episode, WireAction(V.AUFHEBUNG_LIFT, _handle(episode, target), _candidate(spec)))
    assert k.nodes[broken.node_id].status is NodeStatus.REFUTED
    assert k.nodes[target].version == 1


@pytest.mark.parametrize("regime", ["mechanism", "confounded"])
def test_witness_shape_is_public_scope_check_is_paid(monkeypatch, regime):
    episode = make_episode(make_family_spec("D3", regime))
    k = episode.kernel
    handle = _handle(episode, "law.memoryless")
    witness = {"version": 1, "trials": ((0, 1, -1, 99), (2, 1, 1, 99), (1, 1, 0, 99))}
    start = k.journal.spent
    assert not _send(episode, WireAction(V.REFUTE, handle, witness))
    assert k.journal.spent - start == k.tariffs.verify
    assert k.nodes.keys() == k.grounded

    unfunded = make_episode(make_family_spec("D3", regime, budget=F(0)))
    handle = _handle(unfunded, "law.memoryless")
    monkeypatch.setattr(unfunded, "_intervention", lambda _: pytest.fail("Unpaid scope check"))
    text = format_wire_action(WireAction(V.REFUTE, handle, witness))
    with pytest.raises(BudgetExceeded):
        unfunded.kernel.execute(parse_wire_actions(text)[0])
    assert unfunded.kernel.full_rebuild_verify()
