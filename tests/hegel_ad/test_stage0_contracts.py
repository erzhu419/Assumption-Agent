"""Small mathematical counterexamples and the causal message boundary."""

import math
from dataclasses import FrozenInstanceError, asdict, replace

import pytest

from hegel_ad.bicycle2d import Environment, State, allocate, homotopy
from hegel_ad.contracts import (
    CertifiedActionSet, CommandReceipt, CrossBackendAction, DependencyEdge,
    EvalTruthRecord, EvidenceNode, ObservationPacket, PredictionCommitment,
    validate_observation_packet,
)
from hegel_ad.detection import EpisodeAudit, conformal_threshold, fit_scale, route, window_statistic
from hegel_ad.inheritance import (
    DependencyGraph, InheritanceGate, PredicateVector, admit, hoeffding_lcb,
    p_upper, predicates,
)
from hegel_ad.shield import common_backup


def test_contract_version_immutability_and_valid_receipt():
    action = CrossBackendAction(-1., 0., .2, "mild_brake")
    receipt = CommandReceipt(0, action, action, "accepted", False, 0)
    packet = ObservationPacket(1, 3., 0., 0., 15., 0., 0., 0., -.2, receipts=(receipt,))
    assert validate_observation_packet(packet) is packet
    with pytest.raises(FrozenInstanceError):
        packet.t = 2
    for cls in (ObservationPacket, CommandReceipt, PredictionCommitment, EvidenceNode,
                DependencyEdge, CertifiedActionSet, EvalTruthRecord, CrossBackendAction):
        assert cls.schema_version == "1.0" and cls.__dataclass_params__.frozen
    with pytest.raises(ValueError):
        replace(receipt, status="pending")
    with pytest.raises(ValueError):
        PredictionCommitment(1, "h", (1.,), (0.,))
    with pytest.raises(ValueError):
        CertifiedActionSet(1, (), None, True, True)


@pytest.mark.parametrize("flag", ["contact", "drivable_area_violation", "wrong_way",
                                  "red_light_violation"])
def test_hard_violations_require_booleans_and_zero_utility(flag):
    truth = EvalTruthRecord("x", False, False, 0., 0., 10., .1, None, None)
    with pytest.raises(ValueError):
        replace(truth, **{flag: True})
    with pytest.raises(ValueError):
        replace(truth, utility_u=0., **{flag: 1})


def test_wrong_way_survives_bicycle_truth_and_predicates():
    env = Environment(noise=False, state=State(psi=math.pi))
    assert env.done
    truth = env.truth()
    assert truth.wrong_way is True and truth.utility_u == 0
    assert predicates(truth).direction_ok is False


def test_observation_whitelist_rejects_keys_attributes_and_nested_side_channels():
    packet = ObservationPacket(0, 0., 0., 0., 15., 0., 0., 0., 0.)
    data = asdict(packet)
    assert validate_observation_packet(data) == packet
    for key in ("scenario_id", "true_regime", "true_mu", "params", "future_states",
                "delay_queue", "q_b", "episode", "phase", "contact", "utility_u",
                "t_last", "unknown_extension"):
        with pytest.raises(ValueError):
            validate_observation_packet({**data, key: 1})

    class LeakyPacket(ObservationPacket):
        true_regime = "hidden"

    with pytest.raises(ValueError):
        validate_observation_packet(LeakyPacket(**data))
    action = CrossBackendAction(0., 0., .2, "hold")
    future = CommandReceipt(0, action, action, "accepted", False, 1)
    for bad in (dict(neighbors=((1., 2., 3., 4., 5.),)),
                dict(neighbors=({"true_regime": 0},)), dict(valid_action_mask=(1,)),
                dict(vx=math.nan), dict(receipts=(future,)), dict(receipts=({"t_last": 2},))):
        with pytest.raises(ValueError):
            validate_observation_packet({**data, **bad})


def test_on_axis_identity_joint_minimax_separation_and_nested_limits():
    for z in (-4., -1., -.5, 0., .5, 1., 4.):
        for request in ((0., z), (z, 0.)):
            assert allocate(*request, 1., "box") == allocate(*request, 1., "circle")
    for law in ("nominal", "box", "circle"):
        assert allocate(-.6, .8, 1., law) == (-.6, .8)
    box = allocate(.8, .8, 1., "box")
    circle = allocate(.8, .8, 1., "circle")
    bound = (.8 * math.sqrt(2) - 1) / 2
    assert math.dist(box, circle) / 2 == pytest.approx(bound)
    midpoint = homotopy(box, circle, .5)
    assert math.dist(box, midpoint) == pytest.approx(bound)
    assert math.dist(circle, midpoint) == pytest.approx(bound)
    assert homotopy(box, circle, 0) == box and homotopy(box, circle, 1) == circle


def test_fixed_model_alarm_defeats_frame_switching_and_uses_contiguous_windows():
    series = {"nominal": (0., 3.), "alt": (3., 0.)}
    assert max(map(min, zip(*series.values()))) == 0
    scores = {h: window_statistic([(e,) for e in row]) for h, row in series.items()}
    assert min(scores.values()) == 3.
    q = dict.fromkeys(series, 2.)
    actions = {"nominal": "hold", "alt": "brake"}
    assert route(scores, q, actions) == "path3"
    assert route({}, {}, {}) == "undecidable"
    assert route(scores, q, actions, corrupted=True) == "undecidable"
    assert route(q, q, actions) == "path2"  # rejection is strict
    assert route(q, q, dict.fromkeys(series, "hold")) == "path1"
    # An interior 4-window on channel two, then a 16-window on channel one.
    assert window_statistic([(0, 0)] + [(0, -1)] * 4 + [(0, 0)]) == 2.
    assert window_statistic([(1, 0)] * 16) == 4.
    assert window_statistic([(1,), (-1,)] * 16) == 1.


def test_pre_step_commitments_angle_wrap_and_first_whole_library_crossing():
    scale = fit_scale([(1., -2., .1), (-1., 2., -.1)])
    audit = EpisodeAudit({"a": 2., "b": 2.})
    y = (0., 0., -math.pi + .05)
    with pytest.raises(ValueError):
        audit.observe(1, y)
    for t, ax, bx in ((1, 3., 0.), (2, 0., 3.)):
        batch = tuple(PredictionCommitment(t, h, (x, 2., math.pi - .05), scale)
                      for h, x in (("a", ax), ("b", bx)))
        audit.commit(batch)
        with pytest.raises(ValueError):
            audit.commit(batch)
        errors = audit.observe(t, y)
        assert errors["a"] == pytest.approx((-ax, -1., 1.))
        assert audit.alarm_t == (None if t == 1 else 2)
    assert audit.earliest_divergence.t == 1 and audit.earliest_divergence.channel == 0
    with pytest.raises(ValueError):
        audit.commit(batch)
    with pytest.raises(ValueError, match="scale changed"):
        audit.commit(replace(p, t=3, scale_L=(1., 1., 1.)) for p in batch)
    assert len(audit.log) == 2


def test_small_calibration_set_and_zero_event_bounds():
    assert conformal_threshold(range(18), .05) == math.inf
    assert conformal_threshold(range(19), .05) == 18
    assert 1 - .05 ** (1 / 299) < .01
    assert p_upper(299) == pytest.approx(1 - .05 ** (1 / 299))
    assert p_upper(299) < .01 < p_upper(298)
    assert hoeffding_lcb([.2] * 100) == pytest.approx(.2 - math.sqrt(2 * math.log(20) / 100))
    assert hoeffding_lcb([]) == -math.inf


def test_no_model_conditioned_clairvoyant_backup():
    opposite = {"m1": ("left",), "m2": ("right",)}
    assert all(opposite.values()) and common_backup(opposite) is None
    assert common_backup({}) is None
    assert common_backup({"m1": ("left", "stop"), "m2": ("stop", "right")}) == "stop"


def test_admission_requires_each_bit_each_group_positive_gain_and_valid_evidence():
    truth = EvalTruthRecord("x", False, True, .5, 1.5, 10., 0., None, None)
    b = predicates(truth)
    assert b == PredicateVector(False, True, False, True, clearance_tier_1=True,
                                clearance_tier_2=False, clearance_tier_3=False,
                                ttc_tier_1=True, ttc_tier_2=False)
    old = {"w": b}
    new = {"w": replace(b, task_capability=True)}
    # A prior area violation and missed task must never mask loss of contact_free.
    assert not admit(old, {"w": replace(b, contact_free=False)}, {"a": .1}, .9, True)
    assert not admit(old, new, {"a": .1, "b": -.021}, .9, True)
    assert not admit(old, new, {"a": .1}, .01, True)
    assert not admit(old, new, {"a": .1}, .9, False)
    assert admit(old, new, {"a": -.02}, .011, True)
    assert not admit(old, {}, {"a": .1}, .9, True)


@pytest.mark.parametrize("prior, challenger", [
    pytest.param((2., 1.), (.1, 1.), id="clearance-with-low-ttc"),
    pytest.param((.2, 2.), (.2, .5), id="ttc-with-low-clearance"),
    pytest.param((1.5, 1.), (1., 1.), id="clearance-tier-2"),
    pytest.param((2.5, 1.), (2., 1.), id="clearance-tier-3"),
    pytest.param((.2, 2.5), (.2, 2.), id="ttc-tier-2"),
])
def test_commit_rejects_independent_margin_regression(prior, challenger):
    def panel(margins):
        truth = EvalTruthRecord("x", False, False, *margins, 10., .1, None, None)
        return {"w": predicates(truth)}

    gate = InheritanceGate(panel(prior))
    gate.freeze("candidate", "support", 0)
    group = {"nominal": {f"g{i}": .5 for i in range(80)}}
    target = {f"v{i}": .5 for i in range(80)}
    assert gate.commit(panel(challenger), group, target) is False


@pytest.mark.parametrize("tier", ["clearance_tier_1", "clearance_tier_2", "ttc_tier_1"])
def test_margin_tiers_must_be_nested(tier):
    b = predicates(EvalTruthRecord("x", False, False, 2.5, 2.5, 10., .1, None, None))
    with pytest.raises(ValueError):
        replace(b, **{tier: False})


def test_recursive_invalidation_and_irrelevant_deletion():
    g = DependencyGraph()
    for node in (EvidenceNode("obs", "obs", 0), EvidenceNode("unused", "obs", 0),
                 EvidenceNode("law", "law", 1, ("obs",)), EvidenceNode("memo", "memo", 1, ("law",)),
                 EvidenceNode("cert", "cert", 2, ("memo",)), EvidenceNode("other_obs", "obs", 0),
                 EvidenceNode("other_cert", "cert", 1, ("other_obs",))):
        g.add(node)
    with pytest.raises(ValueError):
        g.add(EvidenceNode("premature", "cert", 0, ("law",)))
    assert DependencyEdge("memo", "cert") in g.edges
    assert g.invalidate("unused") == {"unused"}
    assert g.valid("cert")
    assert g.invalidate("obs") == {"obs", "law", "memo", "cert"}
    assert g["cert"].status == "revoked"
    assert set(g.live()) == {"other_obs", "other_cert"}
    assert g.live() == DependencyGraph.replay(g.log, {"obs", "unused"}).live()


def test_independent_validation_and_monotone_history_after_withdrawal():
    init = {"w": predicates(EvalTruthRecord("x", False, False, .1, 1., 10., .1, None, None))}
    gained = {"w": replace(init["w"], task_capability=True)}
    gate = InheritanceGate(init, graph=DependencyGraph())
    gate.reserve_test("unseen")
    gate.freeze("a", "obs", 0)
    assert gate.provisional.status == "provisional" and gate.committed is None
    group = {"nominal": {f"g{i}": .5 for i in range(100)}}
    target = {f"v{i}": .5 for i in range(100)}
    assert gate.commit(gained, group, target)
    assert gate.committed.status == "committed" and gate.provisional is None
    gate.freeze("test-only", "one-shot", 1)
    gate.discard_provisional()
    assert gate.provisional is None and gate.committed.payload == "a"
    with pytest.raises(ValueError):
        gate.freeze("repeat", "one-shot", 2)
    for i, prohibited in enumerate(("obs", "w", "unseen", "v0")):
        gate.freeze("b", f"support{i}", i + 1)
        fresh_group = {"nominal": {f"a{j}": .5 for j in range(100)}}
        fresh_target = {f"b{j}": .5 for j in range(100)}
        assert not gate.commit(gained, fresh_group, {**fresh_target, prohibited: .5})
    gate.invalidate("obs")
    assert gate.committed is None and gate.baseline == gained
    assert not admit(gate.baseline, init, {"nominal": .5}, .5, True)


def test_committed_branch_reverts_to_last_valid_policy_with_baseline_intact():
    panel = {"w": predicates(EvalTruthRecord("x", False, False, .1, 1., 10., .1, None, None))}
    gate = InheritanceGate(panel, graph=DependencyGraph())
    for t, key in enumerate(("first", "second", "child")):
        dependencies = ("cert:second",) if key == "child" else ()
        gate.freeze(t, key, t, dependencies=dependencies)
        if key == "child":
            panel["w"] = replace(panel["w"], clearance_tier_1=True)
        assert gate.commit(panel, {"nominal": {f"{t}g{i}": .5 for i in range(100)}},
                           {f"{t}v{i}": .5 for i in range(100)})
    assert gate.committed.payload == 2
    assert "cert:child" in gate.invalidate("second")
    assert [p.payload for p in gate.history] == [0]
    assert gate.baseline == panel and gate.committed.payload == 0
    assert gate.graph.live() == DependencyGraph.replay(gate.graph.log, {"second"}).live()
