"""Small mathematical counterexamples and the causal message boundary."""

import json
import math
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
from fractions import Fraction
from hashlib import sha256
from types import SimpleNamespace

import pytest

from hegel_ad.bicycle2d import Environment, State, allocate, homotopy
from hegel_ad.contracts import (
    CertifiedActionSet, CommandReceipt, CrossBackendAction, DependencyEdge,
    EvalTruthRecord, EvidenceNode, ObservationPacket, PredictionCommitment,
    validate_observation_packet,
)
from hegel_ad.detection import EpisodeAudit, conformal_threshold, fit_scale, route, window_statistic
from hegel_ad.hegel_symbolic import Revision
from hegel_ad.inheritance import (
    DependencyGraph, InheritanceGate, PredicateVector, admit, hoeffding_lcb,
    mixture_martingale_lcb, p_upper, predicates,
)
from hegel_ad.seeding import derive_seed, episode_seeds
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


def test_blocked_trial_cannot_earn_margin_or_capability_credit():
    blocked = EvalTruthRecord("blocked", False, False, math.inf, math.inf, 0., 0.,
                              None, None, valid_trial=False)
    with pytest.raises(ValueError, match="invalid or blocked trial cannot earn witness predicates"):
        predicates(blocked, legal_stop=True)


def test_seeds_pair_clones_and_separate_streams_splits_actors_and_channels():
    seen = set()
    for split in ("dev_continual", "validation"):
        for stream in range(32):
            for episode in range(40):
                pair = episode_seeds(split, stream, episode)
                assert pair == episode_seeds(split, stream, episode)
                assert len(pair) == 2
                for seed in pair:
                    assert type(seed) is int and 0 <= seed < 2**64 and seed not in seen
                    seen.add(seed)

    # Type and field boundaries must survive serialization of opaque IDs.
    keys = [("a", 1, 2), ("a", "1", 2), ("a", 1, "2"),
            ("a|b", "c", 2), ("a", "b|c", 2)]
    seeds = {derive_seed(*key, actor, channel) for key in keys
             for actor in ("ego", "neighbor") for channel in ("noise", "motion")}
    assert len(seeds) == 4 * len(keys)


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


def test_mixture_root_matches_direct_wealth_and_is_permutation_invariant():
    grid = (.02, .05, .10, .20, .35, .50, .65, .80, .92, .99)
    deltas = [-1., -.15, 0., .5, .75, 1.] * 20
    lcb = mixture_martingale_lcb(deltas, .025)
    assert lcb == mixture_martingale_lcb(reversed(deltas), .025)
    assert -1 < lcb < 1
    wealth = math.fsum(math.prod(1 - u + u * (d + 1) / (lcb + 1) for d in deltas)
                       for u in grid) / len(grid)
    assert wealth == pytest.approx(1 / .025, rel=1e-12)
    assert mixture_martingale_lcb([], .025) == -math.inf
    assert mixture_martingale_lcb([-1.] * 20, .025) == -1.
    for sample, alpha in (([1.1], .05), ([math.nan], .05), ([0.], 0.), ([0.], 1.)):
        with pytest.raises(ValueError):
            mixture_martingale_lcb(sample, alpha)


def test_mixture_strict_gain_boundary_rejects_rounded_false_admission(witness_panel):
    target = [0.05] * 159 + [0.7078137426875146]
    nominal = [0.] * 360
    assert mixture_martingale_lcb(nominal, .00625) >= -.02
    # At m=.505 the unrounded wealth is 159.99999999999912049..., below 160.
    assert mixture_martingale_lcb(target, .00625) < .01
    gate = InheritanceGate(witness_panel, max_attempts=4)
    gate.freeze("candidate", "support", 0)
    groups = {"nominal": {f"g{i}": d for i, d in enumerate(nominal)}}
    assert gate.commit(witness_panel, groups, {f"v{i}": d for i, d in enumerate(target)}) is False


def test_mixture_exact_reciprocal_at_nonbinary_attempt_cap(witness_panel):
    target = [1.] * 13 + [-.15933238991729556]
    alpha, inv_alpha = .05 / 29 / 2, Fraction(1160, 1)
    # W(.505) = 1159.99999999999997468... is below the prospective threshold.
    assert mixture_martingale_lcb(target, alpha, inv_alpha=inv_alpha) < .01
    groups = {"nominal": _deltas("g", 500, 0.)}
    samples = {f"v{i}": d for i, d in enumerate(target)}
    gate = InheritanceGate(witness_panel, graph=DependencyGraph(), max_attempts=29)
    cert = gate.freeze("candidate", "obs", 0).cert_id
    assert gate.commit(witness_panel, groups, samples) is False
    assert gate.graph.validation_log[cert].inv_alpha == inv_alpha

    # With one extra positive sample the candidate passes, until it is withdrawn.
    graph = DependencyGraph()
    gate = InheritanceGate(witness_panel, graph=graph, max_attempts=29)
    gate.freeze("candidate", "obs", 0)
    assert gate.commit(witness_panel, groups, {**samples, "extra": 1.})
    assert cert in graph.invalidate("extra")
    assert not DependencyGraph.replay(graph.log, ["extra"]).valid(cert)


def test_mixture_near_minus_one_preserves_nonzero_root():
    lcb = mixture_martingale_lcb([-.9999999999], .025)
    assert lcb > -1.
    assert lcb == pytest.approx(-.9999999999988393, rel=0., abs=math.ulp(lcb))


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
    assert g.live() == DependencyGraph.replay(tuple(g.log), g.revocation_log, validations={}).live()


def _snapshot_checksum(data):
    payload = {k: v for k, v in data.items() if k != "snapshot_sha256"}
    wire = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(wire.encode()).hexdigest()


def _assert_json_round_trip(graph):
    data = graph.to_serialized()
    assert data["snapshot_sha256"] == _snapshot_checksum(data)
    wire = json.dumps(data, allow_nan=False, sort_keys=True)
    restored = DependencyGraph.from_serialized(json.loads(wire))
    assert restored.log == graph.log
    assert restored.edges == graph.edges
    assert restored.validation_log == graph.validation_log
    assert restored.validation_ledgers == graph.validation_ledgers
    assert restored.revocation_log == graph.revocation_log
    assert restored.live() == graph.live()
    assert restored.to_serialized() == data
    return restored


def test_unknown_duplicate_and_reused_evidence_ids_replay_like_live_graph():
    graph = DependencyGraph()
    node = EvidenceNode("a", "obs", 1)

    def check():
        assert DependencyGraph.replay(graph.log, graph.revocation_log).live() == graph.live()
        _assert_json_round_trip(graph)

    assert graph.invalidate("a") == set()
    assert graph.revocation_log == ()
    graph.add(node)
    assert graph.valid("a")
    check()
    assert graph.invalidate("a") == {"a"}
    assert graph.invalidate("a") == set()
    assert graph.revocation_log == ("a",)
    assert not graph.valid("a")
    check()
    with pytest.raises(ValueError):
        graph.add(node)
    assert not graph.valid("a")
    check()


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
    assert gate.policy_qualification == "degraded_fallback"
    assert gate.outstanding_obligations == {"w": ("task_capability",)}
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


@pytest.fixture
def witness_panel():
    return {"w": predicates(EvalTruthRecord("x", False, False, .1, 1., 10., .1, None, None))}


def _deltas(prefix, n=80, gain=.5):
    return {f"{prefix}{i}": gain for i in range(n)}


def test_round_3_public_gate_reproducer():
    # 6.3 Astra Pro's original script. The first print must now raise.
    namespace = {}
    with pytest.raises(ValueError):
        exec('''
from hegel_ad.inheritance import DependencyGraph, InheritanceGate, PredicateVector

g = DependencyGraph()
w = {"w": PredicateVector(*([True] * 10))}
gate = InheritanceGate(w, graph=g)
gate.freeze("x", "a", 1)
sample = lambda prefix: {f"{prefix}{i}": .5 for i in range(80)}
assert gate.commit(w, {"nominal": sample("n")}, sample("t"))
gate.invalidate("w")
assert not g.valid("cert:a")
assert not DependencyGraph.replay(g.log, g.revocation_log).valid("cert:a")
print(DependencyGraph.replay(tuple(g.log), g.revocation_log,
                             validations={}).valid("cert:a"))  # True
print(gate.policy_qualification, gate.outstanding_obligations)  # qualified {}
''', namespace)
    g, gate = namespace["g"], namespace["gate"]
    assert not DependencyGraph.replay(g.log, g.revocation_log).valid("cert:a")
    with pytest.raises(ValueError):
        DependencyGraph.replay(tuple(g.log), g.revocation_log, validations={})
    assert gate.policy_qualification == "degraded_fallback"
    assert "w" in gate.missing_witnesses
    assert gate.outstanding_obligations == {}


@pytest.fixture
def validated_graph(witness_panel):
    graph = DependencyGraph()
    gate = InheritanceGate(witness_panel, graph=graph, max_attempts=2)
    for t, key in enumerate(("z", "a")):
        gate.freeze(key, key, t)
        accepted = gate.commit(witness_panel, {"nominal": _deltas(f"{key}g")},
                               _deltas(f"{key}v"), dependency_valid=t == 0)
        assert accepted == (t == 0)
    return graph


def test_validation_manifest_is_immutable_and_required_for_every_attempt(validated_graph):
    graph = validated_graph
    ledgers = graph.validation_log
    original = ledgers["cert:z"]
    for mapping in (original.group_deltas, original.group_deltas["nominal"],
                    original.target_deltas, original.baseline, original.witnesses):
        with pytest.raises(TypeError):
            mapping["extra"] = 0.
    for bad in ({}, {"cert:z": original}, {"cert:a": ledgers["cert:a"]},
                {**ledgers, "cert:extra": original}, {"z": original, **ledgers}):
        with pytest.raises(ValueError):
            DependencyGraph.replay(tuple(graph.log), validations=bad)
    stripped = tuple(node for node in graph.log if node.kind != "val")
    with pytest.raises(ValueError):
        DependencyGraph.replay(stripped, validations={})

    target = original.target_deltas
    for change in (
        dict(cert_id="cert:a"), dict(baseline={}), dict(witnesses={}),
        dict(group_deltas={"other": original.group_deltas["nominal"]}),
        dict(group_deltas={"nominal": target}, target_deltas=original.group_deltas["nominal"]),
        dict(target_deltas={k: d for k, d in target.items() if k != "zv0"}),
        dict(target_deltas={**target, "extra": .5}),
        dict(target_deltas={**target, "zv0": math.nan}),
        dict(target_deltas={**target, "zv0": .49}),
        dict(inv_alpha=Fraction(40), per_bound_alpha=.025),
        dict(bound="hoeffding"), dict(dependency_valid=False),
    ):
        with pytest.raises(ValueError):
            modified = replace(original, **change)
            DependencyGraph.replay(tuple(graph.log), validations={**ledgers, "cert:z": modified})

    for log in (tuple(n for n in graph.log if n.node_id != "zv0"),
                tuple(n for n in graph.log if n.node_id != "w"),
                (*graph.log, EvidenceNode("extra", "val", 0))):
        with pytest.raises(ValueError):
            DependencyGraph.replay(log, validations=ledgers)


def test_json_keeps_accepted_and_rejected_attempts_and_withdrawals(validated_graph):
    graph = validated_graph
    assert graph.valid("cert:z") and not graph.valid("cert:a")
    assert graph.invalidate("av0") == {"av0"}
    assert graph.invalidate("zg0") == {"zg0"}
    restored = _assert_json_round_trip(graph)
    reciprocal = restored.validation_log["cert:z"].inv_alpha
    assert isinstance(reciprocal, Fraction) and reciprocal == 80
    assert not restored.validation_log["cert:a"].dependency_valid
    assert restored.invalidate("w") == {"w", "cert:z"}
    assert graph.valid("cert:z")
    data = json.loads(json.dumps(graph.to_serialized()))
    del data["validations"]["cert:a"]
    # Even a consistent snapshot checksum cannot replace ledger validation.
    data["snapshot_sha256"] = _snapshot_checksum(data)
    with pytest.raises(ValueError):
        DependencyGraph.from_serialized(data)
    for change in (dict(inv_alpha=[80, 0]), dict(inv_alpha=[40, 1], per_bound_alpha=.025),
                   dict(witness_sources={}), dict(bound="hoeffding")):
        data = graph.to_serialized()
        data["validations"]["cert:z"].update(change)
        data["snapshot_sha256"] = _snapshot_checksum(data)
        with pytest.raises(ValueError):
            DependencyGraph.from_serialized(data)


def test_snapshot_checksum_binds_parent_edges_ledgers_and_ordered_withdrawals(witness_panel):
    graph = DependencyGraph()
    gate = InheritanceGate(witness_panel, graph=graph)
    for t, key in enumerate(("a", "b")):
        gate.freeze(key, key, t, dependencies=("cert:a",) if t else ())
        assert gate.commit(witness_panel, {"nominal": _deltas(f"{key}g")}, _deltas(f"{key}v"))
    assert "cert:b" in graph.invalidate("a")
    assert graph.invalidate("bv0") == {"bv0"}
    assert not _assert_json_round_trip(graph).valid("cert:b")

    data = graph.to_serialized()
    law = next(row for row in data["log"] if row["node_id"] == "law:b")
    law["provenance_ids"].remove("cert:a")
    assert law["provenance_ids"] == ["b"]  # Still a well-formed DAG.
    with pytest.raises(ValueError, match="snapshot_sha256"):
        DependencyGraph.from_serialized(data)

    data = graph.to_serialized()
    data["validations"]["cert:a"]["target_deltas"]["av0"] = .49
    with pytest.raises(ValueError, match="snapshot_sha256"):
        DependencyGraph.from_serialized(data)
    for withdrawals in (["bv0"], ["bv0", "a"]):
        data = graph.to_serialized()
        data["revocation_log"] = withdrawals
        with pytest.raises(ValueError, match="snapshot_sha256"):
            DependencyGraph.from_serialized(data)


def test_snapshot_checksum_is_mandatory_even_for_empty_graph():
    data = DependencyGraph().to_serialized()
    del data["snapshot_sha256"]
    with pytest.raises(ValueError, match="snapshot_sha256"):
        DependencyGraph.from_serialized(data)
    for checksum in (None, 42, "0" * 64):
        with pytest.raises(ValueError, match="snapshot_sha256"):
            DependencyGraph.from_serialized(dict(data, snapshot_sha256=checksum))


def test_missing_witnesses_follow_direct_graph_withdrawal_even_before_commit(witness_panel):
    graph = DependencyGraph()
    gate = InheritanceGate(dict.fromkeys(("w", "a"), witness_panel["w"]), graph=graph)
    with pytest.raises(ValueError):
        DependencyGraph.replay(tuple(graph.log))
    graph.invalidate("w")
    graph.invalidate("a")
    assert gate.missing_witnesses == ("a", "w")
    gate.install_replacement_witness("a", witness_panel["w"], 1)
    assert gate.missing_witnesses == ("w",)
    assert gate.policy_qualification == "degraded_fallback"


def test_existing_witness_root_is_distinct_from_spent_validation_samples(witness_panel):
    graph = DependencyGraph()
    graph.add(EvidenceNode("w", "val", 0))
    gate = InheritanceGate(witness_panel, graph=graph)
    _assert_json_round_trip(graph)
    bare = (EvidenceNode("obs", "obs", 1), EvidenceNode("cert", "cert", 1, ("obs",)))
    with pytest.raises(ValueError, match="unbound active"):
        DependencyGraph.replay((*graph.log, *bare), validations={})
    gate.freeze("candidate", "obs", 1)
    assert gate.commit(witness_panel, {"nominal": _deltas("g")}, _deltas("v"))
    for sample in ("g0", "v0"):
        with pytest.raises(ValueError, match="witness provenance"):
            InheritanceGate({sample: witness_panel["w"]}, graph=graph)
    _assert_json_round_trip(graph)


def test_preloaded_observation_cannot_become_a_witness(witness_panel):
    graph = DependencyGraph()
    graph.add(EvidenceNode("w", "obs", 0))
    with pytest.raises(ValueError, match="witness provenance"):
        InheritanceGate(witness_panel, graph=graph)
    assert graph.log == (EvidenceNode("w", "obs", 0),)


@pytest.mark.parametrize("kind", ["obs", "val"])
def test_replay_requires_dedicated_witness_roots(validated_graph, kind):
    graph = validated_graph
    log = tuple(EvidenceNode("w", kind, 0) if n.node_id == "w" else n for n in graph.log)
    with pytest.raises(ValueError, match="witness provenance"):
        DependencyGraph.replay(log, validations=graph.validation_log)


def test_rebuild_cannot_use_baseline_or_replacement_witness_as_raw_support(witness_panel):
    graph = DependencyGraph()
    gate = InheritanceGate(witness_panel, graph=graph)
    graph.add(EvidenceNode("obs", "obs", 0))
    gate.invalidate("w")
    source = gate.install_replacement_witness("w", witness_panel["w"], 1)
    before = graph.log
    for alias in ("w", source):
        with pytest.raises(ValueError, match="disjoint"):
            gate.freeze("candidate", "support", 2, raw_obs_ids=("obs", alias))
    assert graph.log == before and gate.provisional is None
    gate.freeze("candidate", "support", 2, raw_obs_ids=("obs",))
    assert graph["law:support"].provenance_ids == ("obs",)


@pytest.mark.parametrize("use_graph", [False, True])
def test_replacement_reserves_pending_and_committed_observation_ids(use_graph):
    panel = {"w": PredicateVector(*([True] * 10))}
    gate = InheritanceGate(panel, graph=DependencyGraph() if use_graph else None,
                           allow_rebuild=True)
    gate.invalidate("w")
    revision = Revision("recalibrate", ("h8",), None, (), raw_obs_ids=("witness:w:1",))
    gate.freeze(revision, "support", 1)
    source = gate.install_replacement_witness("w", panel["w"], 1)
    assert source == "witness:w:2"
    assert gate.commit(panel, {"nominal": _deltas("g")}, _deltas("v"))
    assert gate.policy_qualification == "qualified"
    assert gate.validation_ledgers["cert:support"].witness_sources == {"w": source}
    assert source not in gate.committed.payload.raw_obs_ids

    # Withdrawal clears flat history. The spent observation still has its original role.
    gate.invalidate(source)
    assert gate.install_replacement_witness("w", panel["w"], 2) == "witness:w:3"


def test_two_gates_reserve_observations_and_witnesses_across_the_shared_graph():
    panel = {"w": PredicateVector(*([True] * 10))}
    graph = DependencyGraph()
    a, b = [InheritanceGate(panel, graph=graph, allow_rebuild=True) for _ in range(2)]
    a.invalidate("w")
    revision = Revision("recalibrate", ("h8",), None, (), raw_obs_ids=("witness:w:1",))
    b.freeze(revision, "support", 1)
    x = a.install_replacement_witness("w", panel["w"], 1)
    y = b.install_replacement_witness("w", panel["w"], 1)
    assert (x, y) == ("witness:w:2", "witness:w:3")
    assert b.commit(panel, {"nominal": _deltas("g")}, _deltas("v"))
    assert b.policy_qualification == "qualified"
    assert b.validation_ledgers["cert:support"].witness_sources == {"w": y}
    assert {x, y}.isdisjoint(b.committed.payload.raw_obs_ids)

    with pytest.raises(ValueError, match="disjoint"):
        b.freeze(replace(revision, raw_obs_ids=(x,)), "alias", 2)
    assert a.invalidate(x) == {x} and graph.valid("cert:support")
    assert "cert:support" in b.invalidate(y)


@pytest.mark.parametrize("scope", ["flat", "graph", "shared"])
def test_retired_replacement_cannot_become_raw_at_freeze_or_commit(scope, witness_panel):
    graph = None if scope == "flat" else DependencyGraph()
    owner = InheritanceGate(witness_panel, graph=graph, allow_rebuild=True)
    gate = InheritanceGate(witness_panel, graph=graph) if scope == "shared" else owner
    owner.invalidate("w")
    retired = owner.install_replacement_witness("w", witness_panel["w"], 1)
    owner.invalidate(retired)
    assert gate.install_replacement_witness("w", witness_panel["w"], 2) != retired

    revision = Revision("recalibrate", ("h8",), None, (), raw_obs_ids=(retired,))
    with pytest.raises(ValueError, match="disjoint"):
        gate.freeze(revision, "support", 2)
    assert gate.provisional is None
    candidate = SimpleNamespace(raw_obs_ids=("raw",))
    gate.freeze(candidate, "support", 2)
    candidate.raw_obs_ids = (retired,)
    with pytest.raises(ValueError, match="disjoint"):
        gate.commit(witness_panel, {"nominal": _deltas("g")}, _deltas("v"))
    assert gate.provisional is gate.committed is None
    assert not gate.validation_ledgers


@pytest.mark.parametrize("use_graph", [False, True])
def test_discarded_raw_observation_stays_reserved_for_replacements(use_graph, witness_panel):
    graph = DependencyGraph() if use_graph else None
    gate = InheritanceGate(witness_panel, graph=graph, allow_rebuild=True)
    owner = InheritanceGate(witness_panel, graph=graph) if use_graph else gate
    gate.freeze(SimpleNamespace(raw_obs_ids=("witness:w:1",)), "support", 1)
    gate.discard_provisional()
    owner.invalidate("w")
    assert owner.install_replacement_witness("w", witness_panel["w"], 2) == "witness:w:2"


def test_payload_only_observations_cannot_become_baselines_even_after_replay(witness_panel):
    graph = DependencyGraph()
    gate = InheritanceGate(witness_panel, graph=graph)
    candidate = SimpleNamespace(raw_obs_ids=("frozen",))
    gate.freeze(candidate, "support", 1)
    candidate.raw_obs_ids = ("submitted",)
    assert gate.commit(witness_panel, {"nominal": _deltas("g")}, _deltas("v"))
    graph.invalidate("support")
    replay = DependencyGraph.replay(tuple(graph.log), graph.revocation_log,
                                    validations=graph.validation_log)
    for g in (graph, replay, _assert_json_round_trip(graph)):
        # Check both a fresh root and promotion of an unspent validation root.
        g.add(EvidenceNode("submitted", "val", 1))
        for key in ("frozen", "submitted"):
            with pytest.raises(ValueError, match="disjoint"):
                InheritanceGate({key: witness_panel["w"]}, graph=g)


@pytest.mark.parametrize("use_graph", [False, True])
@pytest.mark.parametrize("alias", ["w", "witness:w:1"])
def test_commit_rechecks_baseline_and_replacement_observation_aliases(use_graph, alias, witness_panel):
    gate = InheritanceGate(witness_panel, graph=DependencyGraph() if use_graph else None,
                           allow_rebuild=True)
    gate.invalidate("w")
    # The gate accepts generic payloads, so the IDs may have changed since freeze.
    candidate = SimpleNamespace(raw_obs_ids=("raw",))
    gate.freeze(candidate, "support", 1)
    assert gate.install_replacement_witness("w", witness_panel["w"], 1) == "witness:w:1"
    candidate.raw_obs_ids = ("raw", alias)
    with pytest.raises(ValueError, match="disjoint"):
        gate.commit(witness_panel, {"nominal": _deltas("g")}, _deltas("v"))
    assert gate.committed is None and gate.provisional is None
    assert not gate.validation_ledgers


def test_rejected_incomplete_panel_keeps_the_original_test_and_spends_samples(witness_panel):
    gate = InheritanceGate(witness_panel, graph=DependencyGraph())
    groups, target = {"nominal": _deltas("g")}, _deltas("v")
    gate.freeze("missing", "a", 1)
    assert not gate.commit({}, groups, target)
    gate.freeze("retry", "b", 2)
    assert not gate.commit(witness_panel, groups, target)
    restored = _assert_json_round_trip(gate.graph)
    assert not restored.valid("cert:a")
    original = restored.validation_log["cert:a"]
    assert original.witness_ids == {"w"} and original.witnesses == {}
    assert original.val_ids == groups["nominal"].keys() | target.keys()


@pytest.mark.parametrize("use_graph", [False, True])
def test_replacement_cannot_backdate_a_frozen_proposal(use_graph, witness_panel):
    gate = InheritanceGate(witness_panel, graph=DependencyGraph() if use_graph else None,
                           allow_rebuild=True)
    gate.invalidate("w")
    gate.freeze("candidate", "obs", 1)
    gate.install_replacement_witness("w", witness_panel["w"], 2)
    with pytest.raises(ValueError, match="future witness"):
        gate.commit(witness_panel, {"nominal": _deltas("g")}, _deltas("v"))
    assert gate.committed is None and gate.provisional is None


def test_gate_fixes_bound_and_attempt_budget_at_construction():
    for options in ({"bound": "best"}, {"max_attempts": True}, {"max_attempts": 0},
                    {"max_attempts": -1}, {"max_attempts": 1.5}):
        with pytest.raises(ValueError):
            InheritanceGate(**options)
    gate = InheritanceGate()
    assert gate.bound == "mixture_martingale" and gate.max_attempts is None
    assert gate.policy_qualification == "qualified" and not gate.outstanding_obligations
    with pytest.raises(AttributeError):
        gate.bound = "hoeffding"
    with pytest.raises(AttributeError):
        gate.max_attempts = 1


@pytest.mark.parametrize("cap", [None, 2])
def test_alpha_spending_counts_rejections_and_splits_across_groups(witness_panel, cap):
    gate = InheritanceGate(witness_panel, groups=("nominal", "return"), max_attempts=cap)
    for attempt in range(1, 4):
        proposal = gate.freeze(attempt, f"obs{attempt}", attempt)
        group = {g: _deltas(f"{attempt}-{g}") for g in ("nominal", "return")}
        accepted = gate.commit(witness_panel, group, _deltas(f"{attempt}-v"),
                               dependency_valid=attempt > 1)
        assert gate.commit_attempts == attempt and gate.provisional is None
        assert accepted == (attempt > 1 and (cap is None or attempt <= cap))
        if accepted:
            ledger = gate.validation_ledgers[proposal.cert_id]
            assert ledger.bound == gate.bound
            assert ledger.per_bound_alpha == pytest.approx(.05 / (cap or 2**attempt) / 3)
            assert ledger.inv_alpha == 20 * (cap or 2**attempt) * 3


def test_hoeffding_target_withdrawal_revokes_certificate_and_descendants(witness_panel):
    gate = InheritanceGate(witness_panel, graph=DependencyGraph(), bound="hoeffding",
                           max_attempts=1)
    proposal = gate.freeze("candidate", "obs", 5)
    group, target = _deltas("g", 32), _deltas("v", 32, .491)
    assert hoeffding_lcb(target.values(), .025) == pytest.approx(.01083860434)
    assert gate.commit(witness_panel, {"nominal": group}, target)
    ledger = gate.validation_ledgers[proposal.cert_id]
    assert ledger.bound == "hoeffding" and ledger.per_bound_alpha == .025
    for key in group.keys() | target.keys():
        node = gate.graph[key]
        assert node.kind == "val" and node.status == "active" and not node.provenance_ids
        assert node.valid_from_t <= gate.graph[proposal.cert_id].valid_from_t
    with pytest.raises(ValueError):
        gate.graph.add(EvidenceNode("derived", "val", 6, ("obs",)))
    child = gate.freeze("child", "next", 6, dependencies=(proposal.cert_id,))
    del target["v0"]
    assert "v0" in ledger.target_deltas
    assert hoeffding_lcb(target.values(), .025) == pytest.approx(.00315553416)
    removed = gate.invalidate("v0")
    assert {"v0", proposal.cert_id, child.cert_id} <= removed
    assert gate.committed is None and gate.provisional is None
    assert gate.graph.valid("next") and gate.invalidate("v0") == set()


@pytest.mark.parametrize("bound,n,gain,prior,after", [
    ("hoeffding", 32, .491, .010838604340, .003155534165),
    ("mixture_martingale", 13, .5, .015000840150, -.016923793485),
])
def test_validation_withdrawal_agrees_across_gate_graph_and_replay(
        witness_panel, bound, n, gain, prior, after):
    gate = InheritanceGate(witness_panel, graph=DependencyGraph(), bound=bound, max_attempts=1)
    cert = gate.freeze("candidate", "obs", 0).cert_id
    target = _deltas("v", n, gain)
    lcb = hoeffding_lcb if bound == "hoeffding" else mixture_martingale_lcb
    assert lcb(target.values(), .025) == pytest.approx(prior, abs=5e-13)
    assert gate.commit(witness_panel, {"nominal": _deltas("g", 32)}, target)
    child = gate.freeze("child", "next", 1, dependencies=(cert,))
    graph = gate.graph
    assert {DependencyEdge(k, cert) for k in ("g0", "v0", "w")} <= set(graph.edges)
    assert graph.validation_log[cert].witness_ids == {"w"}
    del target["v0"]
    assert lcb(target.values(), .025) == pytest.approx(after, abs=5e-13)

    direct = deepcopy(gate)
    removed = {"v0", cert, "law:next", "memo:next", child.cert_id}
    assert gate.invalidate("v0") == direct.graph.invalidate("v0") == removed
    replayed = DependencyGraph.replay(graph.log, {"v0"}, validations=graph.validation_log)
    assert graph.live() == direct.graph.live() == replayed.live()
    assert DependencyGraph.replay(deepcopy(graph.log), {"v0"}).live() == replayed.live()
    for converted in (list(graph.log), tuple(graph.log), iter(graph.log)):
        with pytest.raises(ValueError, match="pass validations=graph.validation_log"):
            DependencyGraph.replay(converted, {"v0"})
    converted = DependencyGraph.replay(list(graph.log), ["v0"], validations=graph.validation_log)
    assert converted.live() == graph.live()
    assert replayed.valid("next") and not replayed.valid(cert)
    for policy in (gate, direct):
        assert policy.committed is policy.provisional is None
        assert policy.validation_ledgers[cert].target_deltas == target
        # The revoked certificate's audit view must keep tracking withdrawals.
        assert policy.graph.invalidate("v1") == {"v1"}
        assert policy.invalidate("g0") == {"g0"}
        assert {"v0", "v1", "g0"}.isdisjoint(policy.validation_ledgers[cert].val_ids)


@pytest.mark.parametrize("bound,n", [("mixture_martingale", 15), ("hoeffding", 34)])
def test_replay_preserves_permanent_revocation_in_withdrawal_order(witness_panel, bound, n):
    graph = DependencyGraph()
    gate = InheritanceGate(witness_panel, graph=graph, bound=bound, max_attempts=1)
    cert = gate.freeze("candidate", "obs", 0).cert_id
    target = {**_deltas("v", n), "negative": -.5}
    assert gate.commit(witness_panel, {"nominal": _deltas("g", 32)}, target)
    child = gate.freeze("child", "next", 1, dependencies=(cert,))
    revoked = {cert, "law:next", "memo:next", child.cert_id}
    assert graph.invalidate("v0") == revoked | {"v0"}
    assert graph.invalidate("negative") == {"negative"}
    assert graph.revocation_log == ("v0", "negative")
    assert revoked.isdisjoint(graph.live())

    replayed = DependencyGraph.replay(graph.log, ["v0", "negative"], validations=graph.validation_log)
    assert replayed.revocation_log == graph.revocation_log
    assert replayed.live() == graph.live()
    assert replayed.validation_ledgers == graph.validation_ledgers
    _assert_json_round_trip(graph)
    # Same final samples, but withdrawing the negative first never breaks the bound.
    reverse = DependencyGraph.replay(graph.log, reversed(graph.revocation_log))
    assert revoked <= reverse.live().keys()


def test_witness_withdrawal_revokes_dependents_and_prevents_readmission(witness_panel):
    gate = InheritanceGate(witness_panel, graph=DependencyGraph())
    assert gate.graph["w"] == EvidenceNode("w", "val", 0)
    for i in range(2):
        gate.freeze(i, f"obs{i}", i)
        assert gate.commit(witness_panel, {"nominal": _deltas(f"g{i}-")}, _deltas(f"v{i}-"))
    assert gate.invalidate("w") == {"w", "cert:obs0", "cert:obs1"}
    assert gate.committed is None and gate.baseline == witness_panel
    graph = gate.graph
    assert graph.live() == DependencyGraph.replay(graph.log, {"w"},
                                                  validations=graph.validation_log).live()
    gate.freeze("retry", "new", 2)
    assert not gate.commit(witness_panel, {"nominal": _deltas("new-g")}, _deltas("new-v"))
    assert gate.committed is None
    assert gate.missing_witnesses == ("w",)
    assert gate.policy_qualification == "degraded_fallback"
    with pytest.raises(ValueError):
        gate.install_replacement_witness("w", replace(witness_panel["w"], contact_free=False), 3)
    assert gate.missing_witnesses == ("w",)
    source = gate.install_replacement_witness("w", witness_panel["w"], 3)
    assert gate.invalidate("w") == set()
    assert gate.missing_witnesses == () and gate.policy_qualification == "qualified"
    assert gate.committed is None
    gate.freeze("fresh", "obs3", 4)
    assert gate.commit(witness_panel, {"nominal": _deltas("fresh-g")}, _deltas("fresh-v"))
    restored = _assert_json_round_trip(graph)
    assert restored.valid("cert:obs3")
    assert not any(restored.valid(k) for k in ("w", "cert:obs0", "cert:obs1", "cert:new"))
    assert restored.invalidate(source) == gate.invalidate(source) == {source, "cert:obs3"}
    assert gate.missing_witnesses == ("w",)


def test_rejected_validation_records_all_samples_without_granting_rights(witness_panel):
    gate = InheritanceGate(witness_panel, graph=DependencyGraph())
    cert = gate.freeze("candidate", "obs", 3).cert_id
    group, target = _deltas("g", 32), _deltas("v", 32, 0.)
    assert not gate.commit(witness_panel, {"nominal": group}, target)
    assert gate.provisional is gate.committed is None
    graph = gate.graph
    samples = group.keys() | target.keys()
    assert {node.node_id for node in graph.log if node.kind == "val"} == samples | {"w"}
    assert {DependencyEdge(k, cert) for k in samples} <= set(graph.validation_edges)
    assert graph.validation_log[cert].target_deltas == target
    replayed = DependencyGraph.replay(graph.log)
    assert not replayed.valid(cert)
    assert replayed.validation_log == graph.validation_log
    assert gate.invalidate("v0") == {"v0"}
    assert "v0" not in gate.validation_ledgers[cert].target_deltas


def test_malformed_validation_does_not_publish_orphan_samples(witness_panel):
    gate = InheritanceGate(witness_panel, graph=DependencyGraph())
    gate.freeze("candidate", "obs", 0)
    with pytest.raises(ValueError, match="paired utility difference"):
        gate.commit(witness_panel, {"nominal": {"g0": 1.1}}, {"v0": 0.})
    assert not gate.graph.valid("g0") and not gate.graph.valid("v0")
    assert not gate.validation_ledgers and gate.commit_attempts == 1


def test_mixture_rechecks_cumulative_group_withdrawals_from_frozen_data(witness_panel):
    gate = InheritanceGate(witness_panel, graph=DependencyGraph(), max_attempts=1)
    proposal = gate.freeze("candidate", "obs", 0)
    group, target = _deltas("g", 257, 0.), _deltas("v")
    assert gate.commit(witness_panel, {"nominal": group}, target)
    group.clear()
    target.clear()
    witness_panel.clear()
    # With per-bound alpha .025, 256 zero deltas suffice and 255 do not.
    assert gate.invalidate("g0") == {"g0"}
    assert gate.committed.cert_id == proposal.cert_id
    assert gate.policy_qualification == "qualified"
    assert len(gate.validation_ledgers[proposal.cert_id].group_deltas["nominal"]) == 256
    replayed = DependencyGraph.replay(gate.graph.log, {"g0"}, validations=gate.graph.validation_log)
    assert replayed.live() == gate.graph.live()
    assert replayed.validation_ledgers == gate.validation_ledgers
    assert replayed.invalidate("g1") == {"g1", proposal.cert_id}
    assert proposal.cert_id in gate.invalidate("g1")
    assert gate.committed is None and gate.commit_attempts == 1


def test_rollback_to_ancestor_retains_new_margin_obligation(witness_panel):
    gate = InheritanceGate(witness_panel, graph=DependencyGraph())
    ancestor = gate.freeze("A", "obs_A", 0)
    assert gate.commit(witness_panel, {"nominal": _deltas("ga")}, _deltas("va"))
    gate.freeze("B", "obs_B", 1, dependencies=(ancestor.cert_id,))
    witness_panel["w"] = replace(witness_panel["w"], clearance_tier_1=True)
    assert gate.commit(witness_panel, {"nominal": _deltas("gb")}, _deltas("vb"))
    assert gate.policy_qualification == "qualified"
    # Recheck A against its own original panel before restoring it under B's high-water mark.
    assert gate.invalidate("ga0") == {"ga0"}
    gate.invalidate("obs_B")
    assert gate.committed.payload == "A" and gate.baseline["w"].clearance_tier_1
    assert gate.policy_qualification == "degraded_fallback"
    assert gate.outstanding_obligations == {"w": ("clearance_tier_1",)}
    gate.freeze("C", "obs_C", 2, dependencies=(ancestor.cert_id,))
    assert gate.commit(witness_panel, {"nominal": _deltas("gc")}, _deltas("vc"))
    assert gate.policy_qualification == "qualified" and not gate.outstanding_obligations
