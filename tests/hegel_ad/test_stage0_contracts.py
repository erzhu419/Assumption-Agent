"""Small mathematical counterexamples and the causal message boundary."""

import math
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict, replace
from fractions import Fraction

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
