"""Executable prefix, decision-support and regret contracts."""

from dataclasses import replace
from math import inf

import pytest

from hegel_drive_2d.adapters.execution import Action, Expansion
from hegel_drive_2d.adapters.scene import Scene
from hegel_drive_2d.adapters.simulator import ArenaAdapter, WoTECache
from hegel_drive_2d.arena.behaviors import mandatory_cells
from hegel_drive_2d.arena.rollout import rollout, step
from hegel_drive_2d.arena.tabs import takeover
from hegel_drive_2d.arena.world import Actor, Snapshot, generate, public_scene
from hegel_drive_2d.bridges import DrivingBridgeVerifier, PairedEffect, WorldHypothesis
from hegel_drive_2d.counterexample_store import CounterexampleStore
from hegel_drive_2d.predicate_dsl import (
    ConflictGraphDiscoverer, DecisionInterface, DecisionWorld, DrivingPredicate,
    PrefixInvarianceVerifier, Probe, rho_drive, route_navigation,
)
from hegel_drive_2d.runtime_policy import (
    ActionSafetyShield, OracleSafetyShield, RuntimePolicy,
)


COAST = Action("coast", 0., score=3.)
BRAKE = Action("brake", -2.)
CANDIDATES = (COAST, BRAKE)
ROAD = Scene(10., inf, inf)
KEY = "decel0@1"


def test_local_support_union_excludes_real_collision_inside_convex_hull(make_policy):
    policy = make_policy()
    ego = Actor("ego", 0., 0., 10., width=1.5)
    for z in (-2., 2., 0.):
        obstruction = Actor("obstacle", 10., z, 0., width=1.5)
        contact = ego.closing(obstruction, horizon=1.)
        decision = policy({"z": z}, CANDIDATES, ROAD)
        assert contact == (z == 0.)
        assert decision.guards[KEY] == ("OUT" if contact else "ACTIVE")
        assert decision.action == (COAST if contact else BRAKE)


def test_hysteresis_gray_and_missing_support_never_add_phantom_braking(make_policy):
    policy = make_policy()
    baseline = make_policy(regime="A0")
    for t, (z, state) in enumerate(((2.4, "GRAY"), (2., "ACTIVE"), (2.4, "ACTIVE"),
                                    (2.48, "GRAY"), (2.4, "GRAY"), (None, "OUT"))):
        scene = replace(ROAD, time=float(t))
        values = {} if z is None else {"z": z}
        decision = policy(values, CANDIDATES, scene)
        assert decision.guards[KEY] == state
        if state != "ACTIVE":
            assert decision.action == baseline(values, CANDIDATES, scene).action
            assert decision.regime == "A0" and decision.action.acceleration == 0.


def test_intersection_conflict_record_and_independent_minimum_risk_fallback(make_policy):
    both = make_policy(allowed=("coast", "brake"), extra=(("brake",),))
    assert both({"z": -2.}, CANDIDATES, ROAD).action == BRAKE
    conflict = make_policy(extra=(("coast",),))
    stopped = replace(ROAD, front_gap=9.)
    decision = conflict({"z": 2.}, CANDIDATES, stopped)
    baseline = make_policy(regime="A3")({"z": 2.}, CANDIDATES, stopped)
    assert decision.authorized and decision.reason == "CONFLICT"
    assert decision.conflicts == (KEY, "decel1@1")
    assert decision.action == baseline.action
    assert decision.action.acceleration == -4.  # 8 m travel leaves one metre.


def test_a0_a1_a2_a3_share_shield_and_only_a2_can_expand(make_policy):
    specs = (Expansion("swerve", .5, -2., .9), Expansion("ease", 2., -2., .5))
    policy = make_policy(regime="A2", expansions=specs, allowed=("swerve", "ease"))
    result = policy({"z": -2.}, CANDIDATES, ROAD)
    assert result.reason == "EXPAND" and result.authorized
    assert result.action == Action("ease", -1., .5, 2., 3.)
    assert not policy.shield.limits.feasible(ROAD.speed, specs[0].apply(COAST, ROAD.speed))
    rerank = make_policy(allowed=("coast", "brake"), scores={"brake": "5*z.moving"})
    assert rerank({"z": 2.}, CANDIDATES, ROAD).action == BRAKE
    blocked = replace(ROAD, front_gap=8.)
    for regime in ("A0", "A1", "A2", "A3"):
        arm = make_policy(regime=regime, expansions=specs)
        decision = arm({"z": -2.}, CANDIDATES, blocked)
        assert decision.authorized and decision.regime == "A3"
        assert decision.action.acceleration == -6.
    with pytest.raises(ValueError):
        Expansion("outside", time_scale=2.1).apply(COAST, ROAD.speed)


def test_shared_shield_checks_interior_contact_and_refuses_oracle():
    # Gap(t)=1.2-4t+4t² is positive at both endpoints, too small at t=.5.
    shield = ActionSafetyShield()
    scene = replace(ROAD, front_gap=1.2, front_speed=6.)
    assert not shield.allows(Action("hard", -8.), scene)
    assert not OracleSafetyShield.allows(
        COAST, lambda a: [scene.front_gap - 4*t - .5*a.acceleration*t**2 for t in (0., .5, 1.)],
    )
    with pytest.raises(ValueError):
        RuntimePolicy(shield=OracleSafetyShield())


def test_live_prospective_risk_and_pending_certificate_force_abstention(make_policy):
    policy = make_policy()
    assert policy({"z": 2.}, CANDIDATES, ROAD).action == BRAKE
    # The braking models now disagree on stopping distance by more than one metre.
    high = replace(ROAD, speed=35.)
    assert policy({"z": 2.}, CANDIDATES, high).guards[KEY] == "ABSTAIN"
    policy.graph.recertification.propagate_update("lidar@1", .1, .1, "v2", max_checks=0)
    decision = policy({"z": 2.}, CANDIDATES, ROAD)
    assert decision.guards[KEY] == "ABSTAIN" and decision.action == COAST


def test_shared_arena_and_wote_cache_path():
    state = Snapshot((Actor("ego", 0., 0., 10.),))
    scene = public_scene(state)
    profiles = [(8. + i/100, 0., 1., -(i-150)**2) for i in range(256)]
    cache = WoTECache.from_profiles(scene, profiles)
    arena = ArenaAdapter(cache.candidates)
    decision = cache.decide(RuntimePolicy(), {}, scene)
    assert decision.action.acceleration == -.5 and decision.action.name == "150"
    assert decision == arena.decide(RuntimePolicy(), {}, state)
    with pytest.raises(ValueError):
        WoTECache.from_profiles(scene, profiles[:255])


def test_closed_loop_policy_fork_preserves_guard_memory_and_rechecks_contracts(make_policy):
    state = Snapshot((Actor("ego", 0., 0., 10.),))
    arena = ArenaAdapter(CANDIDATES)
    policy = make_policy()
    assert arena.decide(policy, {"z": 2.}, state).action == BRAKE
    controller = arena.controller(policy, lambda scene: {"z": 2.4 - .01 * scene.time})
    assert arena.decide(policy, {"z": 0.}, state).action == COAST
    run = rollout(state, .5, controller, track="Candidate")
    assert run.progress == pytest.approx(10*.5 - .5*2*.5**2)
    assert run.final.actor("ego").vx == pytest.approx(9.)
    fork = run.states[2]
    assert fork.policy_memory.active == {KEY}
    cold = arena.controller(make_policy(), controller.estimate)
    assert rollout(fork, .3, cold).states == run.states[2:]
    assert rollout(replace(fork, policy_memory=None), .3, cold).final.actor("ego").vx > 9.
    # Even with the right version string, alternate code may not reuse a release.
    changed = DrivingPredicate("moving", "public.speed > 1", sensor="lidar@1")
    rule = replace(policy.rules[0], predicate=changed, policy=changed.compile_policy({"brake": "1"}))
    alternate = RuntimePolicy((rule,), graph=policy.graph)
    assert arena.decide(alternate, {"z": 2.}, state).guards[KEY] == "ABSTAIN"


def test_observed_crossing_release_and_late_actuation_quarantine(lane_sensor, make_policy):
    root = generate("occluded_crossing", mode="B0-Intent")
    fork = step(root, 0.)
    ego, crossing = fork.actor("ego"), fork.actor("cross")
    decoder, read = lane_sensor
    verifier = DrivingBridgeVerifier()
    world = WorldHypothesis(root.world_id, "crossing", "odometry", 0., ego.vx)
    obs = verifier.verify_obs(decoder, [world], fit=[read(0., 0.)], held=[read(fork.time, ego.x)],
                              cutoff=fork.time, required_charts={world.chart})
    distance = crossing.x - ego.x - (ego.length + crossing.length) / 2
    decel = 4.
    deadline = (distance - ego.vx**2 / (2 * decel)) / ego.vx
    execution = verifier.verify_exec([(0., deadline)], 0.)
    effects = []
    for cell in mandatory_cells(root):
        pair = takeover(step(cell.apply(root), 0.), 6., 0., -decel)
        effects.append(PairedEffect.from_rollouts(cell.cell_id, *pair))
    # In this declared mixture the two passive anchors have at least 10% total mass.
    anchor = min(p.gain for p in effects[:2])
    bridge = verifier.verify_all(obs, effects, execution, mandatory_roots={root.world_id},
                                 lcb_pop=.1 * anchor, dual_anchor_pass=anchor > 0)
    policy = make_policy(sensor="odometry@1", decoder="lane@1", bridge=bridge)
    policy.graph.hybrid.register_contract(decoder)
    actions = ArenaAdapter((COAST, Action("brake", -decel)))
    controller = actions.controller(policy, lambda s: {"z": s.lateral_clearance - 1.})
    reference, candidate = takeover(fork, 6., 0., controller)
    assert reference.contacts and candidate.status == "CLEAR"
    assert candidate.progress == pytest.approx(ego.vx**2 / (2 * decel))

    late = deadline + .2
    assert not verifier.verify_exec(execution.windows, late).passed
    store = CounterexampleStore(policy.graph)
    store.record(read(fork.time + late, ego.x + late * ego.vx), event_id=root.world_id,
                 split_group="held", parent_drive_id="cross1", state_origin=world.state_origin,
                 failed_bridge="exec", proposed_action="brake", observed_outcome="missed deadline",
                 assumption_id="braking0@1")
    assert store.witnesses[0].affected_certificate_ids == (KEY,)
    assert actions.decide(policy, {"z": 2.}, fork).action == COAST


def test_typed_temporal_dsl_compiles_to_executable_frozen_contracts():
    expression = "(previous.front_gap - public.front_gap) / (public.time - previous.time)"
    predicate = DrivingPredicate("closing", expression, 2, "radar@1", ("trial-2",))
    now = Scene(12., 13., time=.5)
    before = Scene(12., 16., time=0.)
    assert predicate.dependencies() == {"previous.front_gap", "previous.time",
                                        "public.front_gap", "public.time"}
    assert predicate.evaluate(now) is None
    assert predicate.evaluate(now, [before]) == 6.
    decoder = predicate.compile_scalar_contract()
    policy = predicate.compile_policy({"brake": "z.closing / public.front_gap"})
    assert policy.support_envelope["evidence_refs"] == ("trial-2",)
    assert policy.support_envelope["decoder_digest"] == decoder.digest()
    scores = policy.action_scores(now.public_view(), {"closing": 6.}, {"closing": 0.})
    assert scores["brake"] == 6/13
    with pytest.raises(ValueError):
        predicate.evaluate(before, [now])
    for source in ("public.terminal_time", "public.__class__", "future.speed", "public['speed']",
                   "public.speed and True", "True + 1", "2 ** 2", "open('x')", "0 if True else evil()"):
        with pytest.raises(ValueError):
            DrivingPredicate("unsafe", source)
    with pytest.raises(ValueError):
        predicate.compile_policy({"brake": "public.collision_time"})


def test_prefix_verifier_checks_entire_trace_and_float_bits(make_policy):
    def run(frames, t):
        policy = make_policy()
        return tuple(policy({"z": -2.}, CANDIDATES, Scene.from_raw(frame))
                     for frame in frames[:t+1])

    prefix = [{"speed": 10., "time": 0.}, {"speed": 9., "time": 1.}]
    original = [dict(prefix[0], anchor=7), prefix[1], {"speed": 0.}]
    changed = [*prefix, {"speed": 25.}]
    assert PrefixInvarianceVerifier.verify(run, original, changed, 1)

    def leaked(frames, t):
        return run(frames, t), (-0. if frames[t+1]["speed"] == 0 else +0.)

    with pytest.raises(AssertionError):
        PrefixInvarianceVerifier.verify(leaked, original, changed, 1)


INTERFACE = DecisionInterface(("approach",), CANDIDATES, ("drive",), ("clear",))


def _crossing(speed, gap, occupied, interface=INTERFACE, weight=1.):
    # Contact energy per unit mass versus lost one-second progress from braking.
    impact = speed if occupied else 0.
    residual = max(0., speed**2 - 2*6*gap) if occupied else 0.
    return DecisionWorld(interface, Scene(speed, gap, inf),
                         {"coast": impact**2/2, "brake": residual/2 + 3.}, weight=weight)


def test_actionable_minimax_regret_and_missing_navigation_routes():
    stop, go = _crossing(10., 12., True), _crossing(10., 12., False)
    assert rho_drive((stop, go)) == 3.
    assert route_navigation((stop, go), epsilon=3.) == ("INTENT_ROBUST", {"brake"})
    assert route_navigation((stop, go), prior=(.01, .99)) == ("PRIOR_DETERMINED", {"coast"})
    assert route_navigation((stop, go)) == ("AMBIGUOUS_CONDITIONAL", set())
    only_coast = replace(go, losses={"coast": 0.})
    assert rho_drive((stop, only_coast)) == 47.
    assert rho_drive((replace(stop, losses={"brake": 3.}), only_coast)) == inf


def test_conflict_graph_conditions_on_full_interface_and_checks_independent_gain():
    stop, go = _crossing(10., 12., True, weight=2.), _crossing(8., 30., False)
    other = [replace(go, interface=replace(INTERFACE, **field)) for field in (
        {"summary": ("turn",)}, {"candidates": CANDIDATES[::-1]},
        {"state": ("stop",)}, {"memory": ("uncertain",)},
    )]
    validation = (stop, _crossing(10., 30., False))
    graph = ConflictGraphDiscoverer((stop, go, *other), validation)
    assert graph.edges == {(0, 1): 2.}
    gap = DrivingPredicate("near", "public.front_gap < 15")
    speed = DrivingPredicate("fast", "public.speed > 9")
    assert graph.coverage([gap]) == graph.coverage([speed]) == 2.
    assert graph.coverage([gap, speed]) - graph.coverage([gap]) == 0.
    assert graph.information_gain(gap) == 3.
    assert graph.information_gain(speed) == 0.  # Same discovery coverage, no held gain.
    assert graph.cell_information_gain(speed) == 0.
    # Even when the purely descriptive predicate is cheaper, zero held regret gain disqualifies it.
    assert graph.discover([Probe(speed, .01, .01), Probe(gap, .5, .1)], budget=4.) == (gap,)
    assert graph.information_gain(gap) == 3.
