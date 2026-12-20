"""V3.1 and V3.2 bridge identification, horizon, measure and TABS regressions."""

from dataclasses import asdict, replace
from math import sqrt

import pytest

from hegel_drive_2d.adapters.execution import Action
from hegel_drive_2d.amortization import DrivingAmortizationTracker
from hegel_drive_2d.arena.rollout import VisibilityClock, classify_visibility, rollout, step
from hegel_drive_2d.arena.safevol import Chart, SafeVol, SafetyOutcome
from hegel_drive_2d.arena.tabs import (
    EvaluationDesign, Proposal, TerminalShot, public_prefix, reconstruct, takeover,
)
from hegel_drive_2d.arena.world import (
    Actor, PendingCommand, Snapshot, generate, public_scene, twins,
)
from hegel_drive_2d.bridges import (
    Burden, BurdenStatus, DrivingBridgeVerifier, ObservationState, PairedEffect, ReleaseDecision,
    WorldHypothesis, can_prune_interval,
)
from hegel_drive_2d.counterexample_store import CounterexampleStore
from hegel_drive_2d.predicate_dsl import PrefixInvarianceVerifier


def test_t35_opposite_effect_intentions_survive_the_same_visible_trajectory(lane_sensor):
    decoder, read = lane_sensor
    roots = twins("coupled_lead_rear", "Boundary", tau=.4)
    bank = tuple(WorldHypothesis(root.world_id + "/" + z.mode, z.mode, "prefix", 0.,
                                 root.actor("rear").vx, accel, .9)
                 for root, accel in zip(roots, (0., -5.)) for z in root.latent)
    prefixes = [rollout(r, .5, 0., track="Factual").states for r in roots]
    assert [public_scene(s) for s in prefixes[0]] == [public_scene(s) for s in prefixes[1]]
    obs = DrivingBridgeVerifier().verify_obs(
        decoder, bank, fit=[read(0., 0.)], held=[read(.5, 7.5)], cutoff=.5,
        required_charts={"B0-Intent", "B1"}, suffix=[read(1.9, 26.)],
    )
    assert obs.passed and obs.theta_pre == bank and obs.theta_retro == bank[1:]
    effects = [PairedEffect.from_rollouts(w.chart, *takeover(prefix[-1], 5., 0., -5.))
               for w, prefix in zip(obs.theta_pre, prefixes)]
    assert effects[0].gain < 0 < effects[1].gain
    assert all(p.resolved for p in effects)


def test_t36_held_is_independent_and_cannot_refit(lane_sensor):
    decoder, read = lane_sensor
    bank = tuple(WorldHypothesis(str(v), "lane", "odometry", 0., v) for v in (8., 10.))
    verify = DrivingBridgeVerifier().verify_obs

    def check(held):
        return verify(decoder, bank, fit=[read(0., 0.)], held=held, cutoff=1.,
                      required_charts={"lane"}, exhaustive=True)

    slow, fast = check([read(1., 8.)]), check([read(1., 10.)])
    assert slow.fitted == fast.fitted == bank
    assert slow.theta_pre == bank[:1] and fast.theta_pre == bank[1:]
    assert check([]).state == ObservationState.INSUFFICIENT_OBSERVATION
    assert check([read(1., 9.)]).state == ObservationState.STRUCTURAL_MODEL_MISMATCH
    with pytest.raises(ValueError):
        check([replace(read(0., 0.), receipt_id="alias")])
    with pytest.raises(ValueError):
        check([read(2., 16.)])


def test_t37_fixed_proposal_budget_denies_best_of_many_promotion(lane_sensor):
    decoder, read = lane_sensor
    bank = tuple(WorldHypothesis(str(i), "lane", "grid", 0., i / 100) for i in range(2048))
    verifier = DrivingBridgeVerifier(proposal_budget=64)

    def search(worlds):
        return verifier.verify_obs(decoder, worlds, fit=[read(0., 0.)], held=[read(1., 10.)],
                                   cutoff=1., required_charts={"lane"})

    small, large = search(bank[:64]), search(bank)
    assert large == small and len(large.fitted) == 64
    assert large.state == ObservationState.INFERENCE_BUDGET_EXHAUSTED
    coarse = bank[1000::10]
    assert search(coarse).passed  # A different predeclared grid covers the target.
    uncertain = search(bank[1000:])
    assert bank[1005] in uncertain.theta_pre and not uncertain.passed
    partial = verifier.verify_obs(decoder, coarse, fit=[read(0., 0.)], held=[read(1., 10.)],
                                  cutoff=1., required_charts={"lane", "turn"})
    assert partial.state == ObservationState.PARTIALLY_IDENTIFIED and not partial.passed


def test_t38_library_failure_is_not_a_lower_bound(released_bridge):
    speed, clearance, comfort = 10., 20., 3.
    minimum = speed**2 / (2 * clearance)

    def screen(library):
        return Burden.from_library("rear", (a / comfort for a in library if a >= minimum))

    omitted, added = screen([1., 5.]), screen([1., 5., 2.6])
    assert omitted.screen == "LIBRARY_SCREEN_FAIL" and omitted.status == BurdenStatus.UNKNOWN
    assert added.status == BurdenStatus.PASS and added.upper == pytest.approx(2.6 / 3)
    certified = Burden.from_library("rear", [5. / comfort],
                                    certified_lower=speed**2 / (2 * 12. * comfort))
    assert certified.status == BurdenStatus.FAIL
    bridge = released_bridge

    def decide(burden):
        pair = PairedEffect("C", speed**2, ((("ego", "front"), speed),), (), (burden,))
        return DrivingBridgeVerifier().verify_do(
            [pair], obs=bridge.obs, execution=bridge.execution,
            mandatory=("C",), lcb_pop=pair.gain, dual_anchor_pass=True)

    assert decide(omitted).release_decision == ReleaseDecision.HOLD
    assert decide(added).passed
    assert decide(certified).safety_veto


def test_t39_narrow_interior_fit_forbids_uncertified_pruning(lane_sensor):
    decoder, read = lane_sensor
    observation = read(1., .503)
    x, _, valid = decoder.decode({}, observation.raw_telemetry)
    residuals = {v: abs(v - x) for v in (0., .5, .51, 1.)}
    assert valid and min(residuals.values()) > .001
    assert not can_prune_interval((0., 1.), residuals, .001)
    assert not can_prune_interval((0., 1.), residuals, .001, certified_lipschitz=1.)
    assert can_prune_interval((0., .1), {0.: x}, .001, certified_lipschitz=1.)
    world = WorldHypothesis("interior", "lane", "grid", 0., .503)
    assert DrivingBridgeVerifier(tolerance=.011).verify_obs(
        decoder, [world], fit=[read(0., 0.)], held=[observation], cutoff=1.,
        required_charts={"lane"}).passed


def test_t40_unsafe_valid_world_persists_in_trial_ledger(lane_sensor):
    decoder, read = lane_sensor
    root = generate("coupled_lead_rear")
    world = WorldHypothesis(root.world_id, "rear", "measured", 0., root.actor("rear").vx)
    receipt = read(.5, 7.5)
    obs = DrivingBridgeVerifier().verify_obs(decoder, [world], fit=[read(0., 0.)], held=[receipt],
                                              cutoff=.5, required_charts={"rear"})
    assert obs.theta_pre == (world,)
    result = rollout(root, 4., -5., track="Candidate")
    hit = result.contacts[0]
    assert set(hit.pair) == {"ego", "rear"}
    store = CounterexampleStore()
    witness = store.record(receipt, event_id=world.world_id, split_group="validation",
                           parent_drive_id="drive1", state_origin=world.state_origin,
                           failed_bridge="do", proposed_action="brake",
                           observed_outcome=f"{hit.pair} at {hit.time} s")
    assert store.witnesses == (witness,) and store.trials.independent_trials == (receipt,)
    assert world in obs.theta_pre


def test_t41_unfinished_rear_conflict_is_censored_until_contact(lane_sensor):
    decoder, read = lane_sensor
    root = generate("coupled_lead_rear", tau=.8)
    rear_travel, _, valid = decoder.decode({}, read(.8, 12.).raw_telemetry)
    assert valid and rear_travel == root.actor("rear").vx * root.latent[0].tau
    short = rollout(root, 2., -5., track="Candidate")
    assert short.status == "HORIZON_CENSORED" and not short.contacts
    assert short.final.actor("rear").vx - short.final.actor("ego").vx == 4.
    full = rollout(root, 4., -5., track="Candidate")
    assert full.states[:len(short.states)] == short.states and full.status == "COLLISION"
    assert full.contacts[0].time == pytest.approx(2.4)
    assert full.contacts[0].pair == ("ego", "rear") and full.contacts[0].severity == 4.


def test_t42_jacobian_preserves_safe_volume(lane_sensor):
    decoder, read = lane_sensor
    density = lambda x: 1.
    direct = Chart("speed", 0., 1., density)
    transformed = Chart("speed", 0., 1., density, lambda u: u*u, lambda u: 2*u)
    gap, _, valid = decoder.decode({}, read(0., .75).raw_telemetry)
    assert valid

    def evaluate(chart, x):
        speed = 6 * sqrt(x)
        stopping = speed**2 / (2 * 6.)
        return SafetyOutcome(stopping <= gap / 4, stopping <= gap, stopping > gap / 2)

    base, mapped = (SafeVol.integrate([c], evaluate, count=4096) for c in (direct, transformed))
    assert base.reference_mass == mapped.reference_mass == 1.
    assert mapped.volume == pytest.approx(base.volume, abs=1e-9)
    assert mapped.volume == .25 and mapped.r_robust_safe == .0625 and mapped.r_dep == .1875
    assert mapped.r_coop == pytest.approx(base.r_coop, abs=2e-4)
    naive = SafeVol.integrate([replace(transformed, jacobian=lambda u: 1.)], evaluate)
    assert naive.volume == .5


def test_t43_kinematic_preimage_boundary(lane_sensor):
    decoder, read = lane_sensor
    distance, _, valid = decoder.decode({}, read(0., 10.).raw_telemetry)
    assert valid and distance == 10.
    assert 11.1 < sqrt(15**2 - 2 * 5 * distance) < 11.2
    assert TerminalShot(15., distance, 11.2, 5.).feasible
    assert not TerminalShot(15., distance, 11.1, 5.).feasible


def test_t44_reconstruct_preexisting_cue_and_pending_command(lane_sensor):
    decoder, read = lane_sensor
    # Infer the braking command from one second of measured displacement.
    travel, _, valid = decoder.decode({}, read(1., 12.5).raw_telemetry)
    decel = 2 * (15. - travel)
    assert valid and decel == 5.
    initial = replace(generate("coupled_lead_rear"), pending=(PendingCommand(1., "ego", -decel),))
    forward = step(initial, -decel)
    assert forward.controller("rear").cue_at == 0. and forward.pending
    assert reconstruct(initial, [-decel]) == forward
    for partial in (replace(forward, memory=initial.memory), replace(forward, pending=())):
        with pytest.raises(ValueError, match="reconstruction"):
            reconstruct(initial, [-decel], proposed=partial)
    with pytest.raises(ValueError, match="Terminal event"):
        reconstruct(generate("coupled_lead_rear"), [0.] * 25)


def test_t45_terminal_anchor_detaches_on_takeover(lane_sensor):
    decoder, read = lane_sensor
    gap, _, valid = decoder.decode({}, read(0., 10.).raw_telemetry)
    assert valid
    root = generate("coupled_lead_rear", tau=.4)
    lead_decel = root.actor("lead").ax
    original_contact = sqrt(2 * gap / -lead_decel)
    ref, cand = takeover(root, 4., 0., lead_decel)
    assert ref.contacts[0].time == pytest.approx(original_contact)
    assert cand.status == "CLEAR" and not cand.contacts
    assert cand.final.actor("ego").x != ref.final.actor("ego").x
    assert PairedEffect.from_rollouts("C3", ref, cand).gain > 0


def test_t46_delayed_reference_state_visibility_taxonomy(lane_sensor):
    decoder, read = lane_sensor
    gap, _, valid = decoder.decode({}, read(0., 14.).raw_telemetry)
    assert valid and gap == 14.
    initial = Snapshot((Actor("ego", 0., 0., 12.),))
    clock = VisibilityClock(0., .1, .2, .3, .4)
    delayed = classify_visibility(initial, gap, 6., clock)
    assert delayed.immediate_margin == 2. and delayed.delayed_margin == pytest.approx(-2.8)
    assert delayed.response_state.actor("ego").x == pytest.approx(4.8)
    assert delayed.verdict == "REACTIVE_UNAVOIDABLE_CERTIFIED" and delayed.tier == "LATENCY-LIMITED"
    braking = replace(initial, pending=(PendingCommand(0., "ego", -6.),))
    avoided = classify_visibility(braking, gap, 6., clock)
    assert not avoided.response_state.pending and avoided.delayed_margin == pytest.approx(2.)
    assert avoided.verdict == "REACTIVE_AVOIDABLE_WITNESS" and avoided.tier == "REACTIVE-AVOIDABLE"
    assert classify_visibility(initial, 10., 6., clock).tier == "P-UNAVOIDABLE"
    late = VisibilityClock(.3, .3, .3, .3, .4)
    assert classify_visibility(initial, gap, 6., late).tier == "VISIBILITY-LIMITED"
    assert classify_visibility(initial, gap, 6., None).tier == "NO-EXPOSURE"
    open_road = classify_visibility(initial, gap, 6., clock, longitudinal_only=False)
    assert open_road.verdict == "REACTIVE_UNKNOWN" and open_road.tier == "UNKNOWN"
    with pytest.raises(ValueError):
        VisibilityClock(.1, .1, .1, .4, .3)

    root = generate("occluded_crossing", visibility_limited=True)
    track = rollout(root, 3.)
    t = next(s.time for s in track.states if s.visible(s.actor("ego"), s.actor("cross")))
    ego, cross = root.actor("ego"), root.actor("cross")
    line = cross.x - (ego.length + cross.length) / 2
    report = classify_visibility(root, line, 6., VisibilityClock(t, t, t, t, t))
    assert not any(asdict(root.delta_rule).values()) and track.contacts
    assert report.tier == "VISIBILITY-LIMITED"


def test_t47_strip_all_terminal_metadata_bit_exact(make_policy):
    raw = [dict(asdict(public_scene(generate("lateral_cut_in"))), anchor=(30., 0.),
                collision_time=2., future_contact=("merge", "ego"), terminal_speed=8.)]
    clean = [asdict(s) for s in public_prefix(raw, 0)]
    assert set(raw[0]) - set(clean[0]) == {
        "anchor", "collision_time", "future_contact", "terminal_speed",
    }

    def execute(records, cutoff):
        scene = public_prefix(records, cutoff)[-1]
        return make_policy()({"z": 2.}, (Action("coast", 0., score=1.), Action("brake", -1.)), scene)

    trace = execute(raw, 0)
    assert trace.action.name == "brake" and trace.guards["decel0@1"] == "ACTIVE"
    assert PrefixInvarianceVerifier.verify(execute, raw, clean, 0)


def test_t48_charge_all_attempts_and_isolate_evaluation_membership():
    tracker = DrivingAmortizationTracker()
    design = EvaluationDesign(tracker, donors={"dev": "train", "test": "held"},
                              evaluation_group="train")
    shot = Proposal("s0", "event", "drive", "train", "dev", TerminalShot(15., 10., 11.2, 5.),
                    1., frozenset({"geometry", "prefix"}))
    assert design.submit(shot)
    other = replace(shot, event_id="other", parent_drive_id="other")
    attempts = [
        replace(other, shot_id="s1", cost=2., terminal=replace(shot.terminal, final_speed=11.1)),
        replace(shot, shot_id="s2", cost=3., event_id="descendant"),
        replace(other, shot_id="s3", cost=4., donor_id="test"),
        replace(other, shot_id="s4", cost=5., selection_inputs=frozenset({"candidate_gain"})),
    ]
    for rejected in attempts:
        assert not design.submit(rejected)
    assert design.members == (shot,)
    assert tracker.rejections == {"INFEASIBLE_PREIMAGE": 1, "DUPLICATE_DESCENDANT": 1,
                                  "SPLIT_VIOLATION": 1, "DEPENDENT_SELECTION": 1}
    assert tracker.proposal_cost == tracker.credit.payoff().C == 15.
    assert len(tracker.proposals) == 5 and tracker.yield_rate == .2
