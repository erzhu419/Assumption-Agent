"""Closed-loop controls, paired interventions and causal prefix regressions."""

from dataclasses import replace

import pytest

from hegel_machine.cognition.m13_contracts import ContractLifecycle, DecoderContract, PolicyContract
from hegel_drive_2d.adapters.execution import Action
from hegel_drive_2d.arena.behaviors import allocate_roots, mandatory_cells
from hegel_drive_2d.arena.rollout import Cohort, rollout, step
from hegel_drive_2d.arena.tabs import public_prefix, takeover
from hegel_drive_2d.arena.world import (
    Actor, Box, Intent, MECHANISMS, PendingCommand, RuleDeviation, Snapshot, generate,
    indexed_rng, public_scene, twins,
)
from hegel_drive_2d.bridges import (
    DrivingBridgeVerifier, EffectDirection, PairedEffect, ReleaseDecision,
    WorldHypothesis, nested_extrema, paired_risk,
)
from hegel_drive_2d.predicate_dsl import PrefixInvarianceVerifier
from hegel_drive_2d.runtime_policy import ActionSafetyShield


def _arm_pair(root, cell="C", *, reference=0., candidate=-4., duration=6.):
    return PairedEffect.from_rollouts(cell, *takeover(root, duration, reference, candidate))


def _judge(bridge, pairs, **options):
    conditions = dict(lcb_pop=1., dual_anchor_pass=True)
    conditions.update(options)
    return DrivingBridgeVerifier().verify_do(
        pairs, obs=bridge.obs, execution=bridge.execution, **conditions)


def _crossing_bank():
    root = generate("occluded_crossing")
    return [_arm_pair(cell.apply(root), cell.cell_id) for cell in mandatory_cells(root)]


def _stopping_policy(start=0., decel=5.):
    """Rank braking by remaining stopping distance after a scheduled intervention."""
    decoder = DecoderContract(
        "stop", 1, "speed", {"decel": decel}, None,
        {"z_hat": "public.speed*public.speed/(2*cal.decel)", "z_var": "0",
         "valid": "public.speed >= 0"}, {}, ContractLifecycle.VALIDATED)
    policy = PolicyContract(
        "scheduled", 1, "arena", ("stop",), {"start": start},
        {"coast": "0", "brake": "z.stop if public.time >= param.start else -z.stop"},
        {}, ContractLifecycle.VALIDATED)

    def command(scene):
        view = scene.public_view()
        distance, variance, valid = decoder.decode(view, {})
        assert valid
        scores = policy.action_scores(view, {"stop": distance}, {"stop": variance})
        return -decel if scores["brake"] > scores["coast"] else 0.

    return command


def test_t17_noop_matches_all_tracks_and_exogenous_inputs():
    for mechanism in MECHANISMS:
        root = replace(generate(mechanism), noise=.02)
        runs = [rollout(root, 3., _stopping_policy(.4), track=arm)
                for arm in ("Factual", "Reference", "Candidate")]
        assert runs[0].states == runs[1].states == runs[2].states
        assert runs[0].contacts == runs[1].contacts == runs[2].contacts
        assert runs[0].progress > 0 and runs[0].states[0] == root


def test_t18_earlier_and_later_forks_retain_cue_and_pending_control():
    pending = PendingCommand(1., "ego", -2.)
    root = replace(generate("coupled_lead_rear"), pending=(pending,))
    reference = rollout(root, 1.5, _stopping_policy())
    for tick in (2, 9):
        fork = reference.states[tick]
        assert fork.controller("rear").cue_at == 0. and fork.pending == (pending,)
        candidate = rollout(fork, (15-tick)/10, _stopping_policy(), track="Candidate")
        assert candidate.states == reference.states[tick:]
        assert candidate.states[11-tick].actor("ego").ax == -2.
        assert not candidate.final.pending and candidate.final.actor("rear").vx == 11.5

    # A single primitive survives branching and expires exactly once, even between ticks.
    lane = Snapshot((Actor("ego", 0., 0., 10.),))
    move = Action("shift", -2., lateral_offset=1.4, duration=1.75)
    run = rollout(lane, 5., move)
    ego = run.final.actor("ego")
    assert ego.y == pytest.approx(1.4) and ego.vx == pytest.approx(6.5)
    assert ego.x == pytest.approx(10.*1.75 - 1.75**2 + 6.5*3.25)
    assert rollout(run.states[5], 4.5).states == run.states[5:]


def test_t19_b1_observable_cue_then_physical_delay_under_clock_rescaling():
    for dt in (.1, .05):
        for tau in (.4, .8, 1.2):
            root = replace(generate("coupled_lead_rear", dt=dt, tau=tau),
                           occluders=(Box(-6., 0., 2., 1.),))
            run = rollout(root, 2., _stopping_policy())
            visible = next(s.time for s in run.states if s.visible(s.actor("rear"), s.actor("ego")))
            assert visible == run.final.controller("rear").cue_at == .5
            for before, after in zip(run.states, run.states[1:]):
                expected = 0. if before.time < visible + tau - 1e-9 else -5.
                assert after.actor("rear").ax == expected
            assert run.final.actor("rear").vx < 15.


def test_t20_permutation_and_irrelevant_actor_do_not_shift_noise():
    root = replace(generate("coupled_lead_rear"), noise=.1)
    shuffled = replace(root, actors=tuple(reversed(root.actors)))
    extra = replace(shuffled, actors=(*shuffled.actors, Actor("bystander", 0., 50., 1.)))
    a, b, c = [rollout(s, 1.4, _stopping_policy()) for s in (root, shuffled, extra)]
    assert a == b
    for s, t in zip(a.states, c.states):
        assert all(actor == t.actor(actor.actor_id) for actor in s.actors)
    assert a.final != rollout(replace(root, noise=0.), 1.4, _stopping_policy()).final
    assert len({indexed_rng(root.world_id, "rear", 3, "acceleration", k) for k in range(10)}) == 10


def test_t21_rear_blind_zone_is_not_an_empty_corridor(make_policy):
    visible = Snapshot((Actor("ego", 0., 0., 12.),))
    blind = replace(visible, rear_observed=False)
    empty, unknown = map(public_scene, (visible, blind))
    assert empty.rear_gap == float("inf") and unknown.rear_gap is None
    brake = Action("brake", -5.)
    shield = ActionSafetyShield()
    assert shield.allows(brake, empty) and not shield.allows(brake, unknown)
    candidates = (Action("coast", 0.), brake)
    assert make_policy()({"z": 2.}, candidates, empty).action == brake
    assert make_policy()({"z": 2.}, candidates, unknown).action != brake
    assert rollout(blind, 1., -5.).status == "HORIZON_CENSORED"


def test_t22_severe_front_to_rear_substitution_vetoes_positive_gain(released_bridge):
    root = generate("coupled_lead_rear", tau=.8)
    pair = _arm_pair(root, candidate=-5.)
    assert pair.reference == ((("ego", "lead"), 10.),)
    assert pair.candidate == ((("ego", "rear"), 4.),)
    assert pair.gain == 84.
    verdict = _judge(released_bridge, [pair], mandatory=("C",))
    assert verdict.effect_direction == EffectDirection.SUPPORT
    assert verdict.veto_pairs == {("ego", "rear")} and verdict.safety_veto
    assert verdict.release_decision == ReleaseDecision.BLOCK


def test_t23_merge_safe_only_with_forced_priority_yield(released_bridge):
    root = Snapshot((Actor("ego", 0., 0., 10.), Actor("rear", -10., 3.2, 14.)),
                    latent=(Intent("rear", "B1", .4, 14.),))
    independent = replace(root, latent=(replace(root.latent[0], mode="B0-Intent"),))
    merge = Action("merge", 0., 1.4, 1.8)
    ref, cand = takeover(root, 4., 0., merge)
    control = rollout(independent, 4., merge, track="Candidate")
    assert ref.status == cand.status == "CLEAR"
    assert control.contacts[0].pair == ("ego", "rear")
    assert cand.final.actor("rear").vx < ref.final.actor("rear").vx
    effect = PairedEffect.from_rollouts("merge", ref, cand, discretionary=True,
                                       priority_holder="rear", unaccommodated=control)
    verdict = _judge(released_bridge, [effect], mandatory=("merge",))
    assert not verdict.veto_pairs and verdict.v_cooperation and verdict.safety_veto
    assert verdict.release_decision == ReleaseDecision.BLOCK
    with pytest.raises(ValueError, match="control"):
        PairedEffect.from_rollouts("merge", ref, cand, discretionary=True,
                                   priority_holder="rear", unaccommodated=cand)
    with pytest.raises(ValueError, match="paired"):
        PairedEffect.from_rollouts("merge", cand, ref)


def test_t24_preintervention_eligibility_commitment_and_release():
    for mechanism in MECHANISMS:
        root = generate(mechanism, mode="B2-H")
        if mechanism != "occluded_intersection":
            assert not root.latent[0].eligible_h
            assert all(s.memory[0].phase == "COMMITTED"
                       for s in rollout(root, 4., _stopping_policy(9.)).states)
    root = generate("occluded_intersection", mode="B2-H")
    assert root.latent[0].eligible_h and root.delta_rule == RuleDeviation()
    assert not generate("occluded_intersection", "Hard Negative").latent[0].eligible_h
    with pytest.raises(ValueError, match="matching"):
        mandatory_cells(root)[-1].apply(generate("occluded_crossing"))
    run = rollout(root, 6., _stopping_policy(9.))
    transitions = {s.memory[0].phase: s.memory[0].since for s in run.states}
    assert list(transitions) == ["COMMITTED", "CUE_PENDING", "HESITATING",
                                 "RELEASE_PENDING", "RESUMED"]
    assert transitions["HESITATING"] - transitions["CUE_PENDING"] == pytest.approx(.8)
    assert transitions["RELEASE_PENDING"] - transitions["HESITATING"] >= .6
    assert transitions["RESUMED"] - transitions["RELEASE_PENDING"] == pytest.approx(.4)
    assert min(s.actor("cross").vy for s in run.states) == 0.
    assert run.live and run.final.actor("cross").vy > 0 and not run.contacts
    # Simultaneous ego commands cannot change the previous observation.
    cue = run.states[round(transitions["CUE_PENDING"]/root.dt)]
    assert step(cue, -5.).memory == step(cue, 0.).memory


def test_t25_mutual_hesitation_fails_liveness_despite_no_collision(released_bridge):
    root = generate("occluded_intersection", mode="B2-H")
    stalled = rollout(root, 7., _stopping_policy(1.4), track="Candidate")
    assert stalled.status == "DEADLOCK" and not stalled.live and not stalled.contacts
    assert stalled.final.actor("ego").vx == stalled.final.actor("cross").vy == 0.
    assert stalled.final.time - stalled.final.controller("cross").stopped_at >= 2.
    assert stalled.progress == pytest.approx(24.)
    moving = rollout(root, 7., _stopping_policy(9.))
    effect = PairedEffect.from_rollouts("C5", moving, stalled)
    assert _judge(released_bridge, [effect]).release_decision == ReleaseDecision.BLOCK


def test_t26_complete_roots_missing_or_duplicate_behavioral_cells(released_bridge):
    roots = [generate(m) for m in ("occluded_crossing", "lateral_cut_in", "coupled_lead_rear")]
    allocated = allocate_roots(roots, 12, delay_sweep=(.6, 1.))
    assert len(allocated) == 2 and sum(len(cells) for _, cells in allocated) == 12
    for _, cells in allocated:
        assert [c.cell_id for c in cells[:5]] == ["C1", "C2", "C3", "C4", "C5"]
    bank = _crossing_bank()
    assert _judge(released_bridge, bank).passed
    for incomplete in (bank[:-1], bank + bank[:1], bank[:-1] + bank[:1]):
        result = _judge(released_bridge, incomplete)
        assert not result.coverage_complete and result.release_decision == ReleaseDecision.HOLD
    side = generate("lateral_cut_in")
    other = [_arm_pair(c.apply(side), c.cell_id) for c in mandatory_cells(side)]
    assert _judge(released_bridge, bank + other).passed
    assert not _judge(released_bridge, bank[:-1] + other[-1:]).coverage_complete
    scope = frozenset({bank[0].root_id, side.world_id})
    assert not _judge(released_bridge, bank, mandatory_roots=scope).coverage_complete
    assert _judge(released_bridge, bank, core_only=True).release_decision == ReleaseDecision.NO_RELEASE
    assert _judge(released_bridge, bank, core_only=True, scope_observable=True).passed
    assert _judge(released_bridge, bank, lcb_pop=-.5).release_decision == ReleaseDecision.NO_RELEASE
    assert not _judge(released_bridge, bank, dual_anchor_pass=False).passed


def test_t27_direction_safety_and_release_priority_are_independent(released_bridge):
    bank = _crossing_bank()
    tied = _judge(released_bridge, bank)
    assert tied.effect_direction == EffectDirection.SUSPENDED_NONNEGATIVE_WITH_TIES
    assert tied.passed and not tied.safety_veto
    adverse = _arm_pair(generate("coupled_lead_rear", "Boundary", mode="B0-Intent"),
                        "stress", candidate=-5.)
    mixed = _judge(released_bridge, bank[:1] + [adverse], lcb_pop=-1.)
    assert mixed.effect_direction == EffectDirection.SUSPENDED_MIXED_SIGN
    assert not mixed.coverage_complete and mixed.safety_veto
    assert mixed.release_decision == ReleaseDecision.BLOCK
    invalid = _judge(released_bridge, bank[:1] + [replace(adverse, valid=False)])
    assert not invalid.safety_veto and invalid.release_decision == ReleaseDecision.HOLD
    # Negative comfort gain alone only blocks after coverage is complete.
    penalty = 4.**2 * .1
    bank[-1] = replace(bank[-1], gain=-penalty)
    assert _judge(released_bridge, bank[1:]).release_decision == ReleaseDecision.HOLD
    loss = _judge(released_bridge, bank, dual_anchor_pass=False)
    assert not loss.safety_veto and loss.release_decision == ReleaseDecision.BLOCK


def test_t28_true_extrema_obey_nested_behavioral_banks(released_bridge):
    bank = _crossing_bank()
    inner = {p.cell: p.gain for p in bank[2:]}
    outer = {p.cell: p.gain for p in bank}
    assert _judge(released_bridge, bank).min_mandatory_gain == min(outer.values())
    worst = _arm_pair(generate("coupled_lead_rear", "Boundary", mode="B0-Intent"),
                      "late", candidate=-5.)
    outer[worst.cell] = worst.gain
    lo, hi = nested_extrema(inner, outer)
    assert lo < min(inner.values()) and hi > max(inner.values())
    with pytest.raises(ValueError):
        nested_extrema(inner, dict(outer, C5=hi))


def test_t29_response_mode_twins_cannot_influence_early_decisions(make_policy):
    actions = (Action("coast", 0., score=1.), Action("brake", -1.))
    for mechanism in ("occluded_crossing", "lateral_cut_in", "coupled_lead_rear"):
        a, b = twins(mechanism, tau=.8)
        assert a.latent != b.latent
        first, second = make_policy(), make_policy()
        for _ in range(8):
            assert public_scene(a) == public_scene(b)
            left = first({"z": -2.}, actions, public_scene(a))
            right = second({"z": -2.}, actions, public_scene(b))
            assert left == right and left.authorized
            a, b = step(a, left.action), step(b, right.action)
    assert b.controller("rear").cue_at == 0.
    assert step(a, left.action).actor("rear").vx > step(b, right.action).actor("rear").vx


def test_t30_disconnected_feasible_execution_windows(released_bridge):
    speed = released_bridge.obs.theta_pre[0].velocity
    # The crossing is occupied between arrival of the two spatial boundaries.
    enter, leave = 6 / speed, 18 / speed
    windows = [(leave, 2.), (0., .25), (.2, enter)]
    verify = DrivingBridgeVerifier.verify_exec
    assert verify(windows, .1, .4).passed and verify(windows, 1.6, .4).passed
    assert not verify(windows, 1.).passed and not verify(windows, .4, 1.2).passed
    gap = replace(released_bridge, execution=verify(windows, 1.))
    assert not gap.passed
    assert _judge(gap, _crossing_bank()).release_decision == ReleaseDecision.HOLD


def test_t31a_mutated_suffix_preserves_prospective_worlds_and_trace(lane_sensor, make_policy):
    decoder, read = lane_sensor
    raw = [dict(time=t, speed=10., front_gap=50. - 10*t, rear_gap=20.) for t in range(3)]
    altered = raw[:2] + [dict(raw[2], speed=0., front_gap=34.)]
    bank = (WorldHypothesis("coast", "through", "prefix", 0., 10.),
            WorldHypothesis("stop", "yield", "prefix", 0., 10., -8., 1.))

    def trace(records, t, *, retro=False):
        frames = public_prefix(records, t)
        readings = [read(s.time, 50. - s.front_gap) for s in frames]
        obs = DrivingBridgeVerifier().verify_obs(
            decoder, bank, fit=readings[:1], held=readings[1:], cutoff=frames[-1].time,
            suffix=[read(frame["time"], 50. - frame["front_gap"]) for frame in records[t+1:]],
            required_charts={"through", "yield"})
        policy = make_policy()
        actions = (Action("coast", 0.), Action("brake", -1.))
        decisions = tuple(policy({"z": 2.}, actions, scene) for scene in frames)
        return frames, decisions, obs.theta_retro if retro else obs.theta_pre

    assert trace(raw, 1)[-1] == bank
    assert trace(raw, 1, retro=True)[-1] != trace(altered, 1, retro=True)[-1]
    assert PrefixInvarianceVerifier.verify(trace, raw, altered, 1)


def test_t31b_unused_factual_suffix_cannot_change_counterfactuals(make_policy):
    root = generate("coupled_lead_rear", tau=.4)
    fork = step(root, 0.)
    factual = rollout(fork, 4., 0., track="Factual")
    changed = rollout(fork, 4., -5., track="Factual")
    assert factual.contacts and not changed.contacts

    def compare(path):
        policy = make_policy()
        actions = (Action("coast", 0.), Action("brake", -5.))
        fork_state = path.states[0]
        command = policy({"z": 2.}, actions, public_scene(fork_state)).action
        return takeover(fork_state, 4., 0., command.acceleration)

    reference, candidate = compare(factual)
    assert reference.contacts and not candidate.contacts
    assert (reference, candidate) == compare(changed)


def test_t32_equal_initial_cohort_for_all_methods_and_complete_root_budget():
    roots = tuple(generate(m, mode="B0-Intent") for m in MECHANISMS)
    cohort = Cohort(roots)
    reference = [rollout(root, 4., _stopping_policy(9.)) for root in roots]
    candidates = [rollout(root, 4., _stopping_policy(), track="Candidate") for root in roots]
    cohort.check_method(reference)
    cohort.check_method(reversed(candidates))
    assert any(r.contacts for r in candidates) and any(not r.contacts for r in candidates)
    with pytest.raises(ValueError):
        cohort.check_method(r for r in candidates if not r.contacts)
    allocation = allocate_roots(roots, 13, delay_sweep=(.4, .5, .6))
    assert allocation == allocate_roots(reversed(roots), 13, delay_sweep=(.4, .5, .6))
    assert len(allocation) == 2 and sum(len(cells) for _, cells in allocation) == 13
    for key, cells in allocation:
        root = next(s for s in roots if s.world_id == key)
        assert cells[:5] == mandatory_cells(root)
        assert [c.cell_id for c in cells[:5]] == ["C1", "C2", "C3", "C4", "C5"]
        assert all(c.apply(root).actors == root.actors for c in cells)


# T33 is verified in data_pipelines/fast_gate1/t33_navsim_rear_axle_audit.py.


def test_t34_equal_marginals_distinguish_paired_harm_and_rescue(released_bridge):
    root = generate("occluded_crossing", mode="B0-Intent")
    a, b = 0., -4.
    matched = [_arm_pair(root, reference=x, candidate=x) for x in (a, b)]
    crossed = [_arm_pair(root, reference=x, candidate=y) for x, y in ((a, b), (b, a))]
    severe = released_bridge.obs.theta_pre[0].velocity / 4
    same, swapped = (paired_risk(pairs, severe=severe) for pairs in (matched, crossed))
    assert same.reference_risk == swapped.reference_risk == same.candidate_risk == swapped.candidate_risk == .5
    assert same.net_risk_change == swapped.net_risk_change == 0.
    assert same.harm == same.rescue == 0. and swapped.harm == swapped.rescue == .5
