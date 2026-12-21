"""Adversarial rolling continuations on the deployed execution clock."""
from dataclasses import replace
from math import inf, sqrt

import numpy as np
import pytest

from hegel_contingency import lattice as lat
from hegel_contingency.contingency_arms import observation_to_scene_geometry
from hegel_contingency.track_s import TrackSConfig, TrackSObservation
from test_v4_turn4_repairs import _monitor_step, _p_van, matrix


VERIFIERS = (lat.evaluate_backward_library, lat.evaluate_forward_library)


@pytest.mark.parametrize("verify", VERIFIERS)
@pytest.mark.parametrize("a0,expected_onset", [(.1944, inf), (.193, .95)])
def test_p0_02_rolling_evidence_between_acceleration_samples(verify, a0, expected_onset):
    scene = _p_van(16.5)
    scene = replace(scene, ego=replace(scene.ego, a0=a0))
    # Policy row 29 starts the first 0.5 m/s reduction at t=0.25. Its
    # acceleration peaks at 0.925 s, midway between two execution ticks.
    t = np.arange(51) * .05
    u = np.clip((t - .25) / 1.35, 0., 1.)
    speed = 13. + a0 * t - .5 * (10 * u**3 - 15 * u**4 + 6 * u**5)
    decel = .5 * 30 * u**2 * (1. - u)**2 / 1.35 - a0
    assert .5 * 1.875 / 1.35 - a0 > .5 > decel.max()
    if expected_onset == inf:
        assert decel.max() == pytest.approx(.498141, abs=1.e-6)
        assert (-np.diff(speed)).max() == pytest.approx(.02497048, abs=1.e-8)
    else:
        # A speed drop alone supplies the first cue in this neighboring case.
        assert t[1:][-np.diff(speed) >= .025][0] == pytest.approx(.95)
    profiles = lat._profiles(lat.GRID_V2, lat.DELAYS, scene.T, 0., None)
    for (_, rf), (_, delay) in zip(lat._follower_brake_times(scene, profiles, None),
                                   scene.rear.realizations, strict=True):
        assert rf[29] == pytest.approx(expected_onset + delay)
    row = verify(scene, lat.GRID_V2, conditional_recovery=True)[29]
    assert row.continuation_mode == "YIELD_RELEASE" and row.front_margin > 0.
    assert row.continuous_rear_gap > 2.1
    if expected_onset == inf:
        assert row.analytic_rear_gap == -inf and row.reason == "rear"
        assert not row.recovery_ok
    else:
        assert row.analytic_rear_gap > 2.1 and row.recovery_ok


def test_p0_02_rolling_evidence_starts_at_tick_one_unless_already_measured():
    scene = _p_van(16.5)
    scene = replace(scene, ego=replace(scene.ego, a0=-.5))
    profiles = lat._profiles(lat.GRID_V2, lat.DELAYS, scene.T, 0., None)
    for age, first in ((None, .05), (.1, -.1)):
        responses = lat._follower_brake_times(scene, profiles, None, evidence_age=age)
        for (_, rf), (_, delay) in zip(responses, scene.rear.realizations, strict=True):
            assert rf[25] == pytest.approx(first + delay)


@pytest.mark.parametrize("verify", VERIFIERS)
def test_p0_02_immediate_yield_loses_required_buffer_on_execution_clock(verify):
    scene = _p_van(40., rear_gap=8.5)
    # The follower closes at 4 m/s after the 1.5 s reduction. Braking at
    # 5 m/s² consumes another 4²/(2*5) m after its 1.6 s response delay.
    continuous = .75 * (1. - sqrt(1. - sqrt(.5 / 3.75)))
    optimistic = 8.5 + 3. * .75 - 4. * (continuous + 1.6) - 4.**2 / 10.
    assert optimistic == pytest.approx(2.14032731126)
    row = verify(scene, lat.GRID_V2, conditional_recovery=True)[21]
    assert row.delay_s == 0. and row.continuation_mode == "YIELD_RELEASE"
    assert row.front_margin > 0. and row.continuous_rear_gap > 2.1
    assert row.analytic_rear_gap == pytest.approx(1.95)  # First evidence at 0.20 s.
    assert row.rear_margin == pytest.approx(-.15)
    assert row.reason == "rear" and not row.recovery_ok
    gap = lat.committed_rear_gap(scene, lat.GRID_V2[21], 0., 0.,
                                 continuation_mode="YIELD_RELEASE")
    assert gap == pytest.approx(1.95)


@pytest.mark.parametrize("verify", VERIFIERS)
def test_new_p0_01_two_frame_cyclist_overlaps_after_nominal_horizon(verify):
    def observe(tick, gap, lateral):
        cyclist = dict(kind="cyclist", gap_m=gap, lateral_m=lateral, speed_mps=sqrt(65.))
        return TrackSObservation.from_step(_monitor_step(tick, [cyclist], rear_speed=13.))

    scene = observation_to_scene_geometry(
        observe(1, 14., 5.10), TrackSConfig(**matrix.fixtures.F08_CONFIG),
        previous=observe(0, 14.25, 5.15), follower_tail=True, rear_mode="candidate_conditioned")
    actor = scene.obstacle
    assert (actor.v_x, actor.v_y) == pytest.approx((8., -1.))
    # At 3.5 s the ego rear has already passed the truncated 2.5 s box.
    # Both physical footprints still intersect on the +0.4 m pure shift.
    t = 3.5
    ego_rear = 13. * t - scene.ego.length / 2
    assert actor.s_hi < ego_rear < actor.s_lo + 8. * t + 1.8
    assert actor.s_lo + 8. * t < ego_rear + scene.ego.length
    assert actor.y_lo - t < .4 + scene.ego.width / 2 < actor.y_hi - t
    rows = verify(scene, lat.GRID_V2, conditional_recovery=True)
    for index, mode in ((28, "CONTINUE_CLEAR"), (9, "YIELD_RELEASE")):
        row = rows[index]
        assert row.continuation_mode == mode and row.handback_s > scene.T
        assert row.rear_margin > 0. and row.front_margin <= 0. and not row.recovery_ok
        assert lat.committed_front_contact(scene, lat.GRID_V2[index], 0., 0., 0.,
                                           continuation_mode=mode)
    # A moving cyclist whose entire lateral conflict ends before T is covered.
    cleared = replace(scene, obstacle=replace(actor, y_lo=-.5, y_hi=.5, v_y=-3.))
    safe = verify(cleared, lat.GRID_V2, conditional_recovery=True)[28]
    assert safe.continuation_mode == "CONTINUE_CLEAR" and safe.recovery_ok
