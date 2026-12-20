"""Analytic and independent polygon checks for the fast path."""
from __future__ import annotations

import math

import numpy as np
import pytest
import shapely

from hegel_drive_tm.geometry import (
    Motion, UnresolvedInterval, contact, corners, distances, first_contact, separation,
)
from hegel_drive_tm.kinematics import (
    Body, Control, PED, State, advance, inverse, segments, sinc, validate,
)


COAST = Control(0., 0.)
BOX = Body(4., 2.)


def row(state):
    return (state.x, state.y, state.theta, state.v)


@pytest.mark.parametrize("k", [0., 1e-11, .04, -.04])
def test_forward_and_back(k):
    state = State(1., -2., 0., 6.)
    cmd = Control(2., k)
    validate(state, cmd, Control(1., 0.), 2.)
    end = advance(state, cmd, 2.)
    assert end.v == 10.
    assert end.theta == pytest.approx(16*k)
    assert end.x == pytest.approx(1 + 16*sinc(16*k))
    assert end.y == pytest.approx(-2 + 16*math.sin(8*k)*sinc(8*k))
    assert row(inverse(end, cmd, 2.)) == pytest.approx(row(state))
    np.testing.assert_allclose(row(advance(advance(state, cmd, .3), cmd, 1.7)), row(end))


def test_stop_preserves_active_duration_and_dwell():
    start, cmd = State(0., 0., 0., 2.), Control(-4., .2)
    active, dwell = segments(start, cmd, 1.25)
    assert active.h == .5 and dwell.h == .75
    assert active.mode == "ACTIVE" and dwell.mode == "STOP_DWELL"
    assert active.end.theta == pytest.approx(.1)
    assert active.end.v == 0. and dwell.control.a == 0.
    assert active.end == dwell.start == dwell.end == advance(start, cmd, 1.25)
    assert row(inverse(dwell.start, cmd, active.h)) == pytest.approx(row(start))
    assert advance(dwell.end, Control(1., 0.), .1).v == .1
    assert segments(dwell.end, cmd, 2.)[0].mode == "STOP_DWELL"
    with pytest.raises(ValueError):
        inverse(dwell.end, Control(1., 0.), 1.)


@pytest.mark.parametrize("v,cmd,previous,error", [
    (6., Control(3., .1), None, "friction"),
    (9., Control(-3., .1), None, "friction"),
    (5., Control(3.51, 0.), None, "acceleration"),
    (5., Control(-6.01, 0.), None, "acceleration"),
    (5., Control(.1, .221), None, "curvature"),
    (5., Control(-1.21, 0.), COAST, "acceleration rate"),
    (5., Control(0., -.051), COAST, "curvature rate"),
    (16., Control(.01, 0.), None, "speed limit"),
    (-1., COAST, None, "negative"),
    (1., Control(float("nan"), 0.), None, "nonfinite"),
])
def test_hard_bounds(v, cmd, previous, error):
    with pytest.raises(ValueError, match=error):
        validate(State(0., 0., 0., v), cmd, previous, 1.)


def test_pedestrian_specific_limits():
    state = State(0., 0., 0., .5)
    validate(state, Control(4., 0.), None, 1., ped=True)
    for cmd in (Control(4.1, 0.), Control(-4.1, 0.), Control(0., .01)):
        with pytest.raises(ValueError, match="pedestrian"):
            validate(state, cmd, None, .01, ped=True)
    with pytest.raises(ValueError, match="speed limit"):
        validate(state, Control(4., 0.), None, 1.01, ped=True)
    assert PED == Body(.6, .6)


def test_offset_and_euclidean_gap():
    a = State(0., 0., math.pi/2, 0.)
    np.testing.assert_allclose(corners(a, Body(4., 2., 1.)),
                               [[-1, 3], [-1, -1], [1, -1], [1, 3]])
    assert separation(a, BOX, State(5., 8., math.pi/2, 0.), BOX) == pytest.approx(5.)
    assert separation(a, BOX, a, BOX) == pytest.approx(-2.)


def test_signed_distances_match_geos_and_broadcasting():
    rng = np.random.default_rng(20261221)
    a, b = Body(5.176, 2.297, 1.461), Body(4.4, 1.8, 1.2)
    x = rng.normal(size=(80, 4))*4
    y = rng.normal(size=(5, 4))*4
    geos = lambda arr, body: shapely.polygons(
        np.stack([corners(State(*z), body) for z in arr]))
    expected = shapely.distance(geos(x, a)[:, None], geos(y, b))
    actual = distances(x[:, None], a, y, b)
    np.testing.assert_allclose(np.maximum(0., actual), expected, atol=1e-12)
    np.testing.assert_allclose(actual, distances(y, b, x[:, None], a), atol=1e-12)
    for i, u in enumerate(x):
        assert separation(State(*u), a, State(*y[2]), b) == pytest.approx(actual[i, 2])


def test_closing_velocity_includes_both_angular_terms():
    a, ca, ba = State(0., 0., 0., 6.), Control(0., .1), Body(4., 2., 1.)
    c, s = math.cos(.42), math.sin(.42)
    b = State(3 + .75*c + .5*s, .55 + .75*s - .5*c, .42, 1.)
    cb, bb = Control(0., -.15), Body(2., 1., .25)
    hit = contact(a, ba, ca, b, bb, cb)
    assert hit.point == pytest.approx((3., .55))
    assert hit.features == ("front", "rear_left")
    assert hit.normal == pytest.approx((1., 0.))
    h = 1e-7
    before = separation(inverse(a, ca, h), ba, inverse(b, cb, h), bb)
    assert hit.d_dot_n == pytest.approx(-before/h, abs=2e-6)
    assert abs(hit.d_dot_n - (c - a.v)) > .25


@pytest.mark.parametrize("b,chart", [
    (State(4., 0., 0., 0.), "front_first"),
    (State(0., 3., -math.pi/2, 3.), "side_first"),
    (State(-4., 0., 0., 7.), "rear"),
    (State(2+math.sqrt(2), 1+math.sqrt(2), math.pi/4, 0.), "corner_edge"),
    (State(4., 2., 0., 2.), "ambiguous"),
    (State(4., 0., 0., 3.9), "grazing"),
])
def test_contact_charts(b, chart):
    assert contact(State(0., 0., 0., 4.), BOX, COAST, b, BOX, COAST).chart == chart


def test_high_speed_passage_before_midpoint_with_earlier_third_party():
    tiny = Body(.02, .02)
    actors = {"ego": Motion(State(0., 0., 0., 10.), tiny, COAST),
              "peer": Motion(State(.8, 0., 0., 0.), tiny, COAST),
              "third": Motion(State(.25, 0., 0., 0.), tiny, COAST)}
    event = first_contact(actors, .1)
    assert event.pair == ("ego", "third") and not event.simultaneous
    assert event.hi-event.lo <= .0005 and event.lo <= .023 <= event.hi
    assert event.contact.d_dot_n == pytest.approx(-10.)
    assert first_contact(actors, .02) is None


def test_tie_and_unresolved_are_distinct_from_clear():
    actors = {"ego": Motion(State(0., 0., 0., 10.), BOX, COAST),
              "one": Motion(State(2.8, .6, 0., 0.), PED, COAST),
              "two": Motion(State(2.8, -.6, 0., 0.), PED, COAST)}
    event = first_contact(actors, .1)
    assert {event.pair, *event.simultaneous} == {("ego", "one"), ("ego", "two")}
    actors = {"a": Motion(State(0., 0., 0., 0.), BOX, COAST),
              "b": Motion(State(4. + 1e-13, 0., 0., 0.), BOX, COAST)}
    with pytest.raises(UnresolvedInterval):
        first_contact(actors, .1)
