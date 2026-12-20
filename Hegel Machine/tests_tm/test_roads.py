"""Sealed admission, mapped corridor and frozen allocation checks."""
from __future__ import annotations

from collections import Counter
import json
import math
import pickle

import numpy as np
import pytest
import shapely

from hegel_drive_tm import allowlist
from hegel_drive_tm.blocks import _curved, build_blocks
from hegel_drive_tm.road import Road
from hegel_drive_tm.scenarios import follow_dist, reference


def test_input_hash_and_parent_whitelist(monkeypatch):
    m = allowlist.manifest()
    roots = allowlist.load_roots()
    assert len(m["allowed_parent_trips"]) == 35
    assert len(roots) == 2267
    roots[0] = dict(roots[0], parent_trip="fabricated")
    payload = dict(m, roots=roots, allowlist_policy="ONLY_35_DISC_TRAIN_PARENT_TRIPS")
    with pytest.raises(allowlist.FirewallError, match="parent"):
        allowlist.validate(payload, m)
    with pytest.raises(allowlist.FirewallError, match="sealed"):
        allowlist.load_roots(allowlist.DATA / "unknown.json.gz")
    monkeypatch.setattr(allowlist, "manifest", lambda: dict(m, pack_sha256="0" * 64))
    with pytest.raises(allowlist.FirewallError, match="pack hash"):
        allowlist.load_roots()


def test_manifest_pinned(monkeypatch):
    monkeypatch.setattr(allowlist, "MANIFEST_SHA256", "bad")
    with pytest.raises(allowlist.FirewallError, match="manifest hash"):
        allowlist.manifest()


@pytest.mark.parametrize("kappa", [0., .016, -.016])
def test_interpolation_frenet_and_profile(kappa):
    road = Road.synthetic(kappa)
    assert shapely.is_prepared(road.area)
    assert shapely.is_prepared(pickle.loads(pickle.dumps(road)).area)
    s = np.arange(-5, 26)
    vector = road.at(s)
    for i, station in enumerate(s):
        x, y, h, k = road.at(float(station))
        assert (x, y, h, k) == pytest.approx(tuple(col[i] for col in vector))
        assert h == pytest.approx(kappa * station)
        assert k == kappa
        q = road.project(x - 2 * math.sin(h), y + 2 * math.cos(h))
        assert q == pytest.approx((station, 2., h, k), abs=.004)
        assert road.clearance(float(station)) == (14., 14.)
    assert road.clearance(road.s_max + .1) == (0., 0.)
    np.testing.assert_array_equal(np.asarray(road.clearance(s)), np.full((2, len(s)), 14.))


def test_exact_area_respects_excluded_hole_and_heading_wrap():
    area = shapely.box(-2, -6, 10, 5).difference(shapely.box(1, 2, 3, 4))
    road = Road([0., 5.], [[0., 0., 0., 0.], [5., 0., 0., 0.]], area).index()
    assert not road.area.covers(shapely.Point(2, 3))
    assert road.clearance(2.) == pytest.approx((2., 6.))
    assert road.clearance(4.) == pytest.approx((5., 6.))
    turn = Road([0, 1], [[0., 0., 3.13, 0.], [-1., 0., -3.13, 0.]], area)
    assert turn.at(.5)[2] == pytest.approx(math.pi)


def test_profile_caps_disjoint_rays_and_zeros_outside_stations():
    area = shapely.box(-1., -40., 1.5, 5.)
    road = Road([0., 2.], [[0., 0., 0., 0.], [2., 0., 0., 0.]], area).index()
    assert road.clearance(1.) == (5., 32.)
    assert road.clearance(2.) == (0., 0.)


@pytest.fixture(scope="module")
def blocks():
    return build_blocks()


def test_full_disjoint_assignment_with_real_corridors(blocks):
    assert len(blocks) == len({b.token for b in blocks}) == 500
    assert len({(b.parent, b.timepoint) for b in blocks}) == 500
    assert len({b.parent for b in blocks}) == 25
    assert set(Counter((b.parent, b.stratum) for b in blocks).values()) == {5}
    assert Counter(b.stratum for b in blocks) == dict.fromkeys(range(4), 125)
    assert set(Counter(b.parent for b in blocks if b.follower).values()) == {10}
    assert set(Counter((b.parent, b.stratum) for b in blocks if b.follower).values()) == {2, 3}
    assert sorted(Counter(b.stratum for b in blocks if b.follower).values()) == [62, 62, 63, 63]
    assert sum(b.follower for b in blocks) == 250
    assert max(b.speed for b in blocks) == 9.
    json.dumps([b.lock() for b in blocks], allow_nan=False)
    for b in blocks:
        assert bool(_curved(*b.curvature)) == (b.stratum == 3)
        assert b.s0 - 2 - (follow_dist(b.speed) if b.follower else 0.) >= b.road.s_min
        assert b.s0 + b.speed * 10 + 5 <= b.road.s_max
        assert b.road.area.is_valid and shapely.is_prepared(b.road.area)
        assert min(b.road.clearance(b.s0)) > 1.
        if b.stratum in (0, 3):
            assert b.width == 3.4
            assert b.s0 - 20 >= b.road.s_min
            assert b.road.clearance(b.s0)[int(b.side < 0)] > b.width + .9
            s = np.arange(b.s0 - 20, b.s0 + 4 * b.speed + 33)
            x, y, h, _ = b.road.at(s)
            centre = np.column_stack((x, y))
            edge = centre + b.side * 4.5 * np.column_stack((-np.sin(h), np.cos(h)))
            strip = np.stack((centre[:-1], centre[1:], edge[1:], edge[:-1]), axis=1)
            assert shapely.covers(b.road.area, shapely.polygons(strip)).all()
        if b.stratum == 2:
            x, y, h, _ = b.road.at(b.s0 + 4 * b.speed)
            centre = np.array([x, y])
            across = np.array([-math.sin(h), math.cos(h)]) * 9.
            along = np.array([math.cos(h), math.sin(h)]) * .9
            street = shapely.Polygon([centre + a * across + c * along
                                      for a, c in ((1, 1), (1, -1), (-1, -1), (-1, 1))])
            assert b.road.area.covers(street)
    assert [b.lock() for b in build_blocks(1, 1)] == [b.lock() for b in blocks[:20:5]]


def test_fixed_feedforward_dynamics_for_all_500_blocks(blocks):
    # Reconstruct actual commands independently of the batched survey.
    checked = Counter()
    for b in blocks:
        plan = reference(b, [(lo + hi) / 2 for lo, hi in b.box])
        for actor in [0] + ([plan.follower] if b.follower else []):
            assert actor >= 0
            checked["follower" if actor else "ego"] += 1
            a, k = plan.commands[actor, :55].T  # covers [0,2] and [0,5.5]
            assert np.all(a == 0.)
            assert plan.reset[actor, 3] == b.speed
            assert np.max(abs(k)) <= .22, b.token
            assert np.max(abs(np.diff(k))) <= .05, b.token
            assert np.max(k**2 * b.speed**4) <= 64., b.token
    assert checked == {"ego": 500, "follower": 250}


def test_nominal_is_frozen_in_box_and_clear_for_full_runout(blocks):
    from hegel_drive_tm.scenarios import nominal
    from hegel_drive_tm.verifier import Status, check, counts

    for b in blocks:
        eta = nominal(b)
        assert tuple(eta) == b.lock()["operating_point"]
        assert len(eta) == len(b.box)
        assert all(lo <= x <= hi for x, (lo, hi) in zip(eta, b.box))
        assert check(b, reference(b, eta), counts(), duration=10.).status == Status.VERIFIED, b.token


def test_mapped_queries_are_closing_contacts_on_all_eight_draws(blocks):
    from hegel_drive_tm.geometry import contact, separation
    from hegel_drive_tm.kinematics import Control, State
    from hegel_drive_tm.scenarios import CAR, EGO, WALKER
    from hegel_drive_tm.solvers import terminal
    from hegel_drive_tm.verifier import counts

    for b in blocks:
        peer = WALKER if b.stratum == 1 else CAR
        for draw in range(8):
            z = terminal(b, draw, counts())
            a, other = (State(*s) for s in z["states"])
            event = contact(a, EGO, Control(0., z["yaw"][0]/a.v),
                            other, peer, Control(0., z["yaw"][1]/other.v))
            assert 2.3 <= z["tau"] <= 5.5
            assert abs(separation(a, EGO, other, peer)) <= 1e-5
            assert event.d_dot_n < -.25 and event.chart not in ("ambiguous", "grazing")
            assert event.chart == z["chart"]
            if b.stratum == 0:
                expected = "rear" if draw == 6 else "side_first" if draw % 2 else "front_first"
                assert z["chart"] == expected
