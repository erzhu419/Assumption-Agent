"""Independent swept, directional and topological route admission checks."""
from __future__ import annotations

from dataclasses import replace
from math import pi

import numpy as np
import pytest
import shapely

from hegel_drive_tm import allowlist, panel_a, scenarios, verifier
from hegel_drive_tm.kinematics import Body
from hegel_drive_tm.round3 import lane_auth as la


def _check(auth, rows, body=scenarios.EGO):
    return la.check_ego_lane_authorization(auth, np.asarray(rows), body, .05)


def test_index_pins_both_manifests_and_does_not_admit_an_unknown_donor():
    meta = la.manifest()
    geometry = allowlist.manifest()
    assert meta["allowed_parent_trips"] == geometry["allowed_parent_trips"]
    assert meta["geometry_pack_sha256"] == geometry["pack_sha256"]
    index = la.load_pack()
    assert len(index) == meta["n_roots"] == 2267
    token = next(iter(index))
    block = replace(panel_a.fixture(0, 0), token=token, parent=index[token]["parent_trip"])
    auth = la.for_block(block)
    assert not auth.unknown and shapely.is_prepared(auth.union)
    assert all(lane.id in auth.route_lane_ids and lane.baseline.shape[1] == 3
               and shapely.is_prepared(lane.polygon) for lane in auth.lanes)
    unknown = la.for_block(replace(block, token="miss"))
    for missing in (unknown, None, la.LaneAuth(token, [])):
        assert _check(missing, [[0., 0., 0., 7.]]) == (False, "lane_auth_unknown", True)
    with pytest.raises(allowlist.FirewallError):
        la.for_block(replace(block, parent="wrong"))


@pytest.mark.parametrize("field", ["PACK", "MANIFEST"])
def test_index_rejects_redirected_and_modified_inputs(tmp_path, monkeypatch, field):
    path = tmp_path / getattr(la, field).name
    path.symlink_to(getattr(la, field))
    monkeypatch.setattr(la, field, path)
    with pytest.raises(allowlist.FirewallError, match="redirected"):
        la.load_pack(la.PACK)
    path.unlink()
    path.write_bytes(b"invalid")
    with pytest.raises(allowlist.FirewallError, match="hash"):
        la.load_pack(la.PACK)


@pytest.mark.parametrize("kind", range(4))
def test_synthetic_route_covers_ego_and_only_declared_lanes(kind, monkeypatch):
    monkeypatch.setattr(la, "load_pack", lambda: pytest.fail("synthetic used mapped data"))
    block = panel_a.fixture(kind, 1)
    auth = la.for_block(block)
    plan = scenarios.reference(block, scenarios.nominal(block))
    rows = verifier.integrate(plan, 10., .01, verifier.counts())[0, ::5]
    assert _check(auth, rows) == (True, None, False)
    offset = block.width * block.side
    adjacent = [scenarios.pose(block.road, 0., offset)]
    assert _check(auth, adjacent)[0] is (kind in (0, 3))
    wrong = [scenarios.pose(block.road, 0., -offset)]
    assert _check(auth, wrong) == (False, "lane_containment", False)
    rows[:, 2] += pi
    assert _check(auth, rows) == (False, "lane_heading", False)


def _lane(name, left, right, **kwargs):
    line = np.array([[left, 0., 0.], [right, 0., 0.]])
    return la.Lane(name, shapely.box(left, -3., right, 3.), line, **kwargs)


def test_gap_between_safe_samples_fails_swept_check():
    auth = la.LaneAuth("test", [_lane("a", -2., -.01, outgoing_ids=("b",)),
                                 _lane("b", .01, 2.)])
    rows = [[-.2, 0., 0., 8.], [.2, 0., 0., 8.]]
    body = Body(.1, .1)
    assert all(_check(auth, [p], body)[0] for p in rows)
    assert _check(auth, rows, body) == (False, "lane_containment", False)


@pytest.mark.parametrize("permission", [{"left_id": "b"}, {"right_id": "b"},
                                         {"outgoing_ids": ("b",)}, {"roadblock_id": "road"}])
def test_transitions_need_permitted_direction_even_when_straddling(permission):
    a = _lane("a", -3., 0.)
    b = _lane("b", 0., 6., roadblock_id="road")
    rows = np.column_stack((np.linspace(-1.6, .2, 10), np.zeros((10, 2)), np.full(10, 4.)))
    assert _check(la.LaneAuth("test", [a, b]), rows) == (False, "lane_transition", False)
    assert _check(la.LaneAuth("test", [replace(a, **permission), b]), rows)[0]


def test_heading_limit_is_inclusive_and_circular():
    auth = la.LaneAuth("test", [_lane("a", -8., 8.)])
    assert _check(auth, [[0., 0., pi/3, 0.]], Body(.5, .5))[0]
    assert _check(auth, [[0., 0., 2*pi, 0.]], Body(.5, .5))[0]
    assert _check(auth, [[0., 0., pi/3+1e-6, 0.]], Body(.5, .5))[1] == "lane_heading"
