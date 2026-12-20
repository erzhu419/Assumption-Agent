"""Verifier acceptance margins and independent first-hit window checks."""
from __future__ import annotations

import json
import math

import pytest

from hegel_drive_tm import allowlist, geometry, panel_a, solvers, verifier
from hegel_drive_tm.blocks import Block
from hegel_drive_tm.kinematics import Control, State
from hegel_drive_tm.road import Road
from hegel_drive_tm.scenarios import CAR, EGO, bounds, reference
from hegel_drive_tm.verifier import Status, verify


def _crossing(t):
    # Ego and the perpendicular vehicle already overlap in x at 2.3 s.
    # The latter's front reaches ego's side at exactly t.
    v = 2.5
    block = Block("window", "test", 2, Road.synthetic(), 0., v, 1, 6., False,
                  ((6.5, 24.), (2., 7.5), (-.5, .5)))
    return block, [EGO.width/2 + CAR.offset + CAR.length/2 + v*t, v, 0.]


def test_query_just_below_first_hit_window_is_feasible():
    block, eta = _crossing(2.300)
    # Exact closed-form side contact. A one-microsecond later witness puts
    # the entire replay bracket inside the window even at coarse resolution.
    x = block.speed * 2.300
    y = eta[0] - x
    cross_x = block.speed * 4
    touch_x = (cross_x - CAR.width/2 + x + EGO.length/2 + EGO.offset)/2
    z = dict(tau=2.299, pair=[0, 1], chart="side_first", yaw=[0., 0.],
             states=[[x, 0., 0., block.speed], [cross_x, y, -math.pi/2, eta[1]]],
             point=[touch_x, EGO.width/2])
    _, nearby = _crossing(2.300001)
    assert verify(block, nearby, z).status == Status.VERIFIED
    assert solvers.impossibility(block, z) is None
    assert solvers.inverse_attempt(block, z)["status"] != Status.PROVED_EMPTY


@pytest.mark.parametrize("kind,quantity,lo,hi", [
    (0, "first_hit_s", 2.3 - .002 - 1e-9, 5.5 + .002 + 1e-9),
    (0, "speed_0", -.02 - 1e-9, 16. + .02 + 1e-9),
    (1, "speed_1", -.02 - 1e-9, 4.5 + .02 + 1e-9),
    (2, "speed_1", -.02 - 1e-9, 16. + .02 + 1e-9),
    (0, "ego_displacement_m", 0., (3. + .002)*9. + .02*math.sqrt(2) + 1e-6),
])
def test_empty_proof_includes_full_residual_and_roundoff(kind, quantity, lo, hi):
    b = Block("proof", "test", kind, Road.synthetic(), 0., 9., 1, 4., False,
              bounds(kind, 9., 4.))
    for edge, direction in ((lo, -math.inf), (hi, math.inf)):
        if quantity == "ego_displacement_m" and edge == 0.:
            continue
        z = dict(tau=3., states=[[0., 0., 0., 9.], [1., 0., 0., 3.]],
                 pair=[0, 1], chart="front_first", yaw=[0., 0.], point=[0., 0.])
        if quantity == "first_hit_s":
            row, key = z, "tau"
        elif quantity.startswith("speed"):
            row, key = z["states"][int(quantity[-1])], 3
        else:
            row, key = z["states"][0], 0
        row[key] = edge
        assert solvers.impossibility(b, z) is None
        row[key] = math.nextafter(edge, direction)
        result = solvers.inverse_attempt(b, z)
        assert result["status"] == Status.PROVED_EMPTY
        assert result["proof"] == dict(quantity=quantity, outer=[lo, hi], requested=row[key])
        assert row[key] < lo or row[key] > hi


def test_pre_window_hit_is_resolved_inside_the_coarse_bracket():
    t = 2.29995
    result = verify(*_crossing(t))
    assert result.status == Status.EVENT_MISS
    lo, hi = result.event["bracket"]
    assert lo <= t <= hi < 2.3
    assert hi - lo <= 1e-6


def test_coarse_upper_endpoint_cannot_mask_a_terminal_time_mismatch():
    block, eta = _crossing(2.31504)
    coarse = verify(block, eta).event
    fine = verify(block, eta, refined=True).event
    # Coarse tau differs by 1.977 ms, refined tau by 2.05 ms.
    z = dict(fine, tau=fine["tau"] + .00205)
    assert abs(coarse["tau"] - z["tau"]) < verifier.TOLERANCES["tau"]
    assert verifier.residual(coarse, z)["tau"] > verifier.TOLERANCES["tau"]
    for refined in (False, True):
        assert verify(block, eta, z, refined=refined).status == Status.REPLAY_MISMATCH


@pytest.mark.parametrize("refined", [False, True])
def test_unresolved_first_hit_window_is_unknown(refined):
    result = verify(*_crossing(2.2999999), refined=refined)
    assert result.status == Status.NUMERIC_UNKNOWN
    lo, hi = result.event["bracket"]
    assert lo < 2.3 <= hi and hi - lo <= 1e-6


def test_upper_window_edge_cannot_certify_a_straddling_bracket(monkeypatch):
    # A 5.5 s replay normally truncates at this edge. Guard against a
    # future horizon extension handing the verifier a straddling bracket.
    hit = verify(*_crossing(2.31))
    hit.event.update(tau=5.5000001, bracket=[5.4999999, 5.5000001])
    monkeypatch.setattr(verifier, "check", lambda *args, **kwargs: hit)
    assert verify(*_crossing(2.31)).status == Status.NUMERIC_UNKNOWN


def test_audited_r0_time_false_acceptance():
    # Reconstruct the exact second R0 proposal of record 61 from the sealed
    # input. The test survives removal of the superseded receipt and seeds.
    token = "f2ea3057a1525ac1"
    root = next(r for r in allowlist.load_roots() if r["token"] == token)
    block = Block(token, root["parent_trip"], 0, Road.from_root(root), 5., 9., 1, 3.4,
                  True, bounds(0, 9., 3.4))
    eta = [-3.2318514485437855, 9.529655795486509, 2.9922569268909642, 3.600122410457442, 0.]
    query = dict(tau=4.282388934599771, branch=token, pair=[0, 1], chart="side_first",
                 family="committed-v1", features=["left", "front_right"],
                 normal=[-.03868892210512524, .9992513033798572],
                 point=[45.370853405824704, 5.9178006353500265],
                 states=[[43.307156678745734, 4.688538088713532, .03869858041938505, 9.],
                         [42.0957150976663, 7.199779208662896, -.11432345859777057, eta[1]]],
                 yaw=[-.039439999999999684, -.15520114086365305])
    original = verify(block, eta, refined=True)
    assert original.status == Status.VERIFIED
    event = original.event
    assert (query["tau"] - event["tau"]) * 1000 == pytest.approx(1.993427)
    assert verifier.residual(event, query)["tau"] == query["tau"] - event["bracket"][0]
    tight = verifier.check(block, reference(block, eta), verifier.counts(),
                           duration=5.5, dt=.005, tol=1e-9).event
    assert (query["tau"] - tight["tau"]) * 1000 == pytest.approx(2.007487, abs=1e-6)
    assert verify(block, eta, dict(query, tau=tight["tau"])).status == Status.VERIFIED
    witness = solvers._witness(block, eta, original)
    for result in (verify(block, eta, query),
                   verifier.audit_witness(block, eta, witness, verifier.counts(), query)):
        assert result.status == Status.REPLAY_MISMATCH
        lo, hi = result.event["bracket"]
        assert lo <= tight["tau"] <= hi and hi - lo <= 1e-6
        errors = verifier.residual(result.event, query)
        assert [k for k, v in errors.items() if v > verifier.TOLERANCES[k]] == ["tau"]


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("error,expected", [(.001998, Status.VERIFIED),
                                            (.002, Status.REPLAY_MISMATCH),
                                            (.002002, Status.REPLAY_MISMATCH)])
def test_time_straddle_refines_both_sides_and_rejects_unresolved(sign, error, expected):
    t = 2.31505
    block, eta = _crossing(t)
    event = verify(block, eta, refined=True).event
    query = dict(event, tau=t + sign * error)
    assert verifier._straddles_tau(*event["bracket"], query["tau"])
    result = verify(block, eta, query)
    lo, hi = result.event["bracket"]
    assert lo <= t <= hi and hi - lo <= 1e-6
    assert result.status == expected


def test_time_refinement_honors_attempt_deadline(monkeypatch):
    block, eta = _crossing(2.31505)
    query = dict(verify(block, eta, refined=True).event, tau=2.317048)
    straddles = verifier._straddles_tau
    clock = 0.

    def expire_at_refinement(lo, hi, target):
        nonlocal clock
        if straddles(lo, hi, target):
            clock = 1.
            return True
        return False

    monkeypatch.setattr(verifier, "_straddles_tau", expire_at_refinement)
    monkeypatch.setattr(verifier, "process_time", lambda: clock)
    assert verify(block, eta, query, deadline=1.).status == Status.BUDGET_EXHAUSTED


def test_serialized_bracket_must_also_meet_time_tolerance():
    block, eta = _crossing(2.31505)
    query = dict(verify(block, eta, refined=True).event, tau=2.317048)
    result = verify(block, eta, query)
    assert result.status == Status.VERIFIED
    witness = solvers._witness(block, eta, result)
    assert verifier.audit_witness(block, eta, witness, verifier.counts(), query).status == Status.VERIFIED
    witness["event"]["bracket"][0] -= .0001
    audit = verifier.audit_witness(block, eta, witness, verifier.counts(), query)
    assert audit.status == Status.REPLAY_MISMATCH


def test_state_drift_across_bracket_cannot_be_hidden_by_upper_endpoint():
    block, eta = _crossing(2.31504)
    event = verify(block, eta, refined=True).event
    lo, hi = event["bracket"]
    states = [list(row) for row in event["states"]]
    states[0][0] += .02 - block.speed * (hi - lo) / 2
    assert states[0][0] - block.speed * hi < .02 < states[0][0] - block.speed * lo
    query = dict(event, states=states)
    assert verifier.residual(event, query)["position"] > .02
    assert verify(block, eta, query).status == Status.REPLAY_MISMATCH


@pytest.mark.parametrize("component", ["heading", "speed", "yaw"])
def test_curved_accelerating_state_residual_includes_drift(component):
    block, eta = panel_a.fixture(3, 1), [0., 6.5, 2.3, 3.6, .1]
    event = verify(block, eta, refined=True).event
    query = json.loads(json.dumps(event))
    # Ego heading is decreasing. Peer speed and yaw rate are increasing.
    # In each case only the upper endpoint lies inside tolerance.
    inside = verifier.TOLERANCES[component] - 1e-9
    if component == "heading":
        query["states"][0][2] -= inside
    elif component == "speed":
        query["states"][1][3] += inside
    else:
        query["yaw"][1] += inside
    assert verifier.residual(event, query)[component] > verifier.TOLERANCES[component]
    assert verify(block, eta, query).status == Status.REPLAY_MISMATCH


@pytest.mark.parametrize("refined", [False, True])
def test_braking_crossing_straddles_grazing_speed(refined):
    # At 3.7 s the peer is closing at .250005 m/s, but only .249995 m/s at contact.
    block, eta = panel_a.fixture(2, 1), [8.8960235, 2.100005, -0.5]
    result = verify(block, eta, refined=refined)
    assert result.status == Status.UNSUPPORTED_MODE
    assert result.event["chart"] == "grazing"
    lo, hi = result.event["bracket"]
    assert lo <= 3.700020 <= hi and hi - lo <= geometry.CORNER_TOL_S
    # The braking peer's speed at hi gives the less negative normal velocity.
    assert result.event["d_dot_n"] == pytest.approx(-result.event["states"][1][3], abs=1e-12)


@pytest.mark.parametrize("offset,chart,status", [
    (17.7205, "ambiguous", Status.UNSUPPORTED_MODE),
    (17.720499, "front_first", Status.VERIFIED),
    (17.720501, "side_first", Status.VERIFIED),
])
def test_corner_and_one_micrometre_offsets(offset, chart, status):
    block, eta = panel_a.fixture(2, 1), [offset, 4., 0.]
    plan = reference(block, eta)
    actors = {i: geometry.Motion(State(*row), body, Control(0., 0.))
              for i, (row, body) in enumerate(zip(plan.reset, plan.bodies))}
    fast = geometry.first_contact(actors, 3.5)
    assert fast.contact.chart == chart
    assert fast.hi - fast.lo <= 1e-5
    for refined in (False, True):
        result = verify(block, eta, refined=refined)
        assert result.status == status
        assert result.event["chart"] == chart
        assert result.event["features"] == list(fast.contact.features)
        lo, hi = result.event["bracket"]
        assert lo <= fast.hi and hi >= fast.lo and hi - lo <= 1e-5
        before = [geometry.advance(m.state, m.control, lo) for m in actors.values()]
        assert geometry.separation(before[0], EGO, before[1], CAR) >= 0.


def test_query_requires_matching_normal_and_features():
    block, eta = panel_a.fixture(2, 1), [17., 4., 0.]
    event = verify(block, eta).event
    assert event["normal"] == [1., 0.] and event["features"] == ["front", "left"]
    query = dict(event, features=tuple(event["features"]))
    assert verify(block, eta, query).status == Status.VERIFIED
    for fields in (dict(normal=(-1., 0.)), dict(normal=(math.cos(.011), math.sin(.011))),
                   dict(features=("front", "right"))):
        assert verify(block, eta, dict(query, **fields)).status == Status.REPLAY_MISMATCH


@pytest.mark.parametrize("tampering", [
    dict(normal=(0., 1.)), dict(normal=(1.001, 0.)), dict(normal=(math.cos(.006), math.sin(.006))),
    dict(d_dot_n=-999.), dict(d_dot_n=-6.94), dict(features=["front", "right"]),
])
def test_refined_audit_rejects_tampered_serialized_chart(tampering):
    block, eta = panel_a.fixture(2, 1), [17., 4., 0.]
    witness = json.loads(json.dumps(solvers._witness(block, eta, verify(block, eta))))
    assert verifier.audit_witness(block, eta, witness, verifier.counts()).status == Status.VERIFIED
    witness["event"].update(tampering)
    assert verifier.audit_witness(block, eta, witness, verifier.counts()).status == Status.REPLAY_MISMATCH


@pytest.mark.parametrize("bracket", [
    [3.292994, 3.292995],  # Overlaps the refined bracket, ends before contact.
    [3.293001, 3.293002],  # Overlaps it but starts after contact.
    [3.29301, 3.292999], [3.2927, 3.2933],
])
def test_serialized_interval_must_contain_first_contact(bracket):
    block, eta = panel_a.fixture(2, 1), [17., 4., 0.]
    witness = solvers._witness(block, eta, verify(block, eta))
    exact = 4. - (4.049 + .9) / 7.
    assert exact == pytest.approx(3.293)
    assert verifier.audit_witness(block, eta, witness, verifier.counts()).status == Status.VERIFIED
    witness["event"].update(bracket=bracket, tau=bracket[1])
    assert verifier.audit_witness(block, eta, witness, verifier.counts()).status == Status.REPLAY_MISMATCH


@pytest.mark.parametrize("field", [
    "pair", "tau", "bracket", "states", "yaw", "point", "normal", "d_dot_n",
    "chart", "features", "tie",
])
def test_serialized_event_requires_every_field(field):
    block, eta = panel_a.fixture(2, 1), [17., 4., 0.]
    witness = solvers._witness(block, eta, verify(block, eta))
    del witness["event"][field]
    assert verifier.audit_witness(block, eta, witness, verifier.counts()).status == Status.REPLAY_MISMATCH


def test_narrower_true_bracket_with_both_endpoints_inside_refined_replay():
    block, eta = panel_a.fixture(2, 1), [17., 4., 0.]
    witness = solvers._witness(block, eta, verify(block, eta))
    witness["event"].update(bracket=[3.292999, 3.293001], tau=3.293001)
    assert verifier.audit_witness(block, eta, witness, verifier.counts()).status == Status.VERIFIED
    witness["event"]["tau"] += 1e-9
    assert verifier.audit_witness(block, eta, witness, verifier.counts()).status == Status.REPLAY_MISMATCH


# Cover both JSON-shaped input and in-memory inputs that a JSON decoder cannot
# produce. Alter one scalar at a time to catch coercions (in particular False
# comparing equal to a genuine zero).
@pytest.fixture(scope="module")
def regular_certificate():
    block, eta = panel_a.fixture(2, 1), [17., 4., 0.]
    witness = solvers._witness(block, eta, verify(block, eta))
    return block, eta, json.dumps(witness)


_TERMINAL_PATHS = [
    ("tau",), ("d_dot_n",),
    *((field, i) for field in ("point", "normal", "yaw", "bracket") for i in range(2)),
    *(("states", i, j) for i in range(2) for j in range(4)),
    *(("drift", k) for k in ("position", "heading", "speed", "yaw", "point")),
]
_INVALID = (math.nan, math.inf, -math.inf, False, True, "0", None, object(), 10**500, [0.])


def _mutate(row, path, value):
    for key in path[:-1]:
        row = row[key]
    row[path[-1]] = value


@pytest.mark.parametrize("path", _TERMINAL_PATHS)
def test_bad_terminal_numeric_fields(regular_certificate, path):
    b, eta, raw = regular_certificate
    original = json.loads(raw)
    for value in _INVALID:
        witness = json.loads(raw)
        z = witness["event"]
        _mutate(z, path, value)
        for a, c in ((original["event"], z), (z, original["event"])):
            with pytest.raises(ValueError):
                verifier.residual(a, c)
        assert verify(b, eta, z).status == Status.REPLAY_MISMATCH
        for w, q in ((witness, None), (original, z)):
            audit = verifier.audit_witness(b, eta, w, verifier.counts(), q)
            assert audit.status == Status.REPLAY_MISMATCH


@pytest.mark.parametrize("path", [
    ("trace_dt",), *(("eta", i) for i in range(3)),
    *(("reset", 1, i) for i in range(4)),
    *(("trace", 0, 1, i) for i in range(4)),
    *(("controls", 1, 2, i) for i in range(2)),
])
def test_bad_witness_numeric_fields(regular_certificate, path):
    b, eta, raw = regular_certificate
    for value in _INVALID:
        w = json.loads(raw)
        _mutate(w, path, value)
        assert verifier.audit_witness(b, eta, w, verifier.counts()).status == Status.REPLAY_MISMATCH
        if path[0] == "eta":
            assert verify(b, w["eta"]).status == Status.CONSTRAINT_VIOLATION
            assert verifier.audit_witness(b, w["eta"], w, verifier.counts()).status == Status.CONSTRAINT_VIOLATION


@pytest.mark.parametrize("field", ["reset", "controls", "trace", "eta", "states", "yaw",
                                   "point", "normal", "bracket", "drift"])
def test_bad_container_or_missing_dimension(regular_certificate, field):
    import numpy as np

    b, eta, raw = regular_certificate
    for malformed in ([], [[0., 1.], [2.]], None, np.array([0, 1], dtype=object)):
        w = json.loads(raw)
        parent = w if field in w else w["event"]
        parent[field] = malformed
        assert verifier.audit_witness(b, eta, w, verifier.counts()).status == Status.REPLAY_MISMATCH
        if parent is w["event"]:
            assert verify(b, eta, parent).status == Status.REPLAY_MISMATCH


def test_submitted_plan_and_overflow(regular_certificate):
    import numpy as np

    b, eta, raw = regular_certificate
    for attr in ("reset", "commands"):
        for bad in _INVALID:
            plan = reference(b, eta)
            values = getattr(plan, attr).tolist()
            _mutate(values, (0, 1) if attr == "reset" else (0, 0, 0), bad)
            setattr(plan, attr, values)
            assert verify(b, eta, submitted=plan).status == Status.REPLAY_MISMATCH
    event, query = (json.loads(raw)["event"] for _ in range(2))
    event["states"][0][0] = np.finfo(float).max
    query["states"][0][0] = -np.finfo(float).max
    with pytest.raises(ValueError):
        verifier.residual(event, query)
