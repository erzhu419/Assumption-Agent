"""Independent replay, upstream-only reconstruction and per-attempt accounting."""
from __future__ import annotations

import copy
from dataclasses import replace
import math
from time import monotonic, process_time

import numpy as np
import pytest
import shapely

from hegel_drive_tm import geometry, kinematics, panel_a, solvers, verifier
from hegel_drive_tm.policies import observe
from hegel_drive_tm.scenarios import CAR, EGO, Plan, nominal, reference
from hegel_drive_tm.verifier import Status, counts, verify


@pytest.mark.parametrize("kind", range(4))
def test_blind_inverse_and_unpolished_ablation(kind):
    block = panel_a.fixture(kind, 0)
    z, private, rejected, calls = panel_a.plant(block, np.random.default_rng(120+kind))
    assert calls["geometry"] > 0 and all(i > 0 for i in rejected.values())
    assert set(z) == {"tau", "states", "yaw", "point", "pair", "chart",
                      "normal", "features", "branch", "family"}
    public = copy.deepcopy(z)
    a = solvers.inverse_attempt(block, z, False)
    t = solvers.inverse_attempt(block, z)
    assert a["seed"] == t["seed"] == a["eta"]
    assert a["steps"] == [] and 1 <= len(t["steps"]) <= 4
    assert z == public
    for attempt in (a,t):
        assert all(lo <= x <= hi for x,(lo,hi) in zip(attempt["eta"], block.box))
    assert t["status"] == Status.VERIFIED
    assert verifier.audit_witness(block, t["eta"], t["witness"], counts(), z).status == Status.VERIFIED
    assert verify(block, private, public).status == Status.VERIFIED


@pytest.mark.parametrize("field", ["eta", "reset", "controls", "trace", "event"])
def test_serialized_witness_tamper(field):
    block = panel_a.fixture(3, 1)
    eta = [0., 6.5, 2.3, 3.6, 0.]
    hit = verify(block,eta)
    assert hit.status == Status.VERIFIED
    w = solvers._witness(block,eta,hit)
    if field == "event":
        w[field]["chart"] = "rear"
    elif field == "eta":
        w[field][0] += .02
    elif field == "reset":
        w[field][0][0] += .02
    else:
        w[field][0][5][0] += .02
    assert verifier.audit_witness(block,eta,w,counts()).status == Status.REPLAY_MISMATCH


def test_independent_verifier(monkeypatch):
    def forbidden(*args):
        raise AssertionError("solver primitive used during verification")

    block = panel_a.fixture(3, 0)
    for module, names in [(geometry, ("separation","contact","distances","corners")),
                          (kinematics, ("advance","segments","validate","inverse"))]:
        for name in names:
            monkeypatch.setattr(module,name,forbidden)
    monkeypatch.setattr(block.road, "clearance", forbidden)
    r = verify(block,[0., 6.5, 2.3, 3.6, 0.])
    assert r.status == Status.VERIFIED
    assert r.event["d_dot_n"] < -.25
    assert r.event["bracket"][1] - r.event["bracket"][0] <= .0005


@pytest.mark.parametrize("speed,a,k,kind", [
    (16.01,0.,0.,3), (-.01,0.,0.,3), (8.,0.,.13,3), (1.,0.,.221,3),
    (1.,3.51,0.,3), (1.,-6.01,0.,3), (4.51,0.,0.,1), (0.,4.1,0.,1)])
def test_independent_dynamics(speed,a,k,kind):
    b = panel_a.fixture(kind, 0)
    plan = reference(b, nominal(b))
    plan.reset[1,3] = speed
    plan.commands[1,0] = [a,k]
    result = verifier.check(b,plan,counts(),duration=.1)
    assert result.status == Status.CONSTRAINT_VIOLATION and result.violation


@pytest.mark.parametrize("cmd", [(1.21,0.),(0.,.051)])
def test_independent_rate_checks(cmd):
    block = panel_a.fixture(0, 1)
    plan = reference(block, nominal(block))
    plan.commands[0,1] = cmd
    assert verifier.check(block,plan,counts(),duration=.2).violation


def test_exact_swept_hole_and_tiny_positive_gap():
    b = panel_a.fixture(0,1)
    # A hole can be under the box even when every corner is in the polygon.
    road = copy.copy(b.road)
    road.area = road.area.difference(shapely.box(.001,.001,.002,.002))
    plan = Plan(np.array([[0.,0.,0.,0.]]), np.zeros((1,100,2)), (EGO,))
    assert all(road.area.covers(shapely.Point(p)) for p in verifier.vertices(plan.reset[0],EGO))
    assert verifier.check(replace(b,road=road),plan,counts(),duration=.1).offroad
    gap = EGO.length/2+EGO.offset+CAR.length/2-CAR.offset + 1e-6
    p = Plan(np.array([[0.,0.,0.,1.],[gap,0.,0.,1.]]), np.zeros((2,100,2)), (EGO,CAR))
    assert verifier.check(b,p,counts(),duration=.1).status == Status.VERIFIED


def test_failure_semantics_and_cpu_caps():
    b = panel_a.fixture(1,0)
    z, *_ = panel_a.plant(b,np.random.default_rng(7))
    assert solvers.inverse_attempt(b,z,start=process_time()-.1)["status"] == Status.BUDGET_EXHAUSTED
    assert solvers.inverse_attempt(b,dict(z,tau=math.nan))["status"] == Status.NUMERIC_UNKNOWN
    assert solvers.inverse_attempt(b,dict(z,family="unknown"))["status"] == Status.UNSUPPORTED_MODE
    assert verify(b,[0.,1.,0.,0.]).status == Status.CONSTRAINT_VIOLATION
    assert {v.value for v in Status} == {
        "VERIFIED","PROVED_EMPTY","BUDGET_EXHAUSTED","UNSUPPORTED_MODE","EVENT_MISS",
        "PREFIX_MISMATCH","REPLAY_MISMATCH","CONSTRAINT_VIOLATION","NUMERIC_UNKNOWN"}


@pytest.mark.parametrize("kind", (1,2))
def test_crossing_occlusion_at_reset(kind):
    b = panel_a.fixture(kind, 1)
    for idx in (0,1):
        eta = nominal(b)
        eta[0] = b.box[0][idx]
        p = reference(b,eta)
        tracks = observe([kinematics.State(*x) for x in p.reset],p.bodies,p.ped)
        assert len(tracks) == 1 and tracks[0].length == p.bodies[p.static].length


@pytest.mark.parametrize("kind", range(4))
def test_attempt_timing_with_refined_audit(kind):
    # The CLI pins the full measurement to one core. Keep scheduler noise in
    # this small CI sample out of the locked 500-attempt GO test.
    row = panel_a._stratum(kind, 8, monotonic()+30.)
    assert row["attempted"] == 8
    assert row["invalid_emits"] == row["false_proved_empty"] == 0
    assert row["verified"] >= 7 and row["audit_cpu_s"] > 0
    t = row["timing"]
    assert 0 < t["p50_ms"] <= t["p95_ms"] <= t["p99_ms"] <= t["max_ms"]
    assert t["mean_ms"] < 50.
    assert sum(row["statuses"].values()) == len(row["ledger"])


def test_paired_terminal_stream_and_forward_budget():
    b = panel_a.fixture(0, 1)
    results = {arm:solvers.search(b,arm) for arm in ("R0","T","U","F")}
    for log in results.values():
        assert 1 <= len(log["attempts"]) <= 8 and log["cpu_s"] <= .5
        assert all(attempt["status"] != Status.VERIFIED for attempt in log["attempts"][:-1])
        assert all(log["calls"][k] == sum(a["calls"][k] for a in log["attempts"])
                   for k in ("dynamics","geometry"))
    for r,t in zip(results["R0"]["attempts"],results["T"]["attempts"]):
        assert r["query"] == t["query"] and r.get("seed") == t.get("seed")
    assert not any(a["restart"] for a in results["F"]["attempts"][:2])
    with pytest.raises(ValueError):
        solvers.search(b,"extra")



@pytest.mark.parametrize("kind", (0, 3))
def test_eight_regular_merge_charts_share_only_the_unpolished_seed(kind):
    for i in range(4):
        block = panel_a.fixture(kind, i)
        for draw in range(8):
            z = solvers.terminal(block, draw, counts())
            assert solvers.terminal(block, draw, counts()) == z
            expected = "rear" if draw == 6 else "side_first" if draw % 2 else "front_first"
            assert z["chart"] == expected
            raw = solvers.inverse_attempt(block, z, False)
            polished = solvers.inverse_attempt(block, z, True)
            assert raw["eta"] == raw["seed"] == polished["seed"]
            assert raw["steps"] == [] and 1 <= len(polished["steps"]) <= 4
            assert polished["status"] == Status.VERIFIED
            assert polished["achieved"]["d_dot_n"] < -.25
            assert polished["cpu_s"] <= .05


@pytest.mark.parametrize("index", range(4))
def test_curved_adjacent_prefix_and_quintic_displacement(index):
    block = panel_a.fixture(3, index)
    # Even the earliest request must leave the curved prefix untouched.
    plan = reference(block, [0., block.speed, 1.4, 3.6, 0.])
    trace = verifier.integrate(plan, 6., .01, counts())[1]
    assert abs(trace[200, 2] - trace[0, 2]) > .15
    for tick in range(0, 601, 10):
        u = min(1., max(0., (tick*.01 - 2.)/3.6))
        expected = block.side * 3.4 * (1 - u**3*(10 - 15*u + 6*u*u))
        d = block.road.project(*trace[tick, :2])[1]
        assert d == pytest.approx(expected, abs=.005)
    assert verify(block, [0., block.speed, 1.4, 3.6, 0.]).status == Status.VERIFIED


def test_broad_driving_domains_and_cross_street_runout():
    from hegel_drive_tm.scenarios import bounds, lawful

    for kind in (0, 3):
        assert bounds(kind, 9., 3.4) == (
            (-18., 32.), (5., 12.), (1.4, 4.2), (2.2, 4.2), (-.6, .6))
        assert bounds(kind, 5., 3.4)[1] == (3.5, 8.)
    assert bounds(1, 9., 4.) == ((4.4, 9.5), (1., 4.), (.5, 4.5), (1.5, 4.))
    block = panel_a.fixture(2, 0)
    assert block.box == ((6.5, 24.), (2., 7.5), (-.5, .5))
    for eta in ([6.5, 7.5, .5], [24., 2., -.5], [21., 2.5, 0.]):
        plan = reference(block, eta)
        np.testing.assert_array_equal(plan.commands[1, :, 0], eta[2])
        trace = verifier.integrate(plan, 10., .01, counts())
        assert shapely.covers(lawful(block), shapely.polygons(verifier.vertices(trace[1], CAR))).all()
        assert verifier.Sweep(plan, trace, .01, counts()).contained(block, 10.)
