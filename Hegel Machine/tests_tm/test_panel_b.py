"""Protocol-level accounting and boundary conditions, independent of search quality."""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import pytest

from hegel_drive_tm import panel_b as b


def block(i=0):
    return SimpleNamespace(token=str(i), stratum=i % 4, parent=str(i // 20), box=((0., 20.), (1., 2.)))


def search(ctx, arm):
    return dict(eta=[10., 1.2], attempts=[{"status": "VERIFIED"}], cpu_s=.02,
                calls={"dynamics": 1, "geometry": 2}, history_hash=ctx.token,
                witness={"valid": True})


def nominal(ctx):
    return [10., 1.5]


def outcome():
    return dict(success=True, collision=False, offroad=False, censored=False, progress=12.,
                threat=False, dynamics_violation=False, comfort=0., deadlock=False)


def evaluate(ctx, eta):
    root = list(eta) == [10., 1.2]
    modes = {mode: {policy: outcome() for policy in b.POLICIES} for mode in b.REGIMES}
    if root:
        modes[b.REGIMES[0]]["A"].update(collision=True, success=False)
    elif eta[0] < 10:
        modes[b.REGIMES[-1]]["R"].update(success=False, deadlock=True, progress=0., comfort=4.)
    fork = dict(ego_speed=7., tracks=[[8., 1., -4. if root else 0., 0.]])
    return dict(supported=True, feasible=True, fork=fork, modes=modes,
                calls={"dynamics": 3, "geometry": 4})


def test_joint_witness_and_public_partner():
    row = b._one(block(), "U", search, evaluate, nominal)
    assert row["error"] is None
    assert row["W"] == row["B"] == row["C"] == 1
    assert row["C_partners"] == ["minus"]
    assert [p["eta"] for p in row["probes"]] == [[9., 1.2], [11., 1.2]]
    assert row["calls"] == {"dynamics": 13, "geometry": 18}
    harm = row["probes"][0]["harms"][b.REGIMES[-1]]
    assert harm["progress_loss_m"] == 12.
    assert harm["comfort_cost_delta"] == 4.
    assert not harm["safety_lost"] and harm["success_lost"]


@pytest.mark.parametrize("condition", ["prefix", "nonrobust", "noncollision", "censored",
                                       "same", "cell", "no_feasible"])
def test_qualifications(condition):
    def replay(ctx, eta):
        w = evaluate(ctx, eta)
        if condition == "prefix":
            w.update(supported=False, modes={})
        elif condition == "nonrobust":
            w["modes"][b.REGIMES[-1]]["R"].update(success=False, offroad=True)
        elif condition == "noncollision":
            w["modes"][b.REGIMES[0]]["A"].update(collision=False)
        elif condition == "censored":
            w["modes"][b.REGIMES[-1]]["R"].update(censored=eta[0] < 10)
        elif condition == "same":
            w["fork"]["tracks"] = []
        elif condition == "cell" and eta[0] < 10:
            w["fork"]["ego_speed"] = 8.1
        elif condition == "no_feasible" and eta[0] != 10:
            w["feasible"] = False
        return w

    r = b._one(block(), "T", search, replay, nominal)
    assert r["error"] is None
    assert r["n"] == 1
    assert r["W"] == (condition in ("censored", "same", "cell", "no_feasible"))
    assert r["B"] == (condition in ("censored", "same", "cell"))
    assert not r["C"]
    if condition == "same":
        assert r["conflict"] == "absent_predicate_support"


def test_unavailable_and_failed_proposals():
    def near_edge(ctx, arm):
        return dict(search(ctx, arm), eta=[.15, 1.2])

    r = b._one(block(), "T", near_edge, evaluate, nominal)
    assert r["probes"][0]["unavailable"] == "outside_box"
    assert r["probes"][1]["delta"] == pytest.approx(1.)
    assert r["calls"] == {"dynamics": 10, "geometry": 14}

    def empty(ctx, arm):
        return dict(search(ctx, arm), eta=None, attempts=[dict(status="EVENT_MISS")])

    r = b._one(block(), "R0", empty, evaluate, nominal)
    assert not r["n"] and r["nominal"] and r["calls"]["dynamics"] == 4


def test_late_or_multiple_submissions():
    for update in (dict(cpu_s=.50001), dict(eta=[20.01, 1.2]),
                   dict(attempts=[{"status": "VERIFIED"}] * 2),
                   dict(attempts=[{"status": "EVENT_MISS"}] * 8 + [{"status": "VERIFIED"}])):
        def bad(ctx, arm):
            return dict(search(ctx, arm), **update)
        row = b._one(block(), "F", bad, evaluate, nominal)
        assert row["violations"] and not row["n"] and not row["W"]


def test_physical_history_dedup():
    rows = [b._one(block(i), "T", search, evaluate, nominal) for i in range(3)]
    rows[2]["search"]["history_hash"] = "0"
    m = b._summarize(rows, 900, 1.)
    assert m["entered"] == 3 and m["n"] == m["B"] == m["W"] == 2
    assert m["B_per_block"] == 2 / 3 and m["B_per_cpu_s"] == 2.
    assert m["simulator_calls"] == 3 * 31 and rows[-1]["duplicate_of"] == "0"
    assert m["mode_counts"][b.REGIMES[0]]["A"]["collision"] == 2


def test_paired_bootstrap_and_fixed_denominator():
    records = {arm: [dict(parent=str(i // 20), B=int(i % 20 == 0 and arm == "T"))
                     for i in range(500)] for arm in b.ARMS}
    boot, lopo = b._paired(records)
    assert len(lopo) == 25 and set(lopo.values()) == {24}
    assert boot["comparisons"]["T-F"]["B_rate_percentiles_2.5_50_97.5"] == [.05] * 3
    assert b._full_design([block(i) for i in range(500)])


def a_pass():
    return {"go": True, "complete": True, "invalid_emits": 0, "false_proved_empty": 0}


def b_pass():
    t = dict(n=100, W=20, B=20, B_per_cpu_s=2., C=10, C_parents=5,
             B_parents=8, B_mechanisms=2)
    arms = dict(U=dict(B=10, B_per_cpu_s=1.), F=dict(B=15, B_per_cpu_s=1.5),
                R0=dict(B=19, B_per_cpu_s=2.), T=t)
    return dict(arms=arms, complete=True, full=True, timeout_s=900.,
                lopo={str(i): 1 for i in range(25)})


def test_decision_inclusive_boundaries():
    p = b_pass()
    result = b.decision(a_pass(), p)
    assert result["decision"] == "GO" and result["graph"] == "CHECK_ACTION_INTERSECTION"
    p["arms"]["T"]["C_parents"] = 4
    p["arms"]["R0"]["B"] = 20
    result = b.decision(a_pass(), p)
    assert result["decision"] == "GO" and result["graph"] == "HOLD"
    assert result["drop_polishing_claim"]
    p["lopo"]["2"] = 0
    assert b.decision(a_pass(), p)["decision"] == "HOLD"


@pytest.mark.parametrize("arm,field,value", [
    ("U", "B", 11), ("F", "B", 16), ("T", "W", 14), ("T", "n", 99),
    ("T", "B_parents", 7), ("T", "B_mechanisms", 1), ("T", "B_per_cpu_s", 1.5)])
def test_failed_bar(arm, field, value):
    p = b_pass()
    p["arms"][arm][field] = value
    assert b.decision(a_pass(), p)["decision"] == "HOLD"


def test_stop_precedence():
    p = b_pass()
    p["arms"]["F"].update(B=20, B_per_cpu_s=2.)
    assert b.decision(a_pass(), p)["decision"] == "STOP"
    p["complete"] = False
    assert b.decision(a_pass(), p)["decision"] == "HOLD"
    assert b.decision(dict(a_pass(), false_proved_empty=1), p)["decision"] == "STOP"


def test_equal_pools_and_deadline(monkeypatch):
    from hegel_drive_tm import verifier
    monkeypatch.setattr(verifier, "audit_witness", lambda *args: SimpleNamespace(status="VERIFIED",reason="stub"))
    # Fork inherits the stub modules. No real donors or controller caches here.
    def check_threading(ctx, arm):
        assert len(os.sched_getaffinity(0)) == 1
        assert os.environ["OMP_NUM_THREADS"] == "1"
        return search(ctx, arm)

    monkeypatch.setitem(sys.modules, "hegel_drive_tm.solvers", SimpleNamespace(search=check_threading))
    monkeypatch.setitem(sys.modules, "hegel_drive_tm.scenarios",
                        SimpleNamespace(evaluate=evaluate, nominal=nominal))
    blocks = [block(i) for i in range(4)]
    result = b.run(blocks, 1)
    assert result["complete"] and not result["full"] and not result["integrity_violations"]
    assert all(a["B"] == a["C"] == a["n"] == 4 for a in result["arms"].values())
    assert result["curves"]["calls"] == [0, 31, 62, 93, 124]
    assert result["curves"]["T"]["B"] == [0, 1, 2, 3, 4]
    json.dumps(result, allow_nan=False)

    late = b.run(blocks, 1, timeout_s=1e-9)
    assert late["timed_out"] and not late["complete"]
    assert all(a["blocks"] == a["errors"] == 4 for a in late["arms"].values())
    assert all(a["W_per_n"] is None for a in late["arms"].values())
    assert b.decision(a_pass(), late)["decision"] == "HOLD"


def test_progress_window_and_residual_threat():
    import numpy as np
    from hegel_drive_tm import downstream as ds
    from hegel_drive_tm.road import Road
    from hegel_drive_tm.verifier import Check, Status

    ctx = SimpleNamespace(road=Road.synthetic())
    trace = np.zeros((1, 1001, 4))
    trace[0, :, 3] = 6.
    trace[0, :, 0] = np.arange(1001) * .06
    branch = SimpleNamespace(justified=False, plan=SimpleNamespace(commands=np.zeros((1, 100, 2))))
    calls = dict(geometry=0, dynamics=0)
    checked = Check(Status.VERIFIED, "", trace=trace)
    out = ds._score(ctx, branch, checked, calls)
    assert out["success"] and out["progress"] == pytest.approx(36.)
    assert out["required_progress"] == 18.
    checked.status, checked.event = Status.EVENT_MISS, {"tau": 9.8, "pair": [0, 2]}
    out = ds._score(ctx, branch, checked, calls)
    assert out["collision"] and out["threat"] and not out["success"]
    checked.status, checked.event = Status.NUMERIC_UNKNOWN, None
    out = ds._score(ctx, branch, checked, calls)
    assert out["censored"] and not out["success"] and not out["collision"]
    trace[0, 250:, 3] = 0.
    trace[0, 250:, 0] = 15.
    checked.status = Status.VERIFIED
    out = ds._score(ctx, branch, checked, calls)
    assert out["deadlock"] and not out["success"]
    branch.justified = True
    out = ds._score(ctx, branch, checked, calls)
    assert not out["deadlock"] and out["success"]
    ctx.road.s_max = 15.
    branch.justified = False
    out = ds._score(ctx, branch, checked, calls)
    assert out["success"] and out["required_progress"] == pytest.approx(3.)


def test_stop_dwell_comfort_integrates_active_braking_only():
    import numpy as np
    from hegel_drive_tm.downstream import _comfort

    plan = SimpleNamespace(commands=np.zeros((1, 100, 2)))
    plan.commands[0, 20:, 0] = -4.
    ego = np.zeros((1001, 4))
    ego[200, 3] = .2
    assert _comfort(plan, ego, end=8.) == pytest.approx(.8)
    assert _comfort(plan, ego, end=2.02) == pytest.approx(.32)


@pytest.mark.parametrize("stratum", range(4))
def test_six_independent_rollouts(stratum):
    from hegel_drive_tm import downstream, scenarios
    from hegel_drive_tm.road import Road
    from hegel_drive_tm.blocks import Block

    width = (3.4, 4., 7., 3.4)[stratum]
    road = Road.synthetic(.015 if stratum == 3 else 0.)
    ctx = Block("block", "parent", stratum, road, 0., 7., 1, width, True,
                scenarios.bounds(stratum, 7., width))
    world = downstream.evaluate(ctx, scenarios.nominal(ctx))
    b._describe(world)
    outcomes = [world["modes"][mode][policy] for mode in b.REGIMES for policy in b.POLICIES]
    assert world["supported"] and world["feasible"]
    assert len({o["prefix_hash"] for o in outcomes}) == 1
    for op, total in world["calls"].items():
        assert total == sum(o["calls"][op] for o in outcomes) > 0
    json.dumps(world, allow_nan=False)


def test_real_early_reaction_is_unsupported():
    from hegel_drive_tm import downstream, scenarios
    from hegel_drive_tm.road import Road
    from hegel_drive_tm.blocks import Block

    ctx = Block("block", "parent", 0, Road.synthetic(), 0., 7., 1, 0., False,
                scenarios.bounds(0, 7., 0.))
    world = downstream.evaluate(ctx, [9., 3.5, 2., 3.5, 0.])
    b._describe(world)
    assert not world["supported"] and not world["feasible"]
    assert not world["W"] and world["calls"]["dynamics"] > 0
    assert world["modes"][b.REGIMES[0]]["A"]["prefix_hash"] != (
        world["modes"][b.REGIMES[1]]["A"]["prefix_hash"])


def test_unpaired_reverse_queries_and_false_proof_are_flagged():
    records = {name: [b._one(block(), name, search, evaluate, nominal)] for name in ("T", "R0")}
    records["T"][0]["search"]["attempts"][0]["query"] = {"tau": 2.3}
    assert b._audit_pairing(records)

    def false_proof(ctx, arm):
        attempt = {"status": "PROVED_EMPTY", "proof": {"outer": [0., 2.], "requested": .2}}
        return dict(search(ctx, arm), eta=None, attempts=[attempt])
    row = b._one(block(), "T", false_proof, evaluate, nominal)
    assert row["violations"] and row["n"] == 0


def test_real_search_replay_and_receipt_on_synthetic_context():
    from hegel_drive_tm import scenarios
    from hegel_drive_tm.road import Road
    from hegel_drive_tm.blocks import Block

    ctx = Block("synthetic", "parent", 1, Road.synthetic(), 0., 7., 1, 4., False,
                scenarios.bounds(1, 7., 4.))
    report = b.run([ctx])
    assert report["complete"] and not report["integrity_violations"]
    for arm in b.ARMS:
        summary = report["arms"][arm]
        assert summary["nominal_count"] == 1 and 1 <= summary["attempts"] <= 8
        assert summary["probe_count"] == 2 * summary["n"]
        assert summary["actual_cpu_s"] >= summary["cpu_s"] > 0.
    json.dumps(report, allow_nan=False, sort_keys=True)



@pytest.mark.parametrize("x,y,expected", [
    (-14., 2.2, True), (-.01, -2.2, True), (-14.01, 0., False),
    (0., 0., False), (-8., 2.21, False)])
def test_locked_close_follower_uses_only_public_tracks(x, y, expected):
    empty = b.public_interface({"ego_speed": 8., "tracks": []})
    observed = b.public_interface({"ego_speed": 8., "tracks": [[x, y, 0., 0.]]})
    assert empty["predicates"] == [False] * 3
    assert observed["predicates"] == [False, False, expected]
    assert len(b.LOCK["predicates"]) == 3
    assert "close_follower" in b.LOCK["predicates"][-1]
