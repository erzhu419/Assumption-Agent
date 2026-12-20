"""Controlled-v1 construction, independent replay and mutation tests."""
from __future__ import annotations

from copy import deepcopy
import json

import numpy as np
import pytest

from hegel_drive_tm import panel_a, verifier
from hegel_drive_tm.round3 import controlled_histories as ch


@pytest.fixture(scope="module", params=range(4))
def controlled_sample(request):
    kind = request.param
    b = panel_a.fixture(kind, 1)
    # Independent, preassigned regular contacts on each synthetic mechanism.
    draws = np.random.default_rng(20261222).uniform(*np.array(b.box).T, size=(4, len(b.box)))
    eta = draws[3 if kind in (0, 3) else 0]
    hit = verifier.verify(b, eta, refined=True)
    assert hit.status == verifier.Status.VERIFIED
    target = ch.controlled_target(b, eta, hit.event)
    diag = {}
    rows = ch.widened_histories(b, target, diag)
    assert 1 <= len(rows) <= 4 and not diag["invalid_witnesses"]
    assert [a["cell_id"] for a in diag["attempts"]] == list(ch.CELL_ORDER[:diag["attempted"]])
    if kind == 2:
        assert len(rows) == 4
    return b, target, rows, diag


def test_controlled_splice_and_selection(controlled_sample):
    b, target, rows, diag = controlled_sample
    j = target["j"]
    assert .1*j < target["target_z"]["tau"] <= .1*(j+1)
    assert "eta" not in target
    paths = []
    for row in rows:
        witness = json.loads(json.dumps(row["witness"], allow_nan=False))
        audit = ch.audit_controlled_witness(b, target, witness)
        assert audit.status == verifier.Status.VERIFIED
        plan = ch.controlled_plan(b, witness)
        assert np.array_equal(plan.commands[1, j:], target["suffix_commands"])
        assert np.allclose(audit.trace[1, j*20], target["x_j_star"], atol=1e-5, rtol=0.)
        assert audit.event["pair"] == [0, 1] and not audit.event["tie"]
        centers = ch._centers(audit, plan, j)
        for other in paths:
            margins = ch.physical_separation(other, centers)
            assert margins["position_m"] >= .25 or margins["speed_mps"] >= .30
        paths.append(centers)
        cell = next(a for a in diag["attempts"] if a["cell_id"] == row["cell_id"])
        assert len(cell["starts"]) == 2
        best = min((a["objective"], i) for i, a in enumerate(cell["starts"])
                   if a.get("verification") == verifier.Status.VERIFIED)
        assert best == (row["objective"], cell["selected"])
        changes = np.diff(plan.commands[1, :j+1], axis=0)
        expected = np.sum((changes[:, 0]/1.2)**2 + (changes[:, 1]/.05)**2)
        assert row["objective"] == pytest.approx(expected)


def test_controlled_cell_law(controlled_sample):
    b, target, rows, _ = controlled_sample
    j = target["j"]
    for row in rows:
        plan = ch.controlled_plan(b, row["witness"])
        a, k = plan.commands[1].T
        cell = ch._cell(b.stratum, j, row["cell_id"])
        if b.stratum == 2:
            assert not k.any()
            assert cell[0] <= a[:j].mean() <= cell[1]
        elif b.stratum == 1:
            assert not k.any() and not a[:cell].any() and a[cell] >= .1
            assert (a >= 0.).all() and plan.reset[1, 3] == 0.
            assert abs(np.diff(a)).max() <= 1.2 + 1e-10
        else:
            assert 2.2 <= target["completion_s"] - .1*cell <= 4.2
            curvature = b.road.lut[0, 3]
            follow = curvature/(1.-curvature*b.width*b.side)
            assert np.allclose(k[:cell], follow, atol=1e-9, rtol=0.)
            v = plan.reset[1, 3]+.1*a[:cell].sum()
            assert -b.side*(k[cell]-follow)*v*v >= .05


def test_controlled_tampering(controlled_sample):
    b, target, rows, _ = controlled_sample
    original = rows[0]["witness"]
    for path, value in [
            (("suffix_hash",), ""), (("common_input_hash",), ""),
            (("family",), "committed-v1"), (("x_j_star", 0), 1.e6),
            (("j",), True), (("cell_id",), False), (("initial_offset",), -100.),
            (("reset", 0), 1.e6), (("reset", 3), "1.0"),
            (("suffix_commands", -1, 0), 4.), (("pre_controls", -1, 0), 100.),
            (("pre_controls", 0, 1), .01), (("pre_controls", 0), [0.]),
            (("pre_controls", 0, 0), float("nan")), (("target_z", "yaw", 1), 4.),
            (("event", "states"), [[0.]*4, [0., 0., float("nan"), 0.]]),
            (("event", "chart"), "wrong"), (("event", "features"), ["x", "y"]),
            (("event", "normal"), [0., 0.]), (("event", "tie"), True),
            (("event", "bracket"), [0., .0001]), (("event", "pair"), [1, 0])]:
        w = deepcopy(original)
        parent = w
        for name in path[:-1]:
            parent = parent[name]
        parent[path[-1]] = value
        assert ch.audit_controlled_witness(b, target, w).status != verifier.Status.VERIFIED, path


def test_splice_checked_even_with_rebound_public_state(controlled_sample):
    b, original, rows, _ = controlled_sample
    target, w = deepcopy(original), deepcopy(rows[0]["witness"])
    target["x_j_star"][0] += .0001
    w.update(target)
    result = ch.verify_controlled(b, target, w)
    assert result.status == verifier.Status.CONSTRAINT_VIOLATION and result.reason == "splice residual"


def test_onset_tick_intersection_and_ties():
    assert ch._cell(0, 47, 0) == 16
    assert ch._cell(1, 50, 0) == 7
    assert ch._cell(3, 28, 7) == 27
    with pytest.raises(ValueError):
        ch._cell(3, 26, 2)
    assert ch._cell(2, 40, 0) == (-.5, -.375)


def test_controlled_support_slew_and_normal_are_independently_rechecked(controlled_sample):
    b, target, rows, _ = controlled_sample
    w = deepcopy(rows[0]["witness"])
    w["initial_offset"] = b.box[0][1] + .1
    w["reset"] = list(ch._reset(b, w["initial_offset"], w["reset"][3]))
    assert ch.verify_controlled(b, target, w).reason == "reset outside support"
    w = deepcopy(rows[0]["witness"])
    w["pre_controls"][1][0] = 3.5 if w["pre_controls"][0][0] < 2. else -4.
    result = ch.verify_controlled(b, target, w)
    assert result.status == verifier.Status.CONSTRAINT_VIOLATION
    assert "acceleration rate" in result.reason
    w, z = deepcopy(rows[0]["witness"]), deepcopy(target)
    del z["target_z"]["normal"]
    w.update(z)
    assert ch.verify_controlled(b, z, w).status != verifier.Status.VERIFIED
    delinquent = deepcopy(target)
    del delinquent["suffix_commands"]
    assert ch.verify_controlled(b, delinquent, rows[0]["witness"]).status != verifier.Status.VERIFIED


def test_shooting_has_independent_knot_and_two_public_initializations(controlled_sample):
    b, target, rows, _ = controlled_sample
    problem = ch._problem(b, target, rows[0]["cell_id"])
    speeds = [sum(b.box[1])/2., np.clip(target["x_j_star"][3], *b.box[1])]
    first, second = (problem.start(v) for v in speeds)
    assert not np.array_equal(first, second)
    # Perturb only the free knot's speed. Both continuity and terminal
    # defects must respond independently, with opposite signs.
    altered = first.copy()
    altered[-1] += .02
    _, eq, _ = problem.evaluate(np.stack((first, altered)))
    half = eq.shape[1] // 2
    assert eq[1, half-1] - eq[0, half-1] == pytest.approx(-.02)
    assert eq[1, -1] - eq[0, -1] == pytest.approx(.02)


# End of controlled-v1 tests.


def test_first_verified_shared_pool_exact_nested_selectors(monkeypatch):
    from hegel_drive_tm.round3 import policies_v31, discovery, scores

    def forbidden(*args, **kwargs):
        pytest.fail("planner consulted by uniform selection")
    monkeypatch.setattr(policies_v31, "_evaluate", forbidden)
    b = panel_a.fixture(2, 6)
    slot = ch.anchor_pool(b)
    rows = slot["selected"]
    assert rows["S"] is rows["D"]
    assert rows["S"]["draw"] > rows["U"]["draw"]
    draws = discovery.rng_for_round3("round3-anchor-pool", b.token).uniform(
        *np.array(b.box).T, size=(1024, len(b.box)))
    for i, eta in enumerate(draws[:slot["scanned"]], 1):
        checked = verifier.verify(b, eta, refined=True)
        if checked.status != verifier.Status.VERIFIED:
            continue
        lo, hi = checked.event["bracket"]
        if lo < 2.6 or hi > 5.2:
            continue
        s = scores.score_components(b, eta, verifier.counts())
        for k in ch.SELECTORS:
            if k == "U" or s["in_"+k+"_band"]:
                assert rows[k]["draw"] <= i
                if rows[k]["draw"] == i:
                    assert rows[k]["eta"] == eta.tolist()
    missing = dict(slot, token="absent", selected=dict.fromkeys(ch.SELECTORS))
    summary = ch.overlap_report([slot, missing])
    assert summary["overlaps"] == {"U_S": 0, "U_D": 0, "S_D": 1}
    assert summary["D_distinct"] == {"U": 1, "S": 0}
    assert summary["planner_calls"] == 0 and summary["rates"]["U"] == .5
    rec = ch.generate_fibers(b, slot)
    assert len(rec["groups"]) == 2
    assert rec["groups"][rows["D"]["anchor_hash"]]["selectors"] == ["S", "D"]
    result = ch.history_row(rec)
    assert result["S"] == result["D"] and result["S"]["four"]


def _world(w, task):
    o = dict(censored=False, collision_tie_censored=False, lane_auth_unknown=False)
    return dict(supported=True, feasible=True, safe_actions=["R_F"], task_actions=task,
                A_collision=w, W_ego=w, modes={"B0": {"A": o, "R_F": o}})


def test_oriented_pairs_and_safety_vs_task_sets():
    worlds = [_world(False, ["A"]), _world(True, ["R_F"]), _world(False, ["A"]),
              _world(True, ["P_10"])]
    result = ch._decision_sets(worlds)
    assert result["w_pair"] == [1, 0] and result["task_pair"] == [0, 1]
    assert result["collision_change"] and not result["fallback_only"]
    assert not result["safety_pair"] and result["safety"]["common"] == ["R_F"]
    assert ch._survival(result, result) == (True, True)
    opposite = ch._decision_sets([worlds[1], worlds[0], *worlds[2:]])
    assert ch._survival(result, opposite) == (False, True)
    other = ch._decision_sets([worlds[0], _world(True, ["A"]), *worlds[2:]])
    assert ch._survival(result, other) == (True, False)
    assert not ch._decision_sets(worlds[:3])["discordant"]
    worlds[3]["task_actions"] = []
    assert ch._decision_sets(worlds)["task_pair"] is None
    worlds[0]["supported"] = False
    assert not ch._decision_sets(worlds)["discordant"]


def test_usable_requires_same_tick_orientation_actions_and_no_common_switch(monkeypatch):
    from hegel_drive_tm.round3 import policies_v31, alt_sim_v31

    def observations(side):
        return dict(predicates_by_regime={
            m: [dict.fromkeys(ch.BITS, side) for _ in range(99)] for m in range(3)})
    obs = [observations(False), observations(True)]
    alt = deepcopy(obs)
    # At 20 one regime disagrees. At 21 the sensor perturbation reverses
    # the orientation. At 22 a common action is still available, at 23 the
    # two simulators disagree on the usable actions.
    obs[0]["predicates_by_regime"][2][20] = dict.fromkeys(ch.BITS, True)
    for i in range(2):
        for m in range(3):
            alt[i]["predicates_by_regime"][m][21] = dict.fromkeys(ch.BITS, not i)
    attempted = []
    def run(sim):
        def evaluate(block, side, *, takeover_tick, **kwargs):
            attempted.append(takeover_tick)
            actions = ["R_F"] if side else ["P_15"]
            if takeover_tick == 22:
                actions.append("A")
            if takeover_tick == 23 and sim == "alt":
                actions = ["P_20"]
            return dict(task_actions=actions, modes={})
        return evaluate
    monkeypatch.setattr(policies_v31, "evaluate_plan", run("main"))
    monkeypatch.setattr(alt_sim_v31, "evaluate_plan", run("alt"))
    witness = ch.usable_time_switch(None, [0, 1], [0, 1], obs, alt)
    assert witness["usable"] and witness["tick"] == 24 and witness["orientation"] is False
    assert witness["actions"] == ["P_15", "R_F"] and min(attempted) == 22
    none = ch.usable_time_switch(None, [0, 1], [0, 1], obs, [alt[1], alt[1]])
    assert not none["usable"] and len(none["attempts"]) == 79
