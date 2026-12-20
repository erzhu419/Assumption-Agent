"""Crossover, blinded admission, accounting and endpoint decomposition."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
import sys

import numpy as np
import pytest

from hegel_drive_tm import allowlist, panel_a, scenarios, solvers, verifier
from hegel_drive_tm.blocks import Block
from hegel_drive_tm.phase1 import chart_forward
from hegel_drive_tm.road import Road
from hegel_drive_tm.round3 import discovery as d
from hegel_drive_tm.verifier import Status


def test_counterbalance_full_crossover_and_stable_streams():
    blocks = [replace(panel_a.fixture(k, i), follower=bool(i % 2), parent=str(i % 5))
              for k in range(4) for i in range(43)]
    orders = d.schedule(blocks)
    assert orders == d.schedule(reversed(blocks))
    for token, replicates in orders.items():
        assert sorted(x[0] for x in replicates) == list(range(8)), token
        assert all(sorted(x) == list(range(8)) for x in replicates)
    for k in range(4):
        for f in (False, True):
            count = Counter(orders[b.token][0][0] for b in blocks
                            if b.stratum == k and b.follower == f)
            assert max(count.values()) - min(count.values()) <= 1 and len(count) == 8
    assert isinstance(d.rng_for_round3("test", 0).bit_generator, np.random.PCG64)
    with pytest.raises(ValueError):
        d.schedule([blocks[0], blocks[0]])
    with pytest.raises(ValueError):
        d.generate_block(blocks[0], [list(range(8))]*2)


def test_schedule_independent_controls_are_not_duplicated():
    b = panel_a.fixture(2, 1)
    orders = d.schedule([b])[b.token]
    rows = d.generate_block(b, orders, arms=("U", "F", "F_template", "H_legacy"))
    assert len(rows) == 18 and [r["replicate"] for r in rows[:2]] == [None, None]
    for i in range(8):
        u, f, template, legacy = d.broadcast(rows, i)
        assert u is rows[0] and f is rows[1]
        assert template["order"] == legacy["order"] == orders[i]
        assert "query" not in template["attempts"][0]
        assert "query" in legacy["attempts"][0]


def test_query_free_witnesses_resolve_pedestrian_corner_before_audit(monkeypatch):
    b = replace(panel_a.fixture(1, 1), road=Road.synthetic(-.002))
    # At 4 s the faces align. Contact occurs about 50 microseconds later.
    eta = [6.4486, 2., 1., 2.]
    assert verifier.verify(b, eta).event["features"] == ["right", "front"]
    refined = verifier.verify(b, eta, refined=True).event
    assert refined["features"] == ["right", "front_right"]
    monkeypatch.setattr(d.search_compare, "_uniform_or_local", lambda *args: (eta, False))
    monkeypatch.setattr(chart_forward, "template", lambda *args: eta)
    monkeypatch.setattr(d, "_descent", lambda *args: eta)

    rows = d.generate_block(b, [list(range(8))])
    assert len(rows) == 14
    for row in rows:
        assert row["n"] == 1 and row["invalid"] == 0, row["arm"]
        if row["arm"] != "H_legacy":  # The legacy solver retains its own binding query.
            event = row["witness"]["event"]
            assert event["bracket"] == refined["bracket"]
            lo, hi = event["bracket"]
            assert hi - lo <= 2e-6
            assert event["features"] == row["audit"]["achieved"]["features"] == refined["features"]


@pytest.mark.skipif(not allowlist.PACK.exists(), reason="mapped geometry pack unavailable")
def test_mapped_pedestrian_corner_replicate_7():
    token = "25c075f23b3a5084"
    root = next(r for r in allowlist.load_roots() if r["token"] == token)
    b = Block(token, root["parent_trip"], 1, Road.from_root(root).index(), 0., 9., -1, 4.,
              False, scenarios.bounds(1, 9., 4.))
    # Freeze the Gate A orders. Scheduling this donor alone changes replicate 7's first draw.
    orders = [[7, 5, 6, 0, 4, 3, 2, 1], [5, 4, 2, 7, 0, 3, 6, 1],
              [1, 4, 5, 7, 3, 2, 0, 6], [4, 7, 2, 5, 3, 6, 1, 0],
              [0, 1, 4, 7, 6, 5, 2, 3], [2, 3, 6, 5, 0, 7, 1, 4],
              [6, 4, 2, 0, 3, 5, 1, 7], [3, 7, 1, 2, 6, 5, 4, 0]]
    rows = d.generate_block(b, orders)
    assert all(r["invalid"] == 0 for r in rows)
    panel = {r["arm"]: r for r in d.broadcast(rows, 7)}
    assert set(panel) == set(d.ARMS)
    for arm in ("Z_S", "Z_L", "Z_D", "H_S", "H_L", "H_D"):
        row = panel[arm]
        assert row["n"] == 1 and row["realized_id"] == 3
        assert row["witness"]["event"]["features"] == ["right", "front_right"]
        assert row["audit"]["status"] == Status.VERIFIED


@pytest.mark.parametrize("kind", [0, 2])
def test_factorial_shares_queries_charges_all_work_and_can_move(kind):
    b = panel_a.fixture(kind, 1)
    order = [list(range(8))]
    rows = {r["arm"]: r for r in d.generate_block(b, order)}
    assert set(rows) == set(d.ARMS)
    z = solvers.terminal(b, 0, verifier.counts())
    for arm, row in rows.items():
        assert len(row["attempts"]) <= 8 and not row["invalid"]
        for key, value in row["calls"].items():
            assert value == (sum(a["calls"][key] for a in row["attempts"])
                             + (row["audit"]["calls"][key] if row["n"] else 0))
        assert json.loads(json.dumps(row, allow_nan=False))["proposal_hash"] == d.proposal_hash(row)
        if arm in d.FACTORIAL:
            first = row["attempts"][0]
            if arm.startswith(("H_", "Z_")):
                assert first["query"] == z
            if arm.startswith("H_"):
                assert "seed" in first and "steps" in first
            if arm.startswith("Z_"):
                assert "fit" in first
            previous = first["initial_scores"][arm[2]]
            for change in first["accepted_changes"]:
                assert "g08" in change["scores"] and change["scores"][arm[2]] < previous
                previous = change["scores"][arm[2]]
            assert row["n"] and row["in_D_band_fine"] in (True, False)
            assert row["audit"]["status"] == Status.VERIFIED
            assert all(a["status"] != Status.VERIFIED for a in row["attempts"][:-1])
    old, loss = chart_forward.feasible(b, 0, verifier.counts())
    timing = rows["F_L_notime"]["attempts"][0]
    assert timing["eta"] == old
    assert timing["scores"] == {"L": pytest.approx(loss, abs=1e-13)}
    moved = rows["H_D"]
    assert moved["n"] and any(moved["residual"][k] > tol for k, tol in verifier.TOLERANCES.items())
    assert verifier.verify(b, moved["eta"], z).status != Status.VERIFIED


def test_blinded_proposals_do_not_depend_on_stored_scores_or_planners(monkeypatch):
    from hegel_drive_tm.round3 import policies_v31

    b = panel_a.fixture(2, 1)
    orders = d.schedule([b])[b.token][:1]
    labels = [0, 1, 0, 1]
    monkeypatch.setattr(policies_v31, "evaluate", lambda *a, **kw: labels.pop())
    first = d.generate_block(b, orders)
    assert len(labels) == 4
    labels.reverse()
    second = d.generate_block(b, orders)
    assert len(labels) == 4
    monkeypatch.setitem(sys.modules, policies_v31.__name__, None)
    monkeypatch.delattr(policies_v31, "evaluate")
    third = d.generate_block(b, orders)
    digests = [[r["proposal_hash"] for r in panel] for panel in (first, second, third)]
    assert digests[0] == digests[1] == digests[2]
    for field in ("eta", "generation_cpu_s", "witness", "seal_sha256"):
        bad = dict(first[0], **{field: None})
        with pytest.raises(ValueError, match="unsealed"):
            d.score_proposal(b, bad)


def test_no_reselection_on_failed_audit(monkeypatch):
    b = panel_a.fixture(0, 0)
    monkeypatch.setattr(verifier, "audit_witness",
                        lambda *a: verifier.Check(Status.REPLAY_MISMATCH, "corrupted"))
    row, = d.generate_block(b, [list(range(8))], arms=("F_template",))
    assert row["invalid"] and not row["n"] and len(row["attempts"]) == 1
    with pytest.raises(ValueError, match="invalid discovery"):
        d.score_proposal(b, row)


def test_deadlines_reject_even_verified_late_emissions(monkeypatch):
    b = panel_a.fixture(2, 1)
    monkeypatch.setitem(d.LOCK, "attempt_cpu_s", 0.)
    rows = d.generate_block(b, [list(range(8))], arms=("F_template", "F_D"))
    assert all(not row["n"] and len(row["attempts"]) == 8 for row in rows)
    assert all(a["status"] == Status.BUDGET_EXHAUSTED for row in rows for a in row["attempts"])
    scored = [d.score_proposal(b, row) for row in rows]
    assert all(not row["W_ego"] and not row["probes"] and row["primary_total_cpu_s"] > 0
               and row["ineligible_reasons"] == ["no_verified_root"] for row in scored)


def test_exact_addressability_one_attempt_with_failures_and_missing_requests():
    b = panel_a.fixture(2, 1)
    z = solvers.terminal(b, 0, verifier.counts())
    solved = d.address_block(b, z)
    failed = d.address_block(panel_a.fixture(2, 2), dict(z, tau=7., branch="synthetic-2-2"))
    missing = d.address_block(panel_a.fixture(2, 3), None)
    for r in solved:
        assert r["attempts"][0]["query"] == z
        assert len(r["attempts"]) == 1 and r["n"]
        assert all(r["residual"][k] <= v for k, v in verifier.TOLERANCES.items())
    assert all(not r["n"] and r["attempts"][0]["status"] == Status.PROVED_EMPTY for r in failed)
    report = d.address_report(map(d.summary_row, solved + failed + missing))
    for arm in d.ADDRESS_ARMS:
        detail = report[arm]
        assert detail["requests"] == 3 and detail["n"] == detail["missing"] == 1
        assert detail["calls_per_recovered"] == detail["simulator_calls"]
        assert detail["cpu_s_per_recovered"] == detail["cpu_s"]
    mismatched = deepcopy(solved)
    mismatched[0]["request_hash"] = "different"
    with pytest.raises(ValueError, match="unpaired"):
        d.address_report(mismatched)


def _world(hit=False):
    o = dict(prefix_hash="same", prefix_feasible=True, censored=False,
             collision_tie_censored=False, lane_auth_unknown=False,
             ego_collision=False, all_pair_collision=False, collision_safe=True,
             task_success=True, drivable_collision_safe=True, drivable_task_success=True)
    modes = {m: {"A": dict(o), "R_F": dict(o)} for m in scenarios.REGIMES}
    if hit:
        modes["B0_commit"]["A"].update(ego_collision=True, all_pair_collision=True)
    return dict(modes=modes)


def test_joint_and_standalone_recompute_eligibility_and_all_pair_tie_sensitivity():
    root = _world(hit=True)
    root["modes"]["B1_0.8"]["A"]["prefix_hash"] = "reacted"

    def score(group="all"):
        return d._metrics(root, [], "A", group)

    assert not score("B0_joint")["W_ego"] and score("B0_standalone")["W_ego"]
    assert score()["ineligible_reasons"] == ["prefix_mismatch"]
    root["modes"]["B1_0.8"]["A"]["prefix_hash"] = "same"
    assert score()["W_ego"] and not score("B1_joint")["W_ego"]
    a = root["modes"]["B0_commit"]["A"]
    a["ego_collision"] = False
    assert not score()["W_ego"] and score()["W_allpair"]
    a.update(ego_collision=True, collision_tie_censored=True)
    assert not score()["W_ego"] and score()["W_allpair"]
    a.update(collision_tie_censored=False)
    root["modes"]["B1_0.4"]["R_F"]["collision_safe"] = False
    assert not score()["W_ego"] and score()["W_drivable"]
    root["modes"]["B1_0.4"]["R_F"]["censored"] = True
    assert not score()["W_drivable"]


def test_exact_scale_intersections_and_task_requires_same_robust_probe():
    root = _world(hit=True)
    probes = []
    for scale in d.SCALES:
        probe = _world()
        probe.update(scale=scale, ineligibility={"all": []})
        if scale == .10:
            probe["modes"]["B1_0.8"]["A"].update(collision_safe=False, task_success=False)
        if scale == .05:
            probe["modes"]["B1_0.4"]["A"].update(task_success=False)
        probes.append(probe)
    result = d._metrics(root, probes, "A", "all")
    assert result["scale_mask"]["B_ego"] == 0b1011
    assert result["scale_mask"]["B_task_ego"] == 0b1001
    assert result["B5_ego"] and not result["B_task_ego"]


def test_full_replay_accounting_and_external_balanced_panel():
    b = panel_a.fixture(2, 1)
    first, second = d.generate_block(b, d.schedule([b])[b.token][:2], arms=("F_template",))
    row = d.score_proposal(b, json.loads(json.dumps(first)))
    assert "W_ego" not in first and row["proposal_hash"] == first["proposal_hash"]
    assert len(row["probes"]) == 8 and set(row["by_mode"]) == set(d.GROUPS)
    assert row["primary_downstream_cpu_s"] == (row["root"]["cpu_s"] +
             sum(p["cpu_s"] for p in row["probes"] if p["scale"] == .05))
    assert row["primary_total_cpu_s"] == first["cpu_s"] + row["primary_downstream_cpu_s"]
    assert row["cpu_s"] == row["primary_total_cpu_s"] + row["secondary_probes_cpu_s"]
    assert row["planner_calls"] > 0 and row["planner_evaluations"] <= 30
    report = d.discovery_report([d.summary_row(row)])
    assert report["arms"]["F_template"]["per_token_scale_masks"][b.token]["0"] == row["scale_mask"]
    json.dumps([row, report], allow_nan=False)
    with pytest.raises(ValueError, match="balanced"):
        d.score_proposal(b, second, lambda obs: (0., 0.))
    visits = []

    def planner(obs):
        visits.append(obs.tick)
        return 0., 0.

    external = d.score_proposal(b, first, planner)
    assert visits and min(visits) == 20
    assert set(external["root"]["modes"]["B0_commit"]) == {"PDM", "R_F"}
    assert len(external["probes"]) == 2 and not external["secondary_probes_cpu_s"]
    assert external["proposal_hash"] == row["proposal_hash"]
