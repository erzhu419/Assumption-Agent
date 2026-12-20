"""Phase 1C controls, first admission and paired outcome denominators."""
from __future__ import annotations

import copy
from dataclasses import replace
import json
import math

import numpy as np
import pytest

from hegel_drive_tm import kinematics, panel_a, scenarios, solvers, verifier
from hegel_drive_tm.phase1 import chart_forward as forward
from hegel_drive_tm.phase1 import search_compare as comparison
from hegel_drive_tm.verifier import Status


@pytest.mark.parametrize("kind", range(4))
def test_balanced_cyclic_and_keyed_random_permutations(kind):
    block = panel_a.fixture(kind, 0)
    ids = tuple(range(8))
    assert comparison.chart_order(block, "front_first", 0) == ids
    shuffled = comparison.chart_order(block, "random_order", 0)
    assert shuffled == comparison.chart_order(block, "random_order", 1)
    assert sorted(shuffled) == list(ids)
    assert shuffled != comparison.chart_order(panel_a.fixture(kind, 1), "random_order", 0)
    merges = kind in (0, 3)
    labels = []
    for i in range(36):
        order = comparison.chart_order(block, "balanced_cyclic", i)
        assert sorted(order) == list(ids)
        labels.append("rear" if merges and order[0] == 6 else "side" if order[0] % 2 else "front")
    assert labels == (["front", "side", "rear"] * 12 if merges else ["front", "side"] * 18)


@pytest.mark.parametrize("kind", range(4))
def test_forward_controls_only_use_forward_transitions(monkeypatch, kind):
    def forbidden(*args, **kwargs):
        raise AssertionError("inverse primitive accessed by forward comparator")

    for name in ("inverse", "_reverse_phase", "backward", "refine", "inverse_attempt"):
        monkeypatch.setattr(solvers, name, forbidden)
    monkeypatch.setattr(kinematics, "inverse", forbidden)
    block = panel_a.fixture(kind, 0)
    for draw in (0, 1):
        z = solvers.terminal(block, draw, verifier.counts())
        public = copy.deepcopy(z)
        row = comparison.address(block, z, "F_chart")
        assert z == public == row["attempts"][0]["query"]
        assert row["n"] == 1 and row["chart"] == z["chart"]
        assert all(row["residual"][k] <= v for k, v in verifier.TOLERANCES.items())
        assert row["attempts"][0]["fit"]["nfev"] > 0
    template = forward.template(block, 0)
    calls = verifier.counts()
    initial = forward.stopping_loss(block, template, calls)
    eta, optimized = forward.feasible(block, 0, calls)
    assert optimized <= initial and math.isfinite(optimized)
    assert all(low <= x <= high for x, (low, high) in zip(eta, block.box))
    assert all(calls.values())
    for arm in ("F_feasible", "F_template"):
        row = comparison.search(block, arm)
        assert row["n"] == 1
        assert all("query" not in entry for entry in row["attempts"])


def test_merge_template_reproduces_predeclared_upstream_fixture():
    block = replace(panel_a.fixture(0, 0), speed=9., box=scenarios.bounds(0, 9., 3.4))
    assert forward.template(block, 0) == [13., 7.5, 2.1, 3.6, 0.]
    row = comparison.search(block, "F_template")
    assert row["chart"] == "front_first"


@pytest.mark.parametrize("miss", [None, math.inf, math.nan])
def test_generic_forward_never_centers_on_invalid_miss(monkeypatch, miss):
    block = panel_a.fixture(0, 0)
    seen = []

    def invalid(block, arm, draw, best, z):
        seen.append(best)
        return dict(draw=draw, calls=verifier.counts(), eta=[-18.] * 5,
                    miss=miss, status=Status.CONSTRAINT_VIOLATION), None

    monkeypatch.setattr(comparison, "_attempt", invalid)
    row = comparison.search(block, "F")
    assert seen == [None] * 8
    assert not row["n"] and len(row["attempts"]) == 8
    for draw in range(2, 8):
        proposal, restart = comparison._uniform_or_local(block, "F", draw, None)
        assert restart
        rng = solvers.rng_for(block.token, "F", draw)
        rng.random()
        assert proposal == rng.uniform(*np.asarray(block.box).T).tolist()


@pytest.mark.parametrize("kind", (0, 3))
def test_hybrid_seed_paths_and_paired_requests(kind):
    block = panel_a.fixture(kind, 0)
    target = solvers.terminal(block, 0, verifier.counts())
    fc, raw, hybrid = comparison.address_block(block, target)
    assert all(row["attempts"][0]["query"] == target for row in (fc, raw, hybrid))
    r, h = raw["attempts"][0], hybrid["attempts"][0]
    assert r["seed"] == h["seed"] == r["eta"] and not r["steps"]
    assert hybrid["n"] and hybrid["audit"]["status"] == Status.VERIFIED
    if kind == 3:
        assert h["steps"] and "seed_status" not in h
    else:
        assert h["seed_status"] == Status.VERIFIED and not h["steps"]
        assert raw["history_hash"] == hybrid["history_hash"]


def test_straight_failed_verification_precedes_hybrid_polish(monkeypatch):
    block = panel_a.fixture(0, 1)
    original_verify = verifier.verify
    original_refine = solvers.refine
    history = []

    def verify(*args, **kwargs):
        history.append("verify")
        if len(history) == 1:
            return verifier.Check(Status.REPLAY_MISMATCH, "force refinement")
        return original_verify(*args, **kwargs)

    def refine(*args, **kwargs):
        history.append("refine")
        return original_refine(*args, **kwargs)

    monkeypatch.setattr(verifier, "verify", verify)
    monkeypatch.setattr(solvers, "refine", refine)
    row = comparison.search(block, "H")
    assert history == ["verify", "refine", "verify", "verify"]  # includes refined audit
    assert row["n"] and row["attempts"][0]["seed_status"] == Status.REPLAY_MISMATCH


@pytest.mark.parametrize("arm", comparison.ARMS)
def test_first_valid_and_audit_charged_to_every_arm(arm):
    row = comparison.search(panel_a.fixture(0, 0), arm)
    assert not row["invalid"] and row["n"] == 1
    assert 0 < row["generation_cpu_s"] <= .5
    assert 0 < len(row["attempts"]) <= 8
    assert all(log["status"] != Status.VERIFIED for log in row["attempts"][:-1])
    assert row["attempts"][-1]["status"] == Status.VERIFIED
    for key, n in row["calls"].items():
        assert n == sum(log["calls"][key] for log in row["attempts"] + [row["audit"]])
    json.dumps(row, allow_nan=False)


def test_audit_failure_is_not_replaced_or_scored(monkeypatch):
    def reject(*args):
        return verifier.Check(Status.REPLAY_MISMATCH, "test")

    monkeypatch.setattr(verifier, "audit_witness", reject)
    row = comparison.discover(panel_a.fixture(0, 1), "H", "front_first", 0)
    assert row["invalid"] and not row["n"] and len(row["attempts"]) == 1
    assert row["witness"] and not row["root"] and not row["probes"]
    assert row["W_collision"] == row["W_task"] == row["B_collision"] == row["B_task"] == 0


def test_multiscale_primary_is_never_replaced_by_best_scale():
    def modes(hit=False, safe=True, task=True):
        return {m: {"A": dict(collision=hit and m == "B1_0.4",
                              collision_safe=safe, task_success=task),
                    "R_F": dict(collision_safe=True, task_success=True)}
                for m in scenarios.REGIMES}

    root = dict(feasible=True, supported=True, modes=modes(hit=True))
    probes = [
        dict(feasible=True, supported=True, modes=modes(task=False), scale=.025),
        dict(feasible=False, scale=.05),
        dict(feasible=True, supported=False, modes=modes(), scale=.05),
        dict(feasible=True, supported=True, modes=modes(), scale=.2),
    ]
    metrics, scales = comparison._metrics(root, probes, scenarios.REGIMES)
    assert metrics["W_collision"] == metrics["W_task"] == 1
    assert metrics["B_collision"] == metrics["B_task"] == 0
    assert metrics["minimum_scale_collision"] == .025
    assert metrics["minimum_scale_task"] == .2
    assert scales["0.025"] == {"B_collision": 1, "B_task": 0}
    b0, _ = comparison._metrics(root, probes, comparison.GROUPS["B0"])
    b1, _ = comparison._metrics(root, probes, comparison.GROUPS["B1"])
    assert b0["W_collision"] == 0 and b1["W_collision"] == 1


def test_real_discovery_charges_raw_modes_and_eight_probes():
    row = comparison.discover(panel_a.fixture(0, 0), "H", "front_first", 0)
    assert row["n"] and len(row["probes"]) == 8
    assert row["planner_evaluations"] == (2 + 8) * len(scenarios.REGIMES)
    assert set(row["by_mode"]) == {"B0", "B1"}
    assert row["B_task"] == row["by_scale"]["0.05"]["B_task"]
    for mode in row["root"]["modes"].values():
        assert set(mode) == {"A", "R_F"}
        assert "comfort" in mode["A"] and "needs_wait_override" in mode["R_F"]
    for key, n in row["calls"].items():
        assert n == sum(log["calls"][key] for log in
                        row["attempts"] + [row["audit"], row["root"]] + row["probes"])
    json.dumps(row, allow_nan=False)
