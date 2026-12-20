"""Count simulator evaluations independently of the search ledgers."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from math import inf

import numpy as np
import pytest
import shapely

from hegel_drive_tm import panel_a, policies, solvers, verifier
from hegel_drive_tm.road import Road
from hegel_drive_tm.scenarios import nominal
from hegel_drive_tm.verifier import counts


@pytest.fixture
def measured(monkeypatch):
    totals = Counter()
    # A cached fixture can retain a bound method restored by another test,
    # bypassing the class instrumentation below.
    monkeypatch.setattr(panel_a, "_road", Road.synthetic)

    def watch(owner, name, units=lambda args, result: 1):
        operation = getattr(owner, name)

        def observed(*args, **kwargs):
            result = operation(*args, **kwargs)
            totals[name] += units(args, result)
            return result

        monkeypatch.setattr(owner, name, observed)

    for name in ("at", "interpolate", "clearance"):
        watch(Road, name, lambda args, result: np.size(args[1]))
    watch(Road, "project")  # includes a separate call to at()
    watch(solvers, "_touch")
    watch(solvers, "contact")
    watch(verifier, "_feature")
    watch(verifier.Sweep, "_pair", lambda args, result: args[0].n)  # disk tests
    for owner, name in ((solvers, "distances"), (shapely, "distance"), (shapely, "covers")):
        watch(owner, name, lambda args, result: np.size(result))
    watch(policies, "_blocks")
    watch(policies, "_cv_hit")
    return totals


@pytest.mark.parametrize("kind", range(4))
def test_lift_backward_and_polishing_charge_all_geometry(kind, measured):
    block = panel_a.fixture(kind, 0)
    calls = counts()
    query = solvers.terminal(block, 0, calls)
    if kind == 1:  # The audited pedestrian draw used to report only three.
        assert (measured["at"], measured["_touch"], measured["contact"]) == (5, 2, 1)
    assert calls["geometry"] == sum(measured.values()) > 0

    measured.clear()
    calls = counts()
    seed, _ = solvers.backward(block, query, calls)
    if kind in (0, 3):
        assert measured["at"] >= measured["project"] > 0
    assert calls["geometry"] == sum(measured.values()) > 0

    measured.clear()
    calls = counts()
    solvers.refine(block, query, seed, calls, inf)
    assert calls["geometry"] == sum(measured.values()) > 0


@pytest.mark.parametrize("arm,draw", [("U", 0), ("F", 0), ("F", 1)])
def test_forward_charges_road_sat_and_geos(arm, draw, measured):
    attempt = solvers._forward(panel_a.fixture(2, 0), arm, draw, None)
    assert measured["at"] and measured["distance"] and measured["covers"]
    if arm == "F" and draw == 1:
        assert measured["distances"] >= 321  # oriented miss search
    assert attempt["calls"]["geometry"] >= sum(measured.values())


@pytest.mark.parametrize("arm", ["R0", "T"])
def test_inverse_accounts_for_proof_replay_and_witness(arm, measured):
    block = panel_a.fixture(1, 0)
    result = solvers.search(block, arm)
    assert result["witness"] and measured["_feature"]
    assert result["calls"]["geometry"] >= sum(measured.values())

    measured.clear()
    calls = counts()
    audit = verifier.audit_witness(block, result["eta"], result["witness"], calls,
                                   result["attempts"][-1]["query"])
    assert audit.status == verifier.Status.VERIFIED
    assert calls["geometry"] >= sum(measured.values()) > 0


@pytest.mark.parametrize("policy", ["A", "R"])
def test_policy_counts_reset_pursuit_and_sensing(policy, measured):
    block = replace(panel_a.fixture(3, 0), follower=True)
    replay = policies.replay(block, nominal(block), policy, "B0_commit")
    assert measured["at"] > 2 * 80  # both pursuit controllers and reset
    assert replay.calls["geometry"] == sum(measured.values())
