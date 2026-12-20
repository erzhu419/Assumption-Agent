"""Physical support and blindness tests for the fixed-terminal sampler."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from hegel_drive_tm import panel_a, scenarios, solvers, verifier
from hegel_drive_tm.phase1 import fibers
from hegel_drive_tm.verifier import Status


def test_ordered_400_requests_keep_the_original_parent_slots():
    allocation = [replace(panel_a.fixture(k, j), parent=str(i), token=f"{i}/{k}/{j}")
                  for i in range(25) for k in range(4) for j in range(5)]
    selected = fibers.select_blocks(allocation)
    assert len(selected) == 400
    assert selected == [b for b in allocation if not b.token.endswith("/4")]
    assert Counter(b.stratum for b in selected) == {k: 100 for k in range(4)}
    assert Counter(b.parent for b in selected) == {str(i): 16 for i in range(25)}
    with pytest.raises(ValueError, match="duplicate"):
        fibers.select_blocks(allocation + allocation[:1])


@pytest.mark.parametrize("kind", range(4))
def test_blind_fixed_terminal_and_independent_replay(kind, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("plant or fiber selection consulted a search arm or policy outcome")

    for owner, name in ((solvers, "search"), (solvers, "inverse_attempt"), (scenarios, "evaluate")):
        monkeypatch.setattr(owner, name, forbidden)
    block = panel_a.fixture(kind, 0)
    plant, log = {}, {}
    target = fibers.terminal_target(block, plant)
    assert 1 <= plant["draws"] <= 1024 and plant["calls"]["geometry"] > 0
    assert 2.6 <= target["tau"] <= 5.2
    assert target["chart"] not in ("ambiguous", "grazing")
    assert set(target) == {"tau", "states", "yaw", "point", "pair", "chart",
                           "normal", "features", "branch", "family"}
    rows = fibers.histories(block, target, log)
    assert target == fibers.terminal_target(block)
    assert 2 <= len(rows) == log["retained"] <= 8
    assert len(rows) + sum(log["rejections"].values()) == log["attempted"] == 8
    assert log["invalid_witnesses"] == 0
    assert [r["seed"] for r in rows] == [a["seed"] for a in log["attempts"] if a["retained"]]
    assert len({r["eta"][-1] for r in rows}) > 1
    if kind in (0, 3):
        assert len({r["eta"][3] for r in rows}) > 1
        assert all(r["eta"][2] >= (2. if kind == 3 else 1.4) for r in rows)
    if kind == 1:
        assert len({r["eta"][2] for r in rows}) > 1
    for row in rows:
        eta = row["eta"]
        assert all(low <= x <= high for x, (low, high) in zip(eta, block.box))
        assert verifier.verify(block, eta, target).status == Status.VERIFIED
        audit = verifier.audit_witness(block, eta, row["witness"], verifier.counts(), target)
        assert audit.status == Status.VERIFIED
        assert row["residual"] == verifier.residual(audit.event, target)
        assert all(row["residual"][k] <= v for k, v in verifier.TOLERANCES.items())
    for a, b in combinations(rows, 2):
        assert fibers.box_distance(block, a["eta"], b["eta"]) >= .06


def test_vehicle_grid_uses_the_clipped_analytic_fiber_from_the_probe():
    block = replace(panel_a.fixture(2, 2), speed=4.5)
    z = solvers.terminal(block, 0, verifier.counts())
    t, v, d = z["tau"], z["states"][1][3], block.side*z["states"][1][1]
    rows = fibers.histories(block, z)
    assert len(rows) == 8
    for row, a in zip(rows, np.linspace(-.5, (v-2.)/t, 8)):
        assert row["eta"] == pytest.approx([d + v*t - .5*a*t*t, v - a*t, a])


def test_rejected_witness_is_counted_without_replacing_its_cell(monkeypatch):
    block = panel_a.fixture(2, 0)
    target = fibers.terminal_target(block)
    original = verifier.audit_witness
    audits = []

    def reject_first(b, eta, witness, calls, query):
        audits.append(eta)
        if len(audits) == 1:
            del witness["event"]["features"]
        return original(b, eta, witness, calls, query)

    monkeypatch.setattr(verifier, "audit_witness", reject_first)
    log = {}
    rows = fibers.histories(block, target, log)
    assert len(audits) == log["attempted"] == 8
    assert log["invalid_witnesses"] == 1
    assert log["attempts"][0]["audit"] == Status.REPLAY_MISMATCH
    assert [r["eta"] for r in rows] == audits[1:]


def test_empty_fiber_is_reported_without_target_reselection():
    block = panel_a.fixture(1, 1)
    z = fibers.terminal_target(block)
    z["states"][1] = [*z["states"][1][:3], 4.5]  # exceeds the cruise box
    log = {}
    assert fibers.histories(block, z, log) == []
    assert log["rejections"] == {"empty grid cell": 8}
    assert log["invalid_witnesses"] == 0
