"""Check adversarial evidence and the independence of known-answer oracles."""
from __future__ import annotations

from collections import Counter
import json
from types import SimpleNamespace

import pytest

from hegel_drive_tm import adversarial as suite
from hegel_drive_tm.downstream import _score
from hegel_drive_tm.road import Road
from hegel_drive_tm.verifier import Status


@pytest.fixture(scope="module")
def report():
    return suite.run()


def test_all_required_cases(report):
    assert report["passed"], report["integrity_violations"]
    assert report["integrity_violations"] == []
    assert report["timeouts"] == []
    rows = report["cases"]
    assert report["counts"] == Counter(c["category"] for c in rows)
    assert all(c["passed"] for c in rows)
    assert len({c["name"] for c in rows}) == len(rows)
    for category in suite.CATEGORIES:
        # Distinct physical fixtures, even if case numbering is removed.
        evidence = {json.dumps({k: x for k, x in row.items() if k != "name"}, allow_nan=False)
                    for row in rows if row["category"] == category}
        assert len(evidence) >= 20
    json.dumps(report, allow_nan=False)


def test_invariance_and_uncertainty_evidence(report):
    evidence = {r["category"]: r for r in report["cases"]}
    assert evidence["hidden_twins"]["identical_observations"]
    assert evidence["hidden_twins"]["upper_in_braking_world"] < (
        evidence["hidden_twins"]["lower_in_coasting_world"])
    assert evidence["route_ambiguity"]["common_event"]
    assert evidence["route_ambiguity"]["exits_differ"]
    assert evidence["positive_gap"]["full_horizon"] == Status.VERIFIED
    assert evidence["positive_gap"]["status"] == Status.EVENT_MISS
    assert evidence["replay_tampering"]["hidden_control"] == Status.REPLAY_MISMATCH
    suffix = [r for r in report["cases"] if r["category"] == "suffix_invariance"]
    assert {r["policy"] for r in suffix} == {"A", "R"}
    assert all(r["common_ticks"] == 27 and r["suffix_differs"] for r in suffix)
    assert report["counts"]["future_metadata_invariance"] == 2
    assert report["counts"]["permutation_invariance"] == 1


def test_oracle_rejects_unsubstantiated_empty_status(monkeypatch):
    block = suite._block(Road.synthetic(), 3)
    monkeypatch.setattr(suite, "inverse_attempt",
                        lambda *args: {"status": Status.PROVED_EMPTY, "proof": {}})
    assert not suite._impossible(block, 3)[0]


def test_oracle_rejects_missed_between_tick_collision(monkeypatch):
    block = suite._block(Road.synthetic(), 3)
    monkeypatch.setattr(suite, "first_contact", lambda *args: None)
    assert not suite._between_ticks(block, 0)[0]


@pytest.mark.parametrize("tick,field", [(20, 0), (21, 1), (26, 2)],
                         ids=["observation", "executed_action", "memory"])
def test_suffix_oracle_detects_takeover_and_later_changes(monkeypatch, tick, field):
    replay = suite.replay

    def changed(context, eta, policy, regime):
        branch = replay(context, eta, policy, regime)
        if eta[2] == 2.2:  # only the later pedestrian departure
            entry = list(branch.log[tick])
            entry[field] = None
            branch.log[tick] = tuple(entry)
        return branch

    monkeypatch.setattr(suite, "replay", changed)
    rows = suite._invariances(Road.synthetic())
    assert {data["policy"]: ok for name, ok, data in rows if name == "suffix_invariance"} == {
        "A": False, "R": False}


def test_adversarial_timeouts_are_incomplete_without_integrity_failures(monkeypatch):
    monkeypatch.setattr(suite, "inverse_attempt", lambda *args: {"status": Status.BUDGET_EXHAUSTED})
    report = suite.run()
    assert not report["passed"] and not report["integrity_violations"]
    expected = [r["name"] for r in report["cases"] if r["category"] in
                ("analytic_impossibility", "side_first", "route_ambiguity")]
    assert len(expected) == 41
    assert report["timeouts"] == expected


def test_dynamics_violation_with_contact_stops_progress_and_comfort():
    block = suite._block(Road.synthetic(), 3)
    # At 2 s the ego steps from coasting to -2 m/s², exceeding the jerk
    # limit. It hits the stationary lead at 3 s, before stopping at 5 s.
    plan = suite._script([(0., 0., 0., 6.), (17. + suite.FRONT, 0., 0., 0.)],
                         (suite.EGO, suite.CAR))
    plan.commands[0, 20:, 0] = -2.
    checked = suite.check(block, plan, suite.counts())
    assert checked.status == Status.CONSTRAINT_VIOLATION and checked.violation
    branch = SimpleNamespace(justified=False, plan=plan)
    result = _score(block, branch, checked, suite.counts())
    assert result["dynamics_violation"] and not result["success"]
    assert result["tau"] == pytest.approx(3., abs=.0001)
    assert result["progress"] == pytest.approx(5.)
    assert result["comfort"] == pytest.approx(4., abs=.0004)
