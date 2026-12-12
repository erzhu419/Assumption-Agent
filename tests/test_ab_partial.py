"""Synthetic ten-task blocks. No task files, external commands or verifier."""
import json
from copy import deepcopy
from itertools import product

import pytest

from ha_hegel_b2.ab_decision import contrasts
from ha_hegel_b2.ab_partial import partial_contrasts


def cell(name, m, r, t=0):
    return dict(id=name, memory=m, repair=r, proved=bool(t), calls=t or 4,
                proposed=0, rescued=False, timeout=False,
                input_tokens=11, cached_input_tokens=3, output_tokens=7,
                reasoning_output_tokens=4, model_seconds=1, lean_seconds=1, wall_seconds=3)


def data():
    cases = {"t0": [1, None, 0, 2], "t1": [0, 2, 1, 0], "t2": [4, 0, 3, 2]}
    return [cell(name, m, r, t)
            for name in [f"t{i}" for i in range(10)]
            for (m, r), t in zip(product((False, True), repeat=2),
                                  cases.get(name, [0]*4), strict=True)
            if t is not None]


def test_available_pairs_and_complete_blocks():
    rows = data()
    rows[2].update(timeout=True, rescued=True, proposed=1)
    orig = deepcopy(rows)
    out = partial_contrasts(reversed(rows), "t0")
    assert rows == orig
    assert out == partial_contrasts(rows, "t0")
    json.dumps(out, allow_nan=False)
    assert out["n_completed"] == 39 and out["n_tasks"] == 10
    assert out["completed_calls"] == sum(x["calls"] for x in rows)
    assert out["full_primary_status"] == "undetermined"
    assert out["missing"]["reserved_requests"] == 1
    assert all(out["missing"][k] is None for k in ("proved", "calls", "model_cost", "usage"))
    assert out["B"]["overall"] is None
    assert out["timeout_cells"] == [["t0", "M1R1"]]
    a = out["A"]
    assert a["n_pairs"] == 10
    assert a["gained_ids"] == ["t1"] and a["lost_ids"] == ["t0"]
    assert a["pass_rate_difference"] == 0 and a["calls_saved"] == 1
    m = out["B"]["by_memory"]
    assert m["M0"]["n_pairs"] == 9 and m["M1"]["n_pairs"] == 10
    assert m["M0"]["gained_ids"] == ["t1"] and m["M0"]["lost_ids"] == ["t2"]
    assert m["M1"]["gained_ids"] == ["t0"] and m["M1"]["lost_ids"] == ["t1"]
    assert m["M0"]["calls_saved"] == 2 and m["M1"]["calls_saved"] == 0
    assert m["M1"]["observed_repairs"]["early_ids"] == ["t0"]
    assert out["joint_complete"] == contrasts(rows[3:])
    assert out["joint_complete"]["summary"]["n_tasks"] == 9
    assert set(out["joint_denominators"].values()) == {9}


def test_all_hypotheses_agree_with_complete_synthetic_trial():
    rows = data()
    cases = partial_contrasts(rows, "t0")["sensitivity"]
    assert [(x["assumed_calls"], x["assumed_proved"]) for x in cases] == [
        (1, True), (2, True), (3, True), (4, True), (4, False)]
    for scenario, turn in zip(cases, (1, 2, 3, 4, 0), strict=True):
        reference = contrasts(rows+[cell("t0", False, True, turn)])
        for k, metrics in reference["summary"]["effects"].items():
            assert scenario["effects"][k] == dict(
                n_tasks=10, proved=metrics["proved"]["mean"], calls=metrics["calls"]["mean"])
        for k, value in reference["B"]["by_memory"]["M0"].items():
            assert scenario["B_M0"][k] == value
        assert scenario["B_M0"]["n_pairs"] == 10
        both = scenario["B_overall"]
        assert both["n_tasks"] == 10 and both["n_pairs"] == 20
        for key in ("calls_saved", "calls_on", "calls_off", "fewer_calls_without_loss"):
            assert both[key] == reference["B"]["overall"][key]


def test_sensitivity_can_change_decision_without_observing_a_failure():
    rows = [cell(x["id"], x["memory"], x["repair"]) for x in data()]
    rows[0].update(calls=3, proved=True)
    out = partial_contrasts(rows, "t0")
    assert out["B"]["by_memory"]["M0"]["lost_ids"] == []
    assert [s["B_overall"]["calls_saved"] for s in out["sensitivity"]] == [2, 1, 0, -1, -1]
    assert [s["B_overall"]["fewer_calls_without_loss"] for s in out["sensitivity"]] == [
        True, True, False, False, False]
    assert out["sensitivity"][-1]["B_M0"]["lost_ids"] == ["t0"]
    assert out["B"]["overall"] is None


@pytest.mark.parametrize("missing_id", [None, "", "t1", "unseen", " t0"])
def test_requires_exact_missing_id(missing_id):
    with pytest.raises(ValueError):
        partial_contrasts(data(), missing_id)


def test_reject_missing_duplicate_extra_wrong_cell_and_wrong_block_count():
    rows = data()
    for invalid in (rows[:-1], rows+rows[:1], rows + [cell("t0", False, True)],
                    rows[:-1]+rows[:1], rows[1:] + [cell("t0", False, True)],
                    rows+[cell("extra", False, False)], rows[:-4]):
        with pytest.raises(ValueError):
            partial_contrasts(invalid, "t0")


@pytest.mark.parametrize("bad", [dict(memory=0), dict(usage=None), dict(calls=5),
                                dict(timeout=True), dict(proved=False, calls=2),
                                dict(cached_input_tokens=12)])
def test_incomplete_task_also_validated(bad):
    rows = data()
    rows[0].update(bad)
    with pytest.raises(ValueError):
        partial_contrasts(rows, "t0")
