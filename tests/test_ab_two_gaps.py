"""Synthetic controls for the partial ten-block analysis."""
from copy import deepcopy
from itertools import product
import json
import random

import pytest

from ha_hegel_b2.ab_decision import contrasts
from ha_hegel_b2.ab_two_gaps import outcomes, two_gap_contrasts

IDS = tuple("task"+str(i) for i in [7, 0, 6, 4, 8, 1, 5, 2, 9, 3])


def cell(i, m, r, calls, proved):
    return dict(id=i, memory=m, repair=r, proved=proved, proposed=0, calls=calls,
                rescued=False, timeout=False, input_tokens=55, cached_input_tokens=3,
                output_tokens=23, reasoning_output_tokens=4, model_seconds=1, lean_seconds=1,
                wall_seconds=3)


def sample(seed):
    rand = random.Random(seed)
    rows = []
    for i, m, r in product(IDS, (False, True), (False, True)):
        if i in (IDS[0], IDS[2]) and r and not m:
            continue
        t = rand.randrange(5)
        rows.append(cell(i, m, r, t or 4, bool(t)))
    return rows


@pytest.mark.parametrize("seed", range(12))
def test_scenarios_match_complete_scorer(seed):
    rows = sample(seed)
    orig = deepcopy(rows)
    report = two_gap_contrasts(reversed(rows), IDS)
    assert report == two_gap_contrasts(rows, IDS)
    assert rows == orig and report["n_completed"] == 38
    assert report["full_primary_status"] == "undetermined"
    assert report["A"]["n_pairs"] == 10
    assert report["B"]["overall"] is None
    assert [s["n_pairs"] for s in report["B"]["by_memory"].values()] == [8, 10]
    assert report["joint_complete"] == contrasts([r for r in rows if r["id"] not in (IDS[0], IDS[2])])
    assert report["completed_calls"] == sum(r["calls"] for r in rows)
    assert [(m["ordinal"], m["observed_failures"]) for m in report["missing"]] == [(1, 0), (29, 2)]
    for gap in report["missing"]:
        assert all(gap[k] is None for k in ["proved", "calls", "missing_usage", "missing_seconds"])
    scenarios = report["sensitivity"]
    assert len(scenarios) == 15
    assert len({json.dumps(x["assumed"], sort_keys=True) for x in scenarios}) == 15
    for s, (t, u) in zip(scenarios, product([1, 2, 3, 4, 0], [3, 4, 0]), strict=True):
        assumed = {i: dict(calls=k or 4, proved=bool(k)) for i, k in [(IDS[0], t), (IDS[2], u)]}
        assert s["assumed"] == assumed
        ref = contrasts(rows + [cell(i, False, True, **q) for i, q in assumed.items()])
        for k, metric in ref["summary"]["effects"].items():
            assert s["effects"][k] == dict(n_tasks=10, proved=metric["proved"]["mean"],
                                           calls=metric["calls"]["mean"])
        for d, name in [(s["B_M0"], "M0"), (report["B"]["by_memory"]["M1"], "M1")]:
            assert all(d[k] == v for k, v in ref["B"]["by_memory"][name].items())
        for k in ("calls_saved", "fewer_calls_without_loss", "calls_on", "calls_off"):
            assert s["B_overall"][k] == ref["B"]["overall"][k]
        for k in ("gained_ids", "lost_ids", "unchanged_ids"):
            assert report["A"][k] == ref["A"][k]
    json.dumps(report, allow_nan=False)


def test_proposals_and_timeouts_are_observed_only():
    rows = sample(0)
    rows[0].update(proved=False, calls=4, timeout=True)
    rows[2].update(proved=True, calls=2, proposed=1, rescued=True)
    d = two_gap_contrasts(rows, IDS)
    assert d["timeout_cells"] == [[IDS[0], "M0R0"]]
    assert d["B"]["by_memory"]["M1"]["observed_repairs"] == dict(
        attempts=1, rescued_ids=[IDS[0]], early_ids=[IDS[0]])


@pytest.mark.parametrize("bad", [True, 4, -1, 2., "2", None])
def test_failure_count(bad):
    with pytest.raises(ValueError):
        outcomes(bad)


def test_rejects_wrong_rows_and_ids():
    rows = sample(1)
    for bad in (rows[:-1], rows + rows[:1], rows + [cell(IDS[2], False, True, 4, False)]):
        with pytest.raises(ValueError):
            two_gap_contrasts(bad, IDS)
    for edit in [dict(id="other"), dict(timeout=True, proved=True, calls=1),
                 dict(proved=False, calls=3), dict(calls=True), dict(input_tokens=0)]:
        with pytest.raises(ValueError):
            two_gap_contrasts([dict(rows[0], **edit)] + rows[1:], IDS)
    for ids in [set(IDS), IDS[:-1], tuple(reversed(IDS)), IDS[:-1]+IDS[:1], "0123456789"]:
        with pytest.raises(ValueError):
            two_gap_contrasts(rows, ids)
