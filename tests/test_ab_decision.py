"""Synthetic complete blocks only. Position order is M0R0, M0R1, M1R0, M1R1."""
import json
from itertools import product

import pytest

from ha_hegel_b2.ab_metrics import summarize
from ha_hegel_b2.ab_decision import contrasts


def block(name, outcomes):
    # A zero denotes no proof after four requests. A positive value is the
    # request index of the first proof. All R1 successes here are assisted.
    return [
        dict(id=name, memory=m, repair=r, proved=bool(t), calls=t or 4,
             input_tokens=9, cached_input_tokens=5, output_tokens=2,
             reasoning_output_tokens=1, model_seconds=1, lean_seconds=2,
             wall_seconds=4, proposed=int(r), rescued=r and bool(t), timeout=False)
        for (m, r), t in zip(product((False, True), repeat=2), outcomes, strict=True)
    ]


def test_quality_ids_keep_model_only_separate_from_assisted():
    rows = (block("d", [2, 1, 4, 3]) + block("a", [0, 2, 1, 0])
            + block("c", [0, 0, 0, 0]) + block("b", [2, 0, 0, 2]))
    out = contrasts(reversed(rows))
    assert out["summary"] == summarize(rows)
    assert out["A"]["gained_ids"] == ["a"]
    assert out["A"]["lost_ids"] == ["b"]
    assert out["A"]["unchanged_ids"] == ["c", "d"]
    m = out["B"]["by_memory"]
    assert m["M0"]["gained_ids"] == m["M1"]["lost_ids"] == ["a"]
    assert m["M0"]["lost_ids"] == m["M1"]["gained_ids"] == ["b"]
    assert m["M0"]["unchanged_ids"] == m["M1"]["unchanged_ids"] == ["c", "d"]
    json.dumps(out, allow_nan=False)


def test_fewer_requests_and_no_losses_are_both_required():
    r = contrasts(block("p", [4, 1, 4, 2]))["B"]
    assert r["by_memory"]["M0"]["calls_saved"] == 3
    assert r["by_memory"]["M1"]["calls_saved"] == 2
    assert r["overall"] == dict(calls_off=8, calls_on=3, calls_saved=5,
                                fewer_calls_without_loss=True)
    # A lost proof in one stratum cannot be cancelled by a gain in the other.
    r = contrasts(block("p", [4, 0, 0, 1]))["B"]
    assert r["overall"]["calls_saved"] == 3
    assert r["by_memory"]["M1"]["fewer_calls_without_loss"]
    assert not r["overall"]["fewer_calls_without_loss"]


@pytest.mark.parametrize("turns,saved", [([0, 0, 0, 0], 0), ([1, 2, 3, 3], -1),
                                         ([0, 4, 0, 4], 0), ([1, 2, 2, 1], 0)])
def test_no_losses_alone_does_not_imply_savings(turns, saved):
    b = contrasts(block("p", turns))["B"]
    assert all(not x["lost_ids"] for x in b["by_memory"].values())
    assert b["overall"]["calls_saved"] == saved
    assert not b["overall"]["fewer_calls_without_loss"]


def test_timeout_retained_and_global_criterion_uses_total_calls():
    rows = block("p", [1, 2, 4, 1])
    rows[1]["timeout"] = True
    out = contrasts(rows)
    assert out["summary"]["cells"]["M0R1"]["timeout_ids"] == ["p"]
    assert not out["B"]["by_memory"]["M0"]["fewer_calls_without_loss"]
    assert out["B"]["overall"]["calls_saved"] == 2
    assert out["B"]["overall"]["fewer_calls_without_loss"]


def test_reject_bad_blocks():
    rows = block("x", [1, 2, 3, 4])
    for bad in ([], rows[:-1], rows + rows[:1]):
        with pytest.raises(ValueError):
            contrasts(bad)


def test_sampling_noise_can_reduce_requests_without_any_repair():
    rows = block("a", [4, 1, 4, 1])
    for x in rows:
        x.update(proposed=0, rescued=False)
    b = contrasts(rows)["B"]
    assert b["overall"]["fewer_calls_without_loss"]
    assert not b["any_early_rescue"]
    assert not any(x["attempts"] for x in b["observed_repairs"].values())
    b = contrasts(block("a", [0, 4, 0, 4]))["B"]
    assert b["observed_repairs"]["M1"]["rescued_ids"] == ["a"]
    assert not b["any_early_rescue"]


def test_first_turn_timeout_precludes_repair():
    rows = block("a", [4, 1, 4, 1])
    rows[1]["timeout"] = True
    with pytest.raises(ValueError, match="timeout"):
        contrasts(rows)
