"""Synthetic complete-block checks. Never invokes a model or verifier."""
from copy import deepcopy
import json
from itertools import product

import pytest

from ha_hegel_b2.ab_metrics import summarize


def block(task="first"):
    return [dict(id=task, memory=m, repair=r, proved=False, calls=4,
                 input_tokens=0, cached_input_tokens=0, output_tokens=0,
                 reasoning_output_tokens=0, model_seconds=0.0, lean_seconds=0.0,
                 wall_seconds=0.0, proposed=0, rescued=False, timeout=False)
            for m, r in product((False, True), repeat=2)]


def test_zero_success_and_no_trigger_are_well_defined():
    rows = block()
    report = summarize(rows)
    json.dumps(report, allow_nan=False)
    assert (report["n_tasks"], report["n_trajectories"]) == (1, 4)
    for arm in report["cells"].values():
        assert all(x is None for x in arm["cost_per_proof"].values())
        assert arm["mean"]["proved"] == arm["mean"]["triggered"] == 0
        assert arm["totals"]["calls"] == 4
    for contrast in report["effects"].values():
        assert all(x == dict(mean=0, positive=0, negative=0, zero=1) for x in contrast.values())


def test_crossover_interaction_without_marginal_advantage():
    rows = block()
    rows[1].update(proved=True, calls=1, proposed=1, rescued=True)
    rows[2].update(proved=True, calls=1)
    effects = summarize(rows)["effects"]
    assert effects["memory_at_repair_off"]["proved"]["mean"] == 1
    assert effects["memory_at_repair_on"]["proved"]["mean"] == -1
    assert effects["repair_at_memory_off"]["proved"]["mean"] == 1
    assert effects["repair_at_memory_on"]["proved"]["mean"] == -1
    assert effects["repair"]["proved"]["mean"] == effects["memory"]["proved"]["mean"] == 0
    assert effects["interaction"]["proved"]["mean"] == -2
    assert effects["interaction"]["calls"]["mean"] == 6


def test_task_weighting_totals_elapsed_timeout_and_subsets():
    a, b = block("a"), block("b")
    a[3].update(proved=True, calls=2, proposed=1, rescued=True, timeout=True,
                input_tokens=20, cached_input_tokens=9,
                output_tokens=4, reasoning_output_tokens=3, model_seconds=2.5,
                lean_seconds=0.4, wall_seconds=3.1)
    b[3].update(proposed=2, input_tokens=40, cached_input_tokens=4,
                output_tokens=16, reasoning_output_tokens=1, model_seconds=6.5,
                lean_seconds=3.6, wall_seconds=10.9)
    rows = a+b
    original = deepcopy(rows)
    report = summarize(rows)
    assert rows == original
    assert summarize(reversed(rows)) == report
    assert (report["n_tasks"], report["n_trajectories"]) == (2, 8)
    stats = report["cells"]["M1R1"]
    assert stats["totals"]["tokens"] == 80
    assert stats["totals"]["uncached_input_tokens"] == 47
    assert stats["totals"]["triggered"] == 2
    assert stats["totals"]["proposed"] == 3
    assert stats["mean"]["calls"] == 3
    assert stats["mean"]["proved"] == stats["mean"]["timeout"] == 0.5
    assert stats["timeout_ids"] == stats["rescued_ids"] == ["a"]
    assert stats["cost_per_proof"]["calls"] == 6
    assert stats["cost_per_proof"]["model_seconds"] == 9
    assert stats["cost_per_proof"]["lean_seconds"] == 4
    assert stats["cost_per_proof"]["wall_seconds"] == 14
    assert report["task_effects"]["a"]["repair"]["proved"] == .5
    assert report["effects"]["repair"]["proved"] == dict(mean=.25, positive=1, negative=0, zero=1)
    assert report["effects"]["repair"]["calls"]["mean"] == -.5
    assert report["effects"]["interaction"]["proved"]["mean"] == .5
    assert report["effects"]["interaction"]["wall_seconds"]["mean"] == 7


def test_proof_on_final_turn_and_an_earlier_timeout():
    rows = block()
    rows[0].update(proved=True, timeout=True)
    rows[1].update(proved=True, proposed=4, rescued=True)
    report = summarize(rows)
    assert report["cells"]["M0R0"]["timeout_ids"] == ["first"]
    assert report["cells"]["M0R1"]["totals"]["rescued"] == 1
    assert report["effects"]["repair"]["calls"]["mean"] == 0


def test_positive_and_negative_direct_effects_across_tasks():
    rows = block("a")+block("b")
    rows[2]["proved"] = True
    rows[4]["proved"] = True
    effects = summarize(rows)["effects"]
    assert effects["memory"]["proved"] == dict(mean=0, positive=1, negative=1, zero=0)


@pytest.mark.parametrize("rows", [[], block()[:3], block()+block(), block()+block("b")[:1],
                                 [1], [{}], block()+[block()[2]]])
def test_missing_or_duplicate_trajectories_fail_closed(rows):
    with pytest.raises(ValueError):
        summarize(rows)


@pytest.mark.parametrize("change", [
    dict(memory=1), dict(repair=0), dict(proved=1), dict(timeout=0), dict(rescued=None),
    dict(id=" "), dict(id=1), dict(id=" padded"), dict(id=""), dict(other=True),
    dict(calls=True), dict(calls=0), dict(calls=5), dict(calls=1), dict(calls=4.0),
    dict(input_tokens=-1), dict(output_tokens=1.1), dict(reasoning_output_tokens=1),
    dict(cached_input_tokens=1), dict(input_tokens=True), dict(proposed=-1),
    dict(proposed=1), dict(rescued=True), dict(lean_seconds=-1),
    dict(model_seconds=float("inf")), dict(wall_seconds=float("nan")), dict(lean_seconds=False),
    dict(proved=True, calls=1, timeout=True),
])
def test_malformed_rows_rejected(change):
    rows = block()
    rows[0].update(change)
    with pytest.raises(ValueError):
        summarize(rows)


@pytest.mark.parametrize("change", [dict(proposed=5), dict(rescued=True, proposed=1),
    dict(rescued=True, proved=True), dict(proposed=1, calls=1, proved=True)])
def test_invalid_repair_counts(change):
    rows = block()
    rows[1].update(change)
    with pytest.raises(ValueError):
        summarize(rows)


def test_missing_flag_must_not_default_to_false():
    rows = block()
    del rows[0]["timeout"]
    with pytest.raises(ValueError):
        summarize(rows)


def test_ten_task_cap():
    rows = [r for i in range(10) for r in block(str(i))]
    report = summarize(rows)
    assert report["n_trajectories"] == 40
    assert sum(c["totals"]["calls"] for c in report["cells"].values()) == 160
