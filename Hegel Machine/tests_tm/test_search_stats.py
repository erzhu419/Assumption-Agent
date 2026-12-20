"""Check paired denominators, exact primary endpoints and parent inference."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from hegel_drive_tm import panel_a, solvers, verifier
from hegel_drive_tm.phase1 import search_compare as compare, search_stats as stats


def test_addressability_charges_failed_requests_and_only_summarizes_verified_residuals():
    b = panel_a.fixture(2, 0)
    requests = compare.address_block(b, solvers.terminal(b, 0, verifier.counts()))
    failed = copy.deepcopy(requests)
    for row in failed:
        row.update(n=0, token="failed", cpu_s=1., residual=None)
        row["attempts"][0]["status"] = "EVENT_MISS"
    results = stats.summarize(requests + failed, [])["addressability"]
    for row in requests:
        report = results[row["arm"]]
        assert report["n"] == 1 and report["requests"] == 2 and report["rate"] == .5
        assert report["cpu_per_verified_ms"] == pytest.approx(1000*(row["cpu_s"]+1.))
        assert report["verified_residuals"]["tau"]["maximum"] <= verifier.TOLERANCES["tau"]
        assert report["by_chart"][row["chart"]]["rate"] == .5
    failed[0]["attempts"][0]["query"] = {"chart": "different request"}
    with pytest.raises(ValueError, match="targets"):
        stats.summarize(failed, [])


def _row(schedule, arm, index):
    # Two straight siblings from parent a and one crossing from each of b/c.
    success = int(arm == "H" and index < 2)
    n = int(index != 3)
    scores = dict(W_collision=success, B_collision=success, W_task=success, B_task=0)
    zero = {k: 0 for k in scores}
    scales = {}
    for scale in compare.SCALES:
        pair = dict(B_collision=success, B_task=success if scale == .2 else 0)
        scales[str(scale)] = dict(pair, by_mode={"B0": zero, "B1": pair}, probe_cpu_s=.01)
    return dict(token=str(index), stratum=(0, 0, 1, 2)[index], parent="aabc"[index],
                arm=arm, schedule=schedule, n=n, invalid=0, attempts=[],
                generation_cpu_s=.1, audit_cpu_s=.01, downstream_cpu_s=.2, cpu_s=.31,
                calls=dict(dynamics=3 if arm == "H" else 1, geometry=1), planner_evaluations=6,
                history_hash=str(index), chart="front_first", by_scale=scales,
                hit_pattern="B1_only" if success else "none", by_mode={"B0": zero, "B1": scores},
                minimum_scale_collision=.025 if success else None,
                minimum_scale_task=.2 if success else None, **scores)


def test_paired_panels_retain_failures_and_preserve_multiscale_primary():
    rows = [_row(s, a, i) for i in range(4) for s in compare.SCHEDULES for a in compare.ARMS]
    results = stats.summarize([], rows)
    json.dumps(results, allow_nan=False)
    for schedule in compare.SCHEDULES:
        panel = results["discovery"][schedule]
        assert set(panel["all"]) == set(compare.ARMS)
        arm = panel["all"]["H"]
        assert arm["blocks"] == 4 and arm["n"] == arm["unique_histories"] == 3
        assert arm["B_collision"] == arm["W_task"] == 2
        assert arm["B_collision_rate"] == .5 and arm["B_collision_parents"] == 1
        assert arm["B_collision_per_cpu_s"] == pytest.approx(2/1.24)
        assert arm["B_task"] == 0 and arm["by_scale"]["0.2"]["B_task"] == 2
        assert arm["minimum_scale"]["task"] == {"0.2": 2}
        assert arm["hit_patterns"]["B1_only"]["B_collision"] == 2
        assert arm["by_mode"]["B0"]["B_collision"] == 0
        assert arm["matched_calls"]["budget"] == 8 and arm["matched_calls"]["blocks"] == 2
        assert panel["excluding_straight"]["H"]["B_collision"] == 0
        paired = panel["bootstrap"]["all"]
        assert paired["parents"] == 3 and paired["blocks"] == 4
        delta = paired["joint"]["B_collision"]["H-F_chart"]
        assert delta["rate_delta"] == .5 and delta["count_delta"] == 2
        assert delta["holm_ci95"] == [0., 1.]
        assert paired["B0"]["B_collision"]["H-F_chart"]["holm_p"] == 1.
    with pytest.raises(ValueError, match="unpaired"):
        stats.summarize([], rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        stats.summarize([], rows + rows[:1])


def test_holm_stepdown_shared_parent_draws_and_zero_effect_control():
    assert stats.LOCK["draws"] == 10000 and stats.LOCK["seed"] == 20261221
    idx = np.random.default_rng(20261221).integers(25, size=(10000, 25))
    weights = np.full(25, 20)
    effects = {"F_chart": np.full(25, 2), "F_template": np.zeros(25, dtype=int)}
    family = stats._holm(effects, weights, idx)
    strongest = family["H-F_chart"]
    assert strongest["rate_delta"] == .1
    assert strongest["holm_p"] == 2/10001 and strongest["holm_ci95"] == [.1, .1]
    other = family["H-F_template"]
    assert other["holm_p"] == 1. and other["holm_ci95"] == [0., 0.]
