"""Locked conjunctive tests, including the exact-count and partial-panel edges."""
from __future__ import annotations

import numpy as np
import pytest

from hegel_drive_tm.round3 import stats


def test_parent_resampling_and_lopo():
    x = [0]*24 + [1]
    result = stats.paired(x)
    assert result["mean"] == pytest.approx(.04)
    assert result["SE"] == pytest.approx(.04)
    assert result["bootstrap_p05"] == 0
    assert result["L"] == pytest.approx(.04*(1-1.7108820799094275))
    assert not result["lopo_positive"]
    assert result == stats.paired(x)
    for values in (x[:-1], x + [0], [np.nan]*25):
        with pytest.raises(ValueError):
            stats.paired(values)


def test_nested_parent_weighting_and_positive_costs():
    rows = [dict(token=i, parent="p", value=i) for i in (0, 0, 0, 1)]
    assert stats._by_parent(rows, lambda r: r["value"]) == [.5]
    assert stats.efficiency(5, 10., 4, 10., 1.25)
    assert stats.efficiency(1, 1000., 0, 1., 1.25)
    for counts in [(0, 1, 0, 1), (5, 0, 4, 10), (5, 1, 0, -1),
                   (1, 2, 1, 2), (5, 1, 4, np.inf)]:
        assert not stats.efficiency(*counts, 1.25)


def _discovery():
    rates = dict(F_S=0, F_D=2, F_L=1, F_L_notime=1, H_D=3, H_L=2, Z_D=1, Z_L=1)
    return [dict(arm=a, token=i, parent=i//20, stratum=i%4, replicate=j,
                 first_id=j, B5_ego=j < n, B_task_ego=j == 0 and n > 0,
                 in_D_band=True, in_D_band_fine=True, n=1, eligible=True,
                 primary_total_cpu_s=1.)
            for a, n in rates.items() for i in range(500) for j in range(8)]


def test_gate_a_legacy_inverse_and_independent_failures():
    rows = _discovery()
    assert stats.gate_a_idm(rows)["decision"] == "PASS"
    assert stats.legacy_idm(rows)["decision"] == "PASS"
    assert stats.gate_c_idm(rows)["classification"] == "inverse_superior"
    for r in rows:
        if r["arm"] == "F_D":
            r["in_D_band_fine"] = False
        if r["arm"] == "F_L_notime":
            r["B5_ego"] = False
    assert stats.gate_a_idm(rows)["failed"] == ["fine_band"]
    assert stats.legacy_idm(rows)["failed"] == ["timing"]
    assert "band" in stats.futility_a([r for r in rows if r["token"] < 490])
    with pytest.raises(ValueError):
        stats.gate_a_idm(rows[1:])


def _histories():
    def entry(n):
        return dict(four=True, discordant=n, w_survived=n, collision_change=n,
                    fallback_only=False, disjoint=n, task_survived=n, usable=n)
    return [dict(parent=i//16, stratum=i%4, token=i, D=entry(i%16 < 2),
                 S=entry(False), U=entry(False)) for i in range(400)]


def test_histories_gates_and_asymmetric_futility():
    overlap = dict(slots=400, planner_calls=0, D_distinct=dict(S=12, U=12))
    assert stats.gate_b0(overlap)["decision"] == "PASS"
    overlap["D_distinct"]["S"] -= 1
    assert stats.gate_b0(overlap)["decision"] == "FUTILITY_STOP"
    rows = _histories()
    assert stats.futility_b(rows[:80]) == []
    for gate in (stats.gate_b1, stats.gate_b2_idm, stats.gate_b3_idm, stats.gate_b4_idm):
        assert gate(rows)["decision"] == "PASS"
    for r in rows:
        r["D"].update(w_survived=False, usable=False)
        r["S"]["discordant"] = r["D"]["discordant"]
        r["U"]["four"] = r["stratum"] != 1
    assert stats.gate_b1(rows, before_scoring=True)["decision"] == "FUTILITY_STOP"
    assert stats.gate_b2_idm(rows)["failed"] == ["S"]
    assert stats.gate_b3_idm(rows)["failed"] == ["oriented_pair"]
    assert stats.gate_b4_idm(rows)["failed"] == ["usable"]
    assert set(stats.futility_b(rows[:399])) >= {"gain_S", "survival", "usable"}


def test_generation_bound_optimistically_keeps_unmeasured_slots_and_ties():
    rows = _histories()
    slots = []
    for i, r in enumerate(rows):
        slot = {k: r[k] for k in ("token", "parent", "stratum")}
        slot["selected"] = {}
        for k in stats.RULES:
            key = "D" if k == "D" and i < 12 else "shared"
            slot["selected"][k] = dict(anchor_hash=key)
            r[k]["anchor"] = key
        slots.append(slot)
    assert stats.possible_b1(slots, [])["decision"] == "PASS"
    rows[0]["D"]["four"] = False
    check = stats.possible_b1(slots, rows[:1])
    assert check["decision"] == "FUTILITY_STOP"
    assert set(check["failed"]) == {"distinct_U", "distinct_S"}
