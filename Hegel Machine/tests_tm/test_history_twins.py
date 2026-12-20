"""Cohort definitions, shared information and gate thresholds for Phase 1D."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest

from hegel_drive_tm import panel_a, solvers, verifier
from hegel_drive_tm.phase1 import history_twins as h


def test_three_way_obstruction_is_not_an_unsolvable_history():
    sets = [{"A", "R_F"}, {"R_M", "R_F"}, {"A", "R_M"}]
    joint = h.intersections(sets)
    assert joint["empty"] and joint["conflict"] and joint["higher_order"] == [[0, 1, 2]]
    assert h.intersections(sets[:2])["common"] == ["R_F"]
    unsolvable = h.intersections([[], ["A"]])
    assert unsolvable["individually_unsolvable"] == 1 and not unsolvable["conflict"]
    assert not h.intersections([])["empty"]


def test_robust_optimum_ranks_task_then_worst_margin_then_comfort():
    names = ["A", "R_F", "R_M"]
    w = dict(safe_actions=names, task_actions=names[1:], modes={})
    for i in range(2):
        w["modes"][i] = {a: dict(progress_margin_m=10, comfort=5) for a in names}
    assert h.optimal_action(w) == "R_F"
    w["modes"][0]["R_F"]["comfort"] = 6
    assert h.optimal_action(w) == "R_M"
    w["modes"][1]["R_M"]["progress_margin_m"] = 9
    assert h.optimal_action(w) == "R_F"
    w["safe_actions"] = []
    assert h.optimal_action(w) is None


def test_fixed_terminal_pair_runs_all_actions_and_independent_e3(monkeypatch):
    block = replace(panel_a.fixture(2, 2), speed=4.5)
    z = solvers.terminal(block, 0, verifier.counts())
    t, v, d = z["tau"], z["states"][1][3], block.side*z["states"][1][1]
    def probe(b, query, diagnostics):
        assert b == block and query == z
        diagnostics["invalid_witnesses"] = 0
        return [dict(eta=[d+v*t-.5*a*t*t, v-a*t, a]) for a in (-.5, 0.)]

    monkeypatch.setattr(h.fibers, "histories", probe)
    row = h.study_target(block, z)
    base, alt = row["v3"], row["E3"]
    assert base["changes"]["W_collision"] == 1 and base["visibility"]["range_ticks"] == 1
    assert base["identical_prefix_fraction"] == 1
    pair, = base["pairs"]
    assert pair["last_effective_tick"] is not None
    assert all(tick < pair["last_effective_tick"] for tick in pair["first_predicate_difference"].values())
    for cohort, regimes in ((base, 3), (alt, 4)):
        assert len(cohort["worlds"]) == 2 and not cohort["prefix_violations"]
        for w in cohort["worlds"]:
            assert len(w["modes"]) == regimes and all(len(m)==7 for m in w["modes"].values())
    stats = h.summarize([row])
    assert stats["gate"]["decision"] == "HOLD"
    assert stats["metrics"]["W_collision"]["ci95"] == [1., 1.]
    assert stats["metrics"]["E3_W_collision"]["rate"] == 0.
    assert stats["metrics"]["W_collision_identical_prefix"]["rate"] == 1.
    altered = deepcopy(base["worlds"])
    altered[0]["modes"]["B0_commit"]["A"]["takeover_command"] = [-999, 0]
    assert h._invariance(altered) > 0


def test_bootstrap_resamples_whole_parents_with_unequal_support(monkeypatch):
    rows = [dict(parent=str(i), n=int(i == 0)) for i in (0, 0, 0, 1)]
    monkeypatch.setattr(h, "_measures", lambda row: {"W": (row["n"], 1), "undefined": (0, 0)})
    stats = h._bootstrap(rows)
    assert stats == h._bootstrap(rows)
    assert stats["W"] == dict(rate=.75, defined_draws=10000, numerator=3., denominator=4,
                              ci95=[0., 1.])
    assert stats["undefined"]["ci95"] is None and stats["undefined"]["defined_draws"] == 0


def test_locked_gate_and_fail_closed_integrity():
    s = dict(invalid_witnesses=0, prefix_violations=0, execution_mismatches=0, targets=400,
             full_allocation=True, missing_E3=0, two=250, four=150, parents=15,
             discordant_mechanisms=2, metrics=dict(
                 W_collision=dict(rate=.10, ci95=[.051, .2]),
                 E3_W_collision=dict(rate=.50, numerator=13)))
    assert h.gate(s)["decision"] == "GO"
    for key in ("invalid_witnesses", "prefix_violations", "execution_mismatches"):
        assert h.gate(dict(s, **{key: 1}))["decision"] == "STOP"
    for key in ("two", "four", "parents", "discordant_mechanisms"):
        assert h.gate(dict(s, **{key: s[key]-1}))["decision"] == "HOLD"
    s["metrics"]["W_collision"]["ci95"][0] = .05
    assert h.gate(s)["failed"] == ["lower_bound"]
    s["metrics"]["E3_W_collision"].update(rate=0., numerator=0)
    assert h.gate(s)["decision"] == "STOP"
    assert h.gate(dict(s, missing_E3=1))["decision"] == "HOLD"
    with pytest.raises(ValueError):
        h.summarize([])

