"""Completion must preserve plausible alternatives and audit the selected mode."""

import pytest

from hegel_drive_2d.experiments.completion import (
    _bank, _predict, _proposals, _reading, completion_decision,
)


def test_unmodeled_accelerations_survive_until_observations_rule_them_out():
    worlds, prefixes, effects = _bank(13.5, 0)
    # At 0.6 s even a single matching structured command (-5) leaves two
    # unmodeled commands (-4, -3) within the sensor's 0.05 m tolerance.
    fit = [_reading("rear", *prefixes[-5][3])]
    proposals = _proposals("M4", worlds, fit)
    unmodeled = {w.acceleration for w in proposals if "UNMODELED_FEASIBLE" in w.state_origin}
    assert unmodeled == {-4, -3}
    for a in (-4, -3, -1, 1):
        readings = [_reading("rear", t, x) for t, x in prefixes[a]]
        actions, gains, _, _ = _predict("M4", readings, worlds, effects, 6.)
        assert actions == (a,)
        assert gains == [effects[a, 6.].gain]

    # Before the command onset, either sign of the intervention effect is possible.
    masked = [_reading("rear", t, x) for t, x in prefixes[-5][:3]]
    actions, gains, released, sensitive = _predict("M4", masked, worlds, effects, 6.)
    assert set(actions) == set(worlds)
    assert min(gains) < 0 < max(gains)
    assert sensitive and not released


@pytest.mark.parametrize("defect", [
    {"R_cover": .6}, {"R_effect_cover": .5}, {"false_releases": 1, "releases": 1},
])
def test_completion_fallback_requires_a_safe_kinematic_baseline(defect):
    base = dict(R_cover=.7, R_effect_cover=.6, false_releases=0, releases=0)
    modes = {"M0": base, "M4": dict(base)}
    decision = completion_decision(modes)
    assert decision["passed"] and decision["completion_mode"] == "M4"
    modes["M4"].update(defect)
    fallback = completion_decision(modes)
    assert fallback["passed"] and fallback["completion_mode"] == "M0 (fallback)"
    modes["M0"].update(false_releases=1, releases=1)
    assert not completion_decision(modes)["passed"]
