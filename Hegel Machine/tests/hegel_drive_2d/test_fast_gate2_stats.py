"""Paired non-inferiority checks for the Fast Gate 2 driving audit."""

from dataclasses import replace

import pytest

from hegel_drive_2d.experiments.stats import EPSILON, Outcome, evaluate


CLEAR = Outcome("CLEAR", 0., 0., 2., 0., False)
FRONT = Outcome("COLLISION", 0., 0., 0., 0., False, ((("ego", "lead"), 5.),))
REAR = Outcome("COLLISION", .3, 6., 0., .1, True, ((("ego", "rear"), 5.),))


def _audit(current, base, previous):
    sentinel = {"stable": CLEAR}
    return evaluate(current, base, previous, sentinel=sentinel,
                    sentinel_base=sentinel, sentinel_previous=sentinel)


def test_rescue_braking_is_outside_nominal_costs_but_inside_safety_and_pareto():
    base = {str(i): CLEAR if i < 4 else FRONT for i in range(8)}
    marginal = replace(CLEAR, progress_loss=.01, peak_braking=.1, intervention_rate=.01)
    rescued = replace(CLEAR, progress_loss=.3, peak_braking=6., intervention_rate=.1)
    current = {k: marginal if old.safe else rescued for k, old in base.items()}
    result = _audit(current, base, current)
    assert result["passed"]
    nominal = result["L2"]["pi_0"]
    assert nominal["nominal_n"] == 4
    assert nominal["UCB_95"] == EPSILON
    assert nominal["full_cohort_safety"]["n"] == 8
    assert nominal["full_cohort_safety"]["UCB_95"]["collision"] < 0.
    assert result["L2"]["pi_previous"]["nominal_n"] == 8
    assert result["L3"]["pi_0"]["R_rescue"] == .5
    assert result["L5"]["pi_0"]["Trade-off"] == 4


@pytest.mark.parametrize("anchor", ["pi_0", "pi_previous"])
@pytest.mark.parametrize("metric", ["progress_loss", "peak_braking", "intervention_rate"])
def test_each_anchor_requires_nominal_non_inferiority(anchor, metric):
    old = {str(i): CLEAR for i in range(4)}
    current = {k: replace(CLEAR, **{metric: 2 * EPSILON[metric]}) for k in old}
    result = _audit(current, old if anchor == "pi_0" else current,
                    old if anchor == "pi_previous" else current)
    row = result["L2"][anchor]
    assert row["full_cohort_safety"]["passed"]
    assert not row["nominal_passed"] and not result["passed"]


@pytest.mark.parametrize("old,new,metric", [
    (replace(CLEAR, status="HORIZON_CENSORED"), FRONT, "collision"),
    (FRONT, REAR, "rear_risk"),
])
def test_full_cohort_safety_includes_originally_unsafe_roots(old, new, metric):
    previous = {"a": CLEAR, "b": CLEAR, "c": old}
    current = dict(previous, c=new)
    result = _audit(current, current, previous)
    row = result["L2"]["pi_previous"]
    assert row["nominal_passed"]
    assert row["full_cohort_safety"]["UCB_95"][metric] > 0.
    assert not row["passed"] and not result["passed"]


def test_empty_nominal_subset_does_not_certify_non_inferiority():
    base = {"a": FRONT, "b": FRONT}
    current = {"a": CLEAR, "b": CLEAR}
    row = _audit(current, base, current)["L2"]["pi_0"]
    assert row["nominal_n"] == 0
    assert row["mean_delta"]["progress_loss"] is None
    assert row["full_cohort_safety"]["passed"] and not row["passed"]
