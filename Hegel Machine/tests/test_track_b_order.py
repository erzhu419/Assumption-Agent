"""Audit P2-3 and P2-4. Check the allocation and its whole-booking bootstrap."""

from collections import Counter

import numpy as np
import pytest

from hegel_machine.track_b import p1_planning as plan, p1_study as study
from hegel_machine.track_b.p0_closure import CHILD_DIR, PILOT_DIR
from hegel_machine.track_b.simulator import load_engineering_planning_import


@pytest.mark.parametrize("m,expected", [(2, (6, 6, 6, 6)), (4, (9, 9, 9, 9)), (8, (11, 10, 10, 11))])
def test_cross_pair_predecessors_and_period_balance(m, expected):
    design = plan.P1Design(plan.LOCKED, m)
    transitions = ((True, True), (True, False), (False, True), (False, False))
    for seed in ([20261220, m, 1, 5], *range(64)):
        calendar = plan.booking_calendar(design, np.random.default_rng(seed))
        # Count only the last arm of a pair followed by the next pair's first arm.
        counts = Counter((not a.probe_first, b.probe_first)
                         for row in calendar for a, b in zip(row, row[1:]))
        assert tuple(counts[key] for key in transitions) == expected
        for period in zip(*calendar, strict=True):
            assert sum(pair.probe_first for pair in period) == len(period) // 2
            faults = Counter(p.state for p in period)
            assert faults["B"] == len(period) // 2
            assert abs(faults["A_plus"] - faults["A_minus"]) <= 1
        if m >= 4:
            for row in calendar:
                for j in range(0, m, 4):
                    quartet = row[j:j+4]
                    assert Counter(p.state for p in quartet) == {"A_plus": 1, "A_minus": 1, "B": 2}
                    assert sum(p.probe_first for p in quartet) == 2
                    assert sum(p.probe_first for p in quartet if p.state == "B") == 1


@pytest.mark.parametrize("m", plan.PACKING)
def test_pure_order_effect_cancels_in_every_booking_and_day_resample(m):
    design = plan.P1Design(plan.LOCKED, m)
    calendar = plan.booking_calendar(design, np.random.default_rng([20261220, m, 1, 5]))
    groups = study._booking_strata(calendar)
    # Within any stratum, every possible draw preserves the joint order and fault counts.
    for group in groups:
        composition = [Counter((p.state, p.probe_first) for p in calendar[i]) for i in group]
        assert len(group) >= 2 and all(c == composition[0] for c in composition)
    pair_effect = np.array([[1. if p.probe_first else -1. for p in row] for row in calendar])
    assert pair_effect.sum() == 0.
    days = study._days(design)
    for n, strata in ((design.bookings, groups), (days, (np.arange(days),))):
        effect = pair_effect.reshape(n, -1).mean(axis=1)
        endpoints = np.stack([effect, effect], axis=1)[None]
        limits = study.session_bootstrap_t(endpoints, strata, np.random.default_rng(1), 199, (0., 0.))
        np.testing.assert_array_equal(limits, [[0., 0.]])


@pytest.mark.parametrize("m", (1, 2))
def test_locked_trial_uses_order_strata_for_the_audited_small_bookings(m):
    path = PILOT_DIR / CHILD_DIR / "pilot_calibration.json"
    if not path.is_file():
        pytest.skip("Requires the sealed C3-v5 summary")
    engineering = load_engineering_planning_import(path, verify_local_custody=False)
    design = plan.P1Design(plan.LOCKED, m)
    rng = np.random.default_rng([20261220, m, 1, 5])
    calendar = plan.booking_calendar(design, rng)
    trial = study._locked_trials(design, engineering, calendar, "signed_carryover", rng, 1)
    for actual, expected in zip(trial.groups, study._booking_strata(calendar), strict=True):
        np.testing.assert_array_equal(actual, expected)
