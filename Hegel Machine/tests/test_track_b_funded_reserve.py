"""Audit P1-3 and P2-5. All replacement slots are offline potential outcomes."""

from dataclasses import replace
from math import comb

import numpy as np
import pytest
from scipy.stats import beta

from hegel_machine.track_b import p1_planning as plan, p1_study as study
from hegel_machine.track_b.p0_closure import CHILD_DIR, PILOT_DIR
from hegel_machine.track_b.simulator import load_engineering_planning_import
from track_b import run_p1_r58_packing_study as report


FUNDED = "exogenous_5pct_funded_reserve"
SLOW_FUNDED = "slow_tail_5pct_funded_reserve"


@pytest.fixture(scope="module")
def engineering():
    path = PILOT_DIR / CHILD_DIR / "pilot_calibration.json"
    if not path.exists():
        pytest.skip("Requires the sealed C3-v5 summary")
    return load_engineering_planning_import(path)


def test_combined_adaptive_path_doubles_thermal_slope_and_preserves_slow_timing(engineering, monkeypatch):
    original = study._Bench
    benches = []

    def observe_bench(*args):
        benches.append(original(*args))
        return benches[-1]

    monkeypatch.setattr(study, "_Bench", observe_bench)
    model = plan.planning_model(engineering)
    profile = study.run2_mk2_profile(.01103, probe_angle_deg=model.probe_angle_deg)
    for law in ("nominal", "doubled_noise_drift", "slow_tail_timing", "combined"):
        study._adaptive_path(model, engineering.peak_counts, profile, "B", (1, "ProbeNow"), law, 42)
    nominal, doubled, slow, combined = benches
    assert nominal.params.thermal_slope == pytest.approx(2.1311560652823937e-5)
    assert combined.slow and slow.slow and not doubled.slow
    assert combined.params.noise_factor == doubled.params.noise_factor == 2
    assert combined.params.thermal_slope == doubled.params.thermal_slope == 2 * nominal.params.thermal_slope
    assert combined.duration(.2, 1.) == slow.duration(.2, 1.)


@pytest.mark.parametrize("design,bookings,reserve", [
    (plan.P1Design(plan.ADAPTIVE), 96, 9),
    *((plan.P1Design(plan.LOCKED, m), 48 // m, f) for m, f in zip(plan.PACKING, (5, 3, 2, 1))),
    *((plan.P1Design(plan.LOCKED, m, risk_model=plan.PAIR_RISK), 48 // m, f)
      for m, f in zip(plan.PACKING, (5, 6, 6, 7))),
])
def test_funded_completion_matches_audit_and_no_reserve_diagnostic(design, bookings, reserve):
    # Equivalent independent binomial tail on the total number of priced slots.
    success = .95 ** design.pairs_per_booking if design.risk_model == plan.PAIR_RISK else .95
    p = sum(comb(bookings + reserve, i) * (1 - success)**i * success**(bookings + reserve - i)
            for i in range(reserve + 1))
    y = np.zeros((20000, design.n, 2))
    bare, base = study._availability(design, "exogenous_5pct_failure", np.random.default_rng(17), y)
    done, audit = study._availability(design, FUNDED, np.random.default_rng(17), y)
    assert bare.mean() == pytest.approx(success**bookings, abs=.01)
    assert done.mean() == pytest.approx(p, abs=.006)
    assert np.all(~bare | done)
    assert audit["model_completion_probability"] == pytest.approx(p, abs=1e-12)
    assert audit["extra_booking_count_p95"] == reserve
    assert audit["reserve_exhausted_trials"] == len(y) - done.sum()
    assert audit["reserve_slots_used"] <= len(y) * reserve
    assert audit["reserve_slots_used"] == audit["reserve_slot_losses"] + audit["completed_replacements"]
    assert audit["whole_slot_losses"] == base["whole_slot_losses"] + audit["reserve_slot_losses"]
    assert audit["automatic_retries"] == 0


@pytest.mark.parametrize("m,slots", [(4, 6), (8, 7)])
def test_pair_risk_uses_priced_slots_and_fingerprint_across_stresses(engineering, m, slots):
    design = plan.P1Design(plan.LOCKED, m, risk_model=plan.PAIR_RISK)
    cost = plan.packing_cost(m, risk_model=plan.PAIR_RISK)
    _, audit = study._funded_replacements(
        design, np.zeros((1, design.bookings), dtype=bool), np.random.default_rng(1))
    assert audit["extra_booking_count_p95"] == cost["extra_booking_count_p95"] == slots
    result = study.run_comparison(engineering, design, replicates=100, draws=39)
    fitted = replace(design, safeguards=result["guard"])
    session = replace(fitted, risk_model=plan.SESSION_RISK)
    assert result["design_fingerprint"] == fitted.design_fingerprint(engineering.calibration_sha256)
    assert result["design_fingerprint"] != session.design_fingerprint(engineering.calibration_sha256)
    assert result["design_contract"]["cost_model"]["risk_model"] == plan.PAIR_RISK
    rng = np.random.default_rng([20261220, m, 3])
    expected = (rng.random((100, design.bookings)) < 1 - .95**m).sum(1)
    viable = (rng.random((100, slots)) >= 1 - .95**m).sum(1)
    for label in ("exogenous_5pct_failure", FUNDED, SLOW_FUNDED):
        row = result["stresses"][label]
        assert row["missing"]["initial_slot_losses"] == expected.sum()
        if label == "exogenous_5pct_failure":
            assert row["completion_rate"] == (expected == 0).mean()
        else:
            assert row["missing"]["extra_booking_count_p95"] == slots
            assert row["completion_rate"] == (expected <= viable).mean()


class ScheduledLosses:
    """Five trials with 12 planned slots followed by two reserve slots."""
    def random(self, shape):
        n, width = shape
        assert n == 5
        values = np.ones(shape)
        if width == 12:
            # No loss, one loss, last-slot success, exhausted, both reserves lost.
            values[1:, 1] = 0
            values[2:4, 4] = 0
        else:
            assert width == 2
            values[:2, 1] = 0  # unused, must never be charged
            values[3:, 0] = 0
            values[4, 1] = 0
        return values


def test_preassigned_failures_consume_slots_and_keep_observed_matches():
    d = plan.P1Design(plan.LOCKED, 4)
    y = np.arange(5 * 48 * 2).reshape(5, 48, 2)
    complete, audit = study._availability(d, FUNDED, ScheduledLosses(), y)
    assert complete.tolist() == [True, True, True, False, False]
    assert audit["reserve_slots_used"] == 7 and audit["completed_replacements"] == 4
    assert audit["reserve_slot_losses"] == 3 and audit["reserve_exhausted_trials"] == 2
    assert audit["matched_units_on_incomplete_calendars"] == 88
    # Fixed booking priority. A success after a lost reserve fills booking 1 first.
    retained = np.concatenate([np.delete(y[3], np.s_[16:20], axis=0), np.delete(y[4], np.s_[4:8], axis=0)])
    assert audit["retained_effect_sum"] == retained.sum(axis=0).tolist()
    assert audit["completed_paths"] == (3 * 48 + 88) * 2
    assert audit["automatic_retries"] == 0


def test_funded_unconditional_power_and_boundaries_include_exhaustion(engineering):
    result = study.run_comparison(engineering, plan.P1Design(plan.LOCKED, 4), replicates=256, draws=59)
    rows = result["stresses"]
    assert rows["exogenous_5pct_failure"]["completion_rate"] < rows[FUNDED]["completion_rate"] < 1
    for label, base in ((FUNDED, "nominal"), (SLOW_FUNDED, "slow_tail_timing")):
        row = rows[label]
        assert row["conditional_full_data_power"] == rows[base]["power"]
        assert row["missing"]["reserve_exhausted_trials"] == 256 * (1 - row["completion_rate"])
        assert row["power"]["hits"] <= 256 * row["completion_rate"]
        hits = row["power"]["hits"]
        assert row["power"]["lcb95"] == pytest.approx(beta.ppf(.05, hits, 257 - hits))
        for null in ("low_zero", "high_zero", "corner", "marginal_low", "marginal_high"):
            rejection = row["boundary_type_i"][null]
            assert rejection["replicates"] == 256
            assert rejection["hits"] <= rows[base]["boundary_type_i"][null]["hits"]
    assert rows[FUNDED]["power"]["rate"] == rows[FUNDED]["completion_rate"]
    assert rows[FUNDED]["missing"]["reserve_exhausted_trials"] == rows[SLOW_FUNDED]["missing"]["reserve_exhausted_trials"]


@pytest.mark.parametrize("m,expected", [(2, [2949, 3139, 3679]), (4, [2398, 2612, 3156])])
def test_turn17b_four_request_envelope(m, expected):
    costs = report.economy_costs(m)
    assert [v["with_400_bridge_incl_reserve"] for v in costs.values()] == expected
    assert all(v["requests_per_pair"] == 4 and v["risk_model"] == plan.SESSION_RISK for v in costs.values())
    assert all(v["extra_wait_s_per_path"] == 0 for v in costs.values())
