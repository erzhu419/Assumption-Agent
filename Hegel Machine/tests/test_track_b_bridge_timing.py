"""Independent device-span arithmetic for the Turn 19 admission audit."""
from dataclasses import asdict
from decimal import Decimal

import pytest

from hegel_machine.track_b import bridge_b255 as bridge, bridge_replay as replay, bridge_timing as timing
from hegel_machine.track_b.bridge_eval import load_knots
from hegel_machine.track_b.p0_closure import PILOT_DIR


def _clock(name, q, increments):
    rows = [r for r in bridge.frame_map(name) if r["request"] == q]
    elapsed = Decimal(0)
    for row, duration in zip(rows, increments, strict=True):
        elapsed += Decimal(str(duration))
        row["timestamp"] = float(10_000 + elapsed)
    return rows, float(elapsed + Decimal("7.1"))


def test_elapsed_must_cover_measured_boot_and_remaining_work_never_bills_it_again():
    model = timing.STRESS.observe(boot=28.)
    elapsed = timing.PREOPEN + model.boot
    before = timing.boundary("B1", 0, observed=model, elapsed=0., deadline_remaining=90., boot_complete=False)
    with pytest.raises(ValueError, match="invalid opening"):
        timing.boundary("B1", 0, observed=model, elapsed=elapsed-.001, deadline_remaining=90.)
    after = timing.boundary("B1", 0, observed=model, elapsed=elapsed, deadline_remaining=90.-elapsed)
    assert after["margin_s"] == pytest.approx(1.915455, abs=1e-6)
    assert after["margin_s"] == pytest.approx(before["margin_s"])
    assert after["remaining_s"] == pytest.approx(before["remaining_s"] - elapsed)


def test_elapsed_reserves_extra_boot_preopen_host_and_cleanup_against_both_clocks():
    clock = replay.fixture_timing("B1")
    baseline = replay._admit("B1", clock, [{}])
    clock.update(preopen_s=6., close_s=7.)
    raised = replay._admit("B1", clock, [{"boot": 28.}])
    assert raised["margin_s"] == pytest.approx(baseline["margin_s"] - 3.)
    for deadline, close in ((86., 7.), (120., 11.)):
        clock.update(deadline_s=deadline, close_s=close)
        with pytest.raises(ValueError, match="cap or deadline"):
            replay._admit("B1", clock, [{"boot": 28.}])


def test_measured_intervention_motion_and_corrected_request_overhead():
    name = bridge.pair_name(True, 332)
    # Request 3 starts after the +332 remedy at -15.3 degrees. Its reset
    # traverses 13.3875 degrees across three motor writes and two mode SETs.
    rows, wall = _clock(name, 3, [
        .175 + 13.3875*.013 + .2, .135, .135, .135,
        .065 + 50.7375*.013 + .2, .055 + .2,
    ])
    observed = timing.derive_timing(name, 3, rows, wall, timing.STRESS)
    assert observed == pytest.approx(dict(first=.2, cadence=.135, motion=.013, overhead=7.1), abs=1e-12)
    raised = timing.STRESS.observe(**observed)
    assert raised.observe(**asdict(timing.BASE)) == raised


def test_unseen_anchor_and_both_macro_moves_use_prior_rates():
    name = bridge.pair_name(True, 332)
    # Macro starts with a bare observation. Only motion is identifiable
    # from these two moving intervals given the prior stationary rate.
    current = timing.STRESS.observe(cadence=.135, first=.2)
    move = .055 + 30.0375*.013 + .2
    rows, wall = _clock(name, 1, [.135, move, move])
    observed = timing.derive_timing(name, 1, rows, wall, current)
    assert observed == pytest.approx(dict(motion=.013, overhead=7.1), abs=1e-12)
    rows[1]["timestamp"] = rows[0]["timestamp"]
    with pytest.raises(ValueError, match="order"):
        timing.derive_timing(name, 1, rows, wall, current)


def test_t19_unreported_slow_cadence_reprices_remaining_b2_sweep():
    path = PILOT_DIR / "live_lt_aeon_dlpv_c3_v2/pilot_calibration.json"
    if not path.is_file():
        pytest.skip("Requires sealed C3-v2 knots")
    part = bridge.simulate_rows("B2", load_knots(path))[:176]
    record = replay.fixture_timing("B2")["requests"][0]
    count = 0
    for row in part:
        count += 1 - row["intervention"]
        row["timestamp"] += .020 * count
    assert count == 153
    record["wall_s"] += 3.060
    elapsed = 32 + record["wall_s"] + record["host_s"]
    admission = dict(elapsed=elapsed, deadline_remaining=110-elapsed, host_spent=record["host_s"])
    prior = timing.STRESS.observe(**record["observed"])
    before = timing.boundary("B2", 1, observed=prior, **admission)
    assert before["margin_s"] == pytest.approx(.938994, abs=1e-6)
    rates = timing.derive_timing("B2", 0, part, record["wall_s"], prior)
    assert rates["cadence"] == pytest.approx(.131, abs=1e-12)
    assert rates["first"] == pytest.approx(.158, abs=1e-12)
    assert rates["motion"] == pytest.approx(.0098, abs=1e-8)
    assert rates["overhead"] == pytest.approx(4.516421, abs=1e-6)
    with pytest.raises(ValueError, match="cap or deadline"):
        timing.boundary("B2", 1, observed=prior.observe(**rates), **admission)
