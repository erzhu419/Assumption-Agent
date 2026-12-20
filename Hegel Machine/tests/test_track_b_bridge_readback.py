"""Turn 19 raw measurement custody, B1 clocks and crossed geometry."""

import math

import numpy as np
import pytest

from hegel_machine.track_b import bridge_b255 as bridge, bridge_eval as evaluator
from hegel_machine.track_b.bridge_replay import replay, request_envelopes
from hegel_machine.track_b.p0_closure import PILOT_DIR


@pytest.fixture(scope="module")
def knots():
    path = PILOT_DIR / "live_lt_aeon_dlpv_c3_v2/pilot_calibration.json"
    if not path.is_file():
        pytest.skip("Requires sealed C3-v2 knots")
    return evaluator.load_knots(path)


@pytest.mark.parametrize("column,invalid", [
    ("angle_1", math.nan), ("current_ls", math.inf), ("vis_3.1", -500),
    ("angle_2", -math.inf), ("angle_2", True), ("counter", False),
    ("ir_3.1", 10), ("pol_1.1", -52.65), ("timestamp.1", 1.),
    ("current_ls.17", 1.), ("unrecognized", 0.),
])
def test_p1_05_invalid_prefix_readback_is_sealed_and_stops_before_diagnostic(knots, column, invalid):
    name = bridge.pair_name(True, 332)
    rows = bridge.simulate_rows(name, knots)
    rows[5][column] = invalid
    result = replay(name, rows, knots)
    assert not result["passed"] and not result["diagnostic_reached"]
    assert result["received"] == 1 and result["public"] == {}
    record, = result["private"]["raw"]
    assert len(record["rows"]) == 6
    assert record["sha256"] == bridge.digest(record["rows"])
    assert record["rows"][5][column] == (invalid if math.isfinite(invalid) else str(invalid))


@pytest.mark.parametrize("invalid,stored", [
    (np.float64("nan"), "nan"), (np.float64("inf"), "inf"), (np.float64("-inf"), "-inf"),
    (np.int64(42), 42), (np.float32(12.5), 12.5), (np.bool_(True), True),
])
def test_p1_b_numpy_prefix_keeps_all_received_rows_without_repairing_input(knots, invalid, stored):
    name = bridge.pair_name(True, 332)
    rows = bridge.simulate_rows(name, knots)
    rows[5]["angle_1"] = invalid
    result = replay(name, request_envelopes(name, rows), knots)
    assert result["received"] == 1 and result["diagnostic_reached"] is False
    assert result["passed"] is False and result["public"] == {}
    record, = result["private"]["raw"]
    expected = rows[:5] + [dict(rows[5], angle_1=stored)]
    assert record == dict(request=0, rows=expected, sha256=bridge.digest(expected))
    assert type(record["rows"][5]["angle_1"]) is type(stored)
    assert rows[5]["angle_1"] is invalid
    bridge.canonical(result)


def test_p1_05_measured_and_standard_readbacks_share_pilot_schema(knots):
    from hegel_machine.track_b import remote_pilot

    name = bridge.pair_name(True, 332)
    prefix = bridge.simulate_rows(name, knots)[:6]
    assert set(prefix[0]) - bridge.ROW_METADATA == remote_pilot._L4A_MEASURED_COLUMNS
    assert bridge.STANDARD_COLUMNS == remote_pilot._L4A_STANDARD_COLUMNS
    extras = bridge.STANDARD_COLUMNS - bridge.MEASURED_COLUMNS
    for row in prefix:
        row.update(dict.fromkeys(extras, 0.))
    bridge.validate_request(name, 0, prefix)
    for key in extras:
        prefix[5][key] = math.nan
        with pytest.raises(ValueError, match="nonfinite"):
            bridge.validate_request(name, 0, prefix)
        prefix[5][key] = 0.
    del prefix[5]["angle_1"]
    with pytest.raises(ValueError):
        bridge.validate_request(name, 0, prefix)


@pytest.mark.parametrize("index,k", [(18, 1), (29, 12)])
@pytest.mark.parametrize("delta", [.020, -.020, .019999, -.019999, .020001, -.020001])
def test_p1_06_decimal_b1_paired_times_at_large_offset(knots, index, k, delta):
    rows = bridge.simulate_rows("B1", knots)
    for i, row in enumerate(rows):
        row["timestamp"] = round(row["timestamp"] + 10000 + (delta if i == index else 0), 6)
    result = replay("B1", rows, knots)
    endpoint = result["comparisons"][0]["endpoints"][str(k)]
    assert endpoint["delta_s"] == delta
    assert endpoint["passed"] is result["conditioning_screen_passed"] is result["passed"] is (abs(delta) < .020)


@pytest.mark.parametrize("echo,accepted", [(-89.9999, True), (-89.999901, True), (-89.999899, False)])
def test_p2_02_decimal_motor_echo_at_crossed_floor(knots, echo, accepted):
    rows = bridge.simulate_rows("B2", knots)
    rows[20].update(pol_1=echo, vis_3=1)
    assert bridge.crossed(rows[20]) is accepted
    screen = evaluator.evaluate_day("B2", rows, knots)
    assert screen["passed"] is accepted
    if accepted:
        row = next(r for r in screen["rows"] if r["index"] == 20 and r["request"] == 0)
        assert row["censored"] and row["loss_interval"] == [0., 1.]
