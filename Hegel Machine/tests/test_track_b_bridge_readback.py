"""Turn 19 raw measurement custody, B1 clocks and crossed geometry."""

from decimal import Decimal
import json
import math

import numpy as np
import pandas as pd
import pytest

from hegel_machine.track_b import bridge_b255 as bridge, bridge_eval as evaluator
from hegel_machine.track_b.bridge_replay import _snapshot, fixture_timing, replay, request_envelopes
from hegel_machine.track_b.p0_closure import PILOT_DIR


@pytest.fixture(scope="module")
def knots():
    path = PILOT_DIR / "live_lt_aeon_dlpv_c3_v2/pilot_calibration.json"
    if not path.is_file():
        pytest.skip("Requires sealed C3-v2 knots")
    return evaluator.load_knots(path)


@pytest.mark.parametrize("metadata", [{}, {"requests": []}, {"requests": None}, {"requests": [{}]},
                                        {"requests": [{}, {}]}])
def test_b1_missing_or_malformed_request_timing_keeps_the_entire_response(knots, metadata):
    clock = fixture_timing("B1")
    del clock["requests"]
    clock.update(metadata)
    rows = bridge.simulate_rows("B1", knots)
    result = replay("B1", [rows], knots, timing=clock)
    assert result["stopped"] and not result["passed"]
    assert result["planned"] == result["attempted"] == result["received"] == 1
    record, = result["private"]["raw"]
    assert len(record["rows"]) == 228
    assert record == dict(request=0, rows=rows, sha256=bridge.digest(rows))


@pytest.mark.parametrize("envelopes", [[], [[]]])
def test_no_response_and_one_empty_response_have_distinct_custody(envelopes):
    result = replay("B1", envelopes, {})
    assert result["stopped"] and not result["passed"]
    assert result["planned"] == result["attempted"] == 1
    assert result["received"] == len(envelopes)
    assert "unpartitioned_payload" not in result["private"]
    assert result["private"]["raw"] == [dict(request=0, rows=[], sha256=bridge.digest([]))] * len(envelopes)


@pytest.mark.parametrize("key,cast", [
    ("block", np.str_), ("label", np.str_), ("index", np.int64),
    ("blue", np.int64), ("blue", float), ("diode_vis_3", bool),
])
def test_b1_identity_and_discrete_values_require_the_planned_scalar_type(knots, key, cast):
    rows = bridge.simulate_rows("B1", knots)
    original = rows[-1][key]
    rows[-1][key] = cast(original)
    assert rows[-1][key] == original and type(rows[-1][key]) is not type(original)
    with pytest.raises(ValueError):
        bridge.validate_request("B1", 0, rows)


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


@pytest.mark.parametrize("invalid,payload", [
    (np.float64("nan"), "nan"), (np.float64("inf"), "inf"), (np.float64("-inf"), "-inf"),
    (np.int64(42), 42), (np.float32(12.5), 12.5), (np.float64(2.), 2.), (np.bool_(True), True),
    (pd.NA, None), (np.ma.masked, None), (Decimal("12.500"), "12.500"),
    (np.str_("123"), dict(text="123", raw_hex=np.str_("123").tobytes().hex())), (np.bytes_(b"123"), "313233"),
    (b"\x00\xff", "00ff"), (bytearray(b"\xff"), "ff"), (np.array([1., np.nan]), [1., "nan"]),
    ({1, 2}, "set"),
])
def test_p1_b_numpy_prefix_keeps_all_received_rows_without_repairing_input(knots, invalid, payload):
    name = bridge.pair_name(True, 332)
    rows = bridge.simulate_rows(name, knots)
    rows[5]["angle_1"] = invalid
    result = replay(name, request_envelopes(name, rows), knots)
    assert result["received"] == 1 and result["diagnostic_reached"] is False
    assert result["passed"] is False and result["public"] == {}
    record, = result["private"]["raw"]
    stored = payload if isinstance(invalid, np.floating) and not np.isfinite(invalid) else {
        "__custody_type__": f"{type(invalid).__module__}.{type(invalid).__qualname__}", "value": payload,
    }
    expected = rows[:5] + [dict(rows[5], angle_1=stored)]
    assert record == dict(request=0, rows=expected, sha256=bridge.digest(expected))
    assert rows[5]["angle_1"] is invalid
    sealed = json.loads(bridge.canonical(result["private"]["raw"]))
    restored = replay(name, [entry["rows"] for entry in sealed], knots)
    assert restored == result and bridge.digest(restored) == bridge.digest(result)


def test_numpy_text_and_bytes_keep_trailing_nuls_and_bypass_conversion_hooks():
    class Text(np.str_):
        def __str__(self):
            return "substitute"

    class Bytes(np.bytes_):
        def __bytes__(self):
            return b"substitute"

    for text in ("123", "123\x00"):
        raw = text.encode()
        for value, expected in ((Text(text), dict(text="123", raw_hex=np.str_(text).tobytes().hex())),
                                (Bytes(raw), raw.hex())):
            sealed = _snapshot(value)
            assert sealed["value"] == expected
            assert _snapshot(json.loads(bridge.canonical(sealed))) == sealed
    assert _snapshot(np.str_("123")) != _snapshot(np.str_("123\x00"))
    for empty, nul in ((Text(""), Text("\x00")), (Bytes(b""), Bytes(b"\x00"))):
        assert _snapshot(empty)["value"] == (dict(text="", raw_hex="") if isinstance(empty, str) else "")
        assert _snapshot(empty) != _snapshot(nul)
        assert _snapshot(_snapshot(empty)) == _snapshot(empty)


def test_malformed_payload_keeps_mixed_keys_and_does_not_stringify_objects():
    class Opaque:
        @property
        def __class__(self):
            raise TypeError("unexpected introspection")

        def __repr__(self):
            raise AssertionError("custody must never stringify arbitrary objects")

        __str__ = __repr__

    payload = {1: Opaque(), "1": np.int64(7)}
    payload["loop"] = payload
    sealed = _snapshot(payload)
    assert sealed["__custody_type__"] == "builtins.dict"
    entries = dict(sealed["value"])
    assert entries[1]["value"] == Opaque.__qualname__
    assert entries["1"] == {"__custody_type__": "numpy.int64", "value": 7}
    assert entries["loop"] == {"__custody_type__": "builtins.dict", "value": "<cycle>"}
    assert _snapshot(json.loads(bridge.canonical(sealed))) == sealed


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
