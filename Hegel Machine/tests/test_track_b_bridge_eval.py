"""Offline held-out B255 replay and independent objective arithmetic checks."""

from dataclasses import FrozenInstanceError
import json
import math

import pytest

from hegel_machine.track_b import bridge_b255 as bridge, bridge_eval as ev, bridge_replay as rr
from hegel_machine.track_b.p0_closure import PILOT_DIR


CALIBRATION = PILOT_DIR / "live_lt_aeon_dlpv_c3_v2/pilot_calibration.json"


@pytest.fixture(scope="module")
def knots():
    if not CALIBRATION.is_file():
        pytest.skip("Requires sealed C3-v2 L2 calibration")
    return ev.load_knots(CALIBRATION)


@pytest.fixture
def rows(knots):
    return bridge.simulate_rows("B2", knots)


def _selected(rows, label, local=0):
    return next(r for r in rows if r["label"] == label and r["local"] == local)


def _set_prediction(row, f, knots):
    row["ir_3"] = ev.inverse_fixture_ir(row, f, knots)
    assert ev.predict(row, knots) == pytest.approx(f)


def test_t19_opposing_restoration_errors_cannot_cancel(knots, rows):
    for i, value in zip((95, 109, 255, 269), (680, 621, 680, 621), strict=True):
        rows[i]["ir_3"] = value
    for i in (109, 255):
        rows[i]["vis_3"] = 440
    b2 = ev.evaluate_day("B2", rows, knots)
    assert not b2["passed"]
    assert set(b2["failures"]) == {f"{a}/+0.0000/R/restore: matched {gate}"
                                   for a in ("+1", "-1") for gate in ("individual", "mean")}
    matched = b2["roles"]["+0.0000/R/restore"]["matched_mean_by_sweep"]
    assert matched == pytest.approx({"+1": .0562669092, "-1": -.0562669092})
    b3 = ev.evaluate_day("B3", bridge.simulate_rows("B3", knots), knots)
    assert b3["passed"]
    combined = ev.evaluate_days(b2, b3)
    assert not combined["passed"] and "b255_evaluator_screen_passed" not in combined


@pytest.mark.parametrize("role", ["probe", "restore"])
@pytest.mark.parametrize("limit", [.010, .040])
def test_t19_centered_matched_guards_are_strict_at_first_sweep(knots, rows, role, limit):
    # Both modes pass the individual count gate against the same nominal truth.
    nominal = _selected(rows, f"+1/+0.0000/N/{role}")
    reduced = _selected(rows, f"+1/+0.0000/R/{role}")
    _set_prediction(nominal, 350., knots)
    _set_prediction(reduced, 350. + limit*719.5, knots)
    nominal["vis_3"] = 350. + limit*719.5/2
    result = ev.evaluate_sweep("B2", rows[:176], knots)
    gates = ["mean"] if limit == .010 else ["mean", "individual"]
    assert not result["passed"]
    assert result["failures"] == [f"+1/+0.0000/R/{role}: matched {gate}" for gate in gates]


def test_both_sealed_curves_and_exact_phase_boundary(knots, monkeypatch):
    for branch, angle, support in (("pos", ev.PHASE, (0., 718.2446712001276)),
                                   ("neg", math.nextafter(ev.PHASE, 0.), (3., 716.1279864099595))):
        def prediction(ir):
            return ev.predict(dict(angle_1_digital=0., angle_2_digital=angle, ir_3=ir), knots)

        curve = knots[branch]
        assert curve.ir_support == support
        assert tuple(map(prediction, curve.ir_3)) == curve.nominal_vis_3
        assert prediction(sum(curve.ir_3[1:3])/2) == pytest.approx(sum(curve.nominal_vis_3[1:3])/2)
        for ir in (math.nextafter(support[0], -1.), math.nextafter(support[1], math.inf),
                   math.nan, math.inf, False):
            with pytest.raises(ValueError, match="Unsupported"):
                prediction(ir)
        with pytest.raises(FrozenInstanceError):
            curve.ir_support = (0., 1000.)
    with pytest.raises(TypeError):
        knots["pos"] = knots["neg"]
    with pytest.raises(ValueError, match="encoder"):
        ev.predict(dict(angle_1_digital=math.nan, angle_2_digital=0, ir_3=300), knots)
    monkeypatch.setattr(type(CALIBRATION), "read_bytes", lambda self: b"{}")
    with pytest.raises(ValueError, match="SHA-256"):
        ev.load_knots(CALIBRATION)


@pytest.mark.parametrize("field,index,replacement", [
    ("ir_3", 2, 7.), ("ir_3", 0, 1.), ("nominal_vis_3", 1, -1.),
    ("nominal_vis_3", 5, math.nan), ("ir_support", 1, 720.),
])
def test_monotonicity_and_knot_range(knots, field, index, replacement):
    data = json.loads(CALIBRATION.read_bytes())["L2"]["f_cal_by_branch"]["B255"]["pos"]
    data[field][index] = replacement
    with pytest.raises(ValueError, match="branch calibration"):
        ev._curve("pos", data)


def test_blind_predictions_precede_every_outcome_and_one_to_one_join(knots, rows, monkeypatch):
    predicted = []
    original = ev.predict

    def record(row, curves):
        predicted.append((row["request"], row["index"]))
        return original(row, curves)

    class Audit(dict):
        def __getitem__(self, key):
            if key == "vis_3":
                assert len(predicted) == 332
            return super().__getitem__(key)

    monkeypatch.setattr(ev, "predict", record)
    for r in rows:
        if r["diode_vis_3"] == 0:
            r["vis_3"] = 99
    result = ev.evaluate_day("B2", list(map(Audit, rows)), knots)
    assert result["passed"] and len(set(predicted)) == 332
    reduced = [s for s in result["rows"] if "partner_index" in s]
    assert len(reduced) == 76 == len({(s["request"], s["partner_index"]) for s in reduced})
    for s in reduced:
        r = _selected(rows, s["label"], s["local"])
        ref = _selected(rows, s["label"].replace("/R/", "/N/"), s["local"])
        assert r["request"] == ref["request"] == s["request"]
        assert s["V"] == ref["vis_3"] != r["vis_3"]
        assert s["paired_dt_s"] == r["timestamp"] - ref["timestamp"] != 0.
        assert s["paired_ir_3"] == r["ir_3"] - ref["ir_3"]
        assert s["prediction_diff"] == (s["f"] - original(ref, knots))/bridge.SCALE
    for a in ("+1", "-1"):
        for sign in ("+", "-"):
            assert result["cells"][f"{a}/{sign}88.0875/N/cell"]["approach"] == int(sign+"1")


@pytest.mark.parametrize("change", ["absent", "duplicate", "mode", "day", "sweep", "role"])
def test_nominal_partner_cannot_be_replaced_or_borrowed(knots, rows, change):
    ref = _selected(rows, "+1/+0.0000/N/probe")
    if change == "absent":
        rows.remove(ref)
    elif change == "duplicate":
        rows[ref["index"]] = ref.copy() | {"index": ref["index"] - 1}
    elif change == "mode":
        ref["diode_vis_3"] = 0
    elif change == "day":
        ref["block"] = "B3"
    elif change == "sweep":
        ref["label"] = "-1/+0.0000/N/probe"
    else:
        ref["label"] = "+1/+0.0000/N/restore"
    result = ev.evaluate_day("B2", rows, knots)
    assert not result["passed"] and result["loss_interval"] == [0., 1.]


@pytest.mark.parametrize("angle,ir", [("-88.0875", 0.), ("+88.0875", 3.)])
def test_crossed_censor_retains_loss_and_wrong_remedy_contrast(knots, rows, angle, ir):
    label = f"+1/{angle}/N/cell"
    hit = _selected(rows, label)
    hit.update(ir_3=ir, vis_3=1)
    result = ev.evaluate_day("B2", rows, knots)
    assert result["passed"]
    s = _selected(result["rows"], label)
    assert s["censored"] and s["r"] is None and s["loss_interval"] == [0., 1.]
    assert s["worst_count_residual"] == max(s["f"], abs(s["f"] - 2))/719.5
    for k in ("1", "12"):
        branch = result["D_lock"][k]["states"]["A"+angle[0]]
        mistake = branch[str(int(angle[0]+"332"))]["shared"]["+1"]
        right = branch[str(-int(angle[0]+"332"))]["shared"]["+1"]
        assert mistake["loss_interval"][1] - mistake["loss_interval"][0] == pytest.approx(1/16)
        assert mistake["error_interval"][1] - mistake["error_interval"][0] == pytest.approx(2/16)
        assert right["worst"] < .010
    hit["angle_1_digital"] = bridge.deg(bridge.C) + 84.9999
    assert not ev.evaluate_day("B2", rows, knots)["passed"]


def test_unsupported_ir_never_imputed_and_stops_before_second_sweep(knots, rows):
    label = "+1/+50.7375/N/cell"
    _selected(rows, label)["ir_3"] = math.nextafter(716.1279864099595, math.inf)
    sweep = ev.evaluate_sweep("B2", rows[:176], knots)
    assert not sweep["passed"] and "unsupported IR" in sweep["failures"][0]
    result = ev.evaluate_day("B2", rows, knots)
    hit = _selected(result["rows"], label)
    assert hit["f"] is hit["r"] is hit["e"] is None and hit["loss_interval"] == [0., 1.]
    assert len(result["rows"]) == 332
    assert not result["passed"] and result["D_lock"]["1"]["states"]["A+"]["-332"]["unshared"]["worst"] > .01


@pytest.mark.parametrize("label", ["+1/-50.7375/N/probe", "+1/+0.0000/R/probe",
                                   "+1/+0.0000/N/cell", "+1/+37.3500/R/cell"])
def test_no_normal_floor_exemption(knots, rows, label):
    _selected(rows, label)["vis_3"] = 2
    assert not ev.evaluate_sweep("B2", rows[:176], knots)["passed"]


@pytest.mark.parametrize("label,indices,limit,failure", [
    ("+1/+37.3500/N/cell", [0], .040, "individual count error"),
    ("+1/-37.3500/N/cell", range(12), .010, "cell mean"),
    ("open", range(12, 16), .010, "centered tail"),
    ("+1/+0.0000/N/cell", range(8, 12), .010, "centered tail"),
])
def test_absolute_validation_limits_are_strict(knots, rows, label, indices, limit, failure):
    for i in indices:
        r = _selected(rows, label, i)
        r["vis_3"] = ev.predict(r, knots) - limit*719.5
    result = ev.evaluate_sweep("B2", rows[:176], knots)
    assert not result["passed"] and any(failure in f for f in result["failures"])


def test_crossed_worst_count_residual_equality(knots, rows):
    r = _selected(rows, "+1/-88.0875/N/cell")
    r["vis_3"] = 1
    _set_prediction(r, .04*719.5, knots)
    result = ev.evaluate_sweep("B2", rows[:176], knots)
    assert not result["passed"] and "individual count error" in result["failures"][0]


@pytest.mark.parametrize("n,limit,failure", [(1, .040, "matched individual"), (12, .010, "matched mean")])
def test_matched_prediction_gates_apply_even_when_both_count_errors_pass(knots, rows, n, limit, failure):
    for i in range(n):
        nominal = _selected(rows, "+1/-37.3500/N/cell", i)
        reduced = _selected(rows, "+1/-37.3500/R/cell", i)
        _set_prediction(nominal, 290., knots)
        _set_prediction(reduced, 290.+limit*719.5, knots)
        nominal["vis_3"] = 290.+limit*719.5/2
    result = ev.evaluate_sweep("B2", rows[:176], knots)
    assert not result["passed"] and len(result["failures"]) == 1 and failure in result["failures"][0]


@pytest.mark.parametrize("role", ["probe", "restore"])
def test_no_pooling_across_days_and_no_single_sweep_pass(knots, rows, role):
    day2 = bridge.simulate_rows("B3", knots)
    good = [ev.evaluate_day(name, day, knots) for name, day in (("B2", rows), ("B3", day2))]
    status = ev.evaluate_days(*good)
    assert "b255_evaluator_screen_passed" not in status and not status["qualified_for_p1"]
    assert not status["reference_population_qualified"] and "provenance" in status["failures"]
    assert not ev.evaluate_days(good[0], good[0])["passed"]
    assert not ev.evaluate_days(ev.evaluate_sweep("B2", rows[:176], knots), good[1])["passed"]
    bad = []
    for name, day, sign in (("B2", rows, 1), ("B3", day2, -1)):
        for a in ("+1", "-1"):
            r = _selected(day, f"{a}/+50.7375/N/{role}")
            r["vis_3"] = ev.predict(r, knots) + sign*.010*719.5
        result = ev.evaluate_day(name, day, knots)
        assert not result["passed"] and "role mean" in result["failures"][0]
        bad.append(result)
    both = ev.evaluate_days(*bad)
    assert set(both["failures"]) == {"B2", "B3"} and "b255_evaluator_screen_passed" not in both


def test_p2_01_relabeling_b2_does_not_establish_a_second_day(knots):
    a = ev.evaluate_day("B2", bridge.simulate_rows("B2", knots), knots)
    result = ev.evaluate_days(a, dict(a, block="B3"))
    assert not result["passed"] and "b255_evaluator_screen_passed" not in result


def test_all_nine_objective_contrasts_include_four_prefix_and_four_service_combinations(knots, rows):
    _selected(rows, "+1/+50.7375/N/cell")["vis_3"] += 4
    _selected(rows, "-1/+13.3875/N/cell", 7)["vis_3"] -= 3
    result = ev.evaluate_day("B2", rows, knots)
    assert result["passed"]
    cells = bridge.groups(result["rows"])
    for k in (1, 12):
        endpoint = result["D_lock"][str(k)]
        for state, x, mode in (("A+", 451, "N"), ("A-", -451, "N"), ("B", 0, "R")):
            for p in (-332, 0, 332):
                decisions = endpoint["states"][state][str(p)]
                combinations = decisions["combinations"]
                assert len(combinations) == 16
                for c in combinations:
                    def r(a, t, i):
                        return cells[f"{a:+d}/{bridge.deg(t):+.4f}/{mode}/cell"][i]["r"]

                    delta = r(c["prefix_align"], x, 0) - r(c["prefix_probe"], x, 0)
                    delta += sum(r(c["service_align"], x, i) - r(c["service_probe"], x+p, i) for i in range(k))
                    assert c["error_interval"] == pytest.approx([delta/16]*2)
                    assert c["loss_interval"][0] - c["nominal_loss_interval"][0] == pytest.approx(delta/16)
                assert decisions["unshared"]["worst"] == max(abs(c["error_interval"][0]) for c in combinations)
        intended = (("A+", "-332", .25), ("A-", "332", .25), ("B", "0", .5))
        worst = sum(w*endpoint["states"][s][p]["unshared"]["worst"] for s, p, w in intended)
        assert endpoint["weighted"]["unshared"]["worst"] == pytest.approx(worst)


def test_objective_equality_fails_with_all_count_errors_below_limits(knots, rows):
    delta = bridge.TARGET * .010 * 16 / 24
    for row in rows:
        for angle, sign in (("+50.7375", 1), ("+13.3875", -1)):
            if row["label"].endswith(f"/{angle}/N/cell"):
                row["vis_3"] = ev.predict(row, knots) + sign*delta
    result = ev.evaluate_day("B2", rows, knots)
    assert not result["passed"] and len(result["failures"]) == 2
    assert all("A+: objective error" in f for f in result["failures"])
    for pair in result["D_lock"]["12"]["states"]["A+"]["-332"]["shared"].values():
        assert pair["worst"] == pytest.approx(.010)
    assert ev.evaluate_sweep("B2", rows[:176], knots)["failures"] == ["K=12/+1/A+: objective error"]


@pytest.mark.parametrize("block,first", [("B2", 1), ("B3", -1)])
def test_single_sweep_matches_one_required_combination_without_issuing_a_day_pass(knots, block, first):
    rows = bridge.simulate_rows(block, knots)
    full = ev.evaluate_day(block, rows, knots)
    assert full["passed"] and "D_lock_partial" not in full
    for sweep, part in zip((first, -first), rr.request_envelopes(block, rows), strict=True):
        guard = ev.evaluate_sweep(block, part, knots)
        assert guard["passed"] and not guard["complete"] and "D_lock" not in guard
        assert guard["missing_sweeps"] == [f"{-sweep:+d}"]
        assert not ev.evaluate_days(guard, guard)["passed"]
        for k in ("1", "12"):
            partial = guard["D_lock_partial"][k]
            assert partial["sweep"] == sweep
            weighted = []
            for state, remedy, weight in (("A+", "-332", .25), ("A-", "332", .25), ("B", "0", .5)):
                combos = full["D_lock"][k]["states"][state][remedy]["combinations"]
                choice, = [c for c in combos if all(c[key] == sweep for key in
                           ("prefix_align", "prefix_probe", "service_align", "service_probe"))]
                interval = choice["error_interval"]
                worst = max(map(abs, interval))
                assert partial["states"][state] == dict(error_interval=interval, worst=worst)
                weighted.append(weight * worst)
            assert partial["weighted_worst"] == math.fsum(weighted)


@pytest.mark.parametrize("block,sweep", [("B2", 1), ("B3", -1)])
@pytest.mark.parametrize("sign", ["+", "-"])
@pytest.mark.parametrize("k,delta", [(1, 40), (12, 6)])
def test_first_sweep_irreversible_objective_breach_stops_before_next_request(knots, block, sweep, sign, k, delta):
    parts = rr.request_envelopes(block, bridge.simulate_rows(block, knots))
    for row in parts[0]:
        if row["local"] < k:
            if row["label"].endswith(f"/{sign}50.7375/N/cell"):
                row["vis_3"] += delta
            elif row["label"].endswith(f"/{sign}13.3875/N/cell"):
                row["vis_3"] -= delta
    guard = ev.evaluate_sweep(block, parts[0], knots)
    failure = f"K={k}/{sweep:+d}/A{sign}: objective error"
    assert failure in guard["failures"] and not guard["passed"]
    assert guard["D_lock_partial"][str(k)]["states"]["A"+sign]["worst"] > .010
    if k == 12:
        # Six counts per service breaches only the objective, with all cell guards passing.
        assert guard["failures"] == [failure]
    result = rr.replay(block, parts, knots)
    assert result["stopped"] and not result["passed"] and result["failed_sweep"] == guard
    assert result["missing_sweeps"] == [f"{-sweep:+d}"]
    assert result["attempted"] == result["received"] == 1 and result["planned"] == 2
    sealed, = result["private"]["raw"]
    assert len(sealed["rows"]) == 176 and sealed["sha256"] == bridge.digest(parts[0])


def test_first_sweep_weighted_gate_uses_sum_of_magnitudes(knots, rows):
    for r in rows[:176]:
        if r["label"].endswith(("/+50.7375/N/cell", "/-13.3875/N/cell")):
            r["vis_3"] += 7
        if r["label"].endswith(("/-50.7375/N/cell", "/+13.3875/N/cell")):
            r["vis_3"] -= 7
    guard = ev.evaluate_sweep("B2", rows[:176], knots)
    assert "K=12/+1: weighted objective error" in guard["failures"]
    assert guard["D_lock_partial"]["12"]["weighted_worst"] > .010


def test_unshared_B_weighted_bound_cannot_hide_behind_shared_proxy(knots, rows):
    for r in rows:
        if "/+0.0000/" in r["label"] and r["label"].endswith("/cell"):
            _set_prediction(r, 456. + (6.8 if r["request"] == 0 else -6.8), knots)
            if r["diode_vis_3"]:
                r["vis_3"] = 456
    result = ev.evaluate_day("B2", rows, knots)
    assert result["failures"] == ["K=12: weighted unshared objective error"]
    weighted = result["D_lock"]["12"]["weighted"]
    assert max(weighted[a]["worst"] for a in ("+1", "-1")) < .010 < weighted["unshared"]["worst"]


def test_second_request_uses_session_opening_for_drift_check(knots, rows):
    for r in rows[176:]:
        if r["label"] == "open":
            r["vis_1"] = 486
        elif r["label"] == "close":
            r["vis_1"] = 514
    opening = bridge.validate_request("B2", 0, rows[:176])
    assert ev.evaluate_sweep("B2", rows[176:], knots, opening=opening)["passed"]
    assert ev.evaluate_day("B2", rows, knots)["passed"]
