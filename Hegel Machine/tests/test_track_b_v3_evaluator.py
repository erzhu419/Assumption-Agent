"""Offline optical oracles. Only the first two tests depend on private evidence."""
import csv
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import socket
from statistics import fmean, median

from causalchamber import lab
import pytest

from hegel_machine.track_b import bridge_b255 as b, bridge_eval as frozen, bridge_replay
from hegel_machine.track_b_v3 import evaluator as ev, spec as s


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT.parent / "workflow/02_p0_pilot"
C3 = PILOT / "live_lt_aeon_dlpv_c3_v2"
B2 = PILOT / "bridge_b255_live_b2_r2/b2/raw_sdk_response_req0.csv"
KNOTS = s.synthetic_knots()


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    attempts = []

    def block(*args, **kwargs):
        attempts.append(True)
        pytest.fail("unexpected network or provider access")

    for name in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, name, block)
    for name in ("getaddrinfo", "create_connection", "gethostbyname"):
        monkeypatch.setattr(socket, name, block)
    monkeypatch.setattr(lab, "login", block)
    yield
    assert not attempts


def _private(path):
    if not path.exists() and not path.is_symlink():
        pytest.skip(f"private {path.name} absent")
    assert path.is_file()
    return path


def test_private_c3_reference():
    report = ev.verify_c3_v2_reference(_private(C3 / "0001_L2.csv"))
    assert report == dict(rows=68, med_vis1=10712.5, med_ir1=15626.5, bytes=165821,
                          sha256="a5e101b849d51245f3a5304825e6e793320c5b5872c88a4f52526d141bf32a02")


def test_private_b2_r2_development_replay_preserves_v1_failure():
    knots = frozen.load_knots(_private(C3 / "pilot_calibration.json"))
    raw = _private(B2).read_bytes()
    assert sha256(raw).hexdigest() == "421af936e522fde513f50c22a6dd5e1a7d0ad9519d537c5c35fbeba32b985997"
    rows = []
    source = csv.DictReader(StringIO(raw.decode("utf-8"), newline=""), strict=True)
    for record, expected in zip(source, b.frame_map("B2")[:176], strict=True):
        row = {k: float(v) for k, v in record.items()}
        for key, value in row.items():
            if key == "counter" or type(expected.get(key)) is int:
                assert value.is_integer()
                row[key] = int(value)
        row.update({key: expected[key] for key in b.ROW_METADATA})
        rows.append(row)
    held = frozen.evaluate_sweep("B2", rows, knots)
    archive = json.loads((ROOT / s.TURN60_ARCHIVE_FILE).read_bytes())["b2_r2_evidence"]
    assert held["failures"] == archive["failures"] and len(held["failures"]) == 6
    assert b.digest(held) == "f98745a9feacd48cc2c1c9c5bc399f13284713d8c1c0ac26e3337c4fc3719ec7"
    v3_rows = [dict(r, block="V3-L1") for r in rows]
    assert s.validate_v3_request("V3-L1", s.v3_l1_plan(1), 0, v3_rows)
    report = ev.evaluate_v3_l1_sweep(1, v3_rows, knots)
    assert report["passed"] and report["failures"] == [] and not report["complete"]
    assert report["opening_medians"] == (10393.5, 15318.5)
    assert report["s1_sensitivity"]["passed"] and report["methods"]["raw_v1"]["failures"] == held["failures"]
    assert len(report["rows"]) == 172 and sum(r["censored"] for r in report["rows"]) == 21


def test_reference_rejects_symlinks_and_changed_bytes(tmp_path):
    source = tmp_path / "real"
    source.mkdir()
    path = source / "0001_L2.csv"
    path.write_bytes(b"x" * 165821)
    direct = tmp_path / "direct"
    direct.symlink_to(path)
    directory = tmp_path / "indirect"
    directory.symlink_to(source, target_is_directory=True)
    for candidate in (direct, directory / path.name):
        with pytest.raises(ValueError, match="path"):
            ev.verify_c3_v2_reference(candidate)
    with pytest.raises(ValueError, match="bytes"):
        ev.verify_c3_v2_reference(path)


@pytest.mark.parametrize("direction,vis,ir", [(1, .970, .980), (-1, 1.025, 1.025)])
def test_disjoint_days_causal_request_carry_and_shadows(direction, vis, ir):
    rows = s.simulate_v3_l1_rows(direction, KNOTS, s1_vis_scale=vis, s1_ir_scale=ir, drift_per_frame=1.e-6)
    day = ev.evaluate_v3_l1_day(direction, rows, KNOTS)
    assert day["complete"] and day["passed"] and not day["failures"]
    assert len(day["cells"]) == 28 and len(day["roles"]) == 8 and len(day["rows"]) == 332
    assert day["max_abs_individual_residual"] < .0001
    assert all(day["D_lock"][k]["weighted"]["unshared"]["worst"] < .01 for k in ("1", "12"))
    initial = ev.evaluate_v3_l1_sweep(direction, rows[:176], KNOTS)
    carry = ev.M2WindowState(initial["next_window"])
    assert carry.pairs == tuple((r["vis_1"], r["ir_1"]) for r in rows[160:176])
    other = ev.evaluate_v3_l1_sweep(direction, rows[176:], KNOTS, state=carry,
                                    opening=initial["opening_ref"], opening_medians=initial["opening_medians"])
    assert b.canonical(day["partials"]) == b.canonical([initial, other])
    assert initial["passed"] and other["passed"] and not initial["complete"] and not other["complete"]
    assert not ev.evaluate_v3_l1_day(direction, rows[:176], KNOTS)["passed"]
    assert not ev.evaluate_v3_l1_sweep(direction, rows[176:], KNOTS)["passed"]
    assert not ev.evaluate_v3_l1_sweep(direction, rows[:176], KNOTS, state=carry)["passed"]
    reset, _ = ev.predict_m2_sequence(rows[176:], KNOTS)
    assert reset[0] != other["predictions"][0] and reset[15:] == other["predictions"][15:]
    lit = rows[4:]
    assert ev.predict_m2_sequence(rows, KNOTS) == ev.predict_m2_sequence(lit, KNOTS)
    assert ev.predict_m2_sequence(lit, KNOTS)[0] == day["predictions"]
    for name, gains in (("M2_roll16", None), ("M1_open16", initial["opening_medians"]),
                        ("raw_v1", (10712.5, 15626.5))):
        method = day["methods"][name]
        for i, (row, (branch, f)) in enumerate(zip(lit, method["predictions"], strict=True)):
            v, u = gains or tuple(median(r[key] for r in lit[max(0, i-15):i+1]) for key in ("vis_1", "ir_1"))
            assert branch == frozen._branch(row)
            assert f == frozen.predict(dict(row, ir_3=row["ir_3"] * 15626.5 / u), KNOTS) * v / 10712.5
        assert method["predictions"] == (initial["methods"][name]["predictions"]
                                         + other["methods"][name]["predictions"])
        assert set(method["contrast_error_envelope"]) == {"1", "12"}
    guard = day["s1_sensitivity"]
    assert guard["passed"] and len(guard["comparisons"]) == 20 and len(guard["cells"]) == 16
    assert {c["order"] for c in guard["comparisons"]} >= {"N_before_R", "R_before_N"}
    for label, cell in guard["cells"].items():
        start = cell["index"]
        assert lit[start]["label"] == label
        for i, key in enumerate(("vis_1", "ir_1")):
            assert cell["pre_medians"][i] == median(r[key] for r in lit[start-16:start])
            assert cell["post_medians"][i] == median(r[key] for r in lit[start-4:start+12])
            tail = fmean(r[key] for r in lit[start+8:start+12])
            assert cell[key]["first_minus_last_four"] == lit[start][key] - tail


def test_prefixes_even_median_eviction_and_blank_exclusion():
    rows = s.simulate_v3_l1_rows(1, KNOTS)
    predictions, state = ev.predict_m2_sequence(rows[:4], KNOTS)
    assert not predictions and not state.pairs
    expected = {1: (100., 200.), 15: (107., 186.), 16: (107.5, 185.), 17: (108.5, 183.)}
    for i, row in enumerate(rows[4:21]):
        state = state.push(dict(row, vis_1=100 + i, ir_1=200 - 2 * i))
        if i+1 in expected:
            assert state.medians == expected[i+1]
        assert len(state.pairs) == min(16, i+1)
    assert state.pairs[0] == (101., 198.) and state.pairs[-1] == (116., 168.)
    with pytest.raises(ValueError):
        ev.M2WindowState(state.pairs * 2)


@pytest.mark.parametrize("key,value", [
    ("red", 1), ("green", 1), ("blue", 0), ("diode_vis_1", 0), ("t_vis_1", 2),
    ("diode_ir_1", 1), ("t_ir_1", 2), ("vis_1", 1), ("ir_1", 13),
    ("ir_1", float("nan")), ("vis_1", float("inf")), ("vis_1", .95 * 65535),
    ("ir_1", .95 * 65535), ("angle_1_digital", float("inf")), ("angle_2_digital", float("nan")),
])
def test_invalid_private_inputs(key, value):
    rows = s.simulate_v3_l1_rows(1, KNOTS)[:21]
    rows[-1][key] = value
    for method in (ev.predict_m2_sequence, ev.predict_shadow_m1_open16, ev.predict_shadow_raw):
        with pytest.raises(ValueError):
            method(rows, KNOTS)


def test_prediction_has_no_outcome_or_future_dependency():
    rows = s.simulate_v3_l1_rows(1, KNOTS, drift_per_frame=1.e-6)[4:]
    blinded = [{k: v for k, v in r.items() if k != "vis_3"} for r in rows]
    original = ev.predict_m2_sequence(rows, KNOTS)[0]
    assert ev.predict_m2_sequence(blinded, KNOTS)[0] == original
    for method in (ev.predict_m2_sequence, ev.predict_shadow_m1_open16, ev.predict_shadow_raw):
        assert method(rows, KNOTS) == method([dict(r, vis_3=-10000.) for r in rows], KNOTS)
    for j in range(1, len(rows)):
        future = dict(rows[j], vis_1=5500., ir_1=17000., ir_3=90.)
        changed = ev.predict_m2_sequence(rows[:j] + [future], KNOTS)[0]
        assert changed[:j] == original[:j] and changed[j] != original[j]


@pytest.mark.parametrize("branch", ["pos", "neg"])
@pytest.mark.parametrize("endpoint,epsilon", [(0, 0.), (0, -1.e-9), (1, 0.), (1, 1.e-9)])
@pytest.mark.parametrize("transformed", [False, True])
def test_support_both_coordinates(branch, endpoint, epsilon, transformed):
    edge = s.SUPPORT[branch][endpoint] + epsilon
    # Keep the other coordinate strictly inside when possible. Positive gain
    # forces raw and transformed zero to coincide at the positive branch origin.
    factor = (2. if endpoint == 0 else .5) if transformed else (.5 if endpoint == 0 else 2.)
    row = dict(s.simulate_v3_l1_rows(1, KNOTS)[4], angle_1_digital=0.,
               angle_2_digital=s.PHASE if branch == "pos" else 0.,
               ir_1=s.IR1_REF * factor, ir_3=edge * factor if transformed else edge)
    result = ev.predict_m2_sequence([row], KNOTS)[0]
    assert result[0][0] == branch and (result[0][1] is None) == bool(epsilon)
    if epsilon:
        failures = []
        score = frozen._join([row], result, failures)[0, "open"][0]
        assert score["loss_interval"] == score["nominal_loss_interval"] == [0., 1.]
        assert failures and score["e"] is None


def test_unsupported_ir_still_advances_history():
    row = dict(s.simulate_v3_l1_rows(1, KNOTS)[4], ir_3=float("nan"))
    predictions, end = ev.predict_m2_sequence([row], KNOTS)
    assert predictions == ((frozen._branch(row), None),)
    assert end.pairs == ((row["vis_1"], row["ir_1"]),)


def test_reduced_vis_never_serves_as_its_own_reference():
    rows = s.simulate_v3_l1_rows(1, KNOTS)
    first = ev.evaluate_v3_l1_day(1, rows, KNOTS)
    for row in rows:
        if "/R/" in row["label"]:
            row["vis_3"] = 9000.
    changed = ev.evaluate_v3_l1_day(1, rows, KNOTS)
    assert b.canonical(first) == b.canonical(changed)
    for score in changed["rows"]:
        if "/R/" in score["label"]:
            partner = rows[(0 if score["request"] == 0 else 176) + score["partner_index"]]
            assert score["V"] == partner["vis_3"]
            assert score["label"].replace("/R/", "/N/") == partner["label"]
            assert score["local"] == partner["local"]


def test_supported_shadows_cannot_rescue_m2():
    rows = s.simulate_v3_l1_rows(1, KNOTS)
    for row in b.groups(rows)["+1/+0.0000/N/cell"]:
        row["ir_1"] *= .90
    day = ev.evaluate_v3_l1_day(1, rows, KNOTS)
    assert not day["passed"] and not day["methods"]["M2_roll16"]["passed"]
    assert all(day["methods"][name]["passed"] for name in ("raw_v1", "M1_open16"))
    assert any(r["f"] is None and r["loss_interval"] == [0., 1.] for r in day["rows"])


@pytest.mark.parametrize("key,value", [
    ("ir_3", 5), ("vis_3", 2), ("ir_3", .95 * 65535), ("vis_3", .95 * 65535),
    ("vis_2", .95 * 65535), ("diode_ir_2", 0), ("t_vis_2", 1), ("timestamp", -1),
    ("counter", 0), ("pol_1", 0), ("ir_3", float("inf")),
])
def test_raw_failure(key, value):
    rows = s.simulate_v3_l1_rows(1, KNOTS)
    rows[4][key] = value
    report = ev.evaluate_v3_l1_day(1, rows, KNOTS)
    assert not report["passed"] and report["loss_interval"] == [0., 1.]


def test_l1_rejects_center_readings_substituted_for_a_scheduled_cell():
    rows = s.simulate_v3_l1_rows(1, KNOTS)
    bursts = b.groups(rows)
    center, extreme = bursts["+1/+0.0000/N/cell"], bursts["+1/+50.7375/N/cell"]
    for observed, target in zip(center, extreme, strict=True):
        assert observed["angle_1_digital"] == -1.9125 and target["pol_1"] == 48.825
        for key in ("angle_1_digital", "angle_2_digital", "vis_3", "ir_3"):
            target[key] = observed[key]
    with pytest.raises(ValueError, match="digital encoder"):
        s.validate_v3_request("V3-L1", s.v3_l1_plan(1), 0, rows[:176])
    assert not ev.evaluate_v3_l1_sweep(1, rows[:176], KNOTS)["passed"]
    assert not ev.evaluate_v3_l1_day(1, rows, KNOTS)["passed"]


@pytest.mark.parametrize("motor", [1, 2])
@pytest.mark.parametrize("direction", [-1, 1])
def test_encoder_consistency_closed_bound_is_independent_of_echo(motor, direction):
    schedule = s.v3_l2_plan(1, True, -332)
    rows = s.simulate_v3_l2_rows(1, True, -332, KNOTS)[:20]
    blank = rows[0]
    pol, encoder = f"pol_{motor}", f"angle_{motor}_digital"
    target = Decimal(str(blank[pol]))
    blank[pol] = float(target + direction * Decimal("0.0001"))
    for offset in ("0.666", "1.5"):
        blank[encoder] = float(target + direction * Decimal(offset))
        assert s.validate_v3_request("V3-L2-LOCK", schedule, 0, rows)
    # The encoder is exactly 1.5 degrees from the echo but too far from the command.
    blank[encoder] = float(target + direction * Decimal("1.5001"))
    with pytest.raises(ValueError, match="digital encoder"):
        s.validate_v3_request("V3-L2-LOCK", schedule, 0, rows)
    blank[encoder] = float(target)
    blank[pol] = float(target + direction * Decimal("0.0002"))
    with pytest.raises(ValueError, match="motor echo"):
        s.validate_v3_request("V3-L2-LOCK", schedule, 0, rows)


def test_l1_boundary_does_not_reprice_completed_requests():
    schedule = s.v3_l1_plan(1)
    rows = s.simulate_v3_l1_rows(1, KNOTS)
    model = s.STRESS.observe(boot=25.)
    elapsed = 5. + model.boot
    for q, wall in enumerate((29., 51.)):
        part = [r for r in rows if r["request"] == q]
        model = model.observe(**s.v3_derive_timing(schedule, q, part, wall, model))
        elapsed += wall
    assert model.overhead == pytest.approx(24.553024, abs=1.e-5)
    with pytest.raises(ValueError, match="watchdog"):
        s._price(schedule[0], dict(pol_1=0., pol_2=0.), model)
    result = s.v3_boundary(schedule, 2, elapsed=elapsed, deadline_remaining=120. - elapsed, observed=model)
    assert elapsed + result["remaining_s"] == 119. and result["margin_s"] == 1.


@pytest.mark.parametrize("label,key,value,reason", [
    ("blank", "vis_3", 3., "blank"), ("blank", "ir_3", 6., "blank"),
    ("open", "vis_3", 445., "health"), ("close", "vis_1", 1.031 * s.VIS1_REF, "center drift"),
])
def test_raw_bracket_rejection(label, key, value, reason):
    rows = s.simulate_v3_l1_rows(1, KNOTS)[:176]
    for row in b.groups(rows)[label][-4:]:
        row[key] = value
    with pytest.raises(ValueError, match=reason):
        s.validate_v3_request("V3-L1", s.v3_l1_plan(1), 0, rows)
    assert not ev.evaluate_v3_l1_sweep(1, rows, KNOTS)["passed"]


def test_crossed_floor_is_censored_but_advances_window():
    rows = s.simulate_v3_l1_rows(1, KNOTS)
    row = next(r for r in rows if b.crossed(r))
    row.update(vis_3=2., ir_3=5., vis_1=12000.)
    day = ev.evaluate_v3_l1_day(1, rows, KNOTS)
    score = day["rows"][row["index"] - 4]
    assert score["censored"] and score["loss_interval"] == [0., 1.]
    assert ev.predict_m2_sequence(rows[:row["index"]+1], KNOTS)[1].pairs[-1][0] == 12000.


@pytest.mark.parametrize("failure", [
    "individual count error", "matched individual", "matched mean", "cell mean", "centered tail", "role mean",
])
def test_l1_exact_residual_limits_fail(failure):
    rows = s.simulate_v3_l1_rows(1, KNOTS)
    burst = b.groups(rows)
    cell = "+1/-37.3500/N/cell"
    if failure.startswith("matched"):
        individual = failure.endswith("individual")
        for role, sign in ((cell, -1), (cell.replace("/N/", "/R/"), +1)):
            for row in burst[role][:1 if individual else 12]:
                target = frozen.predict(row, KNOTS) + sign * (.020 if individual else .005) * s.SCALE
                row["ir_3"] = frozen.inverse_fixture_ir(row, target, KNOTS)
    else:
        edited = {
            "individual count error": burst["open"][:1],
            "cell mean": burst[cell],
            "centered tail": burst["+1/+0.0000/N/cell"][-4:],
            "role mean": [burst[a + "/+50.7375/N/probe"][0] for a in ("+1", "-1")],
        }[failure]
        for row in edited:
            row["vis_3"] -= (.040 if failure == "individual count error" else .010) * s.SCALE
    report = ev.evaluate_v3_l1_day(1, rows, KNOTS)
    assert not report["passed"] and any(x.endswith(": " + failure) for x in report["failures"])


@pytest.mark.parametrize("k", [1, 12])
@pytest.mark.parametrize("weighted", [False, True])
def test_exact_partial_shared_and_weighted_unshared_bounds_fail(k, weighted):
    rows = s.simulate_v3_l1_rows(1, KNOTS)
    bursts = b.groups(rows)
    # Both signs have mass 1/4. Move their losses equally for a weighted
    # 0.010 error. The two sweep prefixes still cancel under every sharing rule.
    for sweep in ("+1", "-1"):
        for angle in (("+50.7375", "-50.7375") if weighted else ("+50.7375",)):
            for r in bursts[f"{sweep}/{angle}/N/cell"][:k]:
                r["vis_3"] += (.020 if weighted else .010) * 16 * s.TARGET / k
    day = ev.evaluate_v3_l1_day(1, rows, KNOTS)
    objective = day["D_lock"][str(k)]
    partial = day["partials"][0]["D_lock_partial"][str(k)]
    assert not day["passed"]
    if weighted:
        assert objective["weighted"]["unshared"]["worst"] == pytest.approx(.01, abs=1.e-14)
        assert partial["weighted_worst"] == pytest.approx(.01, abs=1.e-14)
        assert f"K={k}: weighted unshared objective error" in day["failures"]
        assert f"K={k}/+1: weighted objective error" in day["partials"][0]["failures"]
    else:
        shared = objective["states"]["A+"]["-332"]["shared"]["+1"]
        assert shared["worst"] == pytest.approx(.01, abs=1.e-14)
        assert partial["states"]["A+"]["worst"] == pytest.approx(.01, abs=1.e-14)
        assert f"K={k}/+1/A+: objective error" in day["failures"]
        assert f"K={k}/+1/A+: objective error" in day["partials"][0]["failures"]


@pytest.mark.parametrize("channel", ["vis_1", "ir_1"])
@pytest.mark.parametrize("cell", ["+1/-37.3500/R/cell", "-1/+0.0000/R/cell", "+1/+37.3500/R/cell",
                                  "+1/-50.7375/N/cell", "-1/+50.7375/N/cell"])
def test_s1_alarm_rejects_exact_one_percent(channel, cell):
    rows = s.simulate_v3_l1_rows(1, KNOTS)
    for row in b.groups(rows)[cell]:
        row[channel] *= .99 if cell.startswith("-1") else 1.01
    report = ev.evaluate_v3_l1_day(1, rows, KNOTS)
    checks = report["s1_sensitivity"]["comparisons"]
    failed = [c for c in checks if not c["passed"]]
    assert len(failed) == 1 and failed[0]["numerator"] == cell and failed[0]["channel"] == channel
    assert abs(failed[0]["rel_diff"]) == pytest.approx(.01, abs=1.e-14)
    assert not report["passed"] and any("S1 sensitivity" in f for f in report["failures"])


def _rehearsal(sign=1, first=True, action=-332, **gains):
    schedule = s.v3_l2_plan(sign, first, action)
    rows = s.simulate_v3_l2_rows(sign, first, action, KNOTS,
                                 diagnostic_vis3_override={-332: 407., 0: 140., 332: 12.}[action], **gains)
    bursts = b.groups(rows)
    trace = dict(align=s.public_trace_v3("align", bursts["align/prefix"][0]),
                 probe=s.public_trace_v3("probe", bursts["probe/prefix"][0], bursts["probe/diagnostic"][0]))
    timings = dict(requests=[dict(wall_s=12.+i, host_s=.125) for i in range(6)])
    kw = dict(timings=timings, public_trace=trace, fault_sign=sign, probe_first=first,
              committed_action=action, l1_open_last4_mean_e=0.)
    return schedule, rows, kw


@pytest.mark.parametrize("sign,first,action", [(1, True, -332), (-1, False, 332), (1, False, 332), (-1, True, 0)])
def test_l2_online_replay_and_crossover_independence(sign, first, action):
    schedule, rows, kw = _rehearsal(sign, first, action)
    gate, state, opening = ev.evaluate_v3_l2_q0_gate(schedule, rows[:20], KNOTS, l1_open_last4_mean_e=0.)
    assert gate["passed"] and len(state.pairs) == len(gate["predictions"]) == 16
    online = gate["predictions"]
    for q in range(1, 6):
        part = [r for r in rows if r["request"] == q]
        s.validate_v3_request("V3-L2-LOCK", schedule, q, part, opening=opening)
        predicted, state = ev.predict_m2_sequence(part, KNOTS, state)
        online += predicted
        for tag in ("align", "probe", "final"):
            index = [i for i, r in enumerate(part) if r["label"] == tag + "/return"]
            if index:
                returned = ev.evaluate_v3_l2_return_gate(tag, [part[i] for i in index], [predicted[i] for i in index])
                assert returned["passed"]
    report = ev.evaluate_v3_l2_lock(schedule, rows, KNOTS, **kw)
    assert b.canonical(online) == b.canonical(report["predictions"]) and len(online) == 97
    assert report["diagnostic_correct"] == (action == -sign * 332)
    assert report["rehearsal_gates_passed"] and report["failures"] == []
    assert not report["raw_s1_cross_day_tested"] and not report["closing_approach_matched"]
    if not report["diagnostic_correct"]:
        assert report["D_lock"]["12"]["IR"] < 0
    frames = [dict(r, prediction=f) for r, (_, f) in zip(rows[4:], online, strict=True)]
    oracle = bridge_replay._pair_scores(frames, kw["timings"], kw["public_trace"])
    assert oracle["J"] == report["J"] and oracle["D_lock"] == report["D_lock"]
    kw["public_trace"]["probe"]["decision"]["ticks"] = 999
    with pytest.raises(ValueError, match="public replay"):
        ev.evaluate_v3_l2_lock(schedule, rows, KNOTS, **kw)


def test_l2_cross_day_uses_each_methods_own_l1_opening_tail():
    gains = dict(s1_vis_scale=.98, s1_ir_scale=1.)
    day = ev.evaluate_v3_l1_day(1, s.simulate_v3_l1_rows(1, KNOTS, **gains), KNOTS)
    tails = day["open_last4_mean_e_by_method"]
    assert tails == {k: v["cells"]["+1/open"]["last_four_mean"] for k, v in day["methods"].items()}
    assert day["passed"] and tails["M2_roll16"] == day["open_last4_mean_e"]
    assert tails["raw_v1"] > .010
    schedule, rows, kw = _rehearsal(**gains)
    kw["l1_open_last4_mean_e"] = day["open_last4_mean_e"]
    report = ev.evaluate_v3_l2_lock(schedule, rows, KNOTS, **kw, l1_open_last4_mean_e_by_method=tails)
    assert report["rehearsal_gates_passed"]
    for method in report["methods"].values():
        assert method["cross_day_delta"] == pytest.approx(0., abs=1.e-12)
        assert "open: cross-day tail" not in method["failures"]
    without_shadows = ev.evaluate_v3_l2_lock(schedule, rows, KNOTS, **kw)
    assert without_shadows["methods"]["M2_roll16"] == report["methods"]["M2_roll16"]
    for name in ("M1_open16", "raw_v1"):
        assert without_shadows["methods"][name]["cross_day_delta"] is None
    with pytest.raises(ValueError, match="inconsistent L1 opening tails"):
        ev.evaluate_v3_l2_lock(schedule, rows, KNOTS, **kw,
                               l1_open_last4_mean_e_by_method=dict(tails, M2_roll16=.005))


def test_q0_restarts_s1_and_compares_residuals_across_days():
    l1 = s.simulate_v3_l1_rows(-1, KNOTS, s1_vis_scale=.97, s1_ir_scale=.98)
    opening = ev.evaluate_v3_l1_day(-1, l1, KNOTS)["open_last4_mean_e"]
    schedule = s.v3_l2_plan(-1, False, 332)
    rows = s.simulate_v3_l2_rows(-1, False, 332, KNOTS, s1_vis_scale=1.025, s1_ir_scale=1.025)
    gate, state, _ = ev.evaluate_v3_l2_q0_gate(schedule, rows[:20], KNOTS, l1_open_last4_mean_e=opening)
    assert gate["passed"] and abs(gate["cross_day_delta"]) < 1.e-14
    assert state.medians == (1.025 * s.VIS1_REF, 1.025 * s.IR1_REF)
    schedule[0][0][2] = 1
    with pytest.raises(ValueError, match="Q0"):
        ev.evaluate_v3_l2_q0_gate(schedule, rows[:20], KNOTS, l1_open_last4_mean_e=opening)


def test_lock_rejects_unsupported_scores_and_nonreplaying_online_vectors(monkeypatch):
    schedule, rows, kw = _rehearsal()
    b.groups(rows)["align/service1"][0]["ir_3"] = 720.
    report = ev.evaluate_v3_l2_lock(schedule, rows, KNOTS, **kw)
    assert not report["rehearsal_gates_passed"] and report["D_lock"]["1"]["IR"] is None
    assert report["D_lock"]["1"]["VIS"] is not None
    assert any(r["loss_interval"] == [0., 1.] for r in report["rows"])
    original = ev.predict_m2_sequence

    def inconsistent(part, knots, state=ev.M2WindowState()):
        prediction, end = original(part, knots, state)
        if len(part) == 3:
            prediction = prediction[:-1] + (("pos", 200.),)
        return prediction, end

    monkeypatch.setattr(ev, "predict_m2_sequence", inconsistent)
    with pytest.raises(ValueError, match="causal replay"):
        ev.evaluate_v3_l2_lock(schedule, rows, KNOTS, **kw)


@pytest.mark.parametrize("tag", ["open", "align/return", "probe/return", "final/return"])
@pytest.mark.parametrize("individual", [True, False])
def test_l2_strict_bracket_limits(tag, individual):
    schedule, rows, kw = _rehearsal()
    bracket = b.groups(rows)[tag]
    for row in bracket[:1] if individual else bracket[-4:]:
        row["vis_3"] -= (.040 if individual else .010) * s.SCALE
    if tag == "open":
        gate, _, _ = ev.evaluate_v3_l2_q0_gate(schedule, rows[:20], KNOTS, l1_open_last4_mean_e=0.)
    else:
        predictions, _ = ev.predict_m2_sequence(bracket, KNOTS)
        gate = ev.evaluate_v3_l2_return_gate(tag, bracket, predictions)
    error = "individual count error" if individual else "centered tail"
    assert not gate["passed"] and any(x.endswith(error) for x in gate["failures"])
    report = ev.evaluate_v3_l2_lock(schedule, rows, KNOTS, **kw)
    assert not report["rehearsal_gates_passed"] and any(x.endswith(error) for x in report["failures"])


def test_q0_cross_day_and_final_within_session_delta_boundaries():
    schedule, rows, kw = _rehearsal()
    for tag, shift in (("open", -.005), ("final/return", +.005)):
        for row in b.groups(rows)[tag][-4:]:
            row["vis_3"] -= shift * s.SCALE
    kw["l1_open_last4_mean_e"] = .005
    gate, _, _ = ev.evaluate_v3_l2_q0_gate(schedule, rows[:20], KNOTS, l1_open_last4_mean_e=.005)
    assert gate["failures"] == ["open: cross-day tail"]
    report = ev.evaluate_v3_l2_lock(schedule, rows, KNOTS, **kw)
    assert report["failures"] == ["open: cross-day tail", "open-close drift"]
    assert report["cross_day_delta"] == pytest.approx(-.010, abs=1.e-14)
    assert report["open_close_delta"] == pytest.approx(.010, abs=1.e-14)


@pytest.mark.parametrize("k", [1, 12])
def test_l2_exact_contrast_audit_boundary(k):
    schedule, rows, kw = _rehearsal()
    bursts = b.groups(rows)
    for j in range(1, k+1):
        bursts[f"align/service{j}"][0]["vis_3"] += .010 * 16 * s.TARGET / k
    report = ev.evaluate_v3_l2_lock(schedule, rows, KNOTS, **kw)
    assert report["D_lock"][str(k)]["audit_error"] == pytest.approx(.010, abs=1.e-14)
    assert f"K={k}: locked contrast audit" in report["failures"] and not report["rehearsal_gates_passed"]
