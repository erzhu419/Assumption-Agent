"""Turn 18 disconnected serializer, raw screens, stop boundaries and locked pair."""
from dataclasses import asdict
from hashlib import sha256
import json
import math
import socket

import pytest

from hegel_machine.track_b import bridge_b255 as b, bridge_replay as rr, bridge_timing as timing
from hegel_machine.track_b.bridge_eval import load_knots, predict
from hegel_machine.track_b.p0_closure import PILOT_DIR
from track_b import verify_bridge_b255_offline as cli


@pytest.fixture(autouse=True)
def disconnected(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("Transport or DNS attempted by an offline rehearsal")

    from causalchamber.lab.chamber import Batch
    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(Batch, "submit", blocked)


@pytest.fixture(scope="module")
def knots():
    path = PILOT_DIR / "live_lt_aeon_dlpv_c3_v2/pilot_calibration.json"
    if not path.is_file():
        pytest.skip("Requires sealed C3-v2 knots")
    return load_knots(path)


def test_all_15_schedules_reproduce_sdk_wire_and_118_estimates():
    manifest, audit = timing.audit_plans()
    assert audit["comparisons"] == 118 and not audit["provider_limits_verified"]
    assert manifest["fixture_sha256"] == "24b4096081017202d427a86889c9c25672fb4ceb9c0a8812093f0b6e718be12f"
    assert manifest["wire_sha256"] == "0cb1fb36254f03948df2550c904832fc3d0aa37d2f7bc156b37120da482ffffe"
    assert (manifest["m"], manifest["discard"], manifest["authorized"]) == (1, 0, False)
    fixture = json.loads(timing.FIXTURE.read_bytes())
    assert len(manifest["blocks"]) == 15
    for name, block in manifest["blocks"].items():
        assert block["steps"] == fixture["blocks"][name]["requests"]
        assert block["request_sha256"] == [b.digest(wire) for wire in block["wire"]]
        assert block["wire_sha256"] == b.digest(block["wire"])
        assert block["frames_sha256"] == b.digest(block["frames"])
        assert all(op.startswith(("SET,", "MSR,")) for wire in block["wire"] for op in wire)
        for req in block["wire"]:
            assert all(op.endswith(",0") for op in req if op.startswith("MSR,"))
        profile = audit["blocks"][name]
        assert profile["worst_admission"]["cleanup_s"] == 6
        for key in ("base", "stress"):
            assert profile[key] == fixture["blocks"][name][key]
            assert max(req["request_s"] for req in profile[key]["requests"]) < 54
        if name.startswith("B4"):
            assert len(block["wire"]) == (4 if block["shadow_only"] else 5)
            assert block["prefix_decision_required"]
            assert (len(block["frames"]), block["operations"]) == (45, 100)
            assert sum(block["wire"], []) == sum(manifest["blocks"][name.replace("q4", "q5")]["wire"], [])
        elif name == "B1":
            assert (len(block["frames"]), block["operations"]) == (228, 162)
        else:
            assert [r["frames"] for r in profile["base"]["requests"]] == [176, 160]
            assert list(map(len, block["wire"])) == [93, 91]
            assert profile["worst_admission"]["margin_s"] == pytest.approx(.646928, abs=1e-6)
    with pytest.raises(ValueError):
        timing.serialize([("WAIT", 0, 0)])


def test_repricing_never_erodes_or_charges_elapsed_boot_twice():
    seen = timing.STRESS.observe(overhead=6.1, cadence=.120, motion=.011, first=.158, boot=27.2)
    assert seen.observe(**asdict(timing.BASE)) == seen
    before = dict(elapsed=0., deadline_remaining=110., boot_complete=False)
    admission = timing.boundary("B2", 0, **before)
    assert timing.boundary("B2", 0, **before, host_bound=1.5)["margin_s"] == pytest.approx(admission["margin_s"]-.5)
    with pytest.raises(ValueError, match="cap or deadline"):
        timing.boundary("B2", 0, **before, observed=seen)
    after = timing.boundary("B2", 1, elapsed=68., deadline_remaining=42., host_spent=.3)
    assert after["remaining_s"] == pytest.approx(34.190869 + .7 + 6, abs=1e-6)
    assert timing.boundary("B2", 1, elapsed=68., deadline_remaining=42., host_spent=.3,
                           observed=timing.STRESS.observe(boot=31.)) == after | {
                               "floors": dict(after["floors"], boot=31.)}
    for overrides in (dict(fresh=False), dict(positions_verified=False), dict(ambiguous=True),
                      dict(deadline_remaining=41.1), dict(elapsed=69.), dict(host_spent=float("nan"))):
        with pytest.raises(ValueError):
            timing.boundary("B2", 1, **(dict(elapsed=68., deadline_remaining=42.) | overrides))
    with pytest.raises(ValueError, match="watchdog"):
        timing.boundary("B1", 0, **before, observed=timing.STRESS.observe(overhead=12.))
    for action in (-332, 0, 332):
        name = b.pair_name(True, action)
        assert timing.boundary(name, 2, elapsed=48., deadline_remaining=42.)["branches"] == 3
        assert timing.boundary(name, 3, elapsed=58., deadline_remaining=32.)["branches"] == 1


def test_grid_checks_before_rounding_and_before_slip():
    assert b.deg(-800) == -90 and b.deg(800) == 90
    assert b.shifted(-451, -332) == -90
    assert b.shifted(-451, 332) == -15.3
    for sign in (-1, 1):
        assert b.remedy_ticks(sign * 37.35) == sign * 332
        with pytest.raises(ValueError):
            b.remedy_ticks(sign * math.nextafter(37.35, 38.))
        with pytest.raises(ValueError):
            b.shifted(0, sign * 333)
        with pytest.raises(ValueError):
            b.deg(sign * 801)
    for invalid in (True, math.inf, math.nan):
        with pytest.raises(ValueError):
            b.remedy_ticks(invalid)


@pytest.mark.parametrize("channel", list(b.FLOORS))
def test_six_channel_hard_limits_and_crossed_upstream(knots, channel):
    rows = b.simulate_rows("B1", knots)
    rows[4][channel] = b.FLOORS[channel]
    with pytest.raises(ValueError, match="floor"):
        b.validate_request("B1", 0, rows)
    rows[4][channel] = 62258.25
    with pytest.raises(ValueError, match="ADC"):
        b.validate_request("B1", 0, rows)
    rows[4][channel] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        b.validate_request("B1", 0, rows)
    rows = b.simulate_rows("B1", knots)
    rows[12][channel] = b.FLOORS[channel]
    if channel in ("ir_3", "vis_3"):
        assert b.score_b1(rows)["comparisons"][0]["terminal_floor"][0]
    else:
        with pytest.raises(ValueError, match="floor"):
            b.validate_request("B1", 0, rows)


@pytest.mark.parametrize("change", ["timestamp", "index", "counter", "intervention", "block", "request",
                                     "pol_1", "pol_2", "diode_ir_1", "t_vis_3", "angle_1_digital"])
def test_row_identity_and_echo_stops_before_next_request(knots, change):
    rows = b.simulate_rows("B2", knots)
    r = rows[33]
    if change == "angle_1_digital":
        r[change] = float("inf")
    elif change in ("pol_1", "pol_2"):
        r[change] += .000101
    elif change in ("timestamp", "index", "counter"):
        r[change] = rows[32][change]
    elif change == "block":
        r[change] = "B3"
    else:
        r[change] += 1
    outcome = rr.replay("B2", rows, knots)
    assert outcome["received"] == 1 and not outcome["passed"] and outcome["loss_interval"] == [0., 1.]


@pytest.mark.parametrize("role,field,signal", [
    ("blank", "vis_3", 3), ("blank", "ir_3", 6), ("open", "vis_3", 446.9),
    ("close", "vis_3", 480), ("close", "ir_1", 825), ("close", "vis_1", 516),
])
def test_blank_health_and_drift(knots, role, field, signal):
    rows = b.simulate_rows("B2", knots)[:176]
    for r in b.groups(rows)[role][-4:]:
        r[field] = signal
    with pytest.raises(ValueError):
        b.validate_request("B2", 0, rows)


def test_exact_b1_windows_signed_differences_and_no_qualification(knots):
    rows = b.simulate_rows("B1", knots)
    assert [(r["label"], r["index"]) for r in rows[:31] if r["local"] == 0] == [
        ("blank", 0), ("open", 4), ("+1/A+/challenge/previous", 12), ("+1/A+/challenge/return", 13),
        ("+1/A+/challenge/witness", 17), ("+1/A+/sham/previous", 30)]
    rows[13]["vis_3"] += 1
    rows[17]["vis_3"] -= 2
    rows[18]["timestamp"] += .019
    result = b.score_b1(rows)
    assert result["conditioning_screen_passed"] and result["washout_s"] is None
    assert not result["reset_qualified"] and not result["qualified_for_p1"]
    assert [(p["direction"], p["state"]) for p in result["comparisons"]] == [
        (1, "A+"), (1, "B"), (1, "A-"), (-1, "A-"), (-1, "B"), (-1, "A+")]
    pair = result["comparisons"][0]
    assert pair["first_reset"]["vis"] == 1/470.5 and pair["prefix"]["vis"] == -2/470.5
    assert pair["endpoints"]["1"]["delta_s"] == pytest.approx(.019)
    assert pair["endpoints"]["1"]["cumulative_loss"] == pytest.approx(b.loss(463)-b.loss(465))


@pytest.mark.parametrize("case", ["return", "witness", "elapsed1", "elapsed12", "loss1", "loss12"])
def test_b1_equality_fails_each_direction_without_cancellation(knots, case):
    rows = b.simulate_rows("B1", knots)
    groups = b.groups(rows)
    for direction, history in (("+1", "challenge"), ("-1", "sham")):
        path = f"{direction}/A+/{history}/"
        if case == "return":
            for r in groups[path+"return"]:
                r["vis_3"] += .01 * 470.5
        elif case == "witness":
            groups[path+"witness"][6]["vis_3"] += .04 * 470.5
        elif case.startswith("elapsed"):
            endpoint = groups[path+"witness"][int(case[7:])]
            endpoint["timestamp"] = round(endpoint["timestamp"] + .020, 6)
        else:
            k = int(case[4:])
            for r in groups[path+"witness"][:k+1]:
                r["vis_3"] += .01 * b.TARGET
    result = b.score_b1(rows)
    assert not result["passed"]
    assert [r["passed"] for r in result["comparisons"]] == [False, True, True, True, True, False]


@pytest.mark.parametrize("first", (False, True))
@pytest.mark.parametrize("action,state", ((-332, "A+"), (332, "A-"), (0, "B")))
def test_pair_decisions_and_merged_counterexamples(knots, first, action, state):
    name = b.pair_name(first, action)
    rows = b.simulate_rows(name, knots)
    result = rr.replay(name, rows, knots)
    assert result["received"] == 5 and result["prefix_decision_required"]
    assert result["discrimination_passed"] == result["passed"] == (action == 332)
    assert result["public"]["align"]["decision"] == dict(classification=None, ticks=0)
    assert result["public"]["probe"]["decision"] == dict(classification=state, ticks=action)
    assert result["objective_audit_passed"] and len(result["D_lock"]) == 12
    assert all(row["pol_1"] == b.shifted(-451, action) for row in rows
               if row["label"].startswith("probe/service") and "anchor" not in row["label"])
    assert set(cli._privacy(rows)) >= set(rows[0]) - {"vis_3"}
    audit = rr.shadow_audit(first, action, knots)
    assert not audit["q4_accepted"]
    for case, checks in audit["cases"].items():
        assert checks["public_equal"]
        assert checks["device_costs_equal"] is (True if case in ("control", "counterfactual_prefix") else None)
        assert checks["stop_equal"] == checks["q5_diagnostic"] == (case in ("control", "counterfactual_prefix"))
        assert checks["q4_diagnostic"]
    with pytest.raises(ValueError):
        rr.replay(name.replace("q5", "q4"), rows, knots)


def test_pair_uses_only_within_request_timestamps_and_no_sign_gate(knots):
    name = b.pair_name(False, 332)
    rows = b.simulate_rows(name, knots)
    for r in rows:
        r["timestamp"] = 10_000 - r["request"]*1_000 + r["index"] * (.07 + r["request"]*.03)
    result = rr.replay(name, rows, knots)
    assert result["passed"]
    roles = b.groups(rows)
    for arm, prefix, macro, step in (("align", .07, 0., .10), ("probe", .13, .32, .19)):
        for k in range(1, 13):
            point = result["J"][arm][str(k)]
            seconds = prefix + macro + k*step
            assert point["charged_s"] == pytest.approx(seconds)
            for key, value in (("VIS", lambda r: r["vis_3"]), ("IR", lambda r: predict(r, knots))):
                scored = [roles[arm+"/prefix"][0]] + [roles[f"{arm}/service{i}"][0] for i in range(1, k+1)]
                assert point[key] == pytest.approx((sum(b.loss(value(r)) for r in scored) + b.GAMMA * seconds)/16)
                delta = result["J"]["align"][str(k)][key] - result["J"]["probe"][str(k)][key]
                assert result["D_lock"][str(k)][key] == delta
    assert result["D_lock"]["1"]["IR"] < 0
    assert result["descriptive_K"] == [4, 5, 6]


def test_objective_equality_fails_and_assignment_cannot_be_silently_fixed(knots):
    name = b.pair_name(True, 332)
    rows = b.simulate_rows(name, knots)
    for r in rows:
        r["vis_3"] = predict(r, knots)
        if r["label"].startswith("align/service") and "anchor" not in r["label"]:
            r["vis_3"] += b.TARGET * .010 * 16 / 12
    result = rr.replay(name, rows, knots)
    assert not result["passed"] and result["discrimination_passed"]
    assert result["D_lock"]["12"]["audit_error"] == pytest.approx(.010)
    other = b.simulate_rows(b.pair_name(True, 0), knots)
    rows = b.simulate_rows(name, knots)
    rows[7] = other[7]
    result = rr.replay(name, rows, knots)
    assert not result["passed"] and result["received"] == 2
    assert result["public"]["probe"]["decision"]["ticks"] == 0


@pytest.mark.parametrize("first", (True, False))
def test_failed_prefix_aborts_before_diagnostic_and_no_second_path_memory(first, knots):
    name = b.pair_name(first, 332)
    rows = b.simulate_rows(name, knots)
    prefix = b.groups(rows)["probe/prefix"][0]
    prefix["ir_3"] = 720
    result = rr.replay(name, rows, knots)
    assert not result["passed"] and not result["diagnostic_reached"]
    assert result["received"] == (1 if first else 3) and "probe" not in result["public"]
    for prefix in (3, 1000, 37):
        assert rr.decide(rr.PublicInput("probe", prefix, 12))["ticks"] == 332


def test_first_available_deadline_and_metadata_stop(knots):
    name = b.pair_name(True, 332)
    rows = b.simulate_rows(name, knots)
    for key in ("overhead", "motion", "first", "cadence"):
        clock = rr.fixture_timing(name)
        clock["requests"][0]["observed"][key] = 50
        result = rr.replay(name, rows, knots, timing=clock)
        assert result["received"] == 1 and not result["diagnostic_reached"]
    clock = rr.fixture_timing(name)
    clock["fresh"] = False
    assert rr.replay(name, rows, knots, timing=clock)["received"] == 0


@pytest.mark.parametrize("name", ["B1", "B2", "B3", b.pair_name(True, b.B)])
@pytest.mark.parametrize("boot,nested", [(27., 28.), (27., 40.), (40., 27.), (28., 27.), (28., 28.)])
def test_boot_observation_at_its_first_available_boundary(knots, name, boot, nested):
    parts = rr.request_envelopes(name, b.simulate_rows(name, knots))
    clock = rr.fixture_timing(name)
    clock["boot_s"] = boot
    clock["requests"][0]["observed"]["boot"] = nested
    result = rr.replay(name, parts, knots, timing=clock)
    if boot == 40. or (boot == 28. and name in ("B2", "B3")):
        count = 0
    elif nested > boot:
        count = 1
    else:
        count = len(parts)
        for actual, base in zip(result["private"]["boundaries"],
                                rr.replay(name, parts, knots)["private"]["boundaries"], strict=True):
            assert actual["floors"]["boot"] == 28.
            assert actual["margin_s"] == pytest.approx(base["margin_s"] - 1.)
    assert result["planned"] == len(parts)
    assert result["attempted"] == result["received"] == count
    assert [r["rows"] for r in result["private"]["raw"]] == parts[:count]
    assert result["passed"] is (count == len(parts) and nested <= boot)


@pytest.mark.parametrize("field,invalid", [
    ("preopen_s", 4.999), ("preopen_s", math.inf), ("boot_s", -1.), ("boot_s", True),
    ("boot_s", math.nan), ("close_s", 5.999), ("deadline_s", math.inf),
    ("fresh", False), ("positions_verified", False), ("ambiguous", True),
])
def test_opening_failure_never_enters_preloaded_request(knots, field, invalid):
    clock = rr.fixture_timing("B1")
    clock[field] = invalid
    result = rr.replay("B1", [b.simulate_rows("B1", knots)], knots, timing=clock)
    assert result["stopped"] and not result["passed"]
    assert result["attempted"] == result["received"] == 0
    assert result["private"]["raw"] == []


@pytest.mark.parametrize("value", [True, math.nan, math.inf, -1.])
def test_invalid_nested_boot_cannot_discard_returned_response(knots, value):
    clock = rr.fixture_timing("B1")
    clock["requests"][0]["observed"]["boot"] = value
    rows = b.simulate_rows("B1", knots)
    result = rr.replay("B1", [rows], knots, timing=clock)
    assert result["stopped"] and not result["passed"]
    assert result["private"]["raw"][0]["rows"] == rows


def test_interruption_sanitized_and_prior_seals_preserved(knots):
    name = b.pair_name(True, 332)
    rows = b.simulate_rows(name, knots)
    canary = "NeverPersistTransportCanary"
    error = type(canary, (Exception,), {})(canary)
    error.code, error.request_id, error.scheduler_id = 409, "safe-1", "/" + canary
    clock = rr.fixture_timing(name)
    clock["requests"] = clock["requests"][:3]
    parts = rr.request_envelopes(name, rows)
    outcome = rr.replay(name, parts[:2], knots, timing=clock, interruption=(2, error))
    event = rr.interruption_event(name, error, request=2)
    assert outcome == rr.replay(name, parts, knots, timing=clock, interruption=event)
    assert outcome["private"]["interruption"] == asdict(event)
    assert (outcome["planned"], outcome["attempted"], outcome["received"]) == (5, 3, 2)
    assert not outcome["passed"] and outcome["retries"] == 0 and outcome["stopped"]
    assert [len(record["rows"]) for record in outcome["private"]["raw"]] == [6, 3]
    diagnostic = outcome["private"]["transport_diagnostic"]
    assert diagnostic["error_class"] == "UnexpectedError" and diagnostic["http_status"] == 409
    assert diagnostic["private"] == dict(request_id="safe-1", scheduler_id=None)
    assert canary not in json.dumps(outcome)
    assert diagnostic["plan_digest"] == b.digest(timing.serialize(b.plans()[name][2]))
    assert all(b.digest(part["rows"]) == part["sha256"] for part in outcome["private"]["raw"])


@pytest.mark.parametrize("q,bad_index", [(0, 1), (1, 1), (1, 2), (2, 3)])
def test_malformed_future_envelope_cannot_preempt_a_request_interruption(knots, q, bad_index):
    name = b.pair_name(True, b.B)
    parts = rr.request_envelopes(name, b.simulate_rows(name, knots))
    error = TimeoutError()
    outcome = rr.replay(name, parts[:bad_index] + ["bad_future"], knots, interruption=(q, error))
    event = rr.interruption_event(name, error, request=q)
    assert outcome == rr.replay(name, parts[:q], knots, interruption=event)
    assert outcome["stopped"] and not outcome["passed"]
    assert outcome["attempted"] == q + 1 and outcome["received"] == q
    private = outcome["private"]
    assert private["interruption"] == asdict(event) and private["transport_diagnostic"] == event.diagnostic
    assert "unpartitioned_payload" not in private
    assert [record["rows"] for record in private["raw"]] == parts[:q]


@pytest.mark.parametrize("phase,request_index,attempted,received", [
    ("open", None, 0, 0), ("request", 0, 1, 0), ("close", None, 1, 1),
])
def test_sanitized_interrupted_session_never_passes(knots, phase, request_index, attempted, received):
    error = TimeoutError("sensitive provider text")
    error.status_code, error.request_id, error.scheduler_id = 503, "a_0.test:1", "x"*128
    event = rr.interruption_event("B1", error, phase=phase, request=request_index, elapsed_s=1.25)
    restored = rr.validate_interruption("B1", json.loads(json.dumps(asdict(event))))
    assert restored == event
    steps = b.plans()["B1"][0] if phase == "request" else []
    assert event.diagnostic == dict(
        error_class="TimeoutError", http_status=503, local_elapsed_s=1.25,
        operation_count=len(steps), planned_frames=228 if steps else 0,
        plan_digest=b.digest(timing.serialize(steps)), private=dict(request_id="a_0.test:1", scheduler_id="x"*128),
    )
    result = rr.replay("B1", [b.simulate_rows("B1", knots)], knots, interruption=restored)
    assert result["stopped"] and not result["passed"] and not result.get("conditioning_screen_passed")
    assert result["loss_interval"] == [0., 1.]
    assert (result["planned"], result["attempted"], result["received"]) == (1, attempted, received)
    assert len(result["private"]["raw"]) == received
    assert result["private"]["interruption"] == asdict(event)
    assert result["private"]["transport_diagnostic"] == event.diagnostic
    assert "sensitive provider text" not in json.dumps(result)


@pytest.mark.parametrize("patch", [
    {"phase": "unknown"}, {"phase": "open"}, {"phase": "close"}, {"request": None},
    {"request": -1}, {"request": 1}, {"request": False}, {"body": "untrusted"},
])
def test_interruption_requires_exact_phase_and_scheduled_request(patch):
    event = rr.interruption_event("B1", TimeoutError(), request=0)
    with pytest.raises(ValueError):
        rr.validate_interruption("B1", asdict(event) | patch)


@pytest.mark.parametrize("field,value", [
    ("error_class", "provider detail"), ("http_status", 399), ("http_status", 600), ("http_status", 400.),
    ("local_elapsed_s", True), ("local_elapsed_s", -1.), ("local_elapsed_s", math.nan),
    ("operation_count", 161), ("operation_count", 162.), ("planned_frames", True), ("planned_frames", 229),
    ("plan_digest", "a"*64), ("headers", {}), ("private", {}), ("private", {"request_id": None}),
    ("private", dict(request_id=None, scheduler_id=None, url="untrusted")),
    ("private", dict(request_id="x"*129, scheduler_id=None)),
    ("private", dict(request_id=None, scheduler_id="https://invalid")),
])
def test_sanitized_diagnostic_rejects_untrusted_fields_and_mismatched_plan(field, value):
    event = rr.interruption_event("B1", TimeoutError(), request=0)
    event.diagnostic[field] = value
    with pytest.raises(ValueError):
        rr.validate_interruption("B1", event)


def test_cli_rejects_live_and_verifies_synthetic_custody(knots, monkeypatch):
    with pytest.raises(SystemExit):
        cli.main(["--live"])
    from hegel_machine.track_b import p0_closure
    if not (p0_closure.ARCHIVE_DIR.exists() and p0_closure.C3_V5_ARCHIVE_DIR.exists()):
        pytest.skip("Requires private archive mirrors")
    from tempfile import TemporaryDirectory
    cli.OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=cli.OUTPUT) as stage:
        monkeypatch.setattr(cli, "OUTPUT", cli.Path(stage))
        summary = cli.verify()
        assert summary["rehearsal_passed"] and not summary["authorized"] and not summary["transport"]
        assert summary["positive"]["journal"]["gross_reserved"] == 400
        for name, expected in summary["sha256"].items():
            assert sha256((cli.OUTPUT / name).read_bytes()).hexdigest() == expected
        for block, run in summary["negative"].items():
            assert run["journal"]["frozen"] and not run["screens"][block]["passed"]
        assert summary["round_trip_verified"]
        published = json.loads((cli.OUTPUT / "rehearsal_summary.json").read_bytes())
        assert published == summary
        days = {}
        for block in b.CAPS:
            for prefix, run in ((block, published["positive"]), (f"failure_{block}", published["negative"][block])):
                receipt = run["journal"]["records"][block]
                screen, private, public = (json.loads((cli.OUTPUT / f"{prefix}_{key}.json").read_bytes())
                                           for key in ("screen", "private", "public"))
                assert "synthetic_wallet_debit" not in private
                assert run["screens"][block]["synthetic_wallet_debit"] == receipt["net_debit"]
                full = dict(screen, private=private, public=public)
                assert b.digest(full) == receipt["screen_sha256"]
                if prefix in ("B2", "B3"):
                    days[block] = full
        records = published["positive"]["journal"]["records"]
        assert cli.evaluate_days(days["B2"], days["B3"], receipts=records)["b255_evaluator_screen_passed"]
        (cli.OUTPUT / "failure_B4_private.json").write_bytes(b"{}")
        with pytest.raises(ValueError, match="failure_B4"):
            cli._verify_exports(cli.OUTPUT, published["positive"], published["negative"])


@pytest.mark.parametrize("error", ("duplicate", "span", "metadata", "order", "digest", "overrun", "wall",
                                   "missing", "nonfinite"))
def test_bad_prefix_stops_at_first_response_boundary(knots, error):
    name = b.pair_name(True, b.B)
    rows = b.simulate_rows(name, knots)
    clock = rr.fixture_timing(name)
    entry = clock["requests"][0]
    if error == "duplicate":
        rows.insert(6, rows[5].copy())
    elif error == "span":
        rows[5]["timestamp"] += 100
    elif error == "metadata":
        entry["observed"] = {}
    elif error == "order":
        entry["request"] = 3
    elif error == "digest":
        entry["steps_sha256"] = "0"*64
    elif error == "overrun":
        entry["host_s"] = 3.
    elif error == "wall":
        entry["wall_s"] = .0001
    elif error == "missing":
        rows[5] = None
    else:
        rows[5]["ir_3"] = float("inf")
    result = rr.replay(name, rows, knots, timing=clock)
    assert result["received"] == 1 and result["stopped"] and result["public"] == {}
    assert not result["diagnostic_reached"] and result["loss_interval"] == [0., 1.]
    record, = result["private"]["raw"]
    assert len(record["rows"]) == (7 if error == "duplicate" else 6)
    assert b.digest(record["rows"]) == record["sha256"]
    if error == "nonfinite":
        assert record["rows"][5]["ir_3"] == "inf"


def test_p1_04_extra_mislabeled_prefix_row_kept_before_any_diagnostic(knots):
    name = b.pair_name(True, 332)
    rows = b.simulate_rows(name, knots)
    responses = rr.request_envelopes(name, rows)
    rows.insert(6, dict(rows[5], request=99))
    responses[0].append(rows[6])
    for data in (rows, responses):
        result = rr.replay(name, data, knots)
        assert result["received"] == 1 and not result["diagnostic_reached"] and not result["passed"]
        record, = result["private"]["raw"]
        assert record["rows"] == rows[:7] and record["sha256"] == b.digest(rows[:7])


def test_p1_04_corrupt_b1_identity_preserves_all_received_rows(knots):
    rows = b.simulate_rows("B1", knots)
    rows[10]["request"] = 8
    result = rr.replay("B1", rows, knots)
    assert result["received"] == 1 and not result["passed"]
    record, = result["private"]["raw"]
    assert len(record["rows"]) == 228 and record["rows"] == rows and record["sha256"] == b.digest(rows)


def test_p1_04_later_envelopes_cannot_lose_extra_or_mislabeled_rows(knots):
    name = b.pair_name(False, 332)
    replies = rr.request_envelopes(name, b.simulate_rows(name, knots))
    replies[2].append(dict(replies[2][-1], request=3))
    result = rr.replay(name, replies, knots)
    assert not result["diagnostic_reached"] and not result["passed"]
    assert [part["rows"] for part in result["private"]["raw"]] == replies[:3]


def test_p1_08_b2_cadence_overrides_stale_observation_before_second_request(knots):
    rows = b.simulate_rows("B2", knots)
    record = rr.fixture_timing("B2")
    total = 0
    for row in rows[:176]:
        total += 1 - row["intervention"]
        row["timestamp"] += total * .020
    assert total == 153
    record["requests"][0]["wall_s"] += 3.060
    result = rr.replay("B2", rows, knots, timing=record)
    assert not result["passed"] and result["received"] == 1
    assert result["private"]["observations"][0]["cadence"] == pytest.approx(.131)
    assert result["private"]["timing"]["requests"][0]["observed"]["cadence"] < .12
    assert result["private"]["raw"][0]["rows"] == rows[:176]


def test_p2_03_missing_j_measurements_cannot_be_reported_as_equal_costs(knots):
    case = rr.shadow_audit(True, 332, knots)["cases"]["failed_prefix"]
    assert not case["q5_diagnostic"] and case["q4_diagnostic"]
    assert case["device_costs_equal"] is None
    assert case["device_cost_comparison_status"] == "unavailable_missing_measurements"


@pytest.mark.parametrize("case", ["mixed", "extra", "partial"])
def test_p1_04_ambiguous_stream_is_preserved_in_full_without_a_diagnostic(knots, case):
    name = b.pair_name(True, 332)
    rows = b.simulate_rows(name, knots)
    replies = rr.request_envelopes(name, rows)
    data = {"mixed": [replies[0], rows[5]], "extra": replies + [replies[-1]], "partial": rows[:7]}[case]
    outcome = rr.replay(name, data, knots)
    assert outcome["stopped"] and not outcome["diagnostic_reached"]
    assert outcome["private"]["unpartitioned_payload"] == data
    assert outcome["private"]["unpartitioned_sha256"] == b.digest(data)
