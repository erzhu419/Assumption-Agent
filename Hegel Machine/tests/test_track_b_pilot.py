"""Offline P0 contract tests. No Remote Lab credentials or requests are needed."""

import hashlib
import inspect
import json
import math
import shutil
import signal
import statistics
import sys
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import numpy as np
import pandas as pd
import pytest
from causalchamber import lab
from causalchamber.lab.api import API
from causalchamber.lab.chamber import Batch

ROOT = Path(__file__).resolve().parents[1]
RUN1 = ROOT.parent / "workflow/02_p0_pilot/live_lt_aeon_dlpv"
LOGIN_SIGNATURE = inspect.signature(lab.login)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/hegel_machine/track_b"))
sys.path.insert(0, str(ROOT / "scripts/track_b"))
import remote_pilot as pilot
import run_p0_pilot as cli


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("An offline test attempted to use the Remote Lab")

    monkeypatch.setattr(lab, "login", blocked)
    monkeypatch.setattr(API, "__init__", blocked)
    monkeypatch.setattr(API, "make_request", blocked)


def read(root, name="pilot_calibration.json"):
    return json.loads((root / name).read_text(encoding="utf8"))


def events(root):
    return [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]


@pytest.fixture(scope="module")
def dry_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("pilot")
    # Run the default CLI under an explicit network and credentials tripwire.
    with pytest.MonkeyPatch.context() as patch:
        def forbidden(*args, **kwargs):
            pytest.fail("Attempted Remote Lab access")
        patch.setattr(lab, "login", forbidden)
        patch.setattr(API, "__init__", forbidden)
        patch.setattr(API, "make_request", forbidden)
        patch.setenv("CAUSALCHAMBER_PASSWORD", "mock-password-never-read")
        patch.chdir(root)
        assert cli.main(["--mode", "dry-run"]) == 0
    directory = root / "workflow/02_p0_pilot/dry_run"
    return directory, read(directory)


def test_complete_calibration(dry_run):
    root, result = dry_run
    assert result["status"] == "complete"
    assert result["credits_spent"] == 0 and result["wallet_reconciled"]
    assert 0 < result["wallet_delta"] < result["reserved_credits"] <= 1000
    assert list(result["blocks"]) == list(pilot.CAPS)
    for name, record in result["blocks"].items():
        assert record["reserved"] <= pilot.CAPS[name]
        for attempt in record["attempts"]:
            assert attempt["elapsed_s"] <= record["reserved"]
    assert result["L0"]["levels"] == [128, 160, 192]
    assert result["L0"]["selected_spectrum"] == "white" and result["L0"]["qualified"]
    assert result["L0"]["clock_valid"]
    assert all(len(v) == 3 for v in result["L0"]["waits_s"].values())
    grid = result["L1"]
    assert grid["k"] == pytest.approx(.05267, abs=.001)
    assert grid["alpha_hw"] == pytest.approx(.5, abs=.002)
    assert grid["b_mode"] == [0, 3] and list(grid["sensitivity_ratios"]) == ["1/3", "0/3", "1/2"]
    assert result["frames_per_observation"] == 1
    assert pilot._ready(result, "L1")
    old_grid = {k: v for k, v in grid.items() if k != "signed_fault_verification"}
    assert not pilot._ready(dict(result, L1=old_grid), "L1")
    angle = math.degrees(math.acos(math.sqrt((grid["alpha_hw"] - grid["k"]) / (1 - grid["k"]))))
    assert grid["d_match_deg"] == pytest.approx(angle, abs=1e-10)
    assert grid["signed_offsets_deg"] == [-angle, angle]
    assert grid["command_bound_deg"] == 90 - grid["d_max_deg"] - abs(grid["pol_1_center_deg"])
    ref = result["L2"]
    assert ref["qualified_reference"] == "ir_3_fixed"
    assert ref["max_conditional_bias"] < ref["epsilon_L"] / 4
    assert ref["max_switch_transient"] < ref["bias_threshold"]
    assert ref["max_first_row_error"] < ref["prediction_bound"]
    assert all(len(c["first_row_errors"]) == 2 for c in ref["held_out"])
    assert ref["fallback_validated"]
    assert {c["mode"] for c in ref["held_out"]} == {"A", "B"}
    assert all(c["supported"] for c in ref["held_out"])
    assert set(ref["f_cal"]) == {"128", "160", "192"}
    for fit in ref["f_cal"].values():
        assert fit["monotone"] and not fit["extrapolate"]
        assert sorted(fit["nominal_vis_3"]) == fit["nominal_vis_3"]
    assert {c["order"] for c in ref["cycles"]} == {"ABBA", "BAAB"}
    assert len(ref["audits"]) == 6 and all(len(a["resumed_deltas"]) == 5 for a in ref["audits"])
    diagnostics = result["L3"]
    assert len(diagnostics["trials"]) == 8
    assert diagnostics["cheapest_primitive"] == "one_sided"
    assert diagnostics["diagnostic_seconds"]["one_sided"] < diagnostics["diagnostic_seconds"]["two_sided"]
    assert diagnostics["remedy_loss_separation"] > 0
    assert diagnostics["dual_control_separation"] > diagnostics["ambiguity_span"]
    timing = result["L4"]
    assert len(timing["workload"]) == 16
    assert len(timing["routine_seconds"]) == 3
    assert timing["s_0"] == statistics.median(timing["routine_seconds"]) / 16
    assert timing["gamma_star"] == 1 / timing["s_0"]
    assert set(timing["carryover"]) == {"1"} and timing["washout_s"] == 1
    assert timing["untested_washouts_s"] == [3, 6]
    assert all(set(checks) == {"hot", "probe_-1", "motion_-1", "probe_1", "motion_1"}
               for checks in timing["carryover"].values())
    assert timing["paired_wall_s"] > 0
    for k in (1, 4):
        arm = timing["paired_trial"][str(k)]
        assert len(arm["public_batches"]) == 4 // k
        assert all(len(b) == k for b in arm["public_batches"])
        assert len(arm["private_reference"]) == 4
    assert (root / "pilot_report.md").read_text().startswith("# Track B")


def test_completed_optics_never_spend_reserve_on_wind(dry_run):
    root, result = dry_run
    assert result["reserved_credits"] == 920
    assert result["reserve"]["priorities"] == []
    assert result["reserve"]["available"] == 80
    assert result["reserve"]["wallet_delta"] == result["reserve"]["credits_spent"] == 0
    assert result["blocks"]["Reserve"] == dict(status="skipped_not_needed", reserved=0, attempts=[])
    reserve_events = [e for e in events(root) if e.get("block") == "Reserve"]
    assert [e["event"] for e in reserve_events] == ["skipped"]
    assert "Reserve: skipped_not_needed (0 credits spent)" in (root / "pilot_report.md").read_text()


def test_wind_physics_and_screen(dry_run):
    _, result = dry_run
    match = result["W0"]
    assert match["matched"] and max(match["signed_changes_pa"]) < 0
    assert match["mismatch_pa"] <= .5
    assert result["W1"]["complete_pairs"] >= 2
    for case in result["W1"]["trials"]:
        assert case["full"]["slope_pa_s"] > 0
        assert case["full"]["complete_s"] > case["full"]["recovery_s"] > 0
    assert [len(cycle["trials"]) for cycle in result["W2"]["rounds"]] == [9, 6]
    for cycle in result["W2"]["rounds"]:
        assert cycle["complete"]
        assert {t["path"] for t in cycle["trials"]} == {"ordinary", "no_change", "full"}
    screen = result["wind_feasibility_screen"]
    assert screen["rounds_completed"] == 2 and "Stage P1/P2" in screen["evidence"]
    checks = screen["checks"]
    assert checks["signed_pressure_match"] and checks["distinct_remedies"]
    assert checks["incremental_discrimination"] == (screen["accuracy_gain_over_ordinary"] > 0)
    assert checks["complete_recovery"] == (screen["complete_p95_s"] <= screen["recovery_cap_s"])
    assert not checks["budget_compatible"] and screen["option_b"]["budget_ceiling_usd"] is None
    assert screen["passed"] == all(checks.values())
    assert screen["counts"]["full"]["sham"]["n"] == 1
    assert screen["counts"]["full"]["hatch"]["n"] == 2


def test_wind_screen_can_pass_with_measured_timing_and_budget(tmp_path, monkeypatch):
    predict, step = pilot._wind_predict, pilot._wind_step

    def weak_ordinary(fit, path, prefix, change):
        return "sham" if path == "ordinary" else predict(fit, path, prefix, change)

    def fast_recovery(*args):
        measurement = step(*args)
        measurement["complete_s"] = 4.4
        return measurement

    monkeypatch.setattr(pilot, "_wind_predict", weak_ordinary)
    monkeypatch.setattr(pilot, "_wind_step", fast_recovery)
    assert cli.main(["--out-dir", str(tmp_path), "--budget-ceiling-usd", "250"]) == 0
    result = read(tmp_path)
    screen = result["wind_feasibility_screen"]
    assert screen["passed"] and len(screen["checks"]) == 5
    plan = screen["option_b"]
    assert plan["measured_paired_wall_s"] == result["L4"]["paired_wall_s"]
    assert plan["projected_usd"] == pytest.approx(13200 * .016 / .85)
    assert plan["budget_ceiling_usd"] == 250
    assert not pilot._option_b(result["L4"], 200)["compatible"]
    assert not pilot._option_b(dict(paired_wall_s=30, washout_s=1), 250)["compatible"]
    assert not pilot._option_b({}, 250)["compatible"]
    for bad in ("nan", "inf", "-1"):
        with pytest.raises(SystemExit):
            cli.main(["--budget-ceiling-usd", bad])


def test_custody_and_minimum_rows(dry_run):
    root, result = dry_run
    manifest = read(root, "pilot_custody_manifest.json")
    # Mutable cumulative accounting must not invalidate a previous run's seal.
    state = read(root, "pilot_budget_state.json")
    assert state["calibration_sha256"] == manifest["sha256"]["pilot_calibration.json"]
    assert state["reserved_credits"] == result["cumulative_reserved_credits"]
    assert state["wallet_delta"] == result["wallet_delta"]
    assert set(manifest["sha256"]) == {p.name for p in root.iterdir()} - {
        "pilot_custody_manifest.json", "pilot_budget_state.json"}
    for name, digest in manifest["sha256"].items():
        contents = (root / name).read_bytes()
        assert hashlib.sha256(contents).hexdigest() == digest
        assert b"mock-password-never-read" not in contents
    ledger = events(root)
    assert all("monotonic" in e and "utc" in e for e in ledger)
    received = [e for e in ledger if e["event"] == "received"]
    assert manifest["raw_frames"] == len(received)
    assert len({e["raw"] for e in received}) == len(received)
    assert all(e["sha256"] == manifest["sha256"][e["raw"]] for e in received)
    counts = {e["label"]: e["rows"] for e in received}
    assert counts["dark_open"] == 10 and counts["sensitivity_grid"] == 12*4 + 8
    assert counts["off"] == 12 and counts["baseline"] >= 24
    assert all(counts[f"routine_{i}"] == 17 for i in range(3))
    commands = [e for e in ledger if e["event"] == "dispatch"]
    assert all(e["instructions"] and e["retries"] == 0 for e in commands)
    assert all(e["estimate_s"] + 6 <= e["remaining_s"] for e in commands)
    for command in commands:
        for wire in command["instructions"]:
            if wire.startswith("SET,"):
                _, name, value = wire.split(",")
                if name in pilot.LIGHT_BASE:
                    assert float(value) == pilot.LIGHT_BASE[name]
    sessions = [e for e in ledger if e["event"] == "session"]
    assert all(e["config_version"] == "1.1" and e["codebase_version"] for e in sessions)
    assert [s["block"] for s in sessions] == list(pilot.CAPS)[:-1]


def test_drift_fallback_and_symmetric_flush(tmp_path):
    result = pilot.run_pilot(tmp_path, blocks=["L0", "L1", "L2", "L3", "L4"],
                             adapter=pilot.MockChamberAdapter(ir_drift=True, switch_transient=True))
    ref = result["L2"]
    assert ref["max_conditional_bias"] > ref["bias_threshold"]
    assert ref["qualified_reference"] == "vis_3_symmetric_fallback"
    assert ref["fallback_validated"] and result["status"] == "complete"
    assert all(len(a["paths"]["control"]["resumed"]) == 5 for a in ref["audits"])
    received = [e for e in events(tmp_path) if e["event"] == "received"]
    assert [e["rows"] for e in received if e["label"].startswith("diagnostics_")] == [124, 124]
    assert next(e["rows"] for e in received if e["label"] == "paired_K4_0") == 24


@pytest.mark.parametrize("fault", ["transient", 0, 17, 65535])
def test_first_post_actuation_ir_fault_rejects_fixed_reference(tmp_path, monkeypatch, fault):
    light = pilot._MockSession._light

    def inject(self, frame):
        light(self, frame)
        if self.owner.counter == 3:  # Only L2. Keep all settled samples untouched.
            first = frame.intervention.eq(1) & frame[list(pilot.RGB)].gt(0).any(axis=1)
            frame.loc[first, "ir_3"] = (
                (frame.loc[first, "ir_3"] * 1.20).round().astype(int) if fault == "transient" else fault)

    monkeypatch.setattr(pilot._MockSession, "_light", inject)
    result = pilot.run_pilot(tmp_path, blocks=["L0", "L1", "L2"])
    ref = result["L2"]
    if fault in (0, 65535):
        assert ref["clipped"] and ref["high_clipped" if fault == 65535 else "low_clipped"]
        assert ref["qualified_reference"] is None and not ref["fallback_validated"]
        assert result["blocks"]["L2"]["status"] == "partial"
        return
    assert ref["qualified_reference"] == "vis_3_symmetric_fallback"
    assert ref["fallback_validated"]
    assert max(abs(row["settled_bias"]) for row in ref["held_out"]) < ref["bias_threshold"]
    if fault == "transient":
        assert ref["max_first_row_error"] > ref["prediction_bound"]
        assert ref["max_switch_transient"] > ref["bias_threshold"]
    else:
        assert fault > ref["dark_floor"]["ir_3"] and not all(c["supported"] for c in ref["held_out"])


def test_unmatched_wind_redirect(tmp_path):
    result = pilot.run_pilot(tmp_path, blocks=["W0", "W1", "W2", "Reserve"],
                             adapter=pilot.MockChamberAdapter(wind_mismatch=True))
    assert not result["W0"]["matched"]
    assert set(result["blocks"]) == {"W0", "Reserve"}
    assert result["blocks"]["Reserve"]["reserved"] == 0
    assert set(result["skipped"]) == {"W1", "W2"}
    assert result["reserve"]["redirected_wind_seconds"] == 190
    assert result["reserve"]["available"] == 290
    assert not result["wind_feasibility_screen"]["passed"]
    assert len([e for e in events(tmp_path) if e["event"] == "session"]) == 1


def test_partial_clock_preserves_completed_samples(tmp_path):
    result = pilot.run_pilot(tmp_path, blocks=["L0", "L1"], max_credits=90,
                             adapter=pilot.MockChamberAdapter(slowdown=8))
    assert result["status"] == "partial" and result["reserved_credits"] == 90
    attempt = result["blocks"]["L0"]["attempts"][0]
    assert "cleanup" in attempt["reason"] and attempt["elapsed_s"] < 90
    assert 0 < result["wallet_delta"] < 90 and "L1" in result["skipped"]
    assert read(tmp_path, "pilot_custody_manifest.json")["raw_frames"] > 0


def test_rescue_only_locks_after_complete_traces(tmp_path, monkeypatch):
    acquire = pilot.Pilot.acquire

    def interrupt(self, label, instructions):
        if self.block == "L4" and label == "routine_2":
            raise pilot.BudgetStop("Delayed response left no time for a third trace")
        if self.block == "Reserve" and label == "routine_2":
            assert self.results["L4"]["gamma_star"] is None
        return acquire(self, label, instructions)

    monkeypatch.setattr(pilot.Pilot, "acquire", interrupt)
    result = pilot.run_pilot(tmp_path, blocks=["L0", "L1", "L4", "Reserve"])
    assert result["reserve"]["priorities"] == ["routine", "carryover"]
    assert result["blocks"]["Reserve"]["status"] == "complete"
    assert len(result["L4"]["routine_seconds"]) == 3
    assert result["L4"]["gamma_star"] == 1 / result["L4"]["s_0"]
    assert all(e["config"] == "standard" for e in events(tmp_path) if e["event"] == "session")


def test_split_cli_runs_share_a_single_thousand_credit_budget(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    acquire = pilot.Pilot.acquire

    def interrupt(self, label, instructions):
        if self.block == "L4" and label == "routine_2":
            raise pilot.BudgetStop("Unresolved optical timing")
        return acquire(self, label, instructions)

    monkeypatch.setattr(pilot.Pilot, "acquire", interrupt)
    delta = 0
    for blocks, expected, exit_code in (("L0,L1", 220, 0), ("L2,L3,L4", 630, 1), ("W0,W1,W2,Reserve", 1000, 0)):
        assert cli.main(["--out-dir", ".", "--blocks", blocks]) == exit_code
        state = read(tmp_path, "pilot_budget_state.json")
        result = read(tmp_path, state["calibration"])
        delta += result["wallet_delta"]
        assert state["reserved_credits"] == result["cumulative_reserved_credits"] == expected
        assert state["wallet_delta"] == result["cumulative_wallet_delta"] == delta
    assert state["by_block"] == {**pilot.CAPS, "Reserve": 80}
    # The resumed seed produces 2610 counts in an audit against 2609.47 upper support.
    assert result["L2"]["unsupported_reference_extrapolation"]
    assert result["L2"]["qualified_reference"] == "vis_3_symmetric_fallback"
    assert result["reserve"]["priorities"] == ["routine", "carryover"]
    assert len(result["L4"]["routine_seconds"]) == 3
    assert result["L4"]["washout_s"] == 1
    assert 0 < delta < 1000  # Refunds never reopen the gross ceiling.
    with pytest.raises(pilot.BudgetStop, match="L0"):
        pilot.run_pilot(tmp_path, blocks=["L0", "W0"])
    retry = pilot.run_pilot(tmp_path, blocks=["W0"])
    assert retry["status"] == "partial"
    assert retry["reserved_credits"] == retry["wallet_delta"] == 0
    assert retry["cumulative_reserved_credits"] == 1000
    assert not any(e["event"] == "opening" for e in events(Path(retry["output_dir"])))
    first = read(tmp_path, "pilot_custody_manifest.json")
    for name, digest in first["sha256"].items():
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest


def test_durable_before_dispatch_and_smaller_cumulative_limit(tmp_path, monkeypatch):
    submit = pilot._MockProtocol.submit

    def verify(self):
        state = read(tmp_path, "pilot_budget_state.json")
        assert state["reserved_credits"] >= self.cost(False)
        return submit(self)

    monkeypatch.setattr(pilot._MockProtocol, "submit", verify)
    first = pilot.run_pilot(tmp_path, queue=True, blocks=["L0"])
    ceiling = first["reserved_credits"] + 59
    second = pilot.run_pilot(tmp_path, blocks=["L1"], max_credits=ceiling)
    assert second["reserved_credits"] == 0 and second["status"] == "partial"
    assert second["cumulative_reserved_credits"] == first["reserved_credits"]
    assert second["cumulative_wallet_delta"] == first["wallet_delta"]
    with pytest.raises(ValueError, match="another mode or chamber"):
        pilot.run_pilot(tmp_path, light_chamber_id="other", blocks=["L0"])
    (tmp_path / "pilot_budget_state.json").write_text("{")
    with pytest.raises(ValueError):
        pilot.run_pilot(tmp_path, blocks=["L0"])


def test_lost_session_reply_does_not_reopen_budget(tmp_path, monkeypatch):
    adapter = pilot.MockChamberAdapter()

    def lost_reply(*args):
        assert read(tmp_path, "pilot_budget_state.json")["reserved_credits"] == 110
        with pytest.raises(BlockingIOError):
            pilot.run_pilot(tmp_path, blocks=["L0"])
        raise KeyboardInterrupt

    monkeypatch.setattr(adapter, "session", lost_reply)
    first = pilot.run_pilot(tmp_path, blocks=["L0"], adapter=adapter)
    assert first["status"] == "interrupted" and first["wallet_delta"] == 0
    with pytest.raises(pilot.BudgetStop, match="L0"):
        pilot.run_pilot(tmp_path, blocks=["L0"])
    assert read(tmp_path, "pilot_budget_state.json")["reserved_credits"] == 110


def test_legacy_mock_evidence_remains_intact(tmp_path):
    # Pre-ledger dry runs have no persistent state and no real spending.
    (tmp_path / "events.jsonl").touch()
    original = json.dumps({"mode": "dry-run", "credits_spent": 0})
    (tmp_path / "pilot_calibration.json").write_text(original)
    result = pilot.run_pilot(tmp_path, blocks=["L0"])
    assert result["status"] == "complete" and result["output_dir"] != str(tmp_path)
    assert (tmp_path / "pilot_calibration.json").read_text() == original
    assert read(tmp_path, "pilot_budget_state.json")["reserved_credits"] == 110
    (tmp_path / "pilot_budget_state.json").unlink()
    with pytest.raises(ValueError, match="no budget state"):
        pilot.run_pilot(tmp_path, blocks=["L0"])


def test_queue_costs_and_downloads(tmp_path):
    result = pilot.run_pilot(tmp_path, queue=True, adapter=pilot.MockChamberAdapter(first_row_deficit=0))
    assert result["status"] == "complete"
    assert set(result["blocks"]) == set(pilot.QUEUE_BLOCKS)
    assert result["L2"]["qualified_reference"] == "ir_3_fixed"
    ledger = events(tmp_path)
    for block, record in result["blocks"].items():
        quotes = [e["quote"] for e in ledger if e["event"] == "dispatch" and e["block"] == block]
        assert sum(quotes) == record["reserved"] <= pilot.CAPS[block]
    assert all(e.get("experiment_id") for e in ledger if e["event"] == "received")


def test_queue_latency_stops_further_sequences_before_cap(tmp_path, monkeypatch):
    adapter = pilot.MockChamberAdapter()
    download = adapter.download

    def delayed(job):
        adapter.now += 10
        return download(job)

    monkeypatch.setattr(adapter, "download", delayed)
    result = pilot.run_pilot(tmp_path, queue=True, blocks=["L0"], adapter=adapter)
    attempt = result["blocks"]["L0"]["attempts"][0]
    assert attempt["status"] == "partial"
    assert attempt["elapsed_s"] == adapter.now <= pilot.CAPS["L0"] - 6
    assert 1 < adapter.counter < 14


def test_queue_overquote_never_submits(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot._MockProtocol, "cost", lambda self, verbose=True: 111)
    monkeypatch.setattr(pilot._MockProtocol, "submit", lambda self: pytest.fail("Submitted over cap"))
    result = pilot.run_pilot(tmp_path, queue=True, blocks=["L0"])
    assert result["wallet_delta"] == result["reserved_credits"] == 0
    assert result["status"] == "partial"


def test_minimum_and_hard_global_cap(tmp_path):
    for invalid in (0, -1, 1001, 2.5, True):
        with pytest.raises(ValueError):
            pilot.CreditGuard(invalid)
    guard = pilot.CreditGuard(115)
    guard.commit("L0", 110)
    with pytest.raises(pilot.BudgetStop):
        guard.commit("L0", 1)
    with pytest.raises(pilot.BudgetStop):
        guard.commit("L1", 6)
    result = pilot.run_pilot(tmp_path, max_credits=59, blocks=["L0"])
    assert result["reserved_credits"] == result["wallet_delta"] == 0
    assert result["status"] == "partial"
    another = pilot.run_pilot(tmp_path, blocks=["L0", "L1"], max_credits=100)
    assert another["output_dir"] != str(tmp_path)
    assert read(tmp_path) == result
    assert another["reserved_credits"] == 100 and another["status"] == "partial"


@pytest.mark.parametrize("config,settings", [
    ("standard", {"pol_1": 271}), ("standard", {"red": 256}),
    ("standard", {"red": 32.5}), ("standard", {"led_3_uv": 1}),
    ("standard", {"diode_vis_3": 2}), ("standard", {"t_vis_3": 4}),
    ("standard", {"t_ir_3": 1}), ("standard", {"current": 0}),
    ("full", {"load_in": 1.1}), ("full", {"load_out": -1}), ("full", {"hatch": 46}),
])
def test_invalid_settings(config, settings):
    with pytest.raises(ValueError):
        pilot.validate(config, pilot.sets(**settings))


def test_live_opt_in_precedes_login(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit):
        cli.main(["--mode", "live", "--light-chamber-id", "lt-aeon-dlpv"])
    with pytest.raises(ValueError):
        pilot.run_pilot(tmp_path, mode="live", light_chamber_id="lt-aeon-dlpv")
    with pytest.raises(ValueError):
        pilot.run_pilot(tmp_path, mode="live", confirm_live=True, light_chamber_id="mock", max_credits=1001)
    with pytest.raises(ValueError):
        pilot.run_pilot(tmp_path, adapter=object())
    with pytest.raises(ValueError):
        pilot.run_pilot(tmp_path, queue=True, blocks=["L3"])
    assert not list(tmp_path.iterdir())


def test_v1_signature_and_session_stop(monkeypatch):
    assert version("causalchamber") == "1.0.0"
    LOGIN_SIGNATURE.bind(credentials_file=None, credentials=("offline", "dummy"), verbose=False)
    for owner in (lab.Chamber, Batch, lab.Protocol):
        inspect.signature(owner.set).bind(None, "red", 32)
        inspect.signature(owner.measure).bind(None, 5, delay=0)
        inspect.signature(owner.wait).bind(None, 500)
    inspect.signature(lab.Chamber.new_batch).bind(None)
    inspect.signature(lab.Session.stop).bind(None)
    inspect.signature(Batch.submit).bind(None)
    inspect.signature(lab.Protocol.cost).bind(None, verbose=False)
    inspect.signature(lab.Protocol.submit).bind(None)
    remote = create_autospec(lab.Lab, instance=True)
    # Real Session context manager, with a stubbed transport and no initialization.
    session = object.__new__(lab.Session)
    stop = Mock()
    monkeypatch.setattr(session, "stop", stop)
    remote.new_session.return_value = session
    login = Mock(return_value=remote)
    monkeypatch.setattr(lab, "login", login)
    monkeypatch.setenv("CAUSALCHAMBER_USER", "offline")
    monkeypatch.setenv("CAUSALCHAMBER_PASSWORD", "sentinel")
    adapter = pilot.LiveChamberAdapter()
    login.assert_called_once_with(credentials_file=None, credentials=("offline", "sentinel"), verbose=False)
    with pytest.raises(KeyboardInterrupt):
        with adapter.session("lt-offline", "standard", 110):
            raise KeyboardInterrupt
    stop.assert_called_once_with()
    remote.new_session.assert_called_once_with("lt-offline", "standard", 110, verbose=False)
    remote.get_experiment.return_value = {"status": "DONE", "config_version": "1.1"}
    remote.download_data.return_value = SimpleNamespace(dataframe=pd.DataFrame({"vis_3": [1]}))
    data, info = adapter.download("offline-job")
    assert info["config_version"] == "1.1" and data.vis_3.iloc[0] == 1
    pilot.LiveChamberAdapter("/offline/no-file.ini")
    login.assert_called_with(credentials_file="/offline/no-file.ini", credentials=None, verbose=False)


def stub_lab(monkeypatch, queue):
    """Exercise the live branch against a local Lab double and v1 builders."""
    virtual = pilot.MockChamberAdapter()
    remote = create_autospec(lab.Lab, instance=True)
    remote.get_account.side_effect = lambda: {"wallet": {"credits": virtual.wallet()}}
    remote.get_transactions.return_value = []
    remote.get_chamber.return_value = dict(
        chamber_id="lt-offline", chamber_model="Light Tunnel Mk2", chamber_state="ready",
        mode="queue" if queue else "interactive", session=None,
        configs=[dict(chamber_config="standard", config_version="1.1")])
    remote.new_session.side_effect = lambda cid, cfg, duration, verbose: virtual.session(cid, cfg, duration)
    remote.new_experiment.side_effect = virtual.protocol
    remote.get_experiment.return_value = dict(status="DONE", chamber_id="lt-offline",
                                            chamber_config="standard", config_version="1.1")
    remote.download_data.side_effect = lambda job, root, verbose: SimpleNamespace(
        dataframe=virtual.download(job)[0])
    monkeypatch.setattr(lab, "login", Mock(return_value=remote))
    return virtual, remote


@pytest.mark.parametrize("queue", [False, True])
def test_adapter_with_stubbed_v1_lab(tmp_path, monkeypatch, queue):
    virtual, remote = stub_lab(monkeypatch, queue)
    result = pilot.run_pilot(tmp_path / "live", mode="live", confirm_live=True, light_chamber_id="lt-offline",
                             blocks=["L0"], max_credits=110, credentials_file="/offline/fake.ini",
                             queue=queue)
    assert result["status"] == "complete" and result["wallet_reconciled"]
    assert result["credits_spent"] == 1000 - virtual.wallet() <= 110
    remote.get_chamber.assert_called_once_with("lt-offline", verbose=False)
    if queue:
        remote.new_session.assert_not_called()
        assert remote.new_experiment.call_count == remote.download_data.call_count > 1
    else:
        remote.new_session.assert_called_once_with("lt-offline", "standard", 110, verbose=False)
        remote.new_experiment.assert_not_called()


@pytest.mark.parametrize("status", ["QUEUED", "RUNNING"])
def test_delayed_queue_poll_cancels_at_block_deadline(tmp_path, monkeypatch, status):
    virtual, remote = stub_lab(monkeypatch, queue=True)
    sleeps = []

    def advance(seconds):
        sleeps.append(seconds)
        virtual.now += seconds

    def poll(job):
        assert virtual.now < 104
        if not sleeps:
            virtual.now += .375
        return {"status": status}

    monkeypatch.setattr(pilot.LiveChamberAdapter, "clock", staticmethod(virtual.clock))
    monkeypatch.setattr(pilot.time, "sleep", advance)
    remote.get_experiment.side_effect = poll
    result = pilot.run_pilot(tmp_path / "live", mode="live", confirm_live=True, light_chamber_id="lt-offline",
                             blocks=["L0"], credentials_file="/offline/fake.ini", queue=True)
    attempt = result["blocks"]["L0"]["attempts"][0]
    assert attempt["status"] == "partial" and "deadline" in attempt["reason"]
    assert attempt["elapsed_s"] == 104 and 0 < sleeps[-1] < 2
    remote.cancel_experiment.assert_called_once_with("mock-1")
    remote.new_experiment.assert_called_once()
    remote.download_data.assert_not_called()


def test_sdk_watchdog_interrupts_stalls_and_restores_timer(monkeypatch):
    _, remote = stub_lab(monkeypatch, queue=False)
    adapter = pilot.LiveChamberAdapter("/offline/fake.ini")
    original = signal.getsignal(signal.SIGALRM)
    monkeypatch.setattr(pilot, "HTTP_TIMEOUT_S", .025)
    remote.get_account.side_effect = lambda: time.sleep(.5)
    with pytest.raises(TimeoutError, match="request timeout"):
        adapter.wallet()
    assert signal.getitimer(signal.ITIMER_REAL) == (0, 0)
    assert signal.getsignal(signal.SIGALRM) == original


def test_interactive_deadline_stops_and_releases_session(tmp_path, monkeypatch):
    virtual, remote = stub_lab(monkeypatch, queue=False)
    monkeypatch.setattr(pilot.LiveChamberAdapter, "clock", staticmethod(virtual.clock))
    submit = pilot._MockSession._submit_instructions

    def delay(self, instructions):
        rows = submit(self, instructions)
        if rows is not None:
            virtual.now = 104.
        return rows

    monkeypatch.setattr(pilot._MockSession, "_submit_instructions", delay)
    root = tmp_path / "live"
    result = pilot.run_pilot(root, mode="live", confirm_live=True, light_chamber_id="lt-offline",
                             blocks=["L0"], credentials_file="/offline/fake.ini")
    attempt = result["blocks"]["L0"]["attempts"][0]
    assert attempt["status"] == "partial" and "deadline" in attempt["reason"]
    assert 104 < attempt["elapsed_s"] < 110
    assert len(virtual.history) == 1 and remote.new_session.call_count == 1
    assert [e["label"] for e in events(root) if e["event"] == "dispatch"] == ["dark_open"]


def test_truncated_batch_saved_before_stop(tmp_path, monkeypatch):
    submit = pilot._MockSession._submit_instructions

    def truncate(self, instructions):
        rows = submit(self, instructions)
        return rows.iloc[:2] if rows is not None else None

    monkeypatch.setattr(pilot._MockSession, "_submit_instructions", truncate)
    result = pilot.run_pilot(tmp_path, blocks=["L0"])
    assert result["status"] == "partial"
    assert result["wallet_delta"] < 90
    saved = next(e for e in events(tmp_path) if e["event"] == "received")
    assert saved["rows"] == len(pd.read_csv(tmp_path / saved["raw"])) == 2
    assert saved["raw"] in read(tmp_path, "pilot_custody_manifest.json")["sha256"]


def test_sanitized_provider_failure(tmp_path, monkeypatch, capsys):
    secret = "offline-test-password"
    monkeypatch.setenv("CAUSALCHAMBER_USER", "offline")
    monkeypatch.setenv("CAUSALCHAMBER_PASSWORD", secret)
    remote = create_autospec(lab.Lab, instance=True)
    remote.get_account.return_value = {"wallet": {"credits": 1000}}
    remote.get_transactions.return_value = [{"note": secret}]
    remote.get_chamber.side_effect = RuntimeError(secret)
    monkeypatch.setattr(lab, "login", Mock(return_value=remote))
    code = cli.main(["--mode", "live", "--light-chamber-id", "lt-offline",
                     "--global-budget-file", str(tmp_path / pilot.GLOBAL_BUDGET_FILE),
                     "--confirm-live", "--out-dir", str(tmp_path), "--blocks", "L0"])
    assert code == 1 and read(tmp_path)["status"] == "interrupted"
    assert secret not in str(capsys.readouterr())
    assert all(secret not in path.read_text() for path in tmp_path.iterdir())
    remote.new_session.assert_not_called()


def test_run1_read_only_replay_and_low_duty_knee(tmp_path, monkeypatch):
    seal = read(RUN1, "pilot_custody_manifest.json")
    assert len(seal["sha256"]) == 6
    assert hashlib.sha256((RUN1 / "pilot_custody_manifest.json").read_bytes()).hexdigest() == (
        "61ba8d407b14839b32276ca4d9007ae857995ec744a04e1fb72f2d728dd34dc6")
    for name, digest in seal["sha256"].items():
        assert hashlib.sha256((RUN1 / name).read_bytes()).hexdigest() == digest
    frames = [pd.read_csv(RUN1 / f"{i:04d}_L0.csv") for i in (1, 2, 3)]
    assert [rows.vis_3.tolist() for rows in frames] == [
        [0]*10, [6, 7, 15, 10, 10], [21, 32, 33, 28, 34]]
    dark = frames[0][pilot.OPTICAL_CHANNELS].mean().to_dict()
    # Preserve Run 1's four settled readings. Never synthesize a sixth row.
    cells = {int(rows.red.iloc[0]): pilot._settling(rows, dark) for rows in frames[1:]}
    assert cells[32]["vis_3"]["settled_mean"] == 10.5
    assert cells[64]["vis_3"]["settled_mean"] == 31.75
    assert cells[64]["vis_3"]["row0_deficit_frac"] == pytest.approx(1 - 21/31.75)
    slopes = [cells[u]["vis_3"]["dark_corrected"] / u for u in (32, 64)]
    assert slopes[1] / slopes[0] - 1 > .50  # old 8% forced-origin gate would abort
    # Replay these exact low-level summaries alongside a synthetic upper grid.
    # No Run-1 data is represented as a new acquisition.
    original = pilot._qualify_spectrum

    def replay(sweep, maximum, sd):
        if sweep["ascending"][64]["vis_3"]["settled_mean"] < 80:
            sweep["ascending"].update(cells)
        original(sweep, maximum, sd)

    monkeypatch.setattr(pilot, "_qualify_spectrum", replay)
    result = pilot.run_pilot(tmp_path, blocks=["L0"])
    red = result["L0"]["spectra"]["red"]
    assert red["ascending"][32] == cells[32] and red["ascending"][64] == cells[64]
    assert red["affine"]["vis_3"]["levels"] == [96, 128, 160, 192]
    assert red["checks"]["r2"] and red["checks"]["fractional_residual"]
    assert result["acquisition_status"] == "complete" and result["L0"]["qualified"]


def test_l0_packed_clock_motor_and_settling(dry_run):
    root, result = dry_run
    l0 = result["L0"]
    assert result["calibration_revision"] == read(root, pilot.BUDGET_FILE)["calibration_revision"] == "L0-v2.1"
    assert "calibration_revision = L0-v2.1" in (root / "pilot_report.md").read_text()
    assert l0["mid_anchor"] == 160 and l0["spectrum_selection_status"] == "provisional"
    assert l0["qualification_failures"] == [] and l0["ranking"][0] == "white"
    ledger = [e for e in events(root) if e.get("block") == "L0"]
    assert sum(e["event"] == "session" for e in ledger) == 1
    dispatches = [e for e in ledger if e["event"] == "dispatch"]
    assert [e["label"] for e in dispatches] == [
        "dark_open", "red_low", "red_high", "red_160_descending", "red_160_sham", "clock",
        "white_low", "white_128", "white_160", "white_192", "white_160_descending", "white_160_sham",
        "red_malus", "white_malus", "motor_and_dark_close", "blue_192_screen"]
    commands = {e["label"]: e["instructions"] for e in dispatches}
    assert dispatches[-1]["remaining_s"] >= 12 + result["design"]["cleanup_margin_s"]
    for spectrum in ("red", "white"):
        assert commands[f"{spectrum}_160_descending"] == commands[f"{spectrum}_160_sham"]
    paths = {e["label"]: root / e["raw"] for e in ledger if e["event"] == "received"}
    assert sum(len(pd.read_csv(path)) for label, path in paths.items() if label != "blue_192_screen") == 208
    opening = pd.read_csv(paths["dark_open"])
    assert len(opening) == 10 and not opening[list(pilot.RGB)].any().any()
    assert all(opening[key].eq(value).all() for key, value in pilot.LIGHT_BASE.items())
    clock = pd.read_csv(paths["clock"], converters={"timestamp": float})
    assert clock.red.eq(160).all() and not clock[["green", "blue"]].any().any()
    deltas = np.diff(clock.timestamp.to_numpy().reshape(3, 3, 2), axis=2).reshape(3, 3)
    assert l0["cadence_s"] == np.median(deltas[0])
    for ms, row in zip((0, 100, 500), deltas, strict=True):
        assert l0["waits_s"][str(ms)] == row.tolist()
        assert np.max(abs(row - l0["cadence_s"] - ms/1000)) <= .035
    motor = pd.read_csv(paths["motor_and_dark_close"], converters={"timestamp": float})
    assert len(motor) == 24 and motor.red.iloc[:18].eq(160).all()
    for angle, rows in ((0, motor.iloc[:9]), (45, motor.iloc[9:18])):
        assert rows.pol_1.tolist() == [0, angle, 0] * 3 and rows.pol_2.eq(0).all()
        trips = rows.timestamp.to_numpy().reshape(3, 3)
        assert l0["round_trip_s"][str(angle)] == (trips[:, 2] - trips[:, 0]).tolist()
    closing = motor.iloc[18:24]
    assert not closing[list(pilot.RGB)].any().any()
    for channel in pilot.OPTICAL_CHANNELS:
        assert l0["dark_close"][channel]["settled_mean"] == closing[channel].iloc[1:].mean()
    assert l0["motion_overhead_s"] == pytest.approx(1.)
    assert l0["motion_s_per_deg"] == l0["motion_overhead_s"] / 90
    groups = {"red": {"low": [64, 96, 128], "high": [160, 192]},
              "white": {"low": [64, 96], "128": [128], "160": [160], "192": [192]}}
    for spectrum, sweep in l0["spectra"].items():
        assert list(sweep["ascending"]) == ["64", "96", "128", "160", "192"]
        assert sweep["headroom_stop"] is None
        cells = {}
        for label, levels in groups[spectrum].items():
            batch = pd.read_csv(paths[f"{spectrum}_{label}"])
            assert batch.red.tolist() == np.repeat(levels, 6).tolist()
            for i, level in enumerate(levels):
                cells[str(level)] = batch.iloc[6*i:6*i+6].reset_index(drop=True)
        for u, cell in sweep["ascending"].items():
            rows = cells[u]
            assert len(rows) == 6
            for channel in pilot.OPTICAL_CHANNELS:
                y = rows[channel]
                mean, tail = y[1:].mean(), y[2:].mean()
                diag = cell[channel]
                assert diag["settled_mean"] == mean
                assert diag["row0_deficit_frac"] == pytest.approx((mean-y[0])/max(mean, 1e-9))
                assert diag["row1_vs_tail_frac"] == pytest.approx((y[1]-tail)/max(tail, 1e-9))
                assert diag["cv"] == pytest.approx(y[1:].std() / mean)
                assert diag["dark_corrected_cv"] == pytest.approx(y[1:].std() / (mean-l0["dark"][channel]))
                assert diag["sem_over_mean"] == pytest.approx(diag["cv"] / math.sqrt(5))
            assert cell["vis_3"]["row0_deficit_frac"] > .15
        for key, repeat in sweep["repeats"].items():
            assert key in ("descending", "sham") and abs(repeat["delta_frac"]) <= .03
            assert repeat["delta_counts"] == pytest.approx(
                repeat["vis_3"]["settled_mean"] - sweep["ascending"]["160"]["vis_3"]["settled_mean"])
        assert len(pd.read_csv(paths[f"{spectrum}_malus"])) == 36
        malus = sweep["malus"]
        assert malus["level"] == 192 and "angle_2_digital - angle_1_digital" in malus["sign_convention"]
        assert [p["commanded_deg"] for p in malus["points"]] == [0, 45, 90, 0, -45, 0]
        vis, ir = [malus["encoder_fit"][c] for c in ("vis_3", "ir_3")]
        assert malus["chromatic_k_diff"] == pytest.approx(vis["k_hat"] - ir["k_hat"])
        assert vis["contrast_ratio"] == pytest.approx(1 / vis["k_hat"])
        assert malus["commanded_fit"]["vis_3"]["k_hat"] == pytest.approx(vis["k_hat"], abs=.001)
    white = l0["spectra"]["white"]
    assert white["affine"]["vis_3"]["intercept"] < -40
    assert white["malus"]["encoder_fit"]["vis_3"]["k_hat"] == pytest.approx(.05267, abs=.002)
    assert l0["I_ref"] == {str(u): white["ascending"][str(u)]["vis_3"]["dark_corrected"]
                           for u in l0["levels"]}
    blue = l0["optional_probes"]["blue_192"]
    assert blue["status"] == "complete" and blue["contrast_ratio"]["vis_3"] == pytest.approx(15, abs=1)
    probe = pd.read_csv(paths["blue_192_screen"])
    assert probe.pol_2.tolist() == [0]*6 + [90]*6 + [0]*2
    assert probe.blue.eq(192).all() and not probe[["green", "red"]].any().any()


def test_encoder_sign_and_harmonic_phase():
    angles = np.array(pilot.MALUS_ANGLES, dtype=float) - .184
    fit = pilot._harmonic_fit(angles, 101 + 93 * np.cos(2 * np.deg2rad(angles - 17.5)))
    assert fit["theta_0_deg"] == pytest.approx(17.5)
    assert fit["k_hat"] == pytest.approx(8/194)
    assert fit["contrast_ratio"] == pytest.approx(194/8)


def test_constrained_malus_phase_and_dead_channel():
    x = np.array(pilot.MALUS_ANGLES) - .184
    fit = pilot._constrained_malus_fit(x, 2 + 620 * np.cos(np.deg2rad(x - 1.955))**2)
    assert fit["theta_0_deg"] == pytest.approx(1.955)
    assert fit["peak"] == pytest.approx(622)
    assert fit["trough"] == pytest.approx(2)
    assert fit["k_hat"] == pytest.approx(2 / 622)
    assert not fit["floor_boundary"] and fit["contrast_ratio"] == pytest.approx(311)
    assert fit["rms_over_peak"] < 1e-10
    dead = pilot._constrained_malus_fit(x, np.zeros_like(x))
    assert dead["peak"] == 0 and dead["k_hat"] is dead["contrast_ratio"] is None


def test_zero_optimum_malus_rejects_positive_aligned_residue(tmp_path, monkeypatch):
    light = pilot._MockSession._light

    def inject(self, frame):
        light(self, frame)
        if self.owner.current_label == "dark_open":
            frame["vis_3"] = 4
        if self.owner.current_label in ("white_malus", "red_malus"):
            # Each aligned tail has four 4s and one 5, all within the ADC domain.
            frame["vis_3"] = np.repeat([4, 1, 0, 4, 1, 4], 6)
            frame.loc[[5, 23, 35], "vis_3"] = 5

    monkeypatch.setattr(pilot._MockSession, "_light", inject)
    result = pilot.run_pilot(tmp_path, blocks=["L0", "L1"])
    sweep = result["L0"]["spectra"]["white"]
    malus = sweep["malus"]
    assert [p["vis_3"]["settled_mean"] for p in malus["points"]] == [4.2, 1, 0, 4.2, 1, 4.2]
    assert malus["direct_malus"]["vis_3"]["direct_k"] == pytest.approx(-20)
    fit = malus["constrained_encoder_fit"]["vis_3"]
    assert fit["peak"] == 0 and fit["k_hat"] is fit["rms_over_peak"] is None
    assert not sweep["checks"]["modulation"] and not sweep["qualified"]
    assert not result["l0_ready"] and "L1" in result["skipped"]


@pytest.mark.parametrize("aligned,peak,max_dark,rms,passes", [
    (80., 40., 76., .25, True),
    (79., 40., 0., .01, False),
    (80., 40., 77., .01, False),
    (80., 39., 0., .01, False),
    (80., 40., 0., .251, False),
    (80., 40., 0., None, False),
    (80., 40., 0., math.inf, False),
    (80., 40., 0., math.nan, False),
])
def test_malus_limits_at_zero_fitted_trough(dry_run, aligned, peak, max_dark, rms, passes):
    root, _ = dry_run
    sweep = read(root)["L0"]["spectra"]["white"]
    sweep["ascending"] = {int(k): cell for k, cell in sweep["ascending"].items()}
    malus = sweep["malus"]
    malus["direct_malus"]["vis_3"]["aligned"] = aligned
    malus["constrained_encoder_fit"]["vis_3"].update(peak=peak, trough=0., k_hat=0., rms_over_peak=rms)
    pilot._qualify_spectrum(sweep, max_dark, sd_dark=1.)
    assert sweep["checks"]["modulation"] is passes


def test_sealed_run2_white_malus_passes_without_overriding_noise_failure():
    l0 = read(RUN2)["L0"]
    sweep = l0["spectra"]["white"]
    sweep["ascending"] = {int(k): cell for k, cell in sweep["ascending"].items()}
    rows = _raw_batch(RUN2, "white_malus")
    assert rows.loc[rows.pol_2 == 90, "vis_3"].tolist() == [3, 5, 3, 2, 0, 1]
    pilot._malus_screen(SimpleNamespace(acquire=Mock(return_value=rows)), "white", sweep, l0["dark"])
    pilot._qualify_spectrum(sweep, l0["max_dark"], l0["sd_dark"])
    assert sweep["malus"]["direct_malus"]["vis_3"]["direct_contrast_ratio"] > 250
    assert sweep["checks"]["modulation"] and sweep["checks"]["crossed_signal"]
    assert not sweep["qualified"] and "cv_128" in sweep["qualification_failures"]


@pytest.mark.parametrize("crossed", [[3, 5, 3, 2, 0, 1], [0] * 6])
def test_run2_like_malus_floor_qualifies_without_infinite_contrast(tmp_path, monkeypatch, crossed):
    light = pilot._MockSession._light

    def inject(self, frame):
        light(self, frame)
        if self.owner.current_label == "dark_open":
            frame[["vis_3", "ir_3"]] = 0
        if self.owner.current_label == "white_malus":
            # Reproduce the Run-2 settled means. The remaining L0 cells stay synthetic.
            frame["vis_3"] = np.repeat([624.2, 326.8, 0., 624.4, 289., 624.4], 6)
            frame.loc[frame.pol_2 == 90, "vis_3"] = crossed
            frame["ir_3"] = np.repeat([2254.8, 1163., 14.6, 2254.6, 1074.8, 2254.8], 6)

    monkeypatch.setattr(pilot._MockSession, "_light", inject)
    sweep = pilot.run_pilot(tmp_path, blocks=["L0"])["L0"]["spectra"]["white"]
    assert sweep["qualified"] and sweep["checks"]["modulation"] and sweep["checks"]["crossed_signal"]
    malus = sweep["malus"]
    for basis in ("encoder_fit", "commanded_fit"):
        diagnostic = malus[basis]["vis_3"]
        assert diagnostic["k_hat"] < 0 and diagnostic["contrast_ratio"] is None
        fit = malus["constrained_" + basis]["vis_3"]
        assert fit["floor_boundary"] is True and fit["contrast_ratio"] is None
        assert 0 <= fit["k_hat"] < .10 and fit["peak"] == pytest.approx(623.6, abs=1)
        assert malus["constrained_" + basis]["ir_3"]["k_hat"] > 0
    direct = malus["direct_malus"]
    vis, ir = direct["vis_3"], direct["ir_3"]
    assert vis["aligned"] == pytest.approx(1873 / 3)
    assert vis["crossed"] == statistics.mean(crossed[1:])
    assert vis["direct_k"] == pytest.approx(vis["crossed"] / vis["aligned"])
    if vis["crossed"] > 0:
        assert vis["direct_contrast_ratio"] == pytest.approx(283.8, abs=.1)
    else:
        assert vis["direct_contrast_ratio"] is None
    assert ir["direct_contrast_ratio"] == pytest.approx(154.4, abs=.1)
    assert direct["vis_minus_ir_pp"] == pytest.approx(
        {"45": .76, "-45": -1.38, "90": 100 * (vis["direct_k"] - ir["direct_k"])}, abs=.01)
    # The zero-count exception does not admit negative raw counts or weak modulation.
    malus["points"][2]["vis_3"]["settled_mean"] = -1
    pilot._qualify_spectrum(sweep, 0, 0)
    assert not sweep["checks"]["crossed_signal"] and not sweep["qualified"]
    malus["points"][2]["vis_3"]["settled_mean"] = vis["crossed"]
    malus["points"][2]["vis_3"]["dark_corrected"] = -6
    pilot._qualify_spectrum(sweep, 6, 0)
    assert not sweep["checks"]["crossed_signal"] and not sweep["qualified"]
    malus["points"][2]["vis_3"]["dark_corrected"] = vis["crossed"]
    malus["constrained_encoder_fit"]["vis_3"]["k_hat"] = .10
    pilot._qualify_spectrum(sweep, 0, 0)
    assert not sweep["checks"]["modulation"] and not sweep["qualified"]


RUN2_PROFILE = "run2_lt_aeon_dlpv"
COLOR_RECIPES = ("G255", "B255", "C255")
LIGHT_BLOCKS = ["L0", "L1", "L2", "L3", "L4"]


def _raw_batch(root, label):
    item = next(e for e in events(root) if e["event"] == "received" and e["label"] == label)
    rows = pd.read_csv(root / item["raw"])
    assert len(rows) == item["rows"]
    return rows


@pytest.mark.parametrize("m", [0, 2, 5, 10, -1, True, 4., "6"])
def test_invalid_measurement_unit_precedes_reservation(tmp_path, m):
    adapter = pilot.MockChamberAdapter()
    with pytest.raises(ValueError, match="frames_per_observation"):
        pilot.run_pilot(tmp_path, frames_per_observation=m, adapter=adapter)
    assert adapter.counter == 0 and not list(tmp_path.iterdir())


def test_cli_measurement_unit_and_full_grid(tmp_path):
    assert cli.parse_args([]).frames_per_observation == 1
    assert cli.parse_args(["--frames-per-observation", "9"]).frames_per_observation == 9
    with pytest.raises(SystemExit):
        cli.parse_args(["--frames-per-observation", "3"])
    assert cli.main(["--out-dir", str(tmp_path), "--blocks", "L0,L1", "--full-detector-grid",
                     "--frames-per-observation", "4"]) == 0
    result = read(tmp_path)
    assert result["frames_per_observation"] == 4 and result["status"] == "complete"
    assert len(result["L1"]["sensitivity_ratios"]) == 8
    assert len(_raw_batch(tmp_path, "sensitivity_grid")) == 34 * 6
    with pytest.raises(ValueError, match="observation unit"):
        pilot.run_pilot(tmp_path, blocks=["L2"], frames_per_observation=6)


@pytest.mark.parametrize("option,value", [
    ("--discard-frames", "-1"), ("--settling-wait-ms", "-20"), ("--probe-angle-deg", "nan"),
    ("--probe-angle-deg", "0"), ("--paired-k-values", "1,1"), ("--paired-k-values", "1,,12"),
    ("--paired-k-values", "1,13")])
def test_operating_cli_fails_before_acquisition(option, value):
    with pytest.raises(SystemExit):
        cli.parse_args([option, value])


def test_operating_contract_charges_settling_and_freezes_unit(tmp_path):
    args = ["--out-dir", str(tmp_path), "--blocks", "L0,L1", "--mock-hardware-profile", RUN2_PROFILE,
            "--recipes", *COLOR_RECIPES, "--discard-frames", "1", "--settling-wait-ms", "10",
            "--probe-angle-deg", "35", "--paired-k-values", "1,10,12"]
    assert cli.main(args) == 0
    result = read(tmp_path)
    contract = result["operating_contract"]
    assert contract["discard_frames_per_change"] == contract["frames_per_observation"] == 1
    assert contract["dc_screen_discard_frames"] == 2 and contract["settling_wait_ms"] == 10
    assert contract["probe_angle_deg"] == 35 and contract["paired_k_values"] == [1, 10, 12]
    event = next(e for e in events(tmp_path) if e.get("label") == "signed_fault_verification")
    raw = _raw_batch(tmp_path, event["label"])
    assert len(raw) == 24 * 5 and event["discarded_rows"] == list(range(0, len(raw), 5))
    assert sum(i.startswith("WAIT,10") for i in event["instructions"]) == 24
    grid = result["L1"]
    assert grid["signed_fault_verification"]["passed"]
    residuals = []
    for level in COLOR_RECIPES:
        check = grid["signed_fault_verification"][level]
        assert check["alpha_source"] == "same_cycle"
        selected = raw[raw[list(pilot.RGB)].eq(list(pilot.DC_RECIPES[level])).all(axis=1)]
        for index, approach in enumerate(check["approaches"]):
            sample = selected.iloc[index*20+1:(index+1)*20:5]
            a, b = sample.vis_3.iloc[1:3]
            alpha = (b-grid["dark_offsets"]["0/3"]) / (a-grid["dark_offsets"]["1/3"])
            assert approach["alpha_measured"] == pytest.approx(alpha)
            for sign in ("plus", "minus"):
                signed = approach["signed"][sign]
                assert signed["r_signed"] == pytest.approx(approach["f_"+sign] - alpha)
                assert signed["se"] > 0 and signed["sigma_op"] > 0
                assert signed["standardized_magnitude"] == pytest.approx(abs(signed["r_signed"]) / signed["sigma_op"])
                residuals.append(signed)
    ambiguity = grid["ambiguity_qualification"]
    maximum = max(abs(item["r_signed"]) for item in residuals)
    standardized = max(item["standardized_magnitude"] for item in residuals)
    assert ambiguity["max_abs_same_cycle_residual"] == maximum
    assert ambiguity["max_standardized_residual"] == standardized
    assert ambiguity["passive_ambiguity_flag"] == ("clean" if maximum <= .02 and standardized < .5 else "warning")
    with pytest.raises(ValueError, match="observation unit"):
        pilot.run_pilot(tmp_path, blocks=["L2"], probe_angle_deg=35., paired_k_values=(1, 10, 12))


def test_queue_first_power_on_deficit_stops_signed_verification(tmp_path):
    # Each queued batch opens a fresh chamber. The default turn-on deficit
    # affects the first slip even though the later aligned reading is settled.
    result = pilot.run_pilot(tmp_path, queue=True)
    assert result["blocks"]["L1"]["attempts"][0]["reason"] == "L1 signed fault verification failed"
    assert result["L1"]["ambiguity_qualification"]["max_abs_same_cycle_residual"] > .10
    assert "L2" in result["skipped"]


@pytest.mark.parametrize("angle,discard,m", [(45, 0, 1), (35, 0, 1), (45, 1, 4)])
def test_l1_first_signed_observation_stops_on_gross_residual(tmp_path, monkeypatch, angle, discard, m):
    light = pilot._MockSession._light

    def perturb(self, frame):
        light(self, frame)
        if self.owner.current_label == "signed_fault_verification":
            frame.loc[discard, "vis_3"] += 65 * m

    monkeypatch.setattr(pilot._MockSession, "_light", perturb)
    result = pilot.run_pilot(tmp_path, blocks=["L0", "L1"], recipes=COLOR_RECIPES,
                             adapter=pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0),
                             probe_angle_deg=angle, discard_frames=discard, frames_per_observation=m)
    grid = result["L1"]
    check = grid["signed_fault_verification"]
    residual = check["G255"]["approaches"][0]["signed"]["plus"]["r_signed"]
    assert residual == pytest.approx(.269388, abs=1e-6)
    assert grid["ambiguity_qualification"]["max_abs_same_cycle_residual"] == residual
    assert not check["passed"] and "b_mode" not in grid
    attempt = result["blocks"]["L1"]["attempts"][0]
    assert attempt["status"] == "partial" and attempt["reason"] == "L1 signed fault verification failed"


def test_l1_discard_and_settled_tail_are_excluded_from_signed_statistics(tmp_path, monkeypatch):
    light = pilot._MockSession._light

    def perturb(self, frame):
        light(self, frame)
        if self.owner.current_label == "signed_fault_verification":
            # Row 1 alone is operational when discard=1 and m=1.
            frame.loc[[0, 2], "vis_3"] += 300

    def grid(name):
        adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0)
        return pilot.run_pilot(tmp_path / name, blocks=["L0", "L1"], adapter=adapter,
                               recipes=COLOR_RECIPES, discard_frames=1)["L1"]

    baseline = grid("baseline")
    monkeypatch.setattr(pilot._MockSession, "_light", perturb)
    altered = grid("perturbed")
    assert altered["signed_fault_verification"]["passed"]
    assert altered["signed_fault_verification"] == baseline["signed_fault_verification"]
    assert altered["ambiguity_qualification"] == baseline["ambiguity_qualification"]
    assert altered["signed_settling"][0]["settled_mean"] > baseline["signed_settling"][0]["settled_mean"]


def test_phase_sign_and_realized_motor_grid(tmp_path):
    adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0)
    result = pilot.run_pilot(tmp_path, blocks=["L0", "L1"], adapter=adapter)
    grid = result["L1"]
    assert grid["theta_0_vis_deg"] == pytest.approx(1.955, abs=.02)
    assert grid["theta_0_ir_deg"] == pytest.approx(1.351, abs=.02)
    assert grid["vis_ir_phase_diff_deg"] == pytest.approx(.604, abs=.03)
    center, slip = grid["pol_1_center_deg"], grid["imposed_deg"]
    assert center == pytest.approx(-1.9125)  # round(-1.955 / .1125) steps
    assert center == pytest.approx(-grid["theta_0_vis_deg"], abs=.1125 / 2)
    assert slip / .1125 == pytest.approx(round(slip / .1125))
    bound = grid["command_bound_deg"]
    assert 35 <= bound <= 90 - max(grid["d_match_deg"], slip) - abs(center)
    assert -180 < center - slip - bound < center + slip + bound < 180
    # Compare the original uncentered pass with fresh, centered, signed readings.
    pos, neg = (statistics.mean(curve[a] for curve in grid["angle_response"].values())
                for a in (45, -45))
    assert abs(pos - neg) / statistics.mean([pos, neg]) == pytest.approx(.13, abs=.01)
    assert grid["signed_fault_verification"]["passed"]
    for level in grid["levels"]:
        check = grid["signed_fault_verification"][level]
        assert abs(check["asymmetry_plus_minus"]) < .01
        assert check["max_abs_signed_residual"] < .01


@pytest.mark.parametrize("stuck_from_sweep,reason", [
    (True, "L1 Malus modulation or polarizer motion failed"),
    (False, "L1 signed fault verification failed"),
])
def test_stuck_polarizer_blocks_l1_and_downstream(tmp_path, monkeypatch, stuck_from_sweep, reason):
    light = pilot._MockSession._light

    def freeze(self, frame):
        if not stuck_from_sweep and self.owner.current_label != "signed_fault_verification":
            return light(self, frame)
        commands = frame.pol_1.copy()
        frame["pol_1"] = frame["dir1"] = 0.
        light(self, frame)
        frame["pol_1"] = commands

    monkeypatch.setattr(pilot._MockSession, "_light", freeze)
    adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0)
    result = pilot.run_pilot(tmp_path, blocks=LIGHT_BLOCKS, adapter=adapter)
    grid = result["L1"]
    assert result["blocks"]["L1"]["status"] == "partial"
    assert result["blocks"]["L1"]["attempts"][0]["reason"] == reason
    assert "b_mode" not in grid and not pilot._ready(result, "L1")
    assert set(result["skipped"]) == {"L2", "L3", "L4"} and adapter.counter == 2
    raw = _raw_batch(tmp_path, "malus_-1" if stuck_from_sweep else "signed_fault_verification")
    assert raw.pol_1.nunique() >= 3 and raw.angle_1_digital.eq(0).all()
    if stuck_from_sweep:
        assert grid["phase_by_level"][128]["encoder_fit"]["vis_3"]["rank"] == 1
        assert "signed_fault_verification" not in grid
    else:
        checks = grid["signed_fault_verification"]
        assert checks["passed"] is False
        assert checks[160]["f_plus"] == checks[160]["f_minus"] == 1.
        assert checks[160]["max_abs_signed_residual"] > .49
        # A stale detector mode alone cannot authorize a resumed acquisition.
        assert not pilot._ready(dict(result, L1=dict(grid, b_mode=[0, 3])), "L1")


def test_centered_fallback_survives_six_degree_phase_and_resume(tmp_path):
    adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0)
    adapter.theta_0_deg, adapter.ir_theta_0_deg = 6., 5.396
    grid = pilot.run_pilot(tmp_path, blocks=["L0", "L1"], adapter=adapter)["L1"]
    assert grid["nominal_signal"][192] == 621
    assert grid["centered_nominal_signal"][192] == 628
    for level, centered in grid["centered_nominal_signal"].items():
        approaches = grid["signed_fault_verification"][level]["approaches"]
        assert centered == statistics.mean(a["aligned"] for a in approaches)
    resumed = pilot.run_pilot(tmp_path, blocks=["L2"], adapter=adapter)
    ref = resumed["L2"]
    assert max(abs(a["reference_error"]) for a in ref["audits"]) < .002
    assert ref["fallback_validated"] and ref["qualified_reference"] == "vis_3_symmetric_fallback"
    # The noiseless fallback residuals vanish. Check the divisor independently
    # on a nonzero held-out IR residual from the first four-mode cycle.
    cycle = _raw_batch(Path(resumed["output_dir"]), "reference_held_out").iloc[:16]
    nominal = cycle[cycle.diode_vis_3 == 1]
    first = ref["held_out"][0]
    prediction, _ = pilot._first_ir_reference(nominal, ref["f_cal"][str(first["level"])])
    target = nominal.vis_3.to_numpy().reshape(2, 4)[:, 2:].mean()
    assert prediction != target
    assert first["first_row_errors"][0] == pytest.approx((prediction - target) / 628)


def test_named_recipes_and_bidirectional_single_slip(tmp_path):
    for key in ("G255", "B255", "C255", "B224", "B254"):
        assert pilot._recipe_rgb(key) == pilot.DC_RECIPES[key]
    assert pilot._recipe_rgb(128, "blue") == (0, 0, 128)
    assert pilot._recipe_rgb("white:160") == pilot._recipe_rgb(160, "white") == (160, 160, 160)
    assert pilot._recipe_rgb("red:192") == (192, 0, 0)
    for bad in (255.0, "white:256", "255", "B0", -1, True):
        with pytest.raises(ValueError):
            pilot._recipe_rgb(bad)
    adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0)
    result = pilot.run_pilot(tmp_path, blocks=["L0", "L1"], recipes=COLOR_RECIPES, adapter=adapter)
    grid = result["L1"]
    assert result["status"] == "complete"
    assert tuple(grid["nominal_signal"]) == tuple(grid["phase_by_level"]) == COLOR_RECIPES
    assert grid["nominal_signal"]["G255"] < grid["nominal_signal"]["B255"]
    assert grid["nominal_ir"]["G255"] > grid["nominal_ir"]["B255"]
    assert grid["gain_spread_within_002"] and grid["gain_spread_within_005"]
    assert grid["gain_spread"] == pytest.approx(np.ptp(grid["sensitivity_ratios"]["0/3"]))
    raw = _raw_batch(tmp_path, "signed_fault_verification")
    d, center = grid["imposed_deg"], grid["pol_1_center_deg"]
    assert set(raw.pol_1.round(6)) == {round(center + s*d, 6) for s in (-1, 0, 1)}
    for recipe in COLOR_RECIPES:
        check = grid["signed_fault_verification"][recipe]
        assert check["imposed_deg"] == d
        assert [a["direction"] for a in check["approaches"]] == [-1, 1]
        assert check["r_plus"] == pytest.approx(check["f_plus"] - grid["alpha_by_level"][recipe])
        assert check["r_minus"] == pytest.approx(check["f_minus"] - grid["alpha_by_level"][recipe])
        assert check["max_abs_signed_residual"] == max(abs(check["r_plus"]), abs(check["r_minus"]))
        assert check["asymmetry_plus_minus"] == pytest.approx(check["f_plus"] - check["f_minus"])
        selected = raw[raw[list(pilot.RGB)].eq(list(pilot.DC_RECIPES[recipe])).all(axis=1)]
        assert len(selected) == 2 * 4 * 4
        assert (selected.diode_vis_3 == 0).sum() == 8
        assert all(a["alpha_measured"] == pytest.approx(.5, abs=.005) for a in check["approaches"])
    # Check actual wire order for every transition, including across requests.
    previous = {key: 0 for key in pilot.RGB}
    for item in events(tmp_path):
        if item["event"] != "dispatch" or item["block"] != "L1":
            continue
        raised = False
        for wire in item["instructions"]:
            op, name, *args = wire.split(",")
            if op == "MSR":
                raised = False
            elif name in previous:
                value = int(float(args[0]))
                assert not (raised and value < previous[name])
                raised |= value > previous[name]
                previous[name] = value
    resumed = pilot.run_pilot(tmp_path, blocks=["L2"], adapter=adapter)
    assert set(resumed["L2"]["f_cal"]) == set(COLOR_RECIPES)
    assert resumed["L2"]["qualified_reference"] == "vis_3_symmetric_fallback"


def test_missing_signed_verification_never_releases_l1(tmp_path):
    result = pilot.run_pilot(tmp_path, blocks=["L0", "L1", "L2", "L4"],
                             adapter=pilot.MockChamberAdapter(incomplete_reply_on="signed_fault_verification"))
    assert result["blocks"]["L1"]["status"] == "partial"
    assert "b_mode" not in result["L1"] and set(result["skipped"]) == {"L2", "L4"}
    assert len(_raw_batch(tmp_path, "signed_fault_verification")) == 95


@pytest.mark.parametrize("angle,fault", [(90, 0), (0, 0), (35, 0), (45, 0), (90, 65535), (35, 65535)])
def test_l2_raw_floor_and_saturation(tmp_path, monkeypatch, angle, fault):
    light = pilot._MockSession._light

    def inject(self, frame):
        light(self, frame)
        label = self.owner.current_label
        if label in ("reference_train", "reference_held_out"):
            crossed = frame.pol_1.abs() >= 85
            # A crossed VIS floor is consistent across train and validation.
            frame.loc[crossed, "vis_3"] = 0
            if label == "reference_held_out":
                idx = frame.index[frame.pol_1.abs().eq(angle)][1]
                frame.loc[idx, "vis_3"] = fault

    monkeypatch.setattr(pilot._MockSession, "_light", inject)
    result = pilot.run_pilot(tmp_path, blocks=["L0", "L1", "L2"])
    ref = result["L2"]
    assert ref["epsilon_L"] == ref["prediction_bound"] == .04
    assert ref["bias_threshold"] == .01
    assert ref["operational_low_clipped"] is (angle < 85 and fault == 0)
    assert ref["high_clipped"] is (fault == 65535)
    assert not ref["unsupported_reference_extrapolation"]
    censored = ref["near_extinction_floor_rows"]
    assert censored["count"] == 36 + 48 - int(angle == 90 and fault == 65535)
    assert censored["max_error_bound"] <= ref["max_prediction_error"]
    if angle == 90 and fault == 0:
        assert not ref["clipped"] and ref["qualified_reference"] == "ir_3_fixed"
        raw = _raw_batch(tmp_path, "reference_held_out")
        assert raw.loc[raw.pol_1 == 90, "vis_3"].tolist() == [0] * 48
    else:
        assert ref["qualified_reference"] is None and result["blocks"]["L2"]["status"] == "partial"


@pytest.mark.parametrize("channel", ["ir_1", "vis_1", "ir_2", "vis_2"])
def test_l2_illuminated_upstream_floor_rejects_fixed_ir(tmp_path, monkeypatch, channel):
    light = pilot._MockSession._light

    def inject(self, frame):
        light(self, frame)
        if self.owner.current_label == "reference_held_out":
            aligned = frame.pol_1.eq(0) & frame[list(pilot.RGB)].gt(0).any(axis=1)
            frame.loc[frame.index[aligned][0], channel] = 0

    monkeypatch.setattr(pilot._MockSession, "_light", inject)
    ref = pilot.run_pilot(tmp_path, blocks=["L0", "L1", "L2"])["L2"]
    dark = _raw_batch(tmp_path, "reference_train").iloc[2:12]
    assert set(ref["dark_floor"]) == set(pilot.OPTICAL_CHANNELS)
    assert ref["dark_floor"][channel] == dark[channel].max()
    assert ref["operational_low_clipped"] and ref["clipped"]
    assert ref["operational_vis_low_clipped"] is channel.startswith("vis_")
    assert ref["qualified_reference"] != "ir_3_fixed"


def test_floor_error_uses_farthest_endpoint_and_checks_ir_support():
    out = dict(f_cal={"x": dict(ir_support=(0, 100), ir_3=[0, 100], nominal_vis_3=[4, 104],
                                monotone=True)}, dark_floor=dict(vis_3=10, ir_3=1),
               near_extinction_floor_rows=dict(count=0, vis_3=0, ir_3=0, max_error_bound=0.),
               unsupported_reference_extrapolation=False)
    rows = pd.DataFrame(dict(vis_3=[3, 0], ir_3=[0, 2]))
    pilot._check_reference_rows(out, rows, -85, "x", 100)
    assert out["near_extinction_floor_rows"] == dict(count=2, vis_3=2, ir_3=1, max_error_bound=.06)
    pilot._check_reference_rows(out, pd.DataFrame(dict(vis_3=[0], ir_3=[101])), 90, "x", 100)
    assert out["unsupported_reference_extrapolation"]
    assert out["near_extinction_floor_rows"]["max_error_bound"] == 1.04


def _run2_timing_replay(root, m, *, cv=0., paired=None):
    """Price complete batches even when admission would stop a real pilot.

    Keep legacy timing noiseless. The C3 replay uses the contracted request
    latency and includes the washout actually selected on the supplied noise.
    This test uses only synthetic sessions and never edits the admission limits.
    """
    seed = 20261221 if paired else 20261218
    adapter = pilot.MockChamberAdapter(seed=seed, hardware_profile=RUN2_PROFILE, cv=cv,
                                       request_latency_s=1.5 if paired else 1.28)
    options = dict(probe_angle_deg=35., paired_k_values=paired) if paired else {}
    result = pilot.run_pilot(root / "opening", blocks=["L0"], seed=seed, adapter=adapter,
                             frames_per_observation=m, recipes=COLOR_RECIPES, **options)
    assert result["l0_ready"]
    custody = pilot.Custody(root / "schedule")
    runner = pilot.Pilot(adapter, pilot.CreditGuard(), custody, result, seed, False)
    times = {}
    for block in LIGHT_BLOCKS[1:]:
        assert pilot._ready(result, pilot.REQUIRES[block])
        start = adapter.clock()
        runner._start_block(block, "mock", "standard")
        # Separate mock time horizon for measuring overruns. No pilot
        # reservation, checkpoint promotion or change to CreditGuard.
        horizon = 400 if paired else 210
        adapter.cleanup_ts = start + horizon
        adapter.deadline_ts = adapter.cleanup_ts - runner.guard.cleanup_margin
        adapter.inspect("mock", "standard", False)
        with adapter.session("mock", "standard", horizon) as chamber:
            runner.chamber, runner.session_id = chamber, chamber.session_id
            pilot.ACTIONS[block](runner)
        times[block] = adapter.clock() - start
        print(f"m={m} {block} {times[block]:.6f} s / {pilot.CAPS[block]} s, "
              f"margin {pilot.CAPS[block] - times[block]:+.6f} s")
    assert runner.guard.committed == result["credits_spent"] == 0
    return result, times


def _check_first_observations(ref):
    assert len(ref["conditional_bias"]) == 3 * 9 * 2
    for cell in ref["conditional_bias"]:
        pair = [c for c in ref["held_out"] if all(c[k] == cell[k] for k in ("level", "angle", "mode"))]
        assert {c["approach"] for c in pair} == {-1, 1} and len(pair) == 2
        assert all(c["observation_errors"] == [c["first_obs_error"]] and c["settled_tail"] for c in pair)
        bias = statistics.mean(c["first_obs_error"] for c in pair)
        assert cell["first_obs_bias"] == cell["bias"] == bias
        assert cell["max_first_obs_error"] == max(abs(c["first_obs_error"]) for c in pair)
        assert cell["switch_transient"] == pytest.approx(bias - statistics.mean(c["settled_bias"] for c in pair))
    assert ref["max_first_obs_conditional_bias"] == max(abs(c["first_obs_bias"]) for c in ref["conditional_bias"])
    assert ref["max_switch_transient"] == max(abs(c["switch_transient"]) for c in ref["conditional_bias"])
    assert ref["max_first_obs_error"] == max(abs(c["first_obs_error"]) for c in ref["held_out"])


def _check_branch_calibration(result):
    grid, ref = result["L1"], result["L2"]
    _check_first_observations(ref)
    assert ref["max_switch_transient"] < .01
    assert ref["max_first_obs_conditional_bias"] == ref["max_conditional_bias"]
    assert ref["max_first_obs_error"] < .04
    assert not ref["fallback_validated"] and ref["audits"] == []
    assert ref["fallback_skipped_reason"] == "branch_ir_qualified_time_budget"
    assert ref["fallback_estimate_s"] + 6 > ref["fallback_remaining_s"]
    assert ref["qualified_reference"] == "ir_3_branch_aware"
    assert set(ref["f_cal"]) == set(ref["f_cal_by_branch"]) == set(COLOR_RECIPES)
    assert not ref["clipped"] and not ref["unsupported_reference_extrapolation"]
    assert ref["max_conditional_bias"] < ref["bias_threshold"] == .01
    assert ref["max_prediction_error"] < ref["prediction_bound"] == .04
    assert ref["max_conditional_bias"] == max(abs(c["bias"]) for c in ref["conditional_bias"])
    assert ref["max_prediction_error"] == max(ref["near_extinction_floor_rows"]["max_error_bound"],
                                              max(c["max_error"] for c in ref["held_out"]))
    d = grid["imposed_deg"]
    for level in COLOR_RECIPES:
        curves = ref["f_cal_by_branch"][level]
        assert set(curves) == {"neg", "pos"}
        for knots in curves.values():
            assert knots["monotone"] and not knots["extrapolate"]
            assert np.all(np.diff(knots["ir_3"]) > 0) and np.all(np.diff(knots["nominal_vis_3"]) >= 0)
            lo, hi = knots["ir_support"]
            for value in (lo - .001, hi + .001):
                assert pilot._first_ir_reference(pd.DataFrame({"ir_3": [value]}), knots) == (None, False)
        cells = [c for c in ref["held_out"] if c["level"] == level]
        probe_held = pilot._motor_angle(result["operating_contract"]["probe_angle_deg"])
        assert {(c["angle"], c["approach"], c["mode"]) for c in cells} == {
            (angle, approach, mode) for angle in {0, -probe_held, probe_held, -45, 45, -d, d, -90, 90}
            for approach in (-1, 1) for mode in "AB"}
        assert {c["branch"] for c in cells} == {"pos", "neg"} and all(c["supported"] for c in cells)
        # Hold the IR sample and public command fixed. Only the relative
        # digital readout can distinguish the two private response curves.
        ir = statistics.mean(curves["pos"]["ir_support"])
        phase = ref["theta_0_ir_deg_by_level"][level]
        responses = []
        for delta, name in ((0., "pos"), (-.01, "neg")):
            rows = pd.DataFrame(dict(ir_3=[ir], angle_1_digital=[0.], angle_2_digital=[phase+delta],
                                     pol_1=[45.], pol_2=[0.]))
            value = pilot._reference(rows, ref, level)
            responses.append(value)
            assert value == pytest.approx(pilot._first_ir_reference(rows, curves[name])[0])
        assert responses[0] != responses[1]
        with pytest.raises(pilot.CalibrationStop, match="digital encoder"):
            pilot._reference(rows.drop(columns="angle_2_digital"), ref, level)
        with pytest.raises(pilot.CalibrationStop, match="branch-aware"):
            pilot._reference(rows, dict(ref, f_cal_by_branch={}), level)


@pytest.mark.parametrize("m", [1, 4])
def test_c3_complete_low_noise_run2_replay(tmp_path, m):
    result, times = _run2_timing_replay(tmp_path, m, cv=.003, paired=(1, 12))
    _check_branch_calibration(result)
    assert result["session_boot_s"] == pytest.approx(26.6)
    assert result["L0"]["motion_s_per_deg"] == pytest.approx(.009854)
    assert result["L0"]["cadence_s"] == pytest.approx(.11917)
    schedule = tmp_path / "schedule"
    for block, elapsed in times.items():
        wall = sum(e["elapsed_s"] for e in events(schedule)
                   if e["event"] == "received" and e["block"] == block)
        assert elapsed == pytest.approx(2.56 + 26.6 + wall + .1)
    assert {b for b, t in times.items() if t + 6 > pilot.CAPS[b]} == (set() if m == 1 else {"L2", "L3", "L4"})
    assert {b for b, t in times.items() if t > pilot.CAPS[b]} == (set() if m == 1 else {"L2", "L4"})
    diagnostic, timing = result["L3"], result["L4"]
    phi35 = pilot._motor_angle(35)
    assert diagnostic["probe_angle_deg"] == pytest.approx(phi35) and diagnostic["cheapest_primitive"] == "one_sided"
    metric = diagnostic["metrics"]["one_sided"]
    assert metric["accuracy"] == 1 and metric["min_gap"] > .25
    assert set(metric["predictions"]) == {"A+", "A-", "B", "sham"}
    raw = _raw_batch(schedule, "diagnostics_0")
    assert list(raw.pol_2.iloc[6*m:9*m+4]) == pytest.approx([0] + [phi35]*m + [0, 0] + [phi35]*m + [-phi35]*m + [0])
    assert diagnostic["diagnostic_seconds"]["one_sided"] == pytest.approx(2*phi35*.009854 + .01 + (m+1)*.11917)
    assert timing["paired_k_values"] == [1, 12]
    for k in timing["paired_k_values"]:
        arm = timing["paired_trial"][k]
        assert list(map(len, arm["public_batches"])) == [k] * (12 // k)
        assert len(arm["private_reference"]) == 12
    assert timing["request_overhead_s"] == pytest.approx(1.5)
    assert all(s["request_overhead_s"] == pytest.approx(1.5) for s in timing["submissions"])
    assert timing["evaluator_timing"]["simultaneous_ir"] and timing["evaluator_timing"]["device_s"] == 0
    for direction in (-1, 1):
        probe = _raw_batch(schedule, f"reset_1_probe_{direction}")
        assert list(probe.pol_2[probe.pol_2 != 0]) == [a*direction for a in (35, -35, 35, -35) for _ in range(m)]
    ref = result["L2"]
    print(f"C3 m={m} L2 bias={ref['max_conditional_bias']:.9f}, error={ref['max_prediction_error']:.9f}, "
          f"L3 +35 gap={metric['min_gap']:.9f}, accuracy={metric['accuracy']}, washout={timing['washout_s']}s")


@pytest.mark.parametrize("m,cv", [(1, 0.), (1, .003), (4, .012)])
def test_guarded_c3_calibration_and_exports(tmp_path, m, cv):
    seed = 20261221 if cv == .003 else 20261218
    adapter = pilot.MockChamberAdapter(seed=seed, hardware_profile=RUN2_PROFILE, cv=cv, request_latency_s=1.5)
    pilot.run_pilot(tmp_path, seed=seed, adapter=adapter, blocks=LIGHT_BLOCKS, recipes=COLOR_RECIPES,
                    probe_angle_deg=35., paired_k_values=(1, 12), frames_per_observation=m)
    result = read(tmp_path)
    assert result["mock"]["theta_0_deg"] - result["mock"]["ir_theta_0_deg"] == pytest.approx(.604)
    assert result["operating_contract"]["frames_per_observation"] == m
    assert result["L4"]["request_overhead_s"] == pytest.approx(1.5)
    if cv == 0:
        ref = result["L2"]
        assert ref["max_conditional_bias"] < .002
        for mode in "AB":
            assert abs(ref["signed_angle_residuals"]["45"][mode]["bias_plus_minus"]) < .003
    if m == 1:
        _check_branch_calibration(result)
        assert result["status"] == "complete"
        assert result["L3"]["diagnostic_seconds"] and result["L4"]["paired_k_values"] == [1, 12]
    else:
        # The independent m=4 settling tail cannot fit the real L2 cap.
        attempt = result["blocks"]["L2"]["attempts"][0]
        assert attempt["status"] == "partial" and "reference_held_out_1 plus cleanup" in attempt["reason"]
        assert not result["L2"]["qualified_reference"] and "L3" in result["skipped"]
        assert "paired_wall_s" not in result["L4"]
    assert all(e["estimate_s"] + 6 <= e["remaining_s"] for e in events(tmp_path) if e["event"] == "dispatch")


@pytest.mark.parametrize("seed", [20261245, 20261228])
def test_c3_run2_first_observation_gates_reject_noisy_cells(tmp_path, seed):
    adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, seed=seed, cv=.012, request_latency_s=1.5)
    result = pilot.run_pilot(tmp_path, blocks=LIGHT_BLOCKS[:4], recipes=COLOR_RECIPES, seed=seed,
                             probe_angle_deg=35, paired_k_values=(1, 12), adapter=adapter)
    ref = result["L2"]
    _check_first_observations(ref)
    probe_held = pilot._motor_angle(35)
    if seed == 20261245:
        cell = next(
            c for c in ref["conditional_bias"]
            if (c["level"], c["angle"], c["mode"]) == ("C255", probe_held, "A")
        )
        assert ref["max_first_obs_conditional_bias"] < .01 and ref["max_first_obs_error"] < .04
        assert cell["switch_transient"] == pytest.approx(.01190573, abs=1e-8)
        assert ref["max_switch_transient"] > .01
    else:
        cell = next(
            c for c in ref["conditional_bias"]
            if (c["level"], c["angle"], c["mode"]) == ("C255", -probe_held, "B")
        )
        assert cell["first_obs_bias"] == pytest.approx(.01168303, abs=1e-8)
        assert ref["max_first_obs_conditional_bias"] > .01
    assert ref["qualified_reference"] is None and ref["fallback_skipped_reason"] == "insufficient_time_budget"
    assert result["blocks"]["L2"]["status"] == "partial" and "L3" in result["skipped"]
    assert not any(e.get("label") == "randomized_switch_and_sham" for e in events(tmp_path))


@pytest.mark.parametrize("discard,perturbations", [(0, [40, 40]), (1, [40, 40]), (0, [80, -80])])
def test_c3_first_observation_cannot_be_diluted_by_settled_rows(tmp_path, monkeypatch, discard, perturbations):
    light = pilot._MockSession._light

    def perturb(self, frame):
        light(self, frame)
        if self.owner.current_label in ("reference_held_out_-1", "reference_held_out_1"):
            selected = (frame[list(pilot.RGB)].eq(list(pilot.DC_RECIPES["C255"])).all(axis=1)
                        & frame.pol_1.between(32, 34) & frame.diode_vis_3.eq(0) & frame.intervention.eq(1))
            assert selected.sum() == 1
            idx = 0 if self.owner.current_label.endswith("-1") else 1
            frame.loc[frame.index[selected] + discard, "ir_3"] += perturbations[idx]

    monkeypatch.setattr(pilot._MockSession, "_light", perturb)
    adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0, request_latency_s=1.5,
                                       startup_s=5 if discard else 26.6)
    result = pilot.run_pilot(tmp_path, blocks=LIGHT_BLOCKS[:3], recipes=COLOR_RECIPES, discard_frames=discard,
                             probe_angle_deg=35, paired_k_values=(1, 12), adapter=adapter)
    ref = result["L2"]
    _check_first_observations(ref)
    probe_held = pilot._motor_angle(35)
    cell = next(c for c in ref["conditional_bias"] if (c["level"], c["angle"], c["mode"]) == ("C255", probe_held, "B"))
    assert abs(cell["settled_bias"]) < .001
    if perturbations == [40, 40]:
        assert cell["first_obs_bias"] == pytest.approx(.025224, abs=2e-5)
        assert ref["max_first_obs_conditional_bias"] == cell["first_obs_bias"] > .01
        assert ref["max_first_obs_error"] < .04
    else:
        assert max(ref["max_first_obs_conditional_bias"], ref["max_switch_transient"]) < .01
        assert ref["max_first_obs_error"] == cell["max_first_obs_error"] > .04
    assert ref["qualified_reference"] is None and result["blocks"]["L2"]["status"] == "partial"


@pytest.mark.parametrize("channel,value,flag", [
    ("ir_3", 30000, "unsupported_reference_extrapolation"),
    ("vis_2", 0, "operational_low_clipped"), ("ir_1", 65535, "high_clipped")])
def test_c3_rejects_broken_reference_and_unsafe_operating_rows(tmp_path, monkeypatch, channel, value, flag):
    light = pilot._MockSession._light

    def corrupt(self, frame):
        light(self, frame)
        if self.owner.current_label in ("reference_held_out_-1", "reference_held_out_1"):
            frame.loc[frame.pol_1.abs() < 5, channel] = value

    monkeypatch.setattr(pilot._MockSession, "_light", corrupt)
    adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0)
    result = pilot.run_pilot(tmp_path, blocks=LIGHT_BLOCKS[:4], recipes=COLOR_RECIPES,
                             probe_angle_deg=35, paired_k_values=(1, 12), adapter=adapter)
    ref = result["L2"]
    assert ref[flag] and ref["qualified_reference"] is None and not ref["fallback_validated"]
    assert result["blocks"]["L2"]["status"] == "partial" and "L3" in result["skipped"]


@pytest.mark.parametrize("block,label,channel,value", [
    ("L2", "reference_train", "vis_2", 0),
    ("L2", "reference_train", "ir_3", 30000),
    ("L2", "reference_held_out_-1", "vis_2", 0),
    ("L2", "reference_held_out_-1", "ir_3", 30000),
    ("L2", "reference_held_out_-1", "vis_2", 65535),
    ("L3", "diagnostics_0", "vis_2", 65535),
    ("L3", "diagnostics_0", "vis_2", 0),
    ("L4", "paired_K12_0", "ir_1", 65535),
    ("L4", "routine_0", "ir_3", 30000),
    ("L4", "reset_1_hot", "ir_2", 0),
])
def test_c3_raw_operational_safety_stops_before_next_request(tmp_path, monkeypatch, block, label, channel, value):
    light = pilot._MockSession._light
    injected = []

    def corrupt(self, frame):
        light(self, frame)
        if self.owner.current_label == label:
            row = 0
            if block == "L2":
                row = frame.index[frame.pol_1.abs().lt(5) & frame[list(pilot.RGB)].ne(0).any(axis=1)][0]
            frame.loc[row, channel] = value
            injected.append(row)

    monkeypatch.setattr(pilot._MockSession, "_light", corrupt)
    discard = int(block == "L2")
    adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0, request_latency_s=1.5,
                                       startup_s=5 if discard else 26.6)
    result = pilot.run_pilot(tmp_path, blocks=LIGHT_BLOCKS[:LIGHT_BLOCKS.index(block)+1],
                             recipes=COLOR_RECIPES, discard_frames=discard, probe_angle_deg=35,
                             paired_k_values=(1, 12), adapter=adapter)
    attempt = result["blocks"][block]["attempts"][0]
    reason = {65535: "Headroom reached", 0: "Operational floor reached", 30000: "Unsupported IR reference"}[value]
    assert attempt["status"] == "partial" and attempt["reason"] == f"{reason} in {label}"
    requests = [e for e in events(tmp_path) if e["event"] == "dispatch"]
    assert requests[-1]["label"] == label and len(injected) == 1
    assert _raw_batch(tmp_path, label).loc[injected[0], channel] == value
    if discard:
        assert injected[0] in requests[-1]["discarded_rows"]
        assert result["L2"]["qualified_reference"] is None and not result["L2"]["fallback_validated"]
    else:
        assert injected == [0]
        assert "paired_wall_s" not in result.get("L4", {})


def test_c3_signed_vis_audit_distinguishes_noise_from_contamination(tmp_path, monkeypatch):
    adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=.012, request_latency_s=1.5)
    result = pilot.run_pilot(tmp_path / "opening", blocks=LIGHT_BLOCKS[:3], recipes=COLOR_RECIPES,
                             probe_angle_deg=35, paired_k_values=(1, 12), adapter=adapter)
    grid, ref = result["L1"], result["L2"]
    runner = pilot.Pilot(adapter, pilot.CreditGuard(), pilot.Custody(tmp_path / "challenge"),
                         result, 20261218, False)
    nominal = grid["centered_nominal_signal"]

    def challenge():
        # Replay the exact audit sample. Schedule admission is tested separately
        # on the ordinary capped block with inspection and boot included.
        runner._start_block("L2", "mock", "standard")
        adapter.cleanup_ts = adapter.clock() + 130
        adapter.deadline_ts = adapter.cleanup_ts - 6
        with adapter.session("mock", "standard", 130) as chamber:
            runner.chamber = chamber
            return pilot._audit_challenge(runner, grid["b_mode"], nominal["C255"], ref, nominal)

    trials, clean = challenge()
    assert not clean and {t["angle"] for t in trials} == {-35, 0, 35}
    discrepancy = next(t for t in trials if t["level"] == "C255" and t["angle"] == 35 and "sham" in t["paths"])
    assert discrepancy["paired_mean_delta"] == pytest.approx(-.01215548, abs=1e-8)
    assert ref["max_abs_paired_mean_delta"] > .01
    assert ref["audit_upper95"]["sham"]["paired_mean_delta"] == pytest.approx(.00700740, abs=1e-8)
    assert max(abs(v) for t in trials for v in t["resumed_deltas"]) > .01
    assert all(t["paired_mean_delta"] == pytest.approx(statistics.mean(t["resumed_deltas"])) for t in trials)
    assert all(bounds["paired_mean_delta"] < .01 for bounds in ref["audit_upper95"].values())
    light = pilot._MockSession._light

    def contaminate(self, frame):
        light(self, frame)
        # Each real switch returns to reduced gain after the nominal read.
        gain = frame.diode_vis_3.to_numpy()
        for start in np.flatnonzero(np.diff(gain) < 0) + 1:
            frame.loc[start+2:start+6, "vis_3"] += 50

    monkeypatch.setattr(pilot._MockSession, "_light", contaminate)
    _, clean = challenge()
    assert not clean and ref["audit_upper95"]["real"]["paired_mean_delta"] >= .01


def test_c3_standalone_vis_fallback_fits_run2_clock(tmp_path):
    assert cli.parse_args(["--reference-mode", "vis_fallback"]).reference_mode == "vis_fallback"
    adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=.003, request_latency_s=1.5)
    result = pilot.run_pilot(tmp_path, blocks=LIGHT_BLOCKS[:3], recipes=COLOR_RECIPES,
                             probe_angle_deg=35, paired_k_values=(1, 12), reference_mode="vis_fallback",
                             adapter=adapter)
    ref = result["L2"]
    assert result["status"] == "complete" and ref["qualified_reference"] == "vis_3_symmetric_fallback"
    assert result["operating_contract"]["reference_strategy"] == ref["qualified_reference"]
    assert ref["fallback_validated"] and not ref["cycles"] and "f_cal" not in ref
    assert ref["max_abs_paired_mean_delta"] < .01
    assert all(v < .01 for bounds in ref["audit_upper95"].values() for v in bounds.values())
    assert {(a["level"], a["angle"], "real" in a["paths"]) for a in ref["audits"]} == {
        (level, angle, real) for level in COLOR_RECIPES for angle in (-35, 0, 35) for real in (True, False)}
    attempt, = result["blocks"]["L2"]["attempts"]
    assert attempt["session_boot_s"] == pytest.approx(26.6)
    requests = [e for e in events(tmp_path) if e["event"] == "received" and e["block"] == "L2"]
    assert [e["label"] for e in requests] == ["reference_dark", "randomized_switch_and_sham"]
    elapsed = attempt["elapsed_s"]
    assert elapsed == pytest.approx(2.56 + 26.6 + sum(e["elapsed_s"] for e in requests) + .1)
    assert elapsed + 6 <= attempt["reserved"] == pilot.CAPS["L2"] == 130
    print(f"Standalone signed VIS L2 {elapsed:.6f} s, remaining {130-elapsed:.6f} s")


def test_standalone_vis_cli_after_separate_l1_uses_all_signed_positions(tmp_path):
    args = ["--out-dir", str(tmp_path), "--mock-hardware-profile", RUN2_PROFILE, "--mock-cv", "0"]
    assert cli.main([*args, "--blocks", "L0,L1", "--recipes", *COLOR_RECIPES]) == 0
    assert cli.main([*args, "--blocks", "L2", "--reference-mode", "vis_fallback"]) == 0
    state = read(tmp_path, pilot.BUDGET_FILE)
    result = read(tmp_path, state["calibration"])
    assert result["L2"]["qualified_reference"] == "vis_3_symmetric_fallback"
    assert len(result["L2"]["audits"]) == 18 and "f_cal" not in result["L2"]
    resumed = pilot.run_pilot(tmp_path, blocks=["L3"],
                              adapter=pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0))
    assert resumed["reference_mode"] == "vis_fallback"
    assert resumed["operating_contract"] == result["operating_contract"]


def test_c3_standalone_vis_rejects_excess_pooled_uncertainty(tmp_path):
    adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=.012, request_latency_s=1.5)
    result = pilot.run_pilot(tmp_path, blocks=LIGHT_BLOCKS[:3], recipes=COLOR_RECIPES, probe_angle_deg=35,
                             paired_k_values=(1, 12), reference_mode="vis_fallback", adapter=adapter)
    ref = result["L2"]
    assert ref["max_abs_paired_mean_delta"] < .01
    assert ref["audit_upper95"]["real"]["reference_error"] > .01
    assert ref["qualified_reference"] is None and not ref["fallback_validated"]
    assert result["blocks"]["L2"]["attempts"][0]["reason"] == "Symmetric VIS fallback failed"


def test_c3_paired_ten_and_twelve_use_matched_workloads(tmp_path):
    result, _ = _run2_timing_replay(tmp_path, 1, cv=.003, paired=(1, 10, 12))
    timing = result["L4"]
    assert timing["paired_k_values"] == [1, 10, 12]
    for k, sizes in ((1, [1]*12), (10, [10, 2]), (12, [12])):
        arm = timing["paired_trial"][k]
        assert list(map(len, arm["public_batches"])) == sizes
        assert len(arm["private_reference"]) == 12
        assert _raw_batch(tmp_path / "schedule", f"paired_restore_{k}").pol_2.iloc[-1] == 0


@pytest.mark.parametrize("m", [1, 4, 6])
def test_run2_full_schedule_and_operational_means(tmp_path, m):
    result, times = _run2_timing_replay(tmp_path, m)
    root = tmp_path / "schedule"
    assert set(times) == {"L1", "L2", "L3", "L4"}
    assert times["L1"] <= 104
    exceeded = {block for block, elapsed in times.items() if elapsed > pilot.CAPS[block]}
    assert exceeded == {1: set(), 4: {"L3"}, 6: {"L2", "L3", "L4"}}[m]
    if m == 4:
        assert 0 < pilot.CAPS["L4"] - times["L4"] < 6
    assert result["L2"]["qualified_reference"] == "vis_3_symmetric_fallback"
    assert result["L4"]["washout_s"] == 1
    center = result["L1"]["pol_1_center_deg"]
    levels = result["L1"]["levels"]
    # Recompute observed elapsed time from independently recorded batches.
    for block, elapsed in times.items():
        requests = [e for e in events(root) if e["event"] == "received" and e["block"] == block]
        assert elapsed == pytest.approx(2.56 + 26.6 + sum(e["elapsed_s"] for e in requests) + .1)
    ref = result["L2"]
    for name, angle in (("35", 35), ("45", 45), ("d", result["L1"]["imposed_deg"])):
        for mode in "AB":
            summary = ref["signed_angle_residuals"][name][mode]
            for sign, signed in (("plus", angle), ("minus", -angle)):
                cells = [c for c in ref["held_out"] if c["mode"] == mode and c["angle"] == signed]
                assert summary[sign]["mean_bias"] == pytest.approx(statistics.mean(c["bias"] for c in cells))
                assert summary[sign]["max_error"] == max(c["max_error"] for c in cells)
            assert abs(summary["bias_plus_minus"]) > .005
    held = _raw_batch(root, "reference_held_out")
    assert len(held) == len(ref["cycles"]) * 4 * max(4, m)
    for i, cycle in enumerate(ref["cycles"]):
        row = held.iloc[i * 4 * max(4, m)]
        assert row.pol_1 == pytest.approx(center + cycle["angle"])
    # Marker rows bracket each macro without becoming public observations.
    diag = _raw_batch(root, "diagnostics_0")
    assert len(diag) == 4 * (9*m + 4 + 3*(2*m + 4))
    trial = result["L3"]["trials"][0]
    grid = result["L1"]
    normalized = (diag.vis_3 - grid["dark_offsets"]["1/3"]) / grid["T_p"]
    assert trial["aligned_history"] == pytest.approx(normalized.iloc[:4*m].to_numpy().reshape(4, m).mean(1))
    assert trial["ordinary"] == pytest.approx(normalized.iloc[4*m:5*m].mean())
    assert trial["one_sided"][0] == pytest.approx(normalized.iloc[6*m+1:7*m+1].mean())
    timing = result["L4"]
    routine = _raw_batch(root, "routine_0")
    assert len(routine) == 1 + 16*m
    assert np.allclose(routine.pol_1 - routine.pol_2, center)
    assert timing["routine_vis_3"][0] == pytest.approx(routine.vis_3.iloc[1:].to_numpy().reshape(16, m).mean(1))
    for k in (1, 4):
        arm = timing["paired_trial"][k]
        for i in range(0, 4, k):
            rows = _raw_batch(root, f"paired_K{k}_{i}")
            assert len(rows) == k * (2*m + 4)
            assert np.allclose(rows.pol_1 - rows.pol_2, center)
            data = rows.vis_3.to_numpy().reshape(k, -1)
            assert arm["public_batches"][i//k] == pytest.approx(data[:, :m].mean(axis=1))
            assert arm["private_reference"][i:i+k] == pytest.approx(data[:, m+2:2*m+2].mean(axis=1))
            for j in range(k):
                level = levels[pilot.WORKLOAD[i+j][1]]
                assert tuple(rows.iloc[j*(2*m+4)][list(pilot.RGB)]) == pilot._recipe_rgb(level)


@pytest.mark.parametrize("m", [1, 4, 6])
def test_guarded_run2_replay_does_not_promote_overruns(tmp_path, m):
    result = pilot.run_pilot(tmp_path, blocks=LIGHT_BLOCKS, frames_per_observation=m,
                             adapter=pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE))
    assert result["credits_spent"] == 0 and result["wallet_reconciled"]
    assert result["blocks"]["L1"]["status"] == "complete"
    assert result["L2"]["qualified_reference"] is None and result["skipped"]["L3"] == "L2 did not qualify"
    attempt = result["blocks"]["L2"]["attempts"][0]
    if m == 6:
        assert "Insufficient time" in attempt["reason"]
    else:
        assert result["L2"]["max_conditional_bias"] > result["L2"]["bias_threshold"]
        assert result["L2"]["near_extinction_floor_rows"]["count"] > 0
        assert not result["L2"]["operational_low_clipped"]
    for name, record in result["blocks"].items():
        assert record["reserved"] <= pilot.CAPS[name]
        assert record["attempts"][0]["elapsed_s"] <= pilot.CAPS[name]
    assert all(e["estimate_s"] + 6 <= e["remaining_s"] for e in events(tmp_path) if e["event"] == "dispatch")


def test_noisy_mean_uses_all_and_only_public_frames(tmp_path):
    result = pilot.run_pilot(tmp_path, frames_per_observation=4, blocks=LIGHT_BLOCKS)
    assert result["L2"]["qualified_reference"] == "ir_3_fixed"
    raw = _raw_batch(tmp_path, "paired_K4_0")
    arm = result["L4"]["paired_trial"][4]
    assert len(raw) == 16
    assert arm["public_batches"][0] == pytest.approx(raw.vis_3.to_numpy().reshape(4, 4).mean(axis=1))
    for i, (_, level) in enumerate(pilot.WORKLOAD[:4]):
        knots = result["L2"]["f_cal"][str(pilot.OPERATING_LEVELS[level])]
        expected = np.interp(raw.ir_3.iloc[4*i:4*i+4].mean(), knots["ir_3"], knots["nominal_vis_3"])
        assert arm["private_reference"][i] == pytest.approx(expected)


def test_fixed_ir_routine_rejects_single_out_of_support_frame(tmp_path):
    adapter = pilot.MockChamberAdapter()
    adapter.cadence_s = .028
    result = pilot.run_pilot(tmp_path, blocks=LIGHT_BLOCKS, frames_per_observation=4, adapter=adapter)
    attempt, = result["blocks"]["L4"]["attempts"]
    assert attempt["status"] == "partial" and "routine_2" in attempt["reason"]
    hi = result["L2"]["f_cal"]["160"]["ir_support"][1]
    assert _raw_batch(tmp_path, "routine_2").loc[28, "ir_3"] == 2146 > hi
    assert result["L4"]["gamma_star"] is None and "paired_trial" not in result["L4"]


@pytest.mark.parametrize("m", [1, 4, 6, 9])
def test_all_observation_units_end_to_end_on_fast_mock(tmp_path, m):
    # Isolate frame grouping from the separate Run-2 wall-clock feasibility test.
    adapter = pilot.MockChamberAdapter(seed=20261219 if m == 4 else 20261218)
    adapter.cadence_s = .028
    result = pilot.run_pilot(tmp_path, blocks=LIGHT_BLOCKS, frames_per_observation=m, adapter=adapter)
    assert result["status"] == "complete" and result["credits_spent"] == 0
    ref, trial = result["L2"], result["L3"]["trials"][0]
    assert ref["max_observation_error"] == max(
        abs(x) for check in ref["held_out"] for x in check["observation_errors"])
    assert ref["max_first_row_error"] == max(
        abs(x) for check in ref["held_out"] for x in check["first_row_errors"])
    diag = _raw_batch(tmp_path, "diagnostics_0")
    normalized = (diag.vis_3 - result["L1"]["dark_offsets"]["1/3"]) / result["L1"]["T_p"]
    assert trial["first_observation"] == pytest.approx(normalized.iloc[:m].mean())
    assert trial["first_row"] == pytest.approx(normalized.iloc[0])
    assert len(_raw_batch(tmp_path, "routine_1")) == 1 + 16*m
    assert len(_raw_batch(tmp_path, "reset_1_probe_-1")) == 1 + 2*max(m, 3) + 4*m
    for k in (1, 4):
        raw = _raw_batch(tmp_path, f"paired_K{k}_0")
        stride = m if ref["qualified_reference"] == "ir_3_fixed" else 2*m + 4
        assert len(raw) == k * stride
        visible = raw.vis_3.to_numpy().reshape(k, stride)
        arm = result["L4"]["paired_trial"][k]
        assert arm["public_batches"][0] == pytest.approx(visible[:, :m].mean(axis=1))
        if stride > m:
            assert arm["private_reference"][:k] == pytest.approx(visible[:, m+2:2*m+2].mean(axis=1))


def test_full_calibration_import_and_white_downstream(dry_run):
    from hegel_machine.track_b.simulator import pilot_from_calibration

    root, result = dry_run
    imported = pilot_from_calibration(result, 45)
    assert imported.model.motion == result["L0"]["motion_s_per_deg"]
    assert imported.model.s0 == result["L4"]["s_0"]
    for event in events(root):
        if event["event"] == "received" and event["block"] in ("L1", "L2", "L3", "L4"):
            rows = pd.read_csv(root / event["raw"])
            assert rows.red.equals(rows.green) and rows.red.equals(rows.blue)
            assert set(rows.red) <= {0, 128, 160, 192}


@pytest.mark.parametrize("spectrum,rgb", [
    ("red", (192, 0, 0)), ("white", (192, 192, 192)), ("green", (0, 192, 0)),
    ("blue", (0, 0, 192)), ("dark", (0, 0, 0)),
])
def test_rgb_domain_and_spectral_switching(spectrum, rgb):
    assert pilot.LIGHT_BASE == {**pilot.LED_OFF, "diode_ir_3": 2, "t_ir_3": 3}
    expected = dict(zip(pilot.RGB, rgb, strict=True))
    assert pilot._spectrum(192, spectrum) == expected
    plan = pilot._optical(192, spectrum=spectrum)
    pilot.validate("standard", plan)
    writes = [(key, value) for op, key, value in plan if key in pilot.RGB]
    assert dict(writes) == expected and [v for _, v in writes] == sorted(rgb)
    for channel in pilot.RGB:
        for value in (-1, 256, 12.5, True):
            with pytest.raises(ValueError):
                pilot.validate("standard", pilot.sets(**{channel: value}))
    with pytest.raises(ValueError):
        pilot._spectrum(0, "unknown")


def test_mock_mixed_spectra_knee_and_upstream_limit():
    adapter = pilot.MockChamberAdapter()
    with adapter.session("mock", "standard", 110) as chamber:
        batch = chamber.new_batch()
        for spectrum, level in (("red", 32), ("red", 64), ("green", 192), ("blue", 192),
                                ("white", 192), ("white", 224), ("dark", 0)):
            for key, value in pilot._spectrum(level, spectrum).items():
                batch.set(key, value)
            batch.measure(6, delay=0)
        rows = batch.submit()
    cells = [rows.iloc[i:i+6] for i in range(0, len(rows), 6)]
    signal = [c.vis_3.iloc[1:].mean() for c in cells]
    assert signal[1] / signal[0] > 2.4
    assert signal[6] < signal[0] < signal[1] < signal[2] < signal[3] < signal[4]
    assert cells[4].ir_1.max() < pilot.HEADROOM <= cells[5].ir_1.min()
    assert not cells[6][list(pilot.RGB)].any().any()


@pytest.mark.parametrize("spectrum", ["blue", "green"])
def test_single_color_grid_excludes_illuminated_dark_rows(tmp_path, monkeypatch, spectrum):
    # The optional blue probe cannot select a spectrum. Simulate a future
    # qualified single-color decision at the L0/L1 interface.
    select = pilot._select_spectrum

    def substitute(out):
        select(out)
        assert out["qualified"]
        out["selected_spectrum"] = spectrum

    monkeypatch.setattr(pilot, "_select_spectrum", substitute)
    result = pilot.run_pilot(tmp_path, blocks=["L0", "L1", "L2", "L3", "L4"])
    assert result["blocks"]["L1"]["status"] == "complete"
    assert not result["L2"]["operational_low_clipped"]
    assert result["status"] == "complete"
    for event in events(tmp_path):
        if event["event"] != "received" or event["block"] == "L0":
            continue
        rows = pd.read_csv(tmp_path / event["raw"])
        assert not rows[[c for c in pilot.RGB if c != spectrum]].any().any()
        if event["label"] == "sensitivity_grid":
            dark = rows[list(pilot.RGB)].eq(0).all(axis=1)
            assert dark.sum() == 12 and rows.red.eq(0).all()
            assert result["L1"]["dark_ir"] == pytest.approx(rows.loc[dark, "ir_3"].mean())
            assert result["L1"]["dark_ir"] < rows.loc[~dark, "ir_3"].mean() / 10


@pytest.mark.parametrize("channel", pilot.OPTICAL_CHANNELS)
def test_each_channel_stops_escalation_and_red_fallback(tmp_path, channel):
    adapter = pilot.MockChamberAdapter(seed=1, clip_spectrum="white", clip_channel=channel,
                                       clip_threshold_u=160)
    result = pilot.run_pilot(tmp_path, adapter=adapter, blocks=["L0", "L1"])
    l0 = result["L0"]
    white = l0["spectra"]["white"]
    assert white["headroom_stop"] == 160 and white["headroom_channels"] == [channel]
    assert list(white["ascending"]) == [64, 96, 128, 160] and not white["repeats"]
    assert white["malus"]["level"] == 128 and not white["qualified"]
    assert l0["qualified"] and l0["selected_spectrum"] == "red"
    assert result["blocks"]["L1"]["status"] == "complete"
    for e in events(tmp_path):
        if e["event"] == "received":
            rows = pd.read_csv(tmp_path / e["raw"])
            assert not ((rows.red > 160) & rows.green.gt(0) & rows.blue.gt(0)).any()
            if e["block"] == "L1":
                assert not rows[["green", "blue"]].any().any()


@pytest.mark.parametrize("spectrum,threshold,blocked", [
    ("red", 64, "red_high"), ("red", 96, "red_high"), ("red", 128, "red_high"),
    ("red", 160, "red_160_descending"), ("white", 64, "white_128"),
    ("white", 96, "white_128"), ("white", 128, "white_160"),
])
def test_first_clipped_cell_stops_next_submission(tmp_path, spectrum, threshold, blocked):
    adapter = pilot.MockChamberAdapter(clip_spectrum=spectrum, clip_channel="ir_2",
                                       clip_threshold_u=threshold)
    result = pilot.run_pilot(tmp_path, adapter=adapter, blocks=["L0"])
    sweep = result["L0"]["spectra"][spectrum]
    assert sweep["headroom_stop"] == threshold and sweep["headroom_channels"] == ["ir_2"]
    assert max(sweep["ascending"]) == threshold and not sweep["qualified"]
    assert all(level < threshold for level in sweep["safe_levels"])
    assert blocked not in [e["label"] for e in events(tmp_path) if e["event"] == "dispatch"]
    if spectrum == "red":
        assert result["L0"]["clock_level"] == 0 and result["L0"]["selected_spectrum"] == "white"
    if sweep["safe_levels"]:
        assert sweep["malus"]["level"] == max(sweep["safe_levels"])
    else:
        assert sweep["malus"]["status"] == "no_safe_level"


@pytest.mark.parametrize("channel", pilot.OPTICAL_CHANNELS)
@pytest.mark.parametrize("label,row,failure", [
    ("dark_open", 0, "dark_open_headroom"), ("motor_and_dark_close", 18, "dark_close_headroom"),
])
def test_dark_headroom_rejects_even_unsettled_rows(tmp_path, monkeypatch, channel, label, row, failure):
    light = pilot._MockSession._light

    def inject(self, frame):
        light(self, frame)
        if self.owner.current_label == label:
            frame.loc[row, channel] = 62259

    monkeypatch.setattr(pilot._MockSession, "_light", inject)
    result = pilot.run_pilot(tmp_path, blocks=["L0", "L1"])
    l0 = result["L0"]
    assert failure in l0["qualification_failures"]
    assert not l0["qualified"] and l0["selected_spectrum"] is None and not result["l0_ready"]
    assert "L1" in result["skipped"] and result["wallet_reconciled"]
    dispatches = [e["label"] for e in events(tmp_path) if e["event"] == "dispatch"]
    assert dispatches[-1] == label
    if label == "dark_open":
        assert dispatches == ["dark_open"] and not l0["spectra"]
    else:
        assert l0["dark_close"][channel]["raw_max"] == 62259


def test_complete_unqualified_sweep_cannot_resume(tmp_path):
    adapter = pilot.MockChamberAdapter(clip_channel="ir_1", clip_threshold_u=192)
    result = pilot.run_pilot(tmp_path, adapter=adapter, blocks=["L0"])
    assert result["acquisition_status"] == result["status"] == "complete"
    l0 = result["L0"]
    assert l0["clock_level"] == 0 and l0["clock_valid"]
    assert l0["qualified"] is False and l0["selected_spectrum"] is None
    assert l0["qualification_failures"] and l0["spectrum_selection_status"] == "unqualified"
    assert all(s["headroom_stop"] == 192 and s["malus"]["level"] == 160
               for s in l0["spectra"].values())
    for name in ("L1", "L2", "L3", "L4"):
        with pytest.raises(pilot.CalibrationStop, match="L0"):
            pilot.run_pilot(tmp_path, adapter=adapter, blocks=[name])
    assert adapter.counter == 1


def test_bad_clock_keeps_late_diagnostics_but_blocks_l1(tmp_path, monkeypatch):
    submit = pilot._MockSession._submit_instructions

    def late(self, instructions):
        rows = submit(self, instructions)
        if self.owner.current_label == "clock":
            rows.loc[7:, "timestamp"] += .04
        return rows

    monkeypatch.setattr(pilot._MockSession, "_submit_instructions", late)
    result = pilot.run_pilot(tmp_path, blocks=["L0", "L1"])
    l0 = result["L0"]
    assert l0["acquisition_status"] == "complete" and not l0["clock_valid"]
    assert l0["spectra"]["white"]["qualified"] and "dark_close" in l0
    assert l0["qualification_failures"] == ["clock_valid"]
    assert not l0["qualified"] and "L1" in result["skipped"]


@pytest.mark.parametrize("startup,latency,motor,complete,submissions", [
    (27., 1.28, .010, True, 16), (35., 1.28, .015, True, 15),
    (27., 2.24, .010, True, 15), (45., 1.28, .015, False, 14),
    (35., 2.24, .015, False, 14),
    # Straddle the 12 s pre-probe threshold with the same affordable probe.
    (34., 1.28, .010, True, 16), (34.5, 1.28, .010, True, 15),
])
def test_startup_latency_and_cleanup(tmp_path, startup, latency, motor, complete, submissions):
    adapter = pilot.MockChamberAdapter(startup_s=startup, request_latency_s=latency,
                                       motor_s_per_deg=motor, pre_opening_s=2.6, custody_s=.05)
    result = pilot.run_pilot(tmp_path, blocks=["L0"], max_credits=110, adapter=adapter)
    attempt, = result["blocks"]["L0"]["attempts"]
    assert attempt["session_boot_s"] == result["session_boot_s"] == startup
    assert attempt["elapsed_s"] <= 110 and result["wallet_reconciled"]
    received = [e for e in events(tmp_path) if e["event"] == "received"]
    assert len(received) == submissions and adapter.counter == 1
    # Admission includes pre-opening, per-submission custody and the 0.1 s mock stop.
    assert attempt["elapsed_s"] == pytest.approx(
        2.6 + startup + sum(e["elapsed_s"] for e in received) + .05 * submissions + .1)
    assert result["credits_spent"] == 0 and result["wallet_delta"] <= result["reserved_credits"] == 110
    assert result["L0"]["qualified"] is result["l0_ready"] is complete
    assert result["status"] == result["acquisition_status"]
    if complete:
        assert result["acquisition_status"] == "complete"
        assert result["L0"]["motion_overhead_s"] == pytest.approx(90 * motor + .1)
        probe = result["L0"]["optional_probes"]["blue_192"]
        if submissions == 15:
            assert probe == {"status": "skipped_time_budget"}
        else:
            assert probe["status"] == "complete"
    else:
        assert result["acquisition_status"] == "partial" and "cleanup" in attempt["reason"]
        assert "motor_and_dark_close" in attempt["reason"] and attempt["elapsed_s"] < 104
        assert result["L0"]["selected_spectrum"] is None


@pytest.mark.parametrize("latency", [1.5, 3.0])
def test_slow_set_cannot_multiply_wait(tmp_path, latency):
    adapter = pilot.MockChamberAdapter(request_latency_s=latency)
    guard = pilot.CreditGuard()
    assert guard.cleanup_margin == 6 and pilot.CreditGuard(cleanup_margin=3).fits(9, 6)
    runner = pilot.Pilot(adapter, guard, pilot.Custody(tmp_path), {"blocks": {}}, 1, False)

    def estimates(r):
        assert r._estimate([pilot.measure()])[0] == pytest.approx(1.50 + .110 + .05)
        r.acquire("source_off", pilot.sets(**pilot._spectrum(0)))
        cost = r._estimate([pilot.wait(6000)])[0]
        assert cost - r._estimate([])[0] == pytest.approx(6)
        assert cost == pytest.approx(latency + .015 + 6 + .05)
        assert r._estimate(pilot.sets(pol_1=45))[0] == pytest.approx(cost - 6 + .005 + .015*45 + .05)

    runner.execute("L0", "mock", "standard", estimates)


def test_incomplete_reply_retained_and_sealed(tmp_path):
    result = pilot.run_pilot(tmp_path, blocks=["L0", "L1"],
                             adapter=pilot.MockChamberAdapter(incomplete_reply_on="red_low"))
    assert result["acquisition_status"] == "partial" and result["wallet_reconciled"]
    assert result["L0"]["qualified"] is False and "L1" in result["skipped"]
    last = [e for e in events(tmp_path) if e["event"] == "received"][-1]
    assert last["label"] == "red_low" and last["rows"] == 17
    assert hashlib.sha256((tmp_path / last["raw"]).read_bytes()).hexdigest() == (
        read(tmp_path, "pilot_custody_manifest.json")["sha256"][last["raw"]])


def test_layout_a_parent_and_second_cli_invocation(tmp_path):
    parent_before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in RUN1.iterdir()}
    root = tmp_path / "gen2"
    args = ["--parent-dir", str(RUN1), "--out-dir", str(root), "--blocks", "L0",
            "--max-credits", "110"]
    assert cli.main(args) == 0
    state, result = read(root, pilot.BUDGET_FILE), read(root)
    expected = dict(calibration_revision="L0-v2.1", prior_reserved_credits=90, prior_wallet_spent=34,
                    prior_refund_credits=56, starting_wallet_credits=1000, expected_wallet_before_generation=966,
                    global_gross_ceiling=1000, global_net_ceiling=1000, generation_gross_ceiling=910,
                    parent_dir=str(RUN1), parent_manifest_sha256=parent_before["pilot_custody_manifest.json"],
                    parent_chamber_id="lt-aeon-dlpv", parent_runner_sha256=read(RUN1)["software"]["runner_sha256"],
                    parent_session_ids=["a345df7e-5c32-4b58-bd13-4b04a309c4bb"],
                    global_gross_reserved=200, global_net_spent=34 + result["wallet_delta"])
    assert all(state[key] == result[key] == val for key, val in expected.items())
    assert state["amendment_reason"] == result["amendment_reason"] and "Run 1" in result["amendment_reason"]
    assert next(e["credits"] for e in events(root) if e["event"] == "preflight") == 966
    registry = read(tmp_path, pilot.GLOBAL_BUDGET_FILE)
    assert set(registry["generations"]) == {str(RUN1), str(root)}
    assert cli.main(args) == 1
    assert read(root, pilot.BUDGET_FILE) == state and read(tmp_path, pilot.GLOBAL_BUDGET_FILE) == registry
    assert not list(root.glob("run-*"))
    with pytest.raises(ValueError, match="lineage"):
        pilot.run_pilot(root, blocks=["L1"])
    resumed = pilot.run_pilot(root, blocks=["L1"], parent_dir=RUN1)
    assert resumed["global_gross_reserved"] == 310
    assert resumed["global_net_spent"] == 34 + result["wallet_delta"] + resumed["wallet_delta"]
    assert resumed["session_boot_s"] == result["session_boot_s"]
    assert parent_before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in RUN1.iterdir()}


@pytest.mark.parametrize("registered", [True, False])
def test_resumed_parent_uses_checkpoint_custody(tmp_path, registered):
    parent = tmp_path / "parent"
    ancestor = RUN1 if registered else None
    adapter = pilot.MockChamberAdapter()
    pilot.run_pilot(parent, parent_dir=ancestor, blocks=["L0"], adapter=adapter)
    resumed = pilot.run_pilot(parent, parent_dir=ancestor, blocks=["L1"], adapter=adapter)
    run = Path(resumed["output_dir"])
    assert run.name.startswith("run-") and run.parent == parent
    assert parent / read(parent, pilot.BUDGET_FILE)["calibration"] == run / "pilot_calibration.json"
    child = pilot.run_pilot(tmp_path / "child", parent_dir=parent, blocks=["W0"])
    digest = hashlib.sha256((run / "pilot_custody_manifest.json").read_bytes()).hexdigest()
    assert child["parent_manifest_sha256"] == digest and child["parent_session_ids"] == ["mock-2"]
    assert child["parent_runner_sha256"] == resumed["software"]["runner_sha256"]
    assert child["parent_chamber_id"] == "mock-light-mk2" and child["starting_wallet_credits"] == 1000
    assert child["prior_reserved_credits"] == (310 if registered else 220)
    assert child["prior_wallet_spent"] == resumed["global_net_spent"]
    assert child["expected_wallet_before_generation"] == adapter.balance
    next(run.glob("*.csv")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        pilot.run_pilot(tmp_path / "another", parent_dir=parent, blocks=["W0"])


def test_parent_digest_and_destination_protection(tmp_path):
    # All negative tests involving potential writes target a disposable copy.
    parent = tmp_path / "copy"
    shutil.copytree(RUN1, parent)
    with pytest.raises(ValueError, match="read-only"):
        pilot.run_pilot(parent / "nested", parent_dir=parent, blocks=["L0"])
    with pytest.raises(ValueError, match="read-only"):
        pilot.run_pilot(tmp_path / "gen", parent_dir=parent,
                        global_budget_file=parent / "registry.json", blocks=["L0"])
    with pytest.raises(ValueError, match="archive"):
        pilot.run_pilot(parent / "nested", blocks=["L0"])
    assert not (parent / "nested").exists() and not (parent / "registry.json").exists()
    (parent / "0003_L0.csv").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        pilot.run_pilot(tmp_path / "gen", parent_dir=parent, blocks=["L0"])
    assert not (tmp_path / pilot.GLOBAL_BUDGET_FILE).exists()


@pytest.mark.parametrize("legacy_registry", [False, True])
def test_sibling_cannot_reuse_l0_revision(tmp_path, legacy_registry):
    first, sibling = tmp_path / "first", tmp_path / "sibling"
    pilot.run_pilot(first, parent_dir=RUN1, blocks=["L0"], max_credits=110)
    path = tmp_path / pilot.GLOBAL_BUDGET_FILE
    registry = read(tmp_path, path.name)
    assert registry["global_gross_reserved"] == 200
    assert registry["revision_blocks"] == {"L0-v2.1": {"L0": {str(first): 110}}}
    if legacy_registry:
        # The previous registry format had only digest-bound local ledgers.
        del registry["revision_blocks"]
        path.write_text(json.dumps(registry))
    before = path.read_bytes()
    adapter = pilot.MockChamberAdapter()
    with pytest.raises(pilot.BudgetStop, match="L0"):
        pilot.run_pilot(sibling, parent_dir=RUN1, blocks=["L0"], max_credits=110, adapter=adapter)
    assert adapter.counter == 0 and not adapter.history
    assert not (sibling / pilot.BUDGET_FILE).exists() and not (sibling / "events.jsonl").exists()
    assert path.read_bytes() == before


def test_partial_queue_reservation_cannot_be_reopened(tmp_path):
    root = tmp_path / "first"
    guard = pilot.CreditGuard()
    with guard.locked(root, "dry-run", "light", None, RUN1):
        guard.commit("L0", 4, queue=True)
        guard.commit("L0", 7, queue=True)
        with pytest.raises(pilot.BudgetStop, match="L0"):
            guard.commit("L0", 60)
    registry = read(tmp_path, pilot.GLOBAL_BUDGET_FILE)
    assert registry["revision_blocks"]["L0-v2.1"]["L0"] == {str(root): 11}
    for directory in (root, tmp_path / "sibling"):
        guard = pilot.CreditGuard()
        with guard.locked(directory, "dry-run", "light", None, RUN1):
            assert guard.available("L0") == 0
            with pytest.raises(pilot.BudgetStop, match="L0"):
                guard.commit("L0", 1, queue=True)
    registry["revision_blocks"] = {}
    (tmp_path / pilot.GLOBAL_BUDGET_FILE).write_text(json.dumps(registry))
    with pytest.raises(ValueError, match="disagree"):
        pilot.run_pilot(tmp_path / "sibling", parent_dir=RUN1, blocks=["L0"])


def test_fresh_live_cli_cannot_reserve_730_after_320(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "workflow/02_p0_pilot"
    registry = directory / pilot.GLOBAL_BUDGET_FILE
    prior = pilot.CreditGuard()
    with prior.locked(directory / "prior", "live", "lt-offline", "wt-offline"):
        # Leave L0 unused so the gross ceiling alone must stop the new plan.
        for block in ("L3", "W0", "W1"):
            prior.commit(block, pilot.CAPS[block])
    assert read(directory, registry.name)["global_gross_reserved"] == 320

    root = directory / "fresh"
    blocks = ["L0", "L1", "L2", "L3", "L4", "W0"]
    assert sum(pilot.CAPS[block] for block in blocks) == 730
    virtual = pilot.MockChamberAdapter()
    monkeypatch.setattr(pilot, "LiveChamberAdapter", lambda _: virtual)
    assert cli.main(["--mode", "live", "--light-chamber-id", "lt-offline", "--wind-chamber-id", "wt-offline",
                     "--confirm-live", "--out-dir", str(root), "--blocks", ",".join(blocks)]) == 1
    result = read(root)
    assert result["status"] == "partial" and result["global_budget_file"] == str(registry)
    assert result["reserved_credits"] == 630 and result["global_gross_reserved"] == 950
    assert result["blocks"]["W0"]["reserved"] == 0 and virtual.counter == 5
    assert "Fewer than 60" in result["blocks"]["W0"]["attempts"][0]["reason"]

    sibling = pilot.CreditGuard()
    with sibling.locked(directory / "sibling", "live", "lt-offline", "wt-offline"):
        assert sibling.available("L0") == 0 and sibling.available("W0") == 50
        with pytest.raises(pilot.BudgetStop, match="remaining cap"):
            sibling.commit("W0", 100)
    assert read(directory, registry.name)["global_gross_reserved"] == 950


def test_parentless_live_launch_rejects_empty_alternate_registry_before_730(tmp_path):
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    prior = pilot.CreditGuard()
    with prior.locked(tmp_path / "prior", "live", "lt-offline", "wt-offline"):
        for block in ("L3", "W0", "W1"):
            prior.commit(block, pilot.CAPS[block])
    before = registry.read_bytes()
    assert json.loads(before)["global_gross_reserved"] == 320
    alternate = tmp_path / "alternate.json"
    empty = dict(protocol=pilot.PROTOCOL_ID, mode="live", generations={},
                 global_gross_reserved=0, global_net_spent=0)
    alternate.write_text(json.dumps(empty))
    root = tmp_path / "fresh"
    blocks = ("L0", "L1", "L2", "L3", "L4", "W0")
    assert sum(pilot.CAPS[block] for block in blocks) == 730
    message = "Live pilot for registered chamber must use the authoritative campaign global budget registry"
    with pytest.raises(ValueError, match=message):
        cli.main(["--mode", "live", "--light-chamber-id", "lt-offline", "--wind-chamber-id", "wt-offline",
                  "--blocks", ",".join(blocks), "--confirm-live", "--out-dir", str(root),
                  "--global-budget-file", str(alternate)])
    guard = pilot.CreditGuard()
    with pytest.raises(ValueError, match=message):
        with guard.locked(root, "live", "lt-offline", "wt-offline", global_budget_file=alternate):
            pytest.fail("Guard admitted a second registry")
    assert guard.committed == 0 and not root.exists()
    assert registry.read_bytes() == before and read(tmp_path, alternate.name) == empty


@pytest.mark.parametrize("empty_registry", [False, True])
def test_live_guard_rejects_implicit_external_registry_before_730(tmp_path, monkeypatch, empty_registry):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    directory = workspace / "workflow/02_p0_pilot"
    prior = pilot.CreditGuard()
    with prior.locked(directory / "prior", "live", "lt-offline", "wt-offline"):
        for block in ("L3", "W0", "W1"):
            prior.commit(block, pilot.CAPS[block])
    registry = directory / pilot.GLOBAL_BUDGET_FILE
    before = registry.read_bytes()
    assert json.loads(before)["global_gross_reserved"] == 320

    root = tmp_path / "external" / "fresh"
    alternate = root.parent / pilot.GLOBAL_BUDGET_FILE
    if empty_registry:
        alternate.parent.mkdir()
        empty = dict(protocol=pilot.PROTOCOL_ID, mode="live", generations={},
                     global_gross_reserved=0, global_net_spent=0)
        alternate.write_text(json.dumps(empty))
    blocks = ("L0", "L1", "L2", "L3", "L4", "W0")
    assert sum(pilot.CAPS[block] for block in blocks) == 730
    guard = pilot.CreditGuard()
    message = "Live pilot for registered chamber must use the authoritative campaign global budget registry"
    with pytest.raises(ValueError, match=message):
        with guard.locked(root, "live", "lt-offline", "wt-offline", global_budget_file=None):
            for block in blocks:
                guard.commit(block, pilot.CAPS[block])
    assert guard.committed == 0 and not root.exists()
    assert registry.read_bytes() == before
    if empty_registry:
        assert read(root.parent, alternate.name) == empty
    else:
        assert not alternate.exists()


def test_live_workspace_registry_follows_registered_chamber_outside_workflow(tmp_path):
    root, alternate = tmp_path / "outside", tmp_path / "missing.json"
    args = ["--mode", "live", "--light-chamber-id", "lt-aeon-dlpv", "--confirm-live",
            "--global-budget-file", str(alternate)]
    for extra in ([], ["--out-dir", str(root)]):
        with pytest.raises(ValueError, match="authoritative campaign global budget"):
            cli.parse_args(args + extra)
    with pytest.raises(ValueError, match="authoritative campaign global budget"):
        with pilot.CreditGuard().locked(root, "live", "lt-aeon-dlpv", None, global_budget_file=alternate):
            pytest.fail("Guard admitted a new registry outside the workspace")
    assert not list(tmp_path.iterdir())
    # Matching aggregate totals alone cannot substitute for the sealed history.
    altered = read(RUN1.parent, pilot.GLOBAL_BUDGET_FILE)
    altered["generations"][str(RUN1)]["manifest_sha256"] = "0" * 64
    alternate.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="authoritative campaign global budget"):
        cli.parse_args(args + ["--out-dir", str(root)])
    assert not root.exists()


def test_live_cli_rejects_unlinked_output_before_login(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "workflow/02_p0_pilot"
    directory.mkdir(parents=True)
    registry = directory / pilot.GLOBAL_BUDGET_FILE
    registry.write_text("{}")
    outside = tmp_path / "outside"
    args = ["--mode", "live", "--light-chamber-id", "lt-offline", "--confirm-live", "--out-dir", str(outside)]
    with pytest.raises(SystemExit, match="2"):
        cli.main(args)
    assert not outside.exists() and registry.read_text() == "{}"
    assert cli.parse_args([*args, "--global-budget-file", str(registry)]).global_budget_file == registry


def test_global_lock_and_cumulative_sibling_ceiling(tmp_path):
    registry = tmp_path / "lock" / "budget.json"
    guard = pilot.CreditGuard()
    with guard.locked(tmp_path / "a", "dry-run", "light", None, RUN1, registry):
        with pytest.raises(BlockingIOError):
            pilot.run_pilot(tmp_path / "b", parent_dir=RUN1, global_budget_file=registry, blocks=["L0"])
        for block in ("L0", "L1", "L2", "L3", "L4", "W0", "W1"):
            guard.commit(block, pilot.CAPS[block])
        guard.wallet_delta = guard.committed
        guard.persist()
        assert guard.totals() == {"global_gross_reserved": 920, "global_net_spent": 864,
                                  "provider_reset_refunded_credits": 0, "effective_gross_reserved": 920}
    guard = pilot.CreditGuard()
    with guard.locked(tmp_path / "b", "dry-run", "light", None, RUN1, registry):
        assert guard.available("L0") == 0
        with pytest.raises(pilot.BudgetStop, match="L0"):
            guard.commit("L0", 1)
        assert guard.available("L1") == 80
        assert guard.lineage["generation_gross_ceiling"] == 80
        with pytest.raises(pilot.BudgetStop):
            guard.commit("L1", 81)
        guard.commit("L1", 80)
        guard.wallet_delta = 80
        guard.persist()
        assert guard.available("L1") == 0 and guard.totals()["global_net_spent"] == 944
    budget = read(registry.parent, registry.name)
    assert budget["global_gross_reserved"] == 1000
    assert budget["revision_blocks"]["L0-v2.1"]["L1"] == {
        str(tmp_path / "a"): 110, str(tmp_path / "b"): 80}
    # The global checkpoint must detect even a locally plausible rollback.
    ledger = tmp_path / "a" / pilot.BUDGET_FILE
    state = json.loads(ledger.read_bytes())
    state["wallet_delta"] -= 1
    ledger.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="disagree"):
        pilot.run_pilot(tmp_path / "c", parent_dir=RUN1, global_budget_file=registry, blocks=["L0"])


@pytest.mark.parametrize("last_wallet", [869, TimeoutError()])
def test_failed_final_wallet_blocks_checkpoint_and_parent(tmp_path, monkeypatch, last_wallet):
    root = tmp_path / "active"
    adapter = pilot.MockChamberAdapter()
    # Preflight, block start, block close (96), final reconciliation (97 or unavailable).
    monkeypatch.setattr(adapter, "wallet", Mock(side_effect=[966, 966, 870, last_wallet]))
    result = pilot.run_pilot(root, parent_dir=RUN1, blocks=["L0"], adapter=adapter)
    attempt, = result["blocks"]["L0"]["attempts"]
    assert attempt["wallet_delta"] == 96 and result["wallet_reconciled"] is False
    if last_wallet == 869:
        assert result["wallet_delta"] == 97
    assert result["acquisition_status"] == "complete" and result["L0"]["qualified"]
    assert result["status"] == "interrupted" and not result["l0_ready"] and not pilot._ready(result, "L0")
    state = read(root, pilot.BUDGET_FILE)
    assert state["wallet_reconciled"] is False and state["reserved_credits"] == 110
    assert "calibration" not in state and "calibration_sha256" not in state
    seal = read(root, "pilot_custody_manifest.json")
    assert seal["status"] == "interrupted" and seal["raw_frames"] == 16
    assert {"events.jsonl", "pilot_calibration.json", "pilot_report.md"} <= seal["sha256"].keys()
    for name, digest in seal["sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    registry = read(tmp_path, pilot.GLOBAL_BUDGET_FILE)
    assert registry["global_gross_reserved"] == 200
    with pytest.raises(pilot.CalibrationStop, match="Unreconciled"):
        pilot.run_pilot(root, parent_dir=RUN1, blocks=["L1"], adapter=adapter)
    with pytest.raises(ValueError, match="Unreconciled parent"):
        pilot.run_pilot(tmp_path / "child", parent_dir=root, blocks=["W0"], adapter=adapter)
    assert adapter.counter == 1 and read(tmp_path, pilot.GLOBAL_BUDGET_FILE) == registry


def test_failed_resume_does_not_replace_or_reuse_older_checkpoint(tmp_path, monkeypatch):
    root = tmp_path / "generation"
    pilot.run_pilot(root, parent_dir=RUN1, blocks=["L0"])
    before = read(root, pilot.BUDGET_FILE)
    adapter = pilot.MockChamberAdapter()
    balance = 1000 - before["global_net_spent"]
    monkeypatch.setattr(adapter, "wallet", Mock(side_effect=[balance, balance, balance-96, balance-97]))
    result = pilot.run_pilot(root, parent_dir=RUN1, blocks=["L1"], adapter=adapter)
    after = read(root, pilot.BUDGET_FILE)
    assert result["status"] == "interrupted" and not result["l0_ready"]
    assert after["reserved_credits"] == 220
    for key in ("calibration", "calibration_sha256"):
        assert after[key] == before[key]
    with pytest.raises(pilot.CalibrationStop, match="Unreconciled"):
        pilot.run_pilot(root, parent_dir=RUN1, blocks=["L4"])
    with pytest.raises(ValueError, match="Unreconciled parent"):
        pilot.run_pilot(tmp_path / "child", parent_dir=root, blocks=["W0"])


@pytest.mark.parametrize("balance", [965, 967, 50, 966])
def test_wallet_preflight_under_offline_transport(tmp_path, monkeypatch, balance):
    virtual = pilot.MockChamberAdapter()
    virtual.balance = balance
    monkeypatch.setattr(pilot, "LiveChamberAdapter", lambda _: virtual)
    result = pilot.run_pilot(tmp_path / "active", mode="live", confirm_live=True,
                             light_chamber_id="mock-light-mk2", blocks=["L0"], parent_dir=RUN1)
    if balance == 966:
        assert virtual.counter == 1 and result["global_gross_reserved"] == 200
        assert result["global_net_spent"] == 1000 - virtual.balance
    else:
        assert virtual.counter == 0 and result["reserved_credits"] == 0
        assert result["acquisition_status"] == "interrupted" and result["interruption"] == "BudgetStop"
        assert result["global_gross_reserved"] == 90 and result["global_net_spent"] == 34


@pytest.mark.parametrize("fault", ["nonlinear", "weak", "clock_clip", "wrong_rgb"])
def test_faulty_red_does_not_qualify(tmp_path, monkeypatch, fault):
    light = pilot._MockSession._light

    def inject(self, frame):
        light(self, frame)
        if self.owner.current_label == "red_low":
            at_128 = frame.red.eq(128)
            if fault == "weak":
                frame.loc[at_128, "vis_3"] = 20
            elif fault == "nonlinear":
                frame.loc[at_128, "vis_3"] += 30
            elif fault == "wrong_rgb":
                frame.loc[at_128, "blue"] = 128
        if fault == "clock_clip" and self.owner.current_label == "clock":
            frame.loc[0, "ir_1"] = 65535

    monkeypatch.setattr(pilot._MockSession, "_light", inject)
    result = pilot.run_pilot(tmp_path, blocks=["L0"])
    l0 = result["L0"]
    if fault == "wrong_rgb":
        assert l0["acquisition_status"] == "partial" and l0["selected_spectrum"] is None
        received = [e for e in events(tmp_path) if e["event"] == "received"]
        assert pd.read_csv(tmp_path / received[-1]["raw"]).blue.tolist() == [0]*12 + [128]*6
        return
    assert l0["acquisition_status"] == "complete" and l0["selected_spectrum"] == "white"
    red = l0["spectra"]["red"]
    assert not red["qualified"] and list(red["ascending"]) == [64, 96, 128, 160, 192]
    if fault == "clock_clip":
        assert red["headroom_label"] == "clock" and red["malus"]["level"] == 128
    elif fault == "nonlinear":
        assert not red["checks"]["r2"] and not red["checks"]["fractional_residual"]
    else:
        assert not red["checks"]["minimum_signal"]


@pytest.mark.parametrize("missing,value", [
    ("clock_valid", False), ("qualified", False), ("levels", [128, 160]), ("selected_spectrum", None)
])
def test_l0_gate_precedes_session(missing, value, tmp_path):
    l0 = dict(qualified=True, clock_valid=True, levels=[128, 160, 192], selected_spectrum="white")
    l0[missing] = value
    adapter = pilot.MockChamberAdapter()
    runner = pilot.Pilot(adapter, pilot.CreditGuard(), pilot.Custody(tmp_path),
                         {"L0": l0, "blocks": {}}, 1, False)
    with pytest.raises(pilot.CalibrationStop, match="L0"):
        runner.execute("L1", "mock", "standard", pilot.optical_grid)
    assert not adapter.counter and not runner.guard.committed


def test_registered_child_keeps_original_wallet_and_seals_parent(tmp_path):
    gen2 = tmp_path / "gen2"
    first = pilot.run_pilot(gen2, parent_dir=RUN1, blocks=["L0"])
    gen3 = tmp_path / "gen3"
    with pytest.raises(pilot.BudgetStop, match="L0"):
        pilot.run_pilot(gen3, parent_dir=gen2, blocks=["L0"])
    third = pilot.run_pilot(gen3, parent_dir=gen2, blocks=["W0"])
    assert third["starting_wallet_credits"] == 1000
    assert third["prior_reserved_credits"] == 200
    assert third["prior_wallet_spent"] == 34 + first["wallet_delta"]
    assert third["global_gross_reserved"] == 300
    assert third["global_net_spent"] == 34 + first["wallet_delta"] + third["wallet_delta"]
    with pytest.raises(ValueError, match="archived"):
        pilot.run_pilot(gen2, parent_dir=RUN1, blocks=["L1"])
    with pytest.raises(ValueError, match="original global budget"):
        pilot.run_pilot(tmp_path / "other", parent_dir=gen2, global_budget_file=tmp_path / "new.json",
                        blocks=["L0"])
    continued = pilot.run_pilot(gen3, parent_dir=gen2, blocks=["W1"])
    assert continued["global_gross_reserved"] == 400 and continued["generation_gross_ceiling"] == 800


RUN2 = RUN1.with_name("live_lt_aeon_dlpv_v2")
DC_INTERRUPTED = RUN1.with_name("live_lt_aeon_dlpv_dc_v1")
DC_RETRY_INTERRUPTED = RUN1.with_name("live_lt_aeon_dlpv_dc_v1_1")
DC_REVISION = "L0-DC-v1"
DC_RETRY_REVISION = "L0-DC-v1.1"
DC_RECOVERY_REVISION = "L0-DC-v1.2"
DC_A, DC_B = "dc_nominal_forward", "dc_gain_and_reversed"


def _historical_dc_registry(monkeypatch):
    """Replay the 260-credit snapshot for pre-retry mock tests only."""
    source = RUN2.parent / pilot.GLOBAL_BUDGET_FILE
    read_registry = pilot._read_registry
    original = read_registry(source, "live")
    entries = {str(path): original["generations"][str(path)] for path in (RUN1, RUN2, DC_INTERRUPTED)}
    index = {rev: original["revision_blocks"][rev] for rev in (pilot.CALIBRATION_REVISION, DC_REVISION)}
    snapshot = dict(original, generations=entries, revision_blocks=index,
                    global_gross_reserved=sum(entry["reserved_credits"] for entry in entries.values()),
                    global_net_spent=sum(entry["wallet_delta"] for entry in entries.values()))
    assert snapshot["global_gross_reserved"] == 260 and snapshot["global_net_spent"] == 117

    def read_snapshot(path, mode):
        if path == source and mode == "live":
            return json.loads(json.dumps(snapshot))
        return read_registry(path, mode)

    monkeypatch.setattr(pilot, "_read_registry", read_snapshot)
    return snapshot


def test_run2_profile_clock_phase_and_extinction(tmp_path):
    adapter = pilot.MockChamberAdapter(hardware_profile="run2_lt_aeon_dlpv")
    assert adapter.cv == .012
    assert adapter.pre_opening_s == 2.56
    result = pilot.run_pilot(tmp_path, blocks=["L0"], adapter=adapter)
    assert result["session_boot_s"] == pytest.approx(26.6)
    l0 = result["L0"]
    assert l0["clock_valid"] and l0["selected_spectrum"] == "white"
    assert l0["cadence_s"] == pytest.approx(.11917, abs=3e-7)
    assert l0["motion_s_per_deg"] == pytest.approx(.009854, abs=1e-8)
    fit = l0["spectra"]["white"]["malus"]["constrained_encoder_fit"]
    assert fit["vis_3"]["theta_0_deg"] == pytest.approx(1.955, abs=.2)
    assert fit["ir_3"]["theta_0_deg"] == pytest.approx(1.351, abs=.2)
    assert fit["vis_3"]["k_hat"] == pytest.approx(.00352, abs=.002)
    assert fit["ir_3"]["k_hat"] == pytest.approx(.00648, abs=.002)
    event = next(e for e in events(tmp_path) if e.get("label") == "white_malus" and e["event"] == "received")
    rows = pd.read_csv(tmp_path / event["raw"])
    assert rows.loc[rows.pol_2 == 0, "vis_3"].mean() == pytest.approx(628, rel=.02)
    crossed = rows.loc[rows.pol_2 == 90, "vis_3"]
    assert len(crossed) == 6 and crossed.between(0, 5).all()


@pytest.mark.parametrize("cv,recommendation", [(.012, "single_frame_m1"), (.0467, "evaluate_m4_m6")])
def test_run2_profile_isolated_dc_screen(tmp_path, cv, recommendation):
    adapter = pilot.MockChamberAdapter(hardware_profile="run2_lt_aeon_dlpv", cv=cv)
    result = pilot.run_pilot(tmp_path, blocks=["L0"], calibration_revision=DC_REVISION,
                             global_budget_file=tmp_path / pilot.GLOBAL_BUDGET_FILE, adapter=adapter)
    dc = result["L0_DC"]
    assert result["credits_spent"] == 0 and result["l0_ready"] is False
    assert dc["screen_qualified"] and dc["validated_frames"] == {DC_A: 46, DC_B: 70}
    assert dc["operating_mode"]["all"]["recommendation"] == recommendation
    assert dc["operating_mode"]["all"]["max_settled_cv"] == pytest.approx(cv, abs=.001)
    assert dc["detector_gain"]["alpha_median"] == pytest.approx(.5, abs=.002)
    levels = dc["nominal_replicates"]
    assert levels["G255"]["vis_3"]["settled_mean"] < levels["B255"]["vis_3"]["settled_mean"]
    assert levels["G255"]["ir_3"]["settled_mean"] > levels["B255"]["ir_3"]["settled_mean"]


def test_run2_profile_contiguous_white_frame_noise():
    adapter = pilot.MockChamberAdapter(hardware_profile="run2_lt_aeon_dlpv", cv=.0467)
    with adapter.session("mock", "standard", 110) as chamber:
        batch = chamber.new_batch()
        for channel in pilot.RGB:
            batch.set(channel, 192)
        batch.measure(600, delay=0)
        rows = batch.submit()
    assert pilot._duration(rows) == pytest.approx(599 * .11917)
    for m in (1, 4, 6):
        values = rows.vis_3.to_numpy().reshape(-1, m).mean(axis=1)
        assert values.std(ddof=1) / values.mean() == pytest.approx(.0467 / math.sqrt(m), rel=.15)


def test_run2_profile_rejects_invalid_controls():
    with pytest.raises(ValueError, match="profile"):
        pilot.MockChamberAdapter(hardware_profile="unknown")
    for cv in (-.01, 1.01, math.nan):
        with pytest.raises(ValueError, match="cv"):
            pilot.MockChamberAdapter(hardware_profile="run2_lt_aeon_dlpv", cv=cv)


def _run_dc(root, adapter=None, **mock_controls):
    with pytest.MonkeyPatch.context() as patch:
        _historical_dc_registry(patch)
        return pilot.run_pilot(root, blocks=["L0"], calibration_revision=DC_RETRY_REVISION, parent_dir=RUN2,
                               global_budget_file=root / pilot.GLOBAL_BUDGET_FILE,
                               adapter=adapter or pilot.MockChamberAdapter(**mock_controls))


def test_dc_candidate_promotion_is_separate_from_live_authority(tmp_path):
    root, registry = tmp_path / "screen", tmp_path / pilot.GLOBAL_BUDGET_FILE
    assert cli.main(["--out-dir", str(root), "--blocks", "L0", "--calibration-revision", DC_RECOVERY_REVISION,
                     "--global-budget-file", str(registry), "--mock-hardware-profile", RUN2_PROFILE]) == 0
    result = read(root)
    assert result["l0_ready"] is False and result["L0_DC"]["screen_qualified"]
    contract = result["operating_contract"]
    assert contract["dc_screen_discard_frames"] == 2 and contract["discard_frames_per_change"] == 0
    spec = pilot.promote_dc_recipes(result)
    assert spec == contract["recipe_promotion_contract"]["candidate"]
    assert spec["version"] == "DC-RGB-v1" and spec["recipes"] == list(COLOR_RECIPES)
    assert spec["rgb"] == {key: list(pilot.DC_RECIPES[key]) for key in COLOR_RECIPES}
    assert spec["frames_per_observation"] == 1 and spec["live_authorized"] is False
    for change in (dict(screen_qualified=False), dict(headroom_clipped=True), dict(replicates_agree=False),
                   dict(acquisition_status="partial"), dict(usable_signal=False)):
        assert pilot.promote_dc_recipes(dict(result, L0_DC=dict(result["L0_DC"], **change))) is None
    assert pilot.promote_dc_recipes(dict(result, wallet_reconciled=False)) is None
    result["L0_DC"]["nominal_replicates"]["G255"]["ir_1"]["cv_pooled"] = .016
    assert pilot.promote_dc_recipes(result) is None
    with pytest.raises(ValueError, match="offline"):
        pilot.run_pilot(tmp_path / "blocked", mode="live", confirm_live=True, light_chamber_id="lt-aeon-dlpv",
                        recipes=spec["recipes"], blocks=["L1"])


def test_dc_v1_screen_and_spent_sibling_limits(tmp_path):
    # A 23-second mock boot reproduces Run 2's 83-credit debit without reopening the real v1 reservation.
    parent = tmp_path / "mock_v2"
    pilot.run_pilot(parent, parent_dir=RUN1, blocks=["L0"], adapter=pilot.MockChamberAdapter(startup_s=23))
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    root = tmp_path / "dc_v1"
    assert cli.main(["--calibration-revision", DC_REVISION, "--blocks", "L0",
                     "--parent-dir", str(parent), "--out-dir", str(root),
                     "--global-budget-file", str(registry)]) == 0
    result = read(root)
    assert result["calibration_revision"] == DC_REVISION
    assert result["amendment_reason"] == read(DC_INTERRUPTED)["amendment_reason"]
    assert result["prior_reserved_credits"] == 200 and result["prior_wallet_spent"] == 117
    assert result["prior_refund_credits"] == 83 and result["generation_gross_ceiling"] == 800
    assert result["reserved_credits"] == 60 and result["global_gross_reserved"] == 260
    assert 117 < result["global_net_spent"] == 117 + result["wallet_delta"] <= 177
    assert result["L0_DC"]["validated_frames"] == {DC_A: 46, DC_B: 70}
    assert result["automatic_retries"] == 0 and result["l0_ready"] is False
    _check_dc_seal(root, 2)
    # A non-refunded sibling changes the wallet and leaves less than 60 net credits.
    guard = pilot.CreditGuard(calibration_revision=DC_RETRY_REVISION)
    with guard.locked(tmp_path / "retry", "dry-run", "mock-light-mk2", None, parent, registry):
        assert guard.lineage["prior_wallet_spent"] == result["global_net_spent"]
        assert guard.lineage["expected_wallet_before_generation"] == 883 - result["wallet_delta"]
        assert guard.available("L0") == 0


def test_dc_retry_live_arguments_only(monkeypatch):
    monkeypatch.chdir(ROOT.parent)
    assert cli.DC_REVISIONS == pilot.DC_REVISIONS == (DC_REVISION, DC_RETRY_REVISION, DC_RECOVERY_REVISION)
    args = cli.parse_args([
        "--mode", "live", "--calibration-revision", "L0-DC-v1.1", "--light-chamber-id", "lt-aeon-dlpv",
        "--credentials-file", "~/.config/causalchamber/credentials.ini", "--blocks", "L0",
        "--max-credits", "60", "--out-dir", "workflow/02_p0_pilot/live_lt_aeon_dlpv_dc_v1_1",
        "--parent-dir", "workflow/02_p0_pilot/live_lt_aeon_dlpv_v2", "--confirm-live",
    ])
    assert args.mode == "live" and args.confirm_live and args.calibration_revision == DC_RETRY_REVISION
    assert args.light_chamber_id == "lt-aeon-dlpv" and args.wind_chamber_id is None
    assert args.credentials_file == Path("~/.config/causalchamber/credentials.ini")
    assert args.blocks == ["L0"] and args.max_credits == 60 and not args.queue
    assert args.out_dir == Path("workflow/02_p0_pilot/live_lt_aeon_dlpv_dc_v1_1")
    assert args.parent_dir == Path("workflow/02_p0_pilot/live_lt_aeon_dlpv_v2")
    assert args.global_budget_file == RUN2.parent / pilot.GLOBAL_BUDGET_FILE


def test_dc_retry_cli_lineage_and_custody(tmp_path, monkeypatch):
    def live_hashes():
        files = [*RUN1.iterdir(), *RUN2.iterdir(), *DC_INTERRUPTED.iterdir(),
                 RUN2.parent / pilot.GLOBAL_BUDGET_FILE]
        return {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}

    before = live_hashes()
    original = _historical_dc_registry(monkeypatch)
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    retry = tmp_path / "live_lt_aeon_dlpv_dc_v1_1"
    registry.write_text(json.dumps(dict(original, mode="dry-run")))
    assert cli.main(["--calibration-revision", DC_RETRY_REVISION, "--blocks", "L0", "--mode", "dry-run",
                     "--parent-dir", str(RUN2), "--out-dir", str(retry), "--max-credits", "60",
                     "--light-chamber-id", "lt-aeon-dlpv", "--global-budget-file", str(registry)]) == 0
    assert live_hashes() == before
    state, result = read(retry, pilot.BUDGET_FILE), read(retry)
    expected = dict(
        calibration_revision=DC_RETRY_REVISION, prior_reserved_credits=260, prior_wallet_spent=117,
        prior_refund_credits=143, starting_wallet_credits=1000, expected_wallet_before_generation=883,
        generation_gross_ceiling=740, parent_manifest_sha256=before[RUN2 / "pilot_custody_manifest.json"],
        parent_session_ids=["a345df7e-5c32-4b58-bd13-4b04a309c4bb", "eb9c3710-d456-4b8c-add6-81cb8f90aa05"],
        amendment_reason="Authorized traceable retry after ETH Remote Lab server-side chamber reset LabError "
                         "on L0-DC-v1 session 01c5785d-73ce-4dc9-86a9-2728def43f90 "
                         "(full 60-credit refund, 0 net credits spent).",
        reserved_credits=60, global_gross_reserved=320, global_net_spent=117 + result["wallet_delta"],
        provider_reset_refunded_credits=60, effective_gross_reserved=260)
    assert all(state[k] == result[k] == v for k, v in expected.items())
    updated = read(tmp_path, registry.name)
    assert updated["global_gross_ceiling"] == updated["global_net_ceiling"] == 1000
    assert updated["global_gross_reserved"] == 320
    assert updated["global_net_spent"] == result["global_net_spent"] <= 177
    assert set(original["generations"]) == {str(RUN1), str(RUN2), str(DC_INTERRUPTED)}
    interrupted = read(DC_INTERRUPTED)
    assert interrupted["interruption"] == "LabError" and interrupted["wallet_reconciled"]
    assert interrupted["wallet_delta"] == 0 and interrupted["reserved_credits"] == 60
    assert {k: v for k, v in updated["generations"].items() if k != str(retry)} == original["generations"]
    assert updated["revision_blocks"] == {
        "L0-v2.1": {"L0": {str(RUN2): 110}}, DC_REVISION: {"L0": {str(DC_INTERRUPTED): 60}},
        DC_RETRY_REVISION: {"L0": {str(retry): 60}}}
    assert result["automatic_retries"] == result["credits_spent"] == 0
    assert result["caps"]["L0"] == 60 and pilot.CAPS["L0"] == 110
    assert list(result["blocks"]) == ["L0"] and result["wallet_reconciled"]
    assert len(result["blocks"]["L0"]["attempts"]) == 1
    assert (retry / "dc_plan.json").read_bytes() == (DC_INTERRUPTED / "dc_plan.json").read_bytes()
    assert [(e["label"], e["retries"]) for e in events(retry) if e["event"] == "dispatch"] == [
        (DC_A, 0), (DC_B, 0)]
    assert result["acquisition_status"] == result["L0_DC"]["acquisition_status"] == "complete"
    assert result["L0_DC"]["validated_frames"] == {DC_A: 46, DC_B: 70}
    assert result["L0_DC"]["screen_qualified"] and result["l0_ready"] is False
    assert not pilot._ready(result, "L0")
    inherited, historic = result["provenance_inherited"], read(RUN2)["L0"]
    assert historic["qualified"] is False and inherited["clock_valid"] is True
    assert inherited["parent_manifest_sha256"] == expected["parent_manifest_sha256"]
    assert inherited["parent_state_sha256"] == before[RUN2 / pilot.BUDGET_FILE]
    for key in ("cadence_s", "waits_s", "round_trip_s", "motion_overhead_s", "motion_s_per_deg"):
        assert inherited[key] == historic[key]
    assert next(e["credits"] for e in events(retry) if e["event"] == "preflight") == 883
    for root, count in ((RUN1, 6), (RUN2, 19), (DC_INTERRUPTED, 4)):
        digests = read(root, "pilot_custody_manifest.json")["sha256"]
        assert len(digests) == count
        for name, digest in digests.items():
            assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    _check_dc_seal(retry, 2)
    assert hashlib.sha256((retry / "pilot_calibration.json").read_bytes()).hexdigest() == (
        state["calibration_sha256"])
    report = (retry / "pilot_report.md").read_text()
    assert expected["amendment_reason"] in report
    assert "provider_reset_refunded_credits = 60" in report and "effective_gross_reserved = 260" in report
    assert all(name in report for name in (DC_RETRY_REVISION, "G255", "B224", "B254", "B255", "C255"))


def test_dc_rgb_order_geometry_and_every_raw_row(tmp_path):
    _run_dc(tmp_path)
    dispatches = [e for e in events(tmp_path) if e["event"] == "dispatch"]
    assert [e["label"] for e in dispatches] == [DC_A, DC_B]
    # Independent oracle for the serialized SDK commands and the two sealed CSVs.
    dark, green, cyan = (0, 0, 0), (0, 255, 0), (0, 255, 255)
    forward = [(dark, 1, 6)] + [(rgb, 1, 8) for rgb in (
        green, (0, 0, 224), (0, 0, 254), (0, 0, 255), cyan)]
    reverse = [(rgb, 0, 6) for rgb in (dark, cyan, (0, 0, 255), green)] + forward[::-1]
    fixed = dict(pilot.LED_OFF, diode_ir_3=2, t_ir_3=3, pol_1=0, pol_2=0, t_vis_3=3)
    settings = {}
    for i, (batch, plan, total) in enumerate(zip(dispatches, (forward, reverse), (46, 70), strict=True), 1):
        assert batch["retries"] == 0
        data = pd.read_csv(tmp_path / f"{i:04d}_L0.csv")
        assert len(data) == total
        commands = iter(batch["instructions"])
        offset = 0
        for rgb, diode, n in plan:
            changed, increasing = set(), False
            for command in commands:
                op, name, raw = command.split(",")
                if op == "MSR":
                    assert int(name) == n and float(raw) == 0
                    break
                assert op == "SET"
                value = float(raw)
                if name in pilot.RGB:
                    assert name not in changed
                    changed.add(name)
                    old = settings.get(name, 0)
                    if value < old:
                        assert not increasing, "Outgoing light must fall before incoming light rises"
                    if offset:
                        assert value != old
                    increasing |= value > old
                elif name in fixed:
                    assert value == fixed[name]
                settings[name] = value
            else:
                pytest.fail("Missing measurement command")
            expected = dict(fixed, diode_vis_3=diode, **dict(zip(pilot.RGB, rgb, strict=True)))
            assert settings == expected
            cell = data.iloc[offset:offset+n]
            assert all(cell[k].eq(v).all() for k, v in expected.items())
            offset += n
        assert not list(commands) and offset == total


@pytest.mark.parametrize("startup,custody,count", [
    (26.14, .05, 2), (27.08, .05, 2), (30., .05, 2), (35., .05, 1), (48., .05, 0),
    (30., 7., 1),  # Both initially fit, then saving A consumes B's margin.
])
def test_dc_admission_and_cleanup(tmp_path, startup, custody, count):
    result = _run_dc(tmp_path, startup_s=startup, request_latency_s=1.50,
                     pre_opening_s=2.6, custody_s=custody)
    attempt, = result["blocks"]["L0"]["attempts"]
    assert attempt["elapsed_s"] <= 60 and result["wallet_reconciled"]
    ledger = events(tmp_path)
    logged, = [e for e in ledger if e["event"] == "complete_plan_admission"]
    dc = result["L0_DC"]
    admission = dc["complete_plan_admission"]
    for k in ("remaining_s", "est_a", "est_b", "est_total", "fits_both", "fits_a"):
        assert logged[k] == admission[k]
    assert admission["remaining_s"] == pytest.approx(60 - 2.6 - startup)
    assert admission["est_total"] == pytest.approx(admission["est_a"] + admission["est_b"])
    assert admission["est_total"] == pytest.approx(17.52)
    assert admission["fits_both"] is (startup <= 30)
    assert admission["fits_a"] is (count > 0)
    if count:
        assert dc["submission_b_admission"]["fits_b"] is (count == 2)
    if count == 2:
        # Cleanup is reserved in full at admission. The mock releases after 0.1 s.
        assert attempt["elapsed_s"] + 6 == pytest.approx(26 + startup, abs=.2)
    assert [e["label"] for e in ledger if e["event"] == "dispatch"] == [DC_A, DC_B][:count]
    assert [e["rows"] for e in ledger if e["event"] == "received"] == [46, 70][:count]
    assert dc["acquisition_status"] == ("complete" if count == 2 else "partial")
    if count < 2:
        assert dc["reason"] and not dc["screen_qualified"]
        assert not (tmp_path / "0002_L0.csv").exists()
    if count == 1:
        assert len(dc["cells"]) == 6 and len(pd.read_csv(tmp_path / "0001_L0.csv")) == 46


@pytest.mark.parametrize("channel", pilot.OPTICAL_CHANNELS)
@pytest.mark.parametrize("label,recipe,row", [(DC_A, "C255", 38), (DC_B, "dark", 0)])
def test_dc_headroom_all_channels(tmp_path, channel, label, recipe, row):
    result = _run_dc(tmp_path, clip_on=label, clip_channel=channel, clip_recipe=recipe)
    dc = result["L0_DC"]
    assert dc["headroom_clipped"] and not dc["screen_qualified"] and not result["l0_ready"]
    assert dc["acquisition_status"] == ("partial" if label == DC_A else "complete")
    first = dc["headroom_violations"][0]
    assert (first["submission"], first["recipe"], first["channel"], first["value"], first["row"]) == (
        label, recipe, channel, 65535, row)
    assert [e["label"] for e in events(tmp_path) if e["event"] == "dispatch"] == (
        [DC_A] if label == DC_A else [DC_A, DC_B])


def test_dc_opening_dark_warmup_at_headroom_blocks_second_submission(tmp_path, monkeypatch):
    light = pilot._MockSession._light

    def at_limit(self, frame):
        light(self, frame)
        frame["vis_2"] = frame.vis_2.astype(float)
        frame.loc[1, "vis_2"] = .95 * 65535

    monkeypatch.setattr(pilot._MockSession, "_light", at_limit)
    dc = _run_dc(tmp_path)["L0_DC"]
    violation, = dc["headroom_violations"]
    assert (violation["recipe"], violation["row"], violation["value"]) == ("dark", 1, pilot.HEADROOM)
    assert dc["acquisition_status"] == "partial" and not (tmp_path / "0002_L0.csv").exists()


@pytest.mark.parametrize("label,n", [(DC_A, 46), (DC_B, 70)])
@pytest.mark.parametrize("fault", ["truncated", "wrong_rgb"])
def test_dc_bad_reply_sealed_without_retry(tmp_path, monkeypatch, label, n, fault):
    light = pilot._MockSession._light

    def corrupt(self, frame):
        light(self, frame)
        if self.owner.current_label == label:
            frame.loc[0, "red"] = 255

    if fault == "wrong_rgb":
        monkeypatch.setattr(pilot._MockSession, "_light", corrupt)
    result = _run_dc(tmp_path, incomplete_reply_on=label if fault == "truncated" else None)
    dc = result["L0_DC"]
    assert dc["acquisition_status"] == "partial" and not dc["screen_qualified"]
    assert len(dc.get("cells", [])) == (0 if label == DC_A else 6)
    replies = [e for e in events(tmp_path) if e["event"] == "received"]
    assert [e["label"] for e in replies] == ([DC_A] if label == DC_A else [DC_A, DC_B])
    raw = replies[-1]["raw"]
    assert len(pd.read_csv(tmp_path / raw)) == n - (fault == "truncated")
    assert hashlib.sha256((tmp_path / raw).read_bytes()).hexdigest() == (
        read(tmp_path, "pilot_custody_manifest.json")["sha256"][raw])


def _check_dc_seal(root, count):
    seal = read(root, "pilot_custody_manifest.json")
    assert seal["raw_frames"] == count
    assert seal["status"] == read(root)["status"]
    assert set(seal["sha256"]) == {
        "dc_plan.json", "events.jsonl", "pilot_report.md", "pilot_calibration.json",
        *(f"{i:04d}_L0.csv" for i in range(1, count + 1))}
    for name, digest in seal["sha256"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("label", [DC_A, DC_B])
@pytest.mark.parametrize("channel,row,value", [("vis_3", 8, -1), ("ir_1", 27, 1e200)])
def test_dc_adc_domain_rejects_after_raw_save(tmp_path, monkeypatch, label, channel, row, value):
    light = pilot._MockSession._light
    replies = []

    def corrupt(self, frame):
        light(self, frame)
        if self.owner.current_label == label:
            frame[channel] = frame[channel].astype(float)
            frame.loc[row, channel] = value
        replies.append(frame.to_csv(index=False).encode())

    monkeypatch.setattr(pilot._MockSession, "_light", corrupt)
    _run_dc(tmp_path)
    result = read(tmp_path)
    dc = result["L0_DC"]
    assert result["status"] == dc["acquisition_status"] == "partial"
    assert dc["reason"] == "Optical reading outside [0, 65535] ADC domain"
    assert dc["reason"] in (tmp_path / "pilot_report.md").read_text()
    assert dc["screen_qualified"] is False and result["l0_ready"] is False
    assert dc["validated_frames"] == ({} if label == DC_A else {DC_A: 46})
    assert len(dc["cells"]) == (0 if label == DC_A else 6)
    assert len(replies) == (1 if label == DC_A else 2)
    for i, raw in enumerate(replies, 1):
        assert (tmp_path / f"{i:04d}_L0.csv").read_bytes() == raw
    _check_dc_seal(tmp_path, len(replies))


@pytest.mark.parametrize("failure", ["statistics", "nonfinite", "report"])
def test_dc_analysis_failure_preserves_custody(tmp_path, monkeypatch, failure):
    if failure == "nonfinite":
        analyze = pilot.analyze_dc
        monkeypatch.setattr(pilot, "analyze_dc", lambda *args: dict(analyze(*args), invalid=math.inf))
    else:
        target = "analyze_dc" if failure == "statistics" else "dc_report"
        monkeypatch.setattr(pilot, target, Mock(side_effect=RuntimeWarning("overflow encountered in square")))
    _run_dc(tmp_path)
    result = read(tmp_path)
    dc = result["L0_DC"]
    assert result["status"] == "interrupted" and dc["acquisition_status"] == "complete"
    assert dc["validated_frames"] == {DC_A: 46, DC_B: 70}
    assert dc["screen_qualified"] is False and result["l0_ready"] is False
    assert ("ValueError" if failure == "nonfinite" else "RuntimeWarning") in dc["reason"]
    assert dc["reason"] in (tmp_path / "pilot_report.md").read_text()
    assert "calibration" not in read(tmp_path, pilot.BUDGET_FILE)
    index = read(tmp_path, pilot.GLOBAL_BUDGET_FILE)["revision_blocks"]
    assert index[DC_RETRY_REVISION]["L0"] == {str(tmp_path): 60}
    assert DC_RETRY_REVISION in (tmp_path / "pilot_report.md").read_text()
    _check_dc_seal(tmp_path, 2)


@pytest.mark.parametrize("outcome", ["complete", "partial", "interrupted"])
def test_dc_retry_locks_same_and_sibling_directories(tmp_path, outcome, monkeypatch):
    _historical_dc_registry(monkeypatch)
    first = tmp_path / "first"
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    args = dict(blocks=["L0"], max_credits=60, parent_dir=RUN2, global_budget_file=registry)
    adapter = pilot.MockChamberAdapter(incomplete_reply_on=DC_A if outcome == "partial" else None)
    with pytest.raises(pilot.BudgetStop, match="already been reserved"):
        pilot.run_pilot(tmp_path / "duplicate_v1", calibration_revision=DC_REVISION, adapter=adapter, **args)
    assert adapter.counter == 0
    args["calibration_revision"] = DC_RETRY_REVISION
    if outcome == "interrupted":
        adapter.session = Mock(side_effect=RuntimeError("chamber reset"))
        with pytest.raises(RuntimeError, match="chamber reset"):
            pilot.run_pilot(first, adapter=adapter, **args)
        adapter.session.assert_called_once()
        state = read(first, pilot.BUDGET_FILE)
        assert state["wallet_reconciled"] and state["wallet_delta"] == 0
        assert state["global_gross_reserved"] == 320 and state["global_net_spent"] == 117
        _check_dc_seal(first, 0)
    else:
        pilot.run_pilot(first, adapter=adapter, **args)
        assert adapter.counter == 1
    assert read(first)["acquisition_status"] == outcome
    before = registry.read_bytes()
    index = json.loads(before)["revision_blocks"]
    assert index[DC_REVISION]["L0"] == {str(DC_INTERRUPTED): 60}
    assert index[DC_RETRY_REVISION]["L0"] == {str(first): 60}
    adapter = pilot.MockChamberAdapter()
    for target in (first, tmp_path / "sibling"):
        with pytest.raises(pilot.BudgetStop, match="already been reserved"):
            pilot.run_pilot(target, adapter=adapter, **args)
        assert registry.read_bytes() == before and adapter.counter == 0
    assert not list(first.glob("run-*")) and not (tmp_path / "sibling" / pilot.BUDGET_FILE).exists()


@pytest.mark.parametrize("balance", [882, 884, 1000])
def test_dc_unexpected_wallet_before_opening(tmp_path, balance):
    adapter = pilot.MockChamberAdapter()
    adapter.balance = balance
    with pytest.raises(pilot.BudgetStop, match="wallet"):
        _run_dc(tmp_path, adapter)
    assert adapter.counter == 0 and not adapter.history
    assert not any(e["event"] == "opening" for e in events(tmp_path))
    assert read(tmp_path, pilot.BUDGET_FILE)["reserved_credits"] == 0


@pytest.mark.parametrize("last", [837, TimeoutError()])
def test_dc_final_wallet_failure_blocks_qualification(tmp_path, monkeypatch, last):
    adapter = pilot.MockChamberAdapter()
    monkeypatch.setattr(adapter, "wallet", Mock(side_effect=[883, 883, 838, last]))
    result = _run_dc(tmp_path, adapter)
    assert result["status"] == "interrupted" and not result["wallet_reconciled"]
    assert result["L0_DC"]["acquisition_status"] == "complete"
    assert result["L0_DC"]["screen_qualified"] is False and result["l0_ready"] is False
    assert "calibration" not in read(tmp_path, pilot.BUDGET_FILE)
    assert read(tmp_path, pilot.GLOBAL_BUDGET_FILE)["global_gross_reserved"] == 320


@pytest.mark.parametrize("revision", pilot.DC_REVISIONS)
@pytest.mark.parametrize("options", [
    *[dict(blocks=["L0", block]) for block in ("L1", "L2", "L3", "L4", "W0", "W1", "W2", "Reserve")],
    dict(blocks=["L0"], queue=True), dict(blocks=["L0"], wind_chamber_id="mock-wind"), dict(),
])
def test_dc_only_accepts_explicit_interactive_l0(tmp_path, options, revision):
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    with pytest.raises(ValueError, match="L0"):
        pilot.run_pilot(tmp_path, calibration_revision=revision, parent_dir=RUN2,
                        global_budget_file=registry, **options)
    args = ["--calibration-revision", revision, "--parent-dir", str(RUN2), "--out-dir",
            str(tmp_path), "--global-budget-file", str(registry)]
    if "blocks" in options:
        args += ["--blocks", ",".join(options["blocks"])]
    if options.get("queue"):
        args.append("--queue")
    if options.get("wind_chamber_id"):
        args += ["--wind-chamber-id", options["wind_chamber_id"]]
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2 and not list(tmp_path.iterdir())


def test_dc_statistics_match_fixed_csv_windows(tmp_path):
    _run_dc(tmp_path)
    screen = read(tmp_path)["L0_DC"]
    batches = {DC_A: pd.read_csv(tmp_path / "0001_L0.csv"), DC_B: pd.read_csv(tmp_path / "0002_L0.csv")}
    plan = read(tmp_path, "dc_plan.json")
    assert [plan[label]["frames"] for label in batches] == [46, 70]
    dark = screen["dark_baselines"]
    assert dark["nominal_opening"] == dark["nominal_closing"] == dark["nominal"]
    assert dark["nominal"]["vis_3"] == 4 and dark["reduced"]["vis_3"] == 12
    offsets = {DC_A: 0, DC_B: 0}
    assert len(screen["cells"]) == 16
    tails = {}
    for cell in screen["cells"]:
        label, recipe = cell["submission"], cell["recipe"]
        start = offsets[label]
        nominal = cell["mode"] == [1, 3]
        count = 8 if nominal and recipe != "dark" else 6
        stop = offsets[label] = start + count
        assert (cell["offset"], cell["settled_start"], cell["settled_stop"]) == (start, start+2, stop)
        assert set(cell["channels"]) == set(pilot.OPTICAL_CHANNELS)
        for ch, stats in cell["channels"].items():
            raw = batches[label][ch].iloc[start:stop].to_numpy()
            tail = raw[2:]
            tails[label, recipe, nominal, ch] = tail
            mean, sd = tail.mean(), tail.std(ddof=1)
            net = mean - dark["nominal" if nominal else "reduced"][ch]
            assert stats["raw_max"] == raw.max() and stats["settled_mean"] == pytest.approx(mean)
            assert stats["dark_corrected"] == pytest.approx(net) and stats["sd"] == pytest.approx(sd)
            assert stats["cv"] == pytest.approx(sd / mean)
            assert stats["sem_over_mean"] == pytest.approx(sd / math.sqrt(count-2) / mean)
            assert stats["dark_corrected_cv"] == (pytest.approx(sd / net) if net > 0 else None)
            first = stats["first_two_frames"]
            for i in (0, 1):
                assert first[f"row{i}"] == raw[i]
                assert first[f"row{i}_deficit_frac"] == pytest.approx(1 - raw[i] / mean)
            if np.ptp(tail[:-1]) and np.ptp(tail[1:]):
                assert stats["lag1_autocorr"] == pytest.approx(statistics.correlation(tail[:-1], tail[1:]))
            else:
                assert stats["lag1_autocorr"] is None
    assert offsets == {DC_A: 46, DC_B: 70}
    for recipe, channels in screen["nominal_replicates"].items():
        for ch, stats in channels.items():
            a, b = (tails[label, recipe, True, ch] for label in batches)
            mean = (a.mean() + b.mean()) / 2
            pooled = math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
            assert stats["cv_pooled"] == pytest.approx(pooled / mean)
            assert stats["relative_delta"] == pytest.approx(abs(a.mean() - b.mean()) / mean)
            lag = statistics.mean(statistics.correlation(v[:-1], v[1:]) for v in (a, b))
            assert stats["mean_within_cell_lag1_autocorr"] == pytest.approx(lag)


@pytest.mark.parametrize("drift", [False, True])
def test_dc_detector_gain_and_fixed_ir_reference(tmp_path, drift):
    screen = _run_dc(tmp_path, ir_drift=drift)["L0_DC"]
    gain = screen["detector_gain"]
    assert set(gain["alpha_by_recipe"]) == {"G255", "B255", "C255"}
    for recipe, alpha in gain["alpha_by_recipe"].items():
        nominal = screen["nominal_replicates"][recipe]["vis_3"]["settled_mean"]
        reduced = next(c["channels"]["vis_3"]["settled_mean"] for c in screen["cells"]
                       if c["recipe"] == recipe and c["mode"][0] == 0)
        assert alpha == pytest.approx((reduced - 12) / (nominal - 4))
        assert alpha == pytest.approx(.5, abs=.002)
        assert gain["ir_3_by_recipe"][recipe] == pytest.approx(1.12 if drift else 1., abs=.002)
    values = list(gain["alpha_by_recipe"].values())
    assert gain["alpha_median"] == statistics.median(values)
    assert gain["alpha_spread"] == max(values) - min(values)
    assert gain["spread_lt_0_05"] and gain["spread_lt_0_02"]
    assert gain["ir_3_invariant"] is (not drift)


@pytest.mark.parametrize("scale,decision", [
    (.005, "single_frame_m1"), (.022, "single_frame_stronger_L2"), (.045, "evaluate_m4_m6"),
    (.065, "evaluate_m6_m9"), (.09, "reconsider_recipe"),
])
def test_dc_blue_switching_and_prospective_averaging(tmp_path, scale, decision):
    screen = _run_dc(tmp_path, dc_255_noise_scale=scale)["L0_DC"]
    assert set(screen["operating_mode"]) == {"all", "B255"}
    for mode in screen["operating_mode"].values():
        assert mode["max_settled_cv"] == pytest.approx(scale, abs=.001)
        assert mode["recommendation"] == decision and mode["replicates_agree"]
    assert set(screen["switching_contrast"]) == {"vis_3", "ir_3", "vis_1", "ir_1"}
    for ratios in screen["switching_contrast"].values():
        assert ratios["mean_B255_over_B254"] == pytest.approx(1.004, abs=.002)
        assert ratios["mean_B254_over_B224"] == pytest.approx(1.14, abs=.005)
        for control in ("B224", "B254"):
            assert ratios[f"cv_B255_over_{control}"] == pytest.approx(scale / .045, abs=.04)
    table = screen["prospective_averaging_table"]
    assert set(table) == {"G255", "B224", "B254", "B255", "C255"}
    for recipe, values in table.items():
        cv = max(s["cv_pooled"] for s in screen["nominal_replicates"][recipe].values())
        assert values == pytest.approx({str(m): cv / math.sqrt(m) for m in (1, 4, 6, 9)})


def test_dc_discordant_replicate_blocks_screen_but_b255_is_independent(tmp_path, monkeypatch):
    light = pilot._MockSession._light

    def drift(self, frame):
        light(self, frame)
        if self.owner.current_label == DC_B:
            frame.loc[56:63, "vis_3"] += 30  # Reversed nominal green only.

    monkeypatch.setattr(pilot._MockSession, "_light", drift)
    dc = _run_dc(tmp_path)["L0_DC"]
    assert dc["acquisition_status"] == "complete" and not dc["screen_qualified"]
    assert not dc["replicates_agree"] and not dc["operating_mode"]["all"]["replicates_agree"]
    assert dc["operating_mode"]["all"]["recommendation"] != "single_frame_m1"
    assert dc["operating_mode"]["B255"]["recommendation"] == "single_frame_m1"


@pytest.mark.parametrize("stuck", ["all", "G255", "B255", "C255"])
def test_dc_dark_baseline_cannot_recommend_single_frame(tmp_path, monkeypatch, stuck):
    light = pilot._MockSession._light

    def stuck_at_dark(self, frame):
        light(self, frame)
        if stuck == "all":
            frame[pilot.OPTICAL_CHANNELS] = 4
        elif self.owner.current_label == DC_B:
            # A single reduced cell at dark gives a finite zero gain despite good nominal replicates.
            rgb = frame[list(pilot.RGB)].eq(list(pilot.DC_RECIPES[stuck])).all(axis=1)
            frame.loc[rgb & frame.diode_vis_3.eq(0), "vis_3"] = 12

    monkeypatch.setattr(pilot._MockSession, "_light", stuck_at_dark)
    result = _run_dc(tmp_path)
    dc = result["L0_DC"]
    assert dc["acquisition_status"] == "complete" and dc["replicates_agree"]
    assert not dc["headroom_clipped"] and result["wallet_reconciled"]
    assert dc["usable_signal"] is False and dc["screen_qualified"] is False
    assert result["l0_ready"] is False
    gain = dc["detector_gain"]["alpha_by_recipe"]
    if stuck == "all":
        assert all(alpha is None for alpha in gain.values())
    else:
        assert gain[stuck] == 0
    assert all(m["recommendation"] == "reconsider_recipe" for m in dc["operating_mode"].values())


def test_dc_first_dark_clip_survives_truncation(tmp_path):
    dc = _run_dc(tmp_path, clip_channel="vis_2", clip_recipe="dark", incomplete_reply_on=DC_A)["L0_DC"]
    assert dc["headroom_clipped"] and dc["headroom_violations"][0]["row"] == 0
    assert not dc["cells"] and dc["acquisition_status"] == "partial"
    assert not (tmp_path / "0002_L0.csv").exists()


@pytest.mark.parametrize("fault", ["diode_vis_3", "t_ir_3", "pol_1", "led_1_ir", "missing", "nan"])
def test_dc_corrupted_gain_geometry_or_channel_never_qualifies(tmp_path, monkeypatch, fault):
    light = pilot._MockSession._light

    def corrupt(self, frame):
        light(self, frame)
        if self.owner.current_label == DC_B:
            if fault == "missing":
                frame.pop("ir_3")
            elif fault == "nan":
                frame.loc[0, "ir_1"] = np.nan
            else:
                frame.loc[0, fault] += 1

    monkeypatch.setattr(pilot._MockSession, "_light", corrupt)
    dc = _run_dc(tmp_path)["L0_DC"]
    assert dc["acquisition_status"] == "partial" and not dc["screen_qualified"]
    assert len(dc["cells"]) == 6 and (tmp_path / "0002_L0.csv").is_file()


@pytest.mark.parametrize("revision,prior_cap", [
    (DC_REVISION, 200), (DC_RETRY_REVISION, 260), (DC_RECOVERY_REVISION, 320)])
def test_dc_guard_caps_and_gen1_fallback(tmp_path, revision, prior_cap):
    with pytest.raises(ValueError, match="revision"):
        pilot.CreditGuard(calibration_revision="unregistered")
    assert pilot.CreditGuard(59, calibration_revision=revision).available("L0") == 0
    qualified = dict(qualified=True, clock_valid=True, levels=[128, 160, 192], selected_spectrum="white")
    assert not pilot._ready(dict(calibration_revision=revision, L0=qualified), "L0")
    guard = pilot.CreditGuard(calibration_revision=revision)
    with guard.locked(tmp_path, "dry-run", "light", None, RUN1, tmp_path / pilot.GLOBAL_BUDGET_FILE):
        assert guard.lineage["prior_reserved_credits"] == 90
        assert guard.lineage["prior_wallet_spent"] == 34
        assert guard.limit("L0") == guard.available("L0") == 60
        for block in set(pilot.CAPS) - {"L0"}:
            assert guard.limit(block) == guard.available(block) == 0
            with pytest.raises(pilot.BudgetStop):
                guard.commit(block, 60)
        for n, queue in ((59, False), (61, False), (60, True)):
            with pytest.raises(pilot.BudgetStop):
                guard.commit("L0", n, queue=queue)
        guard.commit("L0", 60)
        assert guard.available("L0") == 0
    for gross, net in ((prior_cap + 1, 117), (prior_cap, 118)):
        guard = pilot.CreditGuard(calibration_revision=revision)
        guard.other_gross, guard.other_net = gross, net
        with pytest.raises(pilot.BudgetStop):
            guard.commit("L0", 60)


def test_dc_rejects_rewritten_run2_manifest_before_import(tmp_path):
    # Change both the data and its digest on a disposable copy.
    parent = shutil.copytree(RUN2, tmp_path / "parent")
    seal = read(parent, "pilot_custody_manifest.json")
    (parent / "0001_L0.csv").write_bytes(b"changed")
    seal["sha256"]["0001_L0.csv"] = hashlib.sha256(b"changed").hexdigest()
    (parent / "pilot_custody_manifest.json").write_text(json.dumps(seal))
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    with pytest.raises(ValueError, match="manifest digest"):
        pilot.run_pilot(tmp_path / "child", blocks=["L0"], calibration_revision=DC_REVISION,
                        parent_dir=parent, global_budget_file=registry)
    assert not registry.exists()


@pytest.mark.parametrize("archive,key", [
    (RUN1, "state_sha256"), (RUN1, "manifest_sha256"), (RUN2, "state_sha256"), (RUN2, "manifest_sha256"),
    (DC_INTERRUPTED, "state_sha256"),
])
def test_dc_rechecks_ancestry_before_reserving(tmp_path, archive, key, monkeypatch):
    # Initialize an isolated ledger without a reservation, then corrupt only its copy.
    _historical_dc_registry(monkeypatch)
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    guard = pilot.CreditGuard(calibration_revision=DC_RETRY_REVISION)
    with guard.locked(tmp_path, "dry-run", "mock-light-mk2", None, RUN2, registry):
        guard.persist()
    data = read(tmp_path, registry.name)
    data["generations"][str(archive)][key] = "0" * 64
    registry.write_text(json.dumps(data))
    adapter = pilot.MockChamberAdapter()
    with pytest.raises(ValueError, match="history|manifest"):
        _run_dc(tmp_path, adapter)
    assert adapter.counter == 0 and not (tmp_path / "events.jsonl").exists()


@pytest.mark.parametrize("controls", [dict(startup_s=65), dict(request_latency_s=100), dict(custody_s=80)])
def test_dc_stalls_respect_cleanup_deadline(tmp_path, controls):
    result = _run_dc(tmp_path, pre_opening_s=2.6, **controls)
    assert result["acquisition_status"] == "partial" and not result["L0_DC"]["screen_qualified"]
    assert result["blocks"]["L0"]["attempts"][0]["elapsed_s"] <= 60
    assert not (tmp_path / "0002_L0.csv").exists()


def test_dc_closing_dark_revises_nominal_only(tmp_path, monkeypatch):
    light = pilot._MockSession._light

    def shifted_close(self, frame):
        light(self, frame)
        if self.owner.current_label == DC_B:
            frame.loc[64:65, "vis_3"] = 100  # Excluded first two rows.
            frame.loc[66:69, "vis_3"] = 8

    monkeypatch.setattr(pilot._MockSession, "_light", shifted_close)
    dc = _run_dc(tmp_path)["L0_DC"]
    dark = dc["dark_baselines"]
    assert dark["nominal_opening"]["vis_3"] == 4 and dark["nominal_closing"]["vis_3"] == 8
    assert dark["nominal"]["vis_3"] == 6 and dark["reduced"]["vis_3"] == 12
    for cell in dc["cells"]:
        v = cell["channels"]["vis_3"]
        assert v["dark_corrected"] == v["settled_mean"] - (6 if cell["mode"][0] else 12)


def test_dc_exact_headroom_in_unsettled_opening_dark(tmp_path, monkeypatch):
    light = pilot._MockSession._light

    def clip(self, frame):
        light(self, frame)
        frame["ir_1"] = frame.ir_1.astype(float)
        frame.loc[1, "ir_1"] = pilot.HEADROOM

    monkeypatch.setattr(pilot._MockSession, "_light", clip)
    dc = _run_dc(tmp_path)["L0_DC"]
    violation, = dc["headroom_violations"]
    assert violation["value"] == pilot.HEADROOM and violation["row"] == 1
    assert dc["validated_frames"] == {DC_A: 46} and dc["headroom_clipped"]
    assert not dc["screen_qualified"] and dc["acquisition_status"] == "partial"


def _pre_recovery_dc_registry(monkeypatch):
    """Replay the 320-credit 4-generation snapshot before live L0-DC-v1.2 completed."""
    source = RUN2.parent / pilot.GLOBAL_BUDGET_FILE
    read_registry = pilot._read_registry
    original = read_registry(source, "live")
    paths = (RUN1, RUN2, DC_INTERRUPTED, DC_RETRY_INTERRUPTED)
    entries = {str(path): original["generations"][str(path)] for path in paths}
    revs = (pilot.CALIBRATION_REVISION, DC_REVISION, DC_RETRY_REVISION)
    index = {rev: original["revision_blocks"][rev] for rev in revs}
    snapshot = dict(original, generations=entries, revision_blocks=index,
                    global_gross_reserved=sum(entry["reserved_credits"] for entry in entries.values()),
                    global_net_spent=sum(entry["wallet_delta"] for entry in entries.values()))
    assert snapshot["global_gross_reserved"] == 320 and snapshot["global_net_spent"] == 117

    def read_snapshot(path, mode):
        if path == source and mode == "live":
            return json.loads(json.dumps(snapshot))
        return read_registry(path, mode)

    monkeypatch.setattr(pilot, "_read_registry", read_snapshot)
    return snapshot


def test_provider_reset_audit_of_current_registry_preserves_both_locks(tmp_path, monkeypatch):
    source = RUN2.parent / pilot.GLOBAL_BUDGET_FILE
    files = [source, *(p for root in (RUN1, RUN2, DC_INTERRUPTED, DC_RETRY_INTERRUPTED)
                       for p in root.iterdir())]
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    snapshot = _pre_recovery_dc_registry(monkeypatch)
    registry = tmp_path / source.name
    registry.write_text(pilot._encode(dict(snapshot, mode="dry-run"), 2))
    isolated = registry.read_bytes()
    assert pilot.DC_GROSS_CEILINGS == {DC_REVISION: 260, DC_RETRY_REVISION: 320, DC_RECOVERY_REVISION: 380}
    for revision in (DC_REVISION, DC_RETRY_REVISION):
        guard = pilot.CreditGuard(calibration_revision=revision)
        root = tmp_path / revision
        with guard.locked(root, "dry-run", "mock-light-mk2", None, RUN2, registry):
            assert guard.totals() == dict(global_gross_reserved=320, global_net_spent=117,
                                          provider_reset_refunded_credits=120, effective_gross_reserved=200)
            assert guard.provider_reset_refunded_credits == 120 and guard.effective_gross_reserved == 200
            assert guard.l0_reserved() and guard.available("L0") == 0
            with pytest.raises(pilot.BudgetStop, match="already been reserved"):
                guard.commit("L0", 60)
        adapter = pilot.MockChamberAdapter()
        with pytest.raises(pilot.BudgetStop, match="already been reserved"):
            pilot.run_pilot(root, blocks=["L0"], calibration_revision=revision, adapter=adapter,
                            parent_dir=RUN2, global_budget_file=registry)
        assert not adapter.counter and not list(root.iterdir())
        assert registry.read_bytes() == isolated
    root = tmp_path / DC_RECOVERY_REVISION
    args = dict(blocks=["L0"], calibration_revision=DC_RECOVERY_REVISION,
                parent_dir=RUN2, global_budget_file=registry)
    result = pilot.run_pilot(root, **args)
    assert result["status"] == "complete" and result["reserved_credits"] == 60
    assert result["global_gross_reserved"] == 380 and result["global_net_spent"] <= 177
    assert result["effective_gross_reserved"] == 260 and result["provider_reset_refunded_credits"] == 120
    assert result["automatic_retries"] == result["credits_spent"] == 0 and not result["l0_ready"]
    assert result["design"]["cleanup_margin_s"] == 6 and result["dc_net_ceiling"] == 177
    assert result["L0_DC"]["validated_frames"] == {DC_A: 46, DC_B: 70}
    assert (root / "dc_plan.json").read_bytes() == (DC_RETRY_INTERRUPTED / "dc_plan.json").read_bytes()
    for text in (*pilot.DC_RESET_SESSIONS, "5.05 s", "LabError", "+60", "0 net", "confirmed provider recovery"):
        assert text in result["amendment_reason"]
    _check_dc_seal(root, 2)
    after = registry.read_bytes()
    assert json.loads(after)["mode"] == "dry-run"
    for target in (root, tmp_path / "sibling"):
        with pytest.raises(pilot.BudgetStop, match="already been reserved"):
            pilot.run_pilot(target, **args)
        assert registry.read_bytes() == after
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


@pytest.mark.parametrize("gross,net", [(1000, 117), (320, 1000)])
def test_each_global_limit_independently_blocks_reservation(gross, net):
    guard = pilot.CreditGuard()
    guard.other_gross, guard.other_net = gross, net
    assert guard.available("L1") == 0
    with pytest.raises(pilot.BudgetStop):
        guard.commit("L1", 1)


def _refund_rows(session, amount):
    return [dict(session_id=session, kind="reconciliation", amount=amount, note="error while resetting chamber"),
            dict(session_id=session, kind="charge", amount=-amount)]


def test_reset_requires_a_unique_fresh_full_transaction_pair():
    pair = _refund_rows("new", 60)
    prior = [dict(session_id=f"existing-{i}") for i in range(10)]
    assert pilot._reset_pair(prior, pair + prior[:8], 60)["session_id"] == "new"
    refund, charge = pair
    for changes in ([], [refund], [charge], pair * 2, [dict(refund, amount=59), charge],
                    [dict(refund, session_id="other"), charge], [dict(refund, note="early release"), charge],
                    [refund, dict(charge, kind="payment")], _refund_rows("existing-0", 60)):
        assert pilot._reset_pair(prior, changes + prior, 60) is None
    assert pilot._reset_pair(pair, pair, 60) is None


def test_provider_reset_pair_counted_once_across_sealed_generations(tmp_path):
    class LabError(RuntimeError):
        pass

    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    for folder in ("first", "duplicate"):
        adapter = pilot.MockChamberAdapter()

        def fail_opening(chamber_id, config, duration):
            adapter.history.extend(_refund_rows("same-session", duration))
            raise LabError()

        adapter.session = fail_opening
        with pytest.raises(LabError):
            pilot.run_pilot(tmp_path / folder, blocks=["W0"], adapter=adapter, global_budget_file=registry)
        immediate = read(tmp_path / folder)
        assert immediate["provider_reset_refunded_credits"] == 100
        assert immediate["effective_gross_reserved"] == (0 if folder == "first" else 100)
    guard = pilot.CreditGuard()
    with guard.locked(tmp_path / "audit", "dry-run", "light", None, global_budget_file=registry):
        assert guard.totals() == dict(global_gross_reserved=200, provider_reset_refunded_credits=100,
                                      effective_gross_reserved=100, global_net_spent=0)


def test_recovery_gate_precedes_login_and_is_sealed_with_verified_reset(tmp_path, monkeypatch):
    class LabError(RuntimeError):
        pass

    root, registry = tmp_path / "new", tmp_path / pilot.GLOBAL_BUDGET_FILE
    args = ["--mode", "live", "--blocks", "L0", "--light-chamber-id", "lt-aeon-dlpv", "--confirm-live",
            "--calibration-revision", DC_RECOVERY_REVISION, "--out-dir", str(root), "--parent-dir", str(RUN2),
            "--global-budget-file", str(registry)]
    for extra in ([], ["--provider-recovery-note", "   "]):
        with pytest.raises(SystemExit):
            cli.parse_args(args + extra)
    with pytest.raises(ValueError, match="provider-recovery-note"):
        pilot.run_pilot(root, mode="live", confirm_live=True, light_chamber_id="lt-aeon-dlpv",
                        blocks=["L0"], calibration_revision=DC_RECOVERY_REVISION,
                        parent_dir=RUN2, global_budget_file=registry, provider_recovery_note=" ")
    assert not list(tmp_path.iterdir())
    # Redirect the sealed parent pointer only in memory. All locks, mock
    # reservations, interrupted custody and wallet writes use the private copy.
    source = RUN2.parent / registry.name
    snapshot = _pre_recovery_dc_registry(monkeypatch)
    registry.write_text(pilot._encode(snapshot, 2))
    lineage = pilot._parent_lineage

    def local_parent(parent, mode, path, *, dc):
        assert path == registry
        fields, calibration = lineage(parent, mode, source, dc=dc)
        return fields, dict(calibration, global_budget_file=str(registry))

    monkeypatch.setattr(pilot, "_parent_lineage", local_parent)
    virtual = pilot.MockChamberAdapter()
    virtual.balance = 883
    monkeypatch.setattr(pilot, "LiveChamberAdapter", lambda _: virtual)

    def reset(chamber_id, config, duration):
        virtual.history.extend(_refund_rows("new-session", duration))
        raise LabError()

    virtual.session = reset
    note = "Offline test only, ETH confirmed successful reset after remediation"
    assert cli.main(args + ["--provider-recovery-note", note]) == 1
    sealed = read(root)
    assert sealed["provider_recovery_note"] == events(root)[0]["provider_recovery_note"] == note
    assert sealed["interruption"] == "LabError" and sealed["wallet_delta"] == 0
    evidence = sealed["provider_reset_evidence"]
    assert evidence["session_id"] == "new-session"
    assert [evidence[key]["amount"] for key in ("charge", "refund")] == [-60, 60]
    for checkpoint in (sealed, read(root, pilot.BUDGET_FILE)):
        assert checkpoint["global_gross_reserved"] == 380 and checkpoint["global_net_spent"] == 117
        assert checkpoint["provider_reset_refunded_credits"] == 180
        assert checkpoint["effective_gross_reserved"] == 200
    report = (root / "pilot_report.md").read_text()
    assert "Global gross reserved = 380" in report
    assert "provider_reset_refunded_credits = 180" in report
    assert "effective_gross_reserved = 200" in report
    assert len([e for e in events(root) if e["event"] == "opening"]) == 1
    _check_dc_seal(root, 0)
    guard = pilot.CreditGuard()
    with guard.locked(tmp_path / "audit", "live", "lt-aeon-dlpv", None, global_budget_file=registry):
        assert guard.provider_reset_refunded_credits == 180
        assert guard.effective_gross_reserved == 200


@pytest.mark.parametrize("failure", ["pre_debit", "client", "reset"])
def test_provider_reset_seal_and_strict_global_ceiling(tmp_path, failure):
    class LabError(RuntimeError):
        pass

    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    root = tmp_path / "interrupted"
    adapter = pilot.MockChamberAdapter()
    def fail_opening(*args):
        if failure != "pre_debit":
            adapter.history.extend(_refund_rows("reset-session", 110))
        raise RuntimeError() if failure == "client" else LabError()

    adapter.session = fail_opening
    with pytest.raises(RuntimeError):
        pilot.run_pilot(root, blocks=["L0"], adapter=adapter, global_budget_file=registry)
    state = read(root, pilot.BUDGET_FILE)
    reset = failure == "reset"
    assert ("provider_reset_evidence" in read(root)) == reset
    assert state["provider_reset_refunded_credits"] == (110 if reset else 0)
    assert state["effective_gross_reserved"] == (0 if reset else 110)
    assert "calibration" not in state and state["wallet_reconciled"] and state["wallet_delta"] == 0
    seal = root / "pilot_custody_manifest.json"
    assert hashlib.sha256(seal.read_bytes()).hexdigest() == state["interrupted_manifest_sha256"]
    guard = pilot.CreditGuard()
    with guard.locked(tmp_path / "sibling", "dry-run", "light", None, global_budget_file=registry):
        assert guard.totals()["provider_reset_refunded_credits"] == (110 if reset else 0)
        for block in ("L1", "L2", "L3", "L4", "W0", "W1", "W2"):
            guard.commit(block, pilot.CAPS[block])
        assert guard.available("Reserve") == 80
        guard.commit("Reserve", 80)
        assert guard.totals()["global_gross_reserved"] == pilot.GLOBAL_CEILING == 1000
        assert guard.totals()["effective_gross_reserved"] == (890 if reset else 1000)
        with pytest.raises(pilot.BudgetStop):
            guard.commit("Reserve", 1)
    # An edited calibration cannot qualify, even if someone also rewrites the manifest.
    calibration = root / "pilot_calibration.json"
    calibration.write_text(json.dumps(dict(read(root), interruption="LabError")))
    with pytest.raises(ValueError, match="custody digest"):
        with pilot.CreditGuard().locked(tmp_path / "audit", "dry-run", "light", None, global_budget_file=registry):
            pytest.fail("Accepted a changed calibration")
    digests = read(root, seal.name)
    digests["sha256"][calibration.name] = hashlib.sha256(calibration.read_bytes()).hexdigest()
    seal.write_text(json.dumps(digests))
    with pytest.raises(ValueError, match="manifest digest"):
        with pilot.CreditGuard().locked(tmp_path / "audit", "dry-run", "light", None, global_budget_file=registry):
            pytest.fail("Accepted a rewritten manifest")


# Turn-6 Pre-L1 Release Regression Suite (R15-R21)

DC_COMPLETED = RUN1.with_name("live_lt_aeon_dlpv_dc_v1_2")
C3_V1_SEALED = RUN1.with_name("live_lt_aeon_dlpv_c3_v1")
C3_V2_SEALED = RUN1.with_name("live_lt_aeon_dlpv_c3_v2")
C3_V3_SEALED = RUN1.with_name("live_lt_aeon_dlpv_c3_v3")
C3_V4_SEALED = RUN1.with_name("live_lt_aeon_dlpv_c3_v4")
L1_CERT_FILE = RUN1.parent / "certificates/c3_v1_l1_cert_v1.json"
L2_CERT_FILE = RUN1.parent / "certificates/c3_v2_l2_cert_v1.json"
TRANSFER_CERT_FILE = RUN1.parent / "certificates/c3_v3_l2_transfer_cert_v1.json"
C3_REVISION = "C3-v1"
C3_L2_REVISION = "C3-v2"
C3_L3_REVISION = "C3-v3"
C3_V4_REVISION = "C3-v4"
C3_PROFILE = "c3_lt_aeon_dlpv"


def _live_campaign_hashes():
    source = RUN2.parent / pilot.GLOBAL_BUDGET_FILE
    sealed_roots = [
        root for root in (
            RUN1, RUN2, DC_INTERRUPTED, DC_RETRY_INTERRUPTED, DC_COMPLETED,
            C3_V1_SEALED, C3_V2_SEALED, C3_V3_SEALED, C3_V4_SEALED,
            RUN1.with_name("live_lt_aeon_dlpv_c3_v5"),
        )
        if root.is_dir()
    ]
    files = [
        source,
        *([L1_CERT_FILE] if L1_CERT_FILE.is_file() else []),
        *([L2_CERT_FILE] if L2_CERT_FILE.is_file() else []),
        *([TRANSFER_CERT_FILE] if TRANSFER_CERT_FILE.is_file() else []),
        *(p for root in sealed_roots for p in root.iterdir()),
    ]
    return {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def _pre_c3_v1_registry(monkeypatch, target=None, *, mode="dry-run"):
    """Replay the 380-credit pre-C3-v1 snapshot for historical Turn-6 mock tests."""
    source = RUN2.parent / pilot.GLOBAL_BUDGET_FILE
    read_registry = getattr(pilot._read_registry, "_orig_fn", pilot._read_registry)
    original = read_registry(source, "live")
    pre_gens = (RUN1, RUN2, DC_INTERRUPTED, DC_RETRY_INTERRUPTED, DC_COMPLETED)
    entries = {
        str(path): {k: v for k, v in original["generations"][str(path)].items()
                    if not (path == DC_COMPLETED and k == "manifest_sha256")}
        for path in pre_gens
    }
    pre_revs = (pilot.CALIBRATION_REVISION, *pilot.DC_REVISIONS)
    index = {rev: original["revision_blocks"][rev] for rev in pre_revs}
    snapshot = dict(
        original,
        generations=entries,
        revision_blocks=index,
        global_gross_reserved=sum(entry["reserved_credits"] for entry in entries.values()),
        global_net_spent=sum(entry["wallet_delta"] for entry in entries.values()),
    )
    assert snapshot["global_gross_reserved"] == 380 and snapshot["global_net_spent"] == 160

    def read_snapshot(path, req_mode):
        if Path(path).resolve() == source.resolve() and req_mode == "live":
            return json.loads(json.dumps(snapshot))
        return read_registry(path, req_mode)

    read_snapshot._orig_fn = read_registry
    monkeypatch.setattr(pilot, "_read_registry", read_snapshot)
    if target is not None:
        out_data = dict(json.loads(json.dumps(snapshot)), mode=mode)
        Path(target).write_text(pilot._encode(out_data, 2))
    return snapshot


def _reseal_copy(directory):
    """Recompute SHA-256 manifest and state digest on a disposable tmp_path copy."""
    manifest_path = directory / "pilot_custody_manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    for name in list(manifest["sha256"]):
        manifest["sha256"][name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
    manifest_bytes = pilot._encode(manifest, 2).encode()
    manifest_path.write_bytes(manifest_bytes)
    state_path = directory / pilot.BUDGET_FILE
    state = json.loads(state_path.read_bytes())
    if "calibration" in state:
        state["calibration_sha256"] = manifest["sha256"]["pilot_calibration.json"]
    state_bytes = pilot._encode(state, 2).encode()
    state_path.write_bytes(state_bytes)
    return hashlib.sha256(manifest_bytes).hexdigest(), hashlib.sha256(state_bytes).hexdigest()


def _isolated_c3_live_env(tmp_path, monkeypatch, *, balance=840, cv=.003):
    """Stub live transport against an isolated tmp_path copy of pre-C3-v1 pilot_global_budget.json."""
    source = RUN2.parent / pilot.GLOBAL_BUDGET_FILE
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    _pre_c3_v1_registry(monkeypatch, registry, mode="live")
    lineage_fn = getattr(pilot._parent_lineage, "_orig_fn", pilot._parent_lineage)

    def local_parent(parent, mode, path, *, dc=False, **kwargs):
        assert Path(path).resolve().is_relative_to(tmp_path.resolve())
        fields, calibration = lineage_fn(parent, mode, source, dc=dc, **kwargs)
        return fields, dict(calibration, global_budget_file=str(path))

    local_parent._orig_fn = lineage_fn
    monkeypatch.setattr(pilot, "_parent_lineage", local_parent)
    virtual = pilot.MockChamberAdapter(
        hardware_profile=RUN2_PROFILE, cv=cv, request_latency_s=1.5,
    )
    virtual.balance = balance
    monkeypatch.setattr(pilot, "LiveChamberAdapter", lambda _: virtual)
    return registry, virtual


def test_turn6_r16_historical_v1_preserved_and_v1_1_promotion_rules():
    before = _live_campaign_hashes()
    run2_cal = read(RUN2)
    dc_cal = read(DC_COMPLETED)
    assert run2_cal["L0"]["qualified"] is False
    assert dc_cal["l0_ready"] is False
    assert dc_cal["operating_contract"]["recipe_promotion_contract"]["candidate"] is None
    # Historical DC-RGB-v1 contract must continue returning None on sealed L0-DC-v1.2.
    assert pilot.promote_dc_recipes(dc_cal) is None

    promo = pilot.promote_dc_recipes_v1_1(dc_cal)
    assert promo is not None
    assert promo["version"] == "DC-RGB-v1.1"
    assert promo["source_revision"] == DC_RECOVERY_REVISION
    assert promo["recipes"] == ["G255", "B255", "C255"]
    assert promo["frames_per_observation"] == 1
    assert promo["discard_frames_per_change"] == 0
    assert promo["settling_wait_ms"] == 0
    assert .015 < promo["g255_vis_3_cv_pooled"] <= .020
    assert promo["max_other_17_cv_pooled"] <= .015
    assert promo["max_replicate_delta"] <= .03
    assert promo["alpha_spread"] < .02
    assert promo["max_ir_3_deviation"] <= .03
    assert promo["authorized_blocks"] == ["L1"]

    # Uniform m=1, discard=0, wait=0 are strictly required.
    assert pilot.promote_dc_recipes_v1_1(dc_cal, frames_per_observation=4) is None
    assert pilot.promote_dc_recipes_v1_1(dc_cal, discard_frames=1) is None
    assert pilot.promote_dc_recipes_v1_1(dc_cal, settling_wait_ms=10) is None

    # G255 vis_3 > 2.0% is rejected, and ANY of the other 17 channels > 1.5% is rejected
    # (proving the 2% exception is not relaxed across all sensors).
    bad_g255 = json.loads(json.dumps(dc_cal))
    bad_g255["L0_DC"]["nominal_replicates"]["G255"]["vis_3"]["cv_pooled"] = .0201
    assert pilot.promote_dc_recipes_v1_1(bad_g255) is None

    for recipe, ch in (("B255", "vis_3"), ("C255", "vis_3"), ("G255", "ir_3"), ("B255", "ir_1")):
        bad_other = json.loads(json.dumps(dc_cal))
        bad_other["L0_DC"]["nominal_replicates"][recipe][ch]["cv_pooled"] = .0151
        assert pilot.promote_dc_recipes_v1_1(bad_other) is None

    bad_delta = json.loads(json.dumps(dc_cal))
    bad_delta["L0_DC"]["nominal_replicates"]["B255"]["vis_3"]["relative_delta"] = .0301
    assert pilot.promote_dc_recipes_v1_1(bad_delta) is None

    bad_spread = json.loads(json.dumps(dc_cal))
    bad_spread["L0_DC"]["detector_gain"]["alpha_spread"] = .0201
    assert pilot.promote_dc_recipes_v1_1(bad_spread) is None

    bad_ir = json.loads(json.dumps(dc_cal))
    bad_ir["L0_DC"]["detector_gain"]["ir_3_by_recipe"]["B255"] = 1.0301
    assert pilot.promote_dc_recipes_v1_1(bad_ir) is None

    bad_frames = json.loads(json.dumps(dc_cal))
    bad_frames["L0_DC"]["validated_frames"][DC_A] = 45
    assert pilot.promote_dc_recipes_v1_1(bad_frames) is None

    bad_clip = json.loads(json.dumps(dc_cal))
    bad_clip["L0_DC"]["headroom_violations"] = [{"channel": "ir_1"}]
    assert pilot.promote_dc_recipes_v1_1(bad_clip) is None

    bad_rev = json.loads(json.dumps(dc_cal))
    bad_rev["calibration_revision"] = DC_RETRY_REVISION
    assert pilot.promote_dc_recipes_v1_1(bad_rev) is None
    assert _live_campaign_hashes() == before


def test_turn6_case1_and_section6_exact_live_cli_launch_contract(tmp_path, monkeypatch):
    before = _live_campaign_hashes()
    # First validate the verbatim Turn-6 Section 6 CLI contract from repository root.
    with pytest.MonkeyPatch.context() as parse_ctx:
        parse_ctx.chdir(ROOT.parent)
        parsed = cli.parse_args([
            "--mode", "live",
            "--calibration-revision", "C3-v1",
            "--light-chamber-id", "lt-aeon-dlpv",
            "--parent-dir", "workflow/02_p0_pilot/live_lt_aeon_dlpv_dc_v1_2",
            "--out-dir", "workflow/02_p0_pilot/live_lt_aeon_dlpv_c3_v1",
            "--global-budget-file", "workflow/02_p0_pilot/pilot_global_budget.json",
            "--blocks", "L1",
            "--max-credits", "110",
            "--recipes", "G255", "B255", "C255",
            "--frames-per-observation", "1",
            "--discard-frames", "0",
            "--settling-wait-ms", "0",
            "--probe-angle-deg", "35",
            "--paired-k-values", "1,10,12",
            "--reference-mode", "auto",
            "--seed", "20261218",
            "--confirm-live",
        ])
    assert parsed.mode == "live" and parsed.confirm_live
    assert parsed.calibration_revision == C3_REVISION
    assert parsed.light_chamber_id == "lt-aeon-dlpv"
    assert parsed.blocks == ["L1"] and parsed.max_credits == 110
    assert parsed.recipes == ["G255", "B255", "C255"]
    assert parsed.frames_per_observation == 1 and parsed.discard_frames == 0 and parsed.settling_wait_ms == 0
    assert parsed.probe_angle_deg == 35. and parsed.paired_k_values == (1, 10, 12)
    assert parsed.reference_mode == "auto" and parsed.seed == 20261218

    # Verify CreditGuard._previous() is empty for a fresh child while guard.locked()
    # materializes verified prerequisites and l1_entry_ready BEFORE preflight checks.
    registry, virtual = _isolated_c3_live_env(tmp_path, monkeypatch, balance=840, cv=.003)
    probe_dir = tmp_path / "materialized_check"
    guard = pilot.CreditGuard(110, calibration_revision=C3_REVISION)
    with guard.locked(probe_dir, "live", "lt-aeon-dlpv", None, DC_COMPLETED, registry) as pre_state:
        assert guard._previous() == {}
        assert pre_state["l1_entry_ready"] is True
        assert pre_state["l1_entry_qualification"]["version"] == "DC-RGB-v1.1"
        assert pre_state["l1_entry_qualification"]["source_session_id"] == pilot.DC_RECOVERY_SESSION_ID
        assert pre_state["l1_entry_qualification"]["parent_results_preserved"] == dict(
            l0_v2_1_qualified=False, l0_dc_v1_2_l0_ready=False, dc_rgb_v1_candidate=None,
        )
        assert pilot._prereq_ready(pre_state, "L1") is True
        assert not pilot._ready(pre_state, "L0") and not pilot._ready(pre_state, "L1")

    # Execute the full Section 6 CLI end-to-end against isolated tmp_path output & registry.
    child_dir = tmp_path / "live_lt_aeon_dlpv_c3_v1"
    exit_code = cli.main([
        "--mode", "live",
        "--calibration-revision", "C3-v1",
        "--light-chamber-id", "lt-aeon-dlpv",
        "--parent-dir", str(DC_COMPLETED),
        "--out-dir", str(child_dir),
        "--global-budget-file", str(registry),
        "--blocks", "L1",
        "--max-credits", "110",
        "--recipes", "G255", "B255", "C255",
        "--frames-per-observation", "1",
        "--discard-frames", "0",
        "--settling-wait-ms", "0",
        "--probe-angle-deg", "35",
        "--paired-k-values", "1,10,12",
        "--reference-mode", "auto",
        "--seed", "20261218",
        "--confirm-live",
    ])
    assert exit_code == 0
    assert virtual.counter == 1
    result = read(child_dir)
    state = read(child_dir, pilot.BUDGET_FILE)
    updated_reg = json.loads(registry.read_bytes())

    assert result["status"] == result["acquisition_status"] == "complete"
    assert result["wallet_reconciled"] is True
    assert result["automatic_retries"] == 0
    assert result["l0_ready"] is False and result["l1_entry_ready"] is True
    assert state["l1_entry_ready"] is True
    assert "L0" not in result and list(result["blocks"]) == ["L1"]
    assert result["reserved_credits"] == 110
    assert result["global_gross_reserved"] == 490
    assert result["global_gross_ceiling"] == updated_reg["global_gross_ceiling"] == 1000
    assert result["c3_gross_ceiling"] == 490 and result["c3_net_ceiling"] == 270
    assert result["provider_reset_refunded_credits"] == 120
    assert result["effective_gross_reserved"] == 370
    assert 160 < result["global_net_spent"] == 160 + result["wallet_delta"] <= 270
    assert updated_reg["revision_blocks"][C3_REVISION] == {"L1": {str(child_dir): 110}}
    assert pilot._ready(result, "L1") is True

    # Verify resume preserves l1_entry_ready, provenance, L1 and session_boot_s.
    monkeypatch.undo()
    dry_resume_reg = tmp_path / "dry_resume" / pilot.GLOBAL_BUDGET_FILE
    dry_resume_reg.parent.mkdir()
    _pre_c3_v1_registry(monkeypatch, dry_resume_reg, mode="dry-run")
    dry_child = dry_resume_reg.parent / "c3_dry_child"
    pilot.run_pilot(
        dry_child, mode="dry-run", calibration_revision=C3_REVISION, parent_dir=DC_COMPLETED,
        global_budget_file=dry_resume_reg, blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
        probe_angle_deg=35., paired_k_values=(1, 10, 12),
        adapter=pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=.003, request_latency_s=1.5),
    )
    resumed_guard = pilot.CreditGuard(110, calibration_revision=C3_REVISION)
    with resumed_guard.locked(dry_child, "dry-run", "mock-light-mk2", None, DC_COMPLETED, dry_resume_reg) as resumed_prev:
        assert resumed_prev["l1_entry_ready"] is True
        assert resumed_prev["L1"]["b_mode"] == [0, 3]
        assert resumed_prev["session_boot_s"] == pytest.approx(26.6)
        assert pilot._ready(resumed_prev, "L1") is True

    # Public controller projection remains strictly vis_3 (never VIS/IR ratio).
    sample_df = pd.DataFrame({"vis_3": [260, 468], "ir_3": [960, 690]})
    assert pilot._projection(sample_df, 1) == [260.0, 468.0]
    assert result["operating_contract"]["public_observable"] == "vis_3"
    assert _live_campaign_hashes() == before


def test_turn6_case2_wrong_parent_session_chamber_registry_or_custody_rejected(tmp_path, monkeypatch):
    before = _live_campaign_hashes()
    registry, virtual = _isolated_c3_live_env(tmp_path, monkeypatch)

    # Wrong parent generation (RUN1, RUN2, or interrupted DC generations).
    for wrong_parent in (RUN1, RUN2, DC_INTERRUPTED, DC_RETRY_INTERRUPTED):
        with pytest.raises(ValueError):
            pilot.run_pilot(
                tmp_path / f"bad_parent_{wrong_parent.name}", mode="live", confirm_live=True,
                light_chamber_id="lt-aeon-dlpv", calibration_revision=C3_REVISION,
                parent_dir=wrong_parent, global_budget_file=registry,
                blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
            )
    assert virtual.counter == 0

    # Wrong chamber in live or explicit dry-run.
    with pytest.raises(SystemExit):
        cli.parse_args([
            "--mode", "live", "--calibration-revision", C3_REVISION, "--light-chamber-id", "lt-other",
            "--parent-dir", str(DC_COMPLETED), "--out-dir", str(tmp_path / "c"),
            "--global-budget-file", str(registry), "--blocks", "L1", "--max-credits", "110",
            "--recipes", *COLOR_RECIPES, "--confirm-live",
        ])
    dry_reg = tmp_path / "dry_budget.json"
    snap = _pre_c3_v1_registry(monkeypatch, dry_reg, mode="dry-run")
    with pytest.raises(ValueError, match="chamber"):
        pilot.run_pilot(
            tmp_path / "wrong_chamber_dry", mode="dry-run", light_chamber_id="lt-wrong",
            calibration_revision=C3_REVISION, parent_dir=DC_COMPLETED,
            global_budget_file=dry_reg, blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
        )

    # Wrong session ID on disposable copy of L0-DC-v1.2 (even when re-sealed).
    dc_copy = shutil.copytree(DC_COMPLETED, tmp_path / "dc_bad_session")
    cal = read(dc_copy)
    cal["blocks"]["L0"]["attempts"][0]["session_id"] = "00000000-0000-0000-0000-000000000000"
    cal["global_budget_file"] = str(tmp_path / "bad_sess_reg.json")
    (dc_copy / "pilot_calibration.json").write_text(pilot._encode(cal, 2))
    ev_lines = []
    for row in events(dc_copy):
        if "session_id" in row:
            row["session_id"] = "00000000-0000-0000-0000-000000000000"
        ev_lines.append(pilot._encode(row).strip())
    (dc_copy / "events.jsonl").write_text("\n".join(ev_lines) + "\n")
    state_copy = read(dc_copy, pilot.BUDGET_FILE)
    state_copy["global_budget_file"] = cal["global_budget_file"]
    (dc_copy / pilot.BUDGET_FILE).write_text(pilot._encode(state_copy, 2))
    _, dc_state_sha = _reseal_copy(dc_copy)
    reg_data = json.loads(json.dumps(snap))
    reg_data["mode"] = "dry-run"
    reg_data["generations"].pop(str(DC_COMPLETED))
    reg_data["generations"][str(dc_copy)] = dict(reserved_credits=60, wallet_delta=43, state_sha256=dc_state_sha)
    reg_data["revision_blocks"][DC_RECOVERY_REVISION]["L0"] = {str(dc_copy): 60}
    bad_sess_reg = tmp_path / "bad_sess_reg.json"
    bad_sess_reg.write_text(pilot._encode(reg_data, 2))
    with pytest.raises(ValueError, match="session ID"):
        pilot.run_pilot(
            tmp_path / "child_bad_sess", mode="dry-run", calibration_revision=C3_REVISION,
            parent_dir=dc_copy, global_budget_file=bad_sess_reg,
            blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
        )

    # Missing or modified custody file in parent L0-DC-v1.2.
    dc_missing = shutil.copytree(DC_COMPLETED, tmp_path / "dc_missing_csv")
    (dc_missing / "0001_L0.csv").unlink()
    with pytest.raises((FileNotFoundError, ValueError)):
        pilot.run_pilot(
            tmp_path / "child_missing_csv", mode="dry-run", calibration_revision=C3_REVISION,
            parent_dir=dc_missing, global_budget_file=dry_reg,
            blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
        )

    # Diverged isolated registry (altered ancestor manifest digest).
    bad_reg = tmp_path / "bad_ancestor_reg.json"
    bad_reg_data = json.loads(json.dumps(snap))
    bad_reg_data["mode"] = "dry-run"
    bad_reg_data["generations"][str(RUN2)]["manifest_sha256"] = "0" * 64
    bad_reg.write_text(pilot._encode(bad_reg_data, 2))
    with pytest.raises(ValueError, match="history|ancestor|manifest"):
        pilot.run_pilot(
            tmp_path / "child_bad_reg", mode="dry-run", calibration_revision=C3_REVISION,
            parent_dir=DC_COMPLETED, global_budget_file=bad_reg,
            blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
        )
    assert _live_campaign_hashes() == before


@pytest.mark.parametrize("bad_wallet", [839, 841, 883, 1000, 109])
def test_turn6_case3_incorrect_wallet_and_historical_totals_rejected(tmp_path, monkeypatch, bad_wallet):
    before = _live_campaign_hashes()
    registry, virtual = _isolated_c3_live_env(tmp_path, monkeypatch, balance=bad_wallet)
    out = tmp_path / f"wallet_{bad_wallet}"
    assert cli.main([
        "--mode", "live", "--calibration-revision", C3_REVISION, "--light-chamber-id", "lt-aeon-dlpv",
        "--parent-dir", str(DC_COMPLETED), "--out-dir", str(out), "--global-budget-file", str(registry),
        "--blocks", "L1", "--max-credits", "110", "--recipes", *COLOR_RECIPES, "--confirm-live",
    ]) == 1
    assert virtual.counter == 0
    assert read(out)["status"] == "interrupted" and read(out)["reserved_credits"] == 0

    # Also verify historical gross/net release ceilings (490 gross / 270 net) reject inflated history.
    for bad_gross, bad_net in ((381, 160), (380, 161), (490, 160), (380, 270)):
        guard = pilot.CreditGuard(110, calibration_revision=C3_REVISION)
        guard.other_gross, guard.other_net = bad_gross, bad_net
        assert guard.available("L1") < 110
        with pytest.raises(pilot.BudgetStop):
            guard.commit("L1", 110)
    assert _live_campaign_hashes() == before


def test_turn6_case4_recipe_order_extra_recipe_and_non_l1_blocks_rejected(tmp_path, monkeypatch):
    before = _live_campaign_hashes()
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    _pre_c3_v1_registry(monkeypatch, registry, mode="dry-run")

    for bad_recipes in (
        ("B255", "G255", "C255"),
        ("G255", "C255", "B255"),
        ("G255", "B254", "C255"),
        ("G255", "B255", "C255", "B254"),
        ("G255", "B255"),
        None,
    ):
        with pytest.raises(ValueError, match="recipes"):
            pilot.run_pilot(
                tmp_path / "bad_rec", calibration_revision=C3_REVISION, parent_dir=DC_COMPLETED,
                global_budget_file=registry, blocks=["L1"], max_credits=110, recipes=bad_recipes,
            )

    for bad_cli in (
        ["--recipes", "B255", "G255", "C255"],
        ["--recipes", "G255", "B254", "C255"],
        ["--recipes", "G255", "B255", "C255", "B254"],
        ["--blocks", "L0"],
        ["--blocks", "L1,L2"],
        ["--blocks", "L2"],
        ["--blocks", "L1,Reserve"],
        ["--blocks", "W0"],
        ["--queue"],
        ["--wind-chamber-id", "wt-offline"],
        ["--full-detector-grid"],
        ["--max-credits", "111"],
        ["--frames-per-observation", "4"],
        ["--discard-frames", "1"],
        ["--settling-wait-ms", "10"],
    ):
        base = [
            "--mode", "dry-run", "--calibration-revision", C3_REVISION,
            "--parent-dir", str(DC_COMPLETED), "--out-dir", str(tmp_path / "cli_bad"),
            "--global-budget-file", str(registry), "--blocks", "L1",
            "--max-credits", "110", "--recipes", *COLOR_RECIPES,
        ]
        with pytest.raises(SystemExit):
            cli.parse_args(base + bad_cli)

    # Non-C3-v1 live runs MUST still reject --recipes.
    isolated_non_c3 = tmp_path / "non_c3_dir"
    isolated_non_c3.mkdir()
    with pytest.raises(SystemExit):
        cli.parse_args([
            "--mode", "live", "--calibration-revision", "L0-v2.1", "--light-chamber-id", "lt-offline",
            "--global-budget-file", str(isolated_non_c3 / pilot.GLOBAL_BUDGET_FILE),
            "--out-dir", str(isolated_non_c3 / "out"),
            "--blocks", "L1", "--recipes", *COLOR_RECIPES, "--confirm-live",
        ])
    assert _live_campaign_hashes() == before


@pytest.mark.parametrize("outcome", ["complete", "partial", "interrupted"])
def test_turn6_case5_duplicate_sibling_and_same_dir_c3_l1_rejected(tmp_path, monkeypatch, outcome):
    before = _live_campaign_hashes()
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    _pre_c3_v1_registry(monkeypatch, registry, mode="dry-run")
    first = tmp_path / "c3_first"
    adapter = pilot.MockChamberAdapter(
        hardware_profile=RUN2_PROFILE, cv=0,
        incomplete_reply_on="signed_fault_verification" if outcome == "partial" else None,
    )
    kwargs = dict(
        calibration_revision=C3_REVISION, parent_dir=DC_COMPLETED, global_budget_file=registry,
        blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
        probe_angle_deg=35., paired_k_values=(1, 10, 12),
    )
    if outcome == "interrupted":
        adapter.session = Mock(side_effect=RuntimeError("simulated opening failure"))
        with pytest.raises(RuntimeError, match="simulated opening failure"):
            pilot.run_pilot(first, adapter=adapter, **kwargs)
    else:
        res = pilot.run_pilot(first, adapter=adapter, **kwargs)
        assert res["status"] == outcome

    reg_after = registry.read_bytes()
    assert json.loads(reg_after)["revision_blocks"][C3_REVISION] == {"L1": {str(first): 110}}
    fresh_adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0)
    for target in (first, tmp_path / "c3_sibling"):
        with pytest.raises(pilot.BudgetStop, match="already been reserved"):
            pilot.run_pilot(target, adapter=fresh_adapter, **kwargs)
    assert fresh_adapter.counter == 0
    assert not (tmp_path / "c3_sibling").exists() or not list((tmp_path / "c3_sibling").iterdir())
    assert registry.read_bytes() == reg_after
    assert _live_campaign_hashes() == before


@pytest.mark.parametrize("bad_col", ["diode_vis_3", "t_vis_3", "diode_ir_3", "led_1_ir", "pol_1"])
def test_turn6_case6_dark_init_named_recipes_legacy_l0_fixes_and_readback(tmp_path, monkeypatch, bad_col):
    # Numeric 0 resolves to (0, 0, 0) independently of recipe names or missing L0.
    assert pilot._recipe_rgb(0) == pilot._recipe_rgb(0, None) == (0, 0, 0)
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    _pre_c3_v1_registry(monkeypatch, registry, mode="dry-run")
    clean_dir = tmp_path / "clean_c3"
    adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0)
    result = pilot.run_pilot(
        clean_dir, calibration_revision=C3_REVISION, parent_dir=DC_COMPLETED,
        global_budget_file=registry, blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
        probe_angle_deg=35., paired_k_values=(1, 10, 12), adapter=adapter,
    )
    assert "L0" not in result and result["status"] == "complete"
    grid_df = _raw_batch(clean_dir, "sensitivity_grid")
    dark_rows = grid_df[grid_df[list(pilot.RGB)].eq(0).all(axis=1)]
    assert len(dark_rows) == 12
    for recipe in COLOR_RECIPES:
        expected_rgb = list(pilot.DC_RECIPES[recipe])
        assert grid_df[list(pilot.RGB)].eq(expected_rgb).all(axis=1).sum() >= 12
    # Also verify _check_raw_ir works without L0 in results.
    dummy_r = SimpleNamespace(
        results=dict(
            recipes=list(COLOR_RECIPES),
            L1=result["L1"],
            L2=dict(
                f_cal={
                    k: dict(ir_3=[0., 5000.], nominal_vis_3=[0., 2000.], ir_support=[0., 5000.], monotone=True)
                    for k in COLOR_RECIPES
                },
                dark_floor=result["L1"]["dark_floor"],
            ),
        ),
        levels=list(COLOR_RECIPES),
        _resolve_rgb=lambda level: (0, 0, 0) if level == 0 else pilot._recipe_rgb(level),
    )
    assert pilot._check_raw_ir(dummy_r, grid_df, pd.Series(False, index=grid_df.index), False) is True

    # Corrupting detector, fixed reference, or polarizer readback on any planned cell stops L1.
    reg2 = tmp_path / "reg2.json"
    _pre_c3_v1_registry(monkeypatch, reg2, mode="dry-run")
    light_fn = pilot._MockSession._light

    def Tamper(self, frame):
        light_fn(self, frame)
        if self.owner.current_label == "signed_fault_verification":
            frame.loc[5, bad_col] = float(frame.loc[5, bad_col]) + (1.0 if bad_col != "diode_vis_3" else -1.0 if frame.loc[5, bad_col] else 1.0)

    monkeypatch.setattr(pilot._MockSession, "_light", Tamper)
    bad_res = pilot.run_pilot(
        tmp_path / f"tamper_{bad_col}", calibration_revision=C3_REVISION, parent_dir=DC_COMPLETED,
        global_budget_file=reg2, blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
        probe_angle_deg=35., paired_k_values=(1, 10, 12),
        adapter=pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0),
    )
    assert bad_res["status"] == "partial"
    assert "readback" in bad_res["blocks"]["L1"]["attempts"][0]["reason"]
    assert not pilot._ready(bad_res, "L1")


def test_turn6_case7_four_frame_signed_window_settling_and_transitions(tmp_path, monkeypatch):
    reg_base = tmp_path / "reg_base.json"
    reg_pert = tmp_path / "reg_pert.json"
    _pre_c3_v1_registry(monkeypatch, reg_base, mode="dry-run")
    _pre_c3_v1_registry(monkeypatch, reg_pert, mode="dry-run")

    base = pilot.run_pilot(
        tmp_path / "base", calibration_revision=C3_REVISION, parent_dir=DC_COMPLETED,
        global_budget_file=reg_base, blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
        probe_angle_deg=35., paired_k_values=(1, 10, 12),
        adapter=pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0),
    )
    raw = _raw_batch(tmp_path / "base", "signed_fault_verification")
    assert len(raw) == 24 * 4 == 96
    assert base["L1"]["timing_provenance"]["total_raw_frames"] == 56 + 48 + 48 + 96 == 248

    # Perturb Row 1 and Rows 2-3 in signed_fault_verification: operational Row 0 signed
    # residuals and ambiguity_qualification must remain bit-identical, while settling records the delta.
    light_fn = pilot._MockSession._light

    def perturb_later_rows(self, frame):
        light_fn(self, frame)
        if self.owner.current_label == "signed_fault_verification":
            frame.loc[1::4, "vis_3"] -= 6
            frame.loc[2::4, "vis_3"] += 10
            frame.loc[3::4, "vis_3"] += 14

    monkeypatch.setattr(pilot._MockSession, "_light", perturb_later_rows)
    pert = pilot.run_pilot(
        tmp_path / "pert", calibration_revision=C3_REVISION, parent_dir=DC_COMPLETED,
        global_budget_file=reg_pert, blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
        probe_angle_deg=35., paired_k_values=(1, 10, 12),
        adapter=pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0),
    )
    assert pert["L1"]["signed_fault_verification"] == base["L1"]["signed_fault_verification"]
    assert pert["L1"]["ambiguity_qualification"] == base["L1"]["ambiguity_qualification"]

    raw_pert = _raw_batch(tmp_path / "pert", "signed_fault_verification")
    settling = pert["L1"]["signed_settling"]
    assert len(settling) == 24
    observed_transitions = {entry["optical_transition"] for entry in settling}
    assert {"rgb_only", "combined"} <= observed_transitions
    grid_transitions = {entry["optical_transition"] for entry in pert["L1"]["grid_settling_transitions"]}
    assert grid_transitions == {"detector_only", "combined"}
    assert (observed_transitions | grid_transitions) == {"detector_only", "rgb_only", "combined"}
    assert pilot._classify_optical_transition(
        (0, 255, 0), (1, 3), (0., 0.), (0, 255, 0), (1, 3), (0., 0.)
    )["transition_type"] == "sham"
    for idx, entry in enumerate(settling):
        cell = raw_pert.iloc[4 * idx: 4 * (idx + 1)]
        dark = pert["L1"]["dark_offsets"][pilot._key(entry["mode"])]
        tail_2_3 = float(cell.vis_3.iloc[2:4].mean()) - dark
        r0 = float(cell.vis_3.iloc[0]) - dark
        r1 = float(cell.vis_3.iloc[1]) - dark
        assert entry["settled_tail_2_3_frames"] == 2
        assert entry["settled_tail_2_3_net"] == pytest.approx(tail_2_3)
        assert entry["row0_minus_tail_2_3_counts"] == pytest.approx(r0 - tail_2_3)
        assert entry["row1_minus_tail_2_3_counts"] == pytest.approx(r1 - tail_2_3)
        assert entry["row0_vs_tail_2_3_frac"] == pytest.approx((r0 - tail_2_3) / tail_2_3)
        assert entry["row1_vs_tail_2_3_frac"] == pytest.approx((r1 - tail_2_3) / tail_2_3)
    summary = pert["L1"]["signed_settling_summary"]
    assert summary["overall"]["cells"] == 24
    assert summary["overall"]["mean_row0_minus_tail_2_3_counts"] == pytest.approx(-12.)
    assert summary["overall"]["mean_row1_minus_tail_2_3_counts"] == pytest.approx(-18.)


def test_turn6_case8_nonzero_encoder_command_offset_mode_priority_and_adverse_floor(tmp_path, monkeypatch):
    # 1. Inject -0.184 deg zero-point encoder-minus-command offset (x_enc = x_cmd - 0.184)
    # plus opposite-approach directional backlash, where optics respond to physical x_enc.
    reg_offset = tmp_path / "reg_offset.json"
    _pre_c3_v1_registry(monkeypatch, reg_offset, mode="dry-run")
    orig_run2_signals = pilot._MockSession._run2_signals
    orig_light = pilot._MockSession._light

    def shifted_signals(self, inp, raw):
        shifted = inp.copy()
        shifted["pol_1"] = shifted["pol_1"] + .184
        orig_run2_signals(self, shifted, raw)

    def shifted_encoder_readout(self, frame):
        orig_light(self, frame)
        frame["angle_1_digital"] = frame["angle_1_digital"] + .184

    monkeypatch.setattr(pilot._MockSession, "_run2_signals", shifted_signals)
    monkeypatch.setattr(pilot._MockSession, "_light", shifted_encoder_readout)
    res = pilot.run_pilot(
        tmp_path / "offset_c3", calibration_revision=C3_REVISION, parent_dir=DC_COMPLETED,
        global_budget_file=reg_offset, blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
        probe_angle_deg=35., paired_k_values=(1, 10, 12),
        adapter=pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0),
    )
    grid = res["L1"]
    assert res["status"] == "complete" and grid["b_mode"] == (0, 3)
    assert grid["encoder_minus_command_deg"] == pytest.approx(-.184, abs=.03)
    assert grid["theta_vis_encoder_deg"] == pytest.approx(1.955, abs=.03)
    assert grid["theta_vis_commanded_deg"] == pytest.approx(1.955 + .184, abs=.03)
    assert grid["center_commanded_deg"] == pilot._motor_angle(-grid["theta_vis_commanded_deg"])
    assert grid["pol_1_center_deg"] == grid["center_commanded_deg"]
    assert grid["center_commanded_deg"] != grid["legacy_negated_encoder_center_deg"]
    assert abs(grid["center_realized_encoder_deg"] - grid["theta_vis_encoder_deg"]) <= pilot.STEP_DEG
    assert set(grid["approach_specific_residual_deg"]) == {"-1", "1"}
    assert grid["approach_specific_residual_deg"]["-1"] != grid["approach_specific_residual_deg"]["1"]
    # Private IR phase remains in encoder coordinates (~1.351 deg, not shifted by +0.184).
    assert grid["theta_0_ir_deg"] == pytest.approx(1.351, abs=.03)

    # 2. If primary (0, 3) fails while secondary (1, 2) is feasible, L1 records (1, 2)
    # and requires explicit review/hold rather than silently adopting (1, 2).
    monkeypatch.undo()
    reg_hold = tmp_path / "reg_hold.json"
    _pre_c3_v1_registry(monkeypatch, reg_hold, mode="dry-run")

    def degrade_03_only(self, frame):
        orig_light(self, frame)
        if self.owner.current_label == "sensitivity_grid":
            g255_03 = (
                frame[list(pilot.RGB)].eq(list(pilot.DC_RECIPES["G255"])).all(axis=1)
                & frame.diode_vis_3.eq(0) & frame.t_vis_3.eq(3)
            )
            frame.loc[g255_03, "vis_3"] = (frame.loc[g255_03, "vis_3"] * .70).round().astype(int)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pilot._MockSession, "_light", degrade_03_only)
        code = cli.main([
            "--mode", "dry-run", "--calibration-revision", C3_REVISION,
            "--parent-dir", str(DC_COMPLETED), "--out-dir", str(tmp_path / "mode_hold"),
            "--global-budget-file", str(reg_hold), "--blocks", "L1",
            "--max-credits", "110", "--recipes", *COLOR_RECIPES,
            "--probe-angle-deg", "35", "--paired-k-values", "1,10,12",
            "--mock-hardware-profile", RUN2_PROFILE, "--mock-cv", "0",
        ])
    assert code == 1
    held = read(tmp_path / "mode_hold")
    assert held["status"] == "partial"
    assert "b_mode" not in held["L1"]
    assert held["L1"]["b_mode_review_required"] is True
    assert held["L1"]["candidate_modes"]["0/3"]["feasible"] is False
    assert held["L1"]["candidate_modes"]["1/2"]["feasible"] is True
    assert held["L1"]["alternative_b_mode_candidate"] == [1, 2]
    assert not pilot._ready(held, "L1")

    # 3. Real-like alpha_hw ~ 0.401 places adverse diagnostic branch at d + 35 ~ 85.85 deg >= 85 deg:
    # verify adverse_branch_diagnostics flags >=85 deg and operational probes at ~85.85 deg are NOT exempted!
    reg_alpha = tmp_path / "reg_alpha.json"
    _pre_c3_v1_registry(monkeypatch, reg_alpha, mode="dry-run")

    def gain_0401(self, frame):
        orig_light(self, frame)
        reduced = frame.diode_vis_3.eq(0) & frame[list(pilot.RGB)].ne(0).any(axis=1)
        frame.loc[reduced, "vis_3"] = np.rint(frame.loc[reduced, "vis_3"] * (.4008 / .50)).astype(int)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pilot._MockSession, "_light", gain_0401)
        alpha_res = pilot.run_pilot(
            tmp_path / "alpha_0401", calibration_revision=C3_REVISION, parent_dir=DC_COMPLETED,
            global_budget_file=reg_alpha, blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
            probe_angle_deg=35., paired_k_values=(1, 10, 12),
            adapter=pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0),
        )
    adv = alpha_res["L1"]["adverse_branch_diagnostics"]
    cand_35 = next(c for c in adv["probe_candidates"] if c["probe_angle_deg"] == 35.)
    assert cand_35["adverse_branch_deg"] == pytest.approx(50.85 + 35., abs=.3)
    assert cand_35["exceeds_legacy_85_deg_threshold"] is True
    assert cand_35["operational_probe_exempt_from_floor_guard"] is False

    # Construct an operational probe row at pol_1=50.85+center, pol_2=-35 (relative angle 85.85 >= 85)
    # hitting the dark floor: _check_operational_rows MUST raise Operational floor reached!
    probe_runner = SimpleNamespace(
        results={"L1": alpha_res["L1"], "L2": {"dark_floor": alpha_res["L1"]["dark_floor"]}},
        block="L3",
        center=alpha_res["L1"]["pol_1_center_deg"],
        branch_aware=True,
        levels=list(COLOR_RECIPES),
        _resolve_rgb=lambda level: (0, 0, 0) if level == 0 else pilot._recipe_rgb(level),
    )
    floor_vis = alpha_res["L1"]["dark_floor"]["vis_3"]
    probe_rows = pd.DataFrame([dict(
        red=0, green=0, blue=255,
        pol_1=probe_runner.center + 50.85, pol_2=-35.,
        angle_1_digital=probe_runner.center + 50.85, angle_2_digital=-35.,
        ir_1=500, vis_1=500, ir_2=500, vis_2=500, ir_3=200, vis_3=floor_vis,
    )])
    with pytest.raises(pilot.CalibrationStop, match="Operational floor reached"):
        pilot._check_operational_rows(probe_runner, "diagnostics_0", probe_rows, [])


@pytest.mark.parametrize("failure_kind", ["partial_reply", "clip_ir1", "wallet_mismatch", "unqualified_l0"])
def test_turn6_case9_partial_clipping_unqualified_or_unreconciled_holds_and_exits_nonzero(
    tmp_path, monkeypatch, failure_kind
):
    if failure_kind == "unqualified_l0":
        # Complete acquisition on L0 where both spectra clip at 192 -> status=='complete'
        # yet L0 is unqualified; CLI must still return nonzero (1).
        orig_light = pilot._MockSession._light

        def clip_192(self, frame):
            orig_light(self, frame)
            frame.loc[frame[list(pilot.RGB)].max(axis=1) >= 192, "ir_1"] = 65535

        monkeypatch.setattr(pilot._MockSession, "_light", clip_192)
        out = tmp_path / "unqual_l0"
        assert cli.main(["--out-dir", str(out), "--blocks", "L0"]) == 1
        res = read(out)
        assert res["acquisition_status"] == "complete" and not res["l0_ready"]
        return

    registry, virtual = _isolated_c3_live_env(tmp_path, monkeypatch, balance=840, cv=0)
    if failure_kind == "partial_reply":
        virtual.incomplete_reply_on = "malus_1"
    elif failure_kind == "clip_ir1":
        virtual.clip_channel = "ir_1"
        virtual.clip_recipe = "C255"
    elif failure_kind == "wallet_mismatch":
        # Preflight 840, block start 840, block close 763 (delta 77), final wallet 762 (delta 78 != 77).
        monkeypatch.setattr(virtual, "wallet", Mock(side_effect=[840, 840, 763, 762]))

    out = tmp_path / f"fail_{failure_kind}"
    code = cli.main([
        "--mode", "live", "--calibration-revision", C3_REVISION, "--light-chamber-id", "lt-aeon-dlpv",
        "--parent-dir", str(DC_COMPLETED), "--out-dir", str(out), "--global-budget-file", str(registry),
        "--blocks", "L1", "--max-credits", "110", "--recipes", *COLOR_RECIPES,
        "--probe-angle-deg", "35", "--paired-k-values", "1,10,12", "--confirm-live",
    ])
    assert code == 1
    res = read(out)
    assert not pilot._ready(res, "L1")
    if failure_kind == "wallet_mismatch":
        assert res["status"] == "interrupted" and res["wallet_reconciled"] is False
        assert res["l1_entry_ready"] is False
        assert "calibration" not in read(out, pilot.BUDGET_FILE)
    else:
        assert res["status"] == "partial"


@pytest.mark.parametrize("cadence,expected_upper", [(.11917365086264908, 77.0), (.12801, 79.2)])
def test_turn6_case10_c3_l1_timing_margin_and_r20_provenance(tmp_path, monkeypatch, cadence, expected_upper):
    before = _live_campaign_hashes()
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    _pre_c3_v1_registry(monkeypatch, registry, mode="dry-run")
    adapter = pilot.MockChamberAdapter(
        hardware_profile=RUN2_PROFILE, cv=0, startup_s=26.6, pre_opening_s=2.56,
        request_latency_s=1.5, motor_s_per_deg=read(RUN2)["L0"]["motion_s_per_deg"],
    )
    adapter.cadence_s = cadence
    out = tmp_path / f"timing_{cadence:.5f}"
    result = pilot.run_pilot(
        out, calibration_revision=C3_REVISION, parent_dir=DC_COMPLETED,
        global_budget_file=registry, blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
        probe_angle_deg=35., paired_k_values=(1, 10, 12), adapter=adapter,
    )
    assert result["status"] == "complete"
    attempt, = result["blocks"]["L1"]["attempts"]
    # Must complete well below the 104 s pre-cleanup deadline inside the 110-credit cap.
    assert 73.5 < attempt["elapsed_s"] <= expected_upper <= 104.0
    assert result["session_boot_s"] == attempt["session_boot_s"] == pytest.approx(26.6)

    inherited = result["provenance_inherited"]
    run2_l0 = read(RUN2)["L0"]
    assert inherited["cadence_s"] == run2_l0["cadence_s"] == pytest.approx(.11917365, abs=1e-6)
    assert inherited["motion_s_per_deg"] == run2_l0["motion_s_per_deg"] == pytest.approx(.00985396, abs=1e-6)
    dc_cad = inherited["dc_cadence_diagnostics"]
    assert dc_cad["no_intervention_cadence_s"] == pytest.approx(.11031)
    assert dc_cad["intervention_cadence_s"] == pytest.approx(.12801)
    assert dc_cad["measured_batch_a_no_intervention_mean_s"] == pytest.approx(.11031, abs=2e-5)
    assert dc_cad["measured_pooled_intervention_median_s"] == pytest.approx(.12801, abs=2e-5)

    tp = result["L1"]["timing_provenance"]
    assert tp["opening_duration_s"] == 110
    assert tp["pre_opening_s"] == pytest.approx(2.56)
    assert tp["session_boot_s"] == pytest.approx(26.6)
    assert tp["total_raw_frames"] == 248
    assert [s["label"] for s in tp["submissions"]] == [
        "sensitivity_grid", "malus_-1", "malus_1", "signed_fault_verification"
    ]
    assert [s["rows"] for s in tp["submissions"]] == [56, 48, 48, 96]
    assert tp["total_submission_wall_s"] == pytest.approx(sum(s["wall_s"] for s in tp["submissions"]))
    assert tp["observed_l1_cadence_diagnostics"]["no_intervention_median_s"] == pytest.approx(cadence)
    assert tp["contracted_observation_unit"] == dict(
        frames_per_observation=1, discard_frames_per_change=0, settling_wait_ms=0, public_observable="vis_3",
    )
    assert _live_campaign_hashes() == before


# Turn-8 Pre-L2 Promotion Regression Suite (R22-R29)

import certify_l1_offline as cert_cli


def _pre_c3_v2_registry(monkeypatch, target=None, *, mode="dry-run"):
    """Replay the 490-credit pre-C3-v2 snapshot for historical Turn-8 mock tests."""
    source = RUN2.parent / pilot.GLOBAL_BUDGET_FILE
    read_registry = getattr(pilot._read_registry, "_orig_fn", pilot._read_registry)
    original = read_registry(source, "live")
    pre_gens = (RUN1, RUN2, DC_INTERRUPTED, DC_RETRY_INTERRUPTED, DC_COMPLETED, C3_V1_SEALED)
    entries = {
        str(path): {k: v for k, v in original["generations"][str(path)].items()
                    if not (path == C3_V1_SEALED and k == "manifest_sha256")}
        for path in pre_gens
    }
    pre_revs = (pilot.CALIBRATION_REVISION, *pilot.DC_REVISIONS, C3_REVISION)
    index = {rev: original["revision_blocks"][rev] for rev in pre_revs}
    snapshot = dict(
        original,
        generations=entries,
        revision_blocks=index,
        global_gross_reserved=sum(entry["reserved_credits"] for entry in entries.values()),
        global_net_spent=sum(entry["wallet_delta"] for entry in entries.values()),
    )
    assert snapshot["global_gross_reserved"] == 490 and snapshot["global_net_spent"] == 230

    def read_snapshot(path, req_mode):
        if Path(path).resolve() == source.resolve() and req_mode == "live":
            return json.loads(json.dumps(snapshot))
        return read_registry(path, req_mode)

    read_snapshot._orig_fn = read_registry
    monkeypatch.setattr(pilot, "_read_registry", read_snapshot)
    if target is not None:
        out_data = dict(json.loads(json.dumps(snapshot)), mode=mode)
        Path(target).write_text(pilot._encode(out_data, 2))
    return snapshot


def _isolated_c3_v2_live_env(tmp_path, monkeypatch, *, balance=770, cv=.003, startup_s=26.15):
    """Stub live transport against an isolated tmp_path copy of the 490-credit pre-C3-v2 budget."""
    source = RUN2.parent / pilot.GLOBAL_BUDGET_FILE
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    registry.parent.mkdir(parents=True, exist_ok=True)
    _pre_c3_v2_registry(monkeypatch, registry, mode="live")
    lineage_fn = getattr(pilot._parent_lineage, "_orig_fn", pilot._parent_lineage)

    def local_parent(parent, mode, path, *, dc=False, **kwargs):
        assert Path(path).resolve().is_relative_to(tmp_path.resolve())
        fields, calibration = lineage_fn(parent, mode, source, dc=dc, **kwargs)
        return fields, dict(calibration, global_budget_file=str(path))

    local_parent._orig_fn = lineage_fn
    monkeypatch.setattr(pilot, "_parent_lineage", local_parent)
    virtual = pilot.MockChamberAdapter(
        hardware_profile=RUN2_PROFILE, cv=cv, startup_s=startup_s, request_latency_s=1.5,
    )
    virtual.balance = balance
    monkeypatch.setattr(pilot, "LiveChamberAdapter", lambda _: virtual)
    return registry, virtual


def test_turn8_r22_float32_polarizer_readback_tolerance_and_strict_discrete_equality(tmp_path, monkeypatch):
    before = _live_campaign_hashes()
    orig_light = pilot._MockSession._light

    # 1. Exact IEEE-754 binary32 echo float32(-52.65) = -52.650001525878906 and +/-9.5e-5 deg on pol_1/pol_2 MUST pass.
    assert float(np.float32(-52.65)) == -52.650001525878906
    assert abs(float(np.float32(-52.65)) - (-52.65)) <= pilot.POL_READBACK_ATOL_DEG == 1e-4

    def float32_echo(self, frame):
        orig_light(self, frame)
        frame["pol_1"] = frame["pol_1"].astype(np.float32).astype(np.float64)
        frame["pol_2"] = frame["pol_2"].astype(np.float32).astype(np.float64) + 9.5e-5

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pilot._MockSession, "_light", float32_echo)
        reg = tmp_path / "r22_ok" / pilot.GLOBAL_BUDGET_FILE
        reg.parent.mkdir()
        _pre_c3_v1_registry(mp, reg, mode="dry-run")
        ok_res = pilot.run_pilot(
            reg.parent / "c3_f32_ok", calibration_revision=C3_REVISION, parent_dir=DC_COMPLETED,
            global_budget_file=reg, blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
            probe_angle_deg=35., paired_k_values=(1, 10, 12),
            adapter=pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0),
        )
    assert ok_res["status"] == "complete" and pilot._ready(ok_res, "L1") is True

    # 2. Genuine pol_1 or pol_2 mismatch (> 1e-4 deg, e.g. 1.05e-4 deg) MUST be rejected.
    for pol_col, delta in (("pol_1", 1.05e-4), ("pol_2", -1.05e-4)):
        def pol_mismatch(self, frame, _col=pol_col, _d=delta):
            orig_light(self, frame)
            if self.owner.current_label == "signed_fault_verification":
                frame.loc[0, _col] = float(frame.loc[0, _col]) + _d

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(pilot._MockSession, "_light", pol_mismatch)
            reg_bad = tmp_path / f"r22_bad_{pol_col}" / pilot.GLOBAL_BUDGET_FILE
            reg_bad.parent.mkdir()
            _pre_c3_v1_registry(mp, reg_bad, mode="dry-run")
            bad_res = pilot.run_pilot(
                reg_bad.parent / "child", calibration_revision=C3_REVISION, parent_dir=DC_COMPLETED,
                global_budget_file=reg_bad, blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
                probe_angle_deg=35., paired_k_values=(1, 10, 12),
                adapter=pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0),
            )
        assert bad_res["status"] == "partial"
        assert bad_res["blocks"]["L1"]["attempts"][0]["reason"] == (
            f"Command readback disagrees with planned cell for {pol_col}"
        )
        assert not pilot._ready(bad_res, "L1")

    # 3. Discrete columns MUST preserve exact equality (even a 1e-6 perturbation < 1e-4 MUST fail!).
    for disc_col in ("diode_vis_3", "t_vis_3", "diode_ir_3", "t_ir_3", "led_1_ir", "blue"):
        def discrete_micro_mismatch(self, frame, _col=disc_col):
            orig_light(self, frame)
            if self.owner.current_label == "sensitivity_grid":
                frame[_col] = frame[_col].astype(float)
                frame.loc[0, _col] = float(frame.loc[0, _col]) + 1e-6

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(pilot._MockSession, "_light", discrete_micro_mismatch)
            reg_disc = tmp_path / f"r22_disc_{disc_col}" / pilot.GLOBAL_BUDGET_FILE
            reg_disc.parent.mkdir()
            _pre_c3_v1_registry(mp, reg_disc, mode="dry-run")
            disc_res = pilot.run_pilot(
                reg_disc.parent / "child", calibration_revision=C3_REVISION, parent_dir=DC_COMPLETED,
                global_budget_file=reg_disc, blocks=["L1"], max_credits=110, recipes=COLOR_RECIPES,
                probe_angle_deg=35., paired_k_values=(1, 10, 12),
                adapter=pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0),
            )
        assert disc_res["status"] == "partial"
        assert "readback disagrees" in disc_res["blocks"]["L1"]["attempts"][0]["reason"]
    assert _live_campaign_hashes() == before


def test_turn8_r23_offline_l1_certificate_generation_determinism_and_tampering_rejection(tmp_path):
    before = _live_campaign_hashes()
    assert L1_CERT_FILE.is_file()
    source_budget = RUN2.parent / pilot.GLOBAL_BUDGET_FILE

    # Verify deterministic CLI generation into isolated tmp_path matches the real certificate byte-for-byte.
    cert_tmp_1 = tmp_path / "certs" / "c3_v1_l1_cert_1.json"
    cert_tmp_2 = tmp_path / "certs" / "c3_v1_l1_cert_2.json"
    assert cert_cli.main([
        "--c3-v1-dir", str(C3_V1_SEALED),
        "--global-budget-file", str(source_budget),
        "--out", str(cert_tmp_1),
    ]) == 0
    assert cert_cli.main([
        "--c3-v1-dir", str(C3_V1_SEALED),
        "--global-budget-file", str(source_budget),
        "--out", str(cert_tmp_2),
    ]) == 0
    assert cert_tmp_1.read_bytes() == cert_tmp_2.read_bytes() == L1_CERT_FILE.read_bytes()

    verified = pilot.verify_l1_certificate(L1_CERT_FILE, C3_V1_SEALED, global_budget_file=source_budget, mode="live")
    assert verified["ready_L1"] is True
    assert verified["session_id"] == pilot.C3_V1_SESSION_ID == "80404907-b572-4001-987d-9394dbb89b93"
    assert verified["L1"]["b_mode"] == [0, 3]
    assert verified["L1"]["alpha_hw"] == pytest.approx(0.4006779661016949)
    assert verified["L1"]["gain_spread"] == pytest.approx(0.0013134716144190262)
    assert verified["L1"]["centered_nominal_signal"] == {"G255": 257.5, "B255": 464.0, "C255": 719.5}
    assert verified["L1"]["signed_fault_verification"]["passed"] is True
    assert verified["L1"]["timing_provenance"]["total_raw_frames"] == 248
    assert [s["rows"] for s in verified["L1"]["timing_provenance"]["submissions"]] == [56, 48, 48, 96]
    assert verified["readback_verification"]["max_abs_discrete_readback_diff"] == 0.0
    assert verified["readback_verification"]["max_abs_pol_1_readback_diff_deg"] == pytest.approx(1.5258789e-6, abs=1e-11)
    assert read(C3_V1_SEALED)["status"] == "partial"

    # Motor-quantized adverse_branch_diagnostics checks.
    cands = {c["probe_angle_deg"]: c for c in verified["L1"]["adverse_branch_diagnostics"]["probe_candidates"]}
    assert cands[35.0]["quantized_probe_angle_deg"] == pytest.approx(34.9875)
    assert cands[35.0]["adverse_branch_deg"] == pytest.approx(85.725)
    assert all(v["floor_risk_warning"] is True for v in cands[35.0]["by_recipe"].values())
    assert cands[30.0]["quantized_probe_angle_deg"] == pytest.approx(30.0375)
    assert cands[30.0]["adverse_branch_deg"] == pytest.approx(80.775)
    assert all(v["floor_risk_warning"] is False for v in cands[30.0]["by_recipe"].values())

    # Certificate inside parent directory MUST be rejected.
    c3_copy = shutil.copytree(C3_V1_SEALED, tmp_path / "c3_v1_copy")
    inside_cert = c3_copy / "inside_cert.json"
    with pytest.raises(ValueError, match="outside"):
        cert_cli.main([
            "--c3-v1-dir", str(c3_copy),
            "--global-budget-file", str(source_budget),
            "--out", str(inside_cert),
        ])
    assert not inside_cert.exists()

    # Tampering WITHOUT updating certificate_sha256 -> self-integrity digest mismatch.
    bad_digest_cert = tmp_path / "bad_digest_cert.json"
    tampered_1 = json.loads(cert_tmp_1.read_text(encoding="utf8"))
    tampered_1["L1"]["centered_nominal_signal"]["C255"] = 720.0
    bad_digest_cert.write_text(pilot._encode(tampered_1, 2))
    with pytest.raises(ValueError, match="self-integrity digest"):
        pilot.verify_l1_certificate(bad_digest_cert, C3_V1_SEALED, global_budget_file=source_budget)

    # Tampering WITH recomputed certificate_sha256 -> caught by full deterministic replay!
    bad_replay_cert = tmp_path / "bad_replay_cert.json"
    tampered_2 = json.loads(cert_tmp_1.read_text(encoding="utf8"))
    tampered_2["L1"]["alpha_hw"] = 0.401
    tampered_2.pop("certificate_sha256")
    tampered_2["certificate_sha256"] = pilot._sha(pilot._canonical_json_bytes(tampered_2))
    bad_replay_cert.write_text(pilot._encode(tampered_2, 2))
    with pytest.raises(ValueError, match="disagrees with sealed C3-v1"):
        pilot.verify_l1_certificate(bad_replay_cert, C3_V1_SEALED, global_budget_file=source_budget)

    # Tampered CSV content on disposable C3-v1 copy -> caught by custody manifest SHA-256 check.
    (c3_copy / "0004_L1.csv").write_text((c3_copy / "0004_L1.csv").read_text() + "\n")
    reg_copy = tmp_path / "reg_copy.json"
    reg_data = json.loads(source_budget.read_bytes())
    reg_data["generations"][str(c3_copy)] = reg_data["generations"].pop(str(C3_V1_SEALED))
    reg_data["revision_blocks"][C3_REVISION]["L1"] = {str(c3_copy): 110}
    reg_copy.write_text(pilot._encode(reg_data, 2))
    with pytest.raises(ValueError, match="digest"):
        pilot.certify_l1_from_sealed(c3_copy, global_budget_file=reg_copy)

    assert _live_campaign_hashes() == before


def test_turn8_r24_and_exact_c3_v2_l2_live_cli_launch_contract(tmp_path, monkeypatch):
    before = _live_campaign_hashes()

    # 1. Validate verbatim Turn-8 C3-v2 L2 CLI launch contract from repository root.
    with pytest.MonkeyPatch.context() as parse_ctx:
        parse_ctx.chdir(ROOT.parent)
        parsed = cli.parse_args([
            "--mode", "live",
            "--calibration-revision", "C3-v2",
            "--light-chamber-id", "lt-aeon-dlpv",
            "--parent-dir", "workflow/02_p0_pilot/live_lt_aeon_dlpv_c3_v1",
            "--l1-certificate", "workflow/02_p0_pilot/certificates/c3_v1_l1_cert_v1.json",
            "--out-dir", "workflow/02_p0_pilot/live_lt_aeon_dlpv_c3_v2",
            "--global-budget-file", "workflow/02_p0_pilot/pilot_global_budget.json",
            "--blocks", "L2",
            "--max-credits", "145",
            "--recipes", "G255", "B255", "C255",
            "--frames-per-observation", "1",
            "--discard-frames", "0",
            "--settling-wait-ms", "0",
            "--probe-angle-deg", "30",
            "--paired-k-values", "1,10,12",
            "--reference-mode", "auto",
            "--seed", "20261218",
            "--confirm-live",
        ])
    assert parsed.mode == "live" and parsed.confirm_live
    assert parsed.calibration_revision == C3_L2_REVISION
    assert parsed.light_chamber_id == "lt-aeon-dlpv"
    assert parsed.l1_certificate == Path("workflow/02_p0_pilot/certificates/c3_v1_l1_cert_v1.json")
    assert parsed.blocks == ["L2"] and parsed.max_credits == 145
    assert parsed.recipes == ["G255", "B255", "C255"]
    assert parsed.frames_per_observation == 1 and parsed.discard_frames == 0 and parsed.settling_wait_ms == 0
    assert parsed.probe_angle_deg == 30.0 and parsed.paired_k_values == (1, 10, 12)
    assert parsed.reference_mode == "auto" and parsed.seed == 20261218

    # 2. Verify certified L1 & inherited provenance materialize onto fresh C3-v2 child BEFORE preflight checks.
    registry, virtual = _isolated_c3_v2_live_env(tmp_path, monkeypatch, balance=770, cv=.003, startup_s=25.9)
    probe_dir = tmp_path / "c3_v2_materialized_check"
    guard = pilot.CreditGuard(145, calibration_revision=C3_L2_REVISION, l1_certificate=L1_CERT_FILE)
    with guard.locked(probe_dir, "live", "lt-aeon-dlpv", None, C3_V1_SEALED, registry) as pre_state:
        assert guard._previous() == {}
        assert pre_state["l1_entry_ready"] is True and pre_state["l1_certified"] is True
        assert pre_state["L1"]["b_mode"] == [0, 3]
        assert pre_state["L1"]["centered_nominal_signal"] == {"G255": 257.5, "B255": 464.0, "C255": 719.5}
        assert pre_state["operating_contract"]["version"] == pilot.C3_V2_CONTRACT_VERSION
        assert pre_state["operating_contract"]["requested_probe_angle_deg"] == 30.0
        assert pre_state["operating_contract"]["quantized_probe_angle_deg"] == pytest.approx(30.0375)
        assert pilot._ready(pre_state, "L1") is True
        assert pilot._prereq_ready(pre_state, "L2") is True
        assert not pilot._ready(pre_state, "L2")

    # 3. Execute the verbatim Turn-8 C3-v2 L2 CLI end-to-end against isolated /tmp copy + balance=770.
    child_dir = tmp_path / "live_lt_aeon_dlpv_c3_v2"
    exit_code = cli.main([
        "--mode", "live",
        "--calibration-revision", "C3-v2",
        "--light-chamber-id", "lt-aeon-dlpv",
        "--parent-dir", str(C3_V1_SEALED),
        "--l1-certificate", str(L1_CERT_FILE),
        "--out-dir", str(child_dir),
        "--global-budget-file", str(registry),
        "--blocks", "L2",
        "--max-credits", "145",
        "--recipes", "G255", "B255", "C255",
        "--frames-per-observation", "1",
        "--discard-frames", "0",
        "--settling-wait-ms", "0",
        "--probe-angle-deg", "30",
        "--paired-k-values", "1,10,12",
        "--reference-mode", "auto",
        "--seed", "20261218",
        "--confirm-live",
    ])
    assert exit_code == 0
    assert virtual.counter == 1
    result = read(child_dir)
    state = read(child_dir, pilot.BUDGET_FILE)
    updated_reg = json.loads(registry.read_bytes())

    assert result["status"] == result["acquisition_status"] == "complete"
    assert result["wallet_reconciled"] is True
    assert result["automatic_retries"] == 0
    assert result["l0_ready"] is False
    assert result["l1_entry_ready"] is True and result["l1_certified"] is True and result["l2_ready"] is True
    assert state["l1_certified"] is True and state["l2_ready"] is True
    assert list(result["blocks"]) == ["L2"] and "L3" not in result and "L4" not in result
    assert result["reserved_credits"] == 145
    assert result["global_gross_reserved"] == 635
    assert result["global_gross_ceiling"] == updated_reg["global_gross_ceiling"] == 1000
    assert result["c3_v2_gross_ceiling"] == 635 and result["c3_v2_net_ceiling"] == 375
    assert result["provider_reset_refunded_credits"] == 120
    assert result["effective_gross_reserved"] == 515
    assert 230 < result["global_net_spent"] == 230 + result["wallet_delta"] <= 375
    assert virtual.wallet() == 770 - result["wallet_delta"] >= 625
    assert updated_reg["revision_blocks"][C3_L2_REVISION] == {"L2": {str(child_dir): 145}}
    assert result["L2"]["qualified_reference"] == "ir_3_branch_aware"
    assert result["L2"]["fallback_skipped_reason"] == "suppressed_c3_v2_ir_only"
    assert result["L2"]["audits"] == [] and result["L2"]["fallback_validated"] is False
    assert result["session_boot_s"] == pytest.approx(25.9)
    assert pilot._ready(result, "L2") is True

    # 4. Verify resume reload preserves materialized L1, L2, fresh L2 boot, and versioned contract.
    # Because the isolated /tmp registry now records C3-v1's manifest_sha256 while the untouched
    # workspace registry remains pre-C3-v2, bind require_live_budget to the isolated /tmp registry
    # for this reload check (Step 3 above already exercised unpatched require_live_budget).
    with pytest.MonkeyPatch.context() as resume_ctx:
        resume_ctx.setattr(pilot, "require_live_budget", lambda _d, _l, gbf: Path(gbf).resolve())
        resumed_guard = pilot.CreditGuard(145, calibration_revision=C3_L2_REVISION, l1_certificate=L1_CERT_FILE)
        with resumed_guard.locked(child_dir, "live", "lt-aeon-dlpv", None, C3_V1_SEALED, registry) as resumed_prev:
            assert resumed_prev["l1_certified"] is True and resumed_prev["l1_entry_ready"] is True
            assert resumed_prev["L1"]["centered_nominal_signal"] == {"G255": 257.5, "B255": 464.0, "C255": 719.5}
            assert resumed_prev["L2"]["qualified_reference"] == "ir_3_branch_aware"
            assert resumed_prev["session_boot_s"] == pytest.approx(25.9)
            assert pilot._ready(resumed_prev, "L2") is True

    assert _live_campaign_hashes() == before


@pytest.mark.parametrize("outcome", ["complete", "partial", "interrupted"])
def test_turn8_r24_duplicate_reservation_and_sibling_lock(tmp_path, monkeypatch, outcome):
    before = _live_campaign_hashes()
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    _pre_c3_v2_registry(monkeypatch, registry, mode="dry-run")
    first = tmp_path / "c3_v2_first"
    adapter = pilot.MockChamberAdapter(
        hardware_profile=RUN2_PROFILE, cv=0,
        incomplete_reply_on="reference_held_out_1" if outcome == "partial" else None,
    )
    kwargs = dict(
        calibration_revision=C3_L2_REVISION, parent_dir=C3_V1_SEALED, l1_certificate=L1_CERT_FILE,
        global_budget_file=registry, blocks=["L2"], max_credits=145, recipes=COLOR_RECIPES,
        probe_angle_deg=30., paired_k_values=(1, 10, 12),
    )
    if outcome == "interrupted":
        adapter.session = Mock(side_effect=RuntimeError("simulated L2 opening failure"))
        with pytest.raises(RuntimeError, match="simulated L2 opening failure"):
            pilot.run_pilot(first, adapter=adapter, **kwargs)
    else:
        res = pilot.run_pilot(first, adapter=adapter, **kwargs)
        assert res["status"] == outcome

    reg_after = registry.read_bytes()
    assert json.loads(reg_after)["revision_blocks"][C3_L2_REVISION] == {"L2": {str(first): 145}}
    fresh_adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0)
    for target in (first, tmp_path / "c3_v2_sibling"):
        with pytest.raises(pilot.BudgetStop, match="already been reserved"):
            pilot.run_pilot(target, adapter=fresh_adapter, **kwargs)
    assert fresh_adapter.counter == 0
    assert not (tmp_path / "c3_v2_sibling").exists() or not list((tmp_path / "c3_v2_sibling").iterdir())
    assert registry.read_bytes() == reg_after
    assert _live_campaign_hashes() == before


def test_turn8_r24_r25_ledger_block_chamber_queue_angle_and_fresh_child_guards(tmp_path, monkeypatch):
    before = _live_campaign_hashes()

    # 1. Wrong live wallet balance rejected before opening (0 sessions, 0 reserved credits).
    for bad_wallet in (769, 771, 840, 1000, 144):
        with pytest.MonkeyPatch.context() as mp:
            reg_w, virt_w = _isolated_c3_v2_live_env(tmp_path / f"w_{bad_wallet}", mp, balance=bad_wallet)
            out_w = tmp_path / f"w_{bad_wallet}" / "out"
            code = cli.main([
                "--mode", "live", "--calibration-revision", C3_L2_REVISION,
                "--light-chamber-id", "lt-aeon-dlpv", "--parent-dir", str(C3_V1_SEALED),
                "--l1-certificate", str(L1_CERT_FILE), "--out-dir", str(out_w),
                "--global-budget-file", str(reg_w), "--blocks", "L2", "--max-credits", "145",
                "--recipes", *COLOR_RECIPES, "--probe-angle-deg", "30",
                "--paired-k-values", "1,10,12", "--confirm-live",
            ])
            assert code == 1 and virt_w.counter == 0
            assert read(out_w)["status"] == "interrupted" and read(out_w)["reserved_credits"] == 0

    # 2. Release ceilings (635 gross / 375 net) enforce hard bounds on CreditGuard.
    for bad_gross, bad_net in ((491, 230), (490, 231), (635, 230), (490, 375)):
        g = pilot.CreditGuard(145, calibration_revision=C3_L2_REVISION, l1_certificate=L1_CERT_FILE)
        g.other_gross, g.other_net = bad_gross, bad_net
        assert g.available("L2") < 145
        with pytest.raises(pilot.BudgetStop):
            g.commit("L2", 145)

    # 3. Pre-occupied non-empty output directory is rejected (fresh-child enforcement).
    reg_dry = tmp_path / "reg_dry.json"
    _pre_c3_v2_registry(monkeypatch, reg_dry, mode="dry-run")
    non_empty = tmp_path / "not_fresh"
    non_empty.mkdir()
    (non_empty / "stray.txt").write_text("occupied")
    with pytest.raises(ValueError, match="fresh empty child"):
        pilot.run_pilot(
            non_empty, calibration_revision=C3_L2_REVISION, parent_dir=C3_V1_SEALED,
            l1_certificate=L1_CERT_FILE, global_budget_file=reg_dry, blocks=["L2"],
            max_credits=145, recipes=COLOR_RECIPES, probe_angle_deg=30., paired_k_values=(1, 10, 12),
        )

    # 4. Wrong parent generation (RUN1, RUN2, DC_COMPLETED) rejected.
    for bad_parent in (RUN1, RUN2, DC_COMPLETED):
        with pytest.raises(ValueError):
            pilot.run_pilot(
                tmp_path / f"bad_p_{bad_parent.name}", calibration_revision=C3_L2_REVISION,
                parent_dir=bad_parent, l1_certificate=L1_CERT_FILE, global_budget_file=reg_dry,
                blocks=["L2"], max_credits=145, recipes=COLOR_RECIPES,
                probe_angle_deg=30., paired_k_values=(1, 10, 12),
            )

    # 5. CLI rejects --queue, Reserve, Wind, --full-detector-grid, non-L2 blocks, >145 credits,
    # missing --l1-certificate, wrong probe angles (35, 32, 45), vis_fallback, wrong recipe order.
    base = [
        "--mode", "dry-run", "--calibration-revision", C3_L2_REVISION,
        "--parent-dir", str(C3_V1_SEALED), "--l1-certificate", str(L1_CERT_FILE),
        "--out-dir", str(tmp_path / "cli_reject"), "--global-budget-file", str(reg_dry),
        "--blocks", "L2", "--max-credits", "145", "--recipes", *COLOR_RECIPES,
        "--probe-angle-deg", "30", "--paired-k-values", "1,10,12",
    ]
    for bad_override in (
        ["--queue"],
        ["--blocks", "L1"],
        ["--blocks", "L2,L3"],
        ["--blocks", "L2,L4"],
        ["--blocks", "L2,Reserve"],
        ["--blocks", "Reserve"],
        ["--blocks", "W0"],
        ["--wind-chamber-id", "wt-offline"],
        ["--full-detector-grid"],
        ["--max-credits", "146"],
        ["--probe-angle-deg", "35"],
        ["--probe-angle-deg", "32"],
        ["--probe-angle-deg", "45"],
        ["--reference-mode", "vis_fallback"],
        ["--recipes", "B255", "G255", "C255"],
        ["--frames-per-observation", "4"],
        ["--discard-frames", "1"],
        ["--settling-wait-ms", "10"],
    ):
        with pytest.raises(SystemExit):
            cli.parse_args(base + bad_override)

    # Missing --l1-certificate for C3-v2 or supplying --l1-certificate to C3-v1 rejected.
    no_cert = [a for i, a in enumerate(base) if a != "--l1-certificate" and (i == 0 or base[i - 1] != "--l1-certificate")]
    with pytest.raises(SystemExit):
        cli.parse_args(no_cert)
    with pytest.raises(SystemExit):
        cli.parse_args([
            "--mode", "dry-run", "--calibration-revision", C3_REVISION,
            "--parent-dir", str(DC_COMPLETED), "--l1-certificate", str(L1_CERT_FILE),
            "--out-dir", str(tmp_path / "c3v1_cert"), "--global-budget-file", str(reg_dry),
            "--blocks", "L1", "--max-credits", "110", "--recipes", *COLOR_RECIPES,
        ])
    assert _live_campaign_hashes() == before


def test_turn8_r26_r27_upper_knot_bracketing_30_0375_residuals_and_split_watchdog(tmp_path, monkeypatch):
    before = _live_campaign_hashes()
    reg = tmp_path / pilot.GLOBAL_BUDGET_FILE
    _pre_c3_v2_registry(monkeypatch, reg, mode="dry-run")
    out_dir = tmp_path / "c3_v2_r26_r27"
    adapter = pilot.MockChamberAdapter(
        hardware_profile=RUN2_PROFILE, cv=0, startup_s=26.15, pre_opening_s=2.76, request_latency_s=1.5,
    )
    res = pilot.run_pilot(
        out_dir, calibration_revision=C3_L2_REVISION, light_chamber_id="lt-aeon-dlpv",
        parent_dir=C3_V1_SEALED, l1_certificate=L1_CERT_FILE, global_budget_file=reg,
        blocks=["L2"], max_credits=145, recipes=COLOR_RECIPES, probe_angle_deg=30.,
        paired_k_values=(1, 10, 12), seed=20261218, adapter=adapter,
    )
    assert res["status"] == "complete"
    l2 = res["L2"]

    # R26: Exact IR upper-knot commands from constrained_commanded_fit["ir_3"]["theta_0_deg"].
    assert l2["upper_knot_commands_deg"] == {
        "G255": {"minus_0_25": pytest.approx(-2.3625), "plus_0_25": pytest.approx(-1.8000)},
        "B255": {"minus_0_25": pytest.approx(-2.2500), "plus_0_25": pytest.approx(-1.8000)},
        "C255": {"minus_0_25": pytest.approx(-2.2500), "plus_0_25": pytest.approx(-1.8000)},
    }
    for recipe in COLOR_RECIPES:
        assert set(l2["upper_knot_branches"][recipe].values()) == {"pos", "neg"}
        for branch_knots in l2["f_cal_by_branch"][recipe].values():
            assert branch_knots["monotone"] is True and branch_knots["extrapolate"] is False

    # Training retains +-35 and +-45 knots; held-out uses +-30.0375 and non-empty _signed_residuals().
    train_df = _raw_batch(out_dir, "reference_train")
    center = res["L1"]["pol_1_center_deg"]
    for knot_deg in (-90., -45., -35., 35., 45., 90.):
        assert np.isclose(train_df.pol_1, center + knot_deg).any()
    assert l2["requested_probe_angle_deg"] == 30.0
    assert l2["quantized_probe_angle_deg"] == pytest.approx(30.0375)
    held_angles = {c["angle"] for c in l2["held_out"]}
    assert 30.0375 in held_angles and -30.0375 in held_angles
    assert 35.0 not in held_angles and -35.0 not in held_angles
    assert set(l2["signed_angle_residuals"]) == {"30.0375", "45", "d"}
    for mode_key in "AB":
        entry = l2["signed_angle_residuals"]["30.0375"][mode_key]
        assert math.isfinite(entry["plus"]["mean_bias"]) and math.isfinite(entry["minus"]["mean_bias"])
        assert math.isfinite(entry["bias_plus_minus"])

    # R27: 216 + 216 + 216 split well below 60 s SDK watchdog, exact concatenation & timing provenance.
    tp = l2["timing_provenance"]
    assert tp["sdk_watchdog_timeout_s"] == 60.0
    assert tp["all_submissions_below_watchdog"] is True
    assert tp["total_raw_frames"] == 648
    assert tp["session_boot_s"] == res["session_boot_s"] == pytest.approx(26.15)
    assert tp["inherited_l1_session_boot_s"] == pytest.approx(26.15387078601634)
    assert [s["label"] for s in tp["submissions"]] == [
        "reference_train", "reference_held_out_-1", "reference_held_out_1"
    ]
    assert [s["rows"] for s in tp["submissions"]] == [216, 216, 216]
    assert all(25.0 < s["wall_s"] < 40.0 < pilot.HTTP_TIMEOUT_S for s in tp["submissions"])
    assert all(25.0 < s["estimate_s"] < 40.0 < pilot.HTTP_TIMEOUT_S for s in tp["submissions"])
    # Notice combined held-out would have exceeded 60 s (> HTTP_TIMEOUT_S).
    assert tp["submissions"][1]["estimate_s"] + tp["submissions"][2]["estimate_s"] > pilot.HTTP_TIMEOUT_S
    assert [c["approach"] for c in l2["cycles"]] == [-1] * 27 + [1] * 27

    # R26 negative check: if both +-0.25 upper knots fall on the same encoder branch, L2 stops!
    orig_light = pilot._MockSession._light

    def collapse_upper_branch(self, frame):
        orig_light(self, frame)
        if self.owner.current_label == "reference_train":
            near_peak = frame.pol_1.between(-3.0, -1.0)
            frame.loc[near_peak, "angle_1_digital"] = -5.0  # x_enc = +5.0 > theta_0_ir -> all "pos"

    reg2 = tmp_path / "reg_collapse.json"
    _pre_c3_v2_registry(monkeypatch, reg2, mode="dry-run")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pilot._MockSession, "_light", collapse_upper_branch)
        bad_br = pilot.run_pilot(
            tmp_path / "collapse_out", calibration_revision=C3_L2_REVISION, light_chamber_id="lt-aeon-dlpv",
            parent_dir=C3_V1_SEALED, l1_certificate=L1_CERT_FILE, global_budget_file=reg2,
            blocks=["L2"], max_credits=145, recipes=COLOR_RECIPES, probe_angle_deg=30.,
            paired_k_values=(1, 10, 12), adapter=pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0),
        )
    assert bad_br["status"] == "partial"
    assert "opposite encoder branches" in bad_br["blocks"]["L2"]["attempts"][0]["reason"]
    assert not pilot._ready(bad_br, "L2")

    # R27 adaptive timing recheck before reference_held_out_1 dispatch: if reference_held_out_-1
    # consumes almost all remaining deadline, reference_held_out_1 is withheld cleanly before cleanup.
    reg3 = tmp_path / "reg_slow.json"
    _pre_c3_v2_registry(monkeypatch, reg3, mode="dry-run")
    slow_adapter = pilot.MockChamberAdapter(hardware_profile=RUN2_PROFILE, cv=0, startup_s=26.15)
    orig_submit = pilot._MockSession._submit_instructions

    def stall_half_1(self, instructions):
        df = orig_submit(self, instructions)
        if self.owner.current_label == "reference_held_out_-1":
            self.owner.now = self.end - 25.0  # < ~31 s + 6 s cleanup needed for reference_held_out_1
        return df

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pilot._MockSession, "_submit_instructions", stall_half_1)
        stalled = pilot.run_pilot(
            tmp_path / "stalled_out", calibration_revision=C3_L2_REVISION, light_chamber_id="lt-aeon-dlpv",
            parent_dir=C3_V1_SEALED, l1_certificate=L1_CERT_FILE, global_budget_file=reg3,
            blocks=["L2"], max_credits=145, recipes=COLOR_RECIPES, probe_angle_deg=30.,
            paired_k_values=(1, 10, 12), adapter=slow_adapter,
        )
    assert stalled["status"] == "partial"
    assert "Insufficient time for reference_held_out_1 plus cleanup" in (
        stalled["blocks"]["L2"]["attempts"][0]["reason"]
    )
    dispatched = [e["label"] for e in events(tmp_path / "stalled_out") if e["event"] == "dispatch"]
    assert dispatched == ["reference_train", "reference_held_out_-1"]
    assert _live_campaign_hashes() == before


@pytest.mark.parametrize(
    "failure_mode",
    ["ir_drift_qual_fail", "floor_violation", "unsupported_ir", "incomplete_half_1", "censored_floor_bound"],
)
def test_turn8_r28_r29_suppressed_vis_fallback_and_l2_failure_modes_exit_nonzero(
    tmp_path, monkeypatch, failure_mode
):
    before = _live_campaign_hashes()
    registry, virtual = _isolated_c3_v2_live_env(tmp_path, monkeypatch, balance=770, cv=0, startup_s=10.0)
    orig_light = pilot._MockSession._light

    if failure_mode == "ir_drift_qual_fail":
        # Even with startup_s=10.0 (~72 s remaining in 145 s session — plenty of time for a 54 s
        # VIS fallback!) and all 648 rows remaining strictly inside IR support, C3-v2 MUST suppress
        # randomized_switch_and_sham, fail L2 on conditional bias >= 0.01, and exit 1.
        def in_support_ir_bias(self, frame):
            orig_light(self, frame)
            if pilot._is_reference_held_out_label(self.owner.current_label):
                mid = frame.pol_1.between(20., 55.) & frame[list(pilot.RGB)].ne(0).any(axis=1)
                frame.loc[mid, "ir_3"] = frame.loc[mid, "ir_3"] + 45

        monkeypatch.setattr(pilot._MockSession, "_light", in_support_ir_bias)
    elif failure_mode == "floor_violation":
        def hit_floor(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "reference_held_out_-1":
                row = frame.index[frame.pol_1.between(25., 32.) & frame[list(pilot.RGB)].ne(0).any(axis=1)][0]
                frame.loc[row, "vis_3"] = 0

        monkeypatch.setattr(pilot._MockSession, "_light", hit_floor)
    elif failure_mode == "unsupported_ir":
        def spike_ir(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "reference_held_out_1":
                row = frame.index[frame.pol_1.abs().lt(5) & frame[list(pilot.RGB)].ne(0).any(axis=1)][0]
                frame.loc[row, "ir_3"] = 25000

        monkeypatch.setattr(pilot._MockSession, "_light", spike_ir)
    elif failure_mode == "incomplete_half_1":
        virtual.incomplete_reply_on = "reference_held_out_-1"
    elif failure_mode == "censored_floor_bound":
        def bad_extinction_ir(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "reference_held_out_1":
                crossed = (frame.pol_1 - (-1.9125)).abs() >= 88
                # Hit vis_3 dark floor while ir_3 predicts high VIS (> 0.04 error bound).
                frame.loc[crossed, "vis_3"] = 0
                frame.loc[crossed, "ir_3"] = 450

        monkeypatch.setattr(pilot._MockSession, "_light", bad_extinction_ir)

    out_dir = tmp_path / f"c3_v2_fail_{failure_mode}"
    code = cli.main([
        "--mode", "live",
        "--calibration-revision", "C3-v2",
        "--light-chamber-id", "lt-aeon-dlpv",
        "--parent-dir", str(C3_V1_SEALED),
        "--l1-certificate", str(L1_CERT_FILE),
        "--out-dir", str(out_dir),
        "--global-budget-file", str(registry),
        "--blocks", "L2",
        "--max-credits", "145",
        "--recipes", "G255", "B255", "C255",
        "--frames-per-observation", "1",
        "--discard-frames", "0",
        "--settling-wait-ms", "0",
        "--probe-angle-deg", "30",
        "--paired-k-values", "1,10,12",
        "--reference-mode", "auto",
        "--seed", "20261218",
        "--confirm-live",
    ])
    assert code == 1
    res = read(out_dir)
    assert res["status"] == "partial"
    assert res["wallet_reconciled"] is True
    assert res["l2_ready"] is False
    assert res["L2"]["qualified_reference"] is None
    assert res["L2"]["fallback_validated"] is False
    assert res["L2"]["audits"] == []
    assert not any(e.get("label") == "randomized_switch_and_sham" for e in events(out_dir))
    assert not pilot._ready(res, "L2")
    if failure_mode == "ir_drift_qual_fail":
        assert res["L2"]["timing_provenance"]["total_raw_frames"] == 648
        assert res["L2"]["max_conditional_bias"] >= pilot.EPSILON_L / 4
        assert res["blocks"]["L2"]["attempts"][0]["reason"] == (
            "Branch-aware IR reference failed qualification under C3-v2"
        )
    assert res["L2"]["fallback_skipped_reason"] == "suppressed_c3_v2_ir_only"
    if failure_mode == "censored_floor_bound":
        assert res["L2"]["near_extinction_floor_rows"]["max_error_bound"] >= pilot.EPSILON_L
        assert res["L2"]["max_prediction_error"] >= pilot.EPSILON_L
    if failure_mode in ("floor_violation", "incomplete_half_1"):
        dispatched = [e["label"] for e in events(out_dir) if e["event"] == "dispatch"]
        assert "reference_held_out_1" not in dispatched
    assert _live_campaign_hashes() == before


# Turn-10 Pre-L3 Promotion & Offline L2 Certification Regression Suite (R30-R37)

import certify_l2_offline as l2_cert_cli


def _pre_c3_v3_registry(monkeypatch, target=None, *, mode="dry-run"):
    """Replay the 635-credit pre-C3-v3 snapshot for historical Turn-10/11 mock tests."""
    source = RUN2.parent / pilot.GLOBAL_BUDGET_FILE
    read_registry = getattr(pilot._read_registry, "_orig_fn", pilot._read_registry)
    original = read_registry(source, "live")
    pre_gens = (
        RUN1, RUN2, DC_INTERRUPTED, DC_RETRY_INTERRUPTED, DC_COMPLETED, C3_V1_SEALED, C3_V2_SEALED
    )
    entries = {
        str(path): {k: v for k, v in original["generations"][str(path)].items()
                    if not (path == C3_V2_SEALED and k == "manifest_sha256")}
        for path in pre_gens
    }
    pre_revs = (pilot.CALIBRATION_REVISION, *pilot.DC_REVISIONS, C3_REVISION, C3_L2_REVISION)
    index = {rev: original["revision_blocks"][rev] for rev in pre_revs}
    snapshot = dict(
        original,
        generations=entries,
        revision_blocks=index,
        global_gross_reserved=sum(entry["reserved_credits"] for entry in entries.values()),
        global_net_spent=sum(entry["wallet_delta"] for entry in entries.values()),
    )
    assert snapshot["global_gross_reserved"] == 635 and snapshot["global_net_spent"] == 343

    def read_snapshot(path, req_mode):
        if Path(path).resolve() == source.resolve() and req_mode == "live":
            return json.loads(json.dumps(snapshot))
        return read_registry(path, req_mode)

    read_snapshot._orig_fn = read_registry
    monkeypatch.setattr(pilot, "_read_registry", read_snapshot)
    if target is not None:
        out_data = dict(json.loads(json.dumps(snapshot)), mode=mode)
        Path(target).write_text(pilot._encode(out_data, 2))
    return snapshot


def _isolated_c3_v3_live_env(
    tmp_path, monkeypatch, *, balance=657, cv=.003, startup_s=26.078, request_latency_s=1.5
):
    """Stub live transport against an isolated tmp_path copy of the 635-credit pre-C3-v3 budget."""
    source = RUN2.parent / pilot.GLOBAL_BUDGET_FILE
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    registry.parent.mkdir(parents=True, exist_ok=True)
    _pre_c3_v3_registry(monkeypatch, registry, mode="live")
    lineage_fn = getattr(pilot._parent_lineage, "_orig_fn", pilot._parent_lineage)

    def local_parent(parent, mode, path, *, dc=False, **kwargs):
        assert Path(path).resolve().is_relative_to(tmp_path.resolve())
        fields, calibration = lineage_fn(parent, mode, source, dc=dc, **kwargs)
        return fields, dict(calibration, global_budget_file=str(path))

    local_parent._orig_fn = lineage_fn
    monkeypatch.setattr(pilot, "_parent_lineage", local_parent)
    virtual = pilot.MockChamberAdapter(
        hardware_profile=C3_PROFILE, cv=cv, startup_s=startup_s, request_latency_s=request_latency_s,
    )
    virtual.balance = balance
    monkeypatch.setattr(pilot, "LiveChamberAdapter", lambda _: virtual)
    return registry, virtual


def test_turn10_r30_r36_offline_l2_certificate_determinism_null_settling_and_tampering_rejection(tmp_path):
    before = _live_campaign_hashes()
    assert L1_CERT_FILE.is_file() and L2_CERT_FILE.is_file()
    source_budget = RUN2.parent / pilot.GLOBAL_BUDGET_FILE

    # 1. Verify legacy L1 certificate CLI still reproduces c3_v1_l1_cert_v1.json byte-for-byte.
    l1_check = tmp_path / "certs" / "c3_v1_recheck.json"
    assert cert_cli.main([
        "--c3-v1-dir", str(C3_V1_SEALED),
        "--global-budget-file", str(source_budget),
        "--out", str(l1_check),
    ]) == 0
    assert l1_check.read_bytes() == L1_CERT_FILE.read_bytes()
    assert json.loads(l1_check.read_text(encoding="utf8"))["certificate_sha256"] == (
        "8650bcbd2e92d32709ff4654143d0ab9e6147e43199f5feeff04414e55cb2904"
    )

    # 2. Verify deterministic L2 certificate generation matches worktree and off-worktree archive byte-for-byte.
    cert_tmp_1 = tmp_path / "certs" / "c3_v2_l2_cert_1.json"
    cert_tmp_2 = tmp_path / "certs" / "c3_v2_l2_cert_2.json"
    assert l2_cert_cli.main([
        "--c3-v2-dir", str(C3_V2_SEALED),
        "--l1-certificate", str(L1_CERT_FILE),
        "--global-budget-file", str(source_budget),
        "--out", str(cert_tmp_1),
    ]) == 0
    assert l2_cert_cli.main([
        "--c3-v2-dir", str(C3_V2_SEALED),
        "--l1-certificate", str(L1_CERT_FILE),
        "--global-budget-file", str(source_budget),
        "--out", str(cert_tmp_2),
    ]) == 0
    assert cert_tmp_1.read_bytes() == cert_tmp_2.read_bytes() == L2_CERT_FILE.read_bytes()

    archive_cert = Path(
        "/home/erzhu419/mine_code/Asumption Agent/data/track_b_live_archive/certificates/c3_v2_l2_cert_v1.json"
    )
    if archive_cert.is_file():
        assert archive_cert.read_bytes() == L2_CERT_FILE.read_bytes()

    verified = pilot.verify_l2_certificate(
        L2_CERT_FILE, C3_V2_SEALED, l1_certificate=L1_CERT_FILE, global_budget_file=source_budget, mode="live"
    )
    assert verified["certificate_version"] == pilot.C3_L2_CERT_VERSION == "C3-v2-L2-CERT-v1"
    assert verified["session_id"] == pilot.C3_V2_SESSION_ID == "ba5f554e-b861-4407-9020-33c3145d7f81"
    assert verified["acquisition_complete"] is True
    assert verified["original_gate_passed"] is False
    assert verified["qualified_reference"] is None
    assert verified["l2_ready"] is False
    assert verified["candidate_reference"] == "ir_3_branch_aware"
    assert verified["eligible_for_l3_transfer_check"] is True
    assert verified["authorized_child_revision"] == C3_L3_REVISION == "C3-v3"
    assert verified["authorized_child_blocks"] == ["L3"]
    assert read(C3_V2_SEALED)["status"] == "partial"
    assert read(C3_V2_SEALED)["l2_ready"] is False

    gate = verified["gate_reproduction"]
    assert gate["original_gate_passed"] is False
    assert gate["max_conditional_bias"] == pytest.approx(0.01017403308363697)
    assert gate["max_switch_transient"] == pytest.approx(0.010163107756187877)
    assert gate["max_settled_conditional_bias"] == pytest.approx(0.007859345365696992)
    assert gate["max_first_obs_error"] == pytest.approx(0.02147815844761622)
    assert gate["max_prediction_error"] == pytest.approx(0.02147815844761622)
    assert gate["censored_near_extinction_max_error_bound"] == pytest.approx(0.003783828708458787)
    assert len(gate["exceeded_conditional_bias_cells"]) == 1
    assert len(gate["exceeded_switch_transient_cells"]) == 1
    assert (
        gate["exceeded_conditional_bias_cells"][0]["level"],
        gate["exceeded_conditional_bias_cells"][0]["angle"],
        gate["exceeded_conditional_bias_cells"][0]["mode"],
    ) == ("B255", 30.0375, "A")
    assert (
        gate["exceeded_switch_transient_cells"][0]["level"],
        gate["exceeded_switch_transient_cells"][0]["angle"],
        gate["exceeded_switch_transient_cells"][0]["mode"],
    ) == ("C255", 30.0375, "B")
    assert verified["L2"]["timing_provenance"]["total_raw_frames"] == 648
    assert [s["rows"] for s in verified["L2"]["timing_provenance"]["submissions"]] == [216, 216, 216]
    assert verified["l2_cadence_diagnostics"]["no_intervention_median_s"] == pytest.approx(0.1110058, abs=1e-6)
    assert verified["l2_cadence_diagnostics"]["stationary_intervention_median_s"] == pytest.approx(0.1380123, abs=1e-6)
    assert verified["boot_provenance"]["session_boot_s"] == pytest.approx(26.07837218901841, abs=1e-6)
    assert verified["upstream_spectral_monitoring"]["evaluator_only"] is True
    assert len(verified["upstream_spectral_monitoring"]["by_submission"]) == 3

    # 3. R36: Near-extinction +-90 deg cells emit JSON null (None) for fractional fields, never 1e9 artifacts.
    settling_cells = verified["L2"]["public_vis_settling"]["cells"]
    settling_summary = verified["L2"]["public_vis_settling"]["summary"]
    near_ext = [c for c in settling_cells if c["settled_tail_2_3_net"] <= 1e-9]
    pos_tail = [c for c in settling_cells if c["settled_tail_2_3_net"] > 1e-9]
    assert len(settling_cells) == 108 and len(near_ext) == 16 and len(pos_tail) == 92
    assert all(c["row0_vs_tail_2_3_frac"] is None and c["row1_vs_tail_2_3_frac"] is None for c in near_ext)
    assert all(math.isfinite(c["row0_minus_tail_2_3_counts"]) for c in near_ext)
    assert all(math.isfinite(c["scaled_first_obs_vs_tail"]) for c in near_ext)
    assert settling_summary["overall"]["cells"] == 108
    assert settling_summary["overall"]["valid_frac_cells"] == 92
    assert settling_summary["overall"]["excluded_near_extinction_cells"] == 16
    assert abs(settling_summary["overall"]["max_abs_row0_vs_tail_2_3_frac"]) < 10.0

    # Unit check when ALL cells in a bucket have near-zero/negative tail_net -> fractional stats are None.
    dark_only = [
        dict(
            level="B255", mode=[1, 3], direction=1, offset=90.0, optical_transition="sham",
            mechanical_changed=True, settled_tail_2_3_net=tail_val,
            row0_minus_tail_2_3_counts=-1.5, row1_minus_tail_2_3_counts=-0.5,
            row0_vs_tail_2_3_frac=pilot._four_frame_frac(-1.5, tail_val),
            row1_vs_tail_2_3_frac=pilot._four_frame_frac(-0.5, tail_val),
            scaled_first_obs_vs_tail=-1.5 / 719.5,
        )
        for tail_val in (0.0, -0.5, 1e-12)
    ]
    dark_sum = pilot._summarize_four_frame_settling(dark_only)["overall"]
    assert dark_sum["cells"] == 3
    assert dark_sum["valid_frac_cells"] == 0 and dark_sum["excluded_near_extinction_cells"] == 3
    assert dark_sum["mean_row0_vs_tail_2_3_frac"] is None
    assert dark_sum["max_abs_row0_vs_tail_2_3_frac"] is None
    assert dark_sum["mean_row0_minus_tail_2_3_counts"] == pytest.approx(-1.5)
    assert dark_sum["mean_scaled_first_obs_vs_tail"] == pytest.approx(-1.5 / 719.5)

    # 4. Output inside sealed C3-v2/C3-v1 or overwriting budget/L1 cert MUST be rejected.
    c3_v2_copy = shutil.copytree(C3_V2_SEALED, tmp_path / "c3_v2_copy")
    for bad_out in (c3_v2_copy / "inside_l2.json", source_budget, L1_CERT_FILE):
        with pytest.raises(ValueError):
            l2_cert_cli.main([
                "--c3-v2-dir", str(c3_v2_copy),
                "--l1-certificate", str(L1_CERT_FILE),
                "--global-budget-file", str(source_budget),
                "--out", str(bad_out),
            ])

    # 5. Tampered L2 cert (without and with recomputed digest, or non-null qualified_reference) MUST fail.
    bad_digest = tmp_path / "bad_l2_digest.json"
    t1 = json.loads(cert_tmp_1.read_text(encoding="utf8"))
    t1["gate_reproduction"]["max_conditional_bias"] = 0.009
    bad_digest.write_text(pilot._encode(t1, 2))
    with pytest.raises(ValueError, match="self-integrity digest"):
        pilot.verify_l2_certificate(
            bad_digest, C3_V2_SEALED, l1_certificate=L1_CERT_FILE, global_budget_file=source_budget
        )

    bad_replay = tmp_path / "bad_l2_replay.json"
    t2 = json.loads(cert_tmp_1.read_text(encoding="utf8"))
    t2["gate_reproduction"]["max_conditional_bias"] = 0.009
    t2.pop("certificate_sha256")
    t2["certificate_sha256"] = pilot._sha(pilot._canonical_json_bytes(t2))
    bad_replay.write_text(pilot._encode(t2, 2))
    with pytest.raises(ValueError, match="disagrees with sealed C3-v2"):
        pilot.verify_l2_certificate(
            bad_replay, C3_V2_SEALED, l1_certificate=L1_CERT_FILE, global_budget_file=source_budget
        )

    for illegal_patch in (
        {"qualified_reference": "ir_3_branch_aware"},
        {"l2_ready": True},
        {"original_gate_passed": True},
        {"authorized_child_blocks": ["L3", "L4"]},
        {"authorized_child_revision": "C3-v4"},
    ):
        bad_sem = tmp_path / "bad_l2_sem.json"
        t3 = json.loads(cert_tmp_1.read_text(encoding="utf8"))
        t3.update(illegal_patch)
        t3.pop("certificate_sha256")
        t3["certificate_sha256"] = pilot._sha(pilot._canonical_json_bytes(t3))
        bad_sem.write_text(pilot._encode(t3, 2))
        with pytest.raises(ValueError):
            pilot.verify_l2_certificate(
                bad_sem, C3_V2_SEALED, l1_certificate=L1_CERT_FILE, global_budget_file=source_budget
            )

    # 6. Tampered raw L2 CSV on disposable C3-v2 copy MUST fail custody SHA-256 verification.
    (c3_v2_copy / "0002_L2.csv").write_text((c3_v2_copy / "0002_L2.csv").read_text() + "\n")
    reg_copy = tmp_path / "reg_c3v2_tampered.json"
    reg_data = json.loads(source_budget.read_bytes())
    reg_data["generations"][str(c3_v2_copy)] = reg_data["generations"].pop(str(C3_V2_SEALED))
    reg_data["revision_blocks"][C3_L2_REVISION]["L2"] = {str(c3_v2_copy): 145}
    reg_copy.write_text(pilot._encode(reg_data, 2))
    with pytest.raises(ValueError, match="digest"):
        pilot.certify_l2_from_sealed(
            c3_v2_copy, l1_certificate=L1_CERT_FILE, global_budget_file=reg_copy
        )

    assert _live_campaign_hashes() == before


def test_turn10_r31_to_r35_exact_c3_v3_l3_cli_contract_entry_check_quantization_and_schedule(
    tmp_path, monkeypatch
):
    before = _live_campaign_hashes()

    # 1. Validate verbatim Turn-10 C3-v3 L3 CLI launch contract from repository root.
    with pytest.MonkeyPatch.context() as parse_ctx:
        parse_ctx.chdir(ROOT.parent)
        parsed = cli.parse_args([
            "--mode", "live",
            "--calibration-revision", "C3-v3",
            "--light-chamber-id", "lt-aeon-dlpv",
            "--parent-dir", "workflow/02_p0_pilot/live_lt_aeon_dlpv_c3_v2",
            "--l1-certificate", "workflow/02_p0_pilot/certificates/c3_v1_l1_cert_v1.json",
            "--l2-certificate", "workflow/02_p0_pilot/certificates/c3_v2_l2_cert_v1.json",
            "--out-dir", "workflow/02_p0_pilot/live_lt_aeon_dlpv_c3_v3",
            "--global-budget-file", "workflow/02_p0_pilot/pilot_global_budget.json",
            "--blocks", "L3",
            "--max-credits", "120",
            "--recipes", "G255", "B255", "C255",
            "--frames-per-observation", "1",
            "--discard-frames", "0",
            "--settling-wait-ms", "0",
            "--probe-angle-deg", "30",
            "--paired-k-values", "1,10,12",
            "--reference-mode", "auto",
            "--seed", "20261218",
            "--confirm-live",
        ])
    assert parsed.mode == "live" and parsed.confirm_live
    assert parsed.calibration_revision == C3_L3_REVISION
    assert parsed.light_chamber_id == "lt-aeon-dlpv"
    assert parsed.l1_certificate == Path("workflow/02_p0_pilot/certificates/c3_v1_l1_cert_v1.json")
    assert parsed.l2_certificate == Path("workflow/02_p0_pilot/certificates/c3_v2_l2_cert_v1.json")
    assert parsed.blocks == ["L3"] and parsed.max_credits == 120
    assert parsed.recipes == ["G255", "B255", "C255"]
    assert parsed.frames_per_observation == 1 and parsed.discard_frames == 0 and parsed.settling_wait_ms == 0
    assert parsed.probe_angle_deg == 30.0 and parsed.paired_k_values == (1, 10, 12)
    assert parsed.reference_mode == "auto" and parsed.seed == 20261218

    # 2. Verify pre-preflight materialization preserves l2_ready=False & qualified_reference=None
    # while enabling the C3-v3 provisional reference accessor exclusively for L3.
    registry, virtual = _isolated_c3_v3_live_env(tmp_path, monkeypatch, balance=657, cv=.003, startup_s=26.078)
    probe_dir = tmp_path / "c3_v3_materialized_check"
    guard = pilot.CreditGuard(
        120, calibration_revision=C3_L3_REVISION, l1_certificate=L1_CERT_FILE, l2_certificate=L2_CERT_FILE
    )
    with guard.locked(probe_dir, "live", "lt-aeon-dlpv", None, C3_V2_SEALED, registry) as pre_state:
        assert guard._previous() == {}
        assert pre_state["l1_entry_ready"] is True and pre_state["l1_certified"] is True
        assert pre_state["l2_evidence_certified"] is True
        assert pre_state["l2_ready"] is False
        assert pre_state["L2"]["qualified_reference"] is None
        assert pilot._ready(pre_state, "L1") is True
        assert pilot._ready(pre_state, "L2") is False
        assert pilot._active_l3_provisional_reference(pre_state) == "ir_3_branch_aware"
        assert pilot._effective_reference(pre_state, block="L3") == "ir_3_branch_aware"
        assert pilot._effective_reference(pre_state, block="L4") is None
        assert pilot._prereq_ready(pre_state, "L3") is True
        assert pilot._prereq_ready(pre_state, "L4") is False
        assert pilot.carryover_channel(pre_state) == "nominal_vis_3"

    # 3. Execute the verbatim Turn-10 C3-v3 L3 CLI end-to-end against isolated /tmp budget + balance=657.
    child_dir = tmp_path / "live_lt_aeon_dlpv_c3_v3"
    exit_code = cli.main([
        "--mode", "live",
        "--calibration-revision", "C3-v3",
        "--light-chamber-id", "lt-aeon-dlpv",
        "--parent-dir", str(C3_V2_SEALED),
        "--l1-certificate", str(L1_CERT_FILE),
        "--l2-certificate", str(L2_CERT_FILE),
        "--out-dir", str(child_dir),
        "--global-budget-file", str(registry),
        "--blocks", "L3",
        "--max-credits", "120",
        "--recipes", "G255", "B255", "C255",
        "--frames-per-observation", "1",
        "--discard-frames", "0",
        "--settling-wait-ms", "0",
        "--probe-angle-deg", "30",
        "--paired-k-values", "1,10,12",
        "--reference-mode", "auto",
        "--seed", "20261218",
        "--confirm-live",
    ])
    assert exit_code == 0
    assert virtual.counter == 1
    result = read(child_dir)
    state = read(child_dir, pilot.BUDGET_FILE)
    updated_reg = json.loads(registry.read_bytes())

    # R31 assertions: strict L2 non-qualification & 120-credit C3-v3 budget envelope.
    assert result["status"] == result["acquisition_status"] == "complete"
    assert result["wallet_reconciled"] is True
    assert result["automatic_retries"] == 0
    assert result["l0_ready"] is False
    assert result["l1_entry_ready"] is True and result["l1_certified"] is True
    assert result["l2_evidence_certified"] is True
    assert result["l2_ready"] is False and state["l2_ready"] is False
    assert result["L2"]["qualified_reference"] is None
    assert pilot._ready(result, "L2") is False
    assert pilot._prereq_ready(result, "L4") is False
    assert pilot.carryover_channel(result) == "nominal_vis_3"
    assert list(result["blocks"]) == ["L3"] and "L4" not in result
    assert result["reserved_credits"] == 120
    assert result["global_gross_reserved"] == 755
    assert result["c3_v3_gross_ceiling"] == 755
    assert result["c3_v3_net_ceiling"] == 463
    assert result["c3_v3_min_wallet_credits"] == 537
    assert result["provider_reset_refunded_credits"] == 120
    assert result["effective_gross_reserved"] == 635
    assert 343 < result["global_net_spent"] == 343 + result["wallet_delta"] <= 463
    assert virtual.wallet() == 657 - result["wallet_delta"] >= 537
    assert updated_reg["revision_blocks"][C3_L3_REVISION] == {"L3": {str(child_dir): 120}}

    # R32 assertions: exact 84-frame entry check layout & preserved diagnostic RNG stream.
    l3 = result["L3"]
    entry = l3["entry_check"]
    assert entry["passed"] is True and entry["failed_checks"] == []
    assert entry["retroactive_l2_qualification_mutation"] is False
    assert entry["total_frames"] == 84
    assert (entry["conditioning_frames"], entry["targeted_frames"], entry["restoration_frames"]) == (48, 32, 4)
    assert entry["target_offset_deg"] == pytest.approx(30.0375)
    assert entry["target_pol_1_deg"] == pytest.approx(28.125)
    assert abs(entry["b255_nominal_mean_first_obs_bias"]) < 0.010
    assert abs(entry["c255_reduced_mean_switch_transient"]) < 0.010
    assert entry["max_first_obs_abs_error"] < 0.040
    assert entry["max_settled_abs_error"] < 0.040
    assert entry["conditioning_tail_passed"] is True
    assert entry["restoration_passed"] is True
    assert entry["gate_checks"]["conditioning_tail_4_abs_error_lt_0_040"] is True
    assert entry["gate_checks"]["restoration_4_abs_error_lt_0_040"] is True
    assert entry["max_conditioning_tail_abs_error"] < 0.040
    assert entry["max_restoration_abs_error"] < 0.040
    assert [c["row"] for c in entry["conditioning_tail_checks"]] == [44, 45, 46, 47]
    assert [c["row"] for c in entry["restoration_checks"]] == [80, 81, 82, 83]
    assert all(
        c["passed"] is True and c["supported"] is True and c["abs_error"] < 0.040
        for c in entry["conditioning_tail_checks"] + entry["restoration_checks"]
    )

    entry_df = _raw_batch(child_dir, "l3_entry_check")
    assert len(entry_df) == 84
    assert np.allclose(entry_df.pol_2, 0.0, atol=pilot.POL_READBACK_ATOL_DEG)
    assert np.allclose(entry_df.pol_1.iloc[0:48], -1.9125, atol=pilot.POL_READBACK_ATOL_DEG)
    assert np.allclose(entry_df.pol_1.iloc[48:80], 28.125, atol=pilot.POL_READBACK_ATOL_DEG)
    assert np.allclose(entry_df.pol_1.iloc[80:84], -1.9125, atol=pilot.POL_READBACK_ATOL_DEG)
    # Verify opposite mechanical approaches in wire instructions (30.125 -> 28.125 vs 26.125 -> 28.125).
    entry_disp = next(e for e in events(child_dir) if e["event"] == "dispatch" and e["label"] == "l3_entry_check")
    pol1_cmds = [cmd for cmd in entry_disp["instructions"] if cmd.startswith("SET,pol_1,")]
    assert pol1_cmds == [
        "SET,pol_1,-1.9125",
        "SET,pol_1,30.125", "SET,pol_1,28.125",
        "SET,pol_1,26.125", "SET,pol_1,28.125",
        "SET,pol_1,-1.9125",
    ]
    # Verify cell RGB and detector order: Approach -1 (C255 AB, B255 BA), Approach +1 (B255 AB, C255 BA).
    expected_slices = [
        (48, 52, (0, 255, 255), (1, 3)),
        (52, 56, (0, 255, 255), (0, 3)),
        (56, 60, (0, 0, 255), (0, 3)),
        (60, 64, (0, 0, 255), (1, 3)),
        (64, 68, (0, 0, 255), (1, 3)),
        (68, 72, (0, 0, 255), (0, 3)),
        (72, 76, (0, 255, 255), (0, 3)),
        (76, 80, (0, 255, 255), (1, 3)),
    ]
    for start_i, stop_i, exp_rgb, exp_det in expected_slices:
        sl = entry_df.iloc[start_i:stop_i]
        assert (sl[list(pilot.RGB)] == list(exp_rgb)).all().all()
        assert (sl[["diode_vis_3", "t_vis_3"]] == list(exp_det)).all().all()

    # Verify diagnostic RNG permutations match fresh default_rng(20261218) bit-for-bit!
    ref_rng = np.random.default_rng(20261218)
    expected_pass0 = ref_rng.permutation(["A+", "A-", "B", "sham"]).tolist()
    expected_pass1 = ref_rng.permutation(["A+", "A-", "B", "sham"]).tolist()
    assert [t["state"] for t in l3["trials"] if t["pass"] == 0] == expected_pass0
    assert [t["state"] for t in l3["trials"] if t["pass"] == 1] == expected_pass1

    # R33 assertions: quantized 30.0375 deg on BOTH ordinary and active diagnostic moves + versioned workload.
    assert l3["requested_probe_angle_deg"] == 30.0
    assert l3["quantized_probe_angle_deg"] == l3["probe_angle_deg"] == pytest.approx(30.0375)
    for pass_i, dir_sign in ((0, 1), (1, -1)):
        diag_df = _raw_batch(child_dir, f"diagnostics_{pass_i}")
        assert len(diag_df) == 64
        nonzero_pol2 = diag_df.pol_2[diag_df.pol_2 != 0].to_numpy(dtype=float)
        assert len(nonzero_pol2) == 4 * 4  # 4 states * (1 ordinary + 1 one_sided + 2 two_sided)
        assert np.all(np.isclose(np.abs(nonzero_pol2), 30.0375, atol=pilot.POL_READBACK_ATOL_DEG))
        # Ordinary move on state 0 row 4 uses +30.0375*dir_sign; active moves use +30.0375 and +-30.0375.
        state0 = diag_df.iloc[0:16]
        assert state0.pol_2.iloc[4] == pytest.approx(30.0375 * dir_sign, abs=pilot.POL_READBACK_ATOL_DEG)
        assert state0.pol_2.iloc[7] == pytest.approx(30.0375, abs=pilot.POL_READBACK_ATOL_DEG)
        assert state0.pol_2.iloc[10] == pytest.approx(30.0375, abs=pilot.POL_READBACK_ATOL_DEG)
        assert state0.pol_2.iloc[11] == pytest.approx(-30.0375, abs=pilot.POL_READBACK_ATOL_DEG)

    assert result["operating_contract"]["version"] == pilot.C3_V3_CONTRACT_VERSION == "optical-v1.1-c3-v3"
    assert result["design"]["workload_version"] == pilot.C3_V3_WORKLOAD_VERSION
    off_axis = sorted({abs(theta) for theta, _ in result["design"]["workload"] if theta != 0})
    assert off_axis == [pytest.approx(30.0375)]
    # Legacy WORKLOAD constant remains intact at +-35.
    assert {abs(theta) for theta, _ in pilot.WORKLOAD if theta != 0} == {35}

    # R34 assertions: 84 + 64 + 64 = 212 frames, < 60 s watchdog, dynamic schedule admissions, timing provenance.
    tp = l3["timing_provenance"]
    assert tp["total_raw_frames"] == 212
    assert [s["label"] for s in tp["submissions"]] == ["l3_entry_check", "diagnostics_0", "diagnostics_1"]
    assert [s["rows"] for s in tp["submissions"]] == [84, 64, 64]
    assert tp["all_submissions_below_watchdog"] is True
    assert all(s["estimate_s"] < 60.0 and s["wall_s"] < 60.0 for s in tp["submissions"])
    assert tp["cleanup_margin_s"] == 6.0
    assert tp["inherited_l2_session_boot_s"] == pytest.approx(26.07837218901841, abs=1e-5)
    assert tp["inherited_l2_cadence_diagnostics"]["no_intervention_median_s"] == pytest.approx(0.1110058, abs=1e-6)
    assert tp["inherited_l2_cadence_diagnostics"]["stationary_intervention_median_s"] == pytest.approx(
        0.1380123, abs=1e-6
    )
    assert [a["stage"] for a in tp["schedule_admissions"]] == [
        "before_l3_entry_check", "before_diagnostics_0", "before_diagnostics_1"
    ]
    assert list(tp["schedule_admissions"][0]["pending_estimates_s"]) == [
        "l3_entry_check", "diagnostics_0", "diagnostics_1"
    ]
    assert tp["schedule_admissions"][0]["projected_post_cleanup_margin_s"] == pytest.approx(6.05, abs=0.25)

    # R35 assertions: 128 diagnostic rows IR-supported, passive observability, 0.12386 remedy envelope, spectral log.
    assert l3["diagnostic_row_support_verified"] is True
    assert l3["evaluated_diagnostic_rows"] == 128
    assert l3["passive_observability"]["verified"] is True
    assert l3["passive_observability"]["public_observable"] == "vis_3"
    assert l3["remedy_error_envelope"] == pytest.approx(2.0 * 0.04 * 719.5 / 464.7251045496894)
    assert l3["remedy_error_envelope"] == pytest.approx(0.12385817, abs=1e-6)
    assert l3["remedy_loss_separation"] > l3["remedy_error_envelope"]
    assert l3["remedy_ordering_robust"] is True
    assert l3["remedy_ordering_status"] == "robust"
    assert l3["crossed_remedy_censoring"]["within_epsilon_L"] is True
    assert l3["remedy_reference_consistent"] is True
    cons = l3["remedy_reference_consistency"]
    assert cons["consistent"] is True
    assert cons["remedies_evaluated"] == 24
    assert cons["nominal_remedies_checked"] == 18
    assert cons["reduced_b_remedies_checked"] == 6
    assert cons["total_remedies_checked"] == 24
    assert cons["nominal_passed"] is True and cons["b_to_sham_passed"] is True
    assert cons["max_b_to_sham_remedy_abs_error"] < 0.040
    assert cons["max_remedy_abs_error"] < 0.040
    assert [
        (c["pass"], c["action_label"], c["b_row"], c["sham_row"])
        for c in cons["b_to_sham_error_matrix"]
    ] == [
        (0, "B", 29, 13),
        (0, "A+", 30, 15),
        (0, "A-", 31, 14),
        (1, "B", 13, 61),
        (1, "A+", 14, 63),
        (1, "A-", 15, 62),
    ]
    assert all(c["passed"] is True and c["abs_error"] < 0.040 for c in cons["b_to_sham_error_matrix"])
    assert [s["label"] for s in l3["upstream_spectral_monitoring"]["by_submission"]] == [
        "l3_entry_check", "diagnostics_0", "diagnostics_1"
    ]

    # Resume reload check preserves L2 non-qualification & C3-v3 materialized lineage.
    with pytest.MonkeyPatch.context() as resume_ctx:
        resume_ctx.setattr(pilot, "require_live_budget", lambda _d, _l, gbf: Path(gbf).resolve())
        resumed_guard = pilot.CreditGuard(
            120, calibration_revision=C3_L3_REVISION, l1_certificate=L1_CERT_FILE, l2_certificate=L2_CERT_FILE
        )
        with resumed_guard.locked(child_dir, "live", "lt-aeon-dlpv", None, C3_V2_SEALED, registry) as resumed_prev:
            assert resumed_prev["l1_certified"] is True and resumed_prev["l2_evidence_certified"] is True
            assert resumed_prev["l2_ready"] is False
            assert resumed_prev["L2"]["qualified_reference"] is None
            assert not pilot._ready(resumed_prev, "L2")

    assert _live_campaign_hashes() == before


@pytest.mark.parametrize("outcome", ["complete", "partial", "interrupted"])
def test_turn10_r31_duplicate_reservation_and_sibling_lock(tmp_path, monkeypatch, outcome):
    before = _live_campaign_hashes()
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    _pre_c3_v3_registry(monkeypatch, registry, mode="dry-run")
    first = tmp_path / "c3_v3_first"
    adapter = pilot.MockChamberAdapter(
        hardware_profile=C3_PROFILE, cv=0,
        incomplete_reply_on="diagnostics_0" if outcome == "partial" else None,
    )
    kwargs = dict(
        calibration_revision=C3_L3_REVISION, parent_dir=C3_V2_SEALED,
        l1_certificate=L1_CERT_FILE, l2_certificate=L2_CERT_FILE,
        global_budget_file=registry, blocks=["L3"], max_credits=120, recipes=COLOR_RECIPES,
        probe_angle_deg=30., paired_k_values=(1, 10, 12),
    )
    if outcome == "interrupted":
        adapter.session = Mock(side_effect=RuntimeError("simulated L3 opening failure"))
        with pytest.raises(RuntimeError, match="simulated L3 opening failure"):
            pilot.run_pilot(first, adapter=adapter, **kwargs)
    else:
        res = pilot.run_pilot(first, adapter=adapter, **kwargs)
        assert res["status"] == outcome

    reg_after = registry.read_bytes()
    assert json.loads(reg_after)["revision_blocks"][C3_L3_REVISION] == {"L3": {str(first): 120}}
    fresh_adapter = pilot.MockChamberAdapter(hardware_profile=C3_PROFILE, cv=0)
    for target in (first, tmp_path / "c3_v3_sibling"):
        with pytest.raises(pilot.BudgetStop, match="already been reserved"):
            pilot.run_pilot(target, adapter=fresh_adapter, **kwargs)
    assert fresh_adapter.counter == 0
    assert not (tmp_path / "c3_v3_sibling").exists() or not list((tmp_path / "c3_v3_sibling").iterdir())
    assert registry.read_bytes() == reg_after
    assert _live_campaign_hashes() == before


def test_turn10_r31_wallet_ceilings_lineage_and_cli_rejections(tmp_path, monkeypatch):
    before = _live_campaign_hashes()

    # 1. Wrong live wallet balance rejected before opening (0 sessions, 0 reserved credits).
    for bad_wallet in (656, 658, 770, 536, 119):
        with pytest.MonkeyPatch.context() as mp:
            reg_w, virt_w = _isolated_c3_v3_live_env(tmp_path / f"w_{bad_wallet}", mp, balance=bad_wallet)
            out_w = tmp_path / f"w_{bad_wallet}" / "out"
            code = cli.main([
                "--mode", "live", "--calibration-revision", C3_L3_REVISION,
                "--light-chamber-id", "lt-aeon-dlpv", "--parent-dir", str(C3_V2_SEALED),
                "--l1-certificate", str(L1_CERT_FILE), "--l2-certificate", str(L2_CERT_FILE),
                "--out-dir", str(out_w), "--global-budget-file", str(reg_w),
                "--blocks", "L3", "--max-credits", "120", "--recipes", *COLOR_RECIPES,
                "--probe-angle-deg", "30", "--paired-k-values", "1,10,12", "--confirm-live",
            ])
            assert code == 1 and virt_w.counter == 0
            assert read(out_w)["status"] == "interrupted" and read(out_w)["reserved_credits"] == 0

    # 2. Release ceilings (755 gross / 463 net) enforce hard bounds on CreditGuard.
    for bad_gross, bad_net in ((636, 343), (635, 344), (755, 343), (635, 463)):
        g = pilot.CreditGuard(
            120, calibration_revision=C3_L3_REVISION, l1_certificate=L1_CERT_FILE, l2_certificate=L2_CERT_FILE
        )
        g.other_gross, g.other_net = bad_gross, bad_net
        assert g.available("L3") < 120
        with pytest.raises(pilot.BudgetStop):
            g.commit("L3", 120)

    # 3. Non-empty output directory & wrong parent generation rejected.
    reg_dry = tmp_path / "reg_dry.json"
    _pre_c3_v3_registry(monkeypatch, reg_dry, mode="dry-run")
    non_empty = tmp_path / "occupied_c3v3"
    non_empty.mkdir()
    (non_empty / "stray.txt").write_text("occupied")
    with pytest.raises(ValueError, match="fresh empty child"):
        pilot.run_pilot(
            non_empty, calibration_revision=C3_L3_REVISION, parent_dir=C3_V2_SEALED,
            l1_certificate=L1_CERT_FILE, l2_certificate=L2_CERT_FILE, global_budget_file=reg_dry,
            blocks=["L3"], max_credits=120, recipes=COLOR_RECIPES,
            probe_angle_deg=30., paired_k_values=(1, 10, 12),
        )

    for bad_parent in (RUN1, RUN2, DC_COMPLETED, C3_V1_SEALED):
        with pytest.raises(ValueError):
            pilot.run_pilot(
                tmp_path / f"bad_p_{bad_parent.name}", calibration_revision=C3_L3_REVISION,
                parent_dir=bad_parent, l1_certificate=L1_CERT_FILE, l2_certificate=L2_CERT_FILE,
                global_budget_file=reg_dry, blocks=["L3"], max_credits=120, recipes=COLOR_RECIPES,
                probe_angle_deg=30., paired_k_values=(1, 10, 12),
            )

    # 4. CLI rejects forbidden blocks, caps > 120, missing certificates, --l2-certificate on C3-v1/v2, etc.
    base = [
        "--mode", "dry-run", "--calibration-revision", C3_L3_REVISION,
        "--parent-dir", str(C3_V2_SEALED),
        "--l1-certificate", str(L1_CERT_FILE), "--l2-certificate", str(L2_CERT_FILE),
        "--out-dir", str(tmp_path / "cli_reject"), "--global-budget-file", str(reg_dry),
        "--blocks", "L3", "--max-credits", "120", "--recipes", *COLOR_RECIPES,
        "--probe-angle-deg", "30", "--paired-k-values", "1,10,12",
    ]
    for bad_override in (
        ["--queue"],
        ["--blocks", "L0"],
        ["--blocks", "L1"],
        ["--blocks", "L2"],
        ["--blocks", "L4"],
        ["--blocks", "L3,L4"],
        ["--blocks", "L3,Reserve"],
        ["--blocks", "W0"],
        ["--wind-chamber-id", "wt-offline"],
        ["--full-detector-grid"],
        ["--max-credits", "121"],
        ["--probe-angle-deg", "35"],
        ["--paired-k-values", "1,4"],
        ["--reference-mode", "vis_fallback"],
        ["--recipes", "B255", "G255", "C255"],
        ["--frames-per-observation", "4"],
        ["--discard-frames", "1"],
        ["--settling-wait-ms", "10"],
    ):
        with pytest.raises(SystemExit):
            cli.parse_args(base + bad_override)

    for missing_flag in ("--l1-certificate", "--l2-certificate", "--parent-dir"):
        trimmed = [
            a for i, a in enumerate(base)
            if a != missing_flag and (i == 0 or base[i - 1] != missing_flag)
        ]
        with pytest.raises(SystemExit):
            cli.parse_args(trimmed)

    with pytest.raises(SystemExit):
        cli.parse_args([
            "--mode", "dry-run", "--calibration-revision", C3_L2_REVISION,
            "--parent-dir", str(C3_V1_SEALED), "--l1-certificate", str(L1_CERT_FILE),
            "--l2-certificate", str(L2_CERT_FILE), "--out-dir", str(tmp_path / "c3v2_bad"),
            "--global-budget-file", str(reg_dry), "--blocks", "L2", "--max-credits", "145",
            "--recipes", *COLOR_RECIPES, "--probe-angle-deg", "30", "--paired-k-values", "1,10,12",
        ])

    assert _live_campaign_hashes() == before


@pytest.mark.parametrize(
    "failure_mode",
    [
        "entry_b255_bias",
        "entry_c255_transient",
        "entry_single_obs_0_040",
        "entry_unsupported_ir",
        "entry_discrete_readback",
        "diag_unsupported_ir",
        "insufficient_time_before_diag_0",
        "insufficient_time_before_diag_1",
        "remedy_ordering_unresolved",
        "crossed_remedy_censored_bound",
    ],
)
def test_turn10_r32_r34_r35_failure_injections_abort_or_exit_nonzero(tmp_path, monkeypatch, failure_mode):
    before = _live_campaign_hashes()
    registry, virtual = _isolated_c3_v3_live_env(tmp_path, monkeypatch, balance=657, cv=0, startup_s=26.078)
    orig_light = pilot._MockSession._light
    orig_submit = pilot._MockSession._submit_instructions

    if failure_mode == "entry_b255_bias":
        # Shift B255 ir_3 inside calibrated support on BOTH targeted approaches so |mean_first_obs_bias| >= 0.010
        # while every single observation stays < 0.040.
        def b255_bias(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "l3_entry_check":
                mask = (
                    np.isclose(frame.pol_1, 28.125)
                    & (frame.blue == 255) & (frame.green == 0)
                    & (frame.diode_vis_3 == 1)
                )
                frame.loc[mask, "ir_3"] = frame.loc[mask, "ir_3"] + 40

        monkeypatch.setattr(pilot._MockSession, "_light", b255_bias)
    elif failure_mode == "entry_c255_transient":
        # Inject first-row IR transient on C255 B=(0,3) cells only -> |mean_switch_transient| >= 0.010 (< 0.040).
        def c255_transient(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "l3_entry_check":
                for row_idx in (52, 72):  # First frame of C255 B=(0,3) on Approach -1 and Approach +1
                    frame.loc[row_idx, "ir_3"] = int(frame.loc[row_idx, "ir_3"]) + 40

        monkeypatch.setattr(pilot._MockSession, "_light", c255_transient)
    elif failure_mode == "entry_single_obs_0_040":
        # Equal-and-opposite +-90 IR counts on C255 B first rows: mean bias/transient ~ 0, but single |error| >= 0.040!
        def single_obs_spike(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "l3_entry_check":
                frame.loc[52, "ir_3"] = int(frame.loc[52, "ir_3"]) + 90
                frame.loc[72, "ir_3"] = int(frame.loc[72, "ir_3"]) - 90

        monkeypatch.setattr(pilot._MockSession, "_light", single_obs_spike)
    elif failure_mode == "entry_unsupported_ir":
        def entry_ir_out(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "l3_entry_check":
                frame.loc[48, "ir_3"] = 25000

        monkeypatch.setattr(pilot._MockSession, "_light", entry_ir_out)
    elif failure_mode == "entry_discrete_readback":
        def entry_disc_mismatch(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "l3_entry_check":
                frame["diode_vis_3"] = frame["diode_vis_3"].astype(float)
                frame.loc[48, "diode_vis_3"] = float(frame.loc[48, "diode_vis_3"]) + 1e-6

        monkeypatch.setattr(pilot._MockSession, "_light", entry_disc_mismatch)
    elif failure_mode == "diag_unsupported_ir":
        def diag_ir_out(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "diagnostics_0":
                frame.loc[0, "ir_3"] = 25000

        monkeypatch.setattr(pilot._MockSession, "_light", diag_ir_out)
    elif failure_mode == "insufficient_time_before_diag_0":
        # Leave 50 s before session end after l3_entry_check: enough for diagnostics_0 (~31.9 s + 6 s),
        # NOT enough for diagnostics_0 + diagnostics_1 + 6 s (~69.7 s)! Proves whole-schedule repricing!
        def stall_entry(self, instructions):
            df = orig_submit(self, instructions)
            if self.owner.current_label == "l3_entry_check":
                self.owner.now = self.end - 50.0
            return df

        monkeypatch.setattr(pilot._MockSession, "_submit_instructions", stall_entry)
    elif failure_mode == "insufficient_time_before_diag_1":
        # Leave 28 s before session end after diagnostics_0: < diagnostics_1 (~31.9 s) + 6 s cleanup!
        def stall_diag0(self, instructions):
            df = orig_submit(self, instructions)
            if self.owner.current_label == "diagnostics_0":
                self.owner.now = self.end - 28.0
            return df

        monkeypatch.setattr(pilot._MockSession, "_submit_instructions", stall_diag0)
    elif failure_mode == "remedy_ordering_unresolved":
        # Compress wrong-remedy IR deviation on sham AND paired B remedies in diagnostics_1 while keeping all
        # 24 remedies reference-consistent (< 0.040) and inside B255 ir_support [0, 718.24] so
        # 0 < min(wrong_minus_correct) < 0.12386!
        def compress_sham_remedies(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "diagnostics_1":
                for b_idx in (14, 15):
                    frame.loc[b_idx, "ir_3"] = 640
                for r_idx in (62, 63):
                    frame.loc[r_idx, "ir_3"] = 640
                    frame.loc[r_idx, "vis_3"] = 433

        monkeypatch.setattr(pilot._MockSession, "_light", compress_sham_remedies)
    elif failure_mode == "crossed_remedy_censored_bound":
        def bad_crossed_remedy(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "diagnostics_0":
                crossed = (frame.pol_2 == 0) & ((frame.pol_1 - (-1.9125)).abs() >= 85)
                frame.loc[crossed, "vis_3"] = 0
                frame.loc[crossed, "ir_3"] = 260

        monkeypatch.setattr(pilot._MockSession, "_light", bad_crossed_remedy)

    out_dir = tmp_path / f"c3_v3_fail_{failure_mode}"
    code = cli.main([
        "--mode", "live",
        "--calibration-revision", "C3-v3",
        "--light-chamber-id", "lt-aeon-dlpv",
        "--parent-dir", str(C3_V2_SEALED),
        "--l1-certificate", str(L1_CERT_FILE),
        "--l2-certificate", str(L2_CERT_FILE),
        "--out-dir", str(out_dir),
        "--global-budget-file", str(registry),
        "--blocks", "L3",
        "--max-credits", "120",
        "--recipes", "G255", "B255", "C255",
        "--frames-per-observation", "1",
        "--discard-frames", "0",
        "--settling-wait-ms", "0",
        "--probe-angle-deg", "30",
        "--paired-k-values", "1,10,12",
        "--reference-mode", "auto",
        "--seed", "20261218",
        "--confirm-live",
    ])
    assert code == 1
    res = read(out_dir)
    assert res["wallet_reconciled"] is True
    assert res["automatic_retries"] == 0
    assert res["l2_ready"] is False
    assert res["L2"]["qualified_reference"] is None
    assert not pilot._ready(res, "L2")
    dispatched = [e["label"] for e in events(out_dir) if e["event"] == "dispatch"]

    if failure_mode.startswith("entry_"):
        assert res["status"] == "partial"
        assert dispatched == ["l3_entry_check"]
        if failure_mode in ("entry_b255_bias", "entry_c255_transient", "entry_single_obs_0_040"):
            assert res["L3"]["entry_check"]["passed"] is False
    elif failure_mode == "diag_unsupported_ir":
        assert res["status"] == "partial"
        assert dispatched == ["l3_entry_check", "diagnostics_0"]
        assert "Unsupported IR reference" in res["blocks"]["L3"]["attempts"][0]["reason"]
    elif failure_mode == "insufficient_time_before_diag_0":
        assert res["status"] == "partial"
        assert dispatched == ["l3_entry_check"]
        assert "Insufficient remaining session time for L3 schedule at diagnostics_0" in (
            res["blocks"]["L3"]["attempts"][0]["reason"]
        )
    elif failure_mode == "insufficient_time_before_diag_1":
        assert res["status"] == "partial"
        assert dispatched == ["l3_entry_check", "diagnostics_0"]
        assert "Insufficient remaining session time for L3 schedule at diagnostics_1" in (
            res["blocks"]["L3"]["attempts"][0]["reason"]
        )
    elif failure_mode == "remedy_ordering_unresolved":
        assert res["status"] == "complete"
        assert dispatched == ["l3_entry_check", "diagnostics_0", "diagnostics_1"]
        assert 0.0 < res["L3"]["remedy_loss_separation"] < res["L3"]["remedy_error_envelope"]
        assert res["L3"]["remedy_ordering_robust"] is False
        assert res["L3"]["remedy_ordering_status"] == "unresolved"
        report_md = (out_dir / "pilot_report.md").read_text(encoding="utf8")
        assert "remedy_ordering_status = unresolved" in report_md
    elif failure_mode == "crossed_remedy_censored_bound":
        assert res["status"] == "partial"
        assert "Crossed-remedy censored floor error bound" in res["blocks"]["L3"]["attempts"][0]["reason"]

    assert _live_campaign_hashes() == before


# Turn-11 P1 Corrections Regression Suite (R38-R40)


def test_turn11_r38_r39_exact_gpt_pro_reproduction_numbers(tmp_path, monkeypatch):
    """Reproduce all three exact Turn-11 independent numbers (0.04906, 0.04906, 0.05971) and confirm rejection."""
    before = _live_campaign_hashes()
    l2_cert = json.loads(L2_CERT_FILE.read_text(encoding="utf8"))

    # 1 & 2: Conditioning frame 47 (-35 VIS counts -> 0.04906) and Restoration frame 80 (-35 VIS counts -> 0.04906).
    for target_row, expected_gate in (
        (47, "conditioning_tail_4_abs_error_lt_0_040"),
        (80, "restoration_4_abs_error_lt_0_040"),
    ):
        with pytest.MonkeyPatch.context() as mp:
            case_dir = tmp_path / f"repro_entry_{target_row}"
            registry, _ = _isolated_c3_v3_live_env(case_dir, mp, balance=657, cv=0, startup_s=26.078)
            orig_light = pilot._MockSession._light

            def inject_entry_minus35(self, frame, row_i=target_row):
                orig_light(self, frame)
                if self.owner.current_label == "l3_entry_check":
                    # Exact commanded encoder readback at centered B255 (-1.9125, 0.0) selects 'neg' branch
                    # (0.0 - (-1.9125) - 2.00495 = -0.09245 < 0 -> upper knot 468.3, nominal vis_3 = 468).
                    frame["angle_1_digital"] = frame["angle_1_digital"].astype(float)
                    frame["angle_2_digital"] = frame["angle_2_digital"].astype(float)
                    frame.loc[row_i, "angle_1_digital"] = -1.9125
                    frame.loc[row_i, "angle_2_digital"] = 0.0
                    frame.loc[row_i, "ir_3"] = 692
                    frame.loc[row_i, "vis_3"] = 468 - 35

            mp.setattr(pilot._MockSession, "_light", inject_entry_minus35)
            out_dir = case_dir / "out"
            code = cli.main([
                "--mode", "live", "--calibration-revision", "C3-v3",
                "--light-chamber-id", "lt-aeon-dlpv", "--parent-dir", str(C3_V2_SEALED),
                "--l1-certificate", str(L1_CERT_FILE), "--l2-certificate", str(L2_CERT_FILE),
                "--out-dir", str(out_dir), "--global-budget-file", str(registry),
                "--blocks", "L3", "--max-credits", "120", "--recipes", "G255", "B255", "C255",
                "--frames-per-observation", "1", "--discard-frames", "0", "--settling-wait-ms", "0",
                "--probe-angle-deg", "30", "--paired-k-values", "1,10,12",
                "--reference-mode", "auto", "--seed", "20261218", "--confirm-live",
            ])
            assert code == 1
            res = read(out_dir)
            assert res["status"] == "partial" and res["automatic_retries"] == 0 and res["l2_ready"] is False
            dispatched = [e["label"] for e in events(out_dir) if e["event"] == "dispatch"]
            assert dispatched == ["l3_entry_check"]
            entry = res["L3"]["entry_check"]
            assert entry["passed"] is False
            assert expected_gate in entry["failed_checks"]
            all_8 = entry["conditioning_tail_checks"] + entry["restoration_checks"]
            rec = next(c for c in all_8 if c["row"] == target_row)
            assert rec["branch"] == "neg"
            assert rec["abs_error"] == pytest.approx(35.3 / 719.5, abs=1e-12)
            assert round(rec["abs_error"], 5) == 0.04906
            assert rec["passed"] is False

    # 3: diagnostics_0, B-state A+ remedy, zero-based row 30, ir_3=380 paired with sham row 15 -> 0.05971.
    with pytest.MonkeyPatch.context() as mp:
        case_dir = tmp_path / "repro_diag0_row30"
        registry, _ = _isolated_c3_v3_live_env(case_dir, mp, balance=657, cv=0, startup_s=26.078)
        orig_light = pilot._MockSession._light

        def inject_row30_ir380(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "diagnostics_0":
                # Calibrated nominal B255 vis_3 at sham A+ row 15 is 297 counts; B A+ row 30 gets ir_3 = 380.
                frame.loc[15, "vis_3"] = 297
                frame.loc[30, "ir_3"] = 380

        mp.setattr(pilot._MockSession, "_light", inject_row30_ir380)
        out_dir = case_dir / "out"
        code = cli.main([
            "--mode", "live", "--calibration-revision", "C3-v3",
            "--light-chamber-id", "lt-aeon-dlpv", "--parent-dir", str(C3_V2_SEALED),
            "--l1-certificate", str(L1_CERT_FILE), "--l2-certificate", str(L2_CERT_FILE),
            "--out-dir", str(out_dir), "--global-budget-file", str(registry),
            "--blocks", "L3", "--max-credits", "120", "--recipes", "G255", "B255", "C255",
            "--frames-per-observation", "1", "--discard-frames", "0", "--settling-wait-ms", "0",
            "--probe-angle-deg", "30", "--paired-k-values", "1,10,12",
            "--reference-mode", "auto", "--seed", "20261218", "--confirm-live",
        ])
        assert code == 1
        res = read(out_dir)
        assert res["status"] == "partial" and res["automatic_retries"] == 0 and res["l2_ready"] is False
        l3 = res["L3"]
        assert l3["remedy_reference_consistent"] is False
        assert l3["remedy_ordering_robust"] is False
        assert l3["remedy_ordering_status"] == "unresolved"
        cons = l3["remedy_reference_consistency"]
        assert cons["consistent"] is False
        assert cons["nominal_passed"] is True
        assert cons["b_to_sham_passed"] is False
        row30_rec = next(
            c for c in cons["b_to_sham_error_matrix"]
            if c["pass"] == 0 and c["action_label"] == "A+"
        )
        assert (row30_rec["b_row"], row30_rec["sham_row"]) == (30, 15)
        expected_pred = float(np.interp(
            380.0,
            l2_cert["L2"]["f_cal_by_branch"]["B255"]["pos"]["ir_3"],
            l2_cert["L2"]["f_cal_by_branch"]["B255"]["pos"]["nominal_vis_3"],
        ))
        assert row30_rec["abs_error"] == pytest.approx(abs(expected_pred - 297.0) / 719.5, abs=1e-12)
        assert round(row30_rec["abs_error"], 5) == 0.05971
        assert row30_rec["passed"] is False

    assert _live_campaign_hashes() == before


@pytest.mark.parametrize("target_row", [44, 45, 46, 47, 80, 81, 82, 83])
@pytest.mark.parametrize("injection_kind", ["minus_35_vis", "exact_0_040"])
def test_turn11_r38_r40_all_8_entry_frames_and_exact_0_040_boundary(
    tmp_path, monkeypatch, target_row, injection_kind
):
    """Verify all 8 individual conditioning-tail (44..47) and restoration (80..83) checks + exact == 0.040 failure."""
    before = _live_campaign_hashes()
    l2_cert = json.loads(L2_CERT_FILE.read_text(encoding="utf8"))["L2"]
    b255_phase = l2_cert["theta_0_ir_deg_by_level"]["B255"]
    b255_branches = l2_cert["f_cal_by_branch"]["B255"]
    registry, _ = _isolated_c3_v3_live_env(tmp_path, monkeypatch, balance=657, cv=0, startup_s=26.078)
    orig_light = pilot._MockSession._light

    def inject_single_entry_frame(self, frame):
        orig_light(self, frame)
        if self.owner.current_label == "l3_entry_check":
            if injection_kind == "minus_35_vis":
                frame.loc[target_row, "vis_3"] = int(frame.loc[target_row, "vis_3"]) - 35
            else:
                row_df = frame.iloc[target_row:target_row + 1]
                br = pilot._encoder_branch(row_df, b255_phase)
                knots = b255_branches[br]
                pred_380 = float(np.interp(380.0, knots["ir_3"], knots["nominal_vis_3"]))
                exact_vis = pred_380 - pilot.EPSILON_L * 719.5
                assert abs((pred_380 - exact_vis) / 719.5) == pilot.EPSILON_L
                frame["vis_3"] = frame["vis_3"].astype(float)
                frame.loc[target_row, "ir_3"] = 380
                frame.loc[target_row, "vis_3"] = exact_vis

    monkeypatch.setattr(pilot._MockSession, "_light", inject_single_entry_frame)
    out_dir = tmp_path / f"entry_row_{target_row}_{injection_kind}"
    code = cli.main([
        "--mode", "live", "--calibration-revision", "C3-v3",
        "--light-chamber-id", "lt-aeon-dlpv", "--parent-dir", str(C3_V2_SEALED),
        "--l1-certificate", str(L1_CERT_FILE), "--l2-certificate", str(L2_CERT_FILE),
        "--out-dir", str(out_dir), "--global-budget-file", str(registry),
        "--blocks", "L3", "--max-credits", "120", "--recipes", "G255", "B255", "C255",
        "--frames-per-observation", "1", "--discard-frames", "0", "--settling-wait-ms", "0",
        "--probe-angle-deg", "30", "--paired-k-values", "1,10,12",
        "--reference-mode", "auto", "--seed", "20261218", "--confirm-live",
    ])
    assert code == 1
    res = read(out_dir)
    assert res["status"] == "partial"
    assert res["wallet_reconciled"] is True
    assert res["automatic_retries"] == 0
    assert res["l2_ready"] is False and res["L2"]["qualified_reference"] is None
    dispatched = [e["label"] for e in events(out_dir) if e["event"] == "dispatch"]
    assert dispatched == ["l3_entry_check"]

    entry = res["L3"]["entry_check"]
    assert entry["passed"] is False
    all_8 = entry["conditioning_tail_checks"] + entry["restoration_checks"]
    assert [c["row"] for c in all_8] == [44, 45, 46, 47, 80, 81, 82, 83]
    failed_rows = [c["row"] for c in all_8 if not c["passed"]]
    assert failed_rows == [target_row]
    rec = next(c for c in all_8 if c["row"] == target_row)
    if injection_kind == "exact_0_040":
        assert rec["abs_error"] == pilot.EPSILON_L == 0.040
    else:
        assert rec["abs_error"] > pilot.EPSILON_L
    if target_row < 48:
        assert entry["conditioning_tail_passed"] is False and entry["restoration_passed"] is True
        assert entry["failed_checks"] == ["conditioning_tail_4_abs_error_lt_0_040"]
    else:
        assert entry["conditioning_tail_passed"] is True and entry["restoration_passed"] is False
        assert entry["failed_checks"] == ["restoration_4_abs_error_lt_0_040"]
    assert _live_campaign_hashes() == before


@pytest.mark.parametrize(
    "pass_idx,action_label,expected_b_row,expected_sham_row",
    [
        (0, "B", 29, 13),
        (0, "A+", 30, 15),
        (0, "A-", 31, 14),
        (1, "B", 13, 61),
        (1, "A+", 14, 63),
        (1, "A-", 15, 62),
    ],
)
@pytest.mark.parametrize("injection_kind", ["ir_discrepancy", "exact_0_040"])
def test_turn11_r39_r40_all_6_b_to_sham_remedies_and_exact_0_040_boundary(
    tmp_path, monkeypatch, pass_idx, action_label, expected_b_row, expected_sham_row, injection_kind
):
    """Verify all 6 (pass, action_label) B-to-sham comparisons + exact == 0.040 failure & nonzero CLI exit."""
    before = _live_campaign_hashes()
    l2_cert = json.loads(L2_CERT_FILE.read_text(encoding="utf8"))["L2"]
    b255_phase = l2_cert["theta_0_ir_deg_by_level"]["B255"]
    b255_branches = l2_cert["f_cal_by_branch"]["B255"]
    registry, _ = _isolated_c3_v3_live_env(tmp_path, monkeypatch, balance=657, cv=0, startup_s=26.078)
    orig_light = pilot._MockSession._light
    target_label = f"diagnostics_{pass_idx}"

    def inject_single_b_remedy(self, frame):
        orig_light(self, frame)
        if self.owner.current_label == target_label:
            if injection_kind == "ir_discrepancy":
                # Shift B's ir_3 by -60 counts inside support (for row 30: 439 -> 380 matches Turn-11 verbatim).
                new_ir = 380 if (pass_idx == 0 and action_label == "A+") else int(frame.loc[expected_b_row, "ir_3"]) - 60
                frame.loc[expected_b_row, "ir_3"] = new_ir
            else:
                b_df = frame.iloc[expected_b_row:expected_b_row + 1]
                br = pilot._encoder_branch(b_df, b255_phase)
                knots = b255_branches[br]
                pred_380 = float(np.interp(380.0, knots["ir_3"], knots["nominal_vis_3"]))
                exact_sham_vis = pred_380 - pilot.EPSILON_L * 719.5
                assert abs((pred_380 - exact_sham_vis) / 719.5) == pilot.EPSILON_L
                frame["vis_3"] = frame["vis_3"].astype(float)
                frame.loc[expected_b_row, "ir_3"] = 380
                # Keep sham's own nominal IR-vs-VIS error ~0.011 << 0.040 so ONLY B-to-sham hits == 0.040!
                frame.loc[expected_sham_row, "ir_3"] = 350
                frame.loc[expected_sham_row, "vis_3"] = exact_sham_vis

    monkeypatch.setattr(pilot._MockSession, "_light", inject_single_b_remedy)
    out_dir = tmp_path / f"b_rem_p{pass_idx}_{action_label}_{injection_kind}"
    code = cli.main([
        "--mode", "live", "--calibration-revision", "C3-v3",
        "--light-chamber-id", "lt-aeon-dlpv", "--parent-dir", str(C3_V2_SEALED),
        "--l1-certificate", str(L1_CERT_FILE), "--l2-certificate", str(L2_CERT_FILE),
        "--out-dir", str(out_dir), "--global-budget-file", str(registry),
        "--blocks", "L3", "--max-credits", "120", "--recipes", "G255", "B255", "C255",
        "--frames-per-observation", "1", "--discard-frames", "0", "--settling-wait-ms", "0",
        "--probe-angle-deg", "30", "--paired-k-values", "1,10,12",
        "--reference-mode", "auto", "--seed", "20261218", "--confirm-live",
    ])
    assert code == 1
    res = read(out_dir)
    assert res["status"] == "partial"
    assert res["wallet_reconciled"] is True
    assert res["automatic_retries"] == 0
    assert res["l2_ready"] is False and res["L2"]["qualified_reference"] is None
    assert "Reduced-detector B remedy IR reference disagreed with paired sham VIS" in (
        res["blocks"]["L3"]["attempts"][0]["reason"]
    )

    l3 = res["L3"]
    assert l3["remedy_reference_consistent"] is False
    assert l3["remedy_ordering_robust"] is False
    assert l3["remedy_ordering_status"] == "unresolved"
    cons = l3["remedy_reference_consistency"]
    assert cons["consistent"] is False
    assert cons["nominal_passed"] is True
    assert cons["b_to_sham_passed"] is False
    matrix = cons["b_to_sham_error_matrix"]
    assert len(matrix) == 6
    failed_pairs = [(c["pass"], c["action_label"], c["b_row"], c["sham_row"]) for c in matrix if not c["passed"]]
    assert failed_pairs == [(pass_idx, action_label, expected_b_row, expected_sham_row)]
    rec = next(c for c in matrix if c["pass"] == pass_idx and c["action_label"] == action_label)
    if injection_kind == "exact_0_040":
        assert rec["abs_error"] == pilot.EPSILON_L == 0.040
    else:
        assert rec["abs_error"] > pilot.EPSILON_L
    assert _live_campaign_hashes() == before


def test_turn11_r39_r40_permuted_trial_and_action_order_pairs_by_pass_and_action_label(tmp_path, monkeypatch):
    """Prove (pass, action_label) pairing works under arbitrary trial permutations where positional order differs."""
    before = _live_campaign_hashes()

    # Use seed=7 where pass 0 = ['A-', 'B', 'A+', 'sham'] (B order=('B','A+','A-') rows 29,30,31;
    # sham order=('B','A-','A+') rows 61,62,63) and inject distinct action-specific levels on A+ vs A-
    # so naive positional pairing (row 30 vs row 62) would fail by > 0.15 while (pass, action_label) passes!
    reg_ok = tmp_path / "reg_perm_ok.json"
    _pre_c3_v3_registry(monkeypatch, reg_ok, mode="dry-run")
    orig_light = pilot._MockSession._light

    def distinct_aplus_aminus_levels(self, frame):
        orig_light(self, frame)
        if self.owner.current_label in ("diagnostics_0", "diagnostics_1"):
            # Shift all A+ remedy positions (pol_1 ~ -39.2625) to ir_3=520 / nominal vis_3=350,
            # while A- remedy positions (pol_1 ~ +35.4375) remain at ir_3=439 / nominal vis_3=297 (~53 counts apart!).
            aplus_rem = (frame.pol_2 == 0) & np.isclose(frame.pol_1, -39.2625, atol=0.05)
            nominal_det = frame.diode_vis_3 == 1
            frame.loc[aplus_rem, "ir_3"] = 520
            frame.loc[aplus_rem & nominal_det, "vis_3"] = 350

    monkeypatch.setattr(pilot._MockSession, "_light", distinct_aplus_aminus_levels)
    adapter_ok = pilot.MockChamberAdapter(seed=7, hardware_profile=C3_PROFILE, cv=0)
    res_ok = pilot.run_pilot(
        tmp_path / "perm_ok", mode="dry-run", calibration_revision=C3_L3_REVISION,
        parent_dir=C3_V2_SEALED, l1_certificate=L1_CERT_FILE, l2_certificate=L2_CERT_FILE,
        global_budget_file=reg_ok, blocks=["L3"], max_credits=120, recipes=COLOR_RECIPES,
        probe_angle_deg=30.0, paired_k_values=(1, 10, 12), seed=7, adapter=adapter_ok,
    )
    assert res_ok["status"] == "complete"
    l3_ok = res_ok["L3"]
    assert l3_ok["remedy_reference_consistent"] is True
    matrix_ok = l3_ok["remedy_reference_consistency"]["b_to_sham_error_matrix"]
    assert len(matrix_ok) == 6 and all(c["passed"] for c in matrix_ok)
    # Confirm opposite A+/A- execution offsets existed in at least one pass yet paired accurately by action_label.
    assert any((c["b_row"] % 16) != (c["sham_row"] % 16) for c in matrix_ok)

    assert _live_campaign_hashes() == before


# Turn-13 C3-v4 B255-Only L3 Amendment & Two-Session Offline Transfer Certificate Suite (R41-R46)

import certify_l2_transfer_offline as transfer_cert_cli


def _pre_c3_v5_registry():
    """Recover the pinned pre-child bytes in memory for historical mock campaigns."""
    source = RUN1.parent / pilot.GLOBAL_BUDGET_FILE
    read_registry = getattr(pilot._read_registry, "_orig_fn", pilot._read_registry)
    snapshot = read_registry(source, "live")
    if "C3-v5" in snapshot["revision_blocks"]:
        assert hashlib.sha256(source.read_bytes()).hexdigest() == (
            "6118e8730661c80eb57d8ba0f777dbc68e40f54db1e78e81c5cc3626af3774c6")
        # The child bound its direct parent's manifest at the first reservation.
        snapshot["generations"].pop(str(RUN1.with_name("live_lt_aeon_dlpv_c3_v5")))
        snapshot["generations"][str(C3_V4_SEALED)].pop("manifest_sha256")
        snapshot["revision_blocks"].pop("C3-v5")
        snapshot.update(global_gross_reserved=870, global_net_spent=462)
    raw = pilot._encode(snapshot, 2).encode()
    assert hashlib.sha256(raw).hexdigest() == pilot.C3_V5_REGISTRY_SHA256
    return raw


def _pre_c3_v4_registry(monkeypatch, target, *, mode="dry-run"):
    """Reproduce the signed-off Turn-13 755/380 ledger in an isolated replay."""
    source = RUN2.parent / pilot.GLOBAL_BUDGET_FILE
    read_registry = getattr(pilot._read_registry, "_orig_fn", pilot._read_registry)
    snapshot = json.loads(_pre_c3_v5_registry())
    # V4 added both its own slot and the then-new digest for its immediate parent.
    snapshot["generations"].pop(str(C3_V4_SEALED))
    snapshot["generations"][str(C3_V3_SEALED)].pop("manifest_sha256")
    snapshot["revision_blocks"].pop(C3_V4_REVISION)
    snapshot.update(global_gross_reserved=755, global_net_spent=380)
    historical = pilot._encode(snapshot, 2).encode()
    assert hashlib.sha256(historical).hexdigest() == "08b320d0e4f58903537c3cafe12be6236bd2c7b104652b45c4381e51fff70061"

    def read_snapshot(path, req_mode):
        if Path(path).resolve() == source and req_mode == "live":
            return json.loads(historical)
        return read_registry(path, req_mode)

    read_snapshot._orig_fn = read_registry
    monkeypatch.setattr(pilot, "_read_registry", read_snapshot)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(pilot._encode(dict(snapshot, mode=mode), 2))
    return snapshot


def _isolated_c3_v4_live_env(
    tmp_path, monkeypatch, *, balance=620, cv=.003, startup_s=26.078372, request_latency_s=1.5
):
    """Stub live transport against an isolated tmp_path copy of the 755-credit 8-generation pre-C3-v4 budget."""
    source = RUN2.parent / pilot.GLOBAL_BUDGET_FILE
    registry = tmp_path / pilot.GLOBAL_BUDGET_FILE
    _pre_c3_v4_registry(monkeypatch, registry, mode="live")
    lineage_fn = getattr(pilot._parent_lineage, "_orig_fn", pilot._parent_lineage)

    def local_parent(parent, mode, path, *, dc=False, **kwargs):
        assert Path(path).resolve().is_relative_to(tmp_path.resolve())
        fields, calibration = lineage_fn(parent, mode, source, dc=dc, **kwargs)
        return fields, dict(calibration, global_budget_file=str(path))

    local_parent._orig_fn = lineage_fn
    monkeypatch.setattr(pilot, "_parent_lineage", local_parent)
    virtual = pilot.MockChamberAdapter(
        hardware_profile=C3_PROFILE, cv=cv, startup_s=startup_s, request_latency_s=request_latency_s,
    )
    virtual.balance = balance
    monkeypatch.setattr(pilot, "LiveChamberAdapter", lambda _: virtual)
    return registry, virtual


def _c3_v4_cli_args(out_dir: Path, registry: Path, *, max_credits: int = 115, mode: str = "live") -> list[str]:
    args = [
        "--mode", mode,
        "--calibration-revision", "C3-v4",
        "--light-chamber-id", "lt-aeon-dlpv",
        "--parent-dir", str(C3_V3_SEALED),
        "--l1-certificate", str(L1_CERT_FILE),
        "--l2-certificate", str(L2_CERT_FILE),
        "--transfer-certificate", str(TRANSFER_CERT_FILE),
        "--out-dir", str(out_dir),
        "--global-budget-file", str(registry),
        "--blocks", "L3",
        "--max-credits", str(max_credits),
        "--recipes", "G255", "B255", "C255",
        "--frames-per-observation", "1",
        "--discard-frames", "0",
        "--settling-wait-ms", "0",
        "--probe-angle-deg", "30",
        "--paired-k-values", "1,10,12",
        "--reference-mode", "auto",
        "--seed", "20261218",
    ]
    if mode == "live":
        args.append("--confirm-live")
    return args


def test_turn13_r41_offline_transfer_certificate_determinism_hashes_and_tamper_rejections(tmp_path, monkeypatch):
    before = _live_campaign_hashes()
    assert L1_CERT_FILE.is_file() and L2_CERT_FILE.is_file() and TRANSFER_CERT_FILE.is_file()
    source_budget = tmp_path / "historical" / pilot.GLOBAL_BUDGET_FILE
    historical = _pre_c3_v4_registry(monkeypatch, source_budget, mode="live")
    archive_root = tmp_path / "historical_archive"
    archive = Path("/home/erzhu419/mine_code/Asumption Agent/data/track_b_live_archive")
    if archive.is_dir():
        assert (archive / pilot.GLOBAL_BUDGET_FILE).read_bytes() == _pre_c3_v5_registry()
        for name in [*(Path(k).name for k in historical["generations"]), "certificates"]:
            shutil.copytree(archive / name, archive_root / name)
        shutil.copyfile(source_budget, archive_root / source_budget.name)

    # 1. Verify prior L1 and L2 certificates reproduce byte-for-byte (old L2 child remains C3-v3).
    l1_recheck = tmp_path / "certs" / "l1_recheck.json"
    l2_recheck = tmp_path / "certs" / "l2_recheck.json"
    assert cert_cli.main([
        "--c3-v1-dir", str(C3_V1_SEALED),
        "--global-budget-file", str(source_budget),
        "--out", str(l1_recheck),
    ]) == 0
    assert l2_cert_cli.main([
        "--c3-v2-dir", str(C3_V2_SEALED),
        "--l1-certificate", str(L1_CERT_FILE),
        "--global-budget-file", str(source_budget),
        "--out", str(l2_recheck),
    ]) == 0
    assert l1_recheck.read_bytes() == L1_CERT_FILE.read_bytes()
    assert l2_recheck.read_bytes() == L2_CERT_FILE.read_bytes()
    assert json.loads(L2_CERT_FILE.read_text(encoding="utf8"))["authorized_child_revision"] == "C3-v3"

    # 2. Deterministically generate transfer certificate twice + mirror and verify independent digests.
    tr_1 = tmp_path / "certs" / "tr_1.json"
    tr_2 = tmp_path / "certs" / "tr_2.json"
    tr_mirror = tmp_path / "mirror" / "tr_mirror.json"
    cli_args_1 = [
        "--c3-v3-dir", str(C3_V3_SEALED),
        "--l1-certificate", str(L1_CERT_FILE),
        "--l2-certificate", str(L2_CERT_FILE),
        "--global-budget-file", str(source_budget),
        "--out", str(tr_1),
        "--mirror-out", str(tr_mirror),
    ]
    if archive_root.is_dir():
        cli_args_1.extend(["--archive-dir", str(archive_root)])
    assert transfer_cert_cli.main(cli_args_1) == 0
    assert transfer_cert_cli.main([
        "--c3-v3-dir", str(C3_V3_SEALED),
        "--l1-certificate", str(L1_CERT_FILE),
        "--l2-certificate", str(L2_CERT_FILE),
        "--global-budget-file", str(source_budget),
        "--out", str(tr_2),
    ]) == 0
    assert tr_1.read_bytes() == tr_2.read_bytes() == tr_mirror.read_bytes() == TRANSFER_CERT_FILE.read_bytes()
    if (archive_root / "certificates/c3_v3_l2_transfer_cert_v1.json").is_file():
        assert (
            (archive_root / "certificates/c3_v3_l2_transfer_cert_v1.json").read_bytes()
            == TRANSFER_CERT_FILE.read_bytes()
        )

    cert_data = json.loads(tr_1.read_text(encoding="utf8"))
    body = {k: v for k, v in cert_data.items() if k != "certificate_sha256"}
    indep_self_sha = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")
    ).hexdigest()
    indep_file_sha = hashlib.sha256(TRANSFER_CERT_FILE.read_bytes()).hexdigest()
    assert cert_data["certificate_sha256"] == indep_self_sha
    assert indep_file_sha != indep_self_sha and len(indep_file_sha) == 64

    verified = pilot.verify_l2_transfer_certificate(
        TRANSFER_CERT_FILE,
        C3_V3_SEALED,
        c3_v2_dir=C3_V2_SEALED,
        c3_v1_dir=C3_V1_SEALED,
        l1_certificate=L1_CERT_FILE,
        l2_certificate=L2_CERT_FILE,
        global_budget_file=source_budget,
        mode="live",
        archive_dir=archive_root if archive_root.is_dir() else None,
    )
    assert verified["certificate_version"] == pilot.C3_L2_TRANSFER_CERT_VERSION
    assert verified["l2_acquired"] is True
    assert verified["original_l2_gate_passed"] is False
    assert verified["l2_ready"] is False
    assert verified["qualified_reference"] is None
    assert verified["c3_v3_entry_acquired"] is True
    assert verified["c3_v3_entry_check_passed"] is False
    assert verified["c3_v3_diagnostics_acquired"] is False
    assert verified["retroactive_l2_qualification_mutation"] is False
    assert verified["candidate_reference"] == "ir_3_branch_aware"
    assert verified["authorized_child_revision"] == "C3-v4"
    assert verified["authorized_child_blocks"] == ["L3"]
    assert verified["authorized_illumination"] == "B255"
    assert verified["l2_certificate_authorized_child_revision"] == "C3-v3"
    assert verified["source_c3_v3"]["runner_sha256"] == (
        "67e7fad070fb2bd82cb31894d1a64ce7c71c865a6361cfe39ccece672004e916"
    )
    assert verified["source_c3_v3"]["report_sha256"] == (
        "0ae0717d260e073964ff6db5a37c7f583e22f347c71cc370a86b83db2b89ee25"
    )
    assert verified["source_c3_v3"]["reserved_credits"] == 120
    assert verified["source_c3_v3"]["wallet_delta"] == 37
    assert verified["source_c3_v3"]["automatic_retries"] == 0
    assert verified["source_c3_v3"]["dispatched_labels"] == ["l3_entry_check"]
    assert verified["source_c3_v3"]["diagnostics_0_dispatched"] is False
    assert verified["source_c3_v3"]["diagnostics_1_dispatched"] is False
    assert verified["global_budget_snapshot"]["generation_count"] == 8
    assert verified["global_budget_snapshot"]["global_gross_reserved"] == 755
    assert verified["global_budget_snapshot"]["global_net_spent"] == 380
    assert verified["c3_v3_entry_reproduction"]["failed_checks"] == [
        "c255_reduced_mean_switch_transient_lt_0_010"
    ]

    pooled = verified["two_session_descriptive_summary"]
    assert pooled["status"] == "descriptive_pilot_evidence_only"
    assert pooled["equal_session_weights"] == [0.5, 0.5]
    assert pooled["cells"]["B255_A"]["pooled_first_bias"] == pytest.approx(0.0079820558, abs=1e-7)
    assert pooled["cells"]["B255_A"]["pooled_settled_bias"] == pytest.approx(0.00178, abs=5e-5)
    assert pooled["cells"]["B255_A"]["pooled_first_minus_tail"] == pytest.approx(0.00620, abs=5e-5)
    assert pooled["cells"]["C255_B"]["pooled_first_minus_tail"] == pytest.approx(0.0001563555, abs=1e-6)
    asym = pooled["b255_nominal_a_direction_dependence"]
    assert asym["pooled_approach_minus_1_first_bias"] == pytest.approx(0.01321249, abs=1e-6)
    assert asym["pooled_approach_plus_1_first_bias"] == pytest.approx(0.00275162, abs=1e-6)
    rev = pooled["c255_reduced_b_sign_reversal"]
    assert rev["opposite_sign"] is True and rev["both_session_magnitudes_exceed_0_010"] is True
    assert rev["approach_plus_1_session_1"] == pytest.approx(-0.01282115, abs=1e-7)
    assert rev["approach_plus_1_session_2"] == pytest.approx(0.01157031, abs=1e-7)
    assert rev["max_observed_first_abs_error"] == pytest.approx(0.00791668, abs=1e-6)

    # 3. Output inside sealed directories or overwriting protected files MUST fail.
    for bad_out in (
        C3_V3_SEALED / "inside_c3v3.json",
        C3_V2_SEALED / "inside_c3v2.json",
        C3_V1_SEALED / "inside_c3v1.json",
        RUN2 / "inside_run2.json",
        source_budget,
        L1_CERT_FILE,
        L2_CERT_FILE,
    ):
        with pytest.raises(ValueError):
            transfer_cert_cli.main([
                "--c3-v3-dir", str(C3_V3_SEALED),
                "--l1-certificate", str(L1_CERT_FILE),
                "--l2-certificate", str(L2_CERT_FILE),
                "--global-budget-file", str(source_budget),
                "--out", str(bad_out),
            ])

    # 4. Reject different seed, stale certificates, altered knots, truncated digests, and L4 authorization attempts.
    with pytest.raises(ValueError, match="Seed"):
        pilot.certify_l2_transfer_from_sealed(
            C3_V3_SEALED,
            l1_certificate=L1_CERT_FILE,
            l2_certificate=L2_CERT_FILE,
            global_budget_file=source_budget,
            seed=20261219,
        )

    def _write_resigned_transfer(name: str, mutator) -> Path:
        p = tmp_path / name
        d = json.loads(tr_1.read_text(encoding="utf8"))
        mutator(d)
        d.pop("certificate_sha256", None)
        d["certificate_sha256"] = pilot._sha(pilot._canonical_json_bytes(d))
        p.write_text(pilot._encode(d, 2))
        return p

    for idx, mut in enumerate([
        lambda d: d.update(authorized_child_blocks=["L3", "L4"]),
        lambda d: d.update(authorized_child_blocks=["L4"]),
        lambda d: d.update(authorized_child_revision="C3-v3"),
        lambda d: d.update(authorized_illumination="C255"),
        lambda d: d.update(l2_ready=True),
        lambda d: d.update(qualified_reference="ir_3_branch_aware"),
        lambda d: d.update(original_l2_gate_passed=True),
        lambda d: d.update(c3_v3_entry_check_passed=True),
        lambda d: d.update(c3_v3_diagnostics_acquired=True),
        lambda d: d.update(retroactive_l2_qualification_mutation=True),
        lambda d: d.update(l2_certificate_sha256="0" * 64),
        lambda d: d.update(l1_certificate_sha256="0" * 64),
        lambda d: d["source_c3_v3"].update(runner_sha256="67e7fad070fb2bd8"),
        lambda d: d["f_cal_by_branch"]["B255"]["pos"]["nominal_vis_3"].__setitem__(0, 99.5),
    ]):
        bad_path = _write_resigned_transfer(f"bad_transfer_{idx}.json", mut)
        with pytest.raises(ValueError):
            pilot.verify_l2_transfer_certificate(
                bad_path,
                C3_V3_SEALED,
                l1_certificate=L1_CERT_FILE,
                l2_certificate=L2_CERT_FILE,
                global_budget_file=source_budget,
                mode="live",
            )

    # 5. Reject missing evidence, modified evidence, changed failure identity, and extra diagnostic dispatches.
    def _make_disposable_c3_v3(label: str):
        copy_dir = shutil.copytree(C3_V3_SEALED, tmp_path / label)
        reg_path = tmp_path / f"{label}_budget.json"
        reg_obj = json.loads(source_budget.read_bytes())
        cal_obj = read(copy_dir)
        cal_obj["global_budget_file"] = str(reg_path)
        (copy_dir / "pilot_calibration.json").write_text(pilot._encode(cal_obj, 2))
        st_obj = read(copy_dir, pilot.BUDGET_FILE)
        st_obj["global_budget_file"] = str(reg_path)
        (copy_dir / pilot.BUDGET_FILE).write_text(pilot._encode(st_obj, 2))
        man_sha, st_sha = _reseal_copy(copy_dir)
        entry = dict(reg_obj["generations"].pop(str(C3_V3_SEALED)), state_sha256=st_sha)
        if "manifest_sha256" in entry:
            entry["manifest_sha256"] = man_sha
        reg_obj["generations"][str(copy_dir)] = entry
        reg_obj["revision_blocks"][C3_L3_REVISION]["L3"] = {str(copy_dir): 120}
        reg_obj["mode"] = "dry-run"
        reg_path.write_text(pilot._encode(reg_obj, 2))
        return copy_dir, reg_path

    # 5a. Missing raw CSV.
    missing_dir, missing_reg = _make_disposable_c3_v3("c3v3_missing_csv")
    (missing_dir / "0001_L3.csv").unlink()
    with pytest.raises((FileNotFoundError, ValueError)):
        pilot.certify_l2_transfer_from_sealed(
            missing_dir, l1_certificate=L1_CERT_FILE, l2_certificate=L2_CERT_FILE, global_budget_file=missing_reg
        )

    # 5b. Modified raw CSV without resealing -> custody digest failure.
    mod_dir, mod_reg = _make_disposable_c3_v3("c3v3_mod_csv")
    (mod_dir / "0001_L3.csv").write_text((mod_dir / "0001_L3.csv").read_text() + "\n")
    with pytest.raises(ValueError, match="digest"):
        pilot.certify_l2_transfer_from_sealed(
            mod_dir, l1_certificate=L1_CERT_FILE, l2_certificate=L2_CERT_FILE, global_budget_file=mod_reg
        )

    # 5c. Changed failure identity (even when re-sealed into dry-run custody!).
    changed_dir = shutil.copytree(C3_V3_SEALED, tmp_path / "c3v3_changed_fail")
    df_ch = pd.read_csv(changed_dir / "0001_L3.csv")
    # Perturb B255 nominal rows so B255 A mean first bias ALSO fails (>= 0.010), changing failure identity.
    df_ch.loc[60:67, "ir_3"] = df_ch.loc[60:67, "ir_3"] + 45
    df_ch.to_csv(changed_dir / "0001_L3.csv", index=False)
    cal_ch = read(changed_dir)
    cal_ch["mode"] = "dry-run"
    cal_ch["global_budget_file"] = str(tmp_path / "ch_reg.json")
    (changed_dir / "pilot_calibration.json").write_text(pilot._encode(cal_ch, 2))
    ev_ch = (changed_dir / "events.jsonl").read_text().splitlines()
    new_ev_ch = []
    for ln in ev_ch:
        obj = json.loads(ln)
        if obj.get("event") == "received" and obj.get("raw") == "0001_L3.csv":
            obj["sha256"] = pilot._sha((changed_dir / "0001_L3.csv").read_bytes())
        new_ev_ch.append(pilot._encode(obj).strip())
    (changed_dir / "events.jsonl").write_text("\n".join(new_ev_ch) + "\n")
    st_ch = read(changed_dir, pilot.BUDGET_FILE)
    st_ch["global_budget_file"] = cal_ch["global_budget_file"]
    (changed_dir / pilot.BUDGET_FILE).write_text(pilot._encode(st_ch, 2))
    _, st_ch_sha = _reseal_copy(changed_dir)
    reg_ch = json.loads(source_budget.read_bytes())
    reg_ch["mode"] = "dry-run"
    reg_ch["generations"].pop(str(C3_V3_SEALED))
    reg_ch["generations"][str(changed_dir)] = dict(reserved_credits=120, wallet_delta=37, state_sha256=st_ch_sha)
    reg_ch["revision_blocks"][C3_L3_REVISION]["L3"] = {str(changed_dir): 120}
    ch_reg_path = tmp_path / "ch_reg.json"
    ch_reg_path.write_text(pilot._encode(reg_ch, 2))
    with pytest.raises((ValueError, pilot.CalibrationStop)):
        pilot.certify_l2_transfer_from_sealed(
            changed_dir, l1_certificate=L1_CERT_FILE, l2_certificate=L2_CERT_FILE, global_budget_file=ch_reg_path
        )

    # 5d. Extra diagnostic dispatch in events.jsonl (even when re-sealed).
    extra_dir = shutil.copytree(C3_V3_SEALED, tmp_path / "c3v3_extra_diag")
    cal_ex = read(extra_dir)
    cal_ex["mode"] = "dry-run"
    cal_ex["global_budget_file"] = str(tmp_path / "ex_reg.json")
    (extra_dir / "pilot_calibration.json").write_text(pilot._encode(cal_ex, 2))
    extra_ev = dict(
        utc="2026-12-19T00:00:00+00:00", monotonic=1.0, event="dispatch",
        block="L3", label="diagnostics_0", session_id=pilot.C3_V3_SESSION_ID,
        instructions=[], retries=0, quote=None, estimate_s=31.8, remaining_s=70.0,
    )
    (extra_dir / "events.jsonl").write_text(
        (extra_dir / "events.jsonl").read_text() + pilot._encode(extra_ev)
    )
    st_ex = read(extra_dir, pilot.BUDGET_FILE)
    st_ex["mode"] = "dry-run"
    st_ex["global_budget_file"] = cal_ex["global_budget_file"]
    (extra_dir / pilot.BUDGET_FILE).write_text(pilot._encode(st_ex, 2))
    man_ex_obj = read(extra_dir, "pilot_custody_manifest.json")
    man_ex_obj["mode"] = "dry-run"
    (extra_dir / "pilot_custody_manifest.json").write_text(pilot._encode(man_ex_obj, 2))
    _, st_ex_sha = _reseal_copy(extra_dir)
    reg_ex = json.loads(source_budget.read_bytes())
    reg_ex["mode"] = "dry-run"
    reg_ex["generations"].pop(str(C3_V3_SEALED))
    reg_ex["generations"][str(extra_dir)] = dict(reserved_credits=120, wallet_delta=37, state_sha256=st_ex_sha)
    reg_ex["revision_blocks"][C3_L3_REVISION]["L3"] = {str(extra_dir): 120}
    ex_reg_path = tmp_path / "ex_reg.json"
    ex_reg_path.write_text(pilot._encode(reg_ex, 2))
    with pytest.raises(ValueError, match="diagnostic dispatch"):
        pilot.certify_l2_transfer_from_sealed(
            extra_dir, l1_certificate=L1_CERT_FILE, l2_certificate=L2_CERT_FILE, global_budget_file=ex_reg_path
        )

    assert _live_campaign_hashes() == before


def test_turn13_r42_isolation_wallets_duplicates_interrupted_overflow_obsolete_and_alt_paths(
    tmp_path, monkeypatch
):
    before = _live_campaign_hashes()

    # 1. Wrong starting wallets (specifically 619 and 621, plus 504, 657, 114) rejected before opening.
    for bad_wallet in (619, 621, 504, 657, 114):
        with pytest.MonkeyPatch.context() as mp:
            reg_w, virt_w = _isolated_c3_v4_live_env(tmp_path / f"w_{bad_wallet}", mp, balance=bad_wallet)
            out_w = tmp_path / f"w_{bad_wallet}" / "out"
            rc = cli.main(_c3_v4_cli_args(out_w, reg_w))
            assert rc == 1 and virt_w.counter == 0
            assert read(out_w)["status"] == "interrupted"
            assert read(out_w)["reserved_credits"] == 0

    # 2. Gross (870), net (495), raw 1000 cap, and minimum wallet (505) overflow checks.
    # Refunds (120 provider reset + 83 early release) NEVER convert to fresh gross capacity.
    for bad_gross, bad_net in ((756, 380), (755, 381), (870, 380), (755, 495), (886, 380)):
        g = pilot.CreditGuard(
            115,
            calibration_revision=C3_V4_REVISION,
            l1_certificate=L1_CERT_FILE,
            l2_certificate=L2_CERT_FILE,
            transfer_certificate=TRANSFER_CERT_FILE,
        )
        g.other_gross, g.other_net = bad_gross, bad_net
        g._reset_refunds = {"legacy_outage": 120}
        assert g.available("L3") < 115
        with pytest.raises(pilot.BudgetStop):
            g.commit("L3", 115)

    # 3. Duplicate children, sibling locks, and resume-after-reservation across complete/partial/interrupted.
    for outcome in ("complete", "partial", "interrupted"):
        case_root = tmp_path / f"dup_{outcome}"
        reg_dup = case_root / pilot.GLOBAL_BUDGET_FILE
        reg_dup.parent.mkdir(parents=True, exist_ok=True)
        _pre_c3_v4_registry(monkeypatch, reg_dup)
        first = case_root / "c3_v4_first"
        adapter = pilot.MockChamberAdapter(
            hardware_profile=C3_PROFILE,
            cv=0,
            incomplete_reply_on="diagnostics_0" if outcome == "partial" else None,
        )
        kwargs = dict(
            calibration_revision=C3_V4_REVISION,
            parent_dir=C3_V3_SEALED,
            l1_certificate=L1_CERT_FILE,
            l2_certificate=L2_CERT_FILE,
            transfer_certificate=TRANSFER_CERT_FILE,
            global_budget_file=reg_dup,
            blocks=["L3"],
            max_credits=115,
            recipes=COLOR_RECIPES,
            probe_angle_deg=30.0,
            paired_k_values=(1, 10, 12),
        )
        if outcome == "interrupted":
            adapter.session = Mock(side_effect=RuntimeError("simulated C3-v4 opening crash"))
            with pytest.raises(RuntimeError, match="simulated C3-v4 opening crash"):
                pilot.run_pilot(first, adapter=adapter, **kwargs)
        else:
            res_first = pilot.run_pilot(first, adapter=adapter, **kwargs)
            assert res_first["status"] == outcome

        reg_after = reg_dup.read_bytes()
        parsed_reg = json.loads(reg_after)
        # Historical (C3-v3, L3) stays permanently consumed alongside new (C3-v4, L3)!
        assert parsed_reg["revision_blocks"][C3_L3_REVISION] == {"L3": {str(C3_V3_SEALED): 120}}
        assert parsed_reg["revision_blocks"][C3_V4_REVISION] == {"L3": {str(first): 115}}
        assert parsed_reg["global_gross_reserved"] == 870

        fresh_adapter = pilot.MockChamberAdapter(hardware_profile=C3_PROFILE, cv=0)
        for target in (first, case_root / "c3_v4_sibling"):
            with pytest.raises(pilot.BudgetStop):
                pilot.run_pilot(target, adapter=fresh_adapter, **kwargs)
        assert fresh_adapter.counter == 0
        assert reg_dup.read_bytes() == reg_after

    # 4. Obsolete revisions rejected against the historical 8-generation 755/380 registry, plus unknown revisions.
    reg_obs = tmp_path / "reg_obs.json"
    _pre_c3_v4_registry(monkeypatch, reg_obs)
    with pytest.raises(pilot.BudgetStop, match="already been reserved"):
        pilot.run_pilot(
            tmp_path / "obs_c3v3",
            calibration_revision=C3_L3_REVISION,
            parent_dir=C3_V2_SEALED,
            l1_certificate=L1_CERT_FILE,
            l2_certificate=L2_CERT_FILE,
            global_budget_file=reg_obs,
            blocks=["L3"],
            max_credits=120,
            recipes=COLOR_RECIPES,
            probe_angle_deg=30.0,
            paired_k_values=(1, 10, 12),
        )
    with pytest.raises((ValueError, pilot.BudgetStop)):
        pilot.run_pilot(
            tmp_path / "obs_c3v2",
            calibration_revision=C3_L2_REVISION,
            parent_dir=C3_V1_SEALED,
            l1_certificate=L1_CERT_FILE,
            global_budget_file=reg_obs,
            blocks=["L2"],
            max_credits=145,
            recipes=COLOR_RECIPES,
            probe_angle_deg=30.0,
            paired_k_values=(1, 10, 12),
        )
    with pytest.raises((ValueError, pilot.BudgetStop)):
        pilot.run_pilot(
            tmp_path / "obs_c3v1",
            calibration_revision=C3_REVISION,
            parent_dir=DC_COMPLETED,
            global_budget_file=reg_obs,
            blocks=["L1"],
            max_credits=110,
            recipes=COLOR_RECIPES,
            probe_angle_deg=35.0,
            paired_k_values=(1, 10, 12),
        )
    for unknown_rev in ("C3-v0", "C3-v6", "L4A", "L4A-v1"):
        with pytest.raises(ValueError, match="Unknown calibration revision"):
            pilot.CreditGuard(115, calibration_revision=unknown_rev)

    # 5. Stale non-empty child path, wrong parents, and alternate CLI & Python API command paths rejected.
    occupied = tmp_path / "occupied_c3v4"
    occupied.mkdir()
    (occupied / "stale.txt").write_text("stale")
    with pytest.raises(ValueError, match="fresh empty child"):
        pilot.run_pilot(
            occupied,
            calibration_revision=C3_V4_REVISION,
            parent_dir=C3_V3_SEALED,
            l1_certificate=L1_CERT_FILE,
            l2_certificate=L2_CERT_FILE,
            transfer_certificate=TRANSFER_CERT_FILE,
            global_budget_file=reg_obs,
            blocks=["L3"],
            max_credits=115,
            recipes=COLOR_RECIPES,
            probe_angle_deg=30.0,
            paired_k_values=(1, 10, 12),
        )

    for wrong_parent in (RUN1, RUN2, DC_COMPLETED, C3_V1_SEALED, C3_V2_SEALED):
        with pytest.raises(ValueError):
            pilot.run_pilot(
                tmp_path / f"wrong_p_{wrong_parent.name}",
                calibration_revision=C3_V4_REVISION,
                parent_dir=wrong_parent,
                l1_certificate=L1_CERT_FILE,
                l2_certificate=L2_CERT_FILE,
                transfer_certificate=TRANSFER_CERT_FILE,
                global_budget_file=reg_obs,
                blocks=["L3"],
                max_credits=115,
                recipes=COLOR_RECIPES,
                probe_angle_deg=30.0,
                paired_k_values=(1, 10, 12),
            )

    base_cli = _c3_v4_cli_args(tmp_path / "cli_bad", reg_obs, mode="dry-run")
    for bad_override in (
        ["--queue"],
        ["--blocks", "L0"],
        ["--blocks", "L1"],
        ["--blocks", "L2"],
        ["--blocks", "L4"],
        ["--blocks", "L3,L4"],
        ["--blocks", "L3,Reserve"],
        ["--blocks", "W0"],
        ["--wind-chamber-id", "wt-offline"],
        ["--full-detector-grid"],
        ["--max-credits", "116"],
        ["--probe-angle-deg", "35"],
        ["--paired-k-values", "1,4"],
        ["--reference-mode", "vis_fallback"],
        ["--recipes", "B255", "G255", "C255"],
        ["--frames-per-observation", "4"],
        ["--discard-frames", "1"],
        ["--settling-wait-ms", "10"],
    ):
        with pytest.raises(SystemExit):
            cli.parse_args(base_cli + bad_override)

    for missing_flag in ("--l1-certificate", "--l2-certificate", "--transfer-certificate", "--parent-dir"):
        trimmed = [
            a for i, a in enumerate(base_cli)
            if a != missing_flag and (i == 0 or base_cli[i - 1] != missing_flag)
        ]
        with pytest.raises(SystemExit):
            cli.parse_args(trimmed)

    with pytest.raises(SystemExit):
        cli.parse_args([
            "--mode", "dry-run", "--calibration-revision", C3_L3_REVISION,
            "--parent-dir", str(C3_V2_SEALED),
            "--l1-certificate", str(L1_CERT_FILE),
            "--l2-certificate", str(L2_CERT_FILE),
            "--transfer-certificate", str(TRANSFER_CERT_FILE),
            "--out-dir", str(tmp_path / "c3v3_with_tr"),
            "--global-budget-file", str(reg_obs),
            "--blocks", "L3", "--max-credits", "120",
            "--recipes", *COLOR_RECIPES, "--probe-angle-deg", "30", "--paired-k-values", "1,10,12",
        ])

    # Direct Python API alternate command paths (L4, queue, wrong chamber, vis_fallback) also fail closed.
    for api_bad in (
        dict(blocks=["L4"]),
        dict(blocks=["L3", "L4"]),
        dict(blocks=["L3", "Reserve"]),
        dict(queue=True),
        dict(reference_mode="vis_fallback"),
        dict(light_chamber_id="lt-wrong"),
    ):
        call_kw = dict(
            calibration_revision=C3_V4_REVISION,
            parent_dir=C3_V3_SEALED,
            l1_certificate=L1_CERT_FILE,
            l2_certificate=L2_CERT_FILE,
            transfer_certificate=TRANSFER_CERT_FILE,
            global_budget_file=reg_obs,
            blocks=["L3"],
            max_credits=115,
            recipes=COLOR_RECIPES,
            probe_angle_deg=30.0,
            paired_k_values=(1, 10, 12),
        )
        call_kw.update(api_bad)
        with pytest.raises(ValueError):
            pilot.run_pilot(tmp_path / "api_bad", **call_kw)

    # 6. Stage-gated reference dispatch: fail closed when b255_entry_passed is absent or False.
    with pytest.MonkeyPatch.context() as mp:
        reg_gate, _ = _isolated_c3_v4_live_env(tmp_path / "gate_check", mp, balance=620)
        g_gate = pilot.CreditGuard(
            115,
            calibration_revision=C3_V4_REVISION,
            l1_certificate=L1_CERT_FILE,
            l2_certificate=L2_CERT_FILE,
            transfer_certificate=TRANSFER_CERT_FILE,
        )
        with g_gate.locked(
            tmp_path / "gate_check" / "probe", "live", "lt-aeon-dlpv", None, C3_V3_SEALED, reg_gate
        ) as pre:
            assert pilot._ready(pre, "L1") is True
            assert pilot._ready(pre, "L2") is False
            assert pilot._prereq_ready(pre, "L3") is True
            assert pilot._prereq_ready(pre, "L4") is False
            assert pilot._effective_reference(pre, block="L4") is None
            assert pilot._effective_reference(pre, block="L3", stage="l3_b255_entry_check") == "ir_3_branch_aware"
            # Absent L3 / absent b255_entry_passed MUST fail closed for diagnostics and generic L3 lookup!
            assert pilot._effective_reference(pre, block="L3") is None
            assert pilot._effective_reference(pre, block="L3", stage="diagnostics_0") is None
            pre_with_empty_l3 = dict(pre, L3={"c3_v3_entry_check_passed": False})
            assert pilot._effective_reference(pre_with_empty_l3, block="L3") is None
            assert pilot._effective_reference(pre_with_empty_l3, block="L3", stage="diagnostics_0") is None
            pre_with_failed_l3 = dict(
                pre, L3={"c3_v3_entry_check_passed": False, "b255_entry_passed": False, "b255_entry_check": {"passed": False}}
            )
            assert pilot._effective_reference(pre_with_failed_l3, block="L3", stage="l3_b255_entry_check") is None
            assert pilot._effective_reference(pre_with_failed_l3, block="L3", stage="diagnostics_0") is None
            pre_with_passed_l3 = dict(
                pre, L3={"c3_v3_entry_check_passed": False, "b255_entry_passed": True, "b255_entry_check": {"passed": True}}
            )
            assert pilot._effective_reference(pre_with_passed_l3, block="L3", stage="diagnostics_0") == "ir_3_branch_aware"
            assert pilot._effective_reference(pre_with_passed_l3, block="L3") == "ir_3_branch_aware"
            assert pilot._ready(pre_with_passed_l3, "L2") is False
            assert pilot._prereq_ready(pre_with_passed_l3, "L4") is False

    assert _live_campaign_hashes() == before


def test_turn13_r43_r44_r45_exact_c3_v4_cli_replay_wire_plans_b255_only_and_pricing(tmp_path, monkeypatch):
    before = _live_campaign_hashes()

    # 1. Validate verbatim Turn-13 Section 4 CLI launch contract from repository root.
    with pytest.MonkeyPatch.context() as parse_ctx:
        parse_ctx.chdir(ROOT.parent)
        parsed = cli.parse_args([
            "--mode", "live",
            "--calibration-revision", "C3-v4",
            "--light-chamber-id", "lt-aeon-dlpv",
            "--parent-dir", "workflow/02_p0_pilot/live_lt_aeon_dlpv_c3_v3",
            "--l1-certificate", "workflow/02_p0_pilot/certificates/c3_v1_l1_cert_v1.json",
            "--l2-certificate", "workflow/02_p0_pilot/certificates/c3_v2_l2_cert_v1.json",
            "--transfer-certificate", "workflow/02_p0_pilot/certificates/c3_v3_l2_transfer_cert_v1.json",
            "--out-dir", "workflow/02_p0_pilot/live_lt_aeon_dlpv_c3_v4",
            "--global-budget-file", "workflow/02_p0_pilot/pilot_global_budget.json",
            "--blocks", "L3",
            "--max-credits", "115",
            "--recipes", "G255", "B255", "C255",
            "--frames-per-observation", "1",
            "--discard-frames", "0",
            "--settling-wait-ms", "0",
            "--probe-angle-deg", "30",
            "--paired-k-values", "1,10,12",
            "--reference-mode", "auto",
            "--seed", "20261218",
            "--confirm-live",
        ])
    assert parsed.calibration_revision == "C3-v4"
    assert parsed.max_credits == 115 and parsed.blocks == ["L3"]
    assert parsed.transfer_certificate == Path("workflow/02_p0_pilot/certificates/c3_v3_l2_transfer_cert_v1.json")

    # 2. Execute isolated dry-run first, then stubbed verbatim live-argument CLI replay (balance=620).
    dry_reg = tmp_path / "dry" / pilot.GLOBAL_BUDGET_FILE
    _pre_c3_v4_registry(monkeypatch, dry_reg)
    dry_out = tmp_path / "dry" / "c3_v4_dry"
    assert cli.main(_c3_v4_cli_args(dry_out, dry_reg, mode="dry-run") + ["--mock-cv", "0.003"]) == 0
    dry_res = read(dry_out)
    assert dry_res["status"] == "complete" and dry_res["L3"]["b255_entry_passed"] is True

    registry, virtual = _isolated_c3_v4_live_env(
        tmp_path / "live_stub", monkeypatch, balance=620, cv=.003, startup_s=26.07837218901841, request_latency_s=1.5
    )
    virtual.pre_opening_s = 2.70919081098159
    child_dir = tmp_path / "live_stub" / "live_lt_aeon_dlpv_c3_v4"
    rc = cli.main(_c3_v4_cli_args(child_dir, registry, mode="live"))
    assert rc == 0
    assert virtual.counter == 1
    result = read(child_dir)
    state = read(child_dir, pilot.BUDGET_FILE)

    # R42 ledger & namespace assertions.
    assert result["status"] == result["acquisition_status"] == "complete"
    assert result["diagnostic_acquisition_status"] == "complete"
    assert result["calibration_status"] == "qualified"
    assert result["wallet_reconciled"] is True
    assert result["automatic_retries"] == 0
    assert result["l1_certified"] is True
    assert result["l2_evidence_certified"] is True
    assert result["l2_transfer_certified"] is True
    assert result["l2_ready"] is False and state["l2_ready"] is False
    assert result["c3_v3_entry_check_passed"] is False and state["c3_v3_entry_check_passed"] is False
    assert result["b255_entry_passed"] is True and state["b255_entry_passed"] is True
    assert result["L2"]["qualified_reference"] is None
    assert pilot._ready(result, "L2") is False
    assert pilot._prereq_ready(result, "L4") is False
    assert result["reserved_credits"] == 115
    assert result["global_gross_reserved"] == 870
    assert result["c3_v4_gross_ceiling"] == 870
    assert result["c3_v4_net_ceiling"] == 495
    assert result["c3_v4_min_wallet_credits"] == 505
    assert result["provider_reset_refunded_credits"] == 120
    assert result["effective_gross_reserved"] == 750
    assert 380 < result["global_net_spent"] == 380 + result["wallet_delta"] <= 495
    assert virtual.wallet() == 620 - result["wallet_delta"] >= 505

    # R43 assertions: 44-frame B255-only wire plan, single initial RGB triplet, repeated A write, no C255 cells.
    l3 = result["L3"]
    assert l3["c3_v3_entry_check_passed"] is False
    assert l3["b255_entry_passed"] is True
    assert "entry_check_passed" not in l3
    entry = l3["b255_entry_check"]
    assert entry["passed"] is True and entry["failed_checks"] == []
    assert entry["total_frames"] == 44
    assert (entry["conditioning_frames"], entry["targeted_frames"], entry["restoration_frames"]) == (24, 16, 4)
    assert entry["c255_cells_evaluated"] == 0 and entry["c255_cells_imputed"] is False
    assert entry["reduced_b_transient_gate_applied"] is False
    assert set(entry["cell_summaries"]) == {"B255_A", "B255_B"}
    assert [c["row"] for c in entry["conditioning_tail_checks"]] == [20, 21, 22, 23]
    assert [c["row"] for c in entry["restoration_checks"]] == [40, 41, 42, 43]
    assert entry["elapsed_illumination_time_s"] > 0.0
    assert entry["upstream_vis1_ir1"]["vis_1_mean"] > 0.0 and entry["upstream_vis1_ir1"]["ir_1_mean"] > 0.0

    disp_events = [e for e in events(child_dir) if e["event"] == "dispatch"]
    assert [e["label"] for e in disp_events] == ["l3_b255_entry_check", "diagnostics_0", "diagnostics_1"]
    entry_wire = disp_events[0]["instructions"]
    rgb_cmds = [cmd for cmd in entry_wire if any(cmd.startswith(f"SET,{ch},") for ch in ("red", "green", "blue"))]
    # Only the single initial B255 RGB triplet!
    assert len(rgb_cmds) == 3
    assert {
        (cmd.split(",")[1], float(cmd.split(",")[2])) for cmd in rgb_cmds
    } == {("red", 0.0), ("green", 0.0), ("blue", 255.0)}
    pol1_cmds = [float(cmd.split(",")[2]) for cmd in entry_wire if cmd.startswith("SET,pol_1,")]
    assert pol1_cmds == [-1.9125, 30.125, 28.125, 26.125, 28.125, -1.9125]
    msr_cmds = [cmd for cmd in entry_wire if cmd.startswith("MSR,")]
    assert msr_cmds == ["MSR,24,0", "MSR,4,0", "MSR,4,0", "MSR,4,0", "MSR,4,0", "MSR,4,0"]
    # Both detector writes per burst including repeated A (setup + 4 bursts + restore = 6 detector pairs).
    diode_cmds = [int(float(cmd.split(",")[2])) for cmd in entry_wire if cmd.startswith("SET,diode_vis_3,")]
    tvis_cmds = [int(float(cmd.split(",")[2])) for cmd in entry_wire if cmd.startswith("SET,t_vis_3,")]
    assert diode_cmds == [1, 0, 1, 1, 0, 1]
    assert len(tvis_cmds) == 6 and all(c == 3 for c in tvis_cmds)

    # R44 assertions: all 172 frames strictly B255, unchanged diagnostic wire plans, +-30.0375 workload, 24 remedies.
    total_rows = 0
    for ev in disp_events:
        for cmd in ev["instructions"]:
            assert not cmd.startswith("SET,red,") or float(cmd.split(",")[2]) == 0.0
            assert not cmd.startswith("SET,green,") or float(cmd.split(",")[2]) == 0.0
            assert not cmd.startswith("SET,blue,") or float(cmd.split(",")[2]) == 255.0
        df_sub = _raw_batch(child_dir, ev["label"])
        assert (df_sub[["red", "green", "blue"]] == [0, 0, 255]).all().all()
        total_rows += len(df_sub)
    assert total_rows == 172

    assert [t["state"] for t in l3["trials"] if t["pass"] == 0] == ["sham", "B", "A+", "A-"]
    assert [t["state"] for t in l3["trials"] if t["pass"] == 1] == ["B", "A+", "A-", "sham"]
    assert result["operating_contract"]["version"] == pilot.C3_V4_CONTRACT_VERSION == "optical-v1.1-c3-v4"
    assert result["design"]["workload_version"] == pilot.C3_V4_WORKLOAD_VERSION
    off_axis = sorted({abs(theta) for theta, _ in result["design"]["workload"] if theta != 0})
    assert off_axis == [pytest.approx(30.0375)]
    assert {abs(theta) for theta, _ in pilot.WORKLOAD if theta != 0} == {35}

    cons = l3["remedy_reference_consistency"]
    assert cons["consistent"] is True
    assert cons["nominal_keys_complete_unique"] is True and cons["b_to_sham_keys_complete_unique"] is True
    assert cons["nominal_commands_matched"] is True and cons["b_to_sham_commands_matched"] is True
    assert len(cons["nominal_error_matrix"]) == 18 and len(cons["b_to_sham_error_matrix"]) == 6
    assert l3["remedy_error_envelope"] == pytest.approx(2.0 * 0.040 * 719.5 / 464.7251045496894)
    assert l3["remedy_loss_separation"] > l3["remedy_error_envelope"]
    assert l3["remedy_ordering_robust"] is True

    # R45 assertions: exact Turn-13 pricing table & non-erosion of conservative 4.483492921 s request floor!
    tp = l3["timing_provenance"]
    assert tp["total_raw_frames"] == 172
    assert [s["rows"] for s in tp["submissions"]] == [44, 64, 64]
    adm0, adm1, adm2 = tp["schedule_admissions"]
    assert adm0["pending_estimates_s"]["l3_b255_entry_check"] == pytest.approx(10.774442, abs=1e-5)
    assert adm0["pending_estimates_s"]["diagnostics_0"] == pytest.approx(31.818941, abs=1e-5)
    assert adm0["pending_estimates_s"]["diagnostics_1"] == pytest.approx(31.813275, abs=1e-5)
    fixed_s = 2.70919081098159 + 26.07837218901841 + 6.0
    assert adm0["total_remaining_estimate_s"] + fixed_s == pytest.approx(109.194221, abs=1e-5)
    assert adm0["projected_post_cleanup_margin_s"] == pytest.approx(5.805779, abs=1e-5)
    # Even though mock request_latency_s=1.5 s was fast on l3_b255_entry_check, t_request NEVER eroded below 4.483492921!
    assert adm1["t_request_s"] == pytest.approx(4.483492921030123, abs=1e-9)
    assert adm2["t_request_s"] == pytest.approx(4.483492921030123, abs=1e-9)

    # Verify stress projections (6 s request -> 113.744 s; 10% slower motion -> 112.338 s; both -> 116.887 s > 115 s)
    # and B255-only wire rejection on red/green activation.
    with pytest.raises(pilot.CalibrationStop, match="B255-only"):
        pilot._assert_c3_v4_b255_only_instructions(
            "bad_green", [("set", "red", 0), ("set", "green", 255), ("set", "blue", 255), ("measure", 1)]
        )
    with pytest.raises(pilot.CalibrationStop, match="B255-only"):
        pilot._assert_c3_v4_b255_only_instructions(
            "bad_red", [("set", "red", 1), ("set", "green", 0), ("set", "blue", 255), ("measure", 1)]
        )

    # Reduced-B transient contrast > 0.010 (< 0.040 individual errors) is NOT gated in C3-v4!
    with pytest.MonkeyPatch.context() as mp:
        reg_btr, _ = _isolated_c3_v4_live_env(tmp_path / "b_tr_not_gated", mp, balance=620, cv=0)
        orig_light = pilot._MockSession._light

        def inject_b255_b_transient(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "l3_b255_entry_check":
                # Row 24 (approach -1 B first row) and row 36 (approach +1 B first row): ~+0.016 transient, < 0.040.
                for r_i in (24, 36):
                    frame.loc[r_i, "ir_3"] = int(frame.loc[r_i, "ir_3"]) + 24

        mp.setattr(pilot._MockSession, "_light", inject_b255_b_transient)
        out_btr = tmp_path / "b_tr_not_gated" / "out"
        assert cli.main(_c3_v4_cli_args(out_btr, reg_btr)) == 0
        btr_entry = read(out_btr)["L3"]["b255_entry_check"]
        assert abs(btr_entry["b255_reduced_mean_first_minus_tail"]) > 0.010
        assert btr_entry["passed"] is True

    assert _live_campaign_hashes() == before


@pytest.mark.parametrize("target_row", [20, 21, 22, 23, 40, 41, 42, 43])
@pytest.mark.parametrize("injection_kind", ["minus_35_vis", "exact_0_040"])
def test_turn13_r43_r46_all_8_remapped_centered_rows_and_exact_0_040_boundary(
    tmp_path, monkeypatch, target_row, injection_kind
):
    """Inject errors separately at each of the 8 remapped center rows (20..23, 40..43) + exact 0.040 boundary."""
    before = _live_campaign_hashes()
    l2_cert = json.loads(L2_CERT_FILE.read_text(encoding="utf8"))["L2"]
    b255_phase = l2_cert["theta_0_ir_deg_by_level"]["B255"]
    b255_branches = l2_cert["f_cal_by_branch"]["B255"]
    registry, _ = _isolated_c3_v4_live_env(tmp_path, monkeypatch, balance=620, cv=0)
    orig_light = pilot._MockSession._light

    def inject_center_row(self, frame):
        orig_light(self, frame)
        if self.owner.current_label == "l3_b255_entry_check":
            if injection_kind == "minus_35_vis":
                frame.loc[target_row, "vis_3"] = int(frame.loc[target_row, "vis_3"]) - 35
            else:
                row_df = frame.iloc[target_row:target_row + 1]
                br = pilot._encoder_branch(row_df, b255_phase)
                knots = b255_branches[br]
                pred_380 = float(np.interp(380.0, knots["ir_3"], knots["nominal_vis_3"]))
                exact_vis = pred_380 - pilot.EPSILON_L * 719.5
                frame["vis_3"] = frame["vis_3"].astype(float)
                frame.loc[target_row, "ir_3"] = 380
                frame.loc[target_row, "vis_3"] = exact_vis

    monkeypatch.setattr(pilot._MockSession, "_light", inject_center_row)
    out_dir = tmp_path / f"c4_center_{target_row}_{injection_kind}"
    assert cli.main(_c3_v4_cli_args(out_dir, registry)) == 1
    res = read(out_dir)
    assert res["status"] == "partial"
    assert res["b255_entry_passed"] is False and res["c3_v3_entry_check_passed"] is False
    assert res["diagnostic_acquisition_status"] == "not_started"
    assert res["calibration_status"] == "entry_check_failed"
    assert [e["label"] for e in events(out_dir) if e["event"] == "dispatch"] == ["l3_b255_entry_check"]
    entry = res["L3"]["b255_entry_check"]
    assert entry["passed"] is False
    all_8 = entry["centered_frame_checks"]
    assert [c["row"] for c in all_8] == [20, 21, 22, 23, 40, 41, 42, 43]
    assert [c["row"] for c in all_8 if not c["passed"]] == [target_row]
    rec = next(c for c in all_8 if c["row"] == target_row)
    if injection_kind == "exact_0_040":
        assert rec["abs_error"] == pilot.EPSILON_L == 0.040
    else:
        assert rec["abs_error"] > pilot.EPSILON_L
    assert _live_campaign_hashes() == before


@pytest.mark.parametrize(
    "burst_idx,approach,mode_key,start_row",
    [
        (0, -1, "B", 24),
        (1, -1, "A", 28),
        (2, 1, "A", 32),
        (3, 1, "B", 36),
    ],
)
@pytest.mark.parametrize("window", ["first", "settled"])
@pytest.mark.parametrize("boundary", ["exceed", "exact_0_040"])
def test_turn13_r43_r46_all_4_targeted_first_and_4_settled_predictions_in_both_approaches(
    tmp_path, monkeypatch, burst_idx, approach, mode_key, start_row, window, boundary
):
    """Inject errors separately at first and settled predictions across all 4 targeted bursts in both approaches."""
    before = _live_campaign_hashes()
    l2_cert = json.loads(L2_CERT_FILE.read_text(encoding="utf8"))["L2"]
    b255_phase = l2_cert["theta_0_ir_deg_by_level"]["B255"]
    b255_branches = l2_cert["f_cal_by_branch"]["B255"]
    registry, _ = _isolated_c3_v4_live_env(tmp_path, monkeypatch, balance=620, cv=0)
    orig_light = pilot._MockSession._light
    partner_start = (32 if approach == -1 else 28) if mode_key == "A" else (28 if approach == -1 else 32)

    def inject_burst(self, frame):
        orig_light(self, frame)
        if self.owner.current_label == "l3_b255_entry_check":
            desired_err = pilot.EPSILON_L if boundary == "exact_0_040" else 0.048
            burst_df = frame.iloc[start_row:start_row + 4]
            br = pilot._encoder_branch(burst_df if window == "first" else burst_df.iloc[2:], b255_phase)
            knots = b255_branches[br]
            pred_380 = float(np.interp(380.0, knots["ir_3"], knots["nominal_vis_3"]))
            exact_target = pred_380 - desired_err * 719.5
            frame["ir_3"] = frame["ir_3"].astype(float)
            frame["vis_3"] = frame["vis_3"].astype(float)
            # Keep all other targeted bursts near exact_target (~225 VIS counts -> ir_3 ~ 340) so ONLY this window fails!
            frame.loc[24:39, "ir_3"] = 340.0
            frame.loc[28:35, "vis_3"] = exact_target
            if window == "first":
                frame.loc[start_row, "ir_3"] = 380.0
            else:
                frame.loc[start_row + 2, "ir_3"] = 380.0
                frame.loc[start_row + 3, "ir_3"] = 380.0

    monkeypatch.setattr(pilot._MockSession, "_light", inject_burst)
    out_dir = tmp_path / f"burst_{burst_idx}_{window}_{boundary}"
    assert cli.main(_c3_v4_cli_args(out_dir, registry)) == 1
    res = read(out_dir)
    assert res["status"] == "partial"
    assert [e["label"] for e in events(out_dir) if e["event"] == "dispatch"] == ["l3_b255_entry_check"]
    entry = res["L3"]["b255_entry_check"]
    assert entry["passed"] is False
    b_rec = entry["burst_checks"][burst_idx]
    assert b_rec["approach"] == approach and b_rec["mode"] == mode_key
    if window == "first":
        assert b_rec["first_passed"] is False and b_rec["settled_passed"] is True
        assert "all_4_first_obs_abs_error_lt_0_040" in entry["failed_checks"]
        if boundary == "exact_0_040":
            assert abs(b_rec["first_obs_error"]) == pytest.approx(0.040, abs=1e-12)
    else:
        assert b_rec["settled_passed"] is False and b_rec["first_passed"] is True
        assert "all_4_settled_abs_error_lt_0_040" in entry["failed_checks"]
        if boundary == "exact_0_040":
            assert abs(b_rec["settled_error"]) == pytest.approx(0.040, abs=1e-12)
    assert _live_campaign_hashes() == before


@pytest.mark.parametrize(
    "case_name",
    [
        "b255_a_bias_exact_0_010",
        "b255_a_bias_gt_0_010",
        "nan_value",
        "unsupported_ir",
        "high_clipping",
        "low_floor_clipping",
        "pol1_echo_mismatch",
        "discrete_echo_mismatch",
        "rgb_echo_mismatch",
        "stall_before_entry",
        "stall_before_diag_0",
        "stall_before_diag_1",
        "combined_6s_req_and_10pct_slow_motor",
    ],
)
def test_turn13_r43_r45_r46_thresholds_nan_support_clipping_echo_and_timing_stalls(
    tmp_path, monkeypatch, case_name
):
    before = _live_campaign_hashes()
    l2_cert = json.loads(L2_CERT_FILE.read_text(encoding="utf8"))["L2"]
    b255_phase = l2_cert["theta_0_ir_deg_by_level"]["B255"]
    b255_branches = l2_cert["f_cal_by_branch"]["B255"]
    startup_s = 80.0 if case_name == "stall_before_entry" else 26.07837218901841
    req_lat = 6.0 if case_name == "combined_6s_req_and_10pct_slow_motor" else 1.5
    registry, virtual = _isolated_c3_v4_live_env(
        tmp_path, monkeypatch, balance=620, cv=0, startup_s=startup_s, request_latency_s=req_lat
    )
    virtual.pre_opening_s = 2.70919081098159
    orig_light = pilot._MockSession._light
    orig_submit = pilot._MockSession._submit_instructions

    if case_name in ("b255_a_bias_exact_0_010", "b255_a_bias_gt_0_010"):
        target_bias = 0.010 if case_name == "b255_a_bias_exact_0_010" else 0.0125

        def inject_a_bias(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "l3_b255_entry_check":
                frame["ir_3"] = frame["ir_3"].astype(float)
                frame["vis_3"] = frame["vis_3"].astype(float)
                # At ir_3=40.0 on B255 neg branch, (pred_40 - (pred_40 - 0.010*719.5)) / 719.5 == 0.010 to 0 ULP!
                frame.loc[24:39, "ir_3"] = 35.0
                for a_start, partner_start in ((28, 32), (32, 28)):
                    br = pilot._encoder_branch(frame.iloc[a_start:a_start + 4], b255_phase)
                    knots = b255_branches[br]
                    pred_40 = float(np.interp(40.0, knots["ir_3"], knots["nominal_vis_3"]))
                    frame.loc[a_start, "ir_3"] = 40.0
                    frame.loc[partner_start:partner_start + 3, "vis_3"] = pred_40 - target_bias * 719.5

        monkeypatch.setattr(pilot._MockSession, "_light", inject_a_bias)
    elif case_name == "nan_value":
        def inject_nan(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "l3_b255_entry_check":
                frame["ir_3"] = frame["ir_3"].astype(float)
                frame.loc[20, "ir_3"] = float("nan")

        monkeypatch.setattr(pilot._MockSession, "_light", inject_nan)
    elif case_name == "unsupported_ir":
        def inject_unsup(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "l3_b255_entry_check":
                frame.loc[10, "ir_3"] = 25000

        monkeypatch.setattr(pilot._MockSession, "_light", inject_unsup)
    elif case_name == "high_clipping":
        def inject_high_clip(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "l3_b255_entry_check":
                frame.loc[20, "vis_3"] = 65535

        monkeypatch.setattr(pilot._MockSession, "_light", inject_high_clip)
    elif case_name == "low_floor_clipping":
        def inject_low_clip(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "l3_b255_entry_check":
                frame.loc[20, "vis_3"] = 0

        monkeypatch.setattr(pilot._MockSession, "_light", inject_low_clip)
    elif case_name == "pol1_echo_mismatch":
        def inject_pol_echo(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "l3_b255_entry_check":
                frame["pol_1"] = frame["pol_1"].astype(float)
                frame.loc[24, "pol_1"] = float(frame.loc[24, "pol_1"]) + 0.05

        monkeypatch.setattr(pilot._MockSession, "_light", inject_pol_echo)
    elif case_name == "discrete_echo_mismatch":
        def inject_disc_echo(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "l3_b255_entry_check":
                frame["diode_vis_3"] = frame["diode_vis_3"].astype(float)
                frame.loc[24, "diode_vis_3"] = float(frame.loc[24, "diode_vis_3"]) + 1e-6

        monkeypatch.setattr(pilot._MockSession, "_light", inject_disc_echo)
    elif case_name == "rgb_echo_mismatch":
        def inject_rgb_echo(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "l3_b255_entry_check":
                frame.loc[0, "green"] = 1

        monkeypatch.setattr(pilot._MockSession, "_light", inject_rgb_echo)
    elif case_name == "stall_before_diag_0":
        def stall_after_entry(self, instructions):
            df = orig_submit(self, instructions)
            if self.owner.current_label == "l3_b255_entry_check":
                self.owner.now = self.end - 50.0
            return df

        monkeypatch.setattr(pilot._MockSession, "_submit_instructions", stall_after_entry)
    elif case_name == "stall_before_diag_1":
        def stall_after_diag0(self, instructions):
            df = orig_submit(self, instructions)
            if self.owner.current_label == "diagnostics_0":
                self.owner.now = self.end - 28.0
            return df

        monkeypatch.setattr(pilot._MockSession, "_submit_instructions", stall_after_diag0)
    elif case_name == "combined_6s_req_and_10pct_slow_motor":
        # Slowing motor travel by 10% AND observing 6 s request overhead pushes total to 116.887 s > 115 s!
        virtual.motor_s_per_deg = read(RUN2)["L0"]["motion_s_per_deg"] * 1.10
        orig_start_block = pilot.Pilot._start_block

        def slow_motor_floor(self, block, chamber_id, config):
            orig_start_block(self, block, chamber_id, config)
            if getattr(self.guard, "c3_v4_rev", False) and block == "L3":
                self.t_motion_per_deg *= 1.10
                self.t_motion_per_deg_floor = self.t_motion_per_deg
                self.t_request = 6.0
                self.t_request_floor = 6.0

        monkeypatch.setattr(pilot.Pilot, "_start_block", slow_motor_floor)

    out_dir = tmp_path / f"c4_case_{case_name}"
    assert cli.main(_c3_v4_cli_args(out_dir, registry)) == 1
    res = read(out_dir)
    assert res["status"] == "partial"
    assert res["automatic_retries"] == 0
    assert res["l2_ready"] is False
    dispatched = [e["label"] for e in events(out_dir) if e["event"] == "dispatch"]
    if case_name in ("stall_before_entry", "combined_6s_req_and_10pct_slow_motor"):
        assert dispatched == []
        if case_name == "combined_6s_req_and_10pct_slow_motor":
            adm = res["L3"]["schedule_admissions"][0]
            assert adm["total_remaining_estimate_s"] + 34.787563 == pytest.approx(116.887, abs=5e-3)
            assert adm["fits_remaining_schedule"] is False
    elif case_name == "stall_before_diag_1":
        assert dispatched == ["l3_b255_entry_check", "diagnostics_0"]
        assert res["diagnostic_acquisition_status"] == "partial"
    else:
        # Every failed entry check or pre-diag_0 stall has strictly ONE submission!
        assert dispatched == ["l3_b255_entry_check"]
        assert res["diagnostic_acquisition_status"] == "not_started"
    assert _live_campaign_hashes() == before


@pytest.mark.parametrize(
    "pass_idx,action_label,expected_b_row,expected_sham_row",
    [
        (0, "B", 29, 13),
        (0, "A+", 30, 15),
        (0, "A-", 31, 14),
        (1, "B", 13, 61),
        (1, "A+", 14, 63),
        (1, "A-", 15, 62),
    ],
)
@pytest.mark.parametrize("injection_kind", ["ir_discrepancy", "exact_0_040"])
def test_turn13_r44_r46_c3_v4_all_6_b_to_sham_remedies_boundary_and_surviving_matrices(
    tmp_path, monkeypatch, pass_idx, action_label, expected_b_row, expected_sham_row, injection_kind
):
    before = _live_campaign_hashes()
    l2_cert = json.loads(L2_CERT_FILE.read_text(encoding="utf8"))["L2"]
    b255_phase = l2_cert["theta_0_ir_deg_by_level"]["B255"]
    b255_branches = l2_cert["f_cal_by_branch"]["B255"]
    registry, _ = _isolated_c3_v4_live_env(tmp_path, monkeypatch, balance=620, cv=0)
    orig_light = pilot._MockSession._light
    target_label = f"diagnostics_{pass_idx}"

    def inject_b_remedy(self, frame):
        orig_light(self, frame)
        if self.owner.current_label == target_label:
            if injection_kind == "ir_discrepancy":
                new_ir = 380 if (pass_idx == 0 and action_label == "A+") else int(frame.loc[expected_b_row, "ir_3"]) - 60
                frame.loc[expected_b_row, "ir_3"] = new_ir
            else:
                b_df = frame.iloc[expected_b_row:expected_b_row + 1]
                br = pilot._encoder_branch(b_df, b255_phase)
                knots = b255_branches[br]
                pred_380 = float(np.interp(380.0, knots["ir_3"], knots["nominal_vis_3"]))
                exact_sham_vis = pred_380 - pilot.EPSILON_L * 719.5
                frame["vis_3"] = frame["vis_3"].astype(float)
                frame.loc[expected_b_row, "ir_3"] = 380
                frame.loc[expected_sham_row, "ir_3"] = 350
                frame.loc[expected_sham_row, "vis_3"] = exact_sham_vis

    monkeypatch.setattr(pilot._MockSession, "_light", inject_b_remedy)
    out_dir = tmp_path / f"c4_brem_{pass_idx}_{action_label}_{injection_kind}"
    assert cli.main(_c3_v4_cli_args(out_dir, registry)) == 1
    res = read(out_dir)
    assert res["status"] == "partial"
    # Diagnostic acquisition completed, while calibration status failed consistency (distinct fields!).
    assert res["diagnostic_acquisition_status"] == "complete"
    assert res["calibration_status"] == "failed_b_to_sham_consistency"
    cons = res["L3"]["remedy_reference_consistency"]
    assert cons["consistent"] is False and cons["b_to_sham_passed"] is False and cons["nominal_passed"] is True
    # Both matrices survive consistency failure with full command, approach, branch & signed_error fields!
    assert len(cons["nominal_error_matrix"]) == 18 and len(cons["b_to_sham_error_matrix"]) == 6
    rec = next(c for c in cons["b_to_sham_error_matrix"] if c["pass"] == pass_idx and c["action_label"] == action_label)
    assert (rec["b_row"], rec["sham_row"]) == (expected_b_row, expected_sham_row)
    assert rec["commands_matched"] is True
    assert rec["approach"] == (1 if pass_idx == 0 else -1)
    assert rec["b_branch"] in ("pos", "neg") and math.isfinite(rec["signed_error"])
    assert rec["passed"] is False
    if injection_kind == "exact_0_040":
        assert rec["abs_error"] == pilot.EPSILON_L == 0.040
    assert _live_campaign_hashes() == before


def test_turn13_r44_r46_nominal_censored_permuted_incomplete_pairs_missing_primitive_margin_equality_and_unreconciled(
    tmp_path, monkeypatch
):
    before = _live_campaign_hashes()
    l2_cert = json.loads(L2_CERT_FILE.read_text(encoding="utf8"))["L2"]
    b255_phase = l2_cert["theta_0_ir_deg_by_level"]["B255"]
    b255_branches = l2_cert["f_cal_by_branch"]["B255"]
    orig_light = pilot._MockSession._light

    # 1. Nominal remedy exact 0.040 failure: matrices survive, diagnostic_acquisition_status == 'complete'.
    with pytest.MonkeyPatch.context() as mp:
        reg_nom, _ = _isolated_c3_v4_live_env(tmp_path / "nom_040", mp, balance=620, cv=0)

        def inject_nom_040(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "diagnostics_0":
                # Row 45 is A+ state B-action nominal remedy (not sham, so B-to-sham stays clean!).
                r_df = frame.iloc[45:46]
                br = pilot._encoder_branch(r_df, b255_phase)
                knots = b255_branches[br]
                pred_380 = float(np.interp(380.0, knots["ir_3"], knots["nominal_vis_3"]))
                frame["vis_3"] = frame["vis_3"].astype(float)
                frame.loc[45, "ir_3"] = 380
                frame.loc[45, "vis_3"] = pred_380 - pilot.EPSILON_L * 719.5

        mp.setattr(pilot._MockSession, "_light", inject_nom_040)
        out_nom = tmp_path / "nom_040" / "out"
        assert cli.main(_c3_v4_cli_args(out_nom, reg_nom)) == 1
        res_nom = read(out_nom)
        assert res_nom["status"] == "partial"
        assert res_nom["diagnostic_acquisition_status"] == "complete"
        assert res_nom["calibration_status"] == "failed_nominal_consistency"
        cons_nom = res_nom["L3"]["remedy_reference_consistency"]
        assert len(cons_nom["nominal_error_matrix"]) == 18 and len(cons_nom["b_to_sham_error_matrix"]) == 6
        assert cons_nom["nominal_passed"] is False and cons_nom["b_to_sham_passed"] is True

    # 2. Crossed-remedy censored floor failure: matrices survive.
    with pytest.MonkeyPatch.context() as mp:
        reg_cr, _ = _isolated_c3_v4_live_env(tmp_path / "crossed_fail", mp, balance=620, cv=0)

        def inject_crossed_fail(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "diagnostics_0":
                crossed = (frame.pol_2 == 0) & ((frame.pol_1 - (-1.9125)).abs() >= 85)
                frame.loc[crossed, "vis_3"] = 0
                frame.loc[crossed, "ir_3"] = 260

        mp.setattr(pilot._MockSession, "_light", inject_crossed_fail)
        out_cr = tmp_path / "crossed_fail" / "out"
        assert cli.main(_c3_v4_cli_args(out_cr, reg_cr)) == 1
        res_cr = read(out_cr)
        assert res_cr["status"] == "partial"
        assert res_cr["diagnostic_acquisition_status"] == "complete"
        assert res_cr["calibration_status"] == "failed_crossed_censoring"
        cons_cr = res_cr["L3"]["remedy_reference_consistency"]
        assert len(cons_cr["nominal_error_matrix"]) == 18 and len(cons_cr["b_to_sham_error_matrix"]) == 6

    # 3. Permuted trial & action order under C3-v4 (seed=7).
    with pytest.MonkeyPatch.context() as mp:
        reg_perm = tmp_path / "perm_c4" / pilot.GLOBAL_BUDGET_FILE
        _pre_c3_v4_registry(mp, reg_perm)

        def distinct_aplus_aminus(self, frame):
            orig_light(self, frame)
            if self.owner.current_label in ("diagnostics_0", "diagnostics_1"):
                aplus_rem = (frame.pol_2 == 0) & np.isclose(frame.pol_1, -39.2625, atol=0.05)
                nom_det = frame.diode_vis_3 == 1
                frame.loc[aplus_rem, "ir_3"] = 520
                frame.loc[aplus_rem & nom_det, "vis_3"] = 350

        mp.setattr(pilot._MockSession, "_light", distinct_aplus_aminus)
        res_perm = pilot.run_pilot(
            tmp_path / "perm_c4" / "out",
            mode="dry-run",
            calibration_revision=C3_V4_REVISION,
            parent_dir=C3_V3_SEALED,
            l1_certificate=L1_CERT_FILE,
            l2_certificate=L2_CERT_FILE,
            transfer_certificate=TRANSFER_CERT_FILE,
            global_budget_file=reg_perm,
            blocks=["L3"],
            max_credits=115,
            recipes=COLOR_RECIPES,
            probe_angle_deg=30.0,
            paired_k_values=(1, 10, 12),
            seed=7,
            adapter=pilot.MockChamberAdapter(seed=7, hardware_profile=C3_PROFILE, cv=0),
        )
        assert res_perm["status"] == "complete" and res_perm["L3"]["remedy_reference_consistent"] is True

    # 4. Incomplete B-to-sham pairs: matrices survive with missing_partner=True and status == 'partial', rc == 1.
    with pytest.MonkeyPatch.context() as mp:
        reg_inc, _ = _isolated_c3_v4_live_env(tmp_path / "incomplete_pairs", mp, balance=620, cv=0)
        orig_build_diag = pilot._build_l3_diagnostic_pass_plan

        def drop_sham_in_pass_1(r_obj, **kw):
            if kw.get("direction") == -1 and "sham" in kw["states"]:
                kw["states"][:] = ["A+" if s == "sham" else s for s in kw["states"]]
            return orig_build_diag(r_obj, **kw)

        mp.setattr(pilot, "_build_l3_diagnostic_pass_plan", drop_sham_in_pass_1)
        out_inc = tmp_path / "incomplete_pairs" / "out"
        assert cli.main(_c3_v4_cli_args(out_inc, reg_inc)) == 1
        res_inc = read(out_inc)
        assert res_inc["status"] == "partial"
        assert res_inc["diagnostic_acquisition_status"] == "complete"
        assert res_inc["calibration_status"] == "incomplete_remedy_pairs"
        cons_inc = res_inc["L3"]["remedy_reference_consistency"]
        assert len(cons_inc["nominal_error_matrix"]) == 18
        assert len(cons_inc["b_to_sham_error_matrix"]) == 6
        assert any(c.get("missing_partner") is True for c in cons_inc["b_to_sham_error_matrix"])

    # 5. Missing primitive (cheapest_primitive is None): diagnostic acquisition complete, CLI exits nonzero (rc == 1).
    with pytest.MonkeyPatch.context() as mp:
        reg_mp, _ = _isolated_c3_v4_live_env(tmp_path / "missing_prim", mp, balance=620, cv=0)

        def flatten_macro_probes(self, frame):
            orig_light(self, frame)
            if self.owner.current_label in ("diagnostics_0", "diagnostics_1"):
                # Flatten active macro probe rows (pol_2 != 0 except row 4 ordinary) so min_gap == 0 -> cheapest=None!
                for trial_i in range(4):
                    base_i = trial_i * 16
                    for rel_i in (7, 10, 11):
                        frame.loc[base_i + rel_i, "vis_3"] = 300

        mp.setattr(pilot._MockSession, "_light", flatten_macro_probes)
        out_mp = tmp_path / "missing_prim" / "out"
        assert cli.main(_c3_v4_cli_args(out_mp, reg_mp)) == 1
        res_mp = read(out_mp)
        assert res_mp["status"] == "complete"
        assert res_mp["diagnostic_acquisition_status"] == "complete"
        assert res_mp["calibration_status"] == "missing_qualified_primitive"
        assert res_mp["L3"]["cheapest_primitive"] is None
        assert res_mp["L3"]["l3_qualified"] is False

    # 6. Exact equality at full-precision robustness margin (remedy_loss_separation == remedy_error_envelope) -> rc == 1!
    with pytest.MonkeyPatch.context() as mp:
        reg_eq, _ = _isolated_c3_v4_live_env(tmp_path / "margin_eq", mp, balance=620, cv=0)
        l1_grid = json.loads(L1_CERT_FILE.read_text(encoding="utf8"))["L1"]
        t_p = float(l1_grid["T_p"])
        dark_13 = float(l1_grid["dark_offsets"]["1/3"])
        exact_env = float(2.0 * pilot.EPSILON_L * 719.5 / t_p)

        def inject_exact_margin_equality(self, frame):
            orig_light(self, frame)
            if self.owner.current_label == "diagnostics_1":
                # In pass 1 (states ['B', 'A+', 'A-', 'sham']), sham B-action is row 61 (correct loss ~ 0),
                # sham A+ action is row 63 and B-state A+ action is row 14.
                frame["ir_3"] = frame["ir_3"].astype(float)
                frame["vis_3"] = frame["vis_3"].astype(float)
                # Set correct B action flux == dark_13 + t_p (loss == 0.0) and wrong A+ action flux == dark_13 + t_p * (1 - exact_env) (loss == exact_env)!
                for row_i, target_flux in ((61, dark_13 + t_p), (13, dark_13 + t_p), (63, dark_13 + t_p * (1.0 - exact_env)), (14, dark_13 + t_p * (1.0 - exact_env))):
                    r_df = frame.iloc[row_i:row_i + 1]
                    br = pilot._encoder_branch(r_df, b255_phase)
                    knots = b255_branches[br]
                    inv_ir = float(np.interp(target_flux, knots["nominal_vis_3"], knots["ir_3"]))
                    frame.loc[row_i, "ir_3"] = inv_ir
                    if frame.loc[row_i, "diode_vis_3"] == 1:
                        frame.loc[row_i, "vis_3"] = target_flux

        mp.setattr(pilot._MockSession, "_light", inject_exact_margin_equality)
        out_eq = tmp_path / "margin_eq" / "out"
        assert cli.main(_c3_v4_cli_args(out_eq, reg_eq)) == 1
        res_eq = read(out_eq)
        assert res_eq["status"] == "complete"
        assert res_eq["diagnostic_acquisition_status"] == "complete"
        assert res_eq["calibration_status"] == "unresolved_remedy_ordering"
        assert res_eq["L3"]["remedy_reference_consistent"] is True
        assert res_eq["L3"]["remedy_loss_separation"] == pytest.approx(res_eq["L3"]["remedy_error_envelope"], abs=1e-12)
        assert res_eq["L3"]["remedy_ordering_robust"] is False
        assert res_eq["L3"]["remedy_ordering_status"] == "unresolved"

    # 7. Unreconciled wallet outcome exits nonzero (rc == 1) and marks status == 'interrupted'.
    with pytest.MonkeyPatch.context() as mp:
        reg_uw, virt_uw = _isolated_c3_v4_live_env(tmp_path / "unreconciled", mp, balance=620, cv=0)
        orig_wallet = virt_uw.wallet
        calls = {"n": 0}

        def corrupt_final_wallet():
            calls["n"] += 1
            val = orig_wallet()
            return val - 5 if calls["n"] >= 4 else val

        virt_uw.wallet = corrupt_final_wallet
        out_uw = tmp_path / "unreconciled" / "out"
        assert cli.main(_c3_v4_cli_args(out_uw, reg_uw)) == 1
        res_uw = read(out_uw)
        assert res_uw["wallet_reconciled"] is False
        assert res_uw["status"] == "interrupted"

    assert _live_campaign_hashes() == before


# Turn 15 C3-v5 nominal L4A timing and carryover (R47–R54)

@pytest.mark.parametrize("log_delay", [1., 20.])
def test_l4a_p1_1_recheck_boot_after_opening_log(l4a_campaign, monkeypatch, log_delay):
    case = l4a_campaign
    case.adapter.pre_opening_s = pilot.C3_V5_PRE_OPENING_S
    case.adapter.startup_s = pilot.C3_V5_BOOT_S
    original = pilot.Custody.log

    def delayed(self, kind, **fields):
        original(self, kind, **fields)
        if kind == "opening":
            case.adapter.now += log_delay

    monkeypatch.setattr(pilot.Custody, "log", delayed)
    rc = cli.main(TURN15_CLI)
    result = read(case.out)
    attempt, = result["blocks"]["L4A"]["attempts"]
    opening = result["L4A"]["admission"][2]
    assert opening["stage"] == "opening"
    assert opening["opening_s"] == pilot.C3_V5_BOOT_S
    assert opening["required_s"] == pytest.approx(113.39156235124354)
    assert opening["remaining_s"] == pytest.approx(130 - pilot.C3_V5_PRE_OPENING_S - log_delay)
    assert result["reserved_credits"] == 130 and result["global_gross_reserved"] == 1000
    if log_delay == 20.:
        assert rc == 1 and not opening["admitted"] and attempt["opening_refused"]
        assert case.adapter.counter == 0 and case.adapter.balance == 538
        assert result["session_boot_s"] is None and result["wallet_delta"] == 0
        assert not any(e["event"] in ("session", "dispatch") for e in events(case.out))
        assert read(case.out, pilot.BUDGET_FILE)["by_block"] == {"L4A": 130}
        assert cli.main(TURN15_CLI) == 1 and case.adapter.counter == 0
    else:
        assert opening["admitted"] and case.adapter.counter == 1
        assert attempt["pre_opening_s"] == pytest.approx(pilot.C3_V5_PRE_OPENING_S + log_delay)
        assert attempt["session_boot_s"] == result["session_boot_s"] == pytest.approx(pilot.C3_V5_BOOT_S)
        assert result["acquisition_status"] == "complete"


@pytest.mark.parametrize("index", range(4))
def test_l4a_p1_2_final_clock_covers_whole_suffix(l4a_campaign, monkeypatch, index):
    case = l4a_campaign
    case.adapter.pre_opening_s = pilot.C3_V5_PRE_OPENING_S
    case.adapter.startup_s = pilot.C3_V5_BOOT_S
    original = pilot.Pilot._admit_l4a
    submit = pilot._MockSession._submit_instructions
    submitted = []
    runners = []

    def delay_after_pricing(self, stage):
        priced = original(self, stage)
        if stage == "after_logging" and self.l4a_next == index:
            runners.append(self)
            latest = self.results["L4A"]["admission"][-1]
            case.adapter.now += 20. if index == 0 else latest["margin_s"] + .001
        return priced

    def track_submission(self, instructions):
        submitted.append(self.owner.current_label)
        return submit(self, instructions)

    monkeypatch.setattr(pilot.Pilot, "_admit_l4a", delay_after_pricing)
    monkeypatch.setattr(pilot._MockSession, "_submit_instructions", track_submission)
    assert cli.main(TURN15_CLI) == 1
    result = read(case.out)
    runner, = runners
    refusal = result["L4A"]["admission"][-1]
    assert not refusal["admitted"] and refusal["stage"] == "after_logging"
    assert refusal["next_request"] == runner.l4a_next == len(submitted) == index
    assert refusal["required_s"] == pytest.approx(sum(refusal["estimates_s"].values()) + 6.)
    assert refusal["remaining_s"] < refusal["required_s"] and refusal["reason"]
    if index == 0:
        assert refusal["remaining_s"] == pytest.approx(81.21243740298087)
        assert refusal["required_s"] == pytest.approx(87.31319016222513)
    else:
        assert refusal["margin_s"] == pytest.approx(-.001)
    assert result["L4A"]["washout_s"] is None and result["reserved_credits"] == 130


@pytest.fixture
def turn15_parent():
    """Read the sealed parent once per case and mutate only the in-memory copy."""
    if not C3_V4_SEALED.is_dir():
        pytest.skip("Local sealed C3-v4 custody is unavailable")
    return read(C3_V4_SEALED, pilot.BUDGET_FILE), read(C3_V4_SEALED)


def test_turn15_r47_parent_source_digests_and_probe_spans(turn15_parent):
    state, cal = turn15_parent
    assert pilot.C3_V4_COMMIT == "d901868eddb16de6e28685817774c50b91ef6b12"
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in C3_V4_SEALED.iterdir()} == pilot.C3_V4_FILE_SHA256
    pilot._verify_c3_v4_acquisition(C3_V4_SEALED, state, cal)
    assert pilot._verified_l3_probe_medians(cal["L3"]) == {
        "one_sided": 0.8439178155022091, "two_sided": 1.563023772501765,
    }


@pytest.mark.parametrize("path,value", [
    (("status",), "partial"),
    (("wallet_reconciled",), False),
    (("software", "runner_sha256"), "0" * 64),
    (("blocks", "L3", "attempts", 0, "session_id"), "substituted"),
    (("blocks", "L3", "attempts", 0, "submissions", 1, "rows"), 63),
    (("provenance_inherited", "clock_valid"), False),
    (("L2", "qualified_reference"), "ir_3_branch_aware"),
    (("L3", "b255_entry_passed"), False),
    (("L3", "b255_entry_check", "gate_checks", "all_rows_ir_supported"), False),
    (("L3", "trials", 0, "state"), "B"),
    (("L3", "trials", 0, "macro_seconds", "one_sided"), 0.9),
    (("L3", "diagnostic_seconds", "two_sided"), 1.563),
    (("L3", "diagnostic_seconds", "one_sided"), math.nan),
    (("L3", "trials", 1, "macro_seconds", "two_sided"), 0.0),
    (("L3", "crossed_remedy_censoring", "max_censored_error_bound"), 0.040),
    (("L3", "remedy_ordering_robust"), False),
    (("L3", "remedy_error_envelope"), 0.3548364744260557),
    (("L3", "trials", 0, "remedy_losses", "B"), 1.0),
])
def test_turn15_r47_rejects_contradictory_parent_evidence(turn15_parent, path, value):
    state, cal = turn15_parent
    record = cal
    for key in path[:-1]:
        record = record[key]
    record[path[-1]] = value
    with pytest.raises(ValueError, match="C3-v4"):
        pilot._verify_c3_v4_acquisition(C3_V4_SEALED, state, cal)


@pytest.mark.parametrize("kind,n", [("nominal", 18), ("b_to_sham", 6)])
def test_turn15_r47_requires_complete_unique_remedy_keys(turn15_parent, kind, n):
    state, cal = turn15_parent
    matrix = cal["L3"]["remedy_reference_consistency"][kind + "_error_matrix"]
    assert len(matrix) == n
    matrix[-1] = matrix[0]
    with pytest.raises(ValueError, match="keyed remedy matrix"):
        pilot._verify_c3_v4_acquisition(C3_V4_SEALED, state, cal)
    matrix.pop()
    with pytest.raises(ValueError, match="keyed remedy matrix"):
        pilot._verify_c3_v4_acquisition(C3_V4_SEALED, state, cal)


@pytest.fixture
def turn15_commands():
    raw = Path(__file__).with_name("test_track_b_l4a_fixture.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "274f42fe942e746608ec82831b30273aacbbdbaf02b48eda98a502c3913bb763"
    return json.loads(raw)


def test_turn15_r49_exact_streams_and_offline_sdk_serialization(turn15_commands):
    contract = dict(version=pilot.C3_V5_CONTRACT_VERSION, probe_angle_deg=30., quantized_probe_angle_deg=30.0375)
    workload = pilot._workload_for_contract(contract)
    assert [[angle, COLOR_RECIPES[level]] for angle, level in workload] == (
        turn15_commands["workload_theta_deg_and_recipe"])
    with pytest.raises(pilot.CalibrationStop):
        pilot._build_l4a_plans(dict(contract, quantized_probe_angle_deg=35.))
    plans = pilot._build_l4a_plans(contract)
    assert plans == pilot._build_l4a_plans(contract) and len(plans) == 4
    assert sum(len(ops) for _, ops in plans) == 486

    # Use the SDK's actual interactive batch and request builder up to a stub transport.
    chamber = object.__new__(lab.Chamber)
    chamber._session_id = "offline"
    chamber._API = Mock()
    chamber._API.make_request.return_value = SimpleNamespace(headers={}, text="")
    positions = dict(pol_1=0., pol_2=0.)
    rgb = {}
    counts = dict.fromkeys(COLOR_RECIPES, 0)
    payload_sizes = []
    for i, ((label, ops), spec) in enumerate(zip(plans, turn15_commands["plans"], strict=True)):
        assert label == spec["label"] and len(ops) == spec["number_of_operations"]
        serialized = json.dumps(ops, separators=(",", ":"), allow_nan=False).encode()
        assert json.loads(serialized) == spec["operations"]
        assert hashlib.sha256(serialized).hexdigest() == spec["operations_sha256"]
        assert positions == spec["initial_motor_positions"]
        batch = chamber.new_batch()
        wire, waits = [], []
        frames = sets = moves = travel = 0
        for op, *args in ops:
            if op == "set":
                name, value = args
                batch.set(name, value)
                wire.append(f"SET,{name},{float(value)}")
                sets += 1
                if name in positions:
                    moves += 1
                    travel += abs(value - positions[name])
                    positions[name] = value
                if name in pilot.RGB:
                    rgb[name] = value
                    assert rgb.get("red", 0) == 0
            elif op == "wait":
                batch.wait(args[0])
                wire.append(f"WAIT,{args[0]}")
                waits.append([frames, args[0]])
            else:
                batch.measure(args[0], delay=0)
                wire.append(f"MSR,{args[0]},0")
                frames += args[0]
                color = tuple(rgb[name] for name in pilot.RGB)
                counts[{(0, 255, 0): "G255", (0, 0, 255): "B255", (0, 255, 255): "C255"}[color]] += args[0]
        assert (frames, sets, moves) == (spec["frames"], spec["set_count"], spec["polarizer_set_count"])
        assert waits == spec["waits_before_row_ms"]
        assert travel == pytest.approx(spec["travel_deg"], abs=1e-10)
        assert positions == spec["final_motor_positions"]
        assert isinstance(batch, Batch) and batch.instructions == wire
        batch.submit()
        chamber._API.make_request.assert_called_with("POST", "sessions/offline/instructions", {"instructions": wire})
        payload_sizes.append(len(json.dumps(chamber._API.make_request.call_args.args[2]).encode()))
        for modified in ([ops[1], ops[0], *ops[2:]], ops[1:], [ops[0], *ops],
                         [*ops[:-1], ops[-2]], [*ops, ("wait", 1)]):
            with pytest.raises(pilot.CalibrationStop):
                pilot._validate_l4a_plan(i, label, modified)
        with pytest.raises(pilot.CalibrationStop):
            pilot._validate_l4a_plan(i + 1, label, ops)
    assert payload_sizes == [2012, 2013, 2012, 2642]
    assert counts == turn15_commands["frames_per_recipe"] == {"G255": 14, "B255": 69, "C255": 14}
    assert sum(ms for _, ms in waits) == 5500
    assert sum(cmd.startswith("MSR,") for cmd in wire) == 21


def test_turn15_r50_routine_rate_needs_exactly_three_valid_traces():
    timing = dict(s_0=None, gamma_star=None)
    result = {"L4A": timing}
    for i, span in enumerate([16., 8., 24.]):
        values = np.arange(17)
        stamps = values * (span / 16) + i * 100
        frame = pd.DataFrame(dict(timestamp=stamps, vis_3=values))
        assert timing["s_0"] is timing["gamma_star"] is None
        overflow = frame.assign(timestamp=np.arange(-8., 9.) * 2e307)
        tiny = frame.assign(timestamp=values * 1e-310)
        for broken in (frame.iloc[:-1], frame.assign(timestamp=1.), frame.assign(vis_3=np.nan), overflow, tiny):
            with pytest.raises(pilot.CalibrationStop):
                pilot._record_l4a_batch(result, f"routine_{i}", broken)
        pilot._record_l4a_batch(result, f"routine_{i}", frame)
        with pytest.raises(pilot.CalibrationStop):
            pilot._record_l4a_batch(result, f"routine_{i}", frame)
        trace = timing["routine"][i]
        assert trace["timestamps"] == stamps.tolist()
        assert trace["differences_s"] == [span / 16] * 16
        assert trace["services"] == list(range(1, 17))
        assert trace["duration_s"] == span
    assert timing["s_0"] == timing["gamma_star"] == 1.


@pytest.mark.parametrize("index", range(5))
def test_turn15_r51_local_baselines_and_first_return_only(turn15_commands, index):
    spec = turn15_commands["carryover_windows"][index]
    a, b = spec["start_inclusive"], spec["end_exclusive"]
    first = spec["first_return_row"]
    frame = pd.DataFrame(dict(timestamp=np.arange(46.), vis_3=np.full(46, 100.)))
    # The first conditioning read and the challenge never enter the anchor.
    frame.loc[[a, *spec["history_rows"]], "vis_3"] = 900.
    score = pilot._score_l4a_carryover(frame, 470.5)
    assert score["screen_passed"] and score["max_abs_bias"] == 0.
    for row in spec["baseline_rows"] + [first]:
        bad = frame.copy()
        bad.loc[row, "vis_3"] += 15 if row != first else 5
        scores = pilot._score_l4a_carryover(bad, 470.5)
        assert not scores["screen_passed"] and scores["worst_history"] == spec["history"]
        assert sum(h["passed"] for h in scores["histories"]) == 4
        history = scores["histories"][index]
        assert history["history"] == spec["history"] and history["slice"] == [a, b]
        for key in ("baseline_rows", "history_rows", "first_return_row", "descriptive_extra_rows"):
            assert history[key] == spec[key]
        assert history["anchor"] == (105 if row != first else 100)
        assert history["returns"] == [bad.loc[first, "vis_3"], 100, 100]
        assert history["first_minus_tail"] == (5 if row == first else 0)
        assert history["signed_raw_difference"] == (-5 if row != first else 5)
        assert history["bias"] == history["signed_raw_difference"] / 470.5
        assert history["challenge_to_return_s"] == 1.
    for boundary in (95.295, 104.705):
        frame.loc[first, "vis_3"] = boundary
        scores = pilot._score_l4a_carryover(frame, 470.5)
        assert not scores["screen_passed"] and scores["max_abs_bias"] == .010
        frame.loc[first, "vis_3"] = math.nextafter(boundary, 100.)
        assert pilot._score_l4a_carryover(frame, 470.5)["screen_passed"]
    for row in [*spec["baseline_rows"], first, *spec["descriptive_extra_rows"]]:
        invalid = frame.copy()
        invalid.loc[row, "vis_3"] = np.nan
        with pytest.raises(pilot.CalibrationStop):
            pilot._score_l4a_carryover(invalid, 470.5)


def test_turn15_r51_rejects_missing_duplicate_and_wrong_denominator(monkeypatch):
    rows = pd.DataFrame(dict(timestamp=np.arange(46.), vis_3=np.full(46, 470.)))
    for wrong in (464., 469.2, 719.5, np.nan):
        with pytest.raises(pilot.CalibrationStop):
            pilot._score_l4a_carryover(rows, wrong)
    windows = pilot._L4A_WINDOWS
    for altered in (windows[:-1], (*windows[:-1], windows[0]), (*windows, windows[0])):
        monkeypatch.setattr(pilot, "_L4A_WINDOWS", altered)
        with pytest.raises(pilot.CalibrationStop, match="histories"):
            pilot._score_l4a_carryover(rows, 470.5)


def test_turn15_r52_readbacks_waits_floors_and_adc_domain(turn15_commands):
    adapter = pilot.MockChamberAdapter(hardware_profile=C3_PROFILE, cv=0.)
    floors = dict(ir_1=11., vis_1=0., ir_2=2., vis_2=2., ir_3=5., vis_3=0.)
    state = SimpleNamespace(results={"L2": {"dark_floor": floors}, "L4A": {}})
    with adapter.session("offline", "standard", 130) as chamber:
        for spec in turn15_commands["plans"]:
            label, ops = spec["label"], spec["operations"]
            adapter.current_label = label
            batch = chamber.new_batch()
            for op, *args in ops:
                getattr(batch, op)(*args)
            frame = batch.submit().astype(float)
            assert frame.columns.is_unique
            pilot._check_l4a_readback(state, label, ops, frame)
    checks = state.results["L4A"]["batch_checks"]
    assert all(c["command"]["passed"] and c["readback"]["passed"] for c in checks)
    assert all(c["private_encoder"]["evaluator_only"] for c in checks)

    def verify(data):
        state.results["L4A"]["batch_checks"] = checks[:3]
        pilot._check_l4a_readback(state, label, ops, data)

    for bad in (frame.iloc[:-1], pd.concat([frame, frame.iloc[-1:]]),
                pd.concat([frame, frame[["vis_3"]]], axis=1), frame.drop(columns="t_ir_3"),
                frame.drop(columns="diode_vis_1"),
                frame.iloc[[1, 0, *range(2, 46)]], frame.iloc[[0, 0, *range(2, 46)]]):
        with pytest.raises(pilot.CalibrationStop):
            verify(bad)
    for row, ms in spec["waits_before_row_ms"]:
        bad = frame.copy()
        bad.loc[row, "timestamp"] = bad.loc[row-1, "timestamp"] + ms / 1000 - .001
        with pytest.raises(pilot.CalibrationStop, match="wait"):
            verify(bad)
    for channel, floor in floors.items():
        for invalid in (-1., floor, 62258.25, 65535., 65536., np.nan, np.inf):
            bad = frame.copy()
            bad.loc[23, channel] = invalid
            with pytest.raises(pilot.CalibrationStop):
                verify(bad)
    for column in (*pilot.RGB, *pilot.LIGHT_BASE, *pilot._L4A_UPSTREAM, "diode_vis_3", "t_vis_3", "intervention",
                   "angle_1_digital", "angle_2_digital", "counter", "timestamp"):
        bad = frame.copy()
        if column.startswith("angle_") or column == "timestamp":
            bad.loc[4, column] = np.nan
        else:
            bad.loc[4, column] += 1e-6
        with pytest.raises(pilot.CalibrationStop):
            verify(bad)
    for axis, row in (("pol_1", 23), ("pol_2", 12)):
        valid = frame.copy()
        valid.loc[row, axis] += 9.5e-5
        verify(valid)
        valid.loc[row, axis] += 1.e-5
        with pytest.raises(pilot.CalibrationStop, match="polarizer"):
            verify(valid)


def test_turn15_p1_3_sdk_duplicate_header(l4a_campaign, monkeypatch):
    from causalchamber.lab.chamber import _parse_multipart_response

    submit = pilot._MockSession._submit_instructions

    def duplicate(self, instructions):
        frame = submit(self, instructions)
        if self.owner.current_label != "carryover_1s_packed":
            return frame
        frame["vis_3"] = 470
        frame.insert(len(frame.columns), "vis_3", 470, allow_duplicates=True)
        frame.iloc[5, -1] = 65535
        body = "--l4a\r\nContent-Type: text/csv\r\n\r\n" + frame.to_csv(index=False) + "\r\n--l4a--\r\n"
        parsed, images = _parse_multipart_response(body, "multipart/mixed; boundary=l4a")
        assert not images and parsed.columns.is_unique
        assert parsed.loc[5, ["vis_3", "vis_3.1"]].tolist() == [470, 65535]
        return parsed

    monkeypatch.setattr(pilot._MockSession, "_submit_instructions", duplicate)
    assert cli.main(TURN15_CLI) == 1
    result = read(l4a_campaign.out)
    assert "Duplicate or unexpected" in result["blocks"]["L4A"]["attempts"][0]["reason"]
    assert result["L4A"]["washout_s"] is None and not result["L4A"]["batch_checks"][-1]["readback"]["passed"]
    assert "calibration" not in read(l4a_campaign.out, pilot.BUDGET_FILE)
    assert pd.read_csv(l4a_campaign.out / "0004_L4A.csv").loc[5, "vis_3.1"] == 65535


def test_turn15_p1_3_raw_header_and_schema(turn15_commands, tmp_path):
    spec = turn15_commands["plans"][0]
    state = SimpleNamespace(results={"L4A": {}})
    frame = pd.DataFrame(columns=sorted(pilot._L4A_MEASURED_COLUMNS))
    raw = tmp_path / "duplicate.csv"
    frame.rename(columns={"ir_3": "vis_3"}).to_csv(raw, index=False)
    with pytest.raises(pilot.CalibrationStop, match="CSV header"):
        pilot._check_l4a_readback(state, spec["label"], spec["operations"], frame, raw_csv=raw)
    for alias in ("vis_3.2", "unexpected"):
        state.results["L4A"] = {}
        with pytest.raises(pilot.CalibrationStop, match="unexpected"):
            pilot._check_l4a_readback(state, spec["label"], spec["operations"], frame.assign(**{alias: 1}))
    if C3_V4_SEALED.is_dir():
        assert set(pd.read_csv(C3_V4_SEALED / "0001_L3.csv", nrows=0)) == pilot._L4A_STANDARD_COLUMNS


@pytest.mark.parametrize("charge_id,credit_id,valid", [
    ("same", "same", False), ("prior", "credit", False), ("charge", "prior", False), ("charge", "credit", True),
])
def test_turn15_p2_1_transaction_id_freshness(l4a_campaign, monkeypatch, charge_id, credit_id, valid):
    adapter = l4a_campaign.adapter

    def transactions():
        prior = [dict(session_id="previous", amount=-1, kind="charge", transaction_id="prior")]
        if not adapter.history:
            return prior
        return prior + [dict(row, transaction_id=tid)
                        for row, tid in zip(adapter.history, (charge_id, credit_id), strict=True)]

    monkeypatch.setattr(adapter, "transactions", transactions)
    assert cli.main(TURN15_CLI) == int(not valid)
    result = read(l4a_campaign.out)
    assert result["acquisition_status"] == "complete"
    assert result["wallet_reconciled"] is result["L4A"]["billing"]["matched"] is valid
    assert ("calibration" in read(l4a_campaign.out, pilot.BUDGET_FILE)) is valid


def test_turn15_r53_crossover_boundaries_and_unclamped_grid():
    curve = pilot._l4a_curve(.25, 1., 1.)
    assert curve["K_star"] == 4 and curve["first_strictly_positive_integer"] == 5
    assert curve["grid"][3] == dict(K=4, tag="forced_design_candidate", Lambda=1.,
                                    predicted_A_16=0., status="neutral")
    assert [point["K"] for point in curve["grid"]] == list(range(1, 13))
    assert [point["K"] for point in curve["grid"] if point["tag"] == "forced_design_candidate"] == [1, 4, 12]
    assert curve["grid"][9]["tag"] == "operating_horizon"
    assert sum(point["tag"] == "analytic_grid" for point in curve["grid"]) == 8
    for tau in (.125, 4.):
        outside = pilot._l4a_curve(.25, tau, 1.)
        assert outside["crossing_out_of_range"] and outside["K_star"] == tau * 4
    for benefit in (0., -.25):
        none = pilot._l4a_curve(benefit, 1., 1.)
        assert none["K_star"] is None and none["first_strictly_positive_integer"] is None
        assert all(point["status"] == "negative" for point in none["grid"])
    for args in ((.25, 0., 1.), (.25, 1., -1.), (math.nan, 1., 1.), (.25, math.inf, 1.)):
        with pytest.raises(ValueError):
            pilot._l4a_curve(*args)


def test_turn15_r53_offline_preview_full_precision_and_interrupted_fourth(tmp_path):
    """Use synthetic keyed remedies and three unequal spans, independent of historical files."""
    trials = []
    for j in (0, 1):
        for state in ("B", "sham", "A-", "A+"):
            trials.append({
                "pass": j, "state": state, "wrong_minus_correct": .99,
                "macro_seconds": dict(one_sided=.875 + j / 4, two_sided=1.875 + j / 4),
                "remedy_losses": {"A+": .125, "A-": .125,
                                  "B": (.375 if state == "A+" else .625) + j / 4},
            })
    fixture = read(Path(__file__).parent, "test_track_b_l4a_fixture.json")
    out = dict(input_digests={"L1": "1" * 64, "L3": "2" * 64}, routine=[], histories=[],
               s_0=.5, gamma_star=2., washout_s=None)
    result = dict(
        L4A=out, wallet_reconciled=True,
        L1=dict(imposed_deg=50.737500000000004, command_bound_deg=37.349999999999994,
                k=1.4392198856970999e-21, levels=["G255", "B255", "C255"]),
        L2=dict(dark_floor=dict.fromkeys(pilot.OPTICAL_CHANNELS, 1.)),
        L3=dict(trials=trials[::-1], diagnostic_seconds=dict(one_sided=1., two_sided=2.),
                quantized_probe_angle_deg=30.0375),
        operating_contract=dict(version=pilot.C3_V5_CONTRACT_VERSION, quantized_probe_angle_deg=30.0375),
        provenance_inherited=dict(motion_s_per_deg=fixture["timing"]["motion_s_per_degree"]))
    for index, plan in enumerate(fixture["plans"][:3]):
        dt = (index + 1) / 4
        rows, settings = [], {}
        for op, *args in plan["operations"]:
            if op == "set":
                settings[args[0]] = args[1]
            else:
                assert op == "measure" and args == [1]
                row = dict(settings, **dict.fromkeys(pilot.OPTICAL_CHANNELS, 500))
                row.update(timestamp=index * 20 + len(rows) * dt, vis_1=1000 + index,
                           angle_1_digital=row["pol_1"] + .125, angle_2_digital=row["pol_2"])
                if not rows and index == 0:
                    row["ir_1"] = 0  # Exercise exclusion directly, bypassing acquisition guards.
                rows.append(row)
        frame = pd.DataFrame(rows)
        name = f"{index+1:04d}_L4A.csv"
        frame.to_csv(tmp_path / name, index=False)
        out["input_digests"][name] = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        out["routine"].append(dict(label=plan["label"], duration_s=dt * 16,
                                   timestamps=frame.timestamp.tolist(), services=[500.] * 16))
    pilot._finalize_l4a_preview(result, tmp_path)
    preview = out["lambda_preview"]
    assert preview["input_digests"] == out["input_digests"]
    assert preview["washout_unresolved"] and preview["exploratory_only"] and preview["evaluator_only"]
    assert not preview["qualified_for_p1"] and not preview["paired_feedback_pricing_available"]
    assert preview["routine_seconds"] == [4., 8., 12.] and preview["s_0_i"] == [.25, .5, .75]
    assert preview["delta_ell_phys"] == pytest.approx(.2729307021, abs=1e-10)
    assert preview["delta_ell_observed_by_pass"] == [.1875, .3125]
    assert preview["delta_ell_observed"] == .25
    assert list(preview["curves"]) == ["one_sided", "two_sided"]
    for primitive, tau in result["L3"]["diagnostic_seconds"].items():
        for benchmark in ("delta_ell_phys", "delta_ell_observed"):
            curve = preview["curves"][primitive][benchmark]
            assert len(curve["per_trace"]) == 3
            for estimate in [curve, *curve["per_trace"]]:
                price = tau / estimate["s_0"]
                assert estimate["probe_price"] == price
                for point in estimate["grid"]:
                    saved = point["K"] * preview[benchmark]
                    assert point["Lambda"] == saved / price
                    assert point["predicted_A_16"] == (saved - price) / 16
    assert preview["curves"]["one_sided"]["delta_ell_observed"]["grid"][7]["sign_disagreement"]
    check = preview["service_time_consistency"]
    assert check["mean_travel_deg"] == pytest.approx(56.3203125)
    assert check["motion_time_s"] == pytest.approx(.5549781223, abs=1e-10)
    assert check["model_mismatch"] and check["s_base"] < 0 and out["s_0"] == .5
    monitor = preview["upstream_spectral_monitoring"]
    assert monitor["chronological_rows"][0]["ratio_exclusion_reason"] == "nonpositive_ir_1"
    assert monitor["chronological_rows"][0]["approach_direction"]["pol_1"] == 1
    assert monitor["chronological_rows"][17]["approach_direction"]["pol_1"] == -1
    assert monitor["by_recipe"]["G255"]["vis_1_over_ir_1"]["count"] == 13
    assert sum(group["rows"] for group in monitor["by_recipe_and_approach"]) == 51
    assert len(monitor["matched_deliveries"]) == 16
    assert monitor["matched_deliveries"][0]["vis_1"]["last_minus_first"] == 2
    json.dumps(preview, allow_nan=False)
    out["input_digests"][name] = "0" * 64
    pilot._finalize_l4a_preview(result, tmp_path)
    assert out["lambda_preview"] is None and "invalid_preview_inputs" in out["lambda_preview_unavailable_reason"]
    out["routine"].pop()
    pilot._finalize_l4a_preview(result, tmp_path)
    assert out["lambda_preview"] is None and out["lambda_preview_unavailable_reason"]


@pytest.mark.parametrize("fault", [
    "closed_reserved", "closed_status", "closed_session", "closed_submissions", "wire_red",
    "receipt_session", "receipt_digest", "duplicate", "missing", "reordered", "transaction_count", "finished", "plan",
])
def test_turn15_p1_4_child_event_integrity(l4a_campaign, monkeypatch, fault):
    case = l4a_campaign
    log = pilot.Custody.log
    delayed = []

    def corrupt(self, kind, **fields):
        if kind == "plan" and fault == "plan":
            fields["paired_k_execution_authorized"] = True
        if kind == "closed":
            if fault == "closed_reserved":
                fields["reserved"] = 131
            elif fault == "closed_status":
                fields["status"] = "interrupted"
            elif fault == "closed_session":
                fields["session_id"] = "another-session"
            elif fault == "closed_submissions":
                fields["submissions"] = fields["submissions"][:-1]
            elif fault == "duplicate":
                log(self, kind, **fields)
            elif fault == "missing":
                return
        if kind == "dispatch" and fields["label"] == "routine_0":
            if fault == "wire_red":
                fields["instructions"] = ["SET,red,255.0"]
            if fault == "reordered":
                delayed.append(fields)
                return
        if kind == "received" and fields["label"] == "routine_0":
            if fault == "receipt_session":
                fields["session_id"] = "another-session"
            if fault == "receipt_digest":
                fields["sha256"] = "0" * 64
        if kind == "reconciled" and fault == "transaction_count":
            fields["recent_transactions"] += 1
        if kind == "finished" and fault == "finished":
            fields["status"] = "contradictory"
        log(self, kind, **fields)
        if kind == "received" and delayed:
            log(self, "dispatch", **delayed.pop())

    monkeypatch.setattr(pilot.Custody, "log", corrupt)
    assert cli.main(TURN15_CLI) == 1
    result = read(case.out)
    assert result["acquisition_status"] == "complete"
    if fault == "finished":
        assert result["status"] == "partial" and result["l4a_status"] == "archive_failed"
    else:
        assert result["status"] == "interrupted" and result["interruption"] == "HistoryVerificationFailed"
    assert result["L4A"]["history_verified"] is result["L4A"]["engineering_data_eligible"] is False
    assert result["L4A"]["washout_s"] is None and "calibration" not in read(case.out, pilot.BUDGET_FILE)


@pytest.mark.parametrize("fourth", ["incomplete", "interrupted"])
@pytest.mark.parametrize("fault", [None, "receipt", "wallet", "both"])
def test_turn15_p1_4_retained_routine_custody(l4a_campaign, monkeypatch, fourth, fault):
    case = l4a_campaign
    submit = pilot._MockSession._submit_instructions
    log = pilot.Custody.log

    def lose_screen(self, instructions):
        if self.owner.current_label == "carryover_1s_packed":
            raise TimeoutError
        return submit(self, instructions)

    def corrupt(self, kind, **fields):
        if fault in ("receipt", "both") and kind == "received" and fields["label"] == "routine_1":
            fields["sha256"] = "0" * 64
        if fault in ("wallet", "both") and kind == "wallet":
            fields["delta"] += 1
        log(self, kind, **fields)

    if fourth == "incomplete":
        case.adapter.incomplete_reply_on = "carryover_1s_packed"
    else:
        monkeypatch.setattr(pilot._MockSession, "_submit_instructions", lose_screen)
    monkeypatch.setattr(pilot.Custody, "log", corrupt)
    assert cli.main(TURN15_CLI) == 1
    result = read(case.out)
    out = result["L4A"]
    assert result["acquisition_status"] == "partial" and result["wallet_reconciled"] is True
    assert out["validated_requests"] == 3 and out["s_0"] > 0 and out["washout_s"] is None
    assert out["history_verified"] is out["engineering_data_eligible"] is (fault is None)
    assert "calibration" not in read(case.out, pilot.BUDGET_FILE)


def test_turn15_p1_4_interrupted_screen_and_reconciliation(l4a_campaign, monkeypatch):
    case = l4a_campaign
    submit = pilot._MockSession._submit_instructions

    def lose_screen(self, instructions):
        if self.owner.current_label == "carryover_1s_packed":
            raise TimeoutError
        return submit(self, instructions)

    def interrupt_reconciliation():
        if case.adapter.history:
            raise KeyboardInterrupt
        return []

    monkeypatch.setattr(pilot._MockSession, "_submit_instructions", lose_screen)
    monkeypatch.setattr(case.adapter, "transactions", interrupt_reconciliation)
    assert cli.main(TURN15_CLI) == 1
    result = read(case.out)
    out = result["L4A"]
    assert out["acquisition_interruption"] == "TimeoutError" and result["interruption"] == "KeyboardInterrupt"
    assert out["history_verified"] and not out["engineering_data_eligible"] and not result["wallet_reconciled"]
    assert [e["event"] for e in events(case.out)[-3:]] == ["interrupted", "wallet_unavailable", "finished"]
    assert "calibration" not in read(case.out, pilot.BUDGET_FILE)


TURN15_CLI = """
--mode live
--calibration-revision C3-v5
--light-chamber-id lt-aeon-dlpv
--parent-dir workflow/02_p0_pilot/live_lt_aeon_dlpv_c3_v4
--l1-certificate workflow/02_p0_pilot/certificates/c3_v1_l1_cert_v1.json
--l2-certificate workflow/02_p0_pilot/certificates/c3_v2_l2_cert_v1.json
--transfer-certificate workflow/02_p0_pilot/certificates/c3_v3_l2_transfer_cert_v1.json
--out-dir workflow/02_p0_pilot/live_lt_aeon_dlpv_c3_v5
--global-budget-file workflow/02_p0_pilot/pilot_global_budget.json
--blocks L4A
--max-credits 130
--recipes G255 B255 C255
--frames-per-observation 1
--discard-frames 0
--settling-wait-ms 0
--probe-angle-deg 30
--paired-k-values 1,10,12
--reference-mode auto
--seed 20261218
--confirm-live
""".split()


@pytest.fixture
def l4a_campaign(tmp_path, monkeypatch):
    """Run the exact launch arguments with no network and two disjoint temporary copies."""
    import socket

    def forbidden(*args, **kwargs):
        pytest.fail("L4A attempted network, paired timing, controller or reference access")

    for target, methods in ((socket, ("create_connection", "getaddrinfo")),
                            (socket.socket, ("connect", "connect_ex")),
                            (pilot, ("paired_timing", "optical_timing", "optical_reference",
                                     "optical_diagnostics", "carryover", "routine", "_reference",
                                     "_active_l3_provisional_reference", "_optical_rescue", "_reserve"))):
        for method in methods:
            monkeypatch.setattr(target, method, forbidden)
    if not C3_V4_SEALED.is_dir():
        pytest.skip("Replaying the exact campaign requires local sealed evidence")
    original = _live_campaign_hashes()
    campaign = tmp_path / cli.PILOT_DIR
    mirror = tmp_path / "mirror"
    for target in (campaign, mirror):
        target.mkdir(parents=True)
        (target / pilot.GLOBAL_BUDGET_FILE).write_bytes(_pre_c3_v5_registry())
        for generation in read(target, pilot.GLOBAL_BUDGET_FILE)["generations"]:
            source = RUN1.parent / Path(generation).name
            shutil.copytree(source, target / source.name)
        shutil.copytree(RUN1.parent / "certificates", target / "certificates")
    monkeypatch.setattr(pilot, "C3_V5_CAMPAIGN_DIR", campaign)
    monkeypatch.setattr(pilot, "C3_V5_ARCHIVE_DIR", mirror)
    monkeypatch.chdir(tmp_path)
    adapter = pilot.MockChamberAdapter(hardware_profile=C3_PROFILE, cv=0., startup_s=23.5)
    adapter.balance = 538
    monkeypatch.setattr(pilot, "LiveChamberAdapter", lambda _: adapter)
    yield SimpleNamespace(adapter=adapter, campaign=campaign, mirror=mirror,
                          registry=campaign / pilot.GLOBAL_BUDGET_FILE, out=campaign / "live_lt_aeon_dlpv_c3_v5")
    assert _live_campaign_hashes() == original


def _assert_l4a_scope(result):
    assert result["l4_scope"] == "L4A_nominal_routine_and_1s_carryover" and "L4" not in result
    assert result["automatic_retries"] == 0 and result["selected"] == ["L4A"]
    assert result["L4A"]["carryover_channel"] == "nominal_vis_3"
    assert result["calibration_status"] == "engineering_only"
    assert result["l3_b255_calibration_status"] == "qualified"
    assert result["l2_ready"] is result["c3_v3_entry_check_passed"] is result["qualified_for_p1"] is False
    assert result["paired_k_execution_authorized"] is result["paired_timing_acquired"] is False
    assert result["l4_full_complete"] is False and result["L2"]["qualified_reference"] is None
    assert result["reset_design"] == "pending_review" and result["untested_washouts_s"] == [3, 6]
    assert result["L4A"]["paired_feedback_pricing_available"] is False
    assert result["operating_contract"]["version"] == pilot.C3_V5_CONTRACT_VERSION
    assert result["design"]["workload_version"] == pilot.C3_V5_WORKLOAD_VERSION
    assert result["design"]["workload"][1][0] == 30.0375


@pytest.mark.parametrize("fail_screen", [False, True])
def test_turn15_r54_verbatim_isolated_cli(l4a_campaign, monkeypatch, turn15_commands, fail_screen):
    case = l4a_campaign
    original = pilot._MockSession._light

    def deterministic(self, frame):
        original(self, frame)
        if self.owner.current_label == "carryover_1s_packed":
            frame["vis_3"] = 470.
            if fail_screen:
                frame.loc[5, "vis_3"] += 5.

    monkeypatch.setattr(pilot._MockSession, "_light", deterministic)
    preview = pilot._finalize_l4a_preview

    def after_release(result, directory):
        assert case.adapter.balance > 408 and len(case.adapter.history) == 2
        preview(result, directory)

    monkeypatch.setattr(pilot, "_finalize_l4a_preview", after_release)
    assert cli.main(TURN15_CLI) == int(fail_screen)
    result = read(case.out)
    _assert_l4a_scope(result)
    out = result["L4A"]
    assert result["status"] == ("partial" if fail_screen else "complete")
    assert result["acquisition_status"] == out["validation_status"] == "complete"
    assert result["l4a_status"] == ("washout_unresolved" if fail_screen else "passed")
    assert out["washout_s"] == (None if fail_screen else 1)
    assert out["history_verified"] and out["received_rows"] == [17, 17, 17, 46]
    assert (out["validated_requests"], out["validated_frames"], out["operations"]) == (4, 97, 486)
    assert out["command_travel_deg"] == pytest.approx(3656.1125)
    assert pilot._ready(result, "L4A") is not fail_screen
    assert result["session_boot_s"] == 23.5 != result["provenance_inherited"]["c3_v4_session_boot_s"]
    assert result["wallet_reconciled"] and result["reserved_credits"] == 130 and case.adapter.counter == 1
    assert result["global_gross_reserved"] == 1000 and result["effective_gross_reserved"] == 880
    assert result["global_net_spent"] == 462 + result["wallet_delta"] <= 592
    assert out["billing"]["refund"] == 130 - result["wallet_delta"] and case.adapter.balance >= 408
    assert len(out["histories"]) == 5 and out["histories"][0]["bias"] == (5. / 470.5 if fail_screen else 0.)
    assert len(out["routine"]) == 3
    assert out["s_0"] == statistics.median(t["duration_s"] for t in out["routine"]) / 16
    assert out["gamma_star"] == 1 / out["s_0"]
    model = out["lambda_preview"]
    assert model["washout_unresolved"] is fail_screen
    assert model["delta_ell_observed"] == pytest.approx(.2764989310480681, abs=1e-15)
    assert model["delta_ell_phys"] == pytest.approx(.2729307021394084, abs=1e-15)
    assert model["s_0"] == out["s_0"] and model["gamma_star"] == out["gamma_star"]
    assert model["exploratory_only"] and not model["qualified_for_p1"]
    assert len(model["upstream_spectral_monitoring"]["chronological_rows"]) == 97
    assert all(model["input_digests"]["certificates/" + k] == v
               for k, v in turn15_commands["file_sha256"].items())
    state = read(case.out, pilot.BUDGET_FILE)
    assert ("calibration" in state) is not fail_screen
    assert state["l4a_status"] == result["l4a_status"] and state["by_block"] == {"L4A": 130}
    ledger = read(case.campaign, pilot.GLOBAL_BUDGET_FILE)
    assert ledger["revision_blocks"]["C3-v5"] == {"L4A": {str(case.out): 130}}
    assert len(ledger["generations"]) == 10
    assert ledger["global_gross_reserved"] == 1000 and ledger["global_net_spent"] == result["global_net_spent"]
    assert (case.mirror / pilot.GLOBAL_BUDGET_FILE).read_bytes() == _pre_c3_v5_registry()
    backup = case.mirror.with_name("mirror_c3_v5")
    assert (backup / pilot.GLOBAL_BUDGET_FILE).read_bytes() == case.registry.read_bytes()
    for path in case.out.iterdir():
        assert (backup / case.out.name / path.name).read_bytes() == path.read_bytes()
    dispatches = [e for e in events(case.out) if e["event"] == "dispatch"]
    assert len(dispatches) == 4 and sum(len(d["instructions"]) for d in dispatches) == 486
    for event, plan in zip(dispatches, turn15_commands["plans"], strict=True):
        assert event["retries"] == 0 and event["label"] == plan["label"]
        assert event["instructions"] == [
            f"SET,{op[1]},{float(op[2])}" if op[0] == "set"
            else f"MSR,{op[1]},0" if op[0] == "measure" else f"WAIT,{op[1]}"
            for op in plan["operations"]]
    submission = result["blocks"]["L4A"]["attempts"][0]["submissions"]
    assert [s["travel_deg"] for s in submission] == pytest.approx([913.0375, 961.2, 971.2, 810.675])
    assert submission[-1]["programmed_wait_s"] == 5.5 and submission[-1]["travel_before_row_deg"][5] == 10
    assert submission[-1]["stationary_intervention_median_s"] is None
    assert all(s["no_intervention_median_s"] is None for s in submission[:3])
    assert all(s["admission_request_s"] >= pilot.C3_V5_REQUEST_S for s in submission)
    assert [x["stage"] for x in out["admission"]] == ["preflight", "commit", "opening"] + ["dispatch", "after_logging"] * 4
    for revision in ("ir_3_fixed", "ir_3_branch_aware", "vis_3_symmetric_fallback", None):
        injected = dict(result, L2=dict(result["L2"], qualified_reference=revision))
        for block in [*pilot.CAPS, "L4A", None]:
            for stage in [None, "preflight", "l3_entry_check", "l3_b255_entry_check", "diagnostics_0",
                          "diagnostics_1", "carryover_1s_packed", "paired_timing", "routine_0"]:
                assert pilot._effective_reference(injected, block=block, stage=stage) is None
            assert pilot._prereq_ready(injected, block) is (block == "L4A" and revision is None)
        assert not pilot._ready(injected, "L2")
    before = case.registry.read_bytes()
    assert cli.main(TURN15_CLI) == 1
    assert case.registry.read_bytes() == before and case.adapter.counter == 1


@pytest.mark.parametrize("fault", [
    "wallet_537", "wallet_539", "registry", "certificate", "mirror", "sibling", "occupied", "session_busy",
    "preflight_stall", "changed_during_inspect", "stale_parent", "spent_slot", "altered_certificate",
    "changed_wallet", "mirror_already_exists",
])
def test_turn15_r54_refuse_before_spending(l4a_campaign, monkeypatch, fault):
    case = l4a_campaign
    if fault.startswith("wallet_"):
        case.adapter.balance = int(fault.split("_")[1])
    elif fault == "registry":
        case.registry.write_bytes(case.registry.read_bytes() + b" ")
    elif fault == "certificate":
        (case.campaign / "certificates" / L1_CERT_FILE.name).write_bytes(L2_CERT_FILE.read_bytes())
    elif fault == "mirror":
        (case.mirror / C3_V4_SEALED.name / "0003_L3.csv").write_bytes(b"bad")
    elif fault == "sibling":
        sibling = case.campaign / "another-child"
        sibling.mkdir()
        (sibling / pilot.BUDGET_FILE).write_text('{"calibration_revision":"C3-v5","by_block":{"L4A":130}}')
    elif fault == "occupied":
        case.out.mkdir()
        (case.out / "existing").touch()
    elif fault == "preflight_stall":
        case.adapter.pre_opening_s = 17.
    elif fault == "mirror_already_exists":
        case.mirror.with_name("mirror_c3_v5").mkdir()
    elif fault == "stale_parent":
        parent = case.campaign / C3_V4_SEALED.name
        (parent / "pilot_calibration.json").write_text(json.dumps(dict(read(parent), status="partial")))
    elif fault == "spent_slot":
        reg = json.loads(case.registry.read_bytes())
        reg["revision_blocks"]["C3-v5"] = {"L4A": {str(case.out): 130}}
        case.registry.write_text(json.dumps(reg))
    elif fault == "altered_certificate":
        for root in (case.mirror, case.campaign):
            (root / "certificates" / TRANSFER_CERT_FILE.name).write_bytes(TRANSFER_CERT_FILE.read_bytes() + b" ")
    else:
        inspect_chamber = case.adapter.inspect

        def altered(*args):
            info = inspect_chamber(*args)
            if fault == "session_busy":
                info["idle"] = False
            elif fault == "changed_wallet":
                case.adapter.balance = 539
            else:
                (case.campaign / "certificates" / L2_CERT_FILE.name).write_bytes(b"changed")
            return info

        monkeypatch.setattr(case.adapter, "inspect", altered)
    before = case.registry.read_bytes()
    assert cli.main(TURN15_CLI) == 1
    assert case.registry.read_bytes() == before and case.adapter.counter == 0
    if (case.out / "pilot_calibration.json").exists():
        result = read(case.out)
        _assert_l4a_scope(result)
        assert result["reserved_credits"] == 0 and result["L4A"]["washout_s"] is None
        assert not (case.out / pilot.BUDGET_FILE).exists()


def _l4a_timing_pilot():
    guard = pilot.CreditGuard(130, calibration_revision="C3-v5", l1_certificate="one",
                              l2_certificate="two", transfer_certificate="three")
    adapter = pilot.MockChamberAdapter(hardware_profile=C3_PROFILE, cv=0.)
    result = dict(L4A={}, operating_contract=dict(version=pilot.C3_V5_CONTRACT_VERSION, probe_angle_deg=30.))
    runner = pilot.Pilot(adapter, guard, None, result, 20261218, False)
    runner._start_block("L4A", "lt-aeon-dlpv", "standard")
    adapter.cleanup_ts = adapter.now + 130.
    return runner


@pytest.mark.parametrize("stress", [False, True])
def test_turn15_r52_static_and_dynamic_suffix_prices(turn15_commands, stress):
    r = _l4a_timing_pilot()
    assert r.guard.c3_v5_rev and not r.guard.c3_v4_rev and r.last_rgb is None
    timing = turn15_commands["timing"]
    assert (r.t_frame, r.t_intervention_frame, r.t_request, r.t_motion_per_deg) == (
        timing["frame_s"], timing["intervention_frame_s"], timing["request_s"], timing["motion_s_per_degree"])
    if stress:
        r.t_request = timing["stress_request_s"]
        r.t_motion_per_deg *= timing["stress_motion_factor"]
    prefix = "stress_" if stress else ""
    records = r.results["L4A"]
    r._admit_l4a("preflight")
    initial = records["admission"][0]
    assert initial["required_s"] == pytest.approx(timing[f"total_{prefix}estimate_s"], abs=1e-11)
    assert initial["margin_s"] == pytest.approx(timing[f"slack_{prefix}estimate_s"], abs=1e-11)
    r.adapter.now += timing["pre_opening_s"]
    r._admit_l4a("commit")
    assert records["admission"][-1]["margin_s"] == pytest.approx(initial["margin_s"], abs=1e-11)
    r.adapter.now += timing["boot_s"]
    for i, plan in enumerate(turn15_commands["plans"]):
        r.l4a_next = i
        assert r.positions == plan["initial_motor_positions"]
        estimate, positions = r._admit_l4a("dispatch")
        record = records["admission"][-1]
        assert record["opening_s"] == 0 and len(record["estimates_s"]) == 4 - i
        assert record["required_s"] == pytest.approx(
            timing[f"min_remaining_including_cleanup_before_each_{prefix}estimate_s"][i], abs=1e-11)
        assert estimate == pytest.approx(plan[prefix + "estimate_s"], abs=1e-11)
        assert r.last_rgb is None and r.positions == plan["initial_motor_positions"]
        assert positions == plan["final_motor_positions"]
        r.positions = positions
        r.adapter.now += estimate


def test_turn15_r52_cumulative_travel_waits_and_non_eroding_floors():
    r = _l4a_timing_pilot()
    r.last_wall = 4.
    ops = [pilot.measure(), *pilot.sets(pol_1=5, pol_2=-3), *pilot.sets(pol_2=0, pol_1=0), pilot.measure(),
           *pilot.sets(pol_2=10), pilot.wait(1000), pilot.measure(), *pilot.sets(blue=255), pilot.wait(500),
           pilot.measure(2)]
    data = pd.DataFrame(dict(timestamp=[0., .45, 2.45, 3.2, 3.22], intervention=[0, 1, 1, 1, 0],
                             pol_1=[0]*5, pol_2=[0, 0, 10, 10, 10]))
    r._observe_latency(ops, data)
    stats = r.l4a_latency
    assert stats["travel_before_row_deg"] == [0, 16, 10, 0, 0] and stats["programmed_wait_s"] == 1.5
    assert stats["stationary_intervention_median_s"] is None
    assert stats["no_intervention_median_s"] == pytest.approx(.02)
    assert stats["motion_s_per_deg"] == pytest.approx((.45 - .22 - r.t_intervention_frame) / 16)
    assert stats["corrected_request_overhead_s"] < stats["wall_minus_span_s"] < stats["admission_request_s"]
    floors = (r.t_request_floor, r.t_frame_floor, r.t_intervention_frame_floor, r.t_motion_per_deg_floor)
    assert (r.t_request, r.t_frame, r.t_intervention_frame, r.t_motion_per_deg) == floors
    r.last_wall = 12.
    r._observe_latency(ops, data)
    r.last_wall = 3.5
    r._observe_latency(ops, data)
    assert r.t_request == pytest.approx(12 - 3.22)


@pytest.mark.parametrize("fault,dispatched", [
    ("late_open", 0), ("late_logging", 0), ("sum_short", 0), ("watchdog", 0),
    ("nan_estimate", 0), ("slow", 1), ("interrupt", 1), ("missing_trace", 2),
    ("bad_metadata", 2), ("cross_batch_clock", 2), ("bad_receipt", 4),
    ("missing_screen", 4), ("lost_screen", 4), ("wallet", 4), ("transactions", 4),
])
def test_turn15_r54_stop_seal_and_never_resume(l4a_campaign, monkeypatch, fault, dispatched):
    case = l4a_campaign
    submit = pilot._MockSession._submit_instructions
    calls = []

    def response(self, instructions):
        calls.append(self.owner.current_label)
        if fault == "interrupt" or (fault == "lost_screen" and len(calls) == 4):
            raise TimeoutError("lost response")
        data = submit(self, instructions)
        if fault == "cross_batch_clock" and len(calls) == 2:
            data["timestamp"] -= 100.
        if fault == "bad_metadata" and len(calls) == 2:
            return data, {"chamber_id": "other"}
        if fault == "bad_receipt" and len(calls) == 4:
            data["vis_3"] = data["vis_3"].astype(float)
            data.loc[1, "vis_3"] = pilot.HEADROOM
        return data

    monkeypatch.setattr(pilot._MockSession, "_submit_instructions", response)
    if fault == "late_open":
        case.adapter.startup_s = 45.
    if fault == "late_logging":
        log = pilot.Custody.log

        def delayed(self, kind, **fields):
            log(self, kind, **fields)
            if kind == "dispatch":
                case.adapter.now += 20.

        monkeypatch.setattr(pilot.Custody, "log", delayed)
    if fault in ("watchdog", "sum_short", "nan_estimate"):
        estimate = pilot.Pilot._estimate

        def expensive(self, instructions, **kwargs):
            seconds, positions = estimate(self, instructions, **kwargs)
            if self.chamber and len(instructions) == 147:
                if fault == "sum_short":
                    seconds += self.remaining() - 87.31319016222513 + .001
                else:
                    seconds = 60. if fault == "watchdog" else math.nan
            return seconds, positions

        monkeypatch.setattr(pilot.Pilot, "_estimate", expensive)
    if fault == "slow":
        case.adapter.request_latency_s = 12.
    if fault in ("missing_trace", "missing_screen"):
        case.adapter.incomplete_reply_on = "routine_1" if fault == "missing_trace" else "carryover_1s_packed"
    if fault == "wallet":
        real_wallet = case.adapter.wallet
        monkeypatch.setattr(case.adapter, "wallet", lambda: 407 if case.adapter.history else real_wallet())
    if fault == "transactions":
        monkeypatch.setattr(case.adapter, "transactions", lambda: [])
    assert cli.main(TURN15_CLI) == 1
    assert len(calls) == dispatched and case.adapter.counter == 1
    result = read(case.out)
    _assert_l4a_scope(result)
    out = result["L4A"]
    assert result["status"] != "complete" and result["l4a_status"] == "incomplete"
    assert out["washout_s"] is None and "calibration" not in read(case.out, pilot.BUDGET_FILE)
    assert result["reserved_credits"] == 130 and result["global_gross_reserved"] == 1000
    assert not cli._qualified_complete(pilot, result)
    if fault in ("wallet", "transactions"):
        assert result["wallet_reconciled"] is False and out["engineering_data_eligible"] is False
        assert result["acquisition_status"] == "complete"
    if fault in ("late_open", "late_logging", "sum_short", "watchdog", "slow", "nan_estimate"):
        refusal = out["admission"][-1]
        assert not refusal["admitted"]
        if fault == "late_logging":
            assert refusal["stage"] == "after_logging"
        if fault == "sum_short":
            assert refusal["margin_s"] == pytest.approx(-.001)
    if dispatched == 4:
        assert out["gamma_star"] == 1 / out["s_0"] and out["lambda_preview"]["washout_unresolved"]
    else:
        assert out["gamma_star"] is out["s_0"] is out["lambda_preview"] is None
        assert out["lambda_preview_unavailable_reason"] == "requires_three_valid_routine_traces"
    count = dispatched - int(fault in ("interrupt", "lost_screen"))
    assert len(list(case.out.glob("*.csv"))) == count
    assert read(case.out, "pilot_custody_manifest.json")["raw_frames"] == count
    before = case.registry.read_bytes()
    assert cli.main(TURN15_CLI) == 1 and case.adapter.counter == 1 and before == case.registry.read_bytes()


def test_turn15_r48_lexical_guards_and_no_other_actions(l4a_campaign):
    case = l4a_campaign
    for option, bad in (("--blocks", "L3"), ("--blocks", "L4"), ("--blocks", "L4A,Reserve"),
                        ("--blocks", "L4A,W0"), ("--blocks", "L4A,L4A"), ("--light-chamber-id", "other"),
                        ("--reference-mode", "vis_fallback"), ("--probe-angle-deg", "35"),
                        ("--max-credits", "131"), ("--max-credits", "129"), ("--paired-k-values", "1,4"),
                        ("--frames-per-observation", "4"), ("--settling-wait-ms", "1"), ("--discard-frames", "1"),
                        ("--calibration-revision", "C3-v4")):
        bad_cli = TURN15_CLI.copy()
        bad_cli[bad_cli.index(option)+1] = bad
        with pytest.raises(SystemExit):
            cli.parse_args(bad_cli)
    for extra in (["--queue"], ["--provider-recovery-note", "retry"], ["--wind-chamber-id", "wind"],
                  ["--full-detector-grid"]):
        with pytest.raises(SystemExit):
            cli.parse_args([*TURN15_CLI, *extra])
    args = vars(cli.parse_args(TURN15_CLI))
    params = {k: v for k, v in args.items() if k in inspect.signature(pilot.run_pilot).parameters}
    for change in (dict(blocks=["L4"]), dict(blocks=["L4A", "W0"]), dict(blocks=None),
                   dict(queue=True), dict(wind_chamber_id="wind"), dict(reference_mode="vis_fallback"),
                   dict(light_chamber_id="other"), dict(provider_recovery_note="resume"),
                   dict(out_dir=case.out.with_name("sibling")), dict(l2_certificate=params["l1_certificate"])):
        with pytest.raises(ValueError):
            pilot.run_pilot(**dict(params, **change))
    assert "L4A" not in pilot.CAPS and "L4A" not in pilot.ACTIONS
    guard = pilot.CreditGuard(**{k: v for k, v in args.items() if k in inspect.signature(pilot.CreditGuard).parameters})
    with guard.locked(case.out, "live", "lt-aeon-dlpv", None, params["parent_dir"], case.registry) as previous:
        assert guard.available("L4A") == 130
        assert all(guard.available(block) == 0 for block in pilot.CAPS)
        assert not guard.c3_v4_rev
        r = pilot.Pilot(case.adapter, guard, None, previous, 20261218, False)
        for action in (pilot.optical_timing, pilot.paired_timing, pilot.optical_diagnostics, pilot.optical_reference):
            with pytest.raises(ValueError):
                r.execute("L4A", "lt-aeon-dlpv", "standard", action)
        for block in ("L3", "L4", "W0", "Reserve"):
            with pytest.raises(ValueError):
                r.execute(block, "lt-aeon-dlpv", "standard", pilot.optical_l4a)
        for block, amount, queue in (("L4A", 130, True), ("L4A", 129, False), ("L4", 130, False)):
            with pytest.raises(pilot.BudgetStop):
                guard.commit(block, amount, queue=queue)
    assert case.adapter.counter == 0 and not any(case.out.iterdir())


@pytest.mark.parametrize("reset", [False, True])
def test_turn15_r48_lost_opening_or_verified_reset_does_not_reopen_slot(l4a_campaign, monkeypatch, reset):
    case = l4a_campaign

    class LabError(Exception):
        pass

    def lost_opening(chamber, config, duration):
        reg = read(case.campaign, pilot.GLOBAL_BUDGET_FILE)
        assert reg["revision_blocks"]["C3-v5"] == {"L4A": {str(case.out): duration}}
        assert read(case.out, pilot.BUDGET_FILE)["reserved_credits"] == duration == 130
        if reset:
            case.adapter.history.extend([
                dict(kind="charge", session_id="reset", amount=-130),
                dict(kind="refund", session_id="reset", amount=130, note="provider reset")])
            raise LabError
        raise TimeoutError

    monkeypatch.setattr(case.adapter, "session", lost_opening)
    assert cli.main(TURN15_CLI) == 1
    result = read(case.out)
    _assert_l4a_scope(result)
    assert result["wallet_reconciled"] is reset and result["wallet_delta"] == 0
    assert result["provider_reset_refunded_credits"] == (250 if reset else 120)
    assert result["global_gross_reserved"] == 1000
    assert result["status"] == "interrupted" and result["acquisition_status"] == "not_acquired"
    assert result["L4A"]["washout_s"] is None and result["L4A"]["lambda_preview"] is None
    assert read(case.out, "pilot_custody_manifest.json")["raw_frames"] == 0
    before = case.registry.read_bytes()
    assert cli.main(TURN15_CLI) == 1 and case.registry.read_bytes() == before


@pytest.mark.parametrize("file", ["events.jsonl", "0002_L4A.csv"])
def test_turn15_r52_raw_custody_and_wallet_event_agreement(l4a_campaign, monkeypatch, file):
    case = l4a_campaign
    log = pilot.Custody.log

    def inject(self, kind, **fields):
        if file == "events.jsonl" and kind == "wallet":
            fields["delta"] += 1
        if file.endswith(".csv") and kind == "reconciled":
            with (self.root / file).open("ab") as handle:
                handle.write(b"changed")
        log(self, kind, **fields)

    monkeypatch.setattr(pilot.Custody, "log", inject)
    assert cli.main(TURN15_CLI) == 1
    result = read(case.out)
    assert result["acquisition_status"] == "complete" and result["status"] == "interrupted"
    assert result["L4A"]["washout_s"] is None and not result["L4A"]["history_verified"]
    assert "calibration" not in read(case.out, pilot.BUDGET_FILE)


@pytest.mark.parametrize("target", ["registry", "child"])
@pytest.mark.parametrize("phase", ["opening", "wallet", "reconciled"])
def test_l4a_p1_5_preserve_changed_checkpoint(l4a_campaign, monkeypatch, target, phase):
    case = l4a_campaign
    checkpoint = case.registry if target == "registry" else case.out / pilot.BUDGET_FILE
    other = case.out / pilot.BUDGET_FILE if target == "registry" else case.registry
    log = pilot.Custody.log
    originals = []

    def tamper(self, kind, **fields):
        log(self, kind, **fields)
        if kind == phase:
            originals.append(other.read_bytes())
            checkpoint.write_bytes(b"{}")

    monkeypatch.setattr(pilot.Custody, "log", tamper)
    assert cli.main(TURN15_CLI) == 1
    assert case.adapter.counter == int(phase != "opening")
    assert checkpoint.read_bytes() == b"{}" and originals == [other.read_bytes()]
    result = read(case.out)
    assert result["status"] == "interrupted" and result["reserved_credits"] == 130
    assert not result["L4A"]["history_verified"] and result["L4A"]["washout_s"] is None
    assert not pilot._l4a_mirror_destination().exists()
    if phase == "opening":
        assert case.adapter.balance == 538 and not list(case.out.glob("*.csv"))


@pytest.mark.parametrize("method, after_calls, error", [
    ("transactions", 1, KeyboardInterrupt), ("transactions", 1, BaseException),
    ("wallet", 2, KeyboardInterrupt), ("wallet", 1, KeyboardInterrupt),
])
def test_l4a_p1_6_seal_interrupted_reconciliation(l4a_campaign, monkeypatch, method, after_calls, error):
    case = l4a_campaign
    original = getattr(case.adapter, method)
    calls = 0

    def interrupt():
        nonlocal calls
        if case.adapter.history:
            calls += 1
            if calls == after_calls:
                raise error()
        return original()

    monkeypatch.setattr(case.adapter, method, interrupt)
    assert cli.main(TURN15_CLI) == 1
    result = read(case.out)
    assert result["status"] == "interrupted" and result["acquisition_status"] == "complete"
    assert result["l4a_status"] == "interrupted_unreconciled" and not result["wallet_reconciled"]
    assert result["interruption"] == error.__name__
    assert result["L4A"]["washout_s"] is None and not result["L4A"]["engineering_data_eligible"]
    state = read(case.out, pilot.BUDGET_FILE)
    assert state["status"] == "interrupted" and state["wallet_reconciled"] is False
    assert state["reserved_credits"] == 130 and "calibration" not in state
    manifest = read(case.out, "pilot_custody_manifest.json")
    assert manifest["raw_frames"] == 4 and manifest["status"] == "interrupted"
    assert {"pilot_calibration.json", "pilot_report.md", "events.jsonl"} <= manifest["sha256"].keys()
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((case.out / name).read_bytes()).hexdigest() == digest
    archive = pilot._l4a_mirror_destination()
    assert (archive / pilot.GLOBAL_BUDGET_FILE).read_bytes() == case.registry.read_bytes()
    for path in case.out.iterdir():
        assert (archive / case.out.name / path.name).read_bytes() == path.read_bytes()
    before = case.registry.read_bytes()
    assert cli.main(TURN15_CLI) == 1 and case.adapter.counter == 1 and case.registry.read_bytes() == before


def _assert_l4a_publication_failure(case):
    result = read(case.out)
    state = read(case.out, pilot.BUDGET_FILE)
    assert result["acquisition_status"] == "complete" and result["archive_status"] == "failed"
    assert result["status"] == state["status"] == "partial"
    assert result["l4a_status"] == state["l4a_status"] == "archive_failed"
    assert result["L4A"]["washout_s"] is state["washout_s"] is None
    assert not result["L4A"]["history_verified"] and not result["L4A"]["engineering_data_eligible"]
    assert "calibration" not in state and "calibration_sha256" not in state
    assert state["reserved_credits"] == 130 and state["global_gross_reserved"] == 1000
    manifest = read(case.out, "pilot_custody_manifest.json")
    assert manifest["status"] == "partial" and manifest["raw_frames"] == 4
    for name, digest in manifest["sha256"].items():
        assert hashlib.sha256((case.out / name).read_bytes()).hexdigest() == digest
    finished = [e["status"] for e in events(case.out) if e.get("event") == "finished"]
    assert finished == ["partial"]
    assert not pilot._l4a_mirror_destination().exists()
    before = case.registry.read_bytes()
    entry = json.loads(before)["generations"][str(case.out)]
    assert entry["state_sha256"] == hashlib.sha256((case.out / pilot.BUDGET_FILE).read_bytes()).hexdigest()
    assert cli.main(TURN15_CLI) == 1 and case.adapter.counter == 1 and case.registry.read_bytes() == before


@pytest.mark.parametrize("target,name", [
    ("primary", "0002_L4A.csv"), ("primary", "events.jsonl"),
    ("archive", "0002_L4A.csv"), ("archive", "pilot_report.md"),
    ("archive", "pilot_custody_manifest.json"), ("archive", pilot.GLOBAL_BUDGET_FILE),
    ("archive", "events.jsonl"), ("archive", ".pilot_calibration.json.pending"),
    ("archive", f".{pilot.BUDGET_FILE}.pending"),
])
def test_l4a_p1_a_recheck_published_evidence(l4a_campaign, monkeypatch, target, name):
    case = l4a_campaign
    mirror = pilot._mirror_l4a
    relative = Path(name) if name == pilot.GLOBAL_BUDGET_FILE else Path(case.out.name) / name
    changed = []

    def inject(guard, custody):
        if target == "archive":
            mirror(guard, custody)
            path = pilot._l4a_mirror_destination() / relative
        else:
            path = case.out / name
        with path.open("ab") as stream:
            stream.write(b"{}\n" if name == "events.jsonl" else b"x")
        changed.append(path.read_bytes())
        if target == "primary":
            mirror(guard, custody)

    monkeypatch.setattr(pilot, "_mirror_l4a", inject)
    assert cli.main(TURN15_CLI) == 1
    damaged, = changed
    _assert_l4a_publication_failure(case)
    if target == "archive":
        quarantine = Path(read(case.out)["archive_quarantine_dir"])
        assert quarantine.parent == case.mirror.parent
        assert (quarantine / relative).read_bytes() == damaged
    else:
        assert (case.out / name).read_bytes().startswith(damaged)


@pytest.mark.parametrize("fault", [
    "pilot_report.md", "pilot_custody_manifest.json", "events.jsonl", "pilot_calibration.json",
    "final_persist", "after_persist",
])
def test_l4a_p1_b_protect_primary_publication(l4a_campaign, monkeypatch, fault):
    case = l4a_campaign
    link = pilot.os.link
    replace = pilot.os.replace
    persist = pilot.CreditGuard.persist
    mirror_visible = []

    def fail_install(source, destination, *args, **kwargs):
        if Path(destination) == case.out / fault:
            mirror_visible.append(pilot._l4a_mirror_destination().exists())
            raise OSError("Primary installation failed")
        install = replace if fault == "events.jsonl" else link
        return install(source, destination, *args, **kwargs)

    def fail_persist(self):
        if not mirror_visible and "calibration" in self.state:
            archive = pilot._l4a_mirror_destination() / case.out.name
            mirror_visible.append((archive / pilot.BUDGET_FILE).exists())
            if fault == "after_persist":
                persist(self)
            raise OSError("Final checkpoint write failed")
        return persist(self)

    if fault in ("final_persist", "after_persist"):
        monkeypatch.setattr(pilot.CreditGuard, "persist", fail_persist)
    else:
        monkeypatch.setattr(pilot.os, "replace" if fault == "events.jsonl" else "link", fail_install)
    assert cli.main(TURN15_CLI) == 1 and len(mirror_visible) == 1
    if fault not in ("events.jsonl", "pilot_calibration.json"):
        assert not mirror_visible[0]
    _assert_l4a_publication_failure(case)


@pytest.mark.parametrize("fault", ["mirror", "history", "copy", "checkpoint_copy"])
def test_l4a_p1_7_defer_promotion_until_publication(l4a_campaign, monkeypatch, fault):
    case = l4a_campaign
    log = pilot.Custody.log
    mirror = pilot._mirror_l4a
    checked = []

    def assert_pending():
        state = read(case.out, pilot.BUDGET_FILE)
        assert state["status"] == state["l4a_status"] == "pending_archive"
        assert state["washout_s"] is None and "calibration" not in state
        assert not (case.out / "pilot_calibration.json").exists()
        checked.append(True)

    def corrupt_history(self, kind, **fields):
        log(self, kind, **fields)
        if kind == "finished" and not checked:
            assert_pending()
            (case.mirror / pilot.C3_V4_DIRECTORY / "events.jsonl").write_bytes(b"changed")

    def fail_publication(guard, custody):
        assert_pending()
        if fault == "mirror":
            raise OSError("Archive unavailable")
        name = pilot.BUDGET_FILE if fault == "checkpoint_copy" else "pilot_report.md"
        (custody.root / name).write_bytes(b"changed")
        mirror(guard, custody)

    if fault == "history":
        monkeypatch.setattr(pilot.Custody, "log", corrupt_history)
    else:
        monkeypatch.setattr(pilot, "_mirror_l4a", fail_publication)
    assert cli.main(TURN15_CLI) == 1 and checked == [True]
    result, state = read(case.out), read(case.out, pilot.BUDGET_FILE)
    assert result["status"] == state["status"] == "partial" and result["archive_status"] == "failed"
    assert result["l4a_status"] == state["l4a_status"] == "archive_failed"
    assert result["L4A"]["washout_s"] is state["washout_s"] is None
    assert not result["L4A"]["engineering_data_eligible"] and not pilot._l4a_complete(result)
    assert "calibration" not in state and "calibration_sha256" not in state
    assert result["L4A"]["lambda_preview"]["washout_unresolved"]
    assert read(case.out, "pilot_custody_manifest.json")["status"] == "partial"
    assert events(case.out)[-1]["status"] == "partial" and not pilot._l4a_mirror_destination().exists()
    assert read(case.campaign, pilot.GLOBAL_BUDGET_FILE)["global_gross_reserved"] == 1000
    before = case.registry.read_bytes()
    assert cli.main(TURN15_CLI) == 1 and case.adapter.counter == 1 and case.registry.read_bytes() == before


@pytest.mark.parametrize("index, timing", [(0, "negative"), (1, "below"), (2, "above"), (3, "between")])
def test_l4a_p2_a_dispatch_clock_bounds(l4a_campaign, monkeypatch, index, timing):
    case = l4a_campaign
    log = pilot.Custody.log

    def change_clock(self, kind, **fields):
        if kind == "dispatch" and fields["label"] == pilot._L4A_STREAMS[index][0]:
            if timing == "negative":
                fields["remaining_s"] = -1.
            elif timing == "between":
                fields["remaining_s"] -= .1
                case.adapter.now += .2
            else:
                fields["remaining_s"] += .1 if timing == "above" else -.1
        log(self, kind, **fields)

    monkeypatch.setattr(pilot.Custody, "log", change_clock)
    valid = timing == "between"
    assert cli.main(TURN15_CLI) == int(not valid)
    result = read(case.out)
    assert result["acquisition_status"] == "complete"
    assert result["L4A"]["history_verified"] is result["L4A"]["engineering_data_eligible"] is valid
    assert ("calibration" in read(case.out, pilot.BUDGET_FILE)) is valid
    if not valid:
        assert result["interruption"] == "HistoryVerificationFailed" and result["L4A"]["washout_s"] is None


@pytest.mark.parametrize("error", [TimeoutError, pilot.CalibrationStop, pilot.BudgetStop])
def test_l4a_p2_b_inspection_failure_preserves_reason(l4a_campaign, monkeypatch, error):
    case = l4a_campaign
    original = case.registry.read_bytes()

    def fail_inspection(*args):
        raise error("Private provider detail")

    monkeypatch.setattr(case.adapter, "inspect", fail_inspection)
    assert cli.main(TURN15_CLI) == 1
    result = read(case.out)
    ledger = events(case.out)
    assert [row["event"] for row in ledger] == [
        "plan", "preflight", "attempt", "inspection_failed", "closed", "wallet", "interrupted",
        "reconciled", "finished",
    ]
    assert result["status"] == "interrupted" and result["acquisition_status"] == "not_acquired"
    assert result["interruption"] == ledger[3]["reason"] == ledger[6]["reason"] == error.__name__
    assert "Private provider detail" not in json.dumps([ledger, result])
    assert result["L4A"]["history_verified"] and not result["L4A"]["engineering_data_eligible"]
    assert result["reserved_credits"] == result["wallet_delta"] == case.adapter.counter == 0
    assert result["wallet_reconciled"] and case.adapter.balance == 538
    assert original == case.registry.read_bytes() and not (case.out / pilot.BUDGET_FILE).exists()


def test_turn15_r48_private_scope_no_legacy_execution_or_imports():
    import ast

    for module in (cli, pilot):
        nodes = ast.walk(ast.parse(Path(module.__file__).read_text()))
        for node in nodes:
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[-1] not in ("controllers", "simulator", "power_sim")
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                assert not any(a.name.split(".")[-1] in ("controllers", "simulator", "power_sim") for a in node.names)
    runner = SimpleNamespace(results={"calibration_revision": "C3-v5"})
    for action in (pilot.routine, pilot.carryover, pilot.paired_timing, pilot.optical_timing):
        with pytest.raises(pilot.CalibrationStop):
            action(runner)
        assert "L4" not in runner.results
