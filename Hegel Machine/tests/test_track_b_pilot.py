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
    assert grid["b_mode"] == [0, 3] and len(grid["sensitivity_ratios"]) == 8
    angle = math.degrees(math.acos(math.sqrt((grid["alpha_hw"] - grid["k"]) / (1 - grid["k"]))))
    assert grid["d_match_deg"] == pytest.approx(angle, abs=1e-10)
    assert grid["signed_offsets_deg"] == [-angle, angle]
    assert grid["command_bound_deg"] == 90 - grid["d_max_deg"]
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
    assert counts["dark_open"] == 10 and counts["sensitivity_grid"] == 32*4 + 8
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
    assert ref["qualified_reference"] == "vis_3_symmetric_fallback"
    assert ref["fallback_validated"]
    assert max(abs(row["settled_bias"]) for row in ref["held_out"]) < ref["bias_threshold"]
    if fault == "transient":
        assert ref["max_first_row_error"] > ref["prediction_bound"]
        assert ref["max_switch_transient"] > ref["bias_threshold"]
    elif fault == 17:
        assert fault > ref["dark_floor"]["ir_3"] and not all(c["supported"] for c in ref["held_out"])
    else:
        assert ref["clipped"] and ref["high_clipped" if fault == 65535 else "low_clipped"]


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
    for blocks, expected in (("L0,L1", 220), ("L2,L3,L4", 630), ("W0,W1,W2,Reserve", 1000)):
        assert cli.main(["--out-dir", ".", "--blocks", blocks]) == 0
        state = read(tmp_path, "pilot_budget_state.json")
        result = read(tmp_path, state["calibration"])
        delta += result["wallet_delta"]
        assert state["reserved_credits"] == result["cumulative_reserved_credits"] == expected
        assert state["wallet_delta"] == result["cumulative_wallet_delta"] == delta
    assert state["by_block"] == {**pilot.CAPS, "Reserve": 80}
    assert result["L2"]["qualified_reference"] == "ir_3_fixed"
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
    result = pilot.run_pilot(tmp_path, queue=True)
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
    result = pilot.run_pilot(tmp_path, mode="live", confirm_live=True, light_chamber_id="lt-offline",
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
    result = pilot.run_pilot(tmp_path, mode="live", confirm_live=True, light_chamber_id="lt-offline",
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
    result = pilot.run_pilot(tmp_path, mode="live", confirm_live=True, light_chamber_id="lt-offline",
                             blocks=["L0"], credentials_file="/offline/fake.ini")
    attempt = result["blocks"]["L0"]["attempts"][0]
    assert attempt["status"] == "partial" and "deadline" in attempt["reason"]
    assert 104 < attempt["elapsed_s"] < 110
    assert len(virtual.history) == 1 and remote.new_session.call_count == 1
    assert [e["label"] for e in events(tmp_path) if e["event"] == "dispatch"] == ["dark_open"]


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
    if spectrum == "green":
        # This seed's crossed green signal hits the measured visible floor.
        assert result["L2"]["low_clipped"] and "L3" in result["skipped"]
    else:
        assert result["status"] == "complete"
    for event in events(tmp_path):
        if event["event"] != "received" or event["block"] == "L0":
            continue
        rows = pd.read_csv(tmp_path / event["raw"])
        assert not rows[[c for c in pilot.RGB if c != spectrum]].any().any()
        if event["label"] == "sensitivity_grid":
            dark = rows[list(pilot.RGB)].eq(0).all(axis=1)
            assert dark.sum() == 32 and rows.red.eq(0).all()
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
        assert guard.totals() == {"global_gross_reserved": 920, "global_net_spent": 864}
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
                             light_chamber_id="lt-aeon-dlpv", blocks=["L0"], parent_dir=RUN1)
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
