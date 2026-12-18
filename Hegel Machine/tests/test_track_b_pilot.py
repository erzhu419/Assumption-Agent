"""Offline P0 contract tests. No Remote Lab credentials or requests are needed."""

import hashlib
import inspect
import json
import math
import signal
import statistics
import sys
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import pandas as pd
import pytest
from causalchamber import lab
from causalchamber.lab.api import API
from causalchamber.lab.chamber import Batch

ROOT = Path(__file__).resolve().parents[1]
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
    assert result["L0"]["levels"] == [128, 192, 224]
    assert result["L0"]["clock_valid"]
    assert all(len(v) == 3 for v in result["L0"]["waits_s"].values())
    grid = result["L1"]
    assert grid["k"] == pytest.approx(.02, abs=.001)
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
    assert sorted(ref["f_cal"]["nominal_vis_3"]) == ref["f_cal"]["nominal_vis_3"]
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
    assert set(timing["carryover"]) == {"1", "3", "6"} and timing["washout_s"] == 1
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
    assert result["reserved_credits"] == 900
    assert result["reserve"]["priorities"] == []
    assert result["reserve"]["available"] == 100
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
    assert counts["dark"] == 10 and counts["sensitivity_grid"] == 32*4 + 8
    assert counts["off"] == 12 and counts["baseline"] >= 24
    assert all(counts[f"routine_{i}"] == 17 for i in range(3))
    commands = [e for e in ledger if e["event"] == "dispatch"]
    assert all(e["instructions"] and e["retries"] == 0 for e in commands)
    assert all(e["estimate_s"] + 3 <= e["remaining_s"] for e in commands)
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
    assert all(e["rows"] == 18 for e in received if e["label"].startswith("remedies_"))
    assert next(e["rows"] for e in received if e["label"] == "paired_K4_0") == 24


@pytest.mark.parametrize("fault", ["transient", 0, 17, 65535])
def test_first_post_actuation_ir_fault_rejects_fixed_reference(tmp_path, monkeypatch, fault):
    light = pilot._MockSession._light

    def inject(self, frame):
        light(self, frame)
        if self.owner.counter == 3:  # Only L2. Keep all settled samples untouched.
            first = frame.intervention.eq(1) & frame.red.gt(0)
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
    for blocks, expected in (("L0,L1", 200), ("L2,L3,L4", 610), ("W0,W1,W2,Reserve", 1000)):
        assert cli.main(["--out-dir", ".", "--blocks", blocks]) == 0
        state = read(tmp_path, "pilot_budget_state.json")
        result = read(tmp_path, state["calibration"])
        delta += result["wallet_delta"]
        assert state["reserved_credits"] == result["cumulative_reserved_credits"] == expected
        assert state["wallet_delta"] == result["cumulative_wallet_delta"] == delta
    assert state["by_block"] == pilot.CAPS
    assert result["L2"]["qualified_reference"] == "ir_3_fixed"
    assert result["reserve"]["priorities"] == ["routine", "carryover"]
    assert len(result["L4"]["routine_seconds"]) == 3
    assert result["L4"]["washout_s"] == 1
    assert 0 < delta < 1000  # Refunds never reopen the gross ceiling.
    retry = pilot.run_pilot(tmp_path, blocks=["L0", "W0"])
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
        assert read(tmp_path, "pilot_budget_state.json")["reserved_credits"] == 90
        with pytest.raises(BlockingIOError):
            pilot.run_pilot(tmp_path, blocks=["L0"])
        raise KeyboardInterrupt

    monkeypatch.setattr(adapter, "session", lost_reply)
    first = pilot.run_pilot(tmp_path, blocks=["L0"], adapter=adapter)
    assert first["status"] == "interrupted" and first["wallet_delta"] == 0
    retry = pilot.run_pilot(tmp_path, blocks=["L0"])
    assert retry["reserved_credits"] == 0 and retry["cumulative_reserved_credits"] == 90
    assert retry["status"] == "partial"


def test_legacy_mock_evidence_remains_intact(tmp_path):
    # Pre-ledger dry runs have no persistent state and no real spending.
    (tmp_path / "events.jsonl").touch()
    original = json.dumps({"mode": "dry-run", "credits_spent": 0})
    (tmp_path / "pilot_calibration.json").write_text(original)
    result = pilot.run_pilot(tmp_path, blocks=["L0"])
    assert result["status"] == "complete" and result["output_dir"] != str(tmp_path)
    assert (tmp_path / "pilot_calibration.json").read_text() == original
    assert read(tmp_path, "pilot_budget_state.json")["reserved_credits"] == 90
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
    assert attempt["elapsed_s"] == adapter.now <= pilot.CAPS["L0"] - 3
    assert 1 < adapter.counter < 14


def test_queue_overquote_never_submits(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot._MockProtocol, "cost", lambda self, verbose=True: 91)
    monkeypatch.setattr(pilot._MockProtocol, "submit", lambda self: pytest.fail("Submitted over cap"))
    result = pilot.run_pilot(tmp_path, queue=True, blocks=["L0"])
    assert result["wallet_delta"] == result["reserved_credits"] == 0
    assert result["status"] == "partial"


def test_minimum_and_hard_global_cap(tmp_path):
    for invalid in (0, -1, 1001, 2.5, True):
        with pytest.raises(ValueError):
            pilot.CreditGuard(invalid)
    guard = pilot.CreditGuard(95)
    guard.commit("L0", 90)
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
    assert another["reserved_credits"] == 90 and another["status"] == "partial"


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
        with adapter.session("lt-offline", "standard", 90):
            raise KeyboardInterrupt
    stop.assert_called_once_with()
    remote.new_session.assert_called_once_with("lt-offline", "standard", 90, verbose=False)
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
                             blocks=["L0"], max_credits=90, credentials_file="/offline/fake.ini",
                             queue=queue)
    assert result["status"] == "complete" and result["wallet_reconciled"]
    assert result["credits_spent"] == 1000 - virtual.wallet() <= 90
    remote.get_chamber.assert_called_once_with("lt-offline", verbose=False)
    if queue:
        remote.new_session.assert_not_called()
        assert remote.new_experiment.call_count == remote.download_data.call_count > 1
    else:
        remote.new_session.assert_called_once_with("lt-offline", "standard", 90, verbose=False)
        remote.new_experiment.assert_not_called()


@pytest.mark.parametrize("status", ["QUEUED", "RUNNING"])
def test_delayed_queue_poll_cancels_at_block_deadline(tmp_path, monkeypatch, status):
    virtual, remote = stub_lab(monkeypatch, queue=True)
    sleeps = []

    def advance(seconds):
        sleeps.append(seconds)
        virtual.now += seconds

    def poll(job):
        assert virtual.now < 87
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
    assert attempt["elapsed_s"] == 87 and 0 < sleeps[-1] < 2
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
            virtual.now = 87.
        return rows

    monkeypatch.setattr(pilot._MockSession, "_submit_instructions", delay)
    result = pilot.run_pilot(tmp_path, mode="live", confirm_live=True, light_chamber_id="lt-offline",
                             blocks=["L0"], credentials_file="/offline/fake.ini")
    attempt = result["blocks"]["L0"]["attempts"][0]
    assert attempt["status"] == "partial" and "deadline" in attempt["reason"]
    assert 87 < attempt["elapsed_s"] < 90
    assert len(virtual.history) == 1 and remote.new_session.call_count == 1
    assert [e["label"] for e in events(tmp_path) if e["event"] == "dispatch"] == ["source_off", "dark"]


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
