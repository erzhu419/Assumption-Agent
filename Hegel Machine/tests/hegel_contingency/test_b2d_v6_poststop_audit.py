"""Offline stopped-ego clearance and recorded closed-loop behavior."""
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from hegel_contingency.v6 import EgoStateV6, ObservationV6, TrackV6

with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/hegel_contingency"))
    import b2d_v6_poststop_audit as audit


def test_turn23_stopped_ego_crossing():
    obs, action = audit.turn23_probe()
    assert action.action_id == "yield/dv2.5"
    result = audit.evaluate_poststop_clearance(obs, action)
    assert result["ego_stopped"] and result["negative_poststop"]
    assert result["worst_delay"] == 1 and result["worst_plant"] == "weak"
    assert result["min_poststop_obb_gap_m"] == pytest.approx(-2.314, abs=.001)
    rows = {(r["delay_ticks"], r["plant"]): r for r in result["per_delay_plant"]}
    for d, gap in enumerate((-1.987, -2.314)):
        weak = rows[d, "weak"]
        assert weak["negative_poststop"] and weak["stop_time_s"] < weak["worst_time_s"] <= 4.
        assert weak["min_poststop_obb_gap_m"] == pytest.approx(gap, abs=.001)
        assert rows[d, "strong"]["ego_stopped"]


def test_probe_cli_reports_both_delays(capsys):
    audit.main(["--reproduce-turn23-probe"])
    report = json.loads(capsys.readouterr().out)
    assert report["action_id"] == "yield/dv2.5"
    assert {r["delay_ticks"] for r in report["per_delay_plant"] if r["negative_poststop"]} == {0, 1}


def test_safe_stop_ignores_stationary_objects_and_aligned_followers():
    crossing = TrackV6(track_id="cross", center_xy=(20., -30.), velocity_xy=(0., 10.),
                       yaw_rad=math.pi/2, classification="vehicle")
    follower = TrackV6(center_xy=(-10., 0.), velocity_xy=(5., 0.), classification="vehicle")
    parked = TrackV6(center_xy=(3., 0.), velocity_xy=(0., 0.))
    obs = ObservationV6(ego=EgoStateV6(speed_mps=5.), tracks=(crossing, parked, follower))
    brake = (0., 1., 0.)
    result = audit.evaluate_poststop_clearance(obs, brake)
    assert result["ego_stopped"] and not result["negative_poststop"]
    assert result["worst_track_id"] == "cross"
    # Delayed weak stop at x=3.227 m, with 2.4 m front overhang and 1 m half-width.
    assert result["min_poststop_obb_gap_m"] == pytest.approx(20. - 3.227 - 2.4 - 1.)
    short = audit.evaluate_poststop_clearance(obs, brake, horizon_s=.1)
    assert not short["ego_stopped"] and short["min_poststop_obb_gap_m"] is None


def _write_trace(root, arm, rows):
    directory = root / arm
    directory.mkdir()
    trace = dict(arm_name=arm, route_id="42", steps=rows)
    (directory / "RouteScenario_42_rep0_telemetry.json").write_text(json.dumps(trace))


def _step(i, contract=None):
    return dict(step=i, decision_ns=i*50_000_000, selected_contract_id=contract,
                selected_action_id=contract or "a_base", emergency_active=False,
                opportunity_chain=dict(selected=bool(contract)), speed_mps=6.5, n_side=1,
                u_issued=dict(throttle=0., brake=1. if contract else 0., steer=0.))


def test_historical_counts_only_selected_ticks_without_inventing_gaps(tmp_path):
    _write_trace(tmp_path, "VAD_V6_full", [
        _step(0), _step(1, "yield/dv2.5"), _step(2, "stop_before"), _step(3)])
    output = tmp_path / "audit.json"
    audit.main(["--telemetry-dir", str(tmp_path), "--out-json", str(output)])
    report = json.loads(output.read_text())
    assert report["selected_preparations"] == report["insufficient_observation_support"] == 2
    assert report["negative_poststop"] == report["revised_before_conflict"] == 0
    assert [r["step"] for r in report["preparations"]] == [1, 2]
    for row in report["preparations"]:
        assert row["status"] == "insufficient_observation_support"
        assert row["clearance"] is row["emergency_reference"] is None
        assert row["revised_before_conflict"] is None


@pytest.mark.parametrize("snapshot", [True, False])
def test_recorded_revision_and_matched_emergency_reference(tmp_path, snapshot):
    obs, action = audit.turn23_probe()
    row = _step(0, action.action_id)
    row.update(speed_mps=obs.ego.speed_mps, u_issued=action.command.to_dict())
    if snapshot:
        row["obs_snapshot"] = obs.to_dict()
    else:
        row.update(ego=obs.ego.to_dict(), tracks=[t.to_dict() for t in obs.tracks])
    _write_trace(tmp_path, "VAD_V6_full", [row, _step(1)])
    reference = dict(_step(0), selected_action_id="a_stop", emergency_active=True,
                     u_issued=dict(throttle=0., brake=1., steer=0.))
    _write_trace(tmp_path, "VAD_V6_emg", [reference])
    report = audit.audit_telemetry_directory(tmp_path)
    assert report["selected_preparations"] == report["negative_poststop"] == 1
    assert report["revised_before_conflict"] == 1
    preparation, = report["preparations"]
    assert preparation["clearance"]["min_poststop_obb_gap_m"] == pytest.approx(-2.314, abs=.001)
    emergency = preparation["emergency_reference"]
    assert emergency["emergency_active"] and emergency["selected_action_id"] == "a_stop"
    assert emergency["clearance"] is None


def test_revision_at_conflict_is_too_late_and_short_trace_is_unknown(tmp_path):
    obs, action = audit.turn23_probe()
    rows = [_step(i, action.action_id) for i in range(50)] + [_step(50)]
    rows[0]["obs_snapshot"] = obs.to_dict()
    # The first weak-plant minimum occurs at 2.50 s without delay and 2.55 s
    # with one tick of delay. The change at 2.50 s precedes only the latter.
    _write_trace(tmp_path, "VAD_V6_full", rows)
    _write_trace(tmp_path, "B0_V6_full", rows[:1])
    report = audit.audit_telemetry_directory(tmp_path)
    short, first = report["preparations"][:2]
    assert short["arm_name"] == "B0_V6_full" and short["revised_before_conflict"] is None
    revisions = {r["delay_ticks"]: r["revised_before_conflict"]
                 for r in first["clearance"]["per_delay_plant"] if r["negative_poststop"]}
    assert revisions == {0: False, 1: True}
    assert first["revised_before_conflict"] is True
