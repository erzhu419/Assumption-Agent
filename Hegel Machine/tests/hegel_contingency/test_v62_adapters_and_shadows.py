"""Simulator-free V6.2 arm bindings and paired, first-divergence G3 evidence."""
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from hegel_contingency.canonical import canonical_digest
from hegel_contingency.v6 import V6Controller

with patch.object(sys, "path", sys.path.copy()):
    sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "scripts/hegel_contingency"),
                    str(Path(__file__).parent)]
    import b2d_state_agent as state_v5
    import b2d_v6_prospective_eval as ev
    import b2d_v6_state_agent as state
    import b2d_v6_vad_agent as vad
    from b2d_v6_release_gate import compute_g3_opportunity_ceilings
    if sys.version_info >= (3, 10):
        from test_b2d_external_eval import driver  # Existing mock raycast world.


_V62 = ("full_v62", "full_v62_no_clear", "full_v62_wlf_gate")
_FRAME = 25


def _config(root, config):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return str(path) + "+RouteScenario_42_rep0"


def _telemetry(agent, config):
    agent.destroy()
    data = json.loads(agent.telemetry_path.read_text(encoding="utf-8"))
    assert data["config_digest"] == canonical_digest(config)
    assert data["arm_name"] == config.get("arm", config.get("arm_name"))
    assert data["controller_binding"] == agent.controller_binding
    assert data["summary"]["feedback_failures"] == data["summary"]["unmapped_contract_steps"] == 0
    assert ev.validate_telemetry(data)["total_steps"] == len(agent.telemetry_steps)
    return data


@pytest.mark.skipif(sys.version_info < (3, 10), reason="The external driver fixture requires Python 3.10")
@pytest.mark.parametrize("arm,options,mode", [
    *(("B0_V6_" + mode, {}, mode) for mode in _V62),
    ("B0_V6_full", {"effective_controller_mode": "full_v62"}, "full_v62"),
    ("B0_V6_full", {}, "full"),
    ("B0", {"effective_controller_mode": None}, None),
])
def test_state_binding_and_execution(tmp_path, monkeypatch, driver, arm, options, mode):
    monkeypatch.setattr(state, "carla", state_v5.carla)
    monkeypatch.setattr(state, "CarlaDataProvider", state_v5.CarlaDataProvider)
    agent = object.__new__(state.HegelB2DV6StateAgent)
    agent.__dict__.update(driver.__dict__)
    config = dict(arm_name=arm, telemetry_dir=str(tmp_path), **options)
    agent.setup(_config(tmp_path, config))
    agent.run_step({}, 0.)
    data = _telemetry(agent, config)
    expected = None if mode is None else V6Controller(mode).binding_metadata()
    assert data["controller_binding"] == expected
    assert agent.planner.memory.tick_count == 1


class _VehicleControl:
    """Emulate the CARLA float32 setters, including assignments after construction."""

    def __init__(self, throttle=0., steer=0., brake=0.):
        self.throttle, self.steer, self.brake = throttle, steer, brake

    def __setattr__(self, name, value):
        if name in ("throttle", "steer", "brake"):
            value = float(np.float32(value))
        super().__setattr__(name, value)


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    monkeypatch.delenv("SAVE_PATH", raising=False)
    monkeypatch.setattr(vad, "carla", SimpleNamespace(VehicleControl=_VehicleControl))


@pytest.mark.parametrize("arm,mode", [
    ("B0", "full_v62"), ("VAD", "emg"), ("VAD_DISABLED", "full_v62"), ("VAD", None),
    *((arm, mode) for arm in ("B0_V6_full", "VAD_V6_full") for mode in (None, "", [], "unknown")),
])
def test_invalid_effective_modes(tmp_path, arm, mode):
    if arm.startswith("B0"):
        agent = object.__new__(state.HegelB2DV6StateAgent)
        config = dict(arm_name=arm, effective_controller_mode=mode)
        with pytest.raises(ValueError):
            agent.setup(_config(tmp_path, config))
    else:
        agent = object.__new__(vad.HegelB2DV6VadAgent)
        config = dict(arm=arm, effective_controller_mode=mode)
        with pytest.raises(ValueError):
            agent.setup(_config(tmp_path, config), vad_backend=object())


@pytest.mark.parametrize("modes", [None, "emg", {}, [None], [[]], ["emg", "bad"], ["emg", "emg"]])
def test_invalid_shadow_modes(tmp_path, modes):
    agent = object.__new__(vad.HegelB2DV6VadAgent)
    with pytest.raises(ValueError):
        agent.setup(_config(tmp_path, dict(arm="VAD", shadow_modes=modes)), vad_backend=object())


class _Replay:
    def __init__(self, events):
        self.events = events
        self.features = []

    def infer(self, sensors, timestamp_ns, steer):
        step = len(self.features)
        assert timestamp_ns == step * 50_000_000
        self.features.append(steer)
        # LiDAR coordinates (right, forward) with the origin 0.39 m behind ego.
        boxes, labels = [], []
        if self.events.get(step) == "occluded":
            boxes = [[3., 6.39, 0., 2., 5., 2., -math.pi, 0., 0.]]
            labels = [1]
        elif self.events.get(step) == "visible":
            boxes = [[0., 8.39, 0., 2., 4., 1.5, -math.pi, 0., 0.]]
            labels = [0]
        detections = dict(
            boxes_3d=boxes, labels_3d=labels, scores_3d=[.95] * len(labels),
            map_pts_3d=[[[-1.8, -4.], [-1.8, 20.]], [[1.8, -4.], [1.8, 20.]]],
            map_labels_3d=[1, 2], map_scores_3d=[.95, .95])
        return dict(ego_fut_preds=np.tile([.005, 4.125], (6, 6, 1)).astype(np.float32),
                    command_near=4, local_command_xy=[.5, 15.], pts_bbox=detections)


def _tick(agent, i):
    frame = _FRAME + i
    sensors = {name: (frame, np.zeros((3, 4, 4), np.uint8)) for name in vad._SENSOR_IDS[:6]}
    sensors.update(SPEED=(frame, {"speed": 8.}), GPS=(frame, np.zeros(3)), IMU=(frame, np.zeros(7)))
    return agent.run_step(sensors, 1000. + i * .05)


def _run(root, arm, events, ticks=12, **options):
    config = dict(arm=arm, telemetry_dir=str(root / "telemetry" / arm), **options)
    backend = _Replay(events)
    agent = object.__new__(vad.HegelB2DV6VadAgent)
    agent.get_metric_info = lambda: {}
    agent.setup(_config(root, config), vad_backend=backend)
    trace = []
    for i in range(ticks):
        control = _tick(agent, i)
        assert control is agent.adapter.prev_control
        bits = tuple(float(x).hex() for x in (control.throttle, control.brake, control.steer))
        trace.append((bits, agent.adapter.controller_memory_digest, agent.adapter.last_receipt.trace_digest))
        assert backend.features[i] == (float.fromhex(trace[i-10][0][2]) if i >= 10 else 0.)
    assert len(backend.features) == ticks
    data = _telemetry(agent, config)
    if not options.get("shadow_modes"):
        assert "g3_shadow_witnesses" not in data
    return agent, data, trace


@pytest.mark.parametrize("mode", _V62)
def test_vad_direct_binding(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(vad, "carla", None)
    _, data, _ = _run(tmp_path, "VAD_V6_" + mode, {0: "occluded"}, ticks=1)
    assert data["controller_binding"] == V6Controller(mode).binding_metadata()


def test_disabling_shadows_on_next_episode_runs_only_the_primary(tmp_path):
    agent, _, _ = _run(tmp_path, "VAD_V6_emg", {}, ticks=1, shadow_modes=["viscap"])
    config = dict(arm="VAD_DISABLED", telemetry_dir=str(tmp_path), shadow_modes=[])
    with patch.object(vad, "VadContingencyAdapter", wraps=vad.VadContingencyAdapter) as adapters:
        agent.setup(_config(tmp_path, config), vad_backend=_Replay({}))
        _tick(agent, 0)
        adapters.assert_called_once_with(mode="disabled_wrapper")
    assert agent._ref_shadow_adapter is agent._ref_shadow_controller is None
    assert "g3_shadow_witnesses" not in _telemetry(agent, config)


def test_effective_full_binding_keeps_campaign_identity(tmp_path):
    xml = tmp_path / "routes.xml"
    xml.write_text('<routes><route id="42" town="Town01"/></routes>', encoding="utf-8")
    for arm in ev.TRACK_ARMS["B2D-N"]:
        options = {}
        if arm == "VAD_V6_full":
            options = dict(effective_controller_mode="full_v62", shadow_modes=["full_v62"])
        agent, data, _ = _run(tmp_path, arm, {1: "occluded"}, ticks=3, **options)
        if options:
            assert data["controller_binding"] == V6Controller("full_v62").binding_metadata()
            assert agent._ref_shadow_controller is not agent.controller
            assert agent._ref_shadow_controller.binding_metadata() == data["controller_binding"]
            witness = data["g3_shadow_witnesses"]["full_v62"]
            assert witness["ref_replay_exact"] is True and witness["diverged"] is False
        results = tmp_path / "results" / arm
        results.mkdir(parents=True)
        record = dict(route_id="42", status="Perfect", infractions={},
                      scores=dict(score_composed=100., score_route=100., score_penalty=1.))
        (results / "route.json").write_text(json.dumps({"_checkpoint": {"records": [record]}}))
    report = ev.summarize_campaign(tmp_path, xml, B=8)
    assert report["arms"]["VAD_V6_full"]["preventive_steps"] > 0
    assert report["contrasts"]["Delta_2"]["left"] == "VAD_V6_full"


def _check_divergence(root, agent, data, mode, events, step):
    # Run the candidate independently only through the first unequal command.
    other, standalone, _ = _run(root, "VAD_V6_" + mode, events, ticks=step + 1)
    reference = data["steps"]
    candidate = standalone["steps"]
    assert [r["u_applied"] for r in reference[:step]] == [r["u_applied"] for r in candidate[:step]]
    assert reference[step]["u_applied"] != candidate[step]["u_applied"]
    witness = data["g3_shadow_witnesses"][mode]
    assert witness == dict(
        mode=mode, reference_arm=data["arm_name"], ref_replay_exact=True, ticks_checked=step + 1,
        total_reference_steps=len(reference), episode_finalized=True,
        diverged=True, first_div_step=step, decision_frame=_FRAME + step,
        u_ref=reference[step]["u_applied"], u_shadow=candidate[step]["u_applied"],
        shadow_action_id=candidate[step]["selected_action_id"],
        shadow_shield_status=candidate[step]["shield_status"],
        shadow_selected_contract_id=candidate[step]["selected_contract_id"],
        controller_binding=standalone["controller_binding"])
    # Checking PID memory catches accidental suffix replay even if counters were frozen.
    shadow = agent._shadows[mode][0]
    assert shadow.controller_memory_digest == other.adapter.controller_memory_digest
    assert agent._ref_shadow_adapter.controller_memory_digest == agent.adapter.controller_memory_digest
    return witness


def test_g3_no_divergence_requires_finalized_matching_shadow(tmp_path):
    agent = object.__new__(vad.HegelB2DV6VadAgent)
    agent.get_metric_info = lambda: {}
    config = dict(arm="VAD", telemetry_dir=str(tmp_path), shadow_modes=["full"])
    agent.setup(_config(tmp_path, config), vad_backend=_Replay({}))
    _tick(agent, 0)  # The first tick writes a checkpoint automatically.
    checkpoint = json.loads(agent.telemetry_path.read_text(encoding="utf-8"))["g3_shadow_witnesses"]["full"]
    assert checkpoint["episode_finalized"] is False and checkpoint["diverged"] is False
    assert checkpoint["ticks_checked"] == checkpoint["total_reference_steps"] == 1
    scores = {"42": {"DS": 35., "SR": 0}}
    with pytest.raises(ValueError, match="episode_finalized"):
        compute_g3_opportunity_ceilings(scores, {"42": checkpoint}, contrast_name="Full - VAD")

    _tick(agent, 1)
    full = _telemetry(agent, config)["g3_shadow_witnesses"]["full"]
    assert full["episode_finalized"] is True and full["diverged"] is False
    assert full["ticks_checked"] == full["total_reference_steps"] == 2
    assert compute_g3_opportunity_ceilings(scores, {"42": full}, contrast_name="Full - VAD")["D"] == []
    with pytest.raises(ValueError, match="ticks_checked"):
        compute_g3_opportunity_ceilings(scores, {"42": dict(full, ticks_checked=1)}, contrast_name="Full - VAD")
    with pytest.raises(ValueError, match="mode"):
        compute_g3_opportunity_ceilings(scores, {"42": full}, contrast_name="EMG - VAD")


def test_vad_occlusion_freezes_only_full_shadow(tmp_path):
    events = {2: "occluded"}
    _, _, plain = _run(tmp_path / "plain", "VAD", events)
    agent, data, paired = _run(tmp_path, "VAD", events, shadow_modes=["emg", "full_v62"])
    assert paired == plain and data["controller_binding"] is None
    assert data["summary"]["override_steps"] == 0
    full = _check_divergence(tmp_path, agent, data, "full_v62", events, 2)
    assert full["shadow_selected_contract_id"] == full["shadow_action_id"] is not None
    emg = data["g3_shadow_witnesses"]["emg"]
    assert emg["ref_replay_exact"] is True and emg["diverged"] is False
    assert emg["ticks_checked"] == len(plain)
    assert all(emg[k] is None for k in ("first_div_step", "decision_frame", "u_ref", "u_shadow",
                                        "shadow_action_id", "shadow_shield_status", "shadow_selected_contract_id"))


def test_vad_visible_emergency_first_divergence(tmp_path):
    events = {2: "visible", 5: "occluded"}
    agent, data, _ = _run(tmp_path, "VAD", events, shadow_modes=["emg", "full_v62"])
    emg = _check_divergence(tmp_path, agent, data, "emg", events, 2)
    assert emg["shadow_selected_contract_id"] is None and emg["u_shadow"]["brake"] > 0.
    assert data["g3_shadow_witnesses"]["full_v62"]["first_div_step"] == 2


def test_emg_incremental_shadow_and_g3_ceiling(tmp_path):
    events = {2: "visible", 5: "occluded"}
    _, _, plain = _run(tmp_path / "plain", "VAD_V6_emg", events)
    agent, data, paired = _run(tmp_path, "VAD_V6_emg", events, shadow_modes=["full_v62"])
    assert paired == plain and data["steps"][2]["emergency_active"]
    full = _check_divergence(tmp_path, agent, data, "full_v62", events, 5)
    assert full["shadow_selected_contract_id"] is not None
    ceiling = compute_g3_opportunity_ceilings(
        {"42": {"DS": 35., "SR": 0}}, {"42": full}, contrast_name="Full - EMG")
    assert ceiling["D"] == ["42"] and ceiling["U_DS"] == 65. and ceiling["U_SR"] == 1.


def test_reference_memory_mismatch_invalidates_even_frozen_witness(tmp_path):
    agent = object.__new__(vad.HegelB2DV6VadAgent)
    agent.get_metric_info = lambda: {}
    config = dict(arm="VAD", telemetry_dir=str(tmp_path), shadow_modes=["emg"])
    agent.setup(_config(tmp_path, config), vad_backend=_Replay({0: "visible"}))
    _tick(agent, 0)
    ref = agent._ref_shadow_adapter
    assert ref is not agent.adapter and ref.pidcontroller is not agent.adapter.pidcontroller
    ref.prev_control_cache.clear()
    for i in range(1, 11):
        assert vad._pedals(_tick(agent, i)) == vad._pedals(ref.prev_control)
    assert ref.controller_memory_digest == agent.adapter.controller_memory_digest
    witness = _telemetry(agent, config)["g3_shadow_witnesses"]["emg"]
    assert witness["ref_replay_exact"] is False and witness["ticks_checked"] == 1
    with pytest.raises(ValueError, match="inexact reference"):
        compute_g3_opportunity_ceilings({"42": {"DS": 0., "SR": 0}}, {"42": witness},
                                        contrast_name="EMG - VAD")
