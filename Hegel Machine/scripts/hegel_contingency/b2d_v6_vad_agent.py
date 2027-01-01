"""In-process Bench2Drive sensor agent for native VAD and the V6 shield.

An injected replay backend implements the same infer(readings, ns, steer)
interface as the Zoo backend. Each policy owns its ten-command steering
history and both PID windows, including during paired shadow replay.
"""
from collections import Counter
import math
from numbers import Integral
import os
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from b2d_vad_agent import (
    AutonomousAgent, HegelB2DVadAgent, Track, _BOX_FIELDS, _DEFAULT_SCORE,
    _MAP_FIELDS, _SENSOR_IDS, _TICK_NS, _ZooBackend, _lane_geometry, _numeric,
    _sensor_readings, _threshold, _write_json, carla,
)
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.ipc_protocol import decode_msg
from hegel_contingency.track_n_vad import (
    VadContingencyAdapter, select_vad_command_index, vad_xy_to_carla_local,
    validate_vad_observation,
)
from hegel_contingency.v6 import (
    OPPORTUNITY_STAGES, PREPARATION_STAGES, SCHEMA_VERSION, EgoStateV6, MapPolylineV6, ObservationV6,
    V6Controller, VadNativePreviewer, vad_detections_to_tracks_v6,
)
from hegel_contingency.v6.execution_receipt import contract_mapping
from hegel_contingency.v6.observations import VAD_LIDAR_TO_EGO_X_M, _VAD_CLASSES


def get_entry_point():
    return "HegelB2DV6VadAgent"


_BASELINES = {"VAD": "base", "VAD_DISABLED": "disabled_wrapper"}
_MODES = {"VAD_V6_" + m: m for m in (
    "emg", "viscap", "geom", "full", "full_fixed_delay", "full_shuffled",
    "full_sep", "geom_sep", "full_sep_fixed_delay", "full_sep_shuffled",
    "full_v62", "full_v62_no_clear", "full_v62_wlf_gate")}
_OPPORTUNITY_FLAGS = OPPORTUNITY_STAGES + PREPARATION_STAGES
_CONTROL_FIELDS = ("throttle", "brake", "steer")


def _pedals(control):
    if isinstance(control, dict):
        return {k: float(control[k]) for k in _CONTROL_FIELDS}
    return {k: float(getattr(control, k)) for k in _CONTROL_FIELDS}


def _new_policy(mode, adapter_mode="contingency"):
    adapter = VadContingencyAdapter(mode=adapter_mode)
    if carla is not None:
        # Round-trip all policies through the same native float32 setters.
        adapter.agent.prev_control = carla.VehicleControl(throttle=0., brake=0., steer=0.)
    if adapter_mode != "contingency":
        return adapter, None
    if not isinstance(mode, str) or not mode.strip():
        raise ValueError("expected a non-empty V6 controller mode")
    return adapter, V6Controller(mode=mode, previewer=VadNativePreviewer(adapter))


def execution_row(receipt, applied):
    """Shared B2D-S/N control evidence, checked after native conversion."""
    actual = _pedals(applied)
    if receipt is None:
        # Comparator arms apply their own native command without a shield.
        chain = dict.fromkeys(_OPPORTUNITY_FLAGS, False)
        chain.update(first_rejection_stage="bypassed", vop_t=0., delta_a_max=0.,
                     active_loci_count=0)
        row = dict(u_base=actual, u_verified=actual, u_issued=actual, u_feedback=actual,
                   overlay_override=False, selected_action_id="a_base", shield_ms=0.,
                   shield_status="BYPASSED", progress_state="BASE", opportunity_chain=chain,
                   first_rejection_reason_by_candidate={}, candidate_contract_ids=[])
    else:
        row = receipt.to_dict()
        row["receipt_digest"] = receipt.digest
        chain = row["opportunity_chain"]
    if not (actual == row["u_verified"] == row["u_issued"] == row["u_feedback"]
            and row["overlay_override"] == (actual != row["u_base"])):
        raise AssertionError("B2D control differs from the recorded command")

    contract, mapped = contract_mapping(row["selected_action_id"], row["candidate_contract_ids"], chain)
    status = row["shield_status"]
    emergency = (status == "NO_JOINT_FEASIBLE_ACTION"
                 or (status == "SHIELD_MODULATED" and not chain["selected"]))
    if contract and (emergency or contract in row["first_rejection_reason_by_candidate"]):
        raise AssertionError("a rejected contract cannot be issued as prevention")
    if contract:
        reason = "preventive_contract:" + contract
    elif emergency:
        reason = "visible_emergency"
    else:
        reason = "verified_pulse" if status == "VERIFIED_PULSE" else "base"
    # u_applied is the returned command. The sensor agent has no actuator readback.
    row.update(u_applied=actual, u_observed_applied=None, feedback_ok=True, contract_mapped=mapped,
               arbitration_reason=reason, emergency_active=emergency,
               trigger_activate=bool(chain["proposed"]), selected_contract_id=contract,
               phase="PREPARING" if contract else "EMERGENCY" if emergency else "BASE")
    return row


def telemetry_summary(rows):
    """Aggregate evaluator counters from the same evidence as the step audit."""
    n = len(rows)
    plans = sorted(r["plan_ms"] for r in rows)
    overrides = sum(r["overlay_override"] for r in rows)
    emergencies = sum(r["emergency_active"] for r in rows)
    triggers = sum(r["trigger_activate"] for r in rows)
    preventive = [r for r in rows if r["selected_contract_id"] is not None]
    chains = [r["opportunity_chain"] for r in rows]
    summary = dict(
        total_steps=n, override_steps=overrides, override_rate=overrides / n if n else 0.,
        emergency_steps=emergencies, emergency_active_steps=emergencies,
        emergency_rate=emergencies / n if n else 0., preventive_steps=len(preventive),
        preventive_override_steps=sum(r["overlay_override"] for r in preventive),
        trigger_activate_steps=triggers, trigger_rate=triggers / n if n else 0.,
        unmapped_contract_steps=sum(not r["contract_mapped"] for r in rows),
        feedback_failures=sum(not r["feedback_ok"] for r in rows),
        shield_status_counts=dict(Counter(r["shield_status"] for r in rows)),
        opportunity_chain={k: sum(c[k] is True for c in chains) for k in _OPPORTUNITY_FLAGS},
        first_rejection_stage_counts=dict(Counter(
            c["first_rejection_stage"] for c in chains if c["first_rejection_stage"])),
        p95_plan_ms=plans[math.ceil(.95 * n) - 1] if n else None)
    for key in ("plan_ms", "step_ms", "speed_mps"):
        summary["mean_" + key] = math.fsum(r[key] for r in rows) / n if n else None
    for key in ("vop_t", "delta_a_max", "active_loci_count"):
        summary["mean_" + key] = math.fsum(c[key] for c in chains) / n if n else None
    return summary


PERCEPTION_ADAPTER_VERSION = "vad-pts-bbox-sensor-only/4"
# Limit support to the three lane labels accepted by the frozen lane fit.
# Treat broken paint as a divider and solid/double solid as boundaries.
_MAP_CLASSES = ("divider", "boundary", "boundary")
PERCEPTION_ADAPTER_SPEC = dict(
    version=PERCEPTION_ADAPTER_VERSION, schema=SCHEMA_VERSION,
    perception_score_threshold=_DEFAULT_SCORE, classes=_VAD_CLASSES, map_classes=_MAP_CLASSES,
    axes="forward,right", lidar_to_ego_x_m=VAD_LIDAR_TO_EGO_X_M,
    lane_fit="bracketing lines in signed ego coordinates",
    detections="vad_detections_to_tracks_v6", age="oldest input at 20 Hz")


def perception_adapter_digest(perception_score_threshold=_DEFAULT_SCORE):
    return canonical_digest(dict(PERCEPTION_ADAPTER_SPEC,
                                 perception_score_threshold=_threshold(perception_score_threshold)))


def _map_geometry(detections, threshold, age):
    points, scores, labels = (
        _numeric(detections[k]) if detections.get(k) is not None else None
        for k in _MAP_FIELDS)
    # B2D_VAD_Dataset.get_map_info projects lane points into LiDAR coordinates.
    # Centre the forward axis before fitting lanes and exporting polylines.
    if points is not None and points.ndim == 3 and points.shape[2] >= 2:
        points = points[:, :, :2].astype(float)
        points[:, :, 1] += VAD_LIDAR_TO_EGO_X_M
    width, offset, _, valid = _lane_geometry(points, scores, labels, threshold)
    lines = []
    if points is not None and scores is not None and labels is not None:
        for i in np.flatnonzero((scores >= threshold) & (scores <= 1.)):
            label = labels[i]
            if label not in range(len(_MAP_CLASSES)):
                continue
            xy = points[i]
            if len(xy) >= 2 and np.isfinite(xy).all():
                lines.append(MapPolylineV6(vad_xy_to_carla_local(xy),
                                           _MAP_CLASSES[int(label)], scores[i], age))
    return width, offset, valid, tuple(lines)


class HegelB2DV6VadAgent(AutonomousAgent):
    # Keep sensor order, calibration, resolutions and periods identical.
    sensors = HegelB2DVadAgent.sensors

    def setup(self, path_to_conf_file, *, vad_backend=None):
        self.track = Track.SENSORS
        self._destroyed = False
        self.origin_time = self.origin_frame = None
        self.last_receipt = self.last_observation = None
        self.step = -1
        self.telemetry_steps = []
        self.telemetry_path = None
        self.metric_paths = set()
        self.metrics = {}
        parts = str(path_to_conf_file).split("+")
        self.save_name = parts[-1] if len(parts) > 1 else time.strftime("%Y%m%d_%H%M%S")
        if not self.save_name or self.save_name in (".", "..") or Path(self.save_name).name != self.save_name:
            raise ValueError("invalid Bench2Drive save_name")
        config = decode_msg(Path(parts[0]).read_text(encoding="utf-8"))
        self.config_digest = canonical_digest(config)
        self.arm = config["arm"]
        if self.arm not in _BASELINES and self.arm not in _MODES:
            raise ValueError("unknown B2D-N arm")
        if self.arm in _BASELINES and "effective_controller_mode" in config:
            raise ValueError("baseline VAD cannot set effective_controller_mode")
        self.threshold = _threshold(config.get("perception_score_threshold", _DEFAULT_SCORE))
        mode = config.get("effective_controller_mode", _MODES.get(self.arm))
        adapter_mode = _BASELINES.get(self.arm, "contingency")
        self.adapter, self.controller = _new_policy(mode, adapter_mode)
        self.previewer = None if self.controller is None else self.controller.previewer
        self.controller_binding = None if self.controller is None else self.controller.binding_metadata()

        shadow_modes = config.get("shadow_modes", ())
        if not isinstance(shadow_modes, (list, tuple)):
            raise ValueError("shadow_modes must be a list of V6 controller modes")
        self._shadows = {}
        self._ref_shadow_adapter = self._ref_shadow_controller = None
        self._ref_replay_exact = True
        if shadow_modes:
            self._ref_shadow_adapter, self._ref_shadow_controller = _new_policy(mode, adapter_mode)
            for shadow_mode in shadow_modes:
                adapter, controller = _new_policy(shadow_mode)
                if shadow_mode in self._shadows:
                    raise ValueError("duplicate mode in shadow_modes")
                witness = dict(
                    mode=shadow_mode, reference_arm=self.arm, ticks_checked=0, diverged=False,
                    first_div_step=None, decision_frame=None, u_ref=None, u_shadow=None,
                    shadow_action_id=None, shadow_shield_status=None, shadow_selected_contract_id=None,
                    controller_binding=controller.binding_metadata())
                self._shadows[shadow_mode] = adapter, controller, witness
        if config.get("telemetry_dir"):
            directory = Path(config["telemetry_dir"])
            self.telemetry_path = directory / (self.save_name + "_telemetry.json")
            self.metric_paths.add(directory / self.save_name / "metric_info.json")
        if os.environ.get("SAVE_PATH"):
            self.metric_paths.add(Path(os.environ["SAVE_PATH"]) / self.save_name / "metric_info.json")
        if vad_backend is None:
            vad_backend = getattr(self, "vad_backend", None)
        if vad_backend is None:
            for field in ("vad_config_path", "vad_ckpt_path", "bench2drive_zoo_root"):
                if not config.get(field):
                    raise ValueError("live VAD requires " + field)
            vad_backend = _ZooBackend(config)
        self.vad_backend = vad_backend

    def _epochs(self, input_data, timestamp):
        # Anchor GameTime to the first synchronous sensor packet. Attribute
        # fused detections to the oldest contributing measurement.
        frames = [int(v[0]) for v in (input_data[k] for k in _SENSOR_IDS)
                  if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], Integral)]
        if self.origin_time is None:
            self.origin_time, self.origin_frame = timestamp, max(frames, default=0)
        tick = round((timestamp - self.origin_time) * 20)
        decision = self.origin_frame + tick
        capture = min(frames, default=decision)
        if capture < 0 or max(frames, default=decision) > decision:
            raise ValueError("invalid VAD sensor epoch")
        return tick * _TICK_NS, decision, capture, (decision - capture) * .05

    def _plan(self, sensors, result, epochs, adapter, controller):
        """Advance one policy from the shared inference and its own applied history."""
        ns, decision, capture, age = epochs
        command = result["command_near"]
        select_vad_command_index(command)
        inputs = dict(sensors, timestamp_ns=ns, command_near=int(command),
                      local_command_xy=_numeric(result["local_command_xy"]),
                      ego_fut_preds=_numeric(result["ego_fut_preds"]))
        trajectory, speed, target = validate_vad_observation(inputs)
        # The accumulated ego displacements already start at the native origin.
        points = vad_xy_to_carla_local(trajectory)
        route = points[points[:, 0] > 0.]
        if not len(route):
            route = (vad_xy_to_carla_local(target),)
        detections = result["pts_bbox"]
        tracks, cones = vad_detections_to_tracks_v6(
            *(_numeric(detections[k]) for k in _BOX_FIELDS),
            score_threshold=self.threshold, observation_age_s=age)
        width, offset, valid, lines = _map_geometry(detections, self.threshold, age)
        imu = sensors["IMU"]
        ego = EgoStateV6(speed_mps=speed, accel_mps2=imu[0], yaw_rate_radps=imu[5],
                         steer_actual=adapter.prev_control.steer, lane_width_m=width,
                         left_boundary_m=-width / 2. - offset, right_boundary_m=width / 2. - offset,
                         geometry_source="perception", geometry_valid=valid)
        history = tuple((c.throttle, c.brake, c.steer) for c in adapter.prev_control_cache)
        memory = adapter.controller_memory_digest
        if controller is None:
            proposal = adapter.propose(inputs)
            base = (proposal.throttle, proposal.brake, proposal.steer)
        else:
            previewer = controller.previewer
            previewer.trajectory_dtype = trajectory.dtype
            previewer.target_vad_xy = target
            base = previewer.preview_base(points, speed)
        obs = ObservationV6(
            capture_frame=capture, decision_frame=decision, decision_ns=ns, measurement_age_s=age,
            ego=ego, applied_command_history=history, native_trajectory_xy=points, native_command=base,
            native_controller_state_digest=memory, tracks=tracks, map_polylines=lines,
            route_waypoints_local=route)
        if controller is None:
            adapter.apply_feedback(proposal)
            receipt = None
        else:
            receipt = controller.step(obs)
        return obs, receipt, cones

    def _advance_shadows(self, sensors, result, epochs, control):
        ref = self._ref_shadow_adapter
        self._plan(sensors, result, epochs, ref, self._ref_shadow_controller)
        u_ref = _pedals(control)
        if (_pedals(ref.prev_control) != u_ref
                or ref.controller_memory_digest != self.adapter.controller_memory_digest):
            self._ref_replay_exact = False

        for adapter, controller, witness in self._shadows.values():
            # Once commands differ the next sensor packet belongs only to the reference.
            if witness["diverged"]:
                continue
            obs, receipt, _ = self._plan(sensors, result, epochs, adapter, controller)
            witness["ticks_checked"] += 1
            u_shadow = _pedals(adapter.prev_control)
            if u_shadow != u_ref:
                row = execution_row(receipt, adapter.prev_control)
                witness.update(diverged=True, first_div_step=self.step, decision_frame=obs.decision_frame,
                               u_ref=u_ref, u_shadow=u_shadow, shadow_action_id=row["selected_action_id"],
                               shadow_shield_status=row["shield_status"],
                               shadow_selected_contract_id=row["selected_contract_id"])

    def run_step(self, input_data, timestamp):
        start = time.perf_counter()
        sensors = _sensor_readings(input_data)
        epochs = self._epochs(input_data, timestamp)
        if isinstance(self.vad_backend, _ZooBackend) and self.vad_backend.planner is None:
            self.vad_backend.set_route(self._global_plan, self._global_plan_world_coord[0][0].location)
        feature = self.adapter.ego_lcf_feat_8
        infer_start = time.perf_counter()
        result = self.vad_backend.infer(sensors, epochs[0], feature)
        plan_start = time.perf_counter()
        self.last_observation, self.last_receipt, cones = self._plan(
            sensors, result, epochs, self.adapter, self.controller)
        plan_ms = (time.perf_counter() - plan_start) * 1000.
        self.step += 1
        control = self.adapter.prev_control
        row = execution_row(self.last_receipt, control)
        feedback = self.adapter.last_receipt
        if (_pedals(feedback.u_base) != row["u_base"] or _pedals(feedback.u_applied) != row["u_applied"]
                or feedback.u_selected != feedback.u_applied):
            raise AssertionError("VAD PID feedback disagrees with issued command")
        if self._shadows:
            self._advance_shadows(sensors, result, epochs, control)
        row.update(plan_ms=plan_ms, vad_infer_ms=(plan_start - infer_start) * 1000.,
                   ego_lcf_feat_8=feature, n_traffic_cone_raw=cones, trace_digest=feedback.trace_digest)
        self._log(row)
        row["step_ms"] = (time.perf_counter() - start) * 1000.
        self.telemetry_steps.append(row)
        if self.step % 100 == 0:
            self._flush()
        return control

    def _log(self, row):
        obs = self.last_observation
        row.update(step=self.step, decision_ns=obs.decision_ns, decision_frame=obs.decision_frame,
                   capture_frame=obs.capture_frame, measurement_age_s=obs.measurement_age_s,
                   speed_mps=obs.ego.speed_mps, map_geometry_valid=obs.ego.geometry_valid,
                   n_front=sum(t.center_xy[0] > 0. for t in obs.tracks),
                   n_rear=sum(t.center_xy[0] < 0. for t in obs.tracks),
                   n_side=sum(-4.5 <= t.center_xy[0] <= 6. and 1.2 < abs(t.center_xy[1]) <= 5.5
                              for t in obs.tracks),
                   n_occluder=sum(t.occluder_capable for t in obs.tracks))
        if self.metric_paths:
            self.metrics[self.step] = self.get_metric_info()

    def _flush(self):
        for path in self.metric_paths:
            _write_json(path, self.metrics)
        if self.telemetry_path:
            rows = self.telemetry_steps
            summary = telemetry_summary(rows)
            for key in ("n_traffic_cone_raw", "n_front", "n_rear", "n_side", "n_occluder"):
                summary[key] = sum(r[key] for r in rows)
            summary["map_geometry_valid_steps"] = sum(r["map_geometry_valid"] for r in rows)
            summary["mean_vad_infer_ms"] = math.fsum(
                r["vad_infer_ms"] for r in rows) / len(rows) if rows else None
            data = dict(
                track="B2D-N", schema=SCHEMA_VERSION, arm_name=self.arm, save_name=self.save_name,
                config_digest=self.config_digest, worker_ack=None,
                controller_binding=self.controller_binding,
                perception_adapter_version=PERCEPTION_ADAPTER_VERSION,
                perception_adapter_digest=perception_adapter_digest(self.threshold),
                perception_score_threshold=self.threshold, summary=summary, steps=rows)
            if self._shadows:
                data["g3_shadow_witnesses"] = {
                    mode: dict(witness, ref_replay_exact=self._ref_replay_exact,
                               total_reference_steps=len(rows), episode_finalized=self._destroyed)
                    for mode, (_, _, witness) in self._shadows.items()}
            _write_json(self.telemetry_path, data)

    def destroy(self):
        try:
            self._destroyed = True
            self._flush()
        finally:
            backend, self.vad_backend = getattr(self, "vad_backend", None), None
            if hasattr(backend, "close"):
                backend.close()
