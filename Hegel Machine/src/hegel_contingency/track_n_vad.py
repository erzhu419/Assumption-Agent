"""Track N at the Bench2DriveZoo VadAgent model-output / PID boundary.

Pass the sensor-derived ego_fut_preds.cpu().numpy(), route target in VAD
coordinates and speed to propose in place of the tail of VadAgent.run_step.
Call apply_feedback once after arbitration. The adapter owns PID and control
history updates, including those on the wrapped agent. Model inference and
evaluator logging stay outside this boundary.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
from numbers import Integral
from types import SimpleNamespace

import numpy as np

from .contracts import Command, Observation, first_applied_divergence
from .lattice import PreventiveContract
from .receipts import (CommandReceipt, PlannerAdapter, TickReceipt, canonical_digest,
                       verify_disabled_noop)


VAD_DT = 0.5
VAD_WAYPOINT_TIMES = tuple(i * VAD_DT for i in range(1, 7))
_HISTORY = 10
_ZERO = Command(0., 0., 0.)
_SENSORS = frozenset({
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "IMU", "GPS",
})
_PID_INPUTS = frozenset({"SPEED", "command_near", "local_command_xy",
                         "timestamp_ns", "ego_fut_preds"})


def _numeric(value, shape=None):
    a = np.asarray(value)
    if (a.dtype.kind not in "iuf" or a.dtype.metadata or (shape is not None and a.shape != shape)
            or not np.isfinite(a).all()):
        raise ValueError(f"expected finite real data of shape {shape}")
    return a


def vad_xy_to_carla_local(xy):
    """VAD (right, forward) metres to ego-local (forward, right) metres."""
    xy = _numeric(xy)
    if xy.shape[-1:] != (2,):
        raise ValueError("expected coordinate pairs")
    return xy[..., ::-1].copy()


def carla_local_to_vad_xy(xy):
    """The axis exchange is its own inverse. Neither axis changes sign."""
    return vad_xy_to_carla_local(xy)


def select_vad_command_index(near_command: int) -> int:
    """RoutePlanner LEFT, RIGHT, STRAIGHT, LANEFOLLOW, change left/right."""
    if not isinstance(near_command, Integral) or isinstance(near_command, bool):
        raise ValueError("expected an integer route command")
    command = 4 if near_command < 0 else int(near_command)
    if not 1 <= command <= 6:
        raise ValueError("invalid route command")
    return command - 1


def _waypoints(points):
    wp = _numeric(points, (6, 2))
    if wp[0, 1] < 0 or np.any(wp[1:, 1] < wp[:-1, 1]):
        raise ValueError("negative forward progress in cumulative VAD waypoints")
    return wp


def _floating(a):
    # Keep the model's precision but prevent integer sums and differences wrapping.
    return a.astype(np.float64) if a.dtype.kind in "iu" else a


def select_vad_trajectory(ego_fut_preds, near_command: int) -> np.ndarray:
    """Accumulate the six displacement sequences before choosing a route."""
    index = select_vad_command_index(near_command)
    steps = _numeric(ego_fut_preds, (6, 6, 2))
    if np.any(steps[..., 1] < 0):
        raise ValueError("negative forward displacement")
    with np.errstate(over="ignore", invalid="ignore"):
        plans = np.cumsum(_floating(steps), axis=1)
    if not np.isfinite(plans).all():
        raise ValueError("nonfinite cumulative predictions")
    return _waypoints(plans[index])


def vad_desired_speed(waypoints):
    """Five adjacent pairs, excluding ego to wp_1. Keep upstream accumulation order."""
    return _desired_speed(_floating(_waypoints(waypoints)))


def _desired_speed(wp):
    speed = 0
    for i in range(5):
        speed += np.linalg.norm(wp[i + 1] - wp[i]) * 2.0 / 5
    if not np.isfinite(speed):
        raise ValueError("nonfinite desired speed")
    return speed


def modulate_vad_trajectory(selected_traj, contract: PreventiveContract | None = None, *,
                            delta_v=None, lateral=None, duration_fraction=None) -> np.ndarray:
    """Apply a speed reduction (m/s) and rightward offset (m) before PID.

    The quintic reaches its target at duration_fraction of the 3 s horizon.
    Integrate the speed change over each interval, capping the loss at that
    interval's forward displacement so a stop cannot turn into a reversal.
    """
    wp = _waypoints(selected_traj)
    if contract is None:
        contract = PreventiveContract("vad", 0. if delta_v is None else delta_v,
                                      0. if lateral is None else lateral,
                                      1. if duration_fraction is None else duration_fraction)
    elif not isinstance(contract, PreventiveContract) or any(
            v is not None for v in (delta_v, lateral, duration_fraction)):
        raise ValueError("supply a PreventiveContract or individual parameters")
    if contract.delta_v == 0 and contract.lateral == 0:
        return wp

    result = wp.astype(np.float64)
    t = np.asarray(VAD_WAYPOINT_TIMES)
    duration = t[-1] * contract.duration_fraction
    u = np.minimum(t, duration) / duration
    if contract.delta_v:
        # Primitive of 10u^3 - 15u^4 + 6u^5, then hold the final reduction.
        integral = duration * u**4 * (2.5 + u * (-3 + u)) + np.maximum(t - duration, 0.)
        loss = contract.delta_v * np.diff(integral, prepend=0.)
        steps = np.diff(result[:, 1], prepend=0.)
        result[:, 1] = np.cumsum(np.maximum(steps - loss, 0.))
    result[:, 0] += contract.lateral * u**3 * (10 + u * (-15 + 6*u))
    return _waypoints(result)


class _PID:
    def __init__(self, kp, ki, kd, n):
        self._K_P, self._K_I, self._K_D = kp, ki, kd
        self._window = deque([0] * n, maxlen=n)
        self._max = self._min = 0.

    def step(self, error):
        self._window.append(error)
        self._max = max(self._max, abs(error))
        self._min = -abs(self._max)
        integral = derivative = 0.
        if len(self._window) >= 2:
            integral = np.mean(self._window)
            derivative = self._window[-1] - self._window[-2]
        return self._K_P * error + self._K_I * integral + self._K_D * derivative


def _angle(xy):
    return np.degrees(np.pi / 2 - np.arctan2(xy[1], xy[0])) / 90


def _speed(value):
    speed = _numeric(value, ())[()]
    if speed < 0:
        raise ValueError("negative speedometer reading")
    return speed


class VadPIDController:
    """NumPy counterpart of Bench2DriveZoo team_code.pid_controller.PIDController."""

    def __init__(self, turn_KP=.75, turn_KI=.75, turn_KD=.3, turn_n=40,
                 speed_KP=5., speed_KI=.5, speed_KD=1., speed_n=40,
                 max_throttle=.75, brake_speed=.4, brake_ratio=1.1, clip_delta=.25,
                 aim_dist=4., angle_thresh=.3, dist_thresh=10):
        self.turn_controller = _PID(turn_KP, turn_KI, turn_KD, turn_n)
        self.speed_controller = _PID(speed_KP, speed_KI, speed_KD, speed_n)
        self.max_throttle = max_throttle
        self.brake_speed, self.brake_ratio = brake_speed, brake_ratio
        self.clip_delta = clip_delta
        self.aim_dist, self.angle_thresh, self.dist_thresh = aim_dist, angle_thresh, dist_thresh

    def control_pid(self, waypoints, speed, target):
        wp = _floating(_waypoints(waypoints))
        speed = _speed(speed)
        target = _numeric(target, (2,))
        desired = _desired_speed(wp)
        best_norm, aim = 1e5, wp[0]
        for i in range(5):
            norm = np.linalg.norm((wp[i + 1] + wp[i]) / 2.0)
            if abs(self.aim_dist - best_norm) > abs(self.aim_dist - norm):
                best_norm, aim = norm, wp[i]

        angle = _angle(aim)
        angle_last = _angle(wp[-1] - wp[-2])
        angle_target = _angle(target)
        use_target = (abs(angle_target) < abs(angle) or
                      (abs(angle_target - angle_last) > self.angle_thresh
                       and target[1] < self.dist_thresh))
        angle_final = angle_target if use_target else angle
        steer = np.clip(self.turn_controller.step(angle_final), -1., 1.)
        brake = (desired == 0. or desired < self.brake_speed
                 or speed / desired > self.brake_ratio)
        delta = np.clip(desired - speed, 0., self.clip_delta)
        throttle = np.clip(self.speed_controller.step(delta), 0., self.max_throttle)
        if brake:
            throttle = 0.
        metadata = {
            "speed": float(speed), "steer": float(steer), "throttle": float(throttle),
            "brake": float(brake), "desired_speed": float(desired), "delta": float(delta),
            "aim": tuple(aim.astype(np.float64)), "target": tuple(target.astype(np.float64)),
            "angle": float(angle), "angle_last": float(angle_last),
            "angle_target": float(angle_target), "angle_final": float(angle_final),
            **{f"wp_{i+1}": tuple(wp[i].astype(np.float64)) for i in range(4)},
        }
        return steer, throttle, brake, metadata


def postprocess_vad_control(steer, throttle, brake) -> Command:
    """VadAgent.run_step resolves the brake deadband and conflict before clipping."""
    if brake < .05 or throttle > brake:
        brake = 0.
    return Command(float(np.clip(float(throttle), 0., .75)),
                   float(np.clip(float(steer), -1., 1.)),
                   float(np.clip(float(brake), 0., 1.)))


def _payload(value):
    # Leaderboard sensors supply (frame, reading). Only a numeric frame can
    # be discarded. Never skip over unvalidated nested metadata.
    if (isinstance(value, (tuple, list)) and len(value) == 2
            and isinstance(value[0], Integral)):
        return value[1]
    return value


def validate_vad_observation(obs: Mapping):
    """Return the three PID inputs from the closed, timestamped sensor schema.

    Camera, GPS and IMU readings are numeric arrays. The one permitted nested
    mapping is the speedometer's {"speed": scalar}. This also excludes hidden
    keys in sequences, object arrays, structured dtypes and extra metadata.
    """
    if not isinstance(obs, Mapping) or not _PID_INPUTS <= obs.keys() <= _PID_INPUTS | _SENSORS:
        raise ValueError("missing or undeclared VAD observation field")
    timestamp = obs["timestamp_ns"]
    if not isinstance(timestamp, Integral) or isinstance(timestamp, bool) or timestamp < 0:
        raise ValueError("expected nonnegative integer nanoseconds")
    for name in _SENSORS.intersection(obs):
        reading = np.asarray(_payload(obs[name]))
        if reading.dtype.kind not in "iuf" or reading.dtype.metadata:
            raise ValueError(f"unexpected {name} sensor payload")
    speed = _payload(obs["SPEED"])
    if isinstance(speed, Mapping):
        if set(speed) != {"speed"}:
            raise ValueError("unexpected speedometer fields")
        speed = speed["speed"]
    return (select_vad_trajectory(obs["ego_fut_preds"], obs["command_near"]),
            _speed(speed), _numeric(obs["local_command_xy"], (2,)))


def _command(control) -> Command:
    if type(control) is Command:
        return control
    return Command(float(control.throttle), float(control.steer), float(control.brake),
                   getattr(control, "hand_brake", False), getattr(control, "reverse", False),
                   getattr(control, "manual_gear_shift", False), getattr(control, "gear", 0))


def _native_control(template, command):
    """Construct a fresh VehicleControl without importing the simulator."""
    if type(template) is Command:
        return command
    control = type(template)()
    for name, value in asdict(command).items():
        if hasattr(template, name) or hasattr(control, "__dict__"):
            setattr(control, name, value)
    return control


def _window_state(pid):
    # NumPy's mean and derivative can change when the last float64 error
    # ages out of a float32 window, even when the numeric values are equal.
    return [(np.asarray(v).dtype.str, float(v)) for v in pid._window]


@dataclass(frozen=True, slots=True)
class _Proposal:
    u_base: Command
    u_proposed: Command
    pid_after: object
    active: bool
    decision_digest: str


class VadContingencyAdapter(PlannerAdapter):
    """Two-stage adapter for a set-up VadAgent or a standalone NumPy controller.

    propose returns the proposed Command. An external arbiter can choose
    pending_base or another command, then report u_selected along with the
    executed u_applied. Only an executed trajectory-PID output advances PID.
    """

    def __init__(self, agent=None, *, mode="contingency"):
        if mode not in ("base", "disabled_wrapper", "contingency"):
            raise ValueError("unknown VAD mode")
        self.mode = mode
        if agent is None:
            agent = SimpleNamespace(pidcontroller=VadPIDController(), prev_control=_ZERO,
                                    prev_control_cache=[])
        self.agent = agent
        self._pending: _Proposal | None = None
        self.last_receipt: CommandReceipt | None = None
        self.last_causal_state = None

    @property
    def pidcontroller(self):
        return self.agent.pidcontroller

    @property
    def prev_control(self):
        return self.agent.prev_control

    @property
    def prev_control_cache(self):
        return self.agent.prev_control_cache

    @property
    def ego_lcf_feat_8(self) -> float:
        """Steering feature for the next inference, ten applied ticks behind."""
        cache = self.prev_control_cache
        return float(cache[0].steer) if len(cache) == _HISTORY else 0.

    @property
    def pending_base(self) -> Command:
        if self._pending is None:
            raise ValueError("no outstanding proposal")
        return self._pending.u_base

    @property
    def controller_memory_digest(self) -> str:
        return canonical_digest({
            "turn": _window_state(self.pidcontroller.turn_controller),
            "speed": _window_state(self.pidcontroller.speed_controller),
            "prev_control": asdict(_command(self.prev_control)),
            "prev_control_cache": [asdict(_command(c)) for c in self.prev_control_cache],
        })

    def reset(self, episode_id: str) -> None:
        if type(episode_id) is not str or not episode_id.strip():
            raise ValueError("missing episode ID")
        for pid in (self.pidcontroller.turn_controller, self.pidcontroller.speed_controller):
            pid._window.clear()
            pid._window.extend([0] * pid._window.maxlen)
            pid._max = pid._min = 0.
        self.agent.prev_control = _native_control(self.prev_control, _ZERO)
        self.prev_control_cache.clear()
        self._pending = self.last_receipt = self.last_causal_state = None

    def _predict(self, wp, speed, target):
        # Clone only the tiny controller. The wrapped model stays on its device.
        pid = deepcopy(self.pidcontroller)
        steer, throttle, brake, _ = pid.control_pid(wp, speed, target)
        command = postprocess_vad_control(steer, throttle, brake)
        # Native setters may round to float32 before execution.
        return _command(_native_control(self.prev_control, command)), pid

    def propose(self, obs, contract: PreventiveContract | None = None) -> Command:
        if self._pending is not None:
            raise ValueError("missing applied feedback")
        wp, speed, target = validate_vad_observation(obs)
        if self.mode != "contingency":
            contract = None
        if contract is not None and not isinstance(contract, PreventiveContract):
            raise ValueError("expected a PreventiveContract")
        base, pid_after = self._predict(wp, speed, target)
        proposed, plan = base, wp
        active = contract is not None and (contract.delta_v != 0 or contract.lateral != 0)
        if active:
            plan = modulate_vad_trajectory(wp, contract)
            proposed, pid_after = self._predict(plan, speed, target)
        decision = canonical_digest({
            "timestamp_ns": int(obs["timestamp_ns"]), "command_near": int(obs["command_near"]),
            "speed": float(speed), "local_command_xy": target.tolist(),
            "selected_traj": wp.tolist(), "pid_traj": plan.tolist(),
            "ego_lcf_feat_8": self.ego_lcf_feat_8, "memory_before": self.controller_memory_digest,
            "contract": (contract.contract_id, float(contract.delta_v), float(contract.lateral),
                         float(contract.duration_fraction)) if active else None,
        })
        self._pending = _Proposal(base, proposed, pid_after, active, decision)
        return proposed

    def apply_feedback(self, u_applied, *, u_selected: Command | None = None,
                       arbitration_reason: str | None = None) -> CommandReceipt:
        """Record a Command or the wrapped agent's native executed VehicleControl."""
        pending = self._pending
        if type(u_applied) is type(self.prev_control):
            u_applied = _command(u_applied)
        if pending is None or type(u_applied) is not Command:
            raise ValueError("expected an outstanding proposal and applied Command")
        if u_selected is None:
            u_selected = pending.u_proposed
        if type(u_selected) is not Command:
            raise ValueError("expected a selected Command")
        if arbitration_reason is None:
            if u_applied != u_selected:
                arbitration_reason = "physical_override"
            elif u_selected != pending.u_proposed:
                arbitration_reason = "selection_override"
            else:
                arbitration_reason = "trajectory_modulation" if pending.active else "base"
        if type(arbitration_reason) is not str or not arbitration_reason.strip():
            raise ValueError("missing arbitration reason")

        control = _native_control(self.prev_control, u_applied)
        # A veto or physical override freezes both histories and extrema.
        if u_applied == pending.u_proposed:
            for name in ("turn_controller", "speed_controller"):
                live = getattr(self.pidcontroller, name)
                after = getattr(pending.pid_after, name)
                live._window.clear()
                live._window.extend(after._window)
                live._max, live._min = after._max, after._min
        self.agent.prev_control = control
        cache = self.prev_control_cache
        if len(cache) == _HISTORY:
            cache.pop(0)
        cache.append(control)
        self.last_causal_state = {"decision": pending.decision_digest,
                                  "controller_memory_digest": self.controller_memory_digest}
        self.last_receipt = CommandReceipt.create(
            pending.u_base, pending.u_proposed, u_selected, u_applied, arbitration_reason,
            "ACTIVE" if pending.active else "BYPASSED", causal_state=self.last_causal_state)
        self._pending = None
        return self.last_receipt


def _day2_replay(mode, override_tick=None):
    """Compare 45 steps against direct PID execution, including both FIFO rollovers."""
    adapter = VadContingencyAdapter(mode=mode)
    direct = VadPIDController()
    change = PreventiveContract("day2", 1., .4, .6)
    override = Command(0., -.625, .875)
    controls, trace = [], []
    for i in range(45):
        steps = np.tile([.05 * (i % 7 - 3), 2.], (6, 6, 1))
        target = np.array([6., 12.])
        speed = np.float64(3.85 + .025 * (i % 5))
        obs = dict(timestamp_ns=i * 50_000_000, SPEED=speed, command_near=4,
                   local_command_xy=target, ego_fut_preds=steps)
        expected_feature = controls[-10].steer if i >= 10 else 0.
        if adapter.ego_lcf_feat_8 != expected_feature:
            raise AssertionError(f"incorrect ego_lcf_feat[8] on tick {i}")
        before = adapter.controller_memory_digest
        contract = change if mode == "disabled_wrapper" or i == override_tick else None
        proposal = adapter.propose(obs, contract)
        if adapter.controller_memory_digest != before:
            raise AssertionError("proposal changed live state")
        if i == override_tick:
            # The independent PID skips the overridden tick entirely.
            applied = override
            if len({adapter.pending_base, proposal, applied}) != 3:
                raise AssertionError("override fixture did not distinguish the commands")
        else:
            wp = np.cumsum(steps, axis=1)[3]
            applied = postprocess_vad_control(*direct.control_pid(wp, speed, target)[:3])
            if canonical_digest(asdict(proposal)) != canonical_digest(asdict(applied)):
                raise AssertionError(f"control differs from direct PID on tick {i}")
        receipt = adapter.apply_feedback(applied)
        controls.append(applied)
        if (receipt.u_applied != applied or receipt.u_proposed != proposal
                or receipt.u_selected != proposal or adapter.prev_control != applied
                or adapter.prev_control_cache != controls[-10:]
                or adapter.pidcontroller.turn_controller._window != direct.turn_controller._window
                or adapter.pidcontroller.speed_controller._window != direct.speed_controller._window):
            raise AssertionError(f"incorrect applied history on tick {i}")
        trace.append(TickReceipt(Observation(obs["timestamp_ns"], ()), receipt,
                                 adapter.controller_memory_digest))
    return trace


def run_track_n_day2_acceptance() -> dict[str, bool]:
    """Run the six offline Day-2 checks. A replay invariant failure raises AssertionError."""
    points = np.array([[-1., 5.], [0., 4.], [2., 3.]])
    local = vad_xy_to_carla_local(points)
    steers = []
    for x in (-.25, 0., .25):
        wp = np.cumsum(np.tile([x, 2.], (6, 1)), axis=0)
        steers.append(VadPIDController().control_pid(wp, 3., [x * 10, 12.])[0])
    frames = (np.array_equal(local, points[:, ::-1])
              and np.array_equal(carla_local_to_vad_xy(local), points)
              and steers[0] < steers[1] == 0. < steers[2])

    steps = np.zeros((6, 6, 2))
    steps[:, :, 1] = np.arange(1, 7)[:, None]
    times = np.asarray(VAD_WAYPOINT_TIMES)
    spacing = (np.array_equal(times, [.5, 1., 1.5, 2., 2.5, 3.])
               and np.array_equal(select_vad_trajectory(steps, 3)[:, 1], 6 * times)
               and vad_desired_speed(select_vad_trajectory(steps, 3)) == 6.)
    commands = all(select_vad_command_index(c) == index and np.array_equal(
        select_vad_trajectory(steps, c)[:, 1], np.arange(1, 7) * (index + 1))
        for c, index in zip((-1, 1, 2, 3, 4, 5, 6), (3, 0, 1, 2, 3, 4, 5)))

    base = _day2_replay("base")
    disabled = _day2_replay("disabled_wrapper")
    verify_disabled_noop(base, disabled)
    injected = _day2_replay("contingency", override_tick=12)
    divergence = first_applied_divergence([r.as_tick() for r in base],
                                          [r.as_tick() for r in injected])

    valid = dict(timestamp_ns=0, SPEED=3., command_near=2,
                 local_command_xy=[0., 12.], ego_fut_preds=steps)
    validate_vad_observation(valid)
    for key in ("actors", "actor_list", "world", "ground_truth", "hidden_actors",
                "metric_info", "scenario_actors", "oracle_pose", "future_path"):
        for extra in ({key: []}, {"CAM_FRONT": (0, [{key: []}])}):
            try:
                validate_vad_observation({**valid, **extra})
            except ValueError:
                continue
            raise AssertionError(f"accepted privileged field {key}")
    return dict(coordinate_frame=bool(frames), waypoint_spacing=bool(spacing),
                route_commands=commands, disabled_noop=base == disabled,
                applied_feedback=divergence == 12, sensor_whitelist=True)
