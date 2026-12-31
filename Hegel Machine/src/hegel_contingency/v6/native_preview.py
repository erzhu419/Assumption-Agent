"""Fork controller transitions and bind each verified command to one tick."""

from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite
from numbers import Real
from types import SimpleNamespace
from typing import Optional, Protocol, Tuple, runtime_checkable

import numpy as np

from .curved_path import retime_polyline_arclength
from .observations import ObservationV6, validate_observation_v6


@dataclass(frozen=True)
class ControlCommand:
    """Executable hc-ipc/2 order. V5 Command uses a different field order."""

    throttle: float
    brake: float
    steer: float

    def __post_init__(self):
        for name, low in (("throttle", 0.), ("brake", 0.), ("steer", -1.)):
            value = getattr(self, name)
            if not isinstance(value, Real) or isinstance(value, bool) or not isfinite(value):
                raise ValueError("expected a finite control")
            object.__setattr__(self, name, min(max(float(value), low), 1.))

    def as_tuple(self):
        return self.throttle, self.brake, self.steer

    def to_dict(self):
        return dict(throttle=self.throttle, brake=self.brake, steer=self.steer)

    @classmethod
    def from_dict(cls, data):
        return cls(**data)


@dataclass(frozen=True)
class CandidateAction:
    action_id: str
    command: ControlCommand
    target_speed_mps: Optional[float] = None

    def __post_init__(self):
        speed = self.target_speed_mps
        if (not isinstance(self.action_id, str) or not self.action_id.strip()
                or not isinstance(self.command, ControlCommand)
                or (speed is not None and (not isfinite(speed) or speed < 0.))):
            raise ValueError("invalid candidate action")


@runtime_checkable
class NativePreviewer(Protocol):
    u_feedback: Optional[ControlCommand]

    def preview(self, obs: ObservationV6, *, v_cap=1.0,
                preventive=()) -> Tuple[CandidateAction, ...]: ...

    def commit(self, selected_candidate: CandidateAction) -> ControlCommand: ...


_DECEL = {"a_soft": 1.5, "a_medium": 3., "a_firm": 4.5, "a_stop": 6.}
_RESERVED = frozenset(_DECEL).union(("a_base", "a_coast", "a_creep"))


def _direct_bank(obs, v_cap):
    base = ControlCommand(*obs.native_command)
    yield CandidateAction("a_base", base)
    yield CandidateAction("a_coast", ControlCommand(0., 0., base.steer))
    for name, decel in _DECEL.items():
        # Nominal gain for mapping pedals only. The rollout checks both plants.
        yield CandidateAction(name, ControlCommand(0., decel / 6., base.steer))
    if base.throttle <= 0. or base.brake != 0.:
        return
    target = min(1., v_cap)
    if obs.native_trajectory_xy is not None and len(obs.native_trajectory_xy) >= 2:
        # VAD averages the future pairs, excluding the ego-to-first segment.
        steps = np.diff(obs.native_trajectory_xy, axis=0)
        target = min(target, float(np.mean(np.hypot(steps[:, 0], steps[:, 1]))) / .5)
    if target > obs.ego.speed_mps:
        # Bound an entire pulse at 3 m/s² per unit throttle. Pending FIFO
        # effects and the executable fallback are checked by the shield.
        throttle = min(0.45, base.throttle, (target - obs.ego.speed_mps) / (3.0 * 0.20))
        yield CandidateAction("a_creep", ControlCommand(throttle, 0., base.steer), target)


class DirectControlPreviewer:
    """Track-S previews accept additional executable CandidateAction objects."""

    def __init__(self):
        self.u_feedback = None
        self._last_ns = -1
        self._last_capture = -1
        self._pending_ns = None
        self._bank = ()

    def _build(self, obs, v_cap, preventive):
        yield from _direct_bank(obs, v_cap)
        for action in preventive:
            if not isinstance(action, CandidateAction):
                raise TypeError("direct control requires executable CandidateAction objects")
            yield replace(action)  # Give even reused extras a fresh identity per tick.

    def preview(self, obs: ObservationV6, *, v_cap=1.0,
                preventive=()) -> Tuple[CandidateAction, ...]:
        if self._pending_ns is not None:
            raise ValueError("uncommitted preview")
        self._digest = validate_observation_v6(obs, self._last_ns, self._last_capture)
        if not isfinite(v_cap) or v_cap < 0:
            raise ValueError("invalid creep speed cap")
        preventive = tuple(preventive)
        for extra in preventive:
            name = getattr(extra, "action_id", getattr(extra, "contract_id", None))
            if not name or name in _RESERVED:
                raise ValueError("invalid or reserved preventive ID")
        bank = tuple(self._build(obs, v_cap, preventive))
        if len({a.action_id for a in bank}) != len(bank):
            raise ValueError("duplicate action ID")
        self._pending_capture = obs.capture_frame
        self._bank, self._pending_ns = bank, obs.decision_ns
        return bank

    def _apply(self, selected):
        return selected.command

    def commit(self, selected_candidate: CandidateAction) -> ControlCommand:
        # Object identity binds a decision to its own fork even if two
        # decisions or two saturated PID outputs compare equal.
        if self._pending_ns is None or not any(selected_candidate is a for a in self._bank):
            raise ValueError("expected an uncommitted candidate from this tick")
        feedback = self._apply(selected_candidate)
        if feedback != selected_candidate.command:
            raise AssertionError("native feedback diverged from the verified command")
        self.u_feedback = feedback
        self._last_ns = self._pending_ns
        self._last_capture = self._pending_capture
        self._pending_ns, self._bank = None, ()
        return selected_candidate.command


def _control(record):
    return ControlCommand(record.throttle, record.brake, record.steer)


def _pid_state(pid):
    return tuple((tuple(c._window), c._max, c._min)
                 for c in (pid.turn_controller, pid.speed_controller))


class VadNativePreviewer(DirectControlPreviewer):
    """Use the adapter's snapshot predictor or a bare VadPIDController.

    Pass a fresh adapter without an outstanding V5 proposal. Populate the
    observation with preview_base(...) and adapter.controller_memory_digest.
    Set target_vad_xy to the current native route target before each preview.
    When omitted, the last local route point (or final prediction) is used.
    Set trajectory_dtype=np.float32 for float32 model outputs.
    """

    def __init__(self, adapter, *, target_vad_xy=None, trajectory_dtype=np.float64):
        super().__init__()
        self.adapter = adapter if hasattr(adapter, "pidcontroller") else None
        self.pid = adapter.pidcontroller if self.adapter is not None else adapter
        self.target_vad_xy = target_vad_xy
        self.trajectory_dtype = trajectory_dtype

    def _inputs(self, trajectory_xy, speed_mps, route):
        points = np.asarray(trajectory_xy, dtype=self.trajectory_dtype)
        if points.shape != (6, 2) or points.dtype.kind != "f" or not np.isfinite(points).all():
            raise ValueError("expected six finite local VAD waypoints")
        wp = points[:, ::-1].copy()
        target = self.target_vad_xy
        if target is None:
            target = route[-1][::-1] if len(route) else wp[-1]
        return wp, speed_mps, np.asarray(target)

    def _predict(self, wp, speed, target):
        if self.adapter is not None:
            # The frozen adapter clones just the PID, preserves window dtypes,
            # and round-trips the output via the wrapped native control type.
            return self.adapter._predict(wp, speed, target)
        clone = deepcopy(self.pid)
        steer, throttle, brake, _ = clone.control_pid(wp, speed, target)
        if brake < .05 or throttle > brake:
            brake = 0.
        command = ControlCommand(min(float(throttle), .75), float(brake), float(steer))
        return command, _pid_state(clone), command.throttle >= .75

    def preview_base(self, trajectory_xy, speed_mps, route_waypoints_local=()):
        """Get the native command for an observation without creating a proposal."""
        inputs = self._inputs(trajectory_xy, speed_mps, route_waypoints_local)
        return _control(self._predict(*inputs)[0])

    def _native_roundtrip(self, command):
        if self.adapter is None or type(self.adapter.prev_control) is type(self._base):
            return command
        # Synthetic pedals also pass through the real float32 setters.
        native = type(self.adapter.prev_control)()
        native.throttle, native.brake, native.steer = command.as_tuple()
        return _control(native)

    def _build(self, obs, v_cap, preventive):
        if self.adapter is not None:
            if (self.adapter._pending is not None or obs.decision_ns <= self.adapter._last_timestamp_ns
                    or obs.native_controller_state_digest != self.adapter.controller_memory_digest):
                raise ValueError("stale VAD controller state or outstanding V5 proposal")
        wp, speed, target = self._inputs(obs.native_trajectory_xy, obs.ego.speed_mps,
                                         obs.route_waypoints_local)
        self._base, base_state, self._saturated = self._predict(wp, speed, target)
        if _control(self._base).as_tuple() != obs.native_command:
            raise ValueError("native command differs from VAD PID replay")
        self._memory = obs.native_controller_state_digest
        self._states = {}
        for action in _direct_bank(obs, v_cap):
            name, cmd = action.action_id, action.command
            state = base_state
            if name != "a_base":
                cap = action.target_speed_mps
                if name == "a_coast":
                    cap = speed
                elif name in _DECEL:
                    cap = max(0., speed - .20 * _DECEL[name])
                plan = retime_polyline_arclength(wp, v_cap=cap, frame="vad", include_origin=False)
                pid_cmd, after, _ = self._predict(plan, speed, target)
                # Retiming can move the PID aim point. Keep native steering
                # and its matching turn window on every longitudinal action.
                state = (base_state[0], after[1])
                if name in _DECEL:
                    cmd = ControlCommand(0., max(cmd.brake, pid_cmd.brake), cmd.steer)
                elif name == "a_creep":
                    if pid_cmd.brake or pid_cmd.throttle <= 0.:
                        continue
                    cmd = ControlCommand(min(cmd.throttle, pid_cmd.throttle), 0., cmd.steer)
            self._states[name] = state
            yield replace(action, command=self._native_roundtrip(cmd))
        for extra in preventive:
            if isinstance(extra, CandidateAction):
                action, state = extra, base_state
            else:
                plan = retime_polyline_arclength(wp, extra, frame="vad", include_origin=False)
                output, state, _ = self._predict(plan, speed, target)
                cmd = _control(output)
                if not extra.lateral:
                    cmd = replace(cmd, steer=self._base.steer)
                    state = (base_state[0], state[1])
                action = CandidateAction(extra.contract_id, cmd)
            self._states[action.action_id] = state
            yield replace(action, command=self._native_roundtrip(action.command))

    def _apply(self, selected):
        state = self._states[selected.action_id]
        adapter = self.adapter
        if adapter is None:
            for live, (window, high, low) in zip(
                    (self.pid.turn_controller, self.pid.speed_controller), state):
                live._window.clear()
                live._window.extend(window)
                live._max, live._min = high, low
            return selected.command
        if adapter._pending is not None or adapter.controller_memory_digest != self._memory:
            raise ValueError("VAD state changed after preview")
        # V5 propose() would re-run the legacy retimer. Bind the selected
        # snapshot to its feedback hook directly, keeping that hook as the
        # sole owner of PID windows, applied FIFO, timestamp and trace.
        chosen = replace(self._base, **selected.command.to_dict())
        decision = sha256((self._digest + selected.action_id).encode("utf8")).hexdigest()
        adapter._pending = SimpleNamespace(
            timestamp_ns=self._pending_ns, u_base=self._base, u_proposed=chosen,
            pre_step_pid_state=_pid_state(self.pid), base_pid_state_after=self._states["a_base"],
            proposed_pid_state_after=state, base_saturated=self._saturated,
            active=selected.action_id != "a_base", decision_digest=decision)
        adapter.apply_feedback(chosen, used_proposed=True)
        return _control(adapter.prev_control)
