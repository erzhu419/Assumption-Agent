"""Observable-state Track S for the 20 Hz integrity fixtures.

The policy sees only validated sensor arrivals and ego-local features. A step
offers a control. Only feedback seals the applied command and next PID state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import atan2, isfinite, sqrt
from typing import TextIO

from .boundary import minimum_rear_gap
from .contracts import Command, Observation, Packet
from .guard import ManeuverPhase, RecoveryStateMachine
from .ipc_protocol import SCHEMA_VERSION, decode_msg, encode_msg, validate_step
from .receipts import CommandReceipt, ContingencyExecutor, PlannerAdapter, canonical_digest


DT = 0.05
COAST = Command(0., 0., 0.)


def _clip(x: float, limit: float = 1.) -> float:
    return min(limit, max(-limit, x))


@dataclass(frozen=True, slots=True)
class TrackSConfig:
    """Fixed physical assumptions for one episode, in SI units."""
    ego_brake_mps2: float = 8.
    ego_delay_s: float = .2
    follower_brake_mps2: float = 4.
    follower_delay_s: float = 1.
    rear_buffer_m: float = 2.
    a_lat_max: float = 2.5
    defensive_offset_m: float = 0.

    def __post_init__(self):
        for key, value in asdict(self).items():
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError("invalid physical parameter: " + key)
        if (min(self.ego_brake_mps2, self.follower_brake_mps2, self.a_lat_max) <= 0
                or min(self.ego_delay_s, self.follower_delay_s, self.rear_buffer_m) < 0
                or abs(self.defensive_offset_m) > .5):
            raise ValueError("invalid braking, delay, buffer or lateral offset")


@dataclass(frozen=True, slots=True)
class TrackSObservation(Observation):
    """A timestamped packet observation with its observable features."""
    ego: dict
    visible_front_tracks: tuple[dict, ...]
    visible_rear_tracks: tuple[dict, ...]
    visible_side_tracks: tuple[dict, ...]
    route_waypoints_local: tuple[tuple[float, float], ...]
    front_cues: tuple[dict, ...]

    @classmethod
    def from_step(cls, message: dict, *, last_ns: int = -1, seen=()) -> TrackSObservation:
        validate_step(message, last_ns=last_ns, seen=seen)
        return cls(
            message["decision_ns"], tuple(Packet(**p) for p in message["packets"]),
            dict(message["ego"]), tuple(map(dict, message["visible_front_tracks"])),
            tuple(map(dict, message["visible_rear_tracks"])),
            tuple(map(dict, message["visible_side_tracks"])),
            tuple(map(tuple, message["route_waypoints_local"])),
            tuple(map(dict, message["front_cues"])),
        )


@dataclass(frozen=True, slots=True)
class PIDMemory:
    speed_integral: float = 0.
    prev_speed_error: float = 0.
    steer_integral: float = 0.
    prev_steer_error: float = 0.
    tick_count: int = 0
    last_applied: Command = COAST


def _pursuit(obs: TrackSObservation, offset_m: float = 0.) -> float:
    """Local x forward, y right. Use a 2.8 m wheelbase and 0.65 rad full lock."""
    lookahead = max(4., .8 * obs.ego["speed_mps"])
    x, y = lookahead, -obs.ego["lateral_offset_m"]
    for px, py in obs.route_waypoints_local:
        if px > 0:
            x, y = px, py
            if x >= lookahead:
                break
    y += offset_m
    return _clip(atan2(2 * 2.8 * y, x * x + y * y) / .65)


class TrackSPlanner(PlannerAdapter):
    """PlannerAdapter with a separate actuation feedback transition."""

    def __init__(self, config: TrackSConfig = TrackSConfig()):
        self.config = config
        self.memory = PIDMemory()
        self._pending = None

    def reset(self, episode_id: str) -> None:
        if type(episode_id) is not str or not episode_id.strip():
            raise ValueError("missing episode ID")
        self.memory = PIDMemory()
        self._pending = None

    @property
    def controller_memory_digest(self) -> str:
        return canonical_digest(asdict(self.memory))

    def target_speed(self, obs: TrackSObservation) -> float:
        ego = obs.ego
        v = ego["speed_mps"]
        target = min(ego["speed_limit_mps"],
                     sqrt(self.config.a_lat_max / max(abs(ego["curvature_inv_m"]), 1e-4)))
        stop = ego["red_light_stop_dist_m"]
        if stop is not None:
            target = min(target, sqrt(2 * 3. * max(0., stop - 2.)))
        for track in obs.visible_front_tracks:
            if abs(track.get("lateral_m", 0.)) > 2.:
                continue
            # IDM desired gap with 1.25 s headway and closing-speed correction.
            lead = track["speed_mps"]
            desired = 2. + max(0., 1.25 * v + v * (v - lead) / (2 * sqrt(1.5 * 3.)))
            target = min(target, max(0., lead + (track["gap_m"] - desired) / 1.25))
        return target

    def propose(self, observation: Observation) -> Command:
        if not isinstance(observation, TrackSObservation):
            raise TypeError("Track S requires the observable packet payloads")
        if self._pending is not None:
            raise ValueError("missing applied feedback")
        m = self.memory
        ego = observation.ego
        target = self.target_speed(observation)
        speed_error = target - ego["speed_mps"]
        steer_error = _pursuit(observation)
        dv = (speed_error - m.prev_speed_error) / DT if m.tick_count else 0.
        ds = (steer_error - m.prev_steer_error) / DT if m.tick_count else 0.
        accel = .95 * speed_error + .10 * m.speed_integral + .02 * dv
        if target == ego["speed_limit_mps"]:
            accel = max(-1.6, accel)  # gentle speed-limit correction
        steer = steer_error + .04 * m.steer_integral + .005 * ds
        base = Command(min(1., max(0., accel / 3.)), _clip(steer),
                       min(1., max(0., -accel / self.config.ego_brake_mps2)))
        self._pending = speed_error, steer_error, base
        return base

    def apply_feedback(self, applied_control: Command) -> None:
        if self._pending is None or type(applied_control) is not Command:
            raise ValueError("feedback requires an outstanding command")
        speed_error, steer_error, base = self._pending
        m = self.memory
        # Anti-windup: freeze each overridden or saturated channel independently.
        speed_i, steer_i = m.speed_integral, m.steer_integral
        if (abs(base.throttle - applied_control.throttle) < 1e-6
                and abs(base.brake - applied_control.brake) < 1e-6
                and max(applied_control.throttle, applied_control.brake) < 1.
                and not applied_control.hand_brake):
            speed_i = _clip(speed_i + DT * speed_error, 5.)
        if abs(base.steer - applied_control.steer) < 1e-6 and abs(applied_control.steer) < 1.:
            steer_i = _clip(steer_i + DT * steer_error)
        self.memory = PIDMemory(speed_i, speed_error, steer_i, steer_error,
                                m.tick_count + 1, applied_control)
        self._pending = None


class FrontPriorModel:
    """Transparent B3-style cue score. Its entire input is the front channel."""

    @staticmethod
    def score(visible_front_tracks, front_cues) -> float:
        score = max((float(c["score"]) for c in front_cues), default=0.)
        for track in visible_front_tracks:
            reach = {"pedestrian": 55., "occluder": 45.}.get(track.get("kind"), 22.)
            score = max(score, 1. - track["gap_m"] / reach)
        return score


class TrackSContingencyExecutor(ContingencyExecutor):
    """Check the sharp preventive candidate through both stops before selection."""

    def __init__(self, mode: str = "contingency", config: TrackSConfig = TrackSConfig()):
        if mode not in ("base", "disabled_wrapper", "contingency"):
            raise ValueError("unknown policy mode")
        self.mode = mode
        self.config = config
        self.machine = RecoveryStateMachine()
        self.last_applied = COAST
        self.front_prior_score = 0.
        self.rear_min_gap_m = None
        self.rear_feasible = True

    def _rear_gap(self, obs: TrackSObservation) -> float | None:
        c = self.config
        ego = (obs.ego["speed_mps"], c.ego_brake_mps2, c.ego_delay_s)
        return min((minimum_rear_gap(
            t["gap_m"], ego, (t["speed_mps"], c.follower_brake_mps2, c.follower_delay_s)
        )[0] for t in obs.visible_rear_tracks), default=None)

    @staticmethod
    def _side_clear(obs: TrackSObservation, steer: float) -> bool:
        # Local y and steering are positive to the right. An unlocalized side
        # track offers no evidence that either steering direction is clear.
        return steer == 0. or all(steer * t.get("lateral_m", 0.) < 0.
                                  for t in obs.visible_side_tracks)

    def evaluate(self, observation: Observation, base_plan: Command, *,
                 controller_memory_digest: str | None = None) -> CommandReceipt:
        state = {"schema": SCHEMA_VERSION, "observation": asdict(observation),
                 "config": asdict(self.config), "memory_before": controller_memory_digest}
        if self.mode != "contingency":
            return CommandReceipt.create(base_plan, base_plan, base_plan, base_plan,
                                         "base", "BYPASSED", causal_state=state)

        if not isinstance(observation, TrackSObservation):
            raise TypeError("Track S requires the observable packet payloads")
        obs = observation
        score = FrontPriorModel.score(obs.visible_front_tracks, obs.front_cues)
        self.front_prior_score = score
        # Hand-coded cue hysteresis for fixtures, with physical veto in every phase.
        holding = self.machine.phase in (ManeuverPhase.PREPARING, ManeuverPhase.COMMITTED)
        active = score >= (.4 if holding else .6)
        guard = "ACTIVE" if active else "GRAY" if score >= .4 else "OUT"
        proposed = selected = base_plan
        reason = "base"
        offset = self.config.defensive_offset_m
        ramp = self.machine.next_recovery_steer(guard, self.last_applied, base_plan)
        if ramp is not None:
            proposed = replace(base_plan, steer=ramp)
        elif active and self.machine.phase != ManeuverPhase.RECOVERING:
            steer = base_plan.steer
            if offset:
                steer = _clip(steer + (_pursuit(obs, offset) - _pursuit(obs)))
            proposed = Command(0., steer, 1.)
        gap = self._rear_gap(obs) if active or ramp is not None else None
        self.rear_min_gap_m = gap
        self.rear_feasible = gap is None or gap >= self.config.rear_buffer_m
        side_clear = self._side_clear(obs, proposed.steer)
        phase = self.machine.step(guard, self.rear_feasible and side_clear,
                                  start=active, commit=active)
        if phase == ManeuverPhase.PHYSICAL_FALLBACK:
            reason = "rear_gap_reject" if not self.rear_feasible else "side_blocked"
            if not self._side_clear(obs, base_plan.steer):
                selected = replace(base_plan, steer=0.)
        elif phase == ManeuverPhase.RECOVERING:
            reason, selected = "recovery_handoff", proposed
        elif phase in (ManeuverPhase.PREPARING, ManeuverPhase.COMMITTED):
            reason, selected = "preventive_braking", proposed
        state.update(front_prior_score=score, rear_min_gap_m=gap, rear_feasible=self.rear_feasible,
                     side_clear=side_clear, recovery={**asdict(self.machine), "phase": phase.value},
                     last_applied=asdict(self.last_applied))
        return CommandReceipt.create(base_plan, proposed, selected, selected, reason, guard,
                                     causal_state=state)

    def advance(self, applied_control: Command) -> None:
        if type(applied_control) is not Command:
            raise TypeError("expected applied Command")
        self.last_applied = applied_control


class PolicyWorkerServer:
    """One episode at a time, with at most one outstanding actuation."""

    def __init__(self):
        self.planner: TrackSPlanner | None = None
        self.pending: CommandReceipt | None = None

    def _response(self, receipt: CommandReceipt) -> dict:
        return dict(ok=True, **asdict(receipt),
                    front_prior_score=self.executor.front_prior_score,
                    rear_min_gap_m=self.executor.rear_min_gap_m,
                    rear_feasible=self.executor.rear_feasible,
                    controller_memory_digest=self.planner.controller_memory_digest)

    def handle(self, message: dict) -> dict:
        if type(message) is not dict:
            raise TypeError("expected a worker request object")
        cmd = message.get("cmd")
        if message == {"cmd": "shutdown"}:
            return {"ok": True}
        if cmd == "reset":
            if set(message) != {"cmd", "episode_id", "mode", "config"}:
                raise ValueError("invalid reset fields")
            config = TrackSConfig(**message["config"])
            planner = TrackSPlanner(config)
            planner.reset(message["episode_id"])
            self.executor = TrackSContingencyExecutor(message["mode"], config)
            self.planner = planner
            self.pending = None
            self._seen = set()
            self._last_ns = -1
            return {"ok": True, "schema": SCHEMA_VERSION}
        if self.planner is None:
            raise ValueError("reset required before first step")
        if cmd == "step":
            if self.pending is not None:
                raise ValueError("missing applied feedback")
            obs = TrackSObservation.from_step(message, last_ns=self._last_ns, seen=self._seen)
            base = self.planner.propose(obs)
            self.pending = self.executor.evaluate(
                obs, base, controller_memory_digest=self.planner.controller_memory_digest)
            self._seen.update((p.sensor, p.capture_ns) for p in obs.packets)
            self._last_ns = obs.decision_ns
            return self._response(self.pending)
        if cmd == "feedback" and set(message) == {"cmd", "applied"}:
            offered = self.pending
            if offered is None:
                raise ValueError("no outstanding actuation")
            applied = Command(**message["applied"])
            self.planner.apply_feedback(applied)
            self.executor.advance(applied)
            self.pending = None
            # Bind the entire causal decision, actual command and next-tick cache.
            final = CommandReceipt.create(
                offered.u_base, offered.u_proposed, offered.u_selected, applied,
                offered.arbitration_reason, offered.guard_state,
                causal_state={"decision": offered.trace_digest,
                              "memory_after": self.planner.controller_memory_digest})
            return self._response(final)
        raise ValueError("invalid worker request")


def serve_stdio(stdin: TextIO, stdout: TextIO) -> None:
    server = PolicyWorkerServer()
    for line in stdin:
        try:
            message = decode_msg(line)
            reply = server.handle(message)
        except (TypeError, ValueError, OverflowError) as exc:
            reply = {"ok": False, "error": str(exc)}
        stdout.write(encode_msg(reply))
        stdout.flush()
        if reply["ok"] and message["cmd"] == "shutdown":
            return
