"""Causal brake evidence and batched 20 Hz ego rollouts in local CARLA axes."""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


# turn21_carla0915_actuation_chronology.json: the command is visible on
# the first tick, with strong brake deceleration one 50 ms tick later.
CARLA_DELAY_TICKS = (0, 1)


class BrakingPlantEnvelope:
    """Bounds for the weak/strong transmission modes seen in 12/E.

    Feed *aligned* pedal and positive speed-loss rate pairs from above 6 m/s.
    A low-speed ABS spike must never certify the high-speed plant. A break in
    the observation sequence can be signalled with observe(0, 0). Use a fresh
    instance per episode. Querying or rolling out never updates evidence.
    """

    def __init__(self):
        self._pairs = deque(maxlen=5)
        self._upper = 7.5  # Covers the observed 7.23 m/s² high-speed mode.

    def observe(self, commanded_brake: float, realized_decel: float) -> None:
        if not (0.0 <= commanded_brake <= 1.0 and math.isfinite(realized_decel)
                and realized_decel >= 0.0):
            raise ValueError("expected a normalized brake and nonnegative deceleration")
        # Avoid amplifying coasting drag / tiny noisy pedal measurements.
        if commanded_brake < 0.5:
            self._pairs.clear()
            return
        gain = realized_decel / commanded_brake
        self._upper = max(self._upper, gain)
        if gain < 6.0:
            self._pairs.clear()
        else:
            self._pairs.append((commanded_brake, realized_decel))

    @staticmethod
    def _check(speed, brake):
        if not (math.isfinite(speed) and speed >= 0.0 and 0.0 <= brake <= 1.0):
            raise ValueError("expected nonnegative speed and normalized brake")

    def b_lower(self, v: float, u_brake: float) -> float:
        """Front bound. Require consecutive evidence and revoke on one weak sample."""
        self._check(v, u_brake)
        z = max(0, len(self._pairs) - 1) / 4.0
        return u_brake * (4.2 + 1.8 * z * z * (3.0 - 2.0 * z))

    def b_upper(self, v: float, u_brake: float) -> float:
        """Rear bound, including the observed 26.78 m/s² near-stop peak."""
        self._check(v, u_brake)
        return u_brake * (self._upper if v > 6.0 else max(27.0, self._upper))


@dataclass(frozen=True)
class RolloutBank:
    """Arrays indexed [plant, candidate, time], weak/strong per delay.

    t is one-dimensional in seconds. steer is normalized. accel contains
    realized interval accelerations, with one fewer sample than speed.
    """

    t: np.ndarray
    h: float
    x: np.ndarray
    y: np.ndarray
    yaw: np.ndarray
    speed: np.ndarray
    steer: np.ndarray
    accel: np.ndarray


def stack_delay_banks(banks):
    """Batch the swept checks, holding the last sample of shorter banks."""
    if len(banks) == 1:
        return banks[0]
    longest = max(banks, key=lambda bank: len(bank.t))

    def stack(name):
        size = len(longest.t) - int(name == "accel")
        result = np.empty((2*len(banks), longest.x.shape[1], size))
        for i, bank in enumerate(banks):
            values = getattr(bank, name)
            rows = result[2*i:2*i+2]
            rows[..., :values.shape[-1]] = values
            rows[..., values.shape[-1]:] = values[..., -1:]
        return result

    return RolloutBank(longest.t, longest.h, *(stack(name) for name in
                       ("x", "y", "yaw", "speed", "steer", "accel")))


def _triple(command):
    if hasattr(command, "throttle"):
        return command.throttle, command.brake, command.steer
    return command


def _integrate(increments):
    result = np.empty(increments.shape[:-1] + (increments.shape[-1] + 1,))
    result[..., 0] = 0.0
    np.cumsum(increments, axis=-1, out=result[..., 1:])
    return result


def rollout_bank(ego, applied_command_history, commands, plant: BrakingPlantEnvelope,
                 *, h=0.05, delay_ticks=6, pulse_s=0.20, rear_horizon_s=1.3,
                 max_steer_rad=0.7, steer_rate_radps=1.5, remaining_ticks=None,
                 strong_tail_commanded: bool = False) -> RolloutBank:
    """Replay FIFO, executable candidate prefix, then braking at held steer.

    Each command is a ControlCommand or a (throttle, brake, steer) triple.
    History is oldest first. Missing initial FIFO slots carry forward measured
    acceleration (without claiming brake credit) and actual steering. The grid
    covers the weak full-brake stop plus rear_horizon_s. For follower checks,
    strong_tail_commanded holds a partial pedal on the strong plant only,
    without extending that grid. An optional {candidate_index: ticks_left}
    shortens an already active pulse.
    """
    if not (isinstance(delay_ticks, int) and delay_ticks >= 0
            and math.isfinite(h) and h > 0 and math.isfinite(pulse_s) and pulse_s > 0
            and math.isfinite(rear_horizon_s) and rear_horizon_s >= 0
            and 0 < max_steer_rad < math.pi / 2
            and math.isfinite(steer_rate_radps) and steer_rate_radps > 0):
        raise ValueError("invalid rollout timing or steering bounds")
    pulse_ticks = round(pulse_s / h)
    if pulse_ticks < 1 or not math.isclose(pulse_ticks * h, pulse_s):
        raise ValueError("pulse_s must span whole ticks")
    prefix = delay_ticks + pulse_ticks
    actions = np.asarray([_triple(c) for c in commands], dtype=float)
    n = len(actions)
    if not n or actions.shape != (n, 3):
        raise ValueError("a nonempty command bank of triples is required")
    controls = np.empty((n, prefix, 3))
    if delay_ticks:
        history = applied_command_history[-delay_ticks:]
        missing = delay_ticks - len(history)
        controls[:, :missing] = (min(1.0, max(0.0, ego.accel_mps2 / 3.0)),
                                  0.0, ego.steer_actual)
        if len(history):
            controls[:, missing:delay_ticks] = [_triple(c) for c in history]
    controls[:, delay_ticks:] = actions[:, None, :]
    if remaining_ticks:
        for j, ticks in remaining_ticks.items():
            if not (0 <= j < n and type(ticks) is int and 1 <= ticks <= pulse_ticks):
                raise ValueError("invalid remaining pulse duration")
            controls[j, delay_ticks + ticks:, :2] = (0., 1.)
    if not (np.isfinite(controls).all() and (controls >= (0, 0, -1)).all()
            and (controls <= 1.0).all()):
        raise ValueError("rollouts require finite, already clipped commands")

    # Only the short, arbitrary FIFO/pulse needs a recurrent velocity update.
    weak = plant.b_lower(ego.speed_mps, 1.0)
    strong = plant.b_upper(7.0, 1.0)
    abs_gain = plant.b_upper(0.0, 1.0)
    speeds = np.empty((2, n, prefix + 1))
    speeds[..., 0] = ego.speed_mps
    drive = h * 3.0 * controls[..., 0]
    pedal = h * controls[..., 1]
    for k in range(prefix):
        gains = np.where(speeds[1, :, k] > 6.0, strong, abs_gain)
        speeds[0, :, k + 1] = np.maximum(0.0, speeds[0, :, k] + drive[:, k] - weak * pedal[:, k])
        speeds[1, :, k + 1] = np.maximum(0.0, speeds[1, :, k] + drive[:, k] - gains * pedal[:, k])

    # Solve the entire fallback in parallel. Switch gain at the first sampled
    # speed <= 6, just as in the prefix. One extra step absorbs roundoff.
    v0 = speeds[..., -1:]
    tail = math.ceil(v0.max() / (weak * h)) + 1 + math.ceil(rear_horizon_s / h)
    t = h * np.arange(prefix + tail + 1)
    elapsed = h * np.arange(1, tail + 1)
    speed = np.empty((2, n, len(t)))
    speed[..., :prefix + 1] = speeds
    speed[0, :, prefix + 1:] = np.maximum(0.0, v0[0] - weak * elapsed)
    tail_brake = 1.0
    if strong_tail_commanded:
        tail_brake = np.where(actions[:, 1:2] > 0.05, actions[:, 1:2], 1.0)
    strong_j = strong * tail_brake
    abs_j = abs_gain * tail_brake
    switch = h * np.ceil(np.maximum(0.0, v0[1] - 6.0) / (strong_j * h))
    speed[1, :, prefix + 1:] = np.maximum(
        0.0, v0[1] - strong_j * np.minimum(elapsed, switch)
        - abs_j * np.maximum(0.0, elapsed - switch))

    # Once the FIFO drains, each requested wheel angle is constant, including
    # during the stop. Bound the actuator's angular rate in radians per second.
    steer = np.empty((n, len(t)))
    steer[:, 0] = current = ego.steer_actual
    step = h * steer_rate_radps / max_steer_rad
    for k in range(delay_ticks):
        current += max(-step, min(step, controls[0, k, 2] - current))
        steer[:, k + 1] = current
    reach = step * np.arange(1, len(t) - delay_ticks)
    steer[:, delay_ticks + 1:] = current + np.clip(actions[:, 2:3] - current, -reach, reach)

    distance = 0.5 * h * (speed[..., :-1] + speed[..., 1:])
    delta_mid = 0.5 * max_steer_rad * (steer[:, :-1] + steer[:, 1:])
    yaw = _integrate(distance * np.tan(delta_mid) / ego.wheelbase_m)
    yaw_mid = 0.5 * (yaw[..., :-1] + yaw[..., 1:])
    x = _integrate(distance * np.cos(yaw_mid))
    y = _integrate(distance * np.sin(yaw_mid))
    return RolloutBank(t, h, x, y, yaw, speed, np.broadcast_to(steer, speed.shape),
                       np.diff(speed, axis=-1) / h)
