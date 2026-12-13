"""Episodic residual dynamics MPC for bicycle2d.

Use the completed support's one-step errors to train a regularized 18 → 32
→ 9 tanh network with a linear skip. With at most 30 examples, freeze the
random hidden layer and solve the ridge readout in the smaller sample space.
During testing the only update is the ordinary receding-horizon replanning.
"""
from dataclasses import replace
from math import cos, sin
from time import perf_counter

import numpy as np

from .bicycle2d import CONTROL_DT, HORIZON, LANE_SHIFTS, LANE_WIDTH, LENGTH, MODES, WIDTH, tracker
from .detection import residual
from .evoad_adapted import NominalReranker
from .hegel_symbolic import GRID, forecast, measurement


ROLLOUT_TICKS = 5
MAX_FORECASTS = 2 * 7 * ROLLOUT_TICKS + len(GRID)  # includes executed-action commitments


def _velocity(p):
    c, s = cos(p.psi), sin(p.psi)
    return p.vx * c - p.vy * s, p.vx * s + p.vy * c


def _features(p, a, history):
    """Scale by public engineering units. Command differences encode lag."""
    prior = [(u.accel_mps2, u.steer_or_lane) for u in history[-2:]]
    (a2, d2), (a1, d1) = [(0., 0.)] * (2 - len(prior)) + prior
    if len(p.neighbors) >= 2:
        dx, dy, dvx, dvy = p.neighbors[1]
        lat, speed = p.y + dy, dvy + _velocity(p)[1]
    else:
        dx = lat = dvx = speed = 0.
    return np.array((
        p.y / LANE_WIDTH, p.vx / 18., p.vy / 2., p.r / .4, p.delta_meas / .1,
        p.a_meas / 6., p.psi / .2, a.accel_mps2 / 6., a.steer_or_lane / .1,
        (a.accel_mps2 - a1) / 6., (a.steer_or_lane - d1) / .1,
        (a1 - a2) / 6., (d1 - d2) / .1, dx / 26., lat / LANE_WIDTH,
        dvx / 8., speed / 1.8, p.t / (p.t + 4.)))


def _project(p, a, history, correction):
    """Predict a planning state, coasting longitudinal traffic in world coordinates."""
    y = forecast(p, a, GRID["nominal"], history, dim=9)
    x, lat, psi, vx, vy, r, delta, accel, adj_vy = (y + correction).tolist()
    q = replace(p, t=p.t + 1, x=x, y=lat, psi=psi, vx=max(0., vx), vy=vy, r=r,
                delta_meas=delta, a_meas=accel, receipts=())
    v0, w0 = _velocity(p)
    v1, w1 = _velocity(q)
    neighbors = []
    for i, (dx, dy, dv, dw) in enumerate(p.neighbors):
        v, w = v0 + dv, w0 + dw
        w_next = adj_vy if i == 1 else w
        neighbors.append((dx + p.x - x + v * CONTROL_DT,
                          dy + p.y - lat + .5 * (w + w_next) * CONTROL_DT,
                          v - v1, w_next - w1))
    return replace(q, neighbors=tuple(neighbors))


class ResidualNNMPC(NominalReranker):
    """One fit per fresh stream. The evaluator supplies a derive_seed initialization."""

    def __init__(self, calibration, *, seed, shield_regime="s0_fixed"):
        super().__init__(calibration, shield_regime=shield_regime)
        self.method = "Residual-NN-MPC"
        if len(calibration.scale) != 9 or type(seed) is not int:
            raise ValueError("expected bicycle2d calibration and a deterministic seed")
        rng = np.random.default_rng(seed)
        self._hidden = rng.normal(0., .5, (18, 32))
        self._bias = rng.uniform(-1., 1., 32)
        self._readout = None
        self.fit_seconds = 0.

    def _basis(self, packet, action, history):
        x = _features(packet, action, history)
        return np.concatenate(([1.], x, .5 * np.tanh(x @ self._hidden + self._bias)))

    def finish_support(self, support_id, *, terminal=False):
        if self._readout is not None:
            raise ValueError("residual dynamics already frozen")
        if (self.corrupted or not self.trace or len(self.trace) > HORIZON
                or (len(self.trace) < HORIZON and terminal is not True)):
            raise ValueError("need a completed, intact support trace")
        super().finish_support(support_id)
        start = perf_counter()
        rows, errors, history = [], [], ()
        for step, batch in zip(self.trace, self.audit.log, strict=True):
            rows.append(self._basis(step.packet, step.action, history))
            nominal = next(item.y_hat for item in batch if item.model_id == "nominal")
            error = residual(measurement(step.arrived, dim=9), nominal)
            errors.append(step.observed_channels(error, self.calibration.active_channels))
            history = (*history[-1:], step.action)
        x, y = np.stack(rows), np.asarray(errors)
        # Shrink channels near the nominal innovation floor and bound
        # extrapolation during recursive prediction by observed magnitudes.
        power = np.mean(y ** 2, axis=0)
        gain = power / (power + 2. * np.square(self.calibration.scale))
        self._limit = np.max(np.abs(y), axis=0)
        self._readout = x.T @ np.linalg.solve(x @ x.T + .2 * np.eye(len(x)), y * gain)
        for param in (self._hidden, self._bias, self._limit, self._readout):
            param.setflags(write=False)
        self.fit_seconds = perf_counter() - start

    def predict_residual(self, packet, action, history=()):
        if self._readout is None:
            return np.zeros(9)
        prediction = self._basis(packet, action, history) @ self._readout
        return np.clip(prediction, -self._limit, self._limit)

    def _value(self, p, a, history, *, learned):
        """One-second progress, lane tracking and forward headway estimate."""
        lane = round(p.y / LANE_WIDTH) + LANE_SHIFTS[MODES.index(a.mode)]
        target = max(-1, min(1, lane)) * LANE_WIDTH
        start, risk = p.x, 0.
        for i in range(ROLLOUT_TICKS):
            if i:
                steer = tracker(p.y, p.psi, p.vx, p.vy, p.r, target)
                a = replace(a, steer_or_lane=steer)
            delta = self.predict_residual(p, a, history) if learned else np.zeros(9)
            p = _project(p, a, history, delta)
            history = (*history[-1:], a)
            speed, lateral = _velocity(p)
            for dx, dy, dv, _ in p.neighbors:
                if dx > 0. and abs(dy) < WIDTH + .45:
                    gap = dx - LENGTH - .4
                    risk = max(risk, 1. - gap / (2. + max(0., speed) + max(0., -dv)))
        return (p.x - start) / 40. - risk - .05 * abs(p.y - target) - .04 * abs(lateral)

    def refine(self, packet, actions, history, nominal):
        """Add only the learned change in value to the shared two-second scorer."""
        if self._readout is None:
            return nominal
        return tuple(score + (self._value(packet, a, history, learned=True)
                              - self._value(packet, a, history, learned=False))
                     for a, score in zip(actions, nominal, strict=True))
