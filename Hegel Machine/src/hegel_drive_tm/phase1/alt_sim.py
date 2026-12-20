"""E3 executes the public policy bank on a different actuator, plant and sensor.

Each 10 ms servo update uses the RK4 mean actuator output as the held physical
command. Both the RK4 vehicle and the independent Gauss/GEOS verifier consume
those exact microcommands. Verification never substitutes 100 ms averages.
"""
from __future__ import annotations

from hashlib import sha256
from math import cos, pi, sin, sqrt
from struct import unpack

import numpy as np

from ..kinematics import Control, State
from ..policies import Track, _observe
from ..scenarios import Plan
from .policies_v3 import ACTIONS_V3, _evaluate, _replay

DT, TAU_LAG = .01, .15
REGIMES = ("E3_B0_commit", "E3_B1_0.35", "E3_B1_0.65", "E3_B1_1.05")
DELAYS = dict(zip(REGIMES, (None, 3.5, 6.5, 10.5)))
LOCK = {
    "responses_ticks": DELAYS, "dt_s": DT, "lag_s": TAU_LAG,
    "motion": "RK4 servo mean, held 10 ms, RK4 vehicle, Gauss replay at 5 ms",
    "lookahead_m": "max(5,1.1*v)", "opponent_jerk_limit": 6.,
    "sensing": "one-tick reacquisition, SHA256(token,tick,actor), position disk "
               "radius 0.12 m, speed error <=0.15 m/s",
}


class MicroPlan(Plan):
    command_period = DT


def _perturb(track, token, tick, actor):
    key = f"{token}\0{tick}\0{actor}".encode("utf8")
    a, b, c = unpack(">III", sha256(key).digest()[:12])
    angle = (2*pi/2**32)*a
    radius = .12*sqrt(b/2**32)
    return Track(track.x + radius*cos(angle), track.y + radius*sin(angle),
                 track.heading, max(0., track.speed + .15*(2*c/2**32 - 1)),
                 track.length, track.width)


class Sensor:
    """Only tracks with uninterrupted line of sight survive a reacquisition."""

    def __init__(self, token):
        self.token = token
        self.previous = set()

    def read(self, tick, raw):
        sensed = {i: _perturb(p, self.token, tick, i) for i, p in raw.items()
                  if tick == 0 or i in self.previous}
        self.previous = set(raw)
        return sensed


# Classical RK4 stages evaluated algebraically for y' = (request-y)/tau.
# The held output is the RK4 quadrature mean of y over the same step.
_R = DT/TAU_LAG
_MEAN = _R/2 - _R**2/6 + _R**3/24
_END = _R * (1 - _MEAN)


def _servo(value, request, rate):
    delta = max(-rate * TAU_LAG, min(rate * TAU_LAG, request-value))
    return value + delta*_END, value + delta*_MEAN


def _motion(state, accel, curvature):
    """Fourth-order bicycle dynamics, splitting a stop at its physical time."""
    x, y, h, v = state.x, state.y, state.theta, state.v
    dt = -v/accel if v+DT*accel < 0. else DT
    mid = v + .5*dt*accel
    end = max(0., v+dt*accel)
    # RK4 stages of heading use speeds [v, mid, mid, end].
    h2 = h + .5*dt*v*curvature
    h3 = h + .5*dt*mid*curvature
    h4 = h + dt*mid*curvature
    dx = v*cos(h) + 2*mid*(cos(h2)+cos(h3)) + end*cos(h4)
    dy = v*sin(h) + 2*mid*(sin(h2)+sin(h3)) + end*sin(h4)
    return State(x+dt*dx/6, y+dt*dy/6, h4, end)


class _Execution:
    steps = 10

    def __init__(self, block, plan):
        self.sensor = Sensor(block.token)
        self.states = [State(*row) for row in plan.reset.tolist()]
        # Reset at the initial cruising controls. Subsequent requests all
        # traverse the same servo, including pre-fork feedforward steering.
        self.actual = [Control(*row) for row in plan.commands[:, 0].tolist()]
        self.plan = MicroPlan(plan.reset, np.zeros((len(self.states), 1000, 2)),
                              plan.bodies, plan.static, plan.follower, plan.ped)

    def sense(self, tick, calls):
        raw = _observe(self.states, self.plan.bodies, self.plan.ped, calls)
        return self.sensor.read(tick, raw)

    @staticmethod
    def lookahead(speed):
        return max(5., 1.1*speed)

    def step(self, actor, index, command, calls):
        previous = self.actual[actor]
        a, held_a = _servo(previous.a, command.a, 6. if actor == 1 else 12.)
        k, held_k = _servo(previous.kappa, command.kappa, .5)
        self.actual[actor] = Control(a, k)
        self.plan.commands[actor, index] = held_a, held_k
        self.states[actor] = _motion(self.states[actor], held_a, held_k)
        calls["dynamics"] += 4


def replay(block, eta, policy, regime):
    if regime not in DELAYS:
        raise ValueError("unlocked E3 opponent")
    return _replay(block, eta, policy, DELAYS[regime], _Execution, 20)


def evaluate(block, eta, actions=ACTIONS_V3):
    return _evaluate(block, eta, actions, REGIMES, lambda m, a: replay(block, eta, a, m))
