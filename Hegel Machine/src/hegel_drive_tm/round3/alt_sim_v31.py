"""E3 servo, alternate dynamics and sensors with the common v3.1 controller."""
from __future__ import annotations

import math

import numpy as np

from .. import verifier
from ..kinematics import Control
from ..phase1 import alt_sim
from ..scenarios import reference
from .policies_v31 import ACTIONS_V31, _evaluate, _replay

DELAYS = alt_sim.DELAYS
REGIMES = alt_sim.REGIMES
LOCK = dict(alt_sim.LOCK, actions=ACTIONS_V31)


class _Execution(alt_sim._Execution):
    _nominal_previous = None

    def nominal_peer(self, nominal):
        previous = self._nominal_previous or self.actual[1]
        next_a, a = alt_sim._servo(previous.a, nominal.a, 6.)
        next_k, k = alt_sim._servo(previous.kappa, nominal.kappa, .5)
        self._nominal_previous = Control(next_a, next_k)
        return Control(a, k)


def replay_plan(block, plan, policy, regime, *, takeover_tick=20, external_policy_fn=None):
    return _replay(block, plan, policy, regime, DELAYS, _Execution, takeover_tick,
                   external_policy_fn)


def replay(block, eta, policy, regime, **kwargs):
    return replay_plan(block, reference(block, eta), policy, regime, **kwargs)


def evaluate_plan(block, plan, actions=ACTIONS_V31, *, takeover_tick=20, external_policy_fn=None):
    return _evaluate(block, plan, actions, DELAYS, _Execution, takeover_tick, external_policy_fn)


def evaluate(block, eta, actions=ACTIONS_V31, **kwargs):
    return evaluate_plan(block, reference(block, eta), actions, **kwargs)


def terminal_drift(block, plan, target_z):
    """Sample the exogenous committed E3 law at the original target time."""
    sim = _Execution(block, plan)
    calls = verifier.counts()
    tau = target_z["tau"]
    n = math.ceil(tau*100)
    for actor in (0, 1):
        for i in range(n):
            sim.step(actor, i, Control(*plan.commands[actor, i//10]), calls)
    path = verifier.integrate(sim.plan, n/100, .005, calls)
    cmd = sim.plan.commands[:2, n-1]
    states = np.asarray([verifier.at_time(path[i, -3], cmd[i], tau-(n-1)/100)
                         for i in (0, 1)])
    yaw = states[:, 3] * cmd[:, 1]
    err = states - target_z["states"]
    return dict(tau=tau, states=states.tolist(), yaw=yaw.tolist(), calls=calls,
                position_m=float(np.abs(err[:, :2]).max()),
                heading_rad=max(abs(math.remainder(h, 2*math.pi)) for h in err[:, 2]),
                speed_mps=float(np.abs(err[:, 3]).max()),
                yaw_rad_s=float(np.abs(yaw - target_z["yaw"]).max()))
