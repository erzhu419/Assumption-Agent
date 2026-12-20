"""Causal takeover and independent joint scoring for the frozen A and R."""
from __future__ import annotations

from hashlib import sha256
from math import ceil

import numpy as np

from .scenarios import LIMIT, REGIMES
from .verifier import Status, check, counts


LOCK = {
    "progress_m": "s(8)-s(2), required min(3*min(reset speed,16), station remaining at 2)",
    "standstill": "all speeds <=0.1 m/s, separately [6,8] and [8,10], excluding route end",
    "deadlock": "unjustified evaluation-window standstill with progress shortfall",
    "comfort": "integral of squared actual longitudinal acceleration, [2,8] or up to contact",
    "no_action": "R executes identical ego commands to A through earlier contact or 8 s",
    "residual": "continuous contact in [8,10] or unresolved verification through 10",
    "success": "checked complete horizon, progress or public justified wait, no forbidden event",
}


def _comfort(plan, ego, end):
    """A held negative command after stopping does not incur physical acceleration."""
    a = plan.commands[0, 20:80, 0]
    dt = np.clip(end - np.arange(20, 80) * .1, 0., .1)
    speed = ego[200:800:10, 3]
    np.divide(-speed, a, out=dt, where=speed + dt * a < 0)
    return float(dt @ (a * a))


def _score(block, branch, checked, calls):
    status = checked.status
    event = checked.event
    collision = status == Status.EVENT_MISS and event is not None
    verified = status == Status.VERIFIED
    violation = status == Status.CONSTRAINT_VIOLATION
    censored = not (verified or collision or violation)
    trace = checked.trace
    complete_trace = trace is not None and trace.shape[1] == 1001 and np.isfinite(trace).all()
    if not complete_trace and verified:
        raise ValueError("verified rollout lacks a finite 10 s trace")
    # A hard constraint failure takes precedence over EVENT_MISS in check(),
    # but its recorded contact still ends the physical scoring interval.
    tau = float(event["tau"]) if event is not None else None
    tail = collision and tau >= 8.
    just = bool(branch.justified)
    out = dict(
        status=status.value, reason=checked.reason,
        collision=collision, tau=tau, pair=event["pair"] if collision else None,
        offroad=bool(checked.offroad), dynamics_violation=bool(checked.violation),
        threat=tail or censored, censored=censored, complete=verified,
        no_action=bool(getattr(branch, "no_action", False)),
        progress=0., required_progress=None, justified=just, standstill=False,
        unjustified_standstill=False, continuation_standstill=False, deadlock=False,
        comfort=0., success=False,
    )
    if not complete_trace:
        return out
    ego = trace[0]
    end = 8. if tau is None else min(8., tau)
    # Never accrue post-impact progress. Use the last fine-grid pose before
    # contact for failure diagnostics. Successful rollouts reach exactly 8 s.
    index = max(200, int(end * 100))
    start_s = block.road.project(*ego[200, :2], calls=calls)[0]
    end_s = block.road.project(*ego[index, :2], calls=calls)[0]
    progress = float(end_s - start_s)
    remaining = max(0., block.road.s_max - start_s)
    required = min(3 * min(LIMIT, float(ego[0, 3])), remaining)
    stopped = bool(verified and np.max(ego[600:801, 3]) <= .1)
    standstill = stopped and not just and end_s < block.road.s_max
    short = progress < required
    out.update(
        progress=progress, required_progress=required, standstill=stopped,
        unjustified_standstill=standstill, deadlock=standstill and short,
        continuation_standstill=bool(verified and not just and end_s < block.road.s_max
                                     and np.max(ego[800:, 3]) <= .1),
        comfort=_comfort(branch.plan, ego, end),
        success=verified and not (out["offroad"] or out["dynamics_violation"])
        and (not short or just),
    )
    return out


def evaluate(block, eta):
    """Generate all six histories from reset, including pre-fork reactions.

    The committed A run pins only the comparison signature. Its traffic,
    controller memory and visibility schedules are never replayed as inputs.
    """
    from .policies import replay

    if len(eta) != len(block.box) or not all(
            lo <= x <= hi for x, (lo, hi) in zip(eta, block.box)):
        raise ValueError("downstream request outside locked domain")
    modes = {}
    signatures = {}
    prefixes = {}
    calls = counts()
    fork = None
    feasible = True
    for regime in REGIMES:
        modes[regime] = {}
        for policy in ("A", "R"):
            branch = replay(block, eta, policy, regime)
            if fork is None:
                fork = branch.fork
            if branch.prefix not in signatures:
                signatures[branch.prefix] = sha256(repr(branch.prefix).encode("utf-8")).hexdigest()
            subcalls = dict(branch.calls)
            checked = check(block, branch.plan, subcalls, duration=10.)
            out = _score(block, branch, checked, subcalls)
            # A failure before takeover cannot be a policy witness. If a
            # full check stops on a hard inequality with no event timestamp,
            # independently check the shared physical prefix once.
            if out["collision"]:
                feasible &= out["tau"] > 2.
            elif not out["complete"]:
                if branch.prefix not in prefixes:
                    prefix = check(block, branch.plan, subcalls, duration=2.)
                    prefixes[branch.prefix] = prefix.status == Status.VERIFIED
                feasible &= prefixes[branch.prefix]
            out["prefix_hash"] = signatures[branch.prefix]
            out["cue_tick"] = branch.cue_tick
            if policy == "A":
                baseline = branch.plan.commands[0]
            else:
                target = modes[regime]["A"]
                until = min(t for t in (8., target["tau"], out["tau"]) if t is not None)
                end = max(20, ceil(10 * until))
                out["no_action"] = bool(
                    not out["censored"] and not target["censored"]
                    and np.array_equal(baseline[20:end], branch.plan.commands[0, 20:end]))
            out["calls"] = subcalls
            modes[regime][policy] = out
            for op in calls:
                calls[op] += subcalls[op]
    return dict(supported=len(signatures) == 1, feasible=feasible,
                fork=fork, modes=modes, calls=calls)

