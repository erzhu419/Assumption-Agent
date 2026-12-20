"""Causal v3 intervention bank, shared observations, FIFO and outcome definitions.

Only the environment sees actor indices, behavior parameters and response delay.
The policy takes the ego state, its queue, the public route and anonymous tracks.
No terminal request or realized outcome enters a replay.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import cos, sin
from typing import Optional

import numpy as np

from .. import verifier
from ..kinematics import Control, State, advance
from ..policies import (CLEAR_TICKS, FOLLOW_DELAY, _centre, _cv_hit,
                        _follow, _idm, _lead, _observe, _public_fork, shield)
from ..scenarios import EGO, LIMIT, Plan, REGIMES, follow_dist, reference

ACTIONS_V3 = ("A", "R_F", "R_M", "R_G", "R_C", "R_L", "R_R")
DELAYS = dict(zip(REGIMES, (None, 4, 8)))  # controller ticks
LOCK = {
    "actions": ACTIONS_V3, "delay_ticks": DELAYS,
    "sensor": "Gate 0 anonymous centre-ray OBB tracks, no hidden IDs",
    "takeover_s": 2., "fifo_ticks": 1, "clear_ticks": CLEAR_TICKS,
    "A": "Gate 0 IDM (max b 3) and common jerk/friction/curvature shield",
    "forward": "x > -ego.length/4, CV OBB, 1.5 s, brake -5",
    "R_M": "2 s, brake -3",
    "R_G": "R_F with visible rear bumper gap cap, within 14 m",
    "R_C": "R_F plus -2 toward 4.5 m/s for visible static occluder at 2..26 m",
    "lateral": "2 s, pure pursuit offset +/-1.5 m, require swept drivable area",
    "yield": "brake -3.5 ped / -4.5 vehicle, abort leading merge to original lane",
    "collision_safe": "10 s verified, no contact, road or dynamics failure or threat",
    "task_success": "collision_safe and (progress sufficient or public justified wait)",
    "comfort": "squared actual acceleration integral from 2 s to min(8 s, contact)",
    "predicates": {
        "visible_before_t25": "any nonstatic forward/side track seen before tick 25",
        "observed_accel_neg": "same-size nearest track speed fell >0.05 m/s in one tick",
        "observed_closing_speed_high": "closing speed along ego heading >4 m/s",
        "visible_occluder_near": "static roadside obstacle ahead at 2..26 m",
    },
}


def _risk(speed, kappa, track, calls, horizon=1.5):
    """CV predictor with continuous SAT per 100 ms tangent (one leg if straight)."""
    c, s = cos(track.heading), sin(track.heading)
    vx, vy = track.speed*c, track.speed*s
    x, y = track.x, track.y
    if abs(speed*kappa) < 1e-10:
        calls["geometry"] += 1
        return _cv_hit(x, y, vx-speed, vy, c, s, track, horizon)
    x += EGO.offset
    delta = .1 * speed * kappa
    for i in range(round(10*horizon)):
        ct, st = cos((i+.5)*delta), sin((i+.5)*delta)
        calls["geometry"] += 1
        if _cv_hit(ct*x + st*y - EGO.offset, ct*y - st*x,
                   ct*vx + st*vy - speed, ct*vy - st*vx,
                   c*ct + s*st, s*ct - c*st, track, .1):
            return True
        x += .1*(vx - speed*ct)
        y += .1*(vy - speed*st)
    return False


def _forward(track):
    return track.x > -EGO.length * .25


def _occluder(track):
    # The static roadside polygons are wider than any moving vehicle.
    # The speed threshold also admits E3's bounded sensor error.
    return track.width > 3. and track.speed <= .15


def _near_occluder(tracks):
    return any(_occluder(p) and 2. <= p.x <= 26. for p in tracks)


def _rear_cap(tracks):
    """Projected free bumper distance for a visible same-lane rear vehicle."""
    cap = -5.
    for p in tracks:
        c, s = cos(p.heading), abs(sin(p.heading))
        if not (-14. <= p.x < 0. and p.length > 2. and c > 0.) or _occluder(p):
            continue
        if 2*abs(p.y) <= EGO.width + s*p.length + c*p.width:
            gap = -p.x - (EGO.length + c*p.length + s*p.width)/2
            cap = max(cap, -max(1.5, gap / 3.))
    return cap


def _pursuit(road, state, station, lookahead, calls, offset=0.):
    x, y, h, _ = road.at(station, calls=calls)
    station += (state.x-x)*cos(h) + (state.y-y)*sin(h)
    x, y, h, _ = road.at(station + lookahead, calls=calls)
    dx, dy = x - offset*sin(h) - state.x, y + offset*cos(h) - state.y
    steer = 2*(dy*cos(state.theta) - dx*sin(state.theta))/max(1., dx*dx+dy*dy)
    return station, steer


def _command(policy, road, station, ego, tracks, queue, activation_speed,
             target, tick, last_hazard, lookahead, calls):
    station, k = _pursuit(road, ego, station, lookahead, calls)
    intended = shield(activation_speed, queue, target, k)
    if policy == "A":
        return station, intended, last_hazard
    lateral = policy in ("R_L", "R_R")
    horizon = 2. if policy == "R_M" or lateral else 1.5
    if any(_forward(p) and _risk(ego.v, intended.kappa, p, calls, horizon)
           for p in tracks):
        last_hazard = tick
    accel = target
    if tick - last_hazard < CLEAR_TICKS:
        if lateral:
            _, k = _pursuit(road, ego, station, lookahead, calls,
                            1.5 if policy == "R_L" else -1.5)
        else:
            accel = -3. if policy == "R_M" else -5.
    elif policy == "R_C" and _near_occluder(tracks):
        # Reserve room for jerk-limited release of the final brake command.
        excess = 10*(activation_speed - 4.5)
        if ego.v > 4.5:
            accel = min(accel, max(-2., -excess, -.5*(excess + 1.2)))
        else:
            accel = min(accel, max(0., -excess))
    if policy == "R_G":
        accel = max(accel, _rear_cap(tracks))
    return station, shield(activation_speed, queue, accel, k), last_hazard


def _yield(block, plan, ego, other, previous, nominal, abort, lookahead, calls):
    """Abort is latched, so a successful retreat never triggers a brake-check."""
    if plan.ped:
        return Control(-3.5, 0.), False
    if block.stratum in (0, 3):
        x, y = _centre(ego, EGO)
        u, v = _centre(other, plan.bodies[1])
        ahead = (u-x)*cos(ego.theta) + (v-y)*sin(ego.theta)
        if abort or ahead > EGO.length * .5:
            station = block.road.project(other.x, other.y, calls=calls)[0]
            _, k = _pursuit(block.road, other, station, lookahead, calls,
                            block.side * block.width)
            return shield(other.v, previous, 0., k), True
    return shield(other.v, previous, -4.5, nominal.kappa), False


@dataclass
class Replay:
    plan: Plan
    prefix: tuple
    fork: dict
    justified: bool
    log: list
    cue_tick: Optional[int]
    calls: dict
    first_visible_tick: Optional[int]
    response_s: Optional[float]
    aborted: bool
    sampled: Optional[np.ndarray] = None


class _Execution:
    """Gate 0 exact constant arcs, externally issued commands every 100 ms."""

    steps = 1

    def __init__(self, block, plan):
        self.plan = plan
        self.states = [State(*row) for row in plan.reset.tolist()]

    def sense(self, tick, calls):
        return _observe(self.states, self.plan.bodies, self.plan.ped, calls)

    @staticmethod
    def lookahead(speed):
        return max(4., .9*speed)

    def step(self, actor, index, command, calls):
        self.plan.commands[actor, index] = (command.a, command.kappa)
        x = advance(self.states[actor], command, .05)
        self.states[actor] = advance(x, command, .05)
        calls["dynamics"] += 2


def _replay(block, eta, policy, delay, execution, takeover_tick):
    if policy not in ACTIONS_V3 or not 20 <= takeover_tick <= 99:
        raise ValueError("unlocked action or takeover tick")
    calls = verifier.counts()
    plan = reference(block, eta, calls=calls)
    sim = execution(block, plan)
    controls = plan.commands.tolist()
    states, steps = sim.states, sim.steps
    snapshots = [] if steps > 1 else None
    queue = Control(*controls[0][0])
    prior = [Control(0., 0.) for _ in states]
    past_follow, prefix, log = [], [], []
    cue = first_visible = response = None
    abort, justified = False, True
    last_hazard = -100
    station = block.s0 + 2*block.speed
    spacing0 = follow_dist(block.speed)
    follower_station = station - spacing0
    f = plan.follower
    for tick in range(100):
        if snapshots is not None:
            snapshots.append(tuple(states))
        ego = states[0]
        rays = sim.sense(tick, calls)
        tracks = tuple(sorted(rays.values()))
        if tick <= 20:
            prefix.append((tuple(states), tracks, queue))
        if tick == 20:
            fork = _public_fork(ego.v, tracks)
        if 1 in rays:
            if first_visible is None:
                first_visible = tick  # diagnostics only
            if cue is None and _risk(ego.v, 0., rays[1], calls):
                cue = tick
                if delay is not None:
                    response = round((cue+delay)*steps)
        gap, lead_speed = _lead(tracks)
        if 60 <= tick <= 80:
            justified &= gap <= 3. and abs(lead_speed) < .5
        target = _idm(ego.v, block.speed, gap, lead_speed, 1.8, 2., 1.25, 1.6, 3.)
        executed = [Control(*c[tick]) for c in controls]
        executed[0] = queue
        # Advance only the queued ego command. The next command uses the
        # old observation and its own predictable activation speed.
        for sub in range(steps):
            sim.step(0, tick*steps+sub, queue, calls)
        if tick < 20:
            queue = Control(*controls[0][tick+1])
        else:
            station, queue, last_hazard = _command(
                policy if tick >= takeover_tick else "A", block.road, station, ego,
                tracks, queue, states[0].v, target, tick, last_hazard,
                sim.lookahead(ego.v), calls)
        if f >= 0:
            follower = states[f]
            if tick >= 20:
                follower_station, steer = _pursuit(
                    block.road, follower, follower_station, sim.lookahead(follower.v), calls)
            spacing = station - follower_station if tick >= 20 else spacing0
            past_follow.append(_follow(ego.v, follower.v, spacing, block.speed) if f in rays else 0.)
            if tick >= 20:
                executed[f] = shield(follower.v, prior[f], past_follow[tick-FOLLOW_DELAY], steer)
            for sub in range(steps):
                sim.step(f, tick*steps+sub, executed[f], calls)
        # Preserve fractional response delays in a sub-ticked simulator.
        # Role is chosen from the latest controller observation.
        nominal = executed[1]
        if response is not None and response < (tick+1)*steps:
            executed[1], abort = _yield(block, plan, ego, states[1], prior[1],
                                        nominal, abort, sim.lookahead(states[1].v), calls)
        for sub in range(steps):
            index = tick*steps + sub
            other = executed[1] if response is not None and index >= response else nominal
            sim.step(1, index, other, calls)
        log.append(((ego, tracks), executed[0], (queue, target, last_hazard)))
        prior = executed
    onset = response/(10*steps) if response is not None and response < 100*steps else None
    sampled = None
    if snapshots is not None:
        snapshots.append(tuple(states))
        sampled = np.array([[(s.x, s.y, s.theta, s.v) for s in row]
                            for row in snapshots]).transpose(1, 0, 2)
    return Replay(sim.plan, tuple(prefix), fork, justified, log, cue, calls,
                  first_visible, onset, abort, sampled)


def replay(block, eta, policy, regime, *, takeover_tick=20):
    """Delay only the intervention for latest-effective-switch diagnostics."""
    if regime not in DELAYS:
        raise ValueError("unlocked opponent")
    return _replay(block, eta, policy, DELAYS[regime], _Execution, takeover_tick)


def public_predicates(log):
    """Cumulative online bits from anonymous observations of the A rollout."""
    previous = ()
    early = slowing = closing = corner = False
    history = []
    for tick, ((ego, tracks), _, _) in enumerate(log):
        forward = [p for p in tracks if _forward(p) and not _occluder(p)]
        early |= tick < 25 and bool(forward)
        corner |= _near_occluder(tracks)
        for p in forward:
            closing |= ego.v - p.speed*cos(p.heading) > 4.
            same = [q for q in previous if (q.length, q.width) == (p.length, p.width)]
            if same:
                before = min(same, key=lambda q: (p.x-q.x)**2 + (p.y-q.y)**2)
                slowing |= before.speed - p.speed > .05
        previous = forward
        history.append(dict(visible_before_t25=early, observed_accel_neg=slowing,
                            observed_closing_speed_high=closing, visible_occluder_near=corner))
    return history


def _score(block, branch, checked, calls):
    """Score up to first contact, never using a post-contact pose for progress."""
    event, status = checked.event, checked.status
    hit = status == verifier.Status.EVENT_MISS and event is not None
    complete = status == verifier.Status.VERIFIED
    censored = not (complete or hit or status == verifier.Status.CONSTRAINT_VIOLATION)
    tau = float(event["tau"]) if event else None
    threat = censored or (hit and tau >= 8.)
    safe = complete and not (event or checked.violation or checked.offroad or threat)
    result = dict(status=status.value, reason=checked.reason, collision=hit, tau=tau,
                  pair=event["pair"] if event else None, offroad=bool(checked.offroad),
                  dynamics_violation=bool(checked.violation), threat=threat,
                  censored=censored, complete=complete, collision_safe=False,
                  progress=None, required_progress=None, progress_margin_m=None,
                  justified_wait=bool(branch.justified), needs_wait_override=False,
                  comfort=None, task_success=False, cue_tick=branch.cue_tick,
                  response_s=branch.response_s, aborted=branch.aborted)
    if checked.trace is None or not np.isfinite(checked.trace).all():
        return result
    ego = checked.trace[0]
    hz = (len(ego)-1)//10
    stop = max(2., min(8., tau if tau is not None else 8.))
    start = block.road.project(*ego[2*hz, :2], calls=calls)[0]
    end = block.road.project(*ego[int(hz*stop), :2], calls=calls)[0]
    progress = float(end-start)
    required = min(3*min(LIMIT, float(ego[0, 3])), max(0., block.road.s_max-start))
    margin = progress-required
    rate = branch.plan.commands.shape[1]//10
    a = branch.plan.commands[0, 2*rate:8*rate, 0]
    speed = ego[2*hz:8*hz:hz//rate, 3]
    duration = np.clip(stop - np.arange(2*rate, 8*rate)/rate, 0., 1./rate)
    np.divide(-speed, a, out=duration, where=speed + duration*a < 0)
    result.update(collision_safe=safe, progress=progress, required_progress=required,
                  progress_margin_m=margin, needs_wait_override=margin < 0.,
                  comfort=float(duration @ (a*a)),
                  task_success=safe and (margin >= 0. or bool(branch.justified)))
    return result


def _patterns(modes, action):
    hits = [row[action]["collision"] for row in modes.values()]
    return (("none", "B1_only"), ("B0_only", "B0+B1"))[hits[0]][any(hits[1:])]


def _evaluate(block, eta, actions, regimes, run):
    actions = tuple(actions)
    if "A" not in actions or len(set(actions)) != len(actions):
        raise ValueError("evaluation requires one A baseline and unique actions")
    calls = verifier.counts()
    modes, prefixes, hashes = {}, {}, {}
    feasible = True
    for regime in regimes:
        outcomes = modes[regime] = {}
        commands = {}
        for action in actions:
            branch = run(regime, action)
            ledger = branch.calls.copy()
            checked = verifier.check(block, branch.plan, ledger, duration=10.)
            if branch.sampled is not None and checked.trace is not None:
                stride = (checked.trace.shape[1]-1)//100
                if not np.allclose(branch.sampled, checked.trace[:, ::stride], rtol=0., atol=1e-7):
                    checked = verifier.Check(verifier.Status.REPLAY_MISMATCH, "execution trace")
                    feasible = False
            out = outcomes[action] = _score(block, branch, checked, ledger)
            if branch.prefix not in prefixes:
                prefixes[branch.prefix] = None
                public = tuple((obs, issued) for obs, issued, _ in branch.log[:21])
                hashes[branch.prefix] = sha256(repr(public).encode("utf8")).hexdigest()
            out["public_prefix_hash"] = hashes[branch.prefix]
            command = branch.log[20][2][0]
            out["takeover_command"] = [command.a, command.kappa]
            # The low endpoint is still separated, so a tick in the contact
            # bracket contributes no potentially post-impact information.
            limit = 100
            if checked.event is not None:
                lo, hi = checked.event["bracket"]
                limit = 0 if hi == 0. else int(lo*10)+1
            first = branch.first_visible_tick
            out["first_visible_tick"] = first if first is not None and first < limit else None
            if out["collision"]:
                feasible &= out["tau"] > 2.
            elif not out["complete"]:
                if prefixes[branch.prefix] is None:
                    prefix = verifier.check(block, branch.plan, ledger, duration=2.)
                    prefixes[branch.prefix] = prefix.status == verifier.Status.VERIFIED
                feasible &= prefixes[branch.prefix]
            if action == "A":
                baseline = branch.log
                if regime == regimes[0]:
                    signature = out["public_prefix_hash"]
                    predicates = public_predicates(baseline[:limit])
                    visible, fork = out["first_visible_tick"], branch.fork
            out["calls"] = ledger
            for key in calls:
                calls[key] += int(ledger[key])
            commands[action] = [entry[1] for entry in branch.log]
        for action, out in outcomes.items():
            end = min(t for t in (10., out["tau"], outcomes["A"]["tau"]) if t is not None)
            out["first_action_tick"] = next(
                (i-1 for i, cmd in enumerate(commands[action])
                 if .1*i < end and cmd != baseline[i][1]), None)
    supported = len(prefixes) == 1
    eligible = supported and feasible
    safe = [a for a in actions if eligible and all(m[a]["collision_safe"] for m in modes.values())]
    task = [a for a in actions if eligible and all(m[a]["task_success"] for m in modes.values())]
    patterns = {a: _patterns(modes, a) for a in actions}
    collision = patterns["A"] != "none"
    return dict(modes=modes, supported=supported, feasible=feasible, calls=calls,
                public_prefix_hash=signature, predicates=predicates, first_visible_tick=visible,
                fork=fork, safe_actions=safe, task_actions=task, hit_patterns=patterns,
                hit_pattern=patterns["A"], A_collision=collision, A_collision_safe="A" in safe,
                A_task_success="A" in task, A_all="A" in task,
                W_collision=collision and "R_F" in safe, W_task=collision and "R_F" in task)


def evaluate(block, eta, actions=ACTIONS_V3, *, takeover_tick=20):
    """Qualify a rescue against *all* responses, preserving every raw outcome."""
    return _evaluate(block, eta, actions, REGIMES,
                     lambda m, a: replay(block, eta, a, m, takeover_tick=takeover_tick))
