"""Causal IDM v3.1, common FIFO and certified first-contact diagnostics."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from hashlib import sha256
from time import process_time
from typing import Optional

import numpy as np

from .. import verifier
from ..kinematics import Control, State
from ..phase1 import policies_v3 as v3
from ..policies import FOLLOW_DELAY, _follow, _idm, _lead, _public_fork, shield
from ..scenarios import EGO, REGIMES, follow_dist, reference
from . import lane_auth

ACTIONS_V31 = v3.ACTIONS_V3 + ("P_10", "P_15", "P_20")
DELAYS = v3.DELAYS
PULSES = {"P_10": 10, "P_15": 15, "P_20": 20}
LOCK = dict(v3.LOCK, actions=ACTIONS_V31, pulses=PULSES,
            pulse="issue-relative -4, then IDM except P_15 uses +2.5 below 6.3 else zero",
            lane="directed authorized swept union, heading <= pi/3, permitted transitions",
            diagnostic_cutoff="positive first-contact bracket lo, inclusive")
public_predicates = v3.public_predicates
_Execution = v3._Execution


@dataclass(frozen=True)
class PublicRoute:
    map_name: str
    map_version: str
    ego_map_pose: tuple
    route_lane_ids: tuple
    route_roadblock_ids: tuple
    lanes: tuple


@dataclass(frozen=True)
class PolicyObservation:
    """Input of external_policy_fn. Store per-episode planner state in memory."""

    tick: int
    ego: State
    tracks: tuple
    queue: Control
    activation_speed: float
    history: tuple
    route: PublicRoute
    memory: dict


@dataclass
class Replay(v3.Replay):
    assigned_regime: str = ""
    assigned_delay_ticks: Optional[float] = None
    raw_cue_tick: Optional[int] = None
    raw_scheduled_response_s: Optional[float] = None
    raw_first_issued_response_s: Optional[float] = None
    raw_first_physically_changed_s: Optional[float] = None
    raw_first_abort_s: Optional[float] = None
    wait_tick_ok: Optional[dict] = None
    planner_cpu_s: float = 0.
    planner_calls: int = 0
    planner_failure: Optional[str] = None
    peer_observations: tuple = ()


def _command(policy, road, station, ego, tracks, queue, activation_speed,
             target, tick, last_hazard, lookahead, calls, issue_tick=20):
    if policy not in PULSES:
        return v3._command(policy, road, station, ego, tracks, queue, activation_speed,
                           target, tick, last_hazard, lookahead, calls)
    if tick < issue_tick + PULSES[policy]:
        target = -4.
    elif policy == "P_15":
        target = 2.5 if activation_speed < 6.3 else 0.
    station, k = v3._pursuit(road, ego, station, lookahead, calls)
    return station, shield(activation_speed, queue, target, k), last_hazard


def _external(fn, observation):
    cmd = fn(observation)
    if not isinstance(cmd, Control):
        cmd = Control(*cmd)
    if not (math.isfinite(cmd.a) and math.isfinite(cmd.kappa)):
        raise ValueError("nonfinite external command")
    return shield(observation.activation_speed, observation.queue, float(cmd.a), float(cmd.kappa))


def _time(index, steps):
    tick, sub = divmod(index, steps)
    return .1*tick if sub == 0 else index/(10*steps)


def _replay(block, plan, policy, regime, delays, execution, issue_tick, external_policy_fn):
    if regime not in delays or not isinstance(issue_tick, int) or not 20 <= issue_tick <= 99:
        raise ValueError("unlocked regime or issue tick")
    if policy not in ACTIONS_V31 and not (policy == "PDM" and callable(external_policy_fn)):
        raise ValueError("unlocked action or missing PDM callback")
    delay = delays[regime]
    calls = verifier.counts()
    # Each episode owns the executed commands. No branch can mutate a
    # controlled suffix or the nominal inputs of any other branch.
    sim = execution(block, replace(plan, commands=plan.commands.copy()))
    controls = plan.commands.tolist()
    states, steps = sim.states, sim.steps
    snapshots = []
    queue = Control(*controls[0][0])
    prior = [Control(0., 0.) for _ in states]
    past_follow, prefix, log, peer_observations = [], [], [], []
    cue = first_visible = response = issued = changed = first_abort = None
    abort = False
    wait = {}
    last_hazard = -100
    station = block.s0 + 2*block.speed
    spacing0 = follow_dist(block.speed)
    follower_station = station - spacing0
    f = plan.follower
    planner_cpu_s = 0.
    planner_calls = 0
    failure = None
    if policy == "PDM":
        auth = lane_auth.for_block(block)
        route = PublicRoute(auth.map_name, auth.map_version, auth.ego_map_pose,
                            auth.route_lane_ids, auth.route_roadblock_ids,
                            tuple(replace(lane, baseline=lane.baseline.copy()) for lane in auth.lanes))
        memory = {}
    for tick in range(100):
        snapshots.append(tuple(states))
        ego = states[0]
        rays = sim.sense(tick, calls)
        tracks = tuple(sorted(rays.values()))
        if tick <= 20:
            prefix.append((tuple(states), tracks, queue))
        if tick == 20:
            fork = _public_fork(ego.v, tracks)
        if 1 in rays:
            # Source identity is used only for offline diagnostics. The
            # controller still receives anonymous, lexicographically sorted tracks.
            peer = rays[1]
            peer_observations.append((tick, ego.v-peer.speed*math.cos(peer.heading),
                                      peer.speed*math.sin(peer.heading)))
            if first_visible is None:
                first_visible = tick
            if cue is None and v3._risk(ego.v, 0., rays[1], calls):
                cue = tick
                if delay is not None:
                    response = round((cue+delay)*steps)
        gap, lead_speed = _lead(tracks)
        if 60 <= tick <= 80:
            wait[tick] = bool(gap <= 3. and abs(lead_speed) < .5)
        target = _idm(ego.v, block.speed, gap, lead_speed, 1.8, 2., 1.25, 1.6, 3.)
        executed = [Control(*c[tick]) for c in controls]
        executed[0] = queue
        for sub in range(steps):
            sim.step(0, tick*steps+sub, queue, calls)
        if tick < 20:
            queue = Control(*controls[0][tick+1])
        else:
            # PDM shadow state advances on actual A observations before k.
            # Do not invoke the external code after physical termination.
            if policy == "PDM":
                prefix_check = verifier.check(block, sim.plan, calls, duration=.1*tick)
                if prefix_check.status != verifier.Status.VERIFIED:
                    break
            start = process_time()
            planner_calls += 1
            if policy == "PDM":
                observation = PolicyObservation(tick, ego, tracks, queue, states[0].v,
                                                tuple((x, u) for x, u, _ in log), route, memory)
                try:
                    external_queue = _external(external_policy_fn, observation)
                except Exception as exc:
                    failure = type(exc).__name__ + ": " + str(exc)
                    planner_cpu_s += process_time()-start
                    break
            if policy == "PDM" and tick >= issue_tick:
                station, _ = v3._pursuit(block.road, ego, station, sim.lookahead(ego.v), calls)
                queue = external_queue
            else:
                station, queue, last_hazard = _command(
                    policy if tick >= issue_tick else "A", block.road, station, ego,
                    tracks, queue, states[0].v, target, tick, last_hazard,
                    sim.lookahead(ego.v), calls, issue_tick)
            planner_cpu_s += process_time()-start
        if f >= 0:
            follower = states[f]
            if tick >= 20:
                follower_station, steer = v3._pursuit(
                    block.road, follower, follower_station, sim.lookahead(follower.v), calls)
            spacing = station - follower_station if tick >= 20 else spacing0
            past_follow.append(_follow(ego.v, follower.v, spacing, block.speed) if f in rays else 0.)
            if tick >= 20:
                executed[f] = shield(follower.v, prior[f], past_follow[tick-FOLLOW_DELAY], steer)
            for sub in range(steps):
                sim.step(f, tick*steps+sub, executed[f], calls)
        nominal = executed[1]
        if response is not None and response < (tick+1)*steps:
            executed[1], abort = v3._yield(block, plan, ego, states[1], prior[1],
                                           nominal, abort, sim.lookahead(states[1].v), calls)
        for sub in range(steps):
            index = tick*steps + sub
            responsive = response is not None and index >= response
            other = executed[1] if responsive else nominal
            if responsive:
                if issued is None:
                    issued = _time(index, steps)
                if abort and first_abort is None:
                    first_abort = _time(index, steps)
                # E3 nominal commands traverse the identical servo. Lag
                # alone must never register as a physical response.
                if changed is None:
                    base = sim.nominal_peer(nominal) if steps > 1 else nominal
            sim.step(1, index, other, calls)
            if responsive and changed is None:
                a, k = sim.plan.commands[1, index]
                if abs(a-base.a) > 1e-12 or abs(k-base.kappa) > 1e-12:
                    changed = _time(index, steps)
        log.append(((ego, tracks), executed[0], (queue, target, last_hazard)))
        prior = executed
    if len(log) == 100:
        snapshots.append(tuple(states))
    sampled = np.array([[(s.x, s.y, s.theta, s.v) for s in row]
                        for row in snapshots]).transpose(1, 0, 2)
    scheduled = _time(response, steps) if response is not None else None
    return Replay(sim.plan, tuple(prefix), fork, len(wait) == 21 and all(wait.values()), log,
                  cue, calls, first_visible, issued, abort, sampled,
                  assigned_regime=regime, assigned_delay_ticks=delay, raw_cue_tick=cue,
                  raw_scheduled_response_s=scheduled, raw_first_issued_response_s=issued,
                  raw_first_physically_changed_s=changed, raw_first_abort_s=first_abort,
                  wait_tick_ok=wait, planner_cpu_s=planner_cpu_s, planner_calls=planner_calls,
                  planner_failure=failure, peer_observations=tuple(peer_observations))


def replay_plan(block, plan, policy, regime, *, takeover_tick=20, external_policy_fn=None):
    return _replay(block, plan, policy, regime, DELAYS, _Execution, takeover_tick,
                   external_policy_fn)


def replay(block, eta, policy, regime, **kwargs):
    return replay_plan(block, reference(block, eta), policy, regime, **kwargs)


def _cutoff(checked):
    if checked.event is not None:
        return float(checked.event["bracket"][0])
    return 10. if checked.status == verifier.Status.VERIFIED else 0.


def _diagnostics(branch, cutoff):
    def retained(t):
        return t if t is not None and cutoff > 0. and t <= cutoff else None

    def tick(t):
        return t if t is not None and retained(.1*t) is not None else None

    valid = cutoff >= 8. and all(branch.wait_tick_ok.get(k, False) for k in range(60, 81))
    observed = [(i, c, v) for i, c, v in branch.peer_observations if tick(i) is not None]
    return dict(assigned_regime=branch.assigned_regime,
                assigned_delay_ticks=branch.assigned_delay_ticks,
                raw_cue_tick=branch.raw_cue_tick,
                raw_scheduled_response_s=branch.raw_scheduled_response_s,
                raw_first_issued_response_s=branch.raw_first_issued_response_s,
                raw_first_physically_changed_s=branch.raw_first_physically_changed_s,
                raw_first_abort_s=branch.raw_first_abort_s, wait_tick_ok=branch.wait_tick_ok,
                realized_cue_tick=tick(branch.raw_cue_tick),
                realized_scheduled_response_s=retained(branch.raw_scheduled_response_s),
                realized_first_issued_response_s=retained(branch.raw_first_issued_response_s),
                realized_first_physically_changed_s=retained(branch.raw_first_physically_changed_s),
                realized_first_abort_s=retained(branch.raw_first_abort_s),
                first_visible_tick=tick(branch.first_visible_tick),
                first_hazard_tick=tick(branch.raw_cue_tick),
                first_high_closing_tick=next((i for i, c, _ in observed if c > 4.), None),
                peak_closing_mps=max((c for _, c, _ in observed), default=None),
                peak_abs_lateral_mps=max((abs(v) for _, _, v in observed), default=None),
                wait_window_valid=bool(valid), justified_wait=bool(valid),
                certified_separation_cutoff_s=cutoff)


def _ego_trace(branch, checked):
    """End at the exact event pose, including for external-only collisions."""
    trace = checked.trace[0]
    hz = (len(trace)-1)//10
    step = 1 if getattr(branch.plan, "command_period", .1) == .01 else 5
    dt = step/hz
    if not checked.event:
        return trace[::step], dt
    stop = checked.event["tau"]
    idx = int(stop*hz)
    last = idx - idx % step
    rows = trace[:last+1:step]
    if stop > last/hz:
        j = (branch.plan.commands.shape[1] * idx)//(10*hz)
        cmd = branch.plan.commands[0, min(j, branch.plan.commands.shape[1]-1)]
        endpoint = verifier.at_time(trace[idx], cmd, stop - idx/hz)
        rows = np.vstack((rows, endpoint))
    return rows, dt


def _score(block, branch, checked, calls, auth=None):
    diag = _diagnostics(branch, _cutoff(checked))
    # Preserve the frozen task progress and comfort definitions, with the
    # wait override recomputed from only certified observations.
    out = v3._score(block, replace(branch, justified=diag["justified_wait"]), checked, calls)
    event = checked.event
    hit = bool(out["collision"])
    tie = bool(event and event["tie"])
    lane, reason, unknown = False, "unverified_trace", True
    if checked.trace is not None and (event or out["complete"] or not out["censored"]):
        rows, dt = _ego_trace(branch, checked)
        auth = lane_auth.for_block(block) if auth is None else auth
        lane, reason, unknown = lane_auth.check_ego_lane_authorization(auth, rows, EGO, dt)
    out.update(diag)
    out.update(cue_tick=diag["realized_cue_tick"], response_s=diag["realized_first_issued_response_s"],
               aborted=diag["realized_first_abort_s"] is not None,
               bracket=event["bracket"] if event else None, collision_tie_censored=tie,
               ego_collision=hit and not tie and 0 in event["pair"],
               external_only_collision=hit and not tie and 0 not in event["pair"],
               all_pair_collision=hit, road_offroad=out["offroad"], lane_authorized=lane,
               lane_failure_reason=reason, lane_auth_unknown=unknown, lane_failure=not lane,
               drivable_collision_safe=out["collision_safe"],
               drivable_task_success=out["task_success"],
               collision_safe=out["collision_safe"] and lane, task_success=out["task_success"] and lane,
               planner_cpu_s=branch.planner_cpu_s, planner_calls=branch.planner_calls,
               planner_failures=int(branch.planner_failure is not None))
    return out


def _digest(value):
    return sha256(repr(value).encode("utf8")).hexdigest()


def _evaluate(block, plan, actions, delays, execution, takeover_tick, external_policy_fn):
    actions = tuple(actions)
    baseline = "A" if "A" in actions else "PDM"
    if baseline not in actions or len(set(actions)) != len(actions):
        raise ValueError("evaluation requires a baseline and unique actions")
    calls = verifier.counts()
    modes, prefixes, predicates = {}, {}, {}
    auth = lane_auth.for_block(block)
    feasible = True
    for regime in delays:
        outcomes = modes[regime] = {}
        logs = {}
        for action in actions:
            branch = _replay(block, plan, action, regime, delays, execution,
                             takeover_tick, external_policy_fn)
            ledger = branch.calls.copy()
            if branch.planner_failure:
                checked = verifier.Check(verifier.Status.UNSUPPORTED_MODE, branch.planner_failure)
            else:
                checked = verifier.check(block, branch.plan, ledger, duration=10.)
                if checked.trace is not None:
                    stride = (checked.trace.shape[1]-1)//100
                    samples = checked.trace[:, ::stride][:, :branch.sampled.shape[1]]
                    if not np.allclose(samples, branch.sampled, rtol=0., atol=1e-7):
                        checked = verifier.Check(verifier.Status.REPLAY_MISMATCH, "execution trace")
            out = outcomes[action] = _score(block, branch, checked, ledger, auth)
            if branch.prefix not in prefixes:
                public = tuple(((states[0], tracks), command)
                               for states, tracks, command in branch.prefix)
                prefix_ok = out["complete"] or (out["collision"] and _cutoff(checked) >= 2.)
                if not prefix_ok:
                    prefix_ok = verifier.check(block, branch.plan, ledger, duration=2.).status == (
                        verifier.Status.VERIFIED)
                prefixes[branch.prefix] = _digest(branch.prefix), _digest(public), prefix_ok
            out["prefix_hash"], out["public_prefix_hash"], prefix_ok = prefixes[branch.prefix]
            out["prefix_feasible"] = prefix_ok and checked.status != verifier.Status.REPLAY_MISMATCH
            feasible &= out["prefix_feasible"]
            out["takeover_command"] = None
            if len(branch.log) > takeover_tick and _cutoff(checked) >= .1*takeover_tick:
                # The invariant for a switch at k concerns the entire actual
                # A prefix through k. Histories can diverge after tick 20.
                if takeover_tick > 20:
                    out["public_prefix_hash"] = _digest(tuple(
                        (obs, executed) for obs, executed, _ in branch.log[:takeover_tick+1]))
                cmd = branch.log[takeover_tick][2][0]
                out["takeover_command"] = [cmd.a, cmd.kappa]
            if action == baseline:
                cutoff = _cutoff(checked)
                limit = sum(.1*k <= cutoff for k in range(len(branch.log))) if cutoff > 0 else 0
                predicates[regime] = public_predicates(branch.log[:limit])
                if regime == next(iter(delays)):
                    signature = out["public_prefix_hash"]
                    visible = out["first_visible_tick"]
                    fork = branch.fork if limit > 20 else None
            out["calls"] = ledger
            for key in calls:
                calls[key] += int(ledger[key])
            logs[action] = branch.log
        for action, out in outcomes.items():
            cutoff = min(out["certified_separation_cutoff_s"],
                         outcomes[baseline]["certified_separation_cutoff_s"])
            out["first_action_tick"] = next(
                (i-1 for i, (x, y) in enumerate(zip(logs[action], logs[baseline]))
                 if .1*i <= cutoff and x[1] != y[1]), None)
    supported = len(prefixes) == 1
    eligible = supported and feasible

    def robust(key):
        return [a for a in actions if eligible and all(m[a][key] for m in modes.values())]

    safe, task = robust("collision_safe"), robust("task_success")
    patterns = {a: v3._patterns(modes, a) for a in actions}
    root = [m[a] for m in modes.values() for a in (baseline, "R_F") if a in actions]
    valid = eligible and not any(o["censored"] for o in root)
    valid_ego = valid and not any(o["collision_tie_censored"] or o["lane_auth_unknown"] for o in root)
    collision = any(m[baseline]["ego_collision"] for m in modes.values())
    w = valid_ego and collision and "R_F" in safe
    return dict(modes=modes, supported=supported, feasible=feasible, calls=calls,
                public_prefix_hash=signature, predicates=predicates[next(iter(delays))],
                predicates_by_regime=predicates, first_visible_tick=visible, fork=fork,
                safe_actions=safe, task_actions=task,
                drivable_safe_actions=robust("drivable_collision_safe"),
                drivable_task_actions=robust("drivable_task_success"),
                hit_patterns=patterns, hit_pattern=patterns[baseline],
                A_collision=collision, A_collision_safe=baseline in safe, A_task_success=baseline in task,
                A_all=baseline in task, eligible_ego=valid_ego, W_ego=w, W_collision=w,
                W_task=w and "R_F" in task,
                W_allpair=valid and patterns[baseline] != "none" and "R_F" in safe)


def evaluate_plan(block, plan, actions=ACTIONS_V31, *, takeover_tick=20, external_policy_fn=None):
    return _evaluate(block, plan, actions, DELAYS, _Execution, takeover_tick, external_policy_fn)


def evaluate(block, eta, actions=ACTIONS_V31, **kwargs):
    return evaluate_plan(block, reference(block, eta), actions, **kwargs)
