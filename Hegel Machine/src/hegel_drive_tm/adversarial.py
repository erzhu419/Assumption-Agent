"""Synthetic known-answer tests kept separate from regular recovery.

Low-level geometry fixtures use scripted commands only as inputs to the
independent trajectory checker. Only regenerated reference histories are
ever submitted to the inverse or admitted as reference events.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np
import shapely

from . import verifier
from .blocks import Block
from .geometry import Motion, first_contact, separation
from .kinematics import Body, Control, State, advance, inverse, segments
from .policies import observe, replay
from .road import Road
from .scenarios import CAR, EGO, Plan, bounds, evaluate, reference
from .solvers import inverse_attempt
from .verifier import Status, check, counts, verify

CATEGORIES = ("analytic_impossibility", "side_first", "between_tick", "earlier_third_party",
              "corner_excursion", "stop_dwell", "grazing_or_simultaneous", "pending_reaction")
COAST = Control(0., 0.)
FRONT = EGO.offset + EGO.length / 2 + CAR.length / 2 - CAR.offset
REAR = EGO.length / 2 - EGO.offset + CAR.length / 2 + CAR.offset


def _block(road, kind, side=1):
    width = (3.4, 4., 6., 0.)[kind]
    return Block("lab-%d" % kind, "lab", kind, road, 0., 7., side, width, False,
                 bounds(kind, 7., width))


def _script(rows, bodies):
    return Plan(np.asarray(rows, dtype=float), np.zeros((len(rows), 100, 2)), bodies)


def _sweep(block, plan, duration, expected, pair, other=None):
    """Compare two independent brackets with a known linear-motion answer."""
    actors = {i: Motion(State(*row), b, COAST)
              for i, (row, b) in enumerate(zip(plan.reset.tolist(), plan.bodies))}
    fast = first_contact(actors, duration)
    checked = check(block, plan, counts(), duration=duration)
    event = checked.event

    def brackets(lo, hi):
        return lo - 1e-10 <= expected <= hi + 1e-10 and hi - lo <= .0005

    # Bracket endpoints decide which of two simultaneous contacts is listed
    # first. Both detectors must identify the tie and the fast detector must
    # report the complete tied set.
    expected_pairs = {pair} if other is None else {pair, other}
    ok = (fast is not None and checked.status == Status.EVENT_MISS
          and {fast.pair, *fast.simultaneous} == expected_pairs
          and tuple(event["pair"]) in expected_pairs and event["tie"] == (other is not None)
          and brackets(fast.lo, fast.hi) and brackets(*event["bracket"]))
    return ok, dict(expected=expected, expected_pairs=sorted(expected_pairs), status=checked.status,
                    bracket=event and event["bracket"], pair=event and event["pair"],
                    fast_bracket=[fast.lo, fast.hi] if fast else None,
                    tied=bool(fast and fast.simultaneous and event and event["tie"]))


def _impossible(block, i):
    # These contradict the time window, a speed domain, or the cruise
    # driver's reachable disk, independently of any possible opponent.
    tau = 3. + .05 * i
    states = [[7. * tau, 0., 0., 7.], [7. * tau + FRONT, 0., 0., 5.]]
    # Independent query bounds include the locked verifier residuals.
    speed_bounds = [-.02 - 1e-9, 16. + .02 + 1e-9]
    if i % 4 == 0:
        tau = 5.6 + .01 * i
        quantity, outer, value = "first_hit_s", [2.3 - .002 - 1e-9, 5.5 + .002 + 1e-9], tau
    elif i % 4 == 1:
        states[1][3] = 17. + .1 * i
        quantity, outer, value = "speed_1", speed_bounds, states[1][3]
    elif i % 4 == 2:
        states[0][3] = -1. - .1 * i
        quantity, outer, value = "speed_0", speed_bounds, states[0][3]
    else:
        states[0][0] += i
        limit = 7. * (tau + .002) + .02 * math.sqrt(2) + 1e-6
        quantity, outer, value = "ego_displacement_m", [0., limit], states[0][0]
    z = dict(tau=tau, states=states, pair=[0, 1], chart="front_first", branch=block.token,
             point=[states[0][0] + EGO.offset + EGO.length / 2, 0.], yaw=[0., 0.])
    attempt = inverse_attempt(block, z)
    proof = attempt.get("proof", {})
    ok = (attempt["status"] == Status.PROVED_EMPTY and proof.get("quantity") == quantity
          and proof.get("outer") == outer and proof.get("requested") == value
          and (value < outer[0] or value > outer[1]))
    return ok, dict(status=attempt["status"], proof=proof, query=z)


def _side_first(block, i):
    block = replace(block, side=1 if i % 2 else -1)
    eta = [-1.7 + .18 * i, 6.5, 1.4 + .01 * i, 3.6, 0.]
    planted = verify(block, eta, refined=True)
    if planted.status != Status.VERIFIED:
        return False, dict(status=planted.status, eta=eta)
    z = {key: planted.event[key] for key in
         ("tau", "states", "yaw", "point", "pair", "chart", "normal", "features")}
    z.update(branch=block.token, family="committed-v1")
    if z["chart"] != "side_first" or not planted.event["d_dot_n"] < -.25:
        return False, dict(status=planted.status, eta=eta, chart=z["chart"],
                           d_dot_n=planted.event["d_dot_n"])
    attempt = inverse_attempt(block, z)
    audit = (verify(block, attempt["eta"], z, refined=True)
             if attempt["status"] == Status.VERIFIED else None)
    ok = audit is not None and audit.status == Status.VERIFIED
    return ok, dict(eta=eta, side=block.side, status=attempt["status"],
                    audit=audit and audit.status, chart=z["chart"], tau=z["tau"])


def _between_ticks(block, i):
    # Opposing compact probes pass completely between 0 and 50 ms. These
    # are collision-kernel fixtures, not pedestrian trajectories.
    v, t = 14. + .1 * i, .024 + .0001 * i
    size = Body(.6, .6)
    plan = _script([(0., 0., 0., v), (2*v*t, 0., math.pi, v)], (size, size))
    result, data = _sweep(block, plan, .1, t - .3 / v, (0, 1))
    path = verifier.integrate(plan, .1, .01, counts())
    gaps = [separation(State(*a), size, State(*b), size) for a, b in zip(*path[:, ::5])]
    return result and min(gaps) > 0, dict(data, sampled_gaps=gaps, speed=v)


def _third_party(block, i):
    if i % 2 == 0:
        # A faster follower reaches the ego's rear before its front hits a lead.
        t = .15 + .01 * i
        plan = _script([(0., 0., 0., 7.), (FRONT + 4.9, 0., 0., 0.),
                        (-REAR - 7*t, 0., 0., 14.)], (EGO, CAR, CAR))
        plan.follower = 2
        pair = (0, 2)
    else:
        # A crossing peer strikes a small static box before reaching ego.
        height = 3. + .04*i
        y0 = EGO.width/2 + CAR.offset + CAR.length/2 + 6*.7
        t = (y0 - CAR.offset - CAR.length/2 - height - .3) / 6
        plan = _script([(0., 0., 0., 7.), (6., y0, -math.pi/2, 6.),
                        (6., height, 0., 0.)], (EGO, CAR, Body(.6, .6)))
        plan.static = 2
        pair = (1, 2)
    primary = _script(plan.reset[:2], plan.bodies[:2])
    primary_ok, baseline = _sweep(block, primary, 1., .7, (0, 1))
    ok, data = _sweep(block, plan, 1., t, pair)
    return primary_ok and ok and t < .7, dict(data, primary_only=baseline["bracket"])


def _corner(block, i):
    angle = .18 + .01*i
    protrusion = .01 + .01*i
    y = (14. + protrusion - (EGO.length/2 + EGO.offset)*math.sin(angle)
         - EGO.width/2 * math.cos(angle))
    plan = _script([(0., y, angle, 0.)], (EGO,))
    corners = verifier.vertices(plan.reset[0], EGO)
    outside = int(sum(~shapely.contains_xy(block.road.area, *corners.T)))
    result = check(block, plan, counts(), duration=.1)
    ok = (outside == 1 and shapely.contains_xy(block.road.area, 0., y)
          and result.status == Status.CONSTRAINT_VIOLATION and result.offroad)
    return ok, dict(angle=angle, protrusion=protrusion, outside=outside, status=result.status)


def _dwell(block, i):
    brake = Control(-3., 0.)
    v = .05 + .011*i
    start = State(0., 0., 0., v)
    pieces = segments(start, brake, .1)
    plan = _script([(0., 0., 0., v)], (EGO,))
    plan.commands[0, :, 0] = brake.a
    result = check(block, plan, counts(), duration=.3)
    rest = result.trace[0, 10:]
    x = v*v/6
    ok = (len(pieces) == 2 and pieces[1].mode == "STOP_DWELL"
          and abs(pieces[0].h - v/3) < 1e-12 and abs(pieces[1].end.x - x) < 1e-12
          and result.status == Status.VERIFIED and np.allclose(rest, [x, 0., 0., 0.], atol=1e-12))
    return ok, dict(speed=v, t_stop=pieces[0].h, expected_station=x,
                    achieved_station=float(rest[-1, 0]), status=result.status)


def _degenerate(block, i):
    if i % 2:
        # Both bumpers reach a different vehicle at exactly the same time.
        t = .04 + .002*i
        plan = _script([(0., 0., 0., 7.), (FRONT + 7*t, 0., 0., 0.),
                        (-REAR - 7*t, 0., 0., 14.)], (EGO, CAR, CAR))
        ok, data = _sweep(block, plan, .1, t, (0, 1), (0, 2))
        return ok and data["tied"], dict(data, kind="simultaneous")
    # At 4.5 s the closing speed is positive but below the regularity floor.
    speed = .08 + .004*i
    eta = [FRONT + (.71 + speed) * 2.25, 6.29, 2., 3.5, (.71 - speed) / 4.5]
    result = verify(block, eta)
    e = result.event
    ok = (result.status == Status.UNSUPPORTED_MODE and e and e["chart"] == "grazing"
          and abs(e["d_dot_n"] + speed) < .0001)
    return ok, dict(kind="grazing", eta=eta, status=result.status, rate=e and e["d_dot_n"])


def _pending(block, i):
    speed = 4. + .04*i
    eta = [FRONT + (7. - speed)*2.86, speed, 2., 3.5, 0.]
    committed, early, pending = (replay(block, eta, "A", mode)
                                 for mode in ("B0_commit", "B1_0.4", "B1_0.8"))
    # The cue first occurs at tick 14. One response is still pending at
    # takeover, the other has already physically altered the prefix.
    changed = np.flatnonzero(np.any(
        committed.plan.commands[1] != pending.plan.commands[1], axis=1))
    downstream = evaluate(block, eta)
    ok = (early.cue_tick == pending.cue_tick == 14 and len(changed) > 0 and changed[0] == 22
          and committed.prefix == pending.prefix and committed.log[:21] == pending.log[:21]
          and early.prefix != committed.prefix and not downstream["supported"])
    return ok, dict(eta=eta, cue=pending.cue_tick, first_change=int(changed[0]) if len(changed) else None,
                    same_pending_prefix=committed.prefix == pending.prefix,
                    rejected_early=not downstream["supported"])


def _twins(block):
    """Incompatible first commands under identical sensing and a pinned queue.

    All three vehicles coast for one tick. The hidden script then either
    brakes both neighbours or coasts both. With a 2 mm bumper gap, the
    front constraint requires a < -0.8 in the first world and the rear
    constraint requires a > -0.4 in the second. This fixture only tests
    the information constraint. It is never counted as a policy finding.
    """
    gap = .002
    rows = [(0., 0., 0., 7.), (FRONT + gap, 0., 0., 7.), (-REAR - gap, 0., 0., 7.)]
    worlds = []
    histories = []
    for other in (-1.2, 0.):
        outcomes = []
        for ego in (-1.2, 0.):
            plan = _script(rows, (EGO, CAR, CAR))
            plan.commands[:, 1, 0] = [ego, other, other]
            result = check(block, plan, counts(), duration=.2)
            histories.append(tuple(observe([State(*s) for s in step], plan.bodies)
                                   for step in result.trace[:, :11].transpose(1, 0, 2)))
            outcomes.append(result.event["pair"] if result.status == Status.EVENT_MISS
                            else result.status.value)
        worlds.append(outcomes)
    same = all(h == histories[0] for h in histories)
    front_limit, rear_limit = -1.2 + 2*gap/.1**2, -2*gap/.1**2
    ok = (same and front_limit < rear_limit
          and worlds == [["VERIFIED", [0, 1]], [[0, 2], "VERIFIED"]])
    return ok, dict(identical_observations=same, outcomes=worlds,
                    upper_in_braking_world=front_limit, lower_in_coasting_world=rear_limit)


def _positive_gap(block):
    # Relative speed vanishes at 5 s. A one-centimetre gap remains
    # even then, and the lead subsequently draws away.
    eta = [FRONT + .01 + .72*2.5, 6.28, 2., 3.5, .144]
    result = verify(block, eta)
    full = check(block, reference(block, eta), counts())
    closest = full.trace[:2, 500]
    gap = separation(State(*closest[0]), EGO, State(*closest[1]), CAR)
    return (result.status == Status.EVENT_MISS and result.event is None
            and full.status == Status.VERIFIED and abs(gap-.01) < 1e-10), dict(
                status=result.status, minimum_gap=gap, full_horizon=full.status)


def _ambiguous_branch(block):
    # Same physical prefix, two feasible route continuations after station 30.
    s = np.arange(-50., 71.)
    angle = .012 * np.maximum(0., s - 30.)
    route = np.column_stack((np.minimum(s, 30.) + np.sin(angle)/.012,
                             (1. - np.cos(angle))/.012, angle, .012*(s > 30.)))
    alternate = replace(block, token="opposite-exit", road=Road(s, route, block.road.area))
    eta = [FRONT + 9., 4., 2., 3.5, 0.]
    event = verify(block, eta).event
    same = verify(alternate, eta, event).status == Status.VERIFIED
    different = math.dist(block.road.at(70.)[:2], alternate.road.at(70.)[:2]) > 5.
    query = dict(event, branch=[block.token, alternate.token])
    replay_result = verify(block, eta, query)
    data = dict(branch=query["branch"], common_event=same, exits_differ=different,
                replay=replay_result.status)
    # An inverse timeout must never mask a failed independent oracle.
    if not (same and different and replay_result.status == Status.REPLAY_MISMATCH):
        return False, data
    data["solver"] = inverse_attempt(block, query)["status"]
    return data["solver"] == Status.UNSUPPORTED_MODE, data


def _tampering(block):
    eta = [FRONT + 9., 4., 2., 3.5, 0.]
    plan = reference(block, eta)
    accepted = verify(block, eta, submitted=plan)
    plan.commands[1, 11, 0] += .02
    control = verify(block, eta, submitted=plan)
    plan = reference(block, eta)
    plan.reset[0, 0] += .01
    reset = verify(block, eta, submitted=plan)
    ok = (accepted.status == Status.VERIFIED and control.status == Status.REPLAY_MISMATCH
          and reset.status == Status.PREFIX_MISMATCH)
    return ok, dict(original=accepted.status, hidden_control=control.status, changed_reset=reset.status)


def _arc(k):
    start = State(0., 0., 0., 5.)
    command = Control(0., k)
    end = advance(start, command, 2.)
    target = ((math.sin(10*k)/k, (1-math.cos(10*k))/k, 10*k, 5.) if k
              else (10., 0., 0., 5.))
    recovered = inverse(end, command, 2.)
    plan = _script([(0., 0., 0., 5.)], (EGO,))
    plan.commands[:, :, 1] = k
    audit = verifier.integrate(plan, 2., .005, counts())[0, -1]
    errors = [math.dist((end.x, end.y, end.theta, end.v), target),
              math.dist((recovered.x, recovered.y, recovered.theta, recovered.v), (0., 0., 0., 5.)),
              math.dist(audit, target)]
    return max(errors) < 1e-9, dict(kappa=k, target=target, errors=errors)


def _longitudinal_bound():
    # A free-command relaxation with one tick of unavoidable coasting
    # and maximal braking gives a lower bound even when jerk is enforced.
    v = 9.
    lower = .1*v + v*v/12.
    initial = State(0., 0., 0., v)
    delayed = advance(initial, COAST, .1)
    actual = advance(delayed, Control(-6., 0.), 2.)
    plan = _script([(0., 0., 0., v)], (EGO,))
    plan.commands[0, 1:, 0] = -np.minimum(np.arange(1, 100)*1.2, 6.)
    ramp = verifier.integrate(plan, 3., .01, counts())[0, -1]
    return (abs(lower-actual.x) < 1e-12 and actual.v == 0.
            and ramp[0] > lower and ramp[3] == 0.), dict(
                lower=lower, relaxed_stop=actual.x, jerk_limited_stop=float(ramp[0]))


def _invariances(road):
    block = replace(_block(road, 1), follower=True)
    early = [5., 2., .8, 3.]
    late = [5., 2., 2.2, 3.]
    tagged = SimpleNamespace(**vars(replace(block, token="other", parent="different",
                                             log_name="renamed", timepoint=123)),
                             terminal=(9., 0.), future_collision=True,
                             event_clock=3.8, latent_mode="yield", reference_plan="secret")
    results = []
    for policy in ("A", "R"):
        def log(eta):
            return replay(block, eta, policy, "B1_0.8").log

        # Compare observations, executed actions and memory through tick 26.
        # The pedestrian first becomes distinguishable after takeover at 20.
        common_ticks = 27
        same = verifier.verify_suffix_invariance(log, early, late, common_ticks)
        different = log(early)[common_ticks:] != log(late)[common_ticks:]
        results.append(("suffix_invariance", same and different,
                        dict(policy=policy, common_ticks=common_ticks, suffix_differs=different)))

        def tagged_log(context):
            return replay(context, early, policy, "B1_0.8").log

        same = verifier.verify_future_metadata_invariance(tagged_log, block, tagged)
        results.append(("future_metadata_invariance", same, dict(policy=policy)))

    def batch(order):
        return {k: replay(block, early, *k).log for k in order}

    order = tuple((p, m) for p in ("A", "R") for m in ("B0_commit", "B1_0.4", "B1_0.8"))
    results.append(("permutation_invariance", verifier.verify_permutation_invariance(batch, order),
                    dict(order=order)))
    return results


def run():
    """Return every fixture outcome, counting even a failed or unsupported test."""
    road = Road.synthetic()
    merge = _block(road, 0)
    lead = _block(road, 3)  # zero-width straight limit for longitudinal oracles
    cases = []
    counts_by_name = Counter()
    violations = []
    timeouts = []

    def record(category, ok, data):
        index = counts_by_name[category]
        counts_by_name[category] += 1
        name = "%s-%02d" % (category, index)
        cases.append(dict(name=name, category=category, passed=bool(ok), **data))
        if not ok:
            # The route ambiguity oracle records its inverse under "solver".
            if Status.BUDGET_EXHAUSTED in (data.get("status"), data.get("solver"), data.get("audit")):
                timeouts.append(name)
            else:
                violations.append(name)

    for category, fixture, context in zip(
            CATEGORIES,
            (_impossible, _side_first, _between_ticks, _third_party,
             _corner, _dwell, _degenerate, _pending),
            (lead, merge, lead, lead, lead, lead, lead, lead)):
        for i in range(20):
            record(category, *fixture(context, i))

    record("hidden_twins", *_twins(lead))
    record("positive_gap", *_positive_gap(lead))
    record("route_ambiguity", *_ambiguous_branch(lead))
    record("replay_tampering", *_tampering(lead))
    record("longitudinal_lower_bound", *_longitudinal_bound())
    for name, k in (("constant_curvature", .08), ("reflected_turn", -.08), ("zero_curvature", 0.)):
        record(name, *_arc(k))
    for result in _invariances(road):
        record(*result)
    return dict(passed=all(c["passed"] for c in cases), cases=cases, counts=dict(counts_by_name),
                integrity_violations=violations, timeouts=timeouts)
