"""Four budgeted proposals on exactly the same physical domain.

The inverse functions receive a block (map, bounds and reset constants) and
terminal coordinates only. They have no access to policy outcomes.
"""
from __future__ import annotations

import hashlib
import math
from time import process_time

import numpy as np

from .geometry import contact, distances
from .kinematics import Control, State, inverse
from .scenarios import CAR, EGO, WALKER, cross_station, nominal, opponent, pose, reference
from .verifier import FIRST_HIT_MAX, FIRST_HIT_MIN, TOLERANCES, Status, counts, residual, verify

LOCK = {
    "version": 2, "seed": 20261222, "draws": 8, "cpu_s": .5, "inverse_ms": 50,
    "road_calls": "per station interpolated or queried, plus each projection",
    "F": "two uniform then 25% uniform else best +/- quarter box, first ties",
    "terminal": "eight time/speed strata, alternating longitudinal/lateral feature",
    "polish": "bounded scaled damped least squares, up to four iterations, "
              "one half-step on non-decrease",
    "streams": "sha256(seed,block,channel,draw), no stochastic driving policies",
    "F_gap_tolerance_m": .001,
    "solver_dt": .05, "verification_dt": .01, "audit_dt": .005,
}


def rng_for(token, channel, draw):
    key = f"{LOCK['seed']}:{token}:{channel}:{draw}".encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))


def _clip(x, box):
    return [min(b, max(a, float(z))) for z, (a,b) in zip(x,box)]


def _endpoint(initial, commands, t, calls):
    """Fast analytic composition. One arc per constant command, no GEOS."""
    x, y, h, v = initial
    j = max(0, math.ceil(t*10-1e-10)-1)
    a, k = commands[:j+1].T
    step = np.full(j+1, .1)
    step[-1] = t - .1*j
    dv = a * step
    end = np.cumsum(dv) + v
    if end.min() < -1e-8:
        raise ValueError("terminal after stop")
    ds = (end - .5*dv) * step
    yaw = k*ds
    heading = h + np.cumsum(yaw)
    mid = heading - .5*yaw
    chord = ds * np.sinc(yaw / (2*math.pi))
    calls["dynamics"] += j+1
    return np.array([x+chord@np.cos(mid), y+chord@np.sin(mid), heading[-1],
                     end[-1], k[-1]*end[-1]])


def _reverse_phase(fraction):
    """Inverse of the monotone lane-change polynomial."""
    low, high = 0., 1.
    for _ in range(24):
        u = (low+high)/2
        if 1-u**3*(10+u*(-15+6*u)) > fraction:
            low = u
        else:
            high = u
    return (low+high)/2


def impossibility(block, z, calls=None):
    """Bound the requested coordinates, including all accepted replay residuals."""
    lo = FIRST_HIT_MIN - TOLERANCES["tau"] - 1e-9
    hi = FIRST_HIT_MAX + TOLERANCES["tau"] + 1e-9
    if z["tau"] < lo or z["tau"] > hi:
        return dict(quantity="first_hit_s", outer=[lo, hi], requested=z["tau"])
    for i, state in enumerate(z["states"]):
        cap = 4.5 if i == 1 and block.stratum == 1 else 16.
        lo = -TOLERANCES["speed"] - 1e-9
        hi = cap + TOLERANCES["speed"] + 1e-9
        if state[3] < lo or state[3] > hi:
            return dict(quantity=f"speed_{i}", outer=[lo, hi], requested=state[3])
    # The cruise driver's Euclidean displacement cannot exceed path length.
    # Position residuals are componentwise, so allow the diagonal error.
    start = pose(block.road, block.s0, calls=calls)
    distance = math.dist(start[:2],z["states"][0][:2])
    bound = ((z["tau"] + TOLERANCES["tau"]) * block.speed
             + TOLERANCES["position"] * math.sqrt(2) + 1e-6)
    if distance > bound:
        return dict(quantity="ego_displacement_m", outer=[0., bound], requested=distance)
    return None


def backward(block, z, calls):
    t = z["tau"]
    x, y, h, v = z["states"][1]
    kind = block.stratum
    road = block.road
    eta = [(lo+hi)/2 for lo, hi in block.box]
    if kind == 1:
        # A cruise endpoint admits many waits. Pick a central wait from the
        # displacement budget, then invert all active walk segments exactly.
        cx, cy, th, _ = road.at(cross_station(block), calls=calls)
        d = ((y-cy)*math.cos(th)-(x-cx)*math.sin(th))*block.side
        eta[3] = block.box[3][1]
        eta[1] = v
        eta[2] = round(t - (eta[0]-d)/max(.1,v) - v/(2*eta[3]),1)
        eta = _clip(eta, block.box)
        initial, cmd = opponent(block, eta, calls=calls)
        achieved = _endpoint(initial,cmd,t,calls)
        eta[0] += block.side*((y-achieved[1])*math.cos(th)-(x-achieved[0])*math.sin(th))
    elif kind == 2:
        cx, cy, th, _ = road.at(cross_station(block), calls=calls)
        d = block.side*((y-cy)*math.cos(th)-(x-cx)*math.sin(th))
        a = (d+v*t-eta[0])*2/t**2
        a = min(block.box[-1][1], (v-block.box[1][0])/t,
                max(block.box[-1][0], (v-block.box[1][1])/t, a))
        start = inverse(State(x,y,h,v),Control(a,0.),t)
        eta = [d+(v+start.v)*t*.5,start.v,a]
        calls["dynamics"] += 1
    else:
        _,d,th,k = road.project(x, y, calls=calls)
        a = min(block.box[-1][1], (v-block.box[1][0])/t,
                max(block.box[-1][0], (v-block.box[1][1])/t, 0.))
        if block.width:
            u = _reverse_phase(d*block.side/block.width)
            lateral_rate = max(.01, abs(v*math.sin(h-th)))
            duration = 30*block.width*(u*(1-u))**2/lateral_rate
            duration = min(block.box[3][1], max(block.box[3][0],duration))
            eta[2:4] = [t-u*duration, duration]
            if abs(h-th) < .0005 and abs(d) < .01 and abs(z["yaw"][1]-k*v) < .002:
                # A completed merge lies on a parallel face. Complete it
                # before the contact interval to preserve that support set.
                onset = 2. if kind == 3 else block.box[2][0]
                eta[2:4] = [onset, min(3.4, t - onset - .1)]
            k = (h-th)/max(.1,v*t)
        start = inverse(State(x,y,h,v),Control(a,k),t)
        calls["dynamics"] += 1
        eta[0], eta[1], eta[-1] = road.project(start.x, start.y, calls=calls)[0]-block.s0, start.v, a
        if block.width:
            # Backward composition of the commanded arcs. Undo displacement
            # in the terminal frame using the estimated lateral phase.
            reset, cmd = opponent(block, _clip(eta,block.box), calls=calls)
            last = _endpoint(reset,cmd,t,calls)
            dx, dy = last[:2] - reset[:2]
            dh = h-last[2]
            eta[0] = road.project(x-dx*math.cos(dh)+dy*math.sin(dh),
                                  y-dy*math.cos(dh)-dx*math.sin(dh), calls=calls)[0]-block.s0
    seed = _clip(eta,block.box)
    return seed, math.dist(eta,seed)


def refine(block, z, seed, calls, deadline):
    """Scaled trust region in upstream coordinates. No free control variables."""
    t = z["tau"]
    goal = np.array([*z["states"][1], z["yaw"][1]])
    lo, hi = np.asarray(block.box).T
    weights = np.array([1.,1.,8.,1.,2.])
    x = np.array(seed)
    if block.stratum == 3:
        lo[2] = 2.
        x[2] = max(2., x[2])
    span = hi-lo
    finished = block.stratum in (0, 3) and x[2]+x[3] < t-.09
    steps = []

    def admissible(candidate):
        # Reject an infeasible line-search step. The LUT is only a guide.
        # Exact eligibility is decided by the swept polygon checker.
        if block.stratum not in (0,3):
            return True  # straight crossing limits are enforced by the box
        station = block.s0+candidate[0]
        clear = block.road.clearance(float(station), calls=calls)[int(block.side < 0)]
        if clear < CAR.width/2 + block.width:
            return False
        _, cmd = opponent(block, candidate, calls=calls)
        k = cmd[:math.ceil(t*10),1]
        speed = candidate[1]+candidate[-1]*(np.arange(len(k))*.1)
        peak = speed + max(0.,.1*candidate[-1])
        return (speed.min() >= 0. and peak.max() <= 16. and abs(k).max() <= .22
                and abs(np.diff(k)).max() <= .05+1e-10
                and (candidate[-1]**2 + (peak**2*k)**2).max() <= 64.+1e-10)

    def error(candidate):
        reset, cmd = opponent(block, candidate, calls=calls)
        end = _endpoint(reset, cmd, t, calls)
        diff = end-goal
        diff[2] = math.remainder(diff[2],2*math.pi)
        return diff*weights

    r = error(x)
    for iteration in range(4):
        if process_time() >= deadline:
            break
        steps.append(float(r@r))
        if iteration and np.max(abs(r)) < .0003:
            break
        jac = np.zeros((len(r),len(x)))
        for i in range(len(x)):
            if (block.stratum == 1 and i == 2) or (finished and i in (2,3)):
                continue  # fixed discrete onset tick
            h = 1e-5 if hi[i]-x[i] > 1e-5*span[i] else -1e-5
            candidate = x.copy()
            candidate[i] += h*span[i]
            jac[:,i] = (error(candidate)-r)/h
        # Active-set box projection. Re-solve for free coordinates after
        # fixing outward-moving variables on a face.
        delta = np.zeros_like(x)
        free = np.ones(len(x),dtype=bool)
        for _ in range(len(x)):
            sub = jac[:,free]
            delta[free] = np.linalg.solve(sub.T@sub + 1e-6*np.eye(sub.shape[1]),
                                           -sub.T@(r+jac[:,~free]@delta[~free]))
            hit = free & ((x+span*delta < lo) | (x+span*delta > hi))
            if not hit.any():
                break
            delta[hit] = (np.clip(x+span*delta,lo,hi)-x)[hit]/span[hit]
            free[hit] = False
        candidate = np.clip(x+span*delta/max(1.,4*max(abs(delta))),lo,hi)
        new = error(candidate)
        # With an ill-conditioned Jacobian, a full step can overshoot even with
        # millimetre-scale endpoint errors. Backtrack once inside the box.
        if new@new >= r@r and process_time() < deadline:
            candidate = (x + candidate) * .5
            new = error(candidate)
        if new@new >= r@r or not admissible(candidate):
            break
        x, r = candidate,new
    return x.tolist(), steps


def _touch(ego, other, body, axis, calls):
    """Translate the lifted peer along one selected axis until first touch.

    Each SAT support interval supplies a linear constraint on translation.
    """
    def frame(row):
        h = row[2]
        return ((math.cos(h),math.sin(h)),(-math.sin(h),math.cos(h)))

    def support(basis, shape, n):
        return .5*(abs(dot(n,basis[0]))*shape.length+abs(dot(n,basis[1]))*shape.width)

    def dot(u,v):
        return u[0]*v[0]+u[1]*v[1]

    a,b = frame(ego), frame(other)
    delta = [other[i]-ego[i]+body.offset*b[0][i]-EGO.offset*a[0][i] for i in range(2)]
    high = math.inf
    calls["geometry"] += 1
    for n in a+b:
        rate = dot(n,axis)
        if abs(rate) > 1e-8:
            radius = support(a,EGO,n)+support(b,body,n)
            high = min(high, (math.copysign(radius,rate)-dot(delta,n))/rate)
    other[0] += axis[0]*high
    other[1] += axis[1]*high


def _merge_chart(block, ego, t, v, along, lateral, rear, calls):
    """Lift a normal displacement at a mapped station onto the desired SAT face."""
    road, side = block.road, block.side
    station = block.s0 + block.speed*t + along
    x, y, tangent, k = road.at(station, calls=calls)
    c, s = math.cos(ego[2]), math.sin(ego[2])
    # Limit the lateral leg's exposure to mapped yaw at high peer speeds.
    duration = min(3.6, 36./v) if lateral else 3.6
    width = side*block.width

    def angle(u):
        u = min(1., max(0., u))
        return math.asin(-30*width*(u*(1-u))**2 / (duration*v))

    def offset(u):
        return width * (1 - u**3*(10 + u*(-15 + 6*u)))

    if lateral:
        # Solve for the first inward crossing of the ego side by the front corner.
        base = side*((y-ego[1])*c - (x-ego[0])*s)
        delta = tangent - ego[2]
        lo, hi = 0., .6
        for _ in range(18):
            u = .5*(lo+hi)
            rel = delta + angle(u)
            gap = (base + side*offset(u)*math.cos(delta) - EGO.width/2
                   + side*(CAR.offset+CAR.length/2)*math.sin(rel)
                   - CAR.width/2*math.cos(rel))
            if gap > 0:
                lo = u
            else:
                hi = u
        axis = (-side*s, side*c)
    else:
        u = 1.1 if rear else .76
        axis = (-c, -s) if rear else (c, s)
    d = offset(min(1., u))
    # Correct the longitudinal station after SAT translation. On a bend
    # this also rotates the support corner and the local normal.
    for _ in range(1 if lateral else 4):
        other = list(pose(road, station, d, v, angle(u), calls=calls))
        _touch(ego, other, CAR, axis, calls)
        if lateral:
            break
        station, _, _, k = road.project(*other[:2], calls=calls)
    # The verifier observes the held yaw command for the contact tick.
    dt = t - (math.ceil(10*t)-1)*.1
    begin = u - dt/duration
    turn = angle(begin + .1/duration) - angle(begin)
    ds = v*math.cos(angle(u)) / max(.1, 1. - k*d)
    h0 = road.at(station - dt*ds, calls=calls)[2]
    h1 = road.at(station + (.1-dt)*ds, calls=calls)[2]
    return other, (turn + h1 - h0)*10


def terminal(block, draw, calls):
    """Indexed, stratified chart lift, shared bit-for-bit by R0 and T."""
    rng = rng_for(block.token,"terminal",draw)
    u = ((5*draw)%8+rng.random())/8
    w = ((3*draw+2)%8+rng.random())/8
    kind, side = block.stratum, block.side
    lateral = draw % 2
    cruise = block.speed
    sample = reference(block, nominal(block), calls=calls)
    body = sample.bodies[1]
    lo, hi = block.box[1]
    v = lo+w*(hi-lo)
    road = block.road
    if kind in (0, 3):
        rear = draw == 6
        if lateral:
            t = 3.2 + 1.5*u
            v = max(v, 5.)
            along = -2.4 + 1.8*u
        elif rear:
            t = 5. + .45*u
            v = cruise + 1. + w
            along = -(EGO.length/2 - EGO.offset + CAR.length/2 + CAR.offset)
        else:
            t = 4.8 + .65*u
            v = cruise - .9 - w*min(2., cruise-lo-.9)
            along = EGO.length/2 + EGO.offset + CAR.length/2 - CAR.offset
    else:
        t = 4 - (EGO.offset + EGO.length/2 + body.width/2)/cruise
        if lateral:
            # Keep the crossing inside the ego's longitudinal support.
            # A fixed time shift can place it behind a fast ego's rear.
            t = 4 - (.55 + 2.5*u)/cruise
    ego = _endpoint(sample.reset[0],sample.commands[0],t,calls)
    yaw = 0.
    if kind in (1,2):
        station = cross_station(block)
        th = road.at(station, calls=calls)[2]
        d = (EGO.width/2 + body.length/2 + body.offset if lateral else
             (u-.5)*1.6 + body.offset)
        other = list(pose(road, station, side*d, v, -side*math.pi/2, calls=calls))
        if lateral:
            _touch(ego,other,body,(-side*math.sin(th),side*math.cos(th)),calls)
        else:
            # Newton in time for the front-face crossing on the actual route.
            for _ in range(2):
                trial = other.copy()
                axis = (math.cos(ego[2]), math.sin(ego[2]))
                _touch(ego, trial, body, axis, calls)
                t += ((other[0]-trial[0])*axis[0]+(other[1]-trial[1])*axis[1])/cruise
                t = min(5.5, max(2.3,t))
                ego = _endpoint(sample.reset[0],sample.commands[0],t,calls)
    else:
        other, yaw = _merge_chart(block, ego, t, v, along, lateral, rear, calls)
    calls["geometry"] += 1
    detail = contact(State(*ego[:4]),EGO,Control(0.,ego[4]/ego[3]),
                     State(*other),body,Control(0.,yaw/v))
    return dict(tau=float(t), branch=block.token, pair=[0,1], chart=detail.chart,
                point=detail.point, states=[ego[:4].tolist(),other], yaw=[float(ego[4]),yaw],
                features=list(detail.features), normal=detail.normal, family="committed-v1")


def inverse_attempt(block, z, polish=True, start=None):
    start = process_time() if start is None else start
    calls = counts()
    log = dict(query=z, calls=calls, steps=[], restart=False, eta=None)
    if not all(math.isfinite(v) for v in (z["tau"], *z["yaw"], *z["point"],
                                          *z["states"][0], *z["states"][1])):
        log.update(status=Status.NUMERIC_UNKNOWN,reason="nonfinite query",cpu_s=process_time()-start)
        return log
    proof = impossibility(block, z, calls=calls)
    if proof is not None:
        log.update(status=Status.PROVED_EMPTY, proof=proof, reason="analytic outer bound")
    elif (z.get("branch",block.token) != block.token or z["chart"] in ("ambiguous","grazing")
          or z.get("family","committed-v1") != "committed-v1"):
        log.update(status=Status.UNSUPPORTED_MODE, reason="unresolved chart or route")
    else:
        try:
            seed, projection = backward(block,z,calls)
            log.update(seed=seed, projection=projection)
            eta, steps = refine(block,z,seed,calls,start+.05) if polish else (seed,[])
            log.update(eta=eta,steps=steps)
            result = verify(block,eta,z,calls=calls,deadline=start+.05)
            log.update(status=result.status, reason=result.reason, achieved=result.event)
            if result.status == Status.VERIFIED:
                log["witness"] = _witness(block, eta, result, calls=calls)
            if result.event and result.event["pair"] == [0,1]:
                log["residual"] = residual(result.event,z)
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            log.update(status=Status.NUMERIC_UNKNOWN,reason=str(exc))
    log["cpu_s"] = process_time()-start
    if log["cpu_s"] > .05:
        log.pop("witness",None)
        log.update(status=Status.BUDGET_EXHAUSTED,reason="50 ms attempt limit")
    return log


def _witness(block, eta, result, calls=None):
    plan = reference(block, eta, calls=calls)
    stop = result.event["tau"]
    n = math.ceil(stop*10)
    return dict(reset=plan.reset.tolist(), eta=list(eta),
                controls=plan.commands[:,:n].tolist(), trace_dt=.05,
                trace=result.trace[:,:int(stop*100)+1:5].tolist(),event=result.event)


def _miss(block, eta, trace, calls, deadline):
    """Adaptive global oriented miss distance with a 1 mm absolute gap.

    The relative translation plus both rotational speeds bound the gap's
    Lipschitz constant. A lower cone from each endpoint bounds each interval.
    """
    body = WALKER if block.stratum == 1 else CAR
    plan = reference(block, eta, calls=calls)
    x,y = trace[:2,230:551]
    calls["geometry"] += len(x)
    d = distances(x,EGO,y,body)
    lower_times = np.arange(230,550)*.01
    cmd = np.repeat(plan.commands[:2,23:55],10,axis=1)
    limit = 0.
    velocity = []
    for i,(path,b) in enumerate(((x,EGO),(y,body))):
        peak = np.maximum(path[1:,3],path[:-1,3])
        omega = peak*abs(cmd[i,:,1])
        limit += b.radius*omega + .01*(abs(cmd[i,:,0])+peak*omega)
        velocity.append(path[:-1,3,None]*np.stack((np.cos(path[:-1,2]),np.sin(path[:-1,2])),axis=1))
    limit += np.linalg.norm(velocity[0]-velocity[1],axis=1)
    lo,hi = d[:-1],d[1:]
    best = d.min()
    width = .01
    while True:
        keep = (lo+hi-width*limit)*.5 < best-.001
        if not keep.any():
            return max(0.,float(best))
        if process_time() > deadline:
            return None
        width *= .5
        left = lower_times[keep]
        times = left+width
        idx = (times*100).astype(int)
        dt = times-idx*.01
        poses = []
        for i in range(2):
            sx,sy,h,v = trace[i,idx].T
            a,k = plan.commands[i,idx//10].T
            active = dt.copy()
            np.divide(-v,a,out=active,where=v+a*dt < 0)
            ds = (v+.5*a*active)*active
            half = k*ds*.5
            length = ds*np.sinc(half/math.pi)
            poses.append(np.stack((sx+length*np.cos(h+half),sy+length*np.sin(h+half),
                                   h+half*2,v+a*active),axis=1))
        calls["dynamics"] += 2*len(times)
        calls["geometry"] += len(times)
        mid = distances(poses[0],EGO,poses[1],body)
        best = min(best,mid.min())
        lower_times = np.concatenate((left,times))
        limit = np.tile(limit[keep],2)
        lo,hi = np.concatenate((lo[keep],mid)),np.concatenate((mid,hi[keep]))


def _forward(block,arm,draw,best):
    start = process_time()
    rng = rng_for(block.token,arm,draw)
    lo,hi = np.asarray(block.box).T
    restart = arm == "F" and draw >= 2 and rng.random() < .25
    if arm == "F" and draw >= 2 and not restart:
        eta = np.clip(best+rng.uniform(-.25,.25,len(lo))*(hi-lo),lo,hi)
    else:
        eta = rng.uniform(lo,hi)
    calls = counts()
    result = verify(block,eta,calls=calls,deadline=start+.05)
    miss = None
    # A prior forbidden event or infeasible history is assigned infinity
    # (encoded as null). Keep the earliest proposal on all distance ties.
    if result.status == Status.VERIFIED:
        miss = 0.
    elif result.event is None and result.status == Status.EVENT_MISS and arm == "F":
        miss = _miss(block,eta,result.trace,calls,start+.05)
    witness = _witness(block, eta, result, calls=calls) if result.status == Status.VERIFIED else None
    return dict(status=result.status, reason=result.reason, achieved=result.event,
                eta=eta.tolist(), calls=calls, miss=miss, restart=restart, witness=witness,
                cpu_s=process_time()-start)


def search(block, arm):
    if arm not in ("U","F","R0","T"):
        raise ValueError("unknown arm")
    start = process_time()
    calls, attempts = counts(), []
    history = witness = eta = best = None
    score = math.inf
    for draw in range(8):
        clock = process_time()
        if clock-start >= .45:
            break
        if arm in ("R0","T"):
            query_calls = counts()
            z = terminal(block,draw,query_calls)
            attempt = inverse_attempt(block,z,arm=="T",clock)
            for key in calls:
                attempt["calls"][key] += query_calls[key]
        else:
            attempt = _forward(block,arm,draw,best)
            miss = math.inf if attempt["miss"] is None else attempt["miss"]
            if attempt["cpu_s"] > .05:
                miss = math.inf
            if best is None or miss < score:
                best, score = np.array(attempt["eta"]),miss
        for key in calls:
            calls[key] += attempt["calls"][key]
        attempts.append(attempt)
        if attempt["cpu_s"] > .05:
            attempt.pop("witness",None)
            attempt.update(status=Status.BUDGET_EXHAUSTED,reason="50 ms attempt limit")
        if attempt["status"] == Status.VERIFIED:
            eta = attempt["eta"]
            witness = attempt.pop("witness")
            history = hashlib.sha256(np.asarray(witness["trace"]).tobytes() +
                                     np.asarray(witness["event"]["states"]).tobytes()).hexdigest()
            if process_time()-start > .5:
                eta = history = witness = None
                attempt.update(status=Status.BUDGET_EXHAUSTED,reason="block CPU limit")
            break
    return dict(eta=eta, attempts=attempts, history_hash=history, witness=witness,
                calls=calls, cpu_s=process_time()-start)

