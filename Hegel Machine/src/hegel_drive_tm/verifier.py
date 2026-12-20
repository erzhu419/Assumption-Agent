"""Independent replay via Gauss quadrature, GEOS and swept-set exclusion."""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from time import process_time

import numpy as np
import shapely

from .geometry import AXIS_SCREEN_M, AXIS_TIE_M, CORNER_TOL_S
from .scenarios import lawful, reference


FIRST_HIT_MIN, FIRST_HIT_MAX = 2.3, 5.5
WINDOW_TOL = 1e-6
QUERY_TOL = .000025
TOLERANCES = dict(position=.02, heading=.002, speed=.02, yaw=.005, point=.02, tau=.002)
NORMAL_ANGLE = .01
NORMAL_UNIT_TOL = 1e-6
AUDIT_NORMAL_TOL = .005
AUDIT_CLOSING_TOL = .05


def _straddles_window(lo, hi):
    return lo < FIRST_HIT_MIN <= hi or lo <= FIRST_HIT_MAX < hi


def _time_error(lo, hi, target):
    return max(abs(lo - target), abs(hi - target))


def _straddles_tau(lo, hi, target):
    if target is None:
        return False
    nearest = max(lo - target, target - hi, 0.)
    return nearest <= TOLERANCES["tau"] < _time_error(lo, hi, target)


class Status(str, Enum):
    VERIFIED = "VERIFIED"
    PROVED_EMPTY = "PROVED_EMPTY"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    UNSUPPORTED_MODE = "UNSUPPORTED_MODE"
    EVENT_MISS = "EVENT_MISS"
    PREFIX_MISMATCH = "PREFIX_MISMATCH"
    REPLAY_MISMATCH = "REPLAY_MISMATCH"
    CONSTRAINT_VIOLATION = "CONSTRAINT_VIOLATION"
    NUMERIC_UNKNOWN = "NUMERIC_UNKNOWN"


@dataclass
class Check:
    status: Status
    reason: str
    event: dict = None
    trace: np.ndarray = None
    offroad: bool = False
    violation: bool = False


def counts():
    return dict(dynamics=0, geometry=0)


def _period(plan):
    """Gate 0 uses held commands at 10 Hz, E3 records actuators at 100 Hz."""
    period = getattr(plan, "command_period", .1)
    if period not in (.1, .01):
        raise ValueError("unsupported execution period")
    return period


def integrate(plan, duration, dt, calls):
    """Two-node Gauss integration in arc length. Negative running extrema of
    free speed account for every stop or dwell, including later restarts."""
    period = _period(plan)
    m = round(period / dt)
    n = round(duration / dt)
    if abs(m * dt - period) > 1e-12 or dt > .01 or m % 2:
        raise ValueError("verification step must evenly partition half a command")
    r = plan.reset
    if (r[:,3] < 0).any():
        raise ValueError("negative reset speed")
    a, k = np.repeat(plan.commands[:, :math.ceil(n/m)], m, axis=1)[:, :n].transpose(2, 0, 1)
    free = r[:, 3:4] + np.cumsum(a * dt, axis=1)
    v = free - np.minimum.accumulate(np.minimum(free, 0.), axis=1)
    v0 = np.concatenate((r[:, 3:4], v[:, :-1]), axis=1)
    active = np.full_like(v, dt)
    np.divide(-v0, a, out=active, where=v0 + a * dt < 0)
    ds = .5 * (v + v0) * active
    yaw = ds * k
    angle = r[:, 2:3] + np.cumsum(yaw, axis=1)
    mid = angle - .5*yaw
    weight = ds * np.cos(yaw * .28867513459481287)
    x = r[:, 0:1] + np.cumsum(weight*np.cos(mid), axis=1)
    y = r[:, 1:2] + np.cumsum(weight*np.sin(mid), axis=1)
    calls["dynamics"] += n * len(r)
    return np.concatenate((r[:, None, :], np.stack((x, y, angle, v), axis=2)), axis=1)


def at_time(row, cmd, elapsed):
    x, y, h, v = row
    a, k = cmd
    if v + a * elapsed < 0:
        elapsed = -v/a
    ds = (v + .5*a*elapsed)*elapsed
    turn = ds*k
    length = ds*math.cos(turn * .28867513459481287)
    return (float(x+length*math.cos(h+.5*turn)), float(y+length*math.sin(h+.5*turn)),
            float(h+turn), float(max(0., v+a*elapsed)))


def vertices(rows, body):
    x, y, h = (rows[..., i, None] for i in range(3))
    u = np.array([1., 1., -1., -1.]) * (.5*body.length) + body.offset
    v = np.array([1., -1., -1., 1.]) * (.5*body.width)
    c, s = np.cos(h), np.sin(h)
    return np.stack((x + c*u - s*v, y + s*u + c*v), axis=-1)


def polygon(row, body):
    x, y, h, _ = row
    c, s = math.cos(h), math.sin(h)
    l, w = body.length/2, body.width/2
    return shapely.polygons([(x + c*(u+body.offset)-s*v, y + s*(u+body.offset)+c*v)
                            for u, v in ((l,w), (l,-w), (-l,-w), (-l,w))])


def _support_label(heading, normal, sign):
    angle = math.atan2(normal[1], normal[0]) - heading
    longitudinal, lateral = sign * math.cos(angle), sign * math.sin(angle)
    labels = []
    if abs(longitudinal) > 1e-10:
        labels.append("front" if longitudinal > 0 else "rear")
    if abs(lateral) > 1e-10:
        labels.append("left" if lateral > 0 else "right")
    return "_".join(labels)


def _feature(rows, bodies, controls, tie_margin=AXIS_TIE_M):
    """Classify the supporting edge independently from polygon vertices."""
    points = [vertices(np.asarray(row), b) for row, b in zip(rows, bodies)]
    candidates = []
    for i, row in enumerate(rows):
        c, s = math.cos(row[2]), math.sin(row[2])
        for j, axis in enumerate(((c, s), (-s, c))):
            a, b = (p @ axis for p in points)
            for sign in (1, -1):
                gap = min(b*sign) - max(a*sign)
                candidates.append((gap, i, j, sign, np.array(axis)*sign))
    gap = max(item[0] for item in candidates)
    aligned = [item for item in candidates if gap - item[0] <= tie_margin]
    _, i, j, sign, n = aligned[0]
    tie = any(abs(n[0]*axis[1] - n[1]*axis[0]) > 1e-8 for *_, axis in aligned)
    t = np.array([-n[1], n[0]])
    ab, cd = [p @ n for p in points]
    a, b = max(ab), min(cd)
    u, v = points[0][ab >= a-1e-10] @ t, points[1][cd <= b+1e-10] @ t
    xy = ((a+b)*n + (max(min(u), min(v)) + min(max(u), max(v)))*t) / 2
    speeds = []
    for (x, y, h, speed), cmd in zip(rows, controls):
        vx = speed*(math.cos(h) - cmd[1]*(xy[1]-y))
        vy = speed*(math.sin(h) + cmd[1]*(xy[0]-x))
        speeds.append(vx*n[0]+vy*n[1])
    dot = float(speeds[1] - speeds[0])
    chart = "corner_edge" if i else ("side_first" if j else "front_first" if sign > 0 else "rear")
    if tie or abs(dot) <= .25:
        chart = "ambiguous" if tie else "grazing"
    features = [_support_label(row[2], n, direction) for row, direction in zip(rows, (1, -1))]
    return dict(point=xy.tolist(), normal=n.tolist(), d_dot_n=dot, chart=chart, features=features)


class Sweep:
    def __init__(self, plan, trace, dt, calls, deadline=math.inf):
        self.deadline = deadline
        self.plan, self.path, self.dt, self.calls = plan, trace, dt, calls
        self.period = _period(plan)
        self.m = round(self.period/dt)
        self.n = (trace.shape[1]-1)//self.m
        self.cmd = plan.commands[:, :self.n]
        self.nodes = trace[:, ::self.m]
        self.mid = trace[:, self.m//2::self.m]
        self.peak = np.maximum(self.nodes[:, :-1, 3], self.nodes[:, 1:, 3])
        self.omega = self.peak * np.abs(self.cmd[:, :, 1])
        self.radii = np.array([b.radius for b in plan.bodies])
        self.motion = self.peak + self.radii[:, None]*self.omega

    def _budget(self):
        if self.deadline < math.inf and process_time() >= self.deadline:
            raise TimeoutError("verification CPU budget")

    def state(self, i, j, h):
        self.calls["dynamics"] += 1
        index = min(self.m-1, int(h/self.dt))
        return at_time(self.path[i, j*self.m+index], self.cmd[i, j], h-index*self.dt)

    def _pair(self, a, b, stop, tol, target_tau):
        """Broad phase disks then GEOS midpoint exclusions, chronological DFS."""
        bodies = self.plan.bodies
        speed = self.motion[a]+self.motion[b]
        rel = self.mid[a, :, :2] - self.mid[b, :, :2]
        half = .5 * self.period
        mask = (rel**2).sum(axis=1) <= (self.radii[a]+self.radii[b]+half*speed+1e-10)**2
        indices = np.flatnonzero(mask & (np.arange(self.n)*self.period <= stop))
        self.calls["geometry"] += self.n
        if not len(indices):
            return None
        p, q = [shapely.polygons(vertices(self.mid[i, indices], bodies[i])) for i in (a,b)]
        self.calls["geometry"] += len(p)
        dist = shapely.distance(p, q)
        for j in indices[dist <= half*speed[indices]+1e-10].tolist():
            limit = min(self.period, stop-j*self.period)
            if limit < 0:
                break
            # Tighten the safe bound by removing common translation.
            vrel = []
            residual = 0.
            for i in (a, b):
                _, _, h, v = self.mid[i, j]
                vrel.append((v*math.cos(h), v*math.sin(h)))
                residual += half*(abs(self.cmd[i,j,0])+self.peak[i,j]*self.omega[i,j])
                residual += self.radii[i]*self.omega[i,j]
            bound = min(speed[j], math.dist(*vrel)+residual)

            self._budget()

            def gap(t):
                if self.calls["geometry"] % 32 == 0:
                    self._budget()
                self.calls["geometry"] += 1
                x = polygon(self.state(a, j, t), bodies[a])
                y = polygon(self.state(b, j, t), bodies[b])
                return shapely.distance(x, y)

            def walk(left, right, end, resolution=tol):
                if end == 0 and right-left <= resolution:
                    lo, hi = j*self.period + left, j*self.period + right
                    # Descend only in this bracket, retaining every earlier
                    # exclusion. A straddle at final resolution fails closed.
                    if resolution <= WINDOW_TOL or not (
                            _straddles_window(lo, hi) or _straddles_tau(lo, hi, target_tau)):
                        return left, right
                    self._budget()
                    resolution = WINDOW_TOL
                mid = (left+right)/2
                d = gap(mid)
                if d > (right-left)*.5*bound + 1e-12:
                    return None
                # Fast tangential motion can require finer subdivisions to
                # exclude the last separated interval before a grazing hit.
                if right-left < (1e-12 if resolution <= CORNER_TOL_S else 1e-10):
                    raise ArithmeticError("unresolved contact interval")
                return walk(left, mid, d, resolution) or walk(mid, right, end, resolution)

            def classify(t, margin):
                self.calls["geometry"] += 1
                rows = [self.state(i, j, t) for i in (a, b)]
                return _feature(rows, (bodies[a], bodies[b]), (self.cmd[a,j], self.cmd[b,j]), margin)

            try:
                bracket = (0., 0.) if gap(0.) == 0 else walk(0., limit, gap(limit))
                if bracket:
                    left, right = bracket
                    # At lo the boxes are still separated. If competing
                    # axes can exchange order before hi, resolve this corner
                    # to sub-micrometre precision before assigning a chart.
                    margin = AXIS_SCREEN_M + 2 * speed[j] * (right - left)
                    feature = classify(left, margin)
                    # Bound normal-speed drift from rotation of the normal,
                    # motion along the supporting edge and both bodies' accelerations.
                    dv_rate = 2 * speed[j] * max(self.omega[a, j], self.omega[b, j])
                    for i in (a, b):
                        acc, k = self.cmd[i, j]
                        dv_rate += (abs(acc) + self.motion[i, j] * self.omega[i, j]
                                    + self.radii[i] * abs(acc * k))
                    dv_max = (right - left) * dv_rate + 1e-6
                    if (feature["chart"] == "ambiguous" or
                            abs(abs(feature["d_dot_n"]) - .25) <= dv_max):
                        if right - left > CORNER_TOL_S:
                            self._budget()
                            refined = walk(left, right, 0., CORNER_TOL_S)
                            if refined is None:
                                raise ArithmeticError("lost contact during feature refinement")
                            left, right = refined
                        feature = classify(left, AXIS_TIE_M)
                        hi_feature = classify(right, AXIS_TIE_M)
                        max_dot = max(feature["d_dot_n"], hi_feature["d_dot_n"])
                        if feature["chart"] != "ambiguous" and max_dot >= -.25:
                            feature["chart"] = "grazing"
                            feature["d_dot_n"] = max_dot
                    return j*self.period + left, j*self.period + right, (a, b), j, right, feature
            finally:
                # Release the recursive closure and its entire replay buffer.
                del walk
        return None

    def event(self, tol, target_tau=None):
        hits = []
        stop = self.n*self.period
        for a, b in combinations(range(len(self.nodes)), 2):
            hit = self._pair(a, b, stop, tol, target_tau)
            if hit:
                hits.append(hit)
                stop = hit[1]
        if not hits:
            return None
        hits.sort(key=lambda hit: hit[1])
        lo, hi, pair, j, t, feature = hits[0]
        rows = [self.state(i, j, t) for i in pair]
        controls = [self.cmd[i,j] for i in pair]
        # A bracket never spans a change of command. Bound the component
        # drift from the reported state at hi and the support point at lo,
        # including rotation and any stop within the command.
        width = hi - lo
        drift = dict(position=width * max(self.peak[i, j] for i in pair),
                     heading=width * max(self.omega[i, j] for i in pair),
                     speed=width * max(abs(a) for a, k in controls),
                     yaw=width * max(abs(a*k) for a, k in controls),
                     point=width * sum(self.motion[i, j] for i in pair))
        return dict(pair=list(pair), tau=hi, bracket=[lo,hi], states=rows,
                    yaw=[float(row[3]*u[1]) for row, u in zip(rows, controls)],
                    tie=any(x[0] <= hi for x in hits[1:]), drift=drift, **feature)

    def dynamics(self, stop):
        n = max(1, math.ceil(stop/self.period-1e-12))
        a, k = self.cmd[:, :n].transpose(2,0,1)
        v = self.peak[:, :n].copy()
        v[:, -1] = self.nodes[:, n-1, 3] + np.maximum(0., a[:, -1])*(stop-self.period*(n-1))
        eps = 1e-9
        if self.plan.ped:
            if (v[1].max() > 4.5+eps or abs(a[1]).max() > 4+eps or k[1].any()):
                return False
            a = a.copy()
            a[1] = 0
        return not (self.nodes[:,0,3].min() < 0 or v.max() > 16+eps or
                    a.min() < -6-eps or a.max() > 3.5+eps or abs(k).max() > .22+eps or
                    (a*a+(k*v*v)**2).max() > 64+eps or
                    (abs(np.diff(k,axis=1)) > .5*self.period+eps).any() or
                    (abs(np.diff(a,axis=1)) > 12*self.period+eps).any())

    def contained(self, block, stop):
        """Cover each swept footprint with its midpoint box expanded along
        its own axes by translation and rotation bounds. Bisect near edges."""
        n = max(1, math.ceil(stop/self.period-1e-12))
        for i, body in enumerate(self.plan.bodies):
            if i == self.plan.static:
                continue
            area = lawful(block, self.calls) if i == 1 and block.stratum in (1, 2) else block.road.area
            mid = self.mid[i,:n]
            # Isotropic bound also covers the final truncated segment.
            rad = .5 * self.period * self.motion[i,:n,None]
            c, s = np.cos(mid[:,2:3]), np.sin(mid[:,2:3])
            x = (rad + body.length/2) * [1,1,-1,-1] + body.offset
            y = (rad + body.width/2) * [1,-1,-1,1]
            boxes = shapely.polygons(np.stack((mid[:,0:1]+c*x-s*y, mid[:,1:2]+s*x+c*y), axis=2))
            self.calls["geometry"] += n
            tight = np.flatnonzero(~shapely.covers(area, boxes))
            if not len(tight):
                continue
            boundary = area.boundary

            def prove(j, lo, hi):
                if self.calls["geometry"] % 32 < 2:
                    self._budget()
                self.calls["geometry"] += 1
                t = (lo+hi)/2
                p = polygon(self.state(i,j,t), body)
                if not shapely.covers(area,p):
                    return False
                if self.motion[i,j] == 0:
                    return True
                self.calls["geometry"] += 1
                if shapely.distance(boundary,p) > .5*(hi-lo)*self.motion[i,j]:
                    return True
                if hi-lo < 1e-7:
                    raise ArithmeticError("unresolved containment")
                return prove(j,lo,t) and prove(j,t,hi)
            try:
                for j in tight.tolist():
                    if not prove(j, 0., min(self.period, stop-j*self.period)):
                        return False
            finally:
                del prove
        return True


def check(block, plan, calls, duration=10., dt=.01, tol=.0001, deadline=math.inf,
          target_tau=None):
    """Check an executed branch through first contact or horizon."""
    if not (0 < tol <= .0005) or not 0 < duration <= 10 or abs(round(duration*10)-duration*10) > 1e-9:
        raise ValueError("invalid horizon or tolerance")
    if not np.isfinite(plan.reset).all() or not np.isfinite(plan.commands).all():
        return Check(Status.NUMERIC_UNKNOWN, "nonfinite replay")
    if (plan.reset[:,3] < 0).any():
        return Check(Status.CONSTRAINT_VIOLATION, "negative reset speed", violation=True)
    if _period(plan) == .01:
        dt = min(dt, .005)
    trace = integrate(plan, duration, dt, calls)
    sweep = Sweep(plan, trace, dt, calls, deadline)
    try:
        sweep._budget()
        event = sweep.event(tol, target_tau)
        stop = event["tau"] if event else duration
        bad = not sweep.dynamics(stop)
        outside = not sweep.contained(block, stop)
        sweep._budget()
    except TimeoutError as exc:
        return Check(Status.BUDGET_EXHAUSTED, str(exc), trace=trace)
    except ArithmeticError as exc:
        return Check(Status.NUMERIC_UNKNOWN, str(exc), trace=trace)
    if bad or outside:
        return Check(Status.CONSTRAINT_VIOLATION, "dynamics" if bad else "road",
                     event, trace, outside, bad)
    if event:
        return Check(Status.EVENT_MISS, "forbidden contact", event, trace)
    return Check(Status.VERIFIED, "clear", trace=trace)


def _numeric(value, shape):
    """Validate *before* NumPy can coerce mixed booleans or strings to numbers."""
    def typed(x, dims):
        if type(x) is np.ndarray:
            return x.shape == dims and x.dtype.kind in "iuf"
        if dims:
            return (isinstance(x, (list, tuple)) and len(x) == dims[0]
                    and all(typed(v, dims[1:]) for v in x))
        return type(x) in (float, int) or (isinstance(x, np.generic) and x.dtype.kind in "iuf")

    if not typed(value, shape):
        raise ValueError("invalid numeric type or shape")
    try:
        with np.errstate(over="raise", invalid="raise"):
            data = np.asarray(value, dtype=np.float64)
    except (ArithmeticError, TypeError) as exc:
        raise ValueError("unrepresentable numeric field") from exc
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError("nonfinite numeric field")
    return data


def _validate_terminal(record, event=False):
    """Geometric requests can omit the optional full-contact fields."""
    if not isinstance(record, dict) or (event and not EVENT_FIELDS.issubset(record)):
        raise ValueError("incomplete terminal")
    for key, shape in (("tau", ()), ("states", (2, 4)), ("yaw", (2,)), ("point", (2,))):
        _numeric(record.get(key), shape)
    for key, shape in (("normal", (2,)), ("bracket", (2,)), ("d_dot_n", ())):
        if key in record:
            _numeric(record[key], shape)
    drift = record.get("drift", {})
    if not isinstance(drift, dict):
        raise ValueError("malformed drift")
    for key, bound in drift.items():
        if key not in TOLERANCES or key == "tau" or _numeric(bound, ()) < 0:
            raise ValueError("invalid drift bound")
    pair = record.get("pair")
    if (not isinstance(pair, (list, tuple)) or len(pair) != 2 or
            any(type(i) is not int and not (isinstance(i, np.generic) and i.dtype.kind in "iu")
                for i in pair)):
        raise ValueError("invalid terminal pair")


def residual(event, query):
    """Componentwise upper bounds over the entire first-contact bracket."""
    _validate_terminal(event, event=True)
    _validate_terminal(query)
    lo, hi = map(float, event["bracket"])

    def diff(field):
        with np.errstate(over="raise", invalid="raise"):
            try:
                return np.subtract(event[field], query[field], dtype=np.float64)
            except FloatingPointError as exc:
                raise ValueError("overflow in terminal difference") from exc

    a = diff("states")
    errors = dict(position=float(abs(a[:,:2]).max()),
                  heading=max(abs(math.remainder(h, 2*math.pi)) for h in a[:,2]),
                  speed=float(abs(a[:,3]).max()),
                  yaw=float(abs(diff("yaw")).max()),
                  point=float(abs(diff("point")).max()),
                  tau=_time_error(lo, hi, float(query["tau"])))
    for key, bound in event.get("drift", {}).items():
        errors[key] += float(bound)
    if not all(math.isfinite(x) for x in errors.values()):
        raise ValueError("overflow in terminal bound")
    return errors


EVENT_FIELDS = frozenset(("pair", "tau", "bracket", "states", "yaw", "point",
                          "normal", "d_dot_n", "chart", "features", "tie"))


def _matches_chart(event, requested, serialized=False):
    if serialized and not EVENT_FIELDS.issubset(requested):
        return False
    if requested.get("chart") != event["chart"] or requested.get("pair") != event["pair"]:
        return False
    features = requested.get("features")
    if not isinstance(features, (tuple, list)) or list(features) != event["features"]:
        return False
    if serialized or "normal" in requested:
        try:
            x, y = requested["normal"]
            length = math.hypot(x, y)
            if not math.isclose(length, 1., abs_tol=NORMAL_UNIT_TOL):
                return False
            nx, ny = event["normal"]
            if serialized:
                speed = requested["d_dot_n"]
                return (math.dist((x, y), (nx, ny)) <= AUDIT_NORMAL_TOL and speed < -.25
                        and abs(speed - event["d_dot_n"]) <= AUDIT_CLOSING_TOL)
            return nx*x + ny*y >= max(1., length) * math.cos(NORMAL_ANGLE)
        except (KeyError, TypeError, ValueError):
            return False
    return True


def _matches_query(event, query):
    # Gate 0 also supports a minimal geometric request with neither a
    # normal nor features. It is never an admissible serialized event.
    if "normal" not in query and "features" not in query and "bracket" not in query:
        return query.get("chart") == event["chart"] and query.get("pair") == event["pair"]
    return _matches_chart(event, query)


def verify(block, eta, query=None, submitted=None, calls=None, refined=False, deadline=math.inf):
    """Certify only histories regenerated from admissible behaviour parameters."""
    if calls is None:
        calls = counts()
    try:
        _numeric(eta, (len(block.box),))
        plan = reference(block, eta, calls)
    except (ValueError, TypeError, IndexError, ArithmeticError):
        return Check(Status.CONSTRAINT_VIOLATION, "inadmissible eta")
    try:
        if query is not None:
            _validate_terminal(query)
        if submitted is not None:
            _numeric(submitted.reset, plan.reset.shape)
            _numeric(submitted.commands, plan.commands.shape)
    except (AttributeError, ValueError, TypeError, ArithmeticError):
        return Check(Status.REPLAY_MISMATCH, "invalid terminal or submitted plan")
    if submitted is not None:
        if (submitted.bodies != plan.bodies or submitted.static != plan.static
                or submitted.follower != plan.follower or submitted.ped != plan.ped
                or not np.array_equal(submitted.reset,plan.reset)):
            return Check(Status.PREFIX_MISMATCH, "reset or participant identity")
        if not np.array_equal(submitted.commands,plan.commands):
            return Check(Status.REPLAY_MISMATCH, "unexplained control")
    result = check(block, plan, calls, duration=FIRST_HIT_MAX,
                   dt=.005 if refined else .01, deadline=deadline,
                   target_tau=float(query["tau"]) if query is not None else None,
                   tol=QUERY_TOL if refined or query is not None else .0001)
    if result.status in (Status.CONSTRAINT_VIOLATION, Status.NUMERIC_UNKNOWN, Status.BUDGET_EXHAUSTED):
        return result
    e = result.event
    if e is not None:
        try:
            if query is not None:
                errors = residual(e, query)
            else:
                _validate_terminal(e, event=True)
        except (ValueError, TypeError, ArithmeticError):
            return Check(Status.REPLAY_MISMATCH, "invalid replay event or residual")
    if e and _straddles_window(*e["bracket"]):
        result.status, result.reason = Status.NUMERIC_UNKNOWN, "unresolved first-hit window"
    elif (not e or e["pair"] != [0,1] or
          not FIRST_HIT_MIN <= e["bracket"][0] <= e["bracket"][1] <= FIRST_HIT_MAX):
        result.status, result.reason = Status.EVENT_MISS, "first pair or time"
    elif e["tie"] or e["chart"] in ("ambiguous", "grazing") or e["d_dot_n"] >= -.25:
        result.status, result.reason = Status.UNSUPPORTED_MODE, "degenerate contact"
    elif query and (query.get("branch",block.token) != block.token or
                    query.get("family","committed-v1") != "committed-v1" or
                    not _matches_query(e, query) or
                    any(not (v <= TOLERANCES[k]) for k,v in errors.items())):
        result.status, result.reason = Status.REPLAY_MISMATCH, "terminal residual or chart"
    else:
        result.status, result.reason = Status.VERIFIED, "regular first contact"
    return result


def verify_suffix_invariance(run, original, changed, through):
    return run(original)[:through] == run(changed)[:through]


def verify_future_metadata_invariance(run, original, changed):
    return run(original) == run(changed)


def verify_permutation_invariance(run, order):
    return run(order) == run(tuple(reversed(order)))


def _encloses_first(plan, result, lo, hi, calls):
    """Prove separation at lo and contact at hi on the independent replay."""
    e = result.event
    left, right = e["bracket"]
    if right <= lo or left >= hi:
        return False
    sweep = Sweep(plan, result.trace, .005, calls)

    def gap(t):
        j = min(int(t * 10), sweep.n - 1)
        calls["geometry"] += 1
        p, q = (polygon(sweep.state(i, j, t - j * .1), plan.bodies[i]) for i in e["pair"])
        return shapely.distance(p, q)

    if not (gap(lo) > 0 and gap(hi) == 0):
        return False
    # If lo cuts into the replay bracket, rule out an earlier contact
    # followed by separation. Reuse the chronological exclusions otherwise.
    if left < lo or hi < right:
        try:
            tight = sweep.event(1e-9)
            if tight is not None and tight["bracket"][0] < lo:
                # Even a sub-nanosecond interval can straddle the lower
                # endpoint. Search the truncated prefix to exclude re-entry.
                if sweep._pair(*e["pair"], lo, 1e-9, None) is not None:
                    return False
        except ArithmeticError:
            return False
        if tight is None or tight["pair"] != e["pair"] or tight["tie"]:
            return False
        left, right = tight["bracket"]
    return lo <= right and left <= hi


def audit_witness(block, eta, witness, calls, query=None):
    """Fail closed on incomplete or malformed serialized certificates."""
    try:
        eta = _numeric(eta, (len(block.box),))
    except ValueError:
        return Check(Status.CONSTRAINT_VIOLATION, "inadmissible eta")
    try:
        submitted = witness["event"]
        _validate_terminal(submitted, event=True)
        if query is not None:
            _validate_terminal(query)
        _numeric(witness["eta"], eta.shape)
        _numeric(witness["trace_dt"], ())
        actors = 2 + int(block.follower) + int(block.stratum in (1, 2))
        _numeric(witness["reset"], (actors, 4))
        lo, hi = map(float, submitted["bracket"])
        if (not FIRST_HIT_MIN <= lo <= hi <= FIRST_HIT_MAX or hi-lo > .0005
                or submitted["tau"] != hi or submitted["tie"] is not False):
            return Check(Status.REPLAY_MISMATCH, "serialized event shape or bracket")
        _numeric(witness["controls"], (actors, math.ceil(hi*10), 2))
        _numeric(witness["trace"], (actors, int(hi*100)//5 + 1, 4))
        return _audit_replay(block, eta, witness, calls, query)
    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError):
        return Check(Status.REPLAY_MISMATCH, "malformed serialized witness")


def _audit_replay(block, eta, witness, calls, query):
    """Rebuild a serialized emission at twice the temporal resolution."""
    if list(eta) != list(witness["eta"]):
        return Check(Status.REPLAY_MISMATCH, "different eta")
    result = verify(block,eta,query,calls=calls,refined=True)
    if result.status != Status.VERIFIED:
        return result
    plan = reference(block,eta,calls)
    submitted = witness["event"]
    n = math.ceil(submitted["tau"]*10)
    if (not np.array_equal(plan.reset,witness["reset"])
            or not np.array_equal(plan.commands[:,:n],witness["controls"])):
        return Check(Status.REPLAY_MISMATCH, "unexplained serialized reset or command")
    path = result.trace[:,:10*(int(submitted["tau"]*100)//5)+1:10]
    if (witness["trace_dt"] != .05 or np.shape(witness["trace"]) != path.shape or
            not np.allclose(path,witness["trace"],rtol=0.,atol=1e-7)):
        return Check(Status.REPLAY_MISMATCH, "serialized trace")
    lo,hi = submitted["bracket"]
    e = result.event
    if (not _matches_chart(e, submitted, serialized=True)
            or (query is not None and _time_error(lo, hi, query["tau"]) > TOLERANCES["tau"])
            or not _encloses_first(plan, result, lo, hi, calls)
            or any(not v <= TOLERANCES[k] for k,v in residual(e,submitted).items())):
        return Check(Status.REPLAY_MISMATCH, "serialized first-contact assertion")
    return result

