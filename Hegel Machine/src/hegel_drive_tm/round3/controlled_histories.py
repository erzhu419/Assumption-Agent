"""Controlled-v1 fixed-suffix certificates and ordered history experiments."""
from __future__ import annotations

import hashlib
import json
import math
from copy import deepcopy

import numpy as np
from scipy.optimize import minimize

from .. import scenarios, verifier
from ..kinematics import Control, State, advance, validate
from ..verifier import Check, Status

CELL_ORDER = (0, 4, 2, 6, 1, 5, 3, 7)
_TARGET_FIELDS = frozenset(("family", "j", "x_j_star", "suffix_commands", "suffix_hash",
                            "target_z", "common_input_hash", "completion_s"))
CONTROLLED_LOCK = dict(family="controlled-v1", order=CELL_ORDER, starts=("mid", "splice"),
                       method="SLSQP", tol=1e-7, maxiter=100,
                       scales=dict(position=10., speed=5., heading=.25, a=1.2, kappa=.05),
                       splice=1e-5, separation_m=.25, separation_mps=.30,
                       dynamics="100 ms exact arcs and 5 ms swept replay through tick j, capped at 5.5 s",
                       pedestrian="nondecreasing speed up to 4.5 m/s, 0 to 4 m/s^2, "
                                  "onset >= 0.1 m/s^2, 1.2 m/s^2 smoothness scale only",
                       shooting="two intervals, free 4D onset knot or 2D crossing midpoint",
                       lane_follow="parallel arc s - d * theta(s), linear heading table",
                       mean_guard=float(64*np.finfo(float).eps),
                       merge_guard=1e-5,
                       onset="integer midpoint, ties earlier, merge SQP onset tightened by merge_guard")


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, allow_nan=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def _common_hash(block):
    # Bind all shared map inputs, including synthetic roads with the same token.
    h = hashlib.sha256(_digest(block.lock()).encode())
    for data in (block.road.s, block.road.lut):
        h.update(np.asarray(data, dtype="<f8").tobytes())
    h.update(block.road.area.wkb)
    return h.hexdigest()


def _peer_ticks(plan, n, calls=None, *, check_bounds=False):
    """Exact nominal 100 ms dynamics, independent of the SQP shooting map."""
    x = State(*plan.reset[1])
    previous = None
    rows = [plan.reset[1]]
    for pair in plan.commands[1, :n]:
        u = Control(*pair)
        if check_bounds:
            validate(x, u, previous, .1, ped=plan.ped)
        x = advance(x, u, .1)
        rows.append((x.x, x.y, x.theta, x.v))
        previous = u
    if calls is not None:
        calls["dynamics"] += n
    return np.array(rows)


def controlled_target(block, anchor_eta, target_z):
    """Strip private upstream coordinates at the boundary of the anchor pool."""
    j = math.ceil(10. * target_z["tau"]) - 1
    if not 25 <= j <= 51:
        raise ValueError("unallocated splice tick")
    plan = scenarios.reference(block, anchor_eta)
    splice = _peer_ticks(plan, j)[-1]
    suffix = plan.commands[1, j:].tolist()
    completion = None
    if block.stratum in (0, 3):
        onset = max(2., anchor_eta[2]) if block.stratum == 3 else anchor_eta[2]
        completion = float(onset + anchor_eta[3])
    return dict(family="controlled-v1", j=j, x_j_star=splice.tolist(),
                suffix_commands=suffix, suffix_hash=_digest(suffix),
                target_z=deepcopy(target_z), common_input_hash=_common_hash(block),
                completion_s=completion)


def _cell(kind, j, cell):
    if type(cell) is not int or cell not in CELL_ORDER:
        raise ValueError("invalid cell")
    if kind == 2:
        return (-.5 + cell / 8., -.5 + (cell + 1) / 8.)
    # Compute in integer sixteenths of a tick. Exact midpoint ties go earlier.
    first = {0: 14, 1: 5, 3: 20}[kind]
    width = min(j-1, 45 if kind == 1 else 42) - first
    lo = first + (cell * width + 7) // 8
    hi = first + ((cell+1) * width) // 8
    if lo > hi:
        raise ValueError("no tick in onset cell")
    return first + ((2*cell+1) * width + 7) // 16


def _reset(block, gap, speed):
    if block.stratum in (1, 2):
        return scenarios.pose(block.road, scenarios.cross_station(block), block.side * gap,
                              0. if block.stratum == 1 else speed, -block.side * math.pi/2)
    return scenarios.pose(block.road, block.s0 + gap, block.side * block.width, speed)


def controlled_plan(block, witness):
    """Rebuild a Plan using only the sealed certificate and common block."""
    z, j = witness["target_z"], witness["j"]
    verifier._validate_terminal(z)
    if (witness["family"] != "controlled-v1" or type(j) is not int or
            not {"chart", "features", "normal"}.issubset(z) or z["pair"] != [0, 1] or
            z.get("tie", False) is not False or
            not 25 <= j <= 51 or not 2.6 <= z["tau"] <= 5.2 or
            j != math.ceil(10.*z["tau"])-1 or z.get("branch", block.token) != block.token or
            z.get("family", "committed-v1") != "committed-v1" or
            witness["common_input_hash"] != _common_hash(block)):
        raise ValueError("wrong public input")
    verifier._numeric(witness["x_j_star"], (4,))
    reset = verifier._numeric(witness["reset"], (4,))
    pre = verifier._numeric(witness["pre_controls"], (j, 2))
    suffix = verifier._numeric(witness["suffix_commands"], (100-j, 2))
    if witness["suffix_hash"] != _digest(witness["suffix_commands"]):
        raise ValueError("suffix hash")
    plan = scenarios.reference(block, scenarios.nominal(block))
    plan.reset[1] = reset
    plan.commands[1, :j] = pre
    plan.commands[1, j:] = suffix
    return plan


def _lane_follow(block, gap, ds):
    """Command heading differences along the adjacent lane at distance ds.

    On a constant-offset parallel curve, d(arc) = ds_route - offset*d(theta).
    Integrate exactly on the piecewise-linear unwrapped heading table. This
    is the zero-departure reference even on a curved mapped approach.
    """
    road = block.road
    arc = road.s - block.side * block.width * road.lut[:, 2]
    if np.any(np.diff(arc) <= 0):
        raise ValueError("folded adjacent lane")
    start = np.interp(block.s0 + gap, road.s, arc)
    station = start[:, None] + np.cumsum(ds, axis=1)
    theta = np.interp(np.column_stack((start, station)), arc, road.lut[:, 2])
    curvature = np.divide(np.diff(theta, axis=1), ds, out=np.zeros_like(ds), where=ds > 0.)
    return curvature, arc[-1] - station[:, -1]


def _check_controls(block, plan, w, calls):
    """Recompute support and motion from the serialized commands, outside SQP."""
    kind, j = block.stratum, w["j"]
    cell = _cell(kind, j, w["cell_id"])
    gap = float(verifier._numeric(w["initial_offset"], ()))
    v0 = plan.reset[1, 3]
    if (not block.box[0][0] <= gap <= block.box[0][1] or
            (kind != 1 and not block.box[1][0] <= v0 <= block.box[1][1]) or
            not np.array_equal(_reset(block, gap, v0), plan.reset[1])):
        raise ValueError("reset outside support")
    # Include the transition into the frozen suffix and the entire contact tick.
    n = min(j + 1, 100)
    check_end = min(5.5, (j + 1) * .1)
    a, k = plan.commands[1].T
    if abs(a[:n]).max() > 6 or abs(k[:n]).max() > .22 or v0 > 16:
        raise ValueError("command bound")
    nodes = _peer_ticks(plan, n, calls, check_bounds=True)
    error = nodes[j] - w["x_j_star"]
    error[2] = math.remainder(error[2], 2*math.pi)
    if not (abs(error) <= 1e-5).all():
        raise ValueError("splice residual")
    path = verifier.integrate(plan, check_end, .005, calls)
    if not np.allclose(nodes, path[1, ::20], atol=1e-7, rtol=0.):
        raise ValueError("exact and Gauss tick states differ")
    sweep = verifier.Sweep(plan, path, .005, calls)
    if not sweep.dynamics(check_end):
        raise ValueError("reference dynamics through contact tick")
    if not sweep.contained(block, check_end):
        raise ValueError("swept corridor")
    speed = nodes[:j+1, 3]
    if kind in (1, 2):
        if k.any() or w["completion_s"] is not None:
            raise ValueError("crossing heading")
        if kind == 1:
            if a[:cell].any() or a[cell] < .1 or (a < 0.).any():
                raise ValueError("pedestrian onset or monotonicity")
        elif not cell[0] <= a[:j].mean() <= cell[1]:
            raise ValueError("mean acceleration cell")
        return
    completion = float(verifier._numeric(w["completion_s"], ()))
    if not 2.2 <= completion - cell*.1 <= 4.2:
        raise ValueError("lane change duration")
    ds = .05 * (speed[:cell+1] + speed[1:cell+2])
    # Derive the zero-departure yaw law independently from the integrated
    # speeds and the reset heading, including its extension through onset.
    offset = block.side * block.width
    arc = block.road.s - offset * block.road.lut[:, 2]
    start = block.s0 + gap - offset * nodes[0, 2]
    stations = start + np.r_[0., np.cumsum(ds)]
    if (not np.all(np.diff(arc) > 0.) or block.s0+gap < block.road.s_min or
            stations[-1] > arc[-1]):
        raise ValueError("adjacent lane support")
    yaw = np.interp(stations, arc, block.road.lut[:, 2])
    follow = np.divide(np.diff(yaw), ds, out=np.zeros_like(ds), where=ds > 0.)
    if not np.allclose(k[:cell], follow[:cell], atol=1e-9, rtol=0.):
        raise ValueError("departure before onset")
    if -block.side * (k[cell] - follow[cell]) * speed[cell]**2 < .05:
        raise ValueError("insufficient directed onset")
    projected = [block.road.project(x, y, calls) for x, y in nodes[cell:j+1, :2]]
    d = block.side * np.array([p[1] for p in projected])
    angle = nodes[cell+1:j+1, 2] - np.array([p[2] for p in projected[1:]])
    if ((np.diff(d) > 1e-9).any() or (d < -1e-9).any() or
            (np.cos(angle) < 0.).any() or (block.side*np.sin(angle) > 1e-9).any()):
        raise ValueError("merge direction")


def verify_controlled(block, target, witness, calls=None, refined=False):
    """Certify the actual trajectory against an independently supplied target."""
    calls = verifier.counts() if calls is None else calls
    try:
        if (not _TARGET_FIELDS.issubset(target) or
                _digest({key: witness[key] for key in target}) != _digest(target)):
            return Check(Status.REPLAY_MISMATCH, "changed public target")
        plan = controlled_plan(block, witness)
        _check_controls(block, plan, witness, calls)
        z = target["target_z"]
        result = verifier.check(block, plan, calls, duration=5.5, dt=.005 if refined else .01,
                                tol=verifier.QUERY_TOL, target_tau=z["tau"])
        e = result.event
        if result.status not in (Status.EVENT_MISS, Status.VERIFIED):
            return result
        if (not e or e["pair"] != [0, 1] or e["tie"] or
                not 2.3 <= e["bracket"][0] <= e["tau"] <= 5.5 or
                e["chart"] in ("ambiguous", "grazing") or e["d_dot_n"] >= -.25):
            result.status, result.reason = Status.EVENT_MISS, "wrong or irregular first contact"
        elif (not verifier._matches_chart(e, z) or
              any(v > verifier.TOLERANCES[k] for k, v in verifier.residual(e, z).items())):
            result.status, result.reason = Status.REPLAY_MISMATCH, "terminal feature or residual"
        else:
            result.status, result.reason = Status.VERIFIED, "controlled regular contact"
        return result
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError) as exc:
        return Check(Status.CONSTRAINT_VIOLATION, str(exc))


def audit_controlled_witness(block, target, witness, calls=None):
    """Independently regenerate the full reference and audit the emitted bracket."""
    calls = verifier.counts() if calls is None else calls
    try:
        event = witness["event"]
        verifier._validate_terminal(event, event=True)
        lo, hi = event["bracket"]
        if not (2.3 <= lo < hi <= 5.5 and hi-lo <= .0005 and event["tau"] == hi and
                event["tie"] is False and
                verifier._time_error(lo, hi, target["target_z"]["tau"]) <= .002):
            raise ValueError("event bracket")
        result = verify_controlled(block, target, witness, calls, refined=True)
        if result.status != Status.VERIFIED:
            return result
        e = result.event
        if (not verifier._matches_chart(e, event, serialized=True) or
                not verifier._encloses_first(controlled_plan(block, witness), result, lo, hi, calls) or
                any(v > verifier.TOLERANCES[k] for k, v in verifier.residual(e, event).items())):
            raise ValueError("independent contact replay")
        return result
    except (KeyError, IndexError, TypeError, ValueError, ArithmeticError) as exc:
        return Check(Status.REPLAY_MISMATCH, str(exc))


def physical_separation(left, right):
    """Return maxima at common controller ticks including the splice.

    Inputs are opponent rear-axle poses with speed, converted to centers by
    the caller for vehicles.
    """
    delta = np.subtract(left, right)
    return dict(position_m=float(np.linalg.norm(delta[:, :2], axis=1).max()),
                speed_mps=float(abs(delta[:, 3]).max()))


def _centers(audit, plan, j):
    nodes = audit.trace[1, :20*j+1:20].copy()
    nodes[:, 0] += plan.bodies[1].offset * np.cos(nodes[:, 2])
    nodes[:, 1] += plan.bodies[1].offset * np.sin(nodes[:, 2])
    return nodes


def _speed(v, a):
    return np.column_stack((v, v[:, None] + .1 * np.cumsum(a, axis=1)))


def _distance(v):
    return .05 * (v[:, :-1] + v[:, 1:])


class _Crossing:
    """Two shooting intervals with free offset and speed at their common knot.

    Eliminate fixed heading, fixed cross-axis coordinates and known waiting
    commands. Both continuity and endpoint constraints are affine.
    """
    affine = True

    def __init__(self, block, target, cell):
        self.block = block
        self.j, self.cell = target["j"], cell
        self.walk = block.stratum == 1
        self.on = cell if self.walk else 0
        self.mid = (self.on + self.j) // 2
        x, y, _, self.vj = target["x_j_star"]
        x0, y0, h, _ = _reset(block, 0., 0.)
        self.dj = (x0-x)*math.cos(h) + (y0-y)*math.sin(h)
        self.a_next = target["suffix_commands"][0][0]

    def start(self, approach):
        j, m = self.j, self.mid
        v = np.linspace(0. if self.walk else approach, self.vj, j-self.on+1)
        if self.walk:
            # Waiting fixes the reset speed. Approach to the public speed
            # initializes the free part of the walking profile.
            u = np.linspace(0., 1., len(v))
            v = np.minimum(u*approach + u*u*max(0., self.vj-approach), self.vj)
        ds = .05 * (v[1:] + v[:-1])
        d = np.clip(self.dj+sum(ds), *self.block.box[0])
        return np.r_[d/10., [] if self.walk else [approach/5.], np.diff(v)/.12,
                     (self.dj+sum(ds[m-self.on:]))/10., v[m-self.on]/5.]

    def unpack(self, x):
        d = 10.*x[:, 0]
        v = np.zeros(len(d)) if self.walk else 5.*x[:, 1]
        a = 1.2*x[:, 1 if self.walk else 2:-2]
        return d, v, a, 10.*x[:, -2], 5.*x[:, -1]

    def evaluate(self, x):
        d, v, a, dm, vm = self.unpack(x)
        m = self.mid - self.on
        left = _speed(v, a[:, :m])
        right = _speed(vm, a[:, m:])
        eq = np.column_stack(((d-_distance(left).sum(axis=1)-dm)/10., (left[:, -1]-vm)/5.,
                              (dm-_distance(right).sum(axis=1)-self.dj)/10.,
                              (right[:, -1]-self.vj)/5.))
        chain = np.column_stack((a, np.full(len(x), self.a_next)))
        if self.walk:
            chain = np.column_stack((np.zeros(len(x)), chain))
        steps = np.diff(chain, axis=1)/1.2
        (d0, d1), (v0, v1) = self.block.box[:2]
        margins = [(d-d0)/10., (d1-d)/10.]
        speeds = np.column_stack((left[:, 1:], right[:, 1:]))
        if self.walk:
            margins.extend([a, 4.-a, a[:, 0]-.1, (4.5-speeds)/5.])
        else:
            mean = a.mean(axis=1)
            guard = CONTROLLED_LOCK["mean_guard"]
            margins.extend([(v-v0)/5., (v1-v)/5., (a+6.)/1.2, (3.5-a)/1.2,
                            1.-steps, 1.+steps, speeds/5., (16.-speeds)/5.,
                            mean-self.cell[0]-guard, self.cell[1]-guard-mean])
        return steps, eq, np.column_stack(margins)

    def decode(self, x):
        d, v, a, _, _ = self.unpack(x[None])
        cmd = np.zeros((self.j, 2))
        cmd[self.on:, 0] = np.clip(a[0], 0. if self.walk else -6., 4. if self.walk else 3.5)
        if self.walk:
            cmd[self.on, 0] = max(.1, cmd[self.on, 0])
        return d[0], v[0], cmd


def _advance_segment(reset, a, k):
    """Exact constant-curvature segment shooting, vectorized over SQP probes."""
    v = _speed(reset[:, 3], a)
    ds = _distance(v)
    turn = ds*k
    theta = reset[:, 2:3] + np.cumsum(turn, axis=1)
    mid = theta - .5*turn
    chord = ds*np.sinc(turn/(2.*math.pi))
    x = reset[:, 0:1] + np.cumsum(chord*np.cos(mid), axis=1)
    y = reset[:, 1:2] + np.cumsum(chord*np.sin(mid), axis=1)
    endpoint = np.column_stack((x[:, -1], y[:, -1], theta[:, -1], v[:, -1]))
    return endpoint, x, y, theta, v


_STATE_SCALE = np.array([10., 10., .25, 5.])


class _Merge:
    """Shoot independent constant-arc segments from reset and the onset knot.

    Variables are gap, reset speed, j accelerations, post-onset curvatures
    and the free four-component knot. The exact adjacent-lane command law
    eliminates the equality-constrained pre-onset curvatures.
    """
    affine = False

    def __init__(self, block, target, cell):
        from scipy.spatial import cKDTree
        self.block, self.on, self.j = block, cell, target["j"]
        self.end = np.array(target["x_j_star"])
        self.a_next, self.k_next = target["suffix_commands"][0]
        self.tree = cKDTree(block.road.lut[:, :2])

    def _project(self, x, y):
        # Adjacent segments near the closest sample for the SQP only. The
        # independent checker uses full Road.project with every segment.
        road = self.block.road
        _, idx = self.tree.query(np.stack((x, y), axis=-1))
        i = np.clip(idx[..., None]+[-1, 0], 0, len(road.s)-2)
        dx, dy = road._delta[i].transpose(3, 0, 1, 2)
        u, v = x[..., None]-road.lut[i, 0], y[..., None]-road.lut[i, 1]
        t = np.clip((u*dx+v*dy)/road._lensq[i], 0., 1.)
        norm = (u-t*dx)**2 + (v-t*dy)**2
        ss = road.s[i] + t*(road.s[i+1] - road.s[i])
        s = np.where(norm[..., 0] <= norm[..., 1], ss[..., 0], ss[..., 1])
        xx, yy, h, _ = road.at(s)
        return self.block.side*((y-yy)*np.cos(h) - (x-xx)*np.sin(h)), h

    def _prefix(self, gap, speed, a):
        b = self.block
        x, y, h, _ = b.road.at(b.s0 + gap)
        d = b.side * b.width
        reset = np.column_stack((x-d*np.sin(h), y+d*np.cos(h), h, speed))
        ds = _distance(_speed(speed, a[:, :self.on+1]))
        follow, remaining = _lane_follow(b, gap, ds)
        end = _advance_segment(reset, a[:, :self.on], follow[:, :-1])[0]
        return end, follow, remaining

    def start(self, approach):
        b, j, m = self.block, self.j, self.on
        s, d, h, _ = b.road.project(*self.end[:2])
        v = np.linspace(approach, self.end[3], j+1)
        ds = .05 * (v[1:]+v[:-1])
        offset = b.width*b.side
        arc = b.road.s - offset*b.road.lut[:, 2]
        gap = np.interp(s-offset*h-sum(ds), arc, b.road.s)-b.s0
        gap = np.clip(gap, *b.box[0])
        a = 10.*np.diff(v)
        knot = self._prefix(np.array([gap]), v[:1], a[None])[0][0]
        # Cubic Hermite interpolation of lateral offset and its speed.
        u = np.linspace(0., 1., j-m+1)
        lateral_v = (6*u*(1-u)*(d-offset)/(.1*(j-m)) +
                     (3*u*u - 2*u)*v[-1]*math.sin(self.end[2]-h))
        angle = np.linspace(knot[2], h, j-m+1) + np.arcsin(
            np.clip(lateral_v/np.maximum(.01, v[m:]), -.99, .99))
        k = np.clip(np.diff(angle)/np.maximum(ds[m:], .001), -.22, .22)
        return np.r_[gap/10., approach/5., a/1.2, k/.05, knot/_STATE_SCALE]

    def unpack(self, x):
        return (10.*x[:, 0], 5.*x[:, 1], 1.2*x[:, 2:2+self.j],
                .05*x[:, 2+self.j:-4], x[:, -4:]*_STATE_SCALE)

    def evaluate(self, x):
        b, m = self.block, self.on
        gap, v, a, turn, knot = self.unpack(x)
        mid, follow, remaining = self._prefix(gap, v, a)
        end, xx, yy, theta, right = _advance_segment(knot, a[:, m:], turn)
        eq = np.column_stack(((mid-knot)/_STATE_SCALE, (end-self.end)/_STATE_SCALE))
        k = np.column_stack((follow[:, :-1], turn))
        da = np.diff(np.column_stack((a, np.full(len(x), self.a_next))), axis=1)/1.2
        dk = np.diff(np.column_stack((k, np.full(len(x), self.k_next))), axis=1)/.05
        speeds = np.column_stack((_speed(v, a[:, :m])[:, :-1], right))
        peak = np.maximum(speeds[:, 1:], speeds[:, :-1])
        lat = -b.side * (turn[:, 0]-follow[:, -1]) * knot[:, 3]**2
        d, h = self._project(np.column_stack((knot[:, 0], xx)), np.column_stack((knot[:, 1], yy)))
        angle = theta-h[:, 1:]
        (d0, d1), (v0, v1) = b.box[:2]
        # Tighten the scaled physical margins inside the exact validator's bounds.
        g = CONTROLLED_LOCK["merge_guard"]
        limits = np.column_stack(((gap-max(d0, b.road.s_min-b.s0))/10., (d1-gap)/10.,
                                  (v-v0)/5., (v1-v)/5., remaining/10.,
                                  speeds/5.-g, (16.-speeds)/5.-g, (a+6.)/1.2-g, (3.5-a)/1.2-g,
                                  (.22-k)/.05-g, (.22+k)/.05-g,
                                  1.-da-g, 1.+da-g, 1.-dk-g, 1.+dk-g,
                                  1.-(a*a+(k*peak**2)**2)/64.-g, lat-.05-g,
                                  d, -np.diff(d, axis=1), -b.side*np.sin(angle), np.cos(angle)))
        return np.column_stack((da, dk)), eq, limits

    def decode(self, x):
        gap, v, a, turn, _ = self.unpack(x[None])
        b = self.block
        gap = np.clip(gap, *b.box[0])
        v = np.clip(v, *b.box[1])
        _, follow, _ = self._prefix(gap, v, a)
        return gap[0], v[0], np.column_stack((a[0], np.r_[follow[0, :-1], turn[0]]))


def _sqp(problem, start):
    """Batch derivatives of all continuity defects and inequality margins."""
    size = len(start)
    last = None
    basis = np.eye(size)
    if problem.affine:
        shift = problem.evaluate(np.vstack((np.zeros(size), basis)))
        affine = [(v[0], (v[1:]-v[0]).T) for v in shift]

    def bundle(x):
        nonlocal last
        if last is None or not np.array_equal(last[0], x):
            if problem.affine:
                rows = [(b+jac@x, jac) for b, jac in affine]
            else:
                step = np.sqrt(np.finfo(float).eps)
                sampled = problem.evaluate(np.vstack((x, x+step*basis)))
                rows = [(v[0], (v[1:]-v[0]).T/step) for v in sampled]
            (diff, jac), equality, inequality = rows
            last = (x.copy(), (diff@diff, 2.*diff@jac), equality, inequality)
        return last

    constraints = [
        dict(type="eq", fun=lambda x: bundle(x)[2][0], jac=lambda x: bundle(x)[2][1]),
        dict(type="ineq", fun=lambda x: bundle(x)[3][0], jac=lambda x: bundle(x)[3][1])]
    return minimize(lambda x: bundle(x)[1], start, jac=True, method="SLSQP", tol=1e-7,
                    constraints=constraints, options={"maxiter": 100})


def _problem(block, target, cell_id):
    j, kind = target["j"], block.stratum
    cell = _cell(kind, j, cell_id)
    vj = target["x_j_star"][3]
    if kind in (0, 3):
        if not 2.2 <= target["completion_s"]-.1*cell <= 4.2:
            raise ValueError("lane change duration")
        return _Merge(block, target, cell)
    if kind == 2:
        lo, hi = block.box[1]
        if vj-.1*j*cell[1] > hi or vj-.1*j*cell[0] < lo:
            raise ValueError("incompatible approach speed")
    problem = _Crossing(block, target, cell)
    if kind == 1:
        duration = .1*(j-cell)
        if vj > 4.*duration+1e-10 or problem.dj + duration*vj - vj*vj/8. < block.box[0][0]-1e-10:
            raise ValueError("unreachable walking speed or displacement")
    return problem


def _solve_start(problem, target, cell_id, approach, attempt, calls):
    b = problem.block
    fit = _sqp(problem, problem.start(approach))
    attempt.update(status=int(fit.status), message=str(fit.message), iterations=int(fit.nit))
    if not (fit.success and np.isfinite(fit.x).all() and np.isfinite(fit.fun)):
        attempt["reason"] = "numerical failure"
        return None
    d, v, controls = problem.decode(fit.x)
    gap = float(np.clip(d, *b.box[0]))
    speed = float(np.clip(v, *b.box[1]))
    w = dict(deepcopy(target), cell_id=cell_id, initial_offset=gap, pre_controls=controls.tolist(),
             reset=list(_reset(b, gap, speed)))
    col = 1 if b.stratum in (1, 2) else 2
    seq = np.vstack((controls, target["suffix_commands"][0]))[:, :col]
    cost = float(((np.diff(seq, axis=0)/np.array([1.2, .05])[:col])**2).sum())
    attempt["objective"] = cost
    hit = verify_controlled(b, target, w, calls)
    attempt["verification"] = hit.status
    if hit.status != Status.VERIFIED:
        attempt["reason"] = hit.reason
        return None
    w["event"] = hit.event
    return cost, w


def widened_histories(block, target, diagnostics=None):
    """First four audited and physically separated members in locked order."""
    rows, positions, attempts = [], [], []
    invalid = 0
    calls = verifier.counts()
    vj = target["x_j_star"][3]
    speeds = (sum(block.box[1])/2., float(np.clip(vj, *block.box[1])))
    for cell_id in CELL_ORDER:
        cell = dict(cell_id=cell_id, starts=[], retained=False)
        attempts.append(cell)
        try:
            problem = _problem(block, target, cell_id)
        except ValueError as exc:
            cell["reason"] = str(exc)
            continue
        candidates = []
        for i, speed in enumerate(speeds):
            attempt = dict(start=i, approach_mps=speed)
            cell["starts"].append(attempt)
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    result = _solve_start(problem, target, cell_id, speed, attempt, calls)
                if result is not None:
                    candidates.append((result[0], i, result[1]))
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                attempt["reason"] = str(exc)
        if not candidates:
            cell["reason"] = "no feasible start"
            continue
        cost, selected, witness = min(candidates, key=lambda a: (a[0], a[1]))
        audit = audit_controlled_witness(block, target, witness, calls)
        cell.update(selected=selected, audit=audit.status)
        if audit.status != Status.VERIFIED:
            invalid += 1
            cell["reason"] = "audit: " + audit.reason
            continue
        path = _centers(audit, controlled_plan(block, witness), target["j"])
        separations = [physical_separation(path, prev) for prev in positions]
        cell["separations"] = separations
        if any(s["position_m"] < .25 and s["speed_mps"] < .30 for s in separations):
            cell["reason"] = "insufficient separation"
            continue
        cell["retained"] = True
        positions.append(path)
        rows.append(dict(cell_id=cell_id, witness=witness, objective=cost,
                         residual=verifier.residual(audit.event, target["target_z"])))
        if len(rows) == 4:
            break
    if diagnostics is not None:
        diagnostics.update(attempts=attempts, attempted=len(attempts), retained=len(rows),
                           invalid_witnesses=invalid, calls=calls)
    return rows


# End of controlled-v1 constructor and checker.


SELECTORS = ("U", "S", "D")
ANCHOR_LOCK = dict(draws=1024, channel="round3-anchor-pool", window=[2.6, 5.2],
                   selectors=SELECTORS, allocated=400, minimum_distinct=12)
BITS = ("visible_before_t25", "observed_accel_neg", "observed_closing_speed_high",
        "visible_occluder_near")


def anchor_pool(block):
    """First accepted regular hit per selector in a single ordered proposal pool.

    Generate the whole pool, then stop scanning once all three indices are
    known. Once U is filled, a failed geometric screen can skip swept replay.
    """
    from collections import Counter
    from time import process_time
    from . import discovery, scores

    start = process_time()
    calls = verifier.counts()
    rng = discovery.rng_for_round3(ANCHOR_LOCK["channel"], block.token)
    pool = rng.uniform(*np.asarray(block.box).T, size=(ANCHOR_LOCK["draws"], len(block.box)))
    selected = dict.fromkeys(SELECTORS)
    reasons = Counter()
    for draw, eta in enumerate(pool, 1):
        margins = scores.score_components(block, eta, calls)
        candidates = [name for name in SELECTORS if selected[name] is None and
                      (name == "U" or margins["in_" + name + "_band"])]
        if not candidates:
            reasons["screen"] += 1
            continue
        checked = verifier.verify(block, eta, refined=True, calls=calls)
        if checked.status != Status.VERIFIED:
            reasons[checked.reason] += 1
            continue
        e = checked.event
        lo, hi = e["bracket"]
        if lo < 2.6 or hi > 5.2:
            reasons["window"] += 1
            continue
        z = {k: e[k] for k in ("tau", "states", "yaw", "point", "pair", "chart", "normal", "features")}
        z.update(branch=block.token, family="committed-v1")
        key = hashlib.sha256(eta.astype("<f8").tobytes()).hexdigest()
        if math.isinf(margins["ttc"]):
            margins["ttc"] = None
        anchor = dict(anchor_hash=key, draw=draw, eta=eta.tolist(), z=z, event=e, scores=margins)
        for name in candidates:
            selected[name] = anchor
        if all(selected.values()):
            break
    return dict(parent=block.parent, stratum=block.stratum, token=block.token,
                pool_sha256=hashlib.sha256(pool.astype("<f8").tobytes()).hexdigest(),
                selected=selected, scanned=draw, calls=calls, rejected=dict(reasons),
                cpu_s=process_time()-start)


def overlap_report(slots):
    """Use slot denominators. Two missing anchors never count as a match."""
    if not slots or len({s["token"] for s in slots}) != len(slots):
        raise ValueError("empty or duplicated anchor allocation")
    n = len(slots)
    ids = [{k: a and a["anchor_hash"] for k, a in s["selected"].items()} for s in slots]
    counts = {k: sum(r[k] is not None for r in ids) for k in SELECTORS}
    overlaps = {x + "_" + y: sum(r[x] is not None and r[x] == r[y] for r in ids)
                for x, y in (("U", "S"), ("U", "D"), ("S", "D"))}
    opportunity = {k: sum(r["D"] is not None and r["D"] != r[k] for r in ids)
                   for k in ("S", "U")}
    missing = {k: [s["token"] for s, r in zip(slots, ids) if r[k] is None] for k in SELECTORS}
    return dict(slots=n, accepted=counts, rates={k: count/n for k, count in counts.items()},
                overlaps=overlaps, missing=missing, D_distinct=opportunity,
                planner_calls=0, cpu_s=sum(s["cpu_s"] for s in slots))


def generate_fibers(block, slot):
    """Materialize both families exactly once per (donor, anchor hash)."""
    from time import process_time
    from ..phase1 import fibers
    from . import scores

    if block.token != slot["token"]:
        raise ValueError("foreign anchor slot")
    groups = {}
    for rule, anchor in slot["selected"].items():
        if not anchor:
            continue
        key, z = anchor["anchor_hash"], anchor["z"]
        if key in groups:
            groups[key]["selectors"].append(rule)
            continue
        start = process_time()
        target = controlled_target(block, anchor["eta"], z)
        families = {}
        for family in ("widened", "narrow"):
            diag = {}
            rows = (widened_histories(block, target, diag) if family == "widened"
                    else fibers.histories(block, z, diag))
            for i, row in enumerate(rows):
                plan = (controlled_plan(block, row["witness"]) if family == "widened"
                        else scenarios.reference(block, row["eta"]))
                margins = scores.plan_components(block, plan, verifier.counts())
                if math.isinf(margins["ttc"]):
                    margins["ttc"] = None
                row["margins"] = margins
                row["half_tolerance"] = all(
                    v <= .5*verifier.TOLERANCES[k] for k, v in row["residual"].items())
                if family == "narrow":
                    row["box_distances"] = [fibers.box_distance(block, row["eta"], r["eta"])
                                             for r in rows[:i]]
            families[family] = dict(histories=rows, diagnostics=diag)
        groups[key] = dict(selectors=[rule], target=target, families=families,
                           cpu_s=process_time()-start)
    return dict(parent=block.parent, stratum=block.stratum, token=block.token, groups=groups)


def _pair(sets):
    if len(sets) != 4 or not all(sets):
        return None
    return next(([i, j] for i in range(4) for j in range(i+1, 4)
                 if sets[i].isdisjoint(sets[j])), None)


def _decision_sets(worlds, *, drivable=False, lateral=True, baseline="A"):
    """Only the first four fixed histories may contribute to the primary result."""
    from ..phase1.history_twins import intersections

    panel = worlds[:4]
    prefix = "drivable_" if drivable else ""
    safe, task, valid, wins, collisions = [], [], [], [], []
    for w in panel:
        def robust(key):
            return {a for a in w[prefix + key] if lateral or a not in ("R_L", "R_R")}
        safe.append(robust("safe_actions"))
        task.append(robust("task_actions"))
        outcomes = [o for mode in w["modes"].values() for a, o in mode.items()
                    if lateral or a not in ("R_L", "R_R")]
        ok = (w["supported"] and w["feasible"] and
              not any(o["censored"] or (not drivable and o["lane_auth_unknown"])
                      for o in outcomes))
        valid.append(ok and not any(mode[a]["collision_tie_censored"]
                                    for mode in w["modes"].values() for a in (baseline, "R_F")))
        collision = (w["A_collision"] if baseline == "A" else
                     any(m[baseline]["ego_collision"] for m in w["modes"].values()))
        collisions.append(collision)
        wins.append(bool(valid[-1] and collision and "R_F" in safe[-1]))
    four = len(panel) == 4 and all(valid)
    pair = next(([i, j] for i in range(4) for j in range(4)
                 if wins[i] and not wins[j]), None) if four else None
    changed = pair is not None and collisions[pair[0]] != collisions[pair[1]]
    return dict(four=four, eligible=valid, W=wins, baseline=baseline,
                baseline_collision=collisions, w_pair=pair,
                discordant=pair is not None, collision_change=changed,
                fallback_only=pair is not None and not changed,
                task_pair=_pair(task) if four else None, safety_pair=_pair(safe) if four else None,
                safety=intersections(safe), task=intersections(task),
                task_sets=[sorted(s) for s in task], safety_sets=[sorted(s) for s in safe])


def _survival(primary, alternate):
    pair = primary["w_pair"]
    w = bool(pair and alternate["four"] and alternate["W"][pair[0]]
             and not alternate["W"][pair[1]])
    task = bool(primary["task_pair"] and primary["task_pair"] == alternate["task_pair"])
    return w, task


def _separators(worlds, pair, tick):
    """One orientation must work for every possible response on each side."""
    both = [worlds[i]["predicates_by_regime"].values() for i in pair]
    if any(len(log) <= tick for side in both for log in side):
        return []
    result = []
    for bit in BITS:
        a, b = ({log[tick][bit] for log in side} for side in both)
        if len(a) == len(b) == 1 and a != b:
            result.append([bit, next(iter(a))])
    return result


def _integrity(worlds):
    commands = {}
    prefix_errors = mismatches = lane_errors = diagnostic_errors = 0
    for world in worlds:
        for mode in world["modes"].values():
            for action, out in mode.items():
                key = (out["public_prefix_hash"], action)
                command = out["takeover_command"]
                if command is not None:
                    prefix_errors += int(commands.setdefault(key, command) != command)
                mismatches += int(out["status"] == Status.REPLAY_MISMATCH)
                lane_errors += int((out["collision_safe"] or out["task_success"]) and
                                   (out["lane_auth_unknown"] or not out["lane_authorized"]))
                lo = out["certified_separation_cutoff_s"]
                for field in ("cue_tick", "scheduled_response_s", "first_issued_response_s",
                              "first_physically_changed_s", "first_abort_s"):
                    observed = out["realized_" + field]
                    if observed is not None:
                        instant = .1*observed if field == "cue_tick" else observed
                        diagnostic_errors += int(lo <= 0 or instant > lo)
                    if "raw_" + field in out:
                        raw = out["raw_" + field]
                        instant = .1*raw if raw is not None and field == "cue_tick" else raw
                        keep = instant is not None and lo > 0 and instant <= lo
                        diagnostic_errors += int(observed != (raw if keep else None))
                diagnostic_errors += int(out["justified_wait"] != out["wait_window_valid"] or
                                         (lo < 8. and out["wait_window_valid"]))
                if "wait_tick_ok" in out:
                    valid = lo >= 8. and all(out["wait_tick_ok"].get(i, False)
                                             for i in range(60, 81))
                    diagnostic_errors += int(valid != out["wait_window_valid"])
    return dict(prefix_violations=prefix_errors, execution_mismatches=mismatches,
                unearned_lane_labels=lane_errors, censoring_errors=diagnostic_errors)


def usable_time_switch(block, plans, pair, worlds, alternate, *, external_policy_fn=None):
    """Search for one common, oriented witness in the two simulators.

    A is the baseline even if the bank includes a shadow external controller.
    The previously executed A branches supply observations through k. Each
    continuation independently regenerates that prefix and its FIFO.
    """
    from . import policies_v31, alt_sim_v31
    actions = policies_v31.ACTIONS_V31 + (("PDM",) if external_policy_fn else ())
    attempts = []
    for tick in range(20, 99):
        separators = _separators(worlds, pair, tick)
        same = _separators(alternate, pair, tick)
        bits = [b for b in separators if b in same]
        attempt = dict(tick=tick, separators=separators, E3_separators=same)
        attempts.append(attempt)
        if not bits:
            continue
        choices = None
        for sim in (policies_v31, alt_sim_v31):
            branches = [sim.evaluate_plan(block, plans[i], actions=actions, takeover_tick=tick,
                                          external_policy_fn=external_policy_fn) for i in pair]
            if any(_integrity(branches).values()):
                raise ValueError("delayed execution integrity failure")
            left, right = (set(w["task_actions"]) for w in branches)
            attempt["primary" if sim is policies_v31 else "E3"] = [sorted(left), sorted(right)]
            if (not left or not right or left & right or
                    any(o["censored"] or o["lane_auth_unknown"] for w in branches
                        for mode in w["modes"].values() for o in mode.values())):
                break
            choices = ([left, right] if choices is None else
                       [choices[0] & left, choices[1] & right])
        else:
            if all(choices):
                a, b = (next(a for a in actions if a in side) for side in choices)
                return dict(usable=True, tick=tick, bit=bits[0][0], orientation=bits[0][1],
                            actions=[a, b], pair=pair, attempts=attempts)
    return dict(usable=False, pair=pair, attempts=attempts)


def _compact_world(world):
    # Lossless change points, including termination. Each initial value at tick
    # zero is retained. The raw observation history is never passed to search.
    logs = world.pop("predicates_by_regime")
    world.pop("predicates")
    world["predicate_changes"] = {
        m: dict(length=len(log), changes=[[t, p] for t, p in enumerate(log)
                                         if t == 0 or p != log[t-1]])
        for m, log in logs.items()}


def evaluate_histories(block, group, family, *, external_policy_fn=None, force_e3=False):
    from time import process_time
    from . import policies_v31, alt_sim_v31

    start = process_time()
    rows = group["families"][family]["histories"]
    target = group["target"]
    actions = policies_v31.ACTIONS_V31 + (("PDM",) if external_policy_fn else ())
    plans = [(controlled_plan(block, r["witness"]) if family == "widened"
              else scenarios.reference(block, r["eta"])) for r in rows]
    worlds = [policies_v31.evaluate_plan(block, p, actions=actions,
                                        external_policy_fn=external_policy_fn) for p in plans]
    primary = _decision_sets(worlds)
    result = dict(primary=primary, worlds=worlds, drivable=_decision_sets(worlds, drivable=True),
                  no_lateral=_decision_sets(worlds, lateral=False),
                  drivable_no_lateral=_decision_sets(worlds, drivable=True, lateral=False),
                  E3=None, switch=None, w_survived=False, task_survived=False, usable=False,
                  primary_cpu_s=process_time()-start, E3_cpu_s=0., switch_cpu_s=0.)
    alternate = []
    external = _decision_sets(worlds, baseline="PDM") if external_policy_fn else None
    if external:
        result["external"] = external
    if (primary["discordant"] or primary["task_pair"] or (external and external["discordant"])
            or (force_e3 and len(plans) >= 4)):
        start = process_time()
        alternate = [alt_sim_v31.evaluate_plan(block, p, actions=actions,
                                                external_policy_fn=external_policy_fn)
                     for p in plans[:4]]
        other = _decision_sets(alternate)
        drift = [alt_sim_v31.terminal_drift(block, p, target["target_z"]) for p in plans[:4]]
        w, task = _survival(primary, other)
        result.update(E3=dict(worlds=alternate, decision=other, terminal_drift=drift),
                      w_survived=w, task_survived=task, E3_cpu_s=process_time()-start)
        if external:
            other_external = _decision_sets(alternate, baseline="PDM")
            result["E3"]["external"] = other_external
            result["external_w_survived"] = _survival(external, other_external)[0]
        if primary["task_pair"]:
            start = process_time()
            switch = usable_time_switch(block, plans, primary["task_pair"], worlds, alternate,
                                        external_policy_fn=external_policy_fn)
            result.update(switch=switch, usable=switch["usable"], switch_cpu_s=process_time()-start)
    result["integrity"] = _integrity(worlds + alternate)
    for w in worlds + alternate:
        _compact_world(w)
    return result


def history_row(record, evaluations=None, family="widened"):
    """Broadcast tied anchors only across selectors within their allocated slot."""
    result = {k: record[k] for k in ("parent", "token", "stratum")}
    for k in SELECTORS:
        result[k] = dict(four=False, discordant=False, disjoint=False, collision_change=False,
                         fallback_only=False, w_survived=False, task_survived=False, usable=False,
                         safety_disjoint=False, drivable_disjoint=False, no_lateral_disjoint=False,
                         drivable_no_lateral_disjoint=False, count=0, anchor=None)
    for key, group in record["groups"].items():
        n = len(group["families"][family]["histories"])
        for k in group["selectors"]:
            row = result[k]
            row.update(four=n >= 4, count=n, anchor=key)
            if evaluations is not None:
                ev = evaluations[key][family]
                primary = ev["primary"]
                for field in ("four", "discordant", "collision_change", "fallback_only"):
                    row[field] = primary[field]
                row.update(disjoint=bool(primary["task_pair"]),
                           safety_disjoint=bool(primary["safety_pair"]))
                for label in ("drivable", "no_lateral", "drivable_no_lateral"):
                    row[label+"_disjoint"] = bool(ev[label]["task_pair"])
                    row[label+"_discordant"] = ev[label]["discordant"]
                for field in ("w_survived", "task_survived", "usable"):
                    row[field] = ev[field]
    return result
