"""Blind terminal targets and a fixed conditional measure on approach histories.

Only the committed reference driver and its checker participate here. Neither
the private upstream plant nor an action score is an input to the fiber grid.
Failure to populate a grid cell never triggers a replacement draw.
"""
from __future__ import annotations

from collections import Counter
import math

import numpy as np
from scipy.optimize import least_squares

from .. import scenarios, solvers, verifier
from ..verifier import Status

LOCK = dict(
    allocation="first four of five slots per (parent, stratum) in frozen order",
    plant="first regular refined reference contact from iid uniform upstream box",
    channel="phase1-terminal", seed=solvers.LOCK["seed"], plant_limit=1024,
    window_s=[2.6, 5.2], seeds=8, min_distance=.06,
    grid="eight equispaced accelerations on feasible interval, secondary rank (3i+1) mod 8",
    vehicle="intersect acceleration with exact initial-speed and offset bounds",
    walker="step tick quantiles conditional on acceleration, speed and offset",
    merge="duration quantiles within +/-0.01 s of fitted lateral phase at each acceleration",
)


def select_blocks(blocks, per_stratum=4):
    """Keep the allocation order and use one target per distinct donor."""
    if not 1 <= per_stratum <= 5:
        raise ValueError("expected one to five slots per stratum")
    counts = Counter()
    selected = []
    seen = set()
    for block in blocks:
        if block.token in seen:
            raise ValueError("duplicate donor in frozen allocation")
        seen.add(block.token)
        key = block.parent, block.stratum
        counts[key] += 1
        if counts[key] <= per_stratum:
            selected.append(block)
    return selected


def terminal_target(block, diagnostics=None):
    """Generate the *same* public request for addressability and history twins."""
    rng = solvers.rng_for(block.token, LOCK["channel"], 0)
    lo, hi = np.asarray(block.box).T
    lower, upper = LOCK["window_s"]
    calls = verifier.counts()
    for trial in range(1, LOCK["plant_limit"] + 1):
        result = verifier.verify(block, rng.uniform(lo, hi), refined=True, calls=calls)
        if result.status != Status.VERIFIED:
            continue
        e = result.event
        if lower <= e["bracket"][0] and e["tau"] <= upper:
            if diagnostics is not None:
                diagnostics.update(draws=trial, calls=calls)
            fields = ("tau", "states", "yaw", "point", "pair", "chart", "normal", "features")
            return dict({k: e[k] for k in fields}, branch=block.token, family="committed-v1")
    raise RuntimeError("regular target unavailable for frozen donor " + block.token)


def _quantile(i):
    return ((3*i + 1) % 8 + .5) / 8


def _crossing_offset(block, z, calls):
    x, y = z["states"][1][:2]
    x0, y0, angle, _ = block.road.at(scenarios.cross_station(block), calls=calls)
    return block.side * ((y-y0)*math.cos(angle) - (x-x0)*math.sin(angle))


def _walker_grid(block, t, v, d, lo, hi):
    """Invert the clipped walking ramp on the *actual* 100 ms command grid.

    During a partial final tick, the two endpoint speeds are clipped before
    interpolation. Use their trapezoidal integral for the reset displacement.
    """
    for i, a in enumerate(np.linspace(lo[3], hi[3], 8)):
        choices = []
        for tick in range(math.ceil(10*lo[2]), min(math.floor(10*hi[2]), int(10*t)) + 1):
            n = int(10*t) - tick
            fraction = 10*t - int(10*t)
            last = n*a*.1
            if v > last + fraction*a*.1 + 1e-10:
                continue
            cruise = v if v <= last or not fraction else last + (v-last)/fraction
            if not lo[1] <= cruise <= hi[1]:
                continue
            speeds = np.minimum(cruise, np.arange(n+1) * (.1*a))
            run = .05 * (speeds[:-1] + speeds[1:]).sum() + .05*fraction*(speeds[-1] + v)
            if lo[0] <= d + run <= hi[0]:
                choices.append([float(d+run), float(cruise), tick/10., float(a)])
        yield choices[int(_quantile(i)*len(choices))] if choices else None


def _merge_grid(block, z, lo, hi, accelerations, calls):
    """Condition duration on the lifted lateral phase, then hold it and a fixed.

    The reference uses 100 ms sampled curvature on a mapped centerline. Fit
    the local center of the duration interval with this exact command law,
    stratify within it, then solve the two position equations in gap/onset.
    Acceptance always uses the full continuous first-contact replay.
    """
    t = z["tau"]
    x, y, h, v = z["states"][1]
    s, d, tangent, _ = block.road.project(x, y, calls=calls)
    u = solvers._reverse_phase(block.side*d / block.width)
    duration = 30*block.width*(u*(1-u))**2 / max(.01, abs(v*math.sin(h-tangent)))
    duration = float(np.clip(duration, lo[3], hi[3]))
    if block.stratum == 3:
        lo[2] = max(2., lo[2])  # no duplicate early onsets under the curved clamp
    lower, upper = lo[[0, 2, 3]], hi[[0, 2, 3]]
    for i, a in enumerate(accelerations):
        speed = float(np.clip(v-a*t, lo[1], hi[1]))
        gap = s - block.s0 - v*t + .5*a*t*t
        initial = np.clip([gap, t-u*duration, duration], lower, upper)

        def error(coords):
            gap, onset, span = coords
            eta = [gap, speed, onset, span, a]
            reset, commands = scenarios.opponent(block, eta, calls=calls)
            end = solvers._endpoint(reset, commands, t, calls)
            return np.array([end[0]-x, end[1]-y, 8*math.remainder(end[2]-h, 2*math.pi),
                             2*(end[4]-z["yaw"][1])])

        center = least_squares(error, initial, bounds=(lower, upper), max_nfev=12).x
        left, right = max(lo[3], center[2]-.01), min(hi[3], center[2]+.01)
        span = left + _quantile(i)*(right-left)
        fit = least_squares(lambda p: error((*p, span))[:2], center[:2],
                            bounds=(lower[:2], upper[:2]), max_nfev=8)
        yield [float(fit.x[0]), speed, float(fit.x[1]), float(span), float(a)]


def _grid(block, z, calls):
    lo, hi = np.array(block.box, dtype=float).T
    t, v = z["tau"], z["states"][1][3]
    if block.stratum in (1, 2):
        d = _crossing_offset(block, z, calls)
        if block.stratum == 1:
            yield from _walker_grid(block, t, v, d, lo, hi)
            return

    left, right = max(lo[-1], (v-hi[1])/t), min(hi[-1], (v-lo[1])/t)
    if block.stratum == 2:
        left = max(left, 2*(d+v*t-hi[0])/t**2)
        right = min(right, 2*(d+v*t-lo[0])/t**2)
    if left > right:
        yield from [None] * 8
    elif block.stratum == 2:
        for a in np.linspace(left, right, 8):
            eta = [d + v*t - .5*a*t*t, v - a*t, a]
            yield np.clip(eta, lo, hi).tolist()  # roundoff at active faces
    else:
        yield from _merge_grid(block, z, lo, hi, np.linspace(left, right, 8), calls)


def box_distance(block, a, b):
    lo, hi = np.asarray(block.box).T
    return float(np.max(np.abs(np.subtract(a, b)) / (hi-lo)))


def histories(block, z, diagnostics=None):
    """Keep only audited, pairwise-separated solutions in fixed grid order."""
    calls = verifier.counts()
    rows, attempts = [], []
    rejected = Counter()
    invalid = 0
    for i, eta in enumerate(_grid(block, z, calls)):
        attempt = dict(seed=i, eta=eta)
        attempts.append(attempt)
        if eta is None:
            reason = "empty grid cell"
        else:
            result = verifier.verify(block, eta, z, calls=calls)
            attempt["verification"] = result.status
            if result.status != Status.VERIFIED:
                reason = result.reason
            else:
                witness = solvers._witness(block, eta, result, calls)
                audit = verifier.audit_witness(block, eta, witness, calls, z)
                attempt["audit"] = audit.status
                if audit.status != Status.VERIFIED:
                    invalid += 1
                    reason = "audit: " + audit.reason
                elif any(box_distance(block, eta, r["eta"]) < LOCK["min_distance"] for r in rows):
                    reason = "insufficient separation"
                else:
                    rows.append(dict(seed=i, eta=eta, witness=witness,
                                     residual=verifier.residual(audit.event, z)))
                    attempt["retained"] = True
                    continue
        attempt.update(retained=False, reason=reason)
        rejected[reason] += 1
    if diagnostics is not None:
        diagnostics.update(attempted=len(attempts), retained=len(rows), attempts=attempts,
                           invalid_witnesses=invalid, rejections=dict(rejected), calls=calls)
    return rows
