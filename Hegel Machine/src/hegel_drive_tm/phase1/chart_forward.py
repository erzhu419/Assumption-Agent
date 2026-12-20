"""Phase 1C forward controls. No inverse state transition or policy is used here."""
from __future__ import annotations

import math
from time import process_time

import numpy as np
from scipy.optimize import least_squares

from .. import geometry, scenarios, solvers, verifier

# Eight upstream recipes in the same maneuver order as the chart schedule.
# Merge speeds are relative to cruise. Pedestrian offsets are beyond the curb.
_MERGE = (
    (13., -1.5, 2.1, 3.6, 0.), (1., -.5, 2.5, 3.5, 0.),
    (10., -1., 2.2, 3.4, 0.), (-3., 1., 2., 3.6, 0.),
    (16., -2., 2.3, 3.7, 0.), (4., -1., 2.9, 3.2, 0.),
    (-12., 1.5, 2., 3., 0.), (-1., .25, 2.5, 3.8, 0.),
)
_PED = (
    (1., 2.5, .9, 3.), (1.5, 2.5, 1.5, 3.5),
    (2., 3., .8, 4.), (1., 3., 1.8, 3.5),
    (.5, 2., .6, 3.), (2., 2.5, 1.4, 4.),
    (2.5, 3.5, 1., 4.), (.5, 2., 1.5, 3.),
)
_VEHICLE = (
    (17., 4.5, 0.), (19., 4., 0.), (14., 3.5, .25), (21., 4.5, 0.),
    (21., 5.5, 0.), (16., 3., .2), (11., 3., -.1), (13., 2.5, 0.),
)
LOCK = {
    "templates": {"merge_delta_v": _MERGE, "ped_curb_offset": _PED, "vehicle": _VEHICLE},
    "chart": "fixed target time, onset grid, station secant, bounded forward least squares",
    "weights_xy_heading_speed_yaw": (1., 1., 8., 1., 2.),
    "max_fits": 10,
    "feasible": "0.1s delayed -4m/s^2 stop along cruise path, 0.25m gap, "
                "0.2m committed intrusion, TTC penalty before 0.3s after takeover",
    "coordinate_radii": (.1, .025),
}


def template(block, draw):
    """A fixed upstream maneuver, specified without a contact target."""
    if block.stratum == 1:
        values = list(_PED[draw])
        values[0] += block.width
    elif block.stratum == 2:
        values = _VEHICLE[draw]
    else:
        values = list(_MERGE[draw])
        values[1] += block.speed
    return solvers._clip(values, block.box)


def chart_forward(block, z, calls, deadline=math.inf):
    """Fit the complete opponent state at the prescribed time by forward shoots.

    Ego motion is fixed in this family. Matching the opponent's pose, speed
    and yaw rate therefore also fixes the relative speed and support geometry.
    The exact first-contact, speed band, chart and feature constraints remain
    hard acceptance tests in verify(). No hidden planting parameters enter.
    """
    goal = np.asarray([*z["states"][1], z["yaw"][1]])
    weights = np.asarray(LOCK["weights_xy_heading_speed_yaw"])
    lo, hi = np.asarray(block.box).T
    if block.stratum == 3:
        lo[2] = 2.  # the curved driver's effective minimum onset
    x = .5 * (hi + lo)
    x[1] = np.clip(goal[3], lo[1], hi[1])
    free = list(range(len(x)))
    if block.stratum == 1:
        x[3] = hi[3]
        free.remove(2)  # discrete step tick, searched separately

    def error(eta):
        if process_time() >= deadline:
            raise TimeoutError("forward chart budget")
        reset, commands = scenarios.opponent(block, eta, calls)
        diff = solvers._endpoint(reset, commands, z["tau"], calls) - goal
        diff[2] = math.remainder(diff[2], 2 * math.pi)
        return weights * diff

    # Sweep discrete pedestrian onsets with the offset at box centre. For
    # merges first align longitudinal station, then vary lane-change onset.
    if block.stratum == 1:
        x[2] = min(_onsets(lo[2], hi[2], .1),
                   key=lambda v: np.linalg.norm(error(_replace(x, 2, v))))
    base = error(x)
    slope = error(_replace(x, 0, x[0] + 1.)) - base
    if slope @ slope > 1e-10:
        x[0] = np.clip(x[0] - (slope @ base) / (slope @ slope), lo[0], hi[0])
    if block.stratum in (0, 3):
        x[3] = 3.6
        x[2] = min(_onsets(lo[2], hi[2], .2),
                   key=lambda v: np.linalg.norm(error(_replace(x, 2, v))))

    def objective(y):
        candidate = x.copy()
        candidate[free] = y
        return error(candidate)

    fit = least_squares(objective, x[free], bounds=(lo[free], hi[free]),
                        x_scale=(hi - lo)[free], method="dogbox", max_nfev=LOCK["max_fits"])
    x[free] = fit.x
    return x.tolist(), dict(nfev=fit.nfev, weighted_error=float(np.linalg.norm(fit.fun)))


def _onsets(low, high, step):
    return np.linspace(low, high, round((high - low) / step) + 1)


def _replace(x, i, value):
    y = x.copy()
    y[i] = value
    return y


def stopping_loss(block, eta, calls):
    """Geometric criticality surrogate on the committed reference only.

    Resample constant-speed ego by distance under a hypothetical stop. This
    proxy knows neither visibility nor opponent responses nor rescue labels.
    Scores favour shallow committed contact after takeover and positive
    separation if ego could brake at 4 m/s² after one tick.
    """
    plan = scenarios.reference(block, eta, calls)
    ego, peer = verifier.integrate(plan, 5.5, .01, calls)[:2]
    t = np.arange(56) * .1
    active = np.clip(t - 2.1, 0., block.speed / 4.)
    stop_t = np.minimum(2.1, t) + active - 2. * active**2 / block.speed
    stopped = ego[np.rint(100 * stop_t).astype(int)]
    gaps = geometry.distances(np.stack((ego[::10], stopped)), scenarios.EGO,
                              peer[None, ::10], plan.bodies[1])
    calls["geometry"] += gaps.size
    committed, braking = gaps
    hits = np.flatnonzero(committed <= 0.)
    ttc = t[hits[0]] - 2. if hits.size else math.inf
    return float(abs(committed[23:].min() + .2) + 2. * max(0., .25 - braking.min())
                 + 10. * max(0., .3 - ttc))


def feasible(block, draw, calls, deadline=math.inf):
    """Bounded coordinate descent over the frozen stopping/TTC surrogate."""
    x = np.asarray(template(block, draw))
    lo, hi = np.asarray(block.box).T
    loss = stopping_loss(block, x, calls)
    for radius in LOCK["coordinate_radii"]:
        for i, step in enumerate(radius * (hi - lo)):
            center = x[i]
            for value in (center - step, center + step):
                if process_time() >= deadline:
                    raise TimeoutError("forward proxy budget")
                if lo[i] <= value <= hi[i]:
                    candidate = _replace(x, i, value)
                    trial = stopping_loss(block, candidate, calls)
                    if trial < loss:
                        x, loss = candidate, trial
    return x.tolist(), loss
