"""Planner-blind geometric surrogates for committed-v1 and controlled-v1.

A lookup belongs to a specific delay. No interpolation between the two
delays, collision label, or maximum safe delay is inferred from these scores.
"""
from __future__ import annotations

import math

import numpy as np

from .. import geometry, scenarios, verifier
from ..phase1 import chart_forward


def _brake(t, v, q):
    a = 2.1 + q
    u = np.clip(t - a, 0., v / 4.)
    return np.minimum(t, a) + u - 2. * u * u / v


def _gaps(plan, paths, peer, calls):
    gaps = geometry.distances(np.stack(paths), scenarios.EGO, peer[None], plan.bodies[1])
    calls["geometry"] += gaps.size
    return gaps


def _margins(gaps, start):
    c = float(gaps[0, start:].min())
    g0, g08 = (float(g.min()) for g in gaps[1:])
    shallow = -.40 <= c <= -.05
    return dict(c=c, g0=g0, g08=g08, in_S_band=shallow,
                in_D_band=shallow and g0 >= .25 and g08 <= -.05)


def plan_components(block, plan, calls):
    """Matched S/L/D computation. TTC is +inf on a miss (null in receipts)."""
    ego, peer = verifier.integrate(plan, 5.5, .01, calls)[:2]
    t = np.arange(56) * .1
    paths = [ego[::10]]
    for q in (0., .8):
        paths.append(ego[np.rint(100. * _brake(t, block.speed, q)).astype(int)])
    gaps = _gaps(plan, paths, peer[::10], calls)
    margins = _margins(gaps, 23)
    hits = np.flatnonzero(gaps[0] <= 0.)
    ttc = float(t[hits[0]] - 2.) if hits.size else math.inf
    terms = dict(depth=abs(margins["c"] + .20), time=10. * max(0., .30 - ttc),
                 stop=2. * max(0., .25 - margins["g0"]),
                 delay=2. * max(0., margins["g08"] + .05))
    shallow = terms["depth"] + terms["time"]
    legacy = shallow + terms["stop"]
    return dict(margins, ttc=ttc, S=shallow, L=legacy, D=legacy + terms["delay"],
                active_terms={name: x for name, x in terms.items() if x > 0.})


def score_components(block, eta, calls):
    return plan_components(block, scenarios.reference(block, eta, calls), calls)


def legacy_score_notime(block, eta, calls):
    """Original arithmetic and two paths only, for F_L_notime."""
    return chart_forward.stopping_loss(block, eta, calls)


def fine_grid_check(block, plan, calls, *, coarse=None):
    """Independent 5 ms integration with interpolated braking on the 10 ms grid."""
    if coarse is None:
        coarse = plan_components(block, plan, calls)
    ego, peer = verifier.integrate(plan, 5.5, .005, calls)[:2]
    ego[:, 2] = np.unwrap(ego[:, 2])
    t = np.arange(551) * .01
    reference_t = np.arange(len(ego)) * .005
    paths = [ego[::2]]
    for q in (0., .8):
        lookup = _brake(t, block.speed, q)
        paths.append(np.column_stack([np.interp(lookup, reference_t, col) for col in ego.T]))
    fine = _margins(_gaps(plan, paths, peer[::2], calls), 230)
    changed = any(coarse[k] != fine[k] for k in ("in_S_band", "in_D_band"))
    return dict({k + "_fine": value for k, value in fine.items()}, band_changed=changed)
