"""Offline reference for an ideal straight corridor, SI units. No CARLA control.
Both vehicles coast during their own delay, then brake uniformly until stopped.
The delay comparison uses already checked, complete causal policies.
"""
from math import isfinite
import numpy as np


def _inputs(x, h, b, rho):
    x, h, b, rho = np.broadcast_arrays(*(np.asarray(z, float) for z in (x, h, b, rho)))
    if any(not np.isfinite(z).all() for z in (x, h, b, rho)):
        raise ValueError("nonfinite input")
    if ((x < 0) | (h < 0) | (b <= 0) | (rho < 0)).any():
        raise ValueError("need speed/distance, horizon, delay >= 0 and braking magnitude > 0")
    return x, h, b, rho


def displacement(v, h, b, rho):
    """Position change at h >= 0. All arguments broadcast."""
    v, h, b, rho = _inputs(v, h, b, rho)
    u = np.minimum(np.maximum(h - rho, 0), v / b)
    return v * np.minimum(h, rho) + u * (v - 0.5 * b * u)


def inverse_speed(distance, h, b, rho):
    """Speed producing the given nonnegative displacement at h > 0."""
    d, h, b, rho = _inputs(distance, h, b, rho)
    if (h == 0).any():
        raise ValueError("initial contact must be checked separately")
    t = np.maximum(h - rho, 0)
    # Rationalized stationary branch avoids cancellation at small distances.
    den = np.sqrt((b * rho)**2 + 2 * b * d) + b * rho
    stopped = np.divide(2 * b * d, den, out=np.zeros_like(d), where=den > 0)
    return np.where(d <= 0.5 * b * t * (h + rho), stopped, (d + 0.5 * b * t**2) / h)


def minimum_rear_gap(gap, ego, follower):
    """Minimum unimpeded signed bumper gap in m, first minimizer in s.
    Each vehicle is a scalar (speed, braking magnitude, delay) tuple.
    Subtract the required buffer from the result to obtain the safety margin.
    """
    ve, be, re = map(float, ego)
    vf, bf, rf = map(float, follower)
    _inputs([ve, vf], 0, [be, bf], [re, rf])
    if not isfinite(gap) or gap < 0:
        raise ValueError("invalid initial gap")
    edges = np.unique([0., re, rf, re + ve / be, rf + vf / bf])
    def velocity(v, b, r):
        return np.maximum(0, v - b * np.maximum(0, edges - r))
    rel = velocity(ve, be, re) - velocity(vf, bf, rf)
    # On every piece, relative velocity is affine. Only - to + gives a minimum.
    i = np.flatnonzero((rel[:-1] < 0) & (rel[1:] > 0))
    roots = edges[i] - rel[i] * np.diff(edges)[i] / np.diff(rel)[i]
    times = np.sort(np.r_[edges, roots])
    gaps = gap + displacement(ve, times, be, re) - displacement(vf, times, bf, rf)
    k = np.argmin(gaps)
    return float(gaps[k]), float(times[k])


def interval_union(intervals):
    """Merge closed, finite intervals without filling holes or adding tolerance."""
    out = []
    for lo, hi in sorted((float(a), float(b)) for a, b in intervals):
        if not (isfinite(lo) and isfinite(hi) and lo <= hi):
            raise ValueError("invalid interval")
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(hi, out[-1][1]))
        else:
            out.append((lo, hi))
    return tuple(out)


def delay_frontier(contracts, now, wait, levels=(0.,)):
    """Return exact best-utility loss and equally weighted A_now(z), A_wait(z).
    Inputs are a fixed contract grid and two nonempty mappings
    frozen_policy_id -> (terminal_contract_id, normalized_whole_policy_utility).
    Every waiting policy must also be an option now, with the same score.
    Enforce actual admissibility, information parity and delay semantics upstream.
    """
    grid = tuple(contracts)
    if not grid or len(set(grid)) != len(grid) or not now or not wait:
        raise ValueError("unique nonempty grid and two nonempty libraries required")
    if any(k not in now or now[k] != value for k, value in wait.items()):
        raise ValueError("waiting policy library must be nested with identical scores")
    z = np.asarray(levels, float)
    if z.ndim != 1 or not ((0 <= z) & (z <= 1)).all():
        raise ValueError("expected a vector of levels in [0,1]")

    def evaluate(pool):
        best = dict.fromkeys(grid, -np.inf)
        for q, score in pool.values():
            if q not in best or not 0 <= score <= 1:
                raise ValueError("invalid contract or score")
            best[q] = max(best[q], score)
        u = np.array(list(best.values()))
        return float(u.max()), (u[:, None] >= z).mean(axis=0)

    j0, a0 = evaluate(now)
    jd, ad = evaluate(wait)
    return j0 - jd, a0, ad
