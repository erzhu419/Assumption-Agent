"""Phase 2 Path C. Finite-budget sensing, delayed writes and decision value."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import NormalDist
from time import perf_counter

import numpy as np
from scipy.special import betaincinv, ndtri

from .contracts import (
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, HOLD_COST, MAIN_THRESHOLDS, PROBE_COST,
    SIGMA_OBS, ProbeResult,
)
from .ledger import WHOLE_SPACE, OneSidedGroupLedger, verify_interval_invariant

T, W = 2000, 20
M = T - W + 1
LOCKED = {320: (11, 18), 600: (13, 10)}
DEV = range(19000, 19256)
PRIMARY = range(20000, 28192)
STRESS = range(30000, 31024)
INTEGRATED = range(40000, 40256)
SPLITS = dict(dev=DEV, primary=PRIMARY, stress=STRESS, integrated=INTEGRATED)
WORLDS = ("null", "H", "V", "BOTH")
PINNED, FIXED, BURST, COOLDOWN, DE, REPLAY = METHODS = (
    "Pinned-Lattice", "Fixed-LR", "Adaptive-Burst", "Fixed-Cooldown-CuSum",
    "DE-CuSum-Alg3", "Null-Timing-Replay")
COMPARATORS = (FIXED, COOLDOWN, DE, REPLAY)
STRESSES = ("opposite_sign", "staggered_onset", "gain_mismatch_0.8", "gain_mismatch_1.2")
SIGMA_REF = .60
SUPPORT = (.6, 1.2)
SLOTS = 2*T
DELAY = 20


# Certified finite-horizon bounds from the Phase 1 delta, section 3.
_Q, _U = 2**24, 2**38  # kernel and distribution units, respectively


@lru_cache(None)
def _normalizer():
    """Enclose 1/sqrt(2*pi) via Machin's formula and alternating remainders."""
    def atan(m):
        s = sum(Fraction((-1)**j, (2*j+1)*m**(2*j+1)) for j in range(20))
        return s, s + Fraction(1, 41*m**41)

    a, b = atan(5)
    c, d = atan(239)
    lo = Fraction(39894228040143267793, 10**20)
    hi = lo + Fraction(1, 10**20)
    assert 2*(16*b-4*c)*lo**2 < 1 < 2*(16*a-4*d)*hi**2
    return lo, hi


@lru_cache(None)
def _phi_bounds(x):
    if x < 0:
        lo, hi = _phi_bounds(-x)
        return 1-hi, 1-lo
    assert isinstance(x, Fraction) and x < 5
    total, term = Fraction(0), x
    for j in range(72):
        total += term / (2*j+1)
        term *= -x*x / (2*j+2)
    # The first omitted term is positive, and subsequent terms decrease.
    lo, hi = _normalizer()
    assert total >= 0
    return Fraction(1, 2) + lo*total, Fraction(1, 2) + hi*(total + term/145)


@lru_cache(None)
def _log_bounds(x):
    """Positive atanh series with geometric tail after range reduction."""
    assert x > 0
    if x < 1:
        lo, hi = _log_bounds(1/x)
        return -hi, -lo
    if x > 2:
        lo, hi = _log_bounds(x/2)
        a, b = _log_bounds(Fraction(2))
        return a+lo, b+hi
    z = (x-1)/(x+1)
    lo = 2*sum(z**j/j for j in range(1, 81, 2))
    return lo, lo + 2*z**81/(81*(1-z*z))


def _fixed_line(price, offset, slope, k):
    """Check the affine majorant at each feasible count and the floating secant."""
    c, offset, slope = map(Fraction, (price, offset, slope))
    low_log, high_log = _log_bounds(c)
    scale, phi = 10**12, NormalDist().cdf
    values = [0.]
    for n in range(1, 2*W+1):
        lo = Fraction(math.isqrt(n*scale**2), scale)
        hi = lo + Fraction(1, scale)
        x = Fraction(math.ceil((hi/2 - low_log/hi)*scale), scale)
        y = Fraction(math.floor((-hi/2 - high_log/lo)*scale), scale)
        assert _phi_bounds(x)[1] - c*_phi_bounds(y)[0] <= offset + slope*n
        d = math.sqrt(n)
        values.append(phi(d/2-math.log(c)/d) - float(c)*phi(-d/2-math.log(c)/d))
    m = values[k+1] - values[k]
    b = values[k] - m*k + 1e-11
    assert offset >= b >= 0 and slope >= m >= 0
    assert all(v <= b + m*n for n, v in enumerate(values))
    baseline = c/20 + offset
    return baseline + slope*W*320/M, (Fraction('.85')-baseline)*M/(slope*W)


def _burst_kernel(h, mean, certified):
    """Column 0 resets, 1..h-1 continue, h alarms and resets."""
    if not certified:
        grid = np.arange(h)
        edges = (grid[None, :] - grid[:, None] + .5)/4 - float(mean)
        return np.diff(np.vectorize(NormalDist().cdf)(edges), axis=1, prepend=0., append=1.)
    kernel = np.zeros((h, h+1), dtype=np.int64)
    for j in range(h):
        edges = [_phi_bounds(Fraction(2*(k-j)+1, 8)-mean) for k in range(h)]
        for k, (left, right) in enumerate(zip([(0, 0)] + edges, edges + [(1, 1)])):
            lo, hi = right[0]-left[1], right[1]-left[0]
            count = math.floor(_Q*lo)
            assert 0 <= count <= _Q*lo and _Q*hi-count < 2
            kernel[j, k] = count
    assert np.all(kernel.sum(axis=1) <= _Q)
    return kernel


def _markov(cap, h, d, certified):
    """Average pre-onset states over all M ticks, retaining the pathwise cap."""
    null, alt = (_burst_kernel(h, Fraction(i, 2), certified) for i in (-1, 1))

    def step(state, kernel, absorb=False):
        # Rows count reads spent. Wait states shift without spending. Count a
        # hit on the final read, but never propagate an exhausted path.
        w = state[:, :h] @ kernel
        if certified:
            w //= _Q
        nxt = np.zeros_like(state)
        nxt[:, 0], nxt[:, h:-1] = state[:, h], state[:, h+1:]
        nxt[1:, 1:h], nxt[1:, -1] = w[:-1, 1:h], w[:-1, 0]
        if not absorb:
            nxt[1:, -1] += w[:-1, -1]
        return nxt, w[:, -1].sum().item()

    initial = np.zeros((cap, h+d), dtype=null.dtype)
    initial[0, 0] = initial[0, h:-1] = _U//d if certified else 1/d
    state, total, carry = initial, initial.copy(), 0
    for _ in range(1, M):
        state, a = step(state, null)
        state, b = step(state, null)
        total += state
        carry += a+b
    avg = total//M if certified else total/M

    def hit(kernel, slots, start=avg):
        state, count = start, 0
        for _ in range(slots):
            state, p = step(state, kernel, absorb=True)
            count += p
        return Fraction(count, _U) if certified else count

    a, r = hit(null, 2*W), hit(alt, 2*W)
    eps = _phi_bounds(Fraction(-15, 4))[1] if certified else NormalDist().cdf(-3.75)
    both = hit(alt, 2*(W-1))*(1-2*eps)
    if not certified:  # reference.py includes the preceding tick's alarm mass.
        return dict(null=a, recall=r, confirmed_recall_lower=both,
                    confirmed_null_upper=hit(null, 2*(W-1))+carry/M,
                    single_false_upper=(W-1)*eps+carry/M)
    # Bound omitted mass for kernel quantization, all per-slot floors, phase
    # and onset averaging. Moving a matched window by one tick costs <= 1/M.
    deficit = max(_Q-int(p.sum(axis=1).min()) for p in (null, alt))
    loss = Fraction(cap*deficit, _Q) + Fraction(2*T*cap*(h+1)+d+cap*(h+d), _U)
    quiet = a + loss + Fraction(1, M)
    return dict(binary_recall_lower=r, binary_null_upper=a+loss, loss_upper=loss,
                both_lower=both, null_upper=quiet, single_upper=quiet+(W-1)*eps,
                lifetime_lower=hit(null, 2*(T-1), initial)*(1-2*eps))


def verify_theorems() -> dict:
    """Reproduce certify.py enclosures and compare to reference.py without fitting."""
    if not __debug__:
        raise RuntimeError("The certificate requires Python assertions enabled")
    assert _Q*_U < 2**63 and M*_U < 2**63
    upper, _ = _fixed_line('3.81', '.031592', '.104222', 3)
    _, required = _fixed_line('2.26', '.440976', '.041093', 7)
    assert upper <= Fraction('.558802') and math.ceil(required) == 714

    def demand(recall):
        # Binary data processing conditional on thinned pre-onset survival.
        q, s = Fraction(W, 20*M), Fraction(19, 20)
        b = Fraction(recall)-(1-s)
        return (q*_log_bounds(q/b)[0] + (s-q)*_log_bounds((s-q)/(s-b))[0])*2*M/W

    checks = demand('.85')
    assert math.ceil(checks) == 347 and demand('.82744') > 320
    false_write = (T-1)*_phi_bounds(Fraction(-15, 4))[1]**2
    assert false_write < Fraction('1.563e-5')
    adaptive = {}
    for cap, (h, d) in LOCKED.items():
        bounds = _markov(cap, h, d, True)
        ref = _markov(cap, h, d, False)
        targets = {320: (7062, 6831, 408, 425, 9838), 600: (8774, 8632, 428, 445, 9858)}
        r, both, null, single, lifetime = (Fraction(v, 10000) for v in targets[cap])
        assert r <= bounds['binary_recall_lower'] <= ref['recall']
        assert ref['null'] <= bounds['binary_null_upper']
        assert both <= bounds['both_lower'] <= ref['confirmed_recall_lower']
        assert ref['confirmed_null_upper'] <= bounds['null_upper'] <= null
        assert ref['single_false_upper'] <= bounds['single_upper'] <= single
        assert bounds['lifetime_lower'] >= lifetime
        adaptive[str(cap)] = {k: float(v) for k, v in bounds.items()}
        adaptive[str(cap)].update(h=h, d=d, reference=ref)
    return dict(fixed_recall_upper_320=float(upper), fixed_checks_85=math.ceil(required),
                fixed_budget_lower_85=float(required), lifetime_recall_upper_320=.82744,
                lifetime_checks_85=math.ceil(checks), lifetime_budget_lower_85=float(checks),
                false_write_upper=float(false_write), adaptive=adaptive)


# All arrays below use zero-based columns. Public tick numbers and onsets start at 1.
def _uniform(ids, stream, address=0):
    """Random access SplitMix64. Low address = 2*(tick-1)+slot, no method/world key.

    Separate streams 0,1 are physical noise, 2,3 private onset and stagger,
    4..7 public phase coins. Midpoints avoid both endpoints of the inverse CDF.
    """
    keys = (np.asarray(ids, dtype=np.uint64) << 32) | np.uint64(stream << 16)
    z = (keys | np.asarray(address, dtype=np.uint64)) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * np.uint64(0x94D049BB133111EB)
    z ^= z >> 31
    return ((z >> 12).astype(float) + .5) * 2.**-52


def _noise(ids, stream):
    address = np.arange(0, SLOTS, 1 if stream == 0 else 2)
    return ndtri(_uniform(np.asarray(ids)[:, None], stream, address))


@dataclass(frozen=True)
class Episode:
    """Environment tape. Only bought std_0 values and released columns are public."""
    reference: np.ndarray
    ordinary: np.ndarray
    audit: np.ndarray


def _release(x, delay):
    y = np.full_like(x, np.nan)
    y[:, delay:] = x[:, :-delay]
    return y


def make_episode(ids, world, *, noise=None):
    """Evaluator only. The matched window starts at the earlier fault for stagger."""
    if world not in WORLDS + STRESSES:
        raise ValueError(world)
    tau = 1 + (_uniform(ids, 2)*M).astype(int)
    lag = (_uniform(ids, 3)*7).astype(int)-3 if world == "staggered_onset" else 0
    t = np.arange(1, T+1)
    h = (world not in ("null", "V")) & (t >= (tau + np.maximum(-lag, 0))[:, None])
    v = (world not in ("null", "H")) & (t >= (tau + np.maximum(lag, 0))[:, None])
    shift = -.6 if world == "opposite_sign" else .6
    gain = float(world.split("_")[-1]) if world.startswith("gain_") else 1.
    z = .6 + shift*h
    b = -shift*v
    ref, ordinary = noise if noise is not None else (_noise(ids, 0), _noise(ids, 1))
    reference = SIGMA_REF*ref + b.repeat(2, axis=1)
    y = z*np.where(v, gain, 1.) + b + SIGMA_OBS*ordinary
    return Episode(reference, _release(y, 1), _release(z, DELAY)), tau


def write_ticks(public):
    """First two aligned high audits with strongly negative residuals, by release."""
    z = public.audit[:, DELAY:]
    y = public.ordinary[:, 1:T-DELAY+1]
    eligible = (z == 1.2) & (y-z < -.3)
    pair = eligible[:, 1:] & eligible[:, :-1]
    return np.where(pair.any(axis=1), pair.argmax(axis=1)+DELAY+2, 0)


@dataclass(frozen=True)
class Trace:
    slots: np.ndarray  # strictly increasing until padding at SLOTS
    exits: np.ndarray  # provisional, aligned with the purchased slots


def _sequential(reference, cap, threshold, sleep, wait, *, mu=None, two_sided=False):
    """Vectorize across episodes, advancing directly to the next paid opportunity.

    The read counter is the loop index. Neither public free channel enters this
    recursion. A reset at slot i makes i+sleep+1 the next possible read.
    """
    rows = np.arange(len(reference))
    pos = np.asarray(wait, dtype=np.int32)
    slots = np.empty((cap, len(rows)), dtype=np.int16)
    exits = np.empty_like(slots, dtype=bool)
    score = np.zeros(len(rows))
    mirror = np.zeros_like(score)
    for i in range(cap):
        slots[i] = np.minimum(pos, SLOTS)
        active = rows if pos.max() < SLOTS else rows[pos < SLOTS]
        x = np.zeros(len(rows))
        x[active] = -reference[active, pos[active]]/SIGMA_REF
        if mu is None:  # quantized burst
            score += np.rint(4*(x-.5))
            low = score <= 0
        else:  # Fixed-Cooldown-CuSum uses mu as a low-score threshold
            score = np.maximum(0., score+x-.5)
            low = score <= mu
        exits[i] = score >= threshold
        if two_sided:  # stress diagnostic only, sharing one read and one cap
            mirror += np.rint(4*(-x-.5)) if mu is None else -x-.5
            mirror_low = mirror <= (0 if mu is None else mu)
            exits[i] |= mirror >= threshold
            mirror[mirror_low | exits[i]] = 0.
            score[low] = 0.
            low &= mirror_low
        reset = low | exits[i]
        score[reset] = 0.
        pos = pos + 1 + sleep*reset
    return Trace(slots.T.copy(), exits.T.copy())


def burst(reference, cap, h, d, wait):
    return _sequential(reference, cap, h, d, wait)


def adaptive(ids, reference, cap):
    h, d = LOCKED[cap]
    return burst(reference, cap, h, d, (_uniform(ids, 4)*d).astype(int))


def _cooldown(ids, reference, cap, mu, K, A, *, two_sided=False):
    return _sequential(reference, cap, A, K, (_uniform(ids, 5)*K).astype(int),
                       mu=mu, two_sided=two_sided)


def _decusum(reference, cap, mu, h_sleep, A, *, two_sided=False):
    """Banerjee & Veeravalli, arXiv:1211.3729, Algorithm 3 (p. 13).

    Start at W=0. For W<0, iterating min(0, W+mu) reaches zero after
    ceil(-W/mu) unobserved slots. Jump directly to that next purchase.
    Path C uses an inclusive alarm and restarts at zero for repeated calls.
    """
    if not (mu > 0 and h_sleep >= 0 and A > 0):
        raise ValueError("Require mu > 0, h_sleep >= 0 and A > 0")
    rows = np.arange(len(reference))
    pos = np.zeros(len(rows), dtype=int)
    slots = np.full((cap, len(rows)), SLOTS, dtype=np.int16)
    exits = np.zeros_like(slots, dtype=bool)
    signs = np.array([1., -1.] if two_sided else [1.])[:, None]
    score = np.zeros((len(signs), len(rows)))
    for i in range(cap):
        active = rows[pos < SLOTS]
        if not len(active):
            break
        slots[i, active] = pos[active]
        x = -reference[active, pos[active]]/SIGMA_REF
        w = np.maximum(-h_sleep, score[:, active] + (signs*x - .5))
        # The two-sided stress diagnostic shares each read and wakes when
        # either sign recovers. Both restart on an upper exit.
        top = np.maximum(w[0], w[1]) if two_sided else w[0]
        alarm = top >= A
        exits[i, active] = alarm
        skips = np.ceil(np.maximum(-top, 0.)/mu)
        pos[active] += 1 + np.minimum(skips, SLOTS).astype(int)
        w[:, alarm] = 0.
        score[:, active] = np.maximum(w, 0.)  # at the next purchase
    return Trace(slots.T.copy(), exits.T.copy())


def replay_ids(ids):
    ids = np.asarray(ids)
    for split in SPLITS.values():
        if np.all((ids >= split.start) & (ids < split.stop)):
            return split.start + (ids-split.start+1) % len(split)
    raise ValueError("Replay must stay within one registered split")


def replay_slots(ids, cap):
    other = replay_ids(ids)
    return adaptive(other, SIGMA_REF*_noise(other, 0), cap).slots


def lattice(ids, cap, method):
    """Uniform circular phase over a single stride. Pinned uses tick slot zero."""
    if method not in (PINNED, FIXED) or not 0 < cap <= T:
        raise ValueError("Invalid fixed schedule")
    phase = _uniform(ids, 6 if method == PINNED else 7)
    grid = (np.arange(cap)+phase[:, None])/cap
    if method == PINNED:
        return 2*(grid*T).astype(np.int16)
    return (grid*SLOTS).astype(np.int16)


def window_lr(reference, slots):
    """Rolling signed LR through each read, including earlier slots this tick."""
    rows = np.arange(len(slots))[:, None]
    valid = slots < SLOTS
    values = np.zeros_like(slots, float)
    i, j = np.nonzero(valid)
    values[i, j] = -.5 - reference[i, slots[i, j]]/SIGMA_REF
    sums = np.cumsum(values, axis=1)
    # Count entries earlier than tick t-W+1. Sorted read times are independent
    # of test measurements in every arm using this statistic.
    start = 2*(slots//2-W+1)
    left = np.array([np.searchsorted(s, t) for s, t in zip(slots, start)])
    prior = np.where(left == 0, 0., sums[rows, left-1])
    return np.where(valid, sums-prior, -np.inf)


def confirmations(trace, ordinary):
    # Both slots exit before the same ordinary observation is released. Collapse
    # duplicate exits within a tick and discard tick T's unreleased observation.
    rows, reads = np.nonzero(trace.exits)
    release = trace.slots[rows, reads]//2+1
    inside = release < T
    calls = np.zeros_like(ordinary, bool)
    calls[rows[inside], release[inside]] = True
    return calls & (np.abs(ordinary-.6) <= .3)


def _matched(calls, tau):
    return calls[np.arange(len(tau))[:, None], tau[:, None]-1+np.arange(W)].any(axis=1)


def _null_rates(calls, tau):
    # The second rate integrates over every possible private null onset, avoiding
    # accidental selection of a high-risk detector on just 256 sampled windows.
    rows, ticks = np.nonzero(calls)
    starts, ends = np.maximum(0, ticks-W+1), np.minimum(M, ticks+1)
    if len(rows) > 1:
        starts[1:] = np.maximum(starts[1:], np.where(rows[1:] == rows[:-1], ends[:-1], 0))
    return float(_matched(calls, tau).mean()), float((ends-starts).sum()/(len(tau)*M))


def _fit_lr(public, slots, tau):
    lr = window_lr(public.reference, slots)
    best = np.full((len(slots), T), -np.inf)
    i, j = np.nonzero(slots < SLOTS-2)
    np.maximum.at(best, (i, slots[i, j]//2+1), lr[i, j])
    best[~(np.abs(public.ordinary-.6) <= .3)] = -np.inf
    peaks = np.lib.stride_tricks.sliding_window_view(best, W, axis=1).max(axis=-1)

    def cutoff(a):
        # Strictly exceed the first disallowed order statistic, including ties.
        k = a.size-1-math.floor(.045*a.size)
        return np.nextafter(np.partition(a.ravel(), k)[k], np.inf)

    threshold = float(max(cutoff(peaks), cutoff(peaks[np.arange(len(tau)), tau-1])))
    return threshold, _null_rates(best >= threshold, tau)


def _cooldown_grid(cap):
    sleeps = (12, 14, 16, 18, 20, 22) if cap == 320 else (7, 8, 9, 10, 11, 12)
    first = 23 if cap == 320 else 27
    return [dict(mu=mu, K=k, A=a/10) for mu, k, a in
            product((0., .125, .25, .375), sleeps, range(first, first+13))]


def _de_grid(cap):
    # Parameterize recovery by the maximum skip count ceil(h_sleep/mu).
    # Half steps keep a clipped undershoot away from floating point ties.
    # Deeper floors need longer maxima because fewer undershoots reach them.
    # Use the same alarm thresholds as the fixed-cooldown comparator.
    floors = (.125, .25, .5, 1., 2.)
    centers = (21, 22, 25, 32, 48) if cap == 320 else (10, 11, 12, 16, 24)
    first = 23 if cap == 320 else 27
    return [dict(mu=h/(center+offset-.5), h_sleep=h, A=a/10)
            for h, center in zip(floors, centers, strict=True)
            for offset, a in product(range(-3, 4), range(first, first+13))]


def _fit_cusum(null, changed, tau, cap, method):
    """Maximize dev BOTH recall subject to both dev null rates, then minimize risk."""
    best = None
    grid = _cooldown_grid(cap) if method == COOLDOWN else _de_grid(cap)
    for candidate in grid:
        params = {method: candidate}
        quiet = _detect(DEV, null.reference, cap, method, params, {})
        rates = _null_rates(confirmations(quiet, null.ordinary), tau)
        if max(rates) > .042:
            continue
        trace = _detect(DEV, changed.reference, cap, method, params, {})
        recall = float(_matched(confirmations(trace, changed.ordinary), tau).mean())
        key = (recall, -rates[1], -rates[0])
        if best is None or key > best[0]:
            best = key, candidate, rates
    if best is None:
        raise RuntimeError(f"No admissible dev {method}")
    return best[1], best[2], best[0][0], len(grid)


def calibrate(cap):
    """This API deliberately has no argument for evaluation data or bundle IDs."""
    null, tau = make_episode(DEV, "null")
    changed, _ = make_episode(DEV, "BOTH")
    rates = {}
    params = {"dev_null_rates": rates}
    for method in (PINNED, FIXED, REPLAY):
        slots = replay_slots(DEV, cap) if method == REPLAY else lattice(DEV, cap, method)
        params[method], rates[method] = _fit_lr(null, slots, tau)
        assert max(rates[method]) <= .045
    for method, prefix in ((COOLDOWN, "cooldown"), (DE, "de")):
        params[method], rates[method], recall, size = _fit_cusum(null, changed, tau, cap, method)
        params[f"{prefix}_recall"] = recall
        params[f"{prefix}_grid_size"] = size
        assert max(rates[method]) <= .042
    return params


def cp(k, n, alpha):
    """Lower and upper one-sided Clopper-Pearson limits, each with tail alpha."""
    if not (0 <= k <= n and n > 0 and 0 < alpha < 1):
        raise ValueError("Invalid binomial count or tail probability")
    return (float(betaincinv(k, n-k+1, alpha)) if k else 0.,
            float(betaincinv(k+1, n-k, 1-alpha)) if k < n else 1.)


# Integrated experiment. Keep the frozen IMM kernels and the universal reserve.
# Allocation, provisional routing, and persistent write permissions belong to Path C.
ARMS = tuple(f"{m}/{a}" for m in (FIXED, BURST) for a in ("A3", "A8")) + (
    "Audit-Only", "No-Repair", "Zero-Probe")


@dataclass
class _Frame:
    probes: tuple
    atoms: np.ndarray
    y: float | None = None
    audit: float | None = None


class _Continuation:
    """Flat A3 or factored A8 with a common x=1, direct-route decision layer.

    Keep a posterior checkpoint after the last finalized frame. Replay the
    unaudited suffix only when a proposal can actually be issued. This is
    equivalent to replay on each arrival because observations are exogenous.
    No frame's provisional update is multiplied into the checkpoint twice.
    """
    def __init__(self, arm):
        from .controllers import make_controller
        self.engine = make_controller(arm, scenario="R4_silent", scheduled=False,
                                      reference_noise=SIGMA_REF, dev_pool=()).engine
        self.factored = arm == "A8"
        self.model = self.engine.model
        self.checkpoint = self.engine.state
        self.atoms = self.model.targets(1., 0.).round(12)
        self.design = self.atoms.repeat(self.model.nv)
        self.pending = []

    def ingest(self, probes, ordinary, audit):
        if self.pending:
            self.pending[-1].y = ordinary
        if audit is not None:
            self.pending[-DELAY].audit = audit
        self.pending.append(_Frame(probes, self.atoms))

    def _flat(self, history, finalized):
        m, e = self.model, self.engine
        state = self.checkpoint
        for i, frame in enumerate(history):
            state = m.predict(state)
            for probe in frame.probes:
                state = e._assimilate(state, probe)
            z = self.design
            if frame.audit is not None:
                state = m.condition(state, -.5*((z-frame.audit)/e.clean_sd)**2)
                z = np.full_like(z, frame.audit)
            state = m.read(state, frame.y, z)
            if i+1 == finalized:
                self.checkpoint = state
        return m.predict(state)

    def proposal(self):
        from .imm_a3 import _single_band
        m, e = self.model, self.engine
        history = self.pending[:-1]
        finalized = max(0, len(self.pending)-DELAY)
        if self.factored and not history:
            # The first tick needs only a forecast. NumPy replay requires a past frame.
            state = m.predict_factored(self.checkpoint)
        elif self.factored:
            _, _, state = m.replay_factored(self.checkpoint, history, sd=e.clean_sd,
                                             reference_noise=SIGMA_REF, forecast_next=True)
            if finalized:
                self.checkpoint = history[finalized].prior
        else:
            state = self._flat(history, finalized)
        del self.pending[:finalized]
        for probe in self.pending[-1].probes:
            state = e._assimilate(state, probe)
        p = m.marginal(state).reshape(m.nh, m.nv).sum(axis=1)
        # Frozen central 90% model band, no extra learned inflation. The hard
        # guarantee comes from the delayed ledger, independent of this proposal.
        _, _, lo, hi = _single_band(p, self.atoms, 0.)
        return lo, hi


def _purchases(reference, trace):
    """Materialize only purchased std_0 values, preserving slot order and price."""
    probes = [() for _ in range(T)]
    provisional = np.zeros(T, bool)
    for slot, alarm in zip(trace.slots[0], trace.exits[0], strict=True):
        if slot == SLOTS:
            break
        tick = slot//2
        probes[tick] += (ProbeResult("std_0", 0., float(reference[slot]), PROBE_COST),)
        provisional[tick] |= alarm
    assert all(len(p) <= 2 for p in probes) and sum(map(len, probes)) <= 320
    return probes, provisional


def _decide(public, paid, filter_name, writes):
    """No access to onset, world, or unreleased labels. All indices here start at 0."""
    probes, provisional, calls = paid
    continuation = _Continuation(filter_name) if filter_name else None
    # Constant bin=1 and source=direct induce three identical debt streams.
    ledger = OneSidedGroupLedger(global_only=True)
    output = np.empty((T, 2))
    write = 0
    last_clean = .6
    expires = 0
    for i in range(T):
        audit = None
        if i >= DELAY:
            audit = last_clean = float(public.audit[0, i])
            ledger.audit(i+1-DELAY, audit)
            if writes and not write and i > DELAY:
                z = public.audit[0, i-1:i+1]
                y = public.ordinary[0, i-DELAY:i-DELAY+2]
                if z[0] == z[1] == 1.2 and y[0]-z[0] < -.3 and y[1]-z[1] < -.3:
                    write = i+1
        ordinary = float(public.ordinary[0, i]) if i else None
        if continuation and not write:
            continuation.ingest(probes[i], ordinary, audit)
        # A crossing holds the live decision pending Y. Confirmation temporarily
        # routes high until that crossing's audit or a contrary free observation.
        if calls[i]:
            expires = i+DELAY-1
        elif i < expires and abs(ordinary-.6) > .3:
            expires = i
        if ledger.preview(i+1, SUPPORT, 1) == WHOLE_SPACE:
            base = SUPPORT  # unused under the reserve veto
        elif write or i < expires:
            base = (1.2, 1.2)
        elif provisional[i]:
            base = SUPPORT
        elif continuation:
            base = continuation.proposal()
        else:
            base = (last_clean, last_clean)
        guarded = ledger.issue(i+1, base, 1)
        output[i] = SUPPORT if guarded == WHOLE_SPACE else guarded
    return output, write, ledger


# Keep integer numerators through paired subtraction and resampling. Monetary
# totals are cents, and coverage and service use counts of ticks or decisions.
_METRIC_UNITS = dict(coverage=T, event_service=W*len(MAIN_THRESHOLDS), event_loss=100,
                     service=T*len(MAIN_THRESHOLDS), utility=100*T, non_probe_loss=100)


def _decision_metrics(output, write, ledger, probes, target, onset):
    """Evaluator only. Match EventLog's threshold normalization and full tariff."""
    lo, hi = output.T
    misses = (target < lo) | (target > hi)
    cuts = np.asarray(MAIN_THRESHOLDS)
    yes = lo[:, None] > cuts
    no = hi[:, None] <= cuts
    truth = target[:, None] > cuts
    wrong = ((yes & ~truth) | (no & truth)).sum(axis=1)
    holds = (~(yes | no)).sum(axis=1)
    counts = np.fromiter(map(len, probes), dtype=int, count=T)
    event = slice(onset-1, onset-1+W)
    n = len(cuts)
    hold_cents, probe_cents = round(100*HOLD_COST), round(100*PROBE_COST)
    assert 100 % n == hold_cents % n == 0
    non_probe = (100*wrong + hold_cents*holds)//n
    loss = non_probe + probe_cents*counts
    totals = dict(coverage=T-int(misses.sum()), event_service=W*n-int(holds[event].sum()),
                  event_loss=int(loss[event].sum()), service=T*n-int(holds.sum()),
                  utility=-int(loss.sum()), non_probe_loss=int(non_probe.sum()))
    valid = ledger.verify_invariant(dict(enumerate(target, 1))) and verify_interval_invariant(misses)
    return dict(totals=totals, ledger_breaches=int(not valid),
                support=SUPPORT, write_tick=write, reads=int(counts.sum()),
                pre_reads=int(counts[:onset-1].sum()), event_reads=int(counts[event].sum()),
                wrong=int(wrong.sum()), holds=int(holds.sum()),
                **{k: totals[k]/unit for k, unit in _METRIC_UNITS.items()})


def run_integrated_bundle(bundle_id, params):
    ids = [bundle_id]
    noise = _noise(ids, 0), _noise(ids, 1)
    result = {a: {} for a in ARMS}
    for world in WORLDS:
        public, tau = make_episode(ids, world, noise=noise)
        slots = lattice(ids, 320, FIXED)
        traces = {FIXED: Trace(slots, window_lr(public.reference, slots) >= params[FIXED]),
                  BURST: adaptive(ids, public.reference, 320)}
        free = np.zeros(T, bool)
        inputs = {None: ([()]*T, free, free)}
        for method, trace in traces.items():
            inputs[method] = (*_purchases(public.reference[0], trace),
                              confirmations(trace, public.ordinary)[0])
        target = np.where((np.arange(1, T+1) >= tau[0]) & (world in ("H", "BOTH")), 1.2, .6)
        for arm in ARMS:
            if "/" in arm:
                method, engine = arm.split("/")
            else:
                method = BURST if arm == "No-Repair" else None
                engine = None if arm == "Audit-Only" else "A8"
            writes = arm not in ("No-Repair", "Zero-Probe")
            out, tick, ledger = _decide(public, inputs[method], engine, writes)
            assert tick == (write_ticks(public)[0] if writes else 0)
            result[arm][world] = _decision_metrics(out, tick, ledger, inputs[method][0], target, tau[0])
    return result


def _detect(ids, reference, cap, method, params, schedules, *, two_sided=False):
    if method in schedules:
        slots = schedules[method]
        exits = window_lr(reference, slots) >= params[method]
        if two_sided:
            exits |= window_lr(-reference, slots) >= params[method]
        return Trace(slots, exits)
    if method == BURST:
        if not two_sided:
            return adaptive(ids, reference, cap)
        h, d = LOCKED[cap]
        return _sequential(reference, cap, h, d, (_uniform(ids, 4)*d).astype(int), two_sided=True)
    if method == COOLDOWN:
        return _cooldown(ids, reference, cap, **params[method], two_sided=two_sided)
    if method == DE:
        return _decusum(reference, cap, **params[method], two_sided=two_sided)
    raise ValueError(method)


def _schedules(ids, cap):
    return {PINNED: lattice(ids, cap, PINNED), FIXED: lattice(ids, cap, FIXED),
            REPLAY: replay_slots(ids, cap)}


def _sample(f, ids, world, method, public, tau, trace, calls, writes):
    for i, b in enumerate(ids[:8]):
        slots = trace.slots[i]
        slots = slots[slots < SLOTS]
        record = dict(bundle=int(b), world=world, method=method, cap=320, onset=int(tau[i]),
                      slots=slots.tolist(), std_0=public.reference[i, slots].tolist(),
                      upper_exit_slots=trace.slots[i, trace.exits[i]].tolist(),
                      confirmed_ticks=(np.flatnonzero(calls[i])+1).tolist(),
                      write_tick=int(writes[i]))
        f.write(json.dumps(record, separators=(",", ":"))+"\n")


def _zero_check(null, both, tau):
    # With no purchases these are the entire stochastic public transcripts.
    # Ignore audit columns *after* the inclusive matched-window deadline.
    same_y = (null.ordinary.view(np.uint64) == both.ordinary.view(np.uint64)).all(axis=1)
    same_z = null.audit.view(np.uint64) == both.audit.view(np.uint64)
    same_z |= np.arange(T) >= tau[:, None]+W-1
    assert same_y.all() and same_z.all()
    return int(same_y.sum())


def _lifetime(trace, calls, cap):
    total = calls.sum(axis=1)
    count = (trace.slots < SLOTS).sum(axis=1)
    return np.column_stack((total, np.where(total, calls.argmax(axis=1)+1, 0),
                            count, np.where(count == cap, trace.slots[:, -1]//2+1, 0)))


def _summarize_lifetime(chunks):
    total, first, reads, exhausted = np.concatenate(chunks).T

    def conditional(x):
        return float(x[x > 0].mean()) if x.any() else None

    return dict(any_rate=float((total > 0).mean()), mean_calls=float(total.mean()),
                mean_first_tick=conditional(first), mean_reads=float(reads.mean()),
                exhaustion_rate=float((exhausted > 0).mean()),
                mean_exhaustion_tick=conditional(exhausted))


def _endpoint(k, n, world):
    index = 0 if world == "BOTH" else 1
    return dict(count=k, rate=k/n, side="lower" if not index else "upper",
                cp4=cp(k, n, .0125)[index], cp8=cp(k, n, .00625)[index])


def _limits_pass(endpoints, cap, key):
    return (endpoints["BOTH"][key] > (.5589 if cap == 320 else .85)
            and all(endpoints[w][key] < .05 for w in WORLDS[:-1]))


def _bootstrap(values):
    """Rows are entire bundles. Reuse the same resampled indices across columns."""
    n, cols = values.shape
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty((BOOTSTRAP_DRAWS, cols))
    # Multinomial multiplicities preserve all within-bundle pairings.
    for start in range(0, BOOTSTRAP_DRAWS, 128):
        block = draws[start:start+128]
        picks = rng.integers(n, size=(len(block), n))
        counts = np.array([np.bincount(row, minlength=n) for row in picks])
        block[:] = (counts @ values)/n
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    return [dict(estimate=float(m), lower95=float(l), upper95=float(u))
            for m, l, u in zip(values.mean(axis=0), lo, hi, strict=True)]


def primary(params, sample_file):
    """Run both caps using the same private onsets, measurement tape and phases."""
    hits = {(b, m, w): [] for b in LOCKED for m in METHODS for w in WORLDS}
    lifetime = {(b, m): [] for b in LOCKED for m in METHODS}
    writes = {w: [] for w in WORLDS}
    prefixes = 0
    for start in range(0, len(PRIMARY), 1024):
        ids = PRIMARY[start:start+1024]
        noise = _noise(ids, 0), _noise(ids, 1)
        data = {w: make_episode(ids, w, noise=noise)[0] for w in WORLDS}
        tau = 1 + (_uniform(ids, 2)*M).astype(int)
        prefixes += _zero_check(data["null"], data["BOTH"], tau)
        for w, public in data.items():
            write = write_ticks(public)
            assert ((write == 0) | (write >= tau+DELAY+1)).all()
            writes[w].append(write)
        for cap in LOCKED:
            schedules = _schedules(ids, cap)
            for method in METHODS:
                # Acquisition is blind to Y and z. Equal reference tapes give
                # exactly equal paths, including every post-onset reset.
                for pair in (("null", "H"), ("BOTH", "V")):
                    reference = data[pair[0]].reference
                    assert np.array_equal(reference, data[pair[1]].reference)
                    trace = _detect(ids, reference, cap, method, params[cap], schedules)
                    for world in pair:
                        public = data[world]
                        calls = confirmations(trace, public.ordinary)
                        hits[cap, method, world].append(_matched(calls, tau))
                        if world == "null":
                            lifetime[cap, method].append(_lifetime(trace, calls, cap))
                        if cap == 320 and method in (BURST, FIXED) and not start:
                            _sample(sample_file, ids, world, method, public, tau,
                                    trace, calls, writes[world][-1])
    n = len(PRIMARY)
    hits = {key: np.concatenate(v).astype(float) for key, v in hits.items()}
    rows = {}
    for cap in LOCKED:
        rows[cap] = {}
        for method in METHODS:
            endpoints = {w: _endpoint(int(hits[cap, method, w].sum()), n, w) for w in WORLDS}
            rows[cap][method] = dict(endpoints=endpoints,
                                     null_episode=_summarize_lifetime(lifetime[cap, method]),
                                     pass4=_limits_pass(endpoints, cap, "cp4"),
                                     pass8=_limits_pass(endpoints, cap, "cp8"))
    comparisons = list(product(LOCKED, COMPARATORS))
    delta = np.column_stack([hits[b, BURST, "BOTH"]-hits[b, m, "BOTH"] for b, m in comparisons])
    for (b, m), ci in zip(comparisons, _bootstrap(delta), strict=True):
        rows[b][m]["adaptive_minus_recall"] = ci
    gate = {}
    for w, chunks in writes.items():
        x = np.concatenate(chunks)
        k = int(np.count_nonzero(x))
        gate[w] = dict(count=k, rate=k/n, cp95_upper=cp(k, n, .05)[1],
                       mean_first_tick=float(x[x > 0].mean()) if k else None)
    return dict(n=n, zero_cap_identical=prefixes, by_cap=rows, writes=gate,
                primary_pass=rows[320][BURST]["pass4"],
                joint_pass=all(rows[b][BURST]["pass8"] for b in LOCKED))


def stress(params):
    noise = _noise(STRESS, 0), _noise(STRESS, 1)
    schedules = _schedules(STRESS, 320)
    results = {}
    for world in STRESSES + ("null",):
        public, tau = make_episode(STRESS, world, noise=noise)
        for two_sided in ((False, True) if world in ("opposite_sign", "null") else (False,)):
            key = world + ("_two_sided" if two_sided else "")
            results[key] = {}
            for method in METHODS:
                trace = _detect(STRESS, public.reference, 320, method, params, schedules,
                                two_sided=two_sided)
                calls = confirmations(trace, public.ordinary)
                k = int(_matched(calls, tau).sum())
                results[key][method] = dict(count=k, rate=k/len(STRESS))
    return results


_METRICS = ("coverage", "event_service", "event_loss", "service", "utility", "reads",
            "pre_reads", "event_reads", "wrong", "holds", "non_probe_loss")


def _break_even(a, b):
    """Exact ratio from integer threshold counts, aggregated before dividing."""
    def difference(key):
        return int(a[key].sum()-b[key].sum())

    extra = difference("reads")
    saved = -(difference("wrong")+Fraction(str(HOLD_COST))*difference("holds"))/len(MAIN_THRESHOLDS)
    ratio = saved/extra if extra else None
    return dict(incremental_reads=extra, saved_non_probe_loss=float(saved),
                price=float(ratio) if extra else None, exact=str(ratio) if extra else None)


def summarize_integrated(results):
    n = len(results)
    controls = ARMS[4:]
    arrays, arms = {}, {}
    series = []
    destinations = []

    def summarize(values, *, macro=False):
        row = {}
        destinations.append((row, len(WORLDS) if macro else 1))
        series.append(np.column_stack([values[k].sum(1) if macro else values[k] for k in _METRICS]))
        return row

    for arm in ARMS:
        packed = [[b[arm][w] for w in WORLDS] for b in results]
        matrices = {k: np.array([[r["totals"][k] if k in _METRIC_UNITS else r[k] for r in bundle]
                                 for bundle in packed])
                    for k in _METRICS + ("ledger_breaches", "write_tick")}
        arrays[arm] = matrices
        worlds = {}
        for i, world in enumerate(WORLDS):
            worlds[world] = summarize({k: v[:, i] for k, v in matrices.items()})
            worlds[world].update(ledger_breaches=int(matrices["ledger_breaches"][:, i].sum()),
                                 writes=int(np.count_nonzero(matrices["write_tick"][:, i])))
        arms[arm] = dict(worlds=worlds, macro=summarize(matrices, macro=True),
                         ledger_breaches=int(matrices["ledger_breaches"].sum()),
                         minimum_world_coverage=float(matrices["coverage"].mean(0).min()/T))

    pairs = list(product(ARMS[:4], controls))
    pairs.extend([(ARMS[1], ARMS[0]), (ARMS[3], ARMS[2]), (ARMS[2], ARMS[0]),
                  (ARMS[3], ARMS[1]), ("No-Repair", "Audit-Only"), ("Zero-Probe", "Audit-Only")])
    contrasts = {}
    for a, b in pairs:
        diff = {k: arrays[a][k]-arrays[b][k] for k in _METRICS}
        contrasts[f"{a} - {b}"] = dict(
            macro=summarize(diff, macro=True),
            worlds={w: summarize({k: d[:, i] for k, d in diff.items()})
                    for i, w in enumerate(WORLDS)},
            break_even=_break_even(arrays[a], arrays[b]))

    boot = iter(_bootstrap(np.column_stack(series)))
    for dest, world_count in destinations:
        for k in _METRICS:
            scale = world_count*_METRIC_UNITS.get(k, 1)
            dest[k] = {stat: value/scale for stat, value in next(boot).items()}
    best = max(controls, key=lambda a: arms[a]["macro"]["utility"]["estimate"])
    for arm in ARMS[:4]:
        row = arms[arm]
        delta = contrasts[f"{arm} - {best}"]["macro"]
        row["decision_benefit"] = (row["minimum_world_coverage"] >= .90
                                   and not row["ledger_breaches"]
                                   and delta["service"]["estimate"] > 0
                                   and delta["utility"]["lower95"] > 0)
    return dict(n=n, worlds=WORLDS, best_control=best, arms=arms, contrasts=contrasts,
                ledger_breaches=sum(r["ledger_breaches"] for r in arms.values()),
                minimum_world_coverage=min(r["minimum_world_coverage"] for r in arms.values()),
                thresholds=MAIN_THRESHOLDS, support=SUPPORT, price=PROBE_COST, delay=DELAY,
                bootstrap=dict(seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS, unit="four-world bundle"),
                design=[
                    "Frozen A3 flat and A8 factored IMM prediction and delayed replay, x=1. "
                    "Common direct central 90% model interval and universal reserve. "
                    "Whole-space reports are served on the declared support.",
                    "A crossing holds the live action. Confirmation routes high until the "
                    "crossing audit or contrary Y. Only the delayed pair may commit high.",
                    "Audit-Only uses the latest released clean label, initially 0.6. "
                    "No-Repair uses Adaptive-Burst/A8. Zero-Probe uses unpaid A8. "
                    "Both ablations disable persistent writes.",
                    "Utility is negative full loss per tick. Event loss sums 20 ticks. "
                    "Paired resampling uses integer cents before conversion to reported units. "
                    "Break-even totals are over paired episodes. A negative ratio against a "
                    "free control means no nonnegative price recovers the added loss."
                ])


def integrated(params, workers):
    from itertools import repeat
    # Initialize the frozen in-memory kernel once before forking on Linux.
    from . import imm_a3
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = []
        for result in pool.map(run_integrated_bundle, INTEGRATED, repeat(params)):
            runs.append(result)
            if len(runs) % 32 == 0:
                print(f"Integrated {len(runs)}/{len(INTEGRATED)} bundles", flush=True)
    summary = summarize_integrated(runs)
    summary.update(workers=workers, native_factored=imm_a3._native is not None)
    return summary


def _ci(row):
    return f'{row["estimate"]:.7f} [{row["lower95"]:.7f}, {row["upper95"]:.7f}]'


def _markdown(report, decision):
    p, proof = report["primary"], report["theory"]
    timing = report["seconds"]
    verdict = {True: "passed", False: "failed"}
    lines = [
        "# Phase 2 Path C", "",
        f'{p["n"]:,} paired bundles. All {p["zero_cap_identical"]:,} zero-cap prefixes '
        "match bit for bit through the deadline. Each method sees the same noise at the same slot.",
        f'The run took {timing["total"]:.2f} s, including {timing["primary_and_stress"]:.2f} s '
        f'for the primary and stress simulations and {timing["integrated"]:.2f} s for '
        f'{decision["n"]} integrated bundles on {decision["workers"]} workers.',
        "",
        f'The fixed-plan recall ceiling at 320 is {proof["fixed_recall_upper_320"]:.9f}. '
        "Reaching 85% requires at least 714 fixed reads. With a 5% lifetime limit "
        "the adaptive requirement is at least 347, and 320 permits at most 82.744%.",
        "",
        "## Certified Adaptive-Burst probabilities", "",
        "The integer Markov calculation bounds population probabilities. Sampling variation "
        "can put an empirical rate on either side of the corresponding bound.",
        "",
        "| Cap | h | d | BOTH lower | Null upper | Either single upper | Lifetime null lower |",
        "|---|---|---|---|---|---|---|"
    ]
    for b, law in proof["adaptive"].items():
        lines.append(f'| {b} | {law["h"]} | {law["d"]} | {law["both_lower"]:.7%} | '
                     f'{law["null_upper"]:.7%} | {law["single_upper"]:.7%} | '
                     f'{law["lifetime_lower"]:.7%} |')
    lines.extend([
        "",
        "Adaptive-Burst retained the locked parameters. Only bundles 19000–19255 were "
        "used to fit competitors. LR cutoffs satisfy 4.5% and both CuSum policies satisfy "
        "4.2% on dev, both at sampled onsets and averaging over every possible null onset. "
        "Each CuSum policy maximizes dev BOTH recall over its eligible grid points.",
        "",
        "Fixed-Cooldown-CuSum sleeps K slots after a low score or alarm. "
        "DE-CuSum-Alg3 uses the observation rule of [Banerjee and Veeravalli, Algorithm 3]"
        "(https://arxiv.org/pdf/1211.3729#page=13). It starts at zero and skips "
        "ceil(−W/μ) slots when W is negative, with W bounded below by −h_sleep. "
        "Path C caps purchases, alarms at W ≥ A, resets immediately for repeated calls "
        "and applies the same one-tick confirmation to both policies.",
        "",
        "| Cap | Pinned LR | Fixed LR | Replay LR | Fixed-Cooldown-CuSum (μ, K, A) | "
        "Dev recall | DE-CuSum-Alg3 (μ, h_sleep, A) | Dev recall |",
        "|---|---|---|---|---|---|---|---|"
    ])
    for b, params in report["calibration"].items():
        cooldown, de = params[COOLDOWN], params[DE]
        lines.append(f'| {b} | {params[PINNED]:.7f} | {params[FIXED]:.7f} | {params[REPLAY]:.7f} | '
                     f'({cooldown["mu"]}, {cooldown["K"]}, {cooldown["A"]}) | '
                     f'{params["cooldown_recall"]:.4%} | '
                     f'({de["mu"]:.9g}, {de["h_sleep"]}, {de["A"]}) | {params["de_recall"]:.4%} |')
    lines.extend([
        "",
        "## Matched windows", "",
        "Entries show the observed rate followed by one-sided exact limits for four and eight "
        "endpoints, respectively (tails .0125 and .00625). BOTH uses lower limits. "
        "Other worlds use upper limits. Only Adaptive-Burst is confirmatory. "
        "The four-endpoint 600 row is a separate-budget diagnostic.",
        "",
        "| Cap | Method | BOTH | Null | H | V | Pass 4 / 8 |",
        "|---|---|---|---|---|---|---|"
    ])
    for b, methods in p["by_cap"].items():
        for m, row in methods.items():
            cells = []
            for w in ("BOTH", "null", "H", "V"):
                e = row["endpoints"][w]
                cells.append(f'{e["rate"]:.5f} ({e["cp4"]:.5f} / {e["cp8"]:.5f})')
            lines.append(f'| {b} | {m} | ' + " | ".join(cells) + f' | {row["pass4"]} / {row["pass8"]} |')
    lines.extend(["", f'The four-endpoint primary test {verdict[p["primary_pass"]]}. '
                  f'The joint eight-endpoint test {verdict[p["joint_pass"]]}. '
                  "Both require all three false-call upper limits below 5% and recall "
                  "lower limits above 55.89% at 320 and 85% at 600, as applicable.",
                  "",
                  "The comparison with every measurement-independent schedule uses the "
                  "fixed-plan converse. The empirical comparisons alone cover only the "
                  "sampled methods. Both CuSum policies are adaptive.",
                  "", "### Paired recall differences", "",
                  "Adaptive-Burst minus comparator, percentile 95% intervals over 10,000 bundle draws "
                  "(seed 20261230). The cyclic replay shares neighboring bundles, so the replay "
                  "binomial limits and ordinary paired bootstrap are descriptive.", "",
                  "| Cap | "+" | ".join(COMPARATORS)+" |", "|---|"+"---|"*len(COMPARATORS)])
    for b, methods in p["by_cap"].items():
        lines.append(f"| {b} | "+" | ".join(_ci(methods[m]["adaptive_minus_recall"])
                                            for m in COMPARATORS)+" |")
    lines.extend(["", "## Null episodes and delayed writes", "",
                  "First call and exhaustion times are conditional on occurrence. "
                  "Certified lifetime lower bounds for Adaptive-Burst are 98.38% and 98.58%.",
                  "", "| Cap | Method | Any | Calls | First tick | Reads | Exhaustion | Tick |",
                  "|---|---|---|---|---|---|---|---|"])
    for b, methods in p["by_cap"].items():
        for m, row in methods.items():
            stats = ["–" if v is None else f"{v:.5f}" for v in row["null_episode"].values()]
            lines.append(f"| {b} | {m} | "+" | ".join(stats)+" |")
    lines.append("")
    for b, methods in p["by_cap"].items():
        rate = methods[BURST]["null_episode"]["any_rate"]
        lo, hi = cp(round(p["n"]*rate), p["n"], .025)
        lines.append(f"- At {b}, Adaptive-Burst called in {rate:.4%} of null episodes "
                     f"(two-sided 95% exact interval {lo:.4%} to {hi:.4%}).")
    lines.extend(["", "The write gate uses released data alone. It first becomes eligible at onset + 21 "
                  "if both audits arrive. The H-only union bound is "
                  f'{proof["false_write_upper"]:.9g}. Null and V cannot produce high clean labels. '
                  "The finite sample cannot resolve risks this small.", ""])
    for w, row in p["writes"].items():
        lines.append(f'- {w} had {row["count"]}/{p["n"]} writes ({row["rate"]:.6%}). '
                     f'The one-sided 95% upper limit is {row["cp95_upper"]:.7f}.')
    lines.extend(["", "## Stress checks outside the theorem", "",
                  "Signed policies are unchanged. The diagnostic OR updates two sign scores from "
                  "each paid read under one cap. Its adaptive versions reset on either upper exit "
                  "and sleep when both scores are low. In the DE-CuSum-Alg3 diagnostic, "
                  "both signs restart at zero when the shallower undershoot recovers. "
                  "No thresholds were recalibrated. Stagger windows start at the earlier onset. "
                  "Gain scales the clean signal before adding the offset.", "",
                  "| Scenario | "+" | ".join(METHODS)+" |", "|---|"+"---|"*len(METHODS)])
    for w, rates in report["stress"].items():
        lines.append(f"| {w} | "+" | ".join(f'{rates[m]["rate"]:.4%}' for m in METHODS)+" |")
    lines.extend(["", "## Decisions", "",
                  "The comparison holds the Path C routing and write policy fixed across the two "
                  "inference kernels. It uses the declared [0.6, 1.2] support, the four Phase 1 "
                  "cutoffs, and 0.02 per read including pre-onset purchases.", "",
                  *decision["design"], "",
                  f'Minimum arm-world coverage was {decision["minimum_world_coverage"]:.4%} '
                  f'with {decision["ledger_breaches"]} ledger breaches. '
                  f'The highest-utility control was {decision["best_control"]}.',
                  "", "| Arm | Window service | Window loss | Full service | Utility/tick | Reads | "
                  "Break-even vs audit | Utility difference vs audit (95% CI) |",
                  "|---|---|---|---|---|---|---|---|"])
    for arm, row in decision["arms"].items():
        values = [f'{row["macro"][k]["estimate"]:.7f}' for k in
                  ("event_service", "event_loss", "service", "utility", "reads")]
        contrast = decision["contrasts"].get(f"{arm} - Audit-Only")
        price = contrast["break_even"]["price"] if contrast else None
        values += ["–" if price is None else f'{price:.8f} ({contrast["break_even"]["exact"]})',
                   _ci(contrast["macro"]["utility"]) if contrast else "–"]
        lines.append(f"| {arm} | "+" | ".join(values)+" |")
    lines.extend(["", "### A8 minus A3 with paired 95% intervals", ""])
    for m in (FIXED, BURST):
        diff = decision["contrasts"][f"{m}/A8 - {m}/A3"]["macro"]
        lines.append(f'- {m} utility {_ci(diff["utility"])}, service {_ci(diff["service"])}.')
    best = decision["best_control"]
    lines.extend(["", f"### Paired comparison with {best}", "",
                  "Differences are paid arm minus control. Utility and service cover all 2,000 ticks.",
                  "", "| Arm | Utility difference (95% CI) | Service difference (95% CI) |",
                  "|---|---|---|"])
    for arm in ARMS[:4]:
        diff = decision["contrasts"][f"{arm} - {best}"]["macro"]
        lines.append(f'| {arm} | {_ci(diff["utility"])} | {_ci(diff["service"])} |')
    lines.extend(["", "### Clean coverage by world", "",
                  "| Arm | Null | H | V | BOTH | Ledger breaches |", "|---|---|---|---|---|---|"])
    for arm, row in decision["arms"].items():
        rates = [f'{row["worlds"][w]["coverage"]["estimate"]:.5%}' for w in WORLDS]
        lines.append(f'| {arm} | '+" | ".join(rates)+f' | {row["ledger_breaches"]} |')
    wins = [a for a, r in decision["arms"].items() if r.get("decision_benefit")]
    lines.extend(["", "Arms clearing the coverage, ledger, service and utility criteria against "
                  f'the best control included {", ".join(wins)}.' if wins else
                  "No paid arm cleared the decision-benefit criteria against the best control.", "",
                  "The JSON files contain the exact certificates, calibration and splits, "
                  "counts, paired contrasts, and individual arm-world intervals."])
    return "\n".join(lines)+"\n"


def _save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, default=Path("workflow/04_phase2_path_c/results"))
    args = parser.parse_args()
    start = perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    assert sum(map(len, SPLITS.values())) == len(set().union(*SPLITS.values()))
    report = dict(theory=verify_theorems(), splits={k: [v.start, v.stop-1] for k, v in SPLITS.items()},
                  T=T, W=W, M=M, sigma_ref=SIGMA_REF, sigma_ord=SIGMA_OBS, price=PROBE_COST,
                  bootstrap=dict(seed=BOOTSTRAP_SEED, draws=BOOTSTRAP_DRAWS),
                  dev_null_rates_order=["sampled", "averaged_over_all_onsets"])
    params = report["calibration"] = {b: calibrate(b) for b in LOCKED}
    print("Certified bounds and froze dev calibration", flush=True)
    first = perf_counter()
    with gzip.open(args.out/"pathc_raw_sample.jsonl.gz", "wt", encoding="utf-8") as sample:
        report["primary"] = primary(params, sample)
    report["stress"] = stress(params[320])
    second = perf_counter()
    report["seconds"] = dict(proof_and_dev=first-start, primary_and_stress=second-first)
    _save(args.out/"pathc_metrics.json", report)
    print(f"Primary and stress completed in {second-first:.2f}s", flush=True)
    decision = integrated(params[320], args.workers)
    report["seconds"].update(integrated=perf_counter()-second, total=perf_counter()-start)
    _save(args.out/"pathc_integrated.json", decision)
    _save(args.out/"pathc_metrics.json", report)
    (args.out/"pathc_summary.md").write_text(_markdown(report, decision), encoding="utf-8")
    print(report["seconds"], flush=True)


if __name__ == "__main__":
    main()
