"""Finite witnesses for the Wave 1 bounds, with ticks numbered from one.

The direct suffix and path enumerations deliberately do not use the online
ledger recurrence. They provide independent checks of its implementation.
"""

from itertools import product
from math import ceil, isclose, log, sqrt
from statistics import NormalDist
from typing import Mapping, NamedTuple

from .contracts import ALPHA, PROBE_COST, SIGMA_OBS
from .ledger import FeasibleHistoryLedger, OneSidedGroupLedger, next_debt


def verify_theorem_a() -> tuple[tuple[float, float, float], ...]:
    """Return (D, best balanced accuracy, minimum wide probability) rows."""
    normal = NormalDist()
    phi = normal.cdf
    q = normal.inv_cdf(1 - ALPHA)
    rows = []
    for d in (0, 1, 2, 2 * normal.inv_cdf(.85), 2 * q, 3):
        accuracy = phi(d / 2)
        wide = max(0., 1 - ALPHA - phi(d - q))
        # At d=0, the test statistic can be an independent N(0,1) draw.
        lo, hi = (d - q, q) if d < 2 * q else (d / 2, d / 2)
        for world in (0, 1):
            cdf = NormalDist(mu=world * d).cdf
            correct = cdf(d / 2) if world == 0 else 1 - cdf(d / 2)
            miss = 1 - cdf(hi) if world == 0 else cdf(lo)
            assert isclose(correct, accuracy, abs_tol=1e-12)
            assert miss <= ALPHA + 1e-12
            assert isclose(cdf(hi) - cdf(lo), wide, abs_tol=1e-12)
        rows.append((d, accuracy, wide))
    return tuple(rows)


def verify_proposition_b() -> dict[int, tuple[int, int, int]]:
    """Minimize the contrast variance in noise-variance units for every N."""
    allocations = {}
    for n in range(4, 101):
        variance, allocation = min(
            (.25 / a + .25 / b + 1 / (n - a - b), (a, b, n - a - b))
            for a in range(1, n - 1)
            for b in range(1, n - a)
        )
        k, r = divmod(n, 4)
        a, b = k + (r == 3), k + (r >= 2)
        assert allocation == (a, b, n - a - b)
        assert isclose(variance, 4 / n) == (r == 0)
        if r:
            assert variance > 4 / n
        allocations[n] = allocation

    # The M13 quadratic changes the midpoint by g*eta/4. Even a perfect
    # three-level experiment misses a cubic vanishing at all three levels.
    for g, eta in product((-.5, 1., 1.5), (-.8, .6)):
        for u in (0., .5, 1., .25):
            nominal = g * u
            quadratic = g * (u + eta * u * (1 - u))
            cubic = g * (u + eta * u * (u - .5) * (1 - u))
            assert (quadratic == nominal) == (u in (0., 1.))
            assert (cubic == nominal) == (u in (0., .5, 1.))
            if u == .5:
                assert isclose(quadratic - nominal, g * eta / 4)
    return allocations


def verify_theorem_c() -> dict:
    """Check blind-window search bounds, including right-edge truncation."""
    horizon, window, cap = 2000, 20, 80
    m = horizon - window + 1
    a, r = .05, .85
    kl = a * log(a / r) + (1 - a) * log((1 - a) / (1 - r))
    expected = (r - a) * m / window
    kl_cap = ceil(kl * m / (.5 * window))
    ages = range(1, window + 1)
    avg_hit = sum(min(1., cap * u / m) for u in ages) / window
    wide_floor = max(0., 1 - 2 * ALPHA - avg_hit)
    assert isclose(expected, 79.24) and ceil(expected) == 80
    assert kl_cap == 320 and round(100 * wide_floor, 2) == 37.60

    lattice = set(range(20, horizon + 1, 25))
    assert len(lattice) == cap
    hits = []
    for u in ages:
        count = sum(any(t in lattice for t in range(k, k + u)) for k in range(1, m + 1))
        assert count == (cap - 1) * u + max(0, u - (max(lattice) - m))
        assert count <= min(m, cap * u)
        hits.append(count)
    schedules = 0
    for xs in product((0, 1), repeat=9):
        for w in range(1, 10):
            for u in range(1, w + 1):
                count = sum(any(xs[k:k + u]) for k in range(10 - w))
                assert count <= min(10 - w, u * sum(xs))
        schedules += 1
    assert schedules == 512
    return dict(expected_checks=expected, count_cap=ceil(expected), kl_cap=kl_cap,
                wide_floor=wide_floor, lattice_hits=tuple(hits), schedules=schedules)


def verify_routing_counterexample() -> tuple[float, float]:
    """Choose the unique shortest interval before seeing the target zero."""
    bins = range(10)
    experts = [[(1, 1) if x == i else (-1, 1) for x in bins] for i in bins]
    routed = [min(options, key=lambda band: band[1] - band[0]) for options in zip(*experts)]

    def coverage(bands):
        return sum(lo <= 0 <= hi for lo, hi in bands) / len(bands)

    assert all(coverage(expert) == .9 for expert in experts)
    assert coverage(routed) == 0.
    return coverage(experts[0]), coverage(routed)


def _suffix(errors):
    """Brute-force largest suffix excess, computed in integer tenths."""
    n = len(errors)
    return max(10 * sum(errors[i:]) - (n - i) for i in range(n + 1)) / 10


def _check_pulse():
    def edges(phase, tick):
        yield int(tick == phase), phase

    dp = FeasibleHistoryLedger(range(1, 11), edges, beta=.9)
    reserve = OneSidedGroupLedger(beta=.9, global_only=True)
    feasible_served = reserve_served = 0
    for tick in range(1, 11):
        assert dp.required(tick) <= {0}
        feasible_served += dp.issue(tick, (0, 0)) == (0, 0)
        reserve_served += reserve.issue(tick, (0, 0)) == (0, 0)
        assert len(dp.debts) == 10
        for phase, d in dp.debts.items():
            errors = [int(i == phase) for i in range(1, tick + 1)]
            assert d[("all",)] == _suffix(errors) <= .9
    assert (feasible_served, reserve_served) == (10, 1)
    dp.audit(1, 1.)
    assert set(dp.debts) == {1} and not dp.model_escape
    dp.audit(2, 1.)
    assert dp.model_escape and not dp.debts
    return feasible_served, reserve_served, dp.model_escape


def _check_dp_prefixes() -> int:
    """Compare the entire merged frontier with direct full-path enumeration."""
    def edges(path, tick):
        yield path[0], path[1:]

    paths = tuple(product((0, 1), repeat=3))
    cases = 0
    for mask in range(1, 1 << len(paths)):
        possible = [p for i, p in enumerate(paths) if mask & (1 << i)]
        for bands in product(((0, 0), (1, 1), (0, 1)), repeat=3):
            dp = FeasibleHistoryLedger(possible, edges, beta=.9)
            for tick, band in enumerate(bands, 1):
                brute = {}
                for path in possible:
                    errors = [int(z < lo or z > hi) for z, (lo, hi) in zip(path[:tick], bands)]
                    tail = path[tick:]
                    brute[tail] = max(brute.get(tail, 0.), _suffix(errors))
                trial = dp.trial(tick, band)
                assert {s: d[("all",)] for s, d in trial.items()} == brute
                safe = max(brute.values()) <= .9
                assert (dp.required(tick) <= set(band)) == safe
                assert (dp.preview(tick, band) == band) == safe
                cases += 1
                if not safe:
                    break
                issued = dp.issue(tick, band)
                assert issued == band
                assert dp.debts == trial
    assert cases == 18_351
    return cases


def verify_suffix_and_dp_ledger() -> dict:
    sequences = 0
    for errors in product((0, 1), repeat=12):
        debt = 0.
        for tick, miss in enumerate(errors, 1):
            debt = next_debt(debt, miss)
            assert isclose(debt, _suffix(errors[:tick]), abs_tol=1e-12)
        sequences += 1
    assert sequences == 4096
    feasible, reserve, escape = _check_pulse()
    return dict(sequences=sequences, feasible_served=feasible, reserve_served=reserve,
                model_escape=escape, dp_prefixes=_check_dp_prefixes())


class GaussianProbe(NamedTuple):
    """One fixed binary experiment with fresh, common-variance Gaussian noise."""

    mean0: float
    mean1: float
    sigma: float = SIGMA_OBS
    cost: float = PROBE_COST


def preserves_probe_menu(old: Mapping[str, GaussianProbe], new: Mapping[str, GaussianProbe]) -> bool:
    """Require the original independent reading kernels and tariffs by ID.

    This checks the probe menu only. General stateful replacement also needs
    a certificate for transitions and future access to the menu.
    """
    return all(new.get(name) == kernel for name, kernel in old.items())


def verify_distinguishing_probe_deletion_guard() -> tuple[float, float]:
    """Remove the only standard in a silent pair with one boundary read."""
    def separation(menu):
        return sqrt(sum(((p.mean1 - p.mean0) / p.sigma) ** 2 for p in menu.values()))

    old = {"boundary_1": GaussianProbe(.6, .6), "std_0": GaussianProbe(0., -.6)}
    deleted = {"boundary_1": old["boundary_1"]}
    before, after = separation(old), separation(deleted)
    assert isclose(before, 7.5) and after == 0
    assert preserves_probe_menu(old, old.copy())
    assert not preserves_probe_menu(old, deleted)
    assert not preserves_probe_menu(old, {**deleted, "std_0": GaussianProbe(0., 0.)})
    return before, after


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run the verifiers with assertions enabled")
    print("D       accuracy   min_wide")
    for row in verify_theorem_a():
        print("%7.4f %10.6f %10.6f" % row)
    print("Optimal allocations and endpoint warps checked through N =", max(verify_proposition_b()))
    print("Blind search", verify_theorem_c())
    print("Marginal and routed coverage", verify_routing_counterexample())
    print("Debt and delayed labels", verify_suffix_and_dp_ledger())
    print("D before and after rejected deletion", verify_distinguishing_probe_deletion_guard())
