"""Offline acquisition and transfer boundaries for G1a.

All losses and acquisition prices use the same units. The finite experiments
use rational arithmetic throughout, converting to floats only for reporting.
No observation of a future outcome enters the acquisition policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from itertools import product

from .coupled_benchmark import run_g1a_theory_audit

HORIZONS = (1, 2, 4, 8, 16, 32)
TARIFFS = (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)


def _amount(x):
    q = x if isinstance(x, Fraction) else Fraction(str(x))
    if q < 0:
        raise ValueError("Negative cost, probability or saving")
    return q


def _weights(probabilities, n):
    weights = tuple(map(_amount, probabilities))
    if len(weights) != n or sum(weights) != 1:
        raise ValueError("Expected one probability per outcome summing to one")
    return weights


@dataclass(frozen=True)
class PanelPlan:
    buy_reference: bool
    use_reference: tuple[bool, ...]
    risk: float
    acquisition: float
    objective: float
    risk_limit_feasible: bool | None


def _route(x):
    if isinstance(x, (list, tuple)):
        acquisition, risk = x
        return _amount(acquisition), _amount(risk)
    return _amount(x), Fraction(0)


def cost_sensitive_panel(local, via, price, *, risk_limit=None, valid=True, expired=False):
    """Optimize a star after screening.

    Each sequence supplies one (incremental acquisition, expected decision
    loss) pair per sibling. A scalar denotes pure acquisition. The shared
    price is charged once, and a local alternative remains available after
    purchase. A requested cap is on *total* expected loss. If infeasible,
    return the unconstrained optimum and flag the failure. Ties skip purchase.
    """
    routes = tuple(zip(map(_route, local), map(_route, via), strict=True))
    if not routes:
        raise ValueError("Empty panel")
    price = _amount(price)
    limit = None if risk_limit is None else _amount(risk_limit)
    plans = []
    for buy in (False, True) if valid and not expired else (False,):
        # (risk, acquisition, routes). With a hard cap, keep the Pareto
        # frontier. Without it the additive objective needs just one prefix.
        frontier = [(Fraction(0), price if buy else Fraction(0), ())]
        for choices in routes:
            extensions = [
                (risk + loss, cost + fee, path + (bool(i),))
                for risk, cost, path in frontier
                for i, (fee, loss) in enumerate(choices[: 1 + buy])
            ]
            if limit is None:
                frontier = [min(extensions, key=lambda s: (s[0] + s[1], s[2]))]
            else:
                frontier = []
                for state in sorted(extensions):
                    if not frontier or state[1] < frontier[-1][1]:
                        frontier.append(state)
        plans.extend((loss + fee, buy, path, loss, fee) for loss, fee, path in frontier)
    feasible = [p for p in plans if limit is None or p[3] <= limit]
    total, buy, path, loss, fee = min(feasible or plans)
    return PanelPlan(
        buy, path, float(loss), float(fee), float(total), None if limit is None else bool(feasible)
    )


def _instance(deltas, rho, c_local):
    values, ratio, unit = tuple(map(_amount, deltas)), _amount(rho), _amount(c_local)
    if not values or not unit:
        raise ValueError("A non-empty panel and a positive local unit are required")
    return values, ratio, unit


def predict_boundary1(deltas, rho, *, c_local=1, valid=True, expired=False):
    """Closed form for nonnegative, dimensionless net local savings.

    Remove each sibling's unavoidable cost. Then skipping costs c_local * S
    and a valid buy costs c_local * rho. A tie incurs no new acquisition.
    """
    values, ratio, unit = _instance(deltas, rho, c_local)
    usable = bool(valid and not expired)
    m, s = (max(values), sum(values)) if usable else (0, 0)
    return dict(
        K=len(values),
        rho=float(ratio),
        M=float(m),
        S=float(s),
        c_local=float(unit),
        valid=bool(valid),
        expired=bool(expired),
        joint_buy=ratio < s,
        myopic_buy=ratio < m,
        reference_first_buy=usable,
        saving=float(unit * max(0, s - ratio)),
        saving_vs_myopic=float(unit * (s - ratio)) if m <= ratio < s else 0.0,
    )


def _star_dp(values, price, usable=True):
    """Bellman enumeration with local service, grounding and grounded service.

    For K <= 8 branch on every possible next sibling. For larger panels,
    service in index order is sufficient. The costs are known after screening
    and any purchase can be commuted to the front without increasing cost.
    A memoized state consists of unfinished siblings and reference ownership.
    """
    n = len(values)

    @cache
    def solve(mask, grounded):
        if not mask:
            return 0
        candidates = []
        if usable and not grounded:
            candidates.append(price + solve(mask, True))
        todo = mask if n <= 8 else mask & -mask
        while todo:
            bit = todo & -todo
            tail = solve(mask ^ bit, grounded)
            candidates.append(values[bit.bit_length() - 1] + tail)
            if grounded:
                candidates.append(tail)
            todo ^= bit
        return min(candidates)

    full = (1 << n) - 1
    optimum = solve(full, False)
    prepaid = price + solve(full, True) if usable else None
    skip = sum(values)
    solve.cache_clear()
    return optimum, skip, prepaid


def verify_boundary1_exact_dp(deltas=None, rho=None, *, c_local=1, valid=True, expired=False):
    """Check one instance, or run the entire G1a boundary-one grid with no arguments."""
    if deltas is None and rho is None:
        return _boundary1_sweep()
    values, ratio, unit = _instance(deltas, rho, c_local)
    row = predict_boundary1(values, ratio, c_local=unit, valid=valid, expired=expired)
    local = tuple(unit * v for v in values)
    price = ratio * unit
    plan = cost_sensitive_panel(local, [0] * len(local), price, valid=valid, expired=expired)
    usable = valid and not expired
    optimum, skip, prepaid = _star_dp(local, price, usable)
    myopic = any(_star_dp((v,), price, usable)[0] < v for v in local)
    passed = (
        row["joint_buy"] == plan.buy_reference == (optimum < skip)
        and row["myopic_buy"] == myopic
        and row["reference_first_buy"] == (prepaid is not None)
        and row["saving"] == float(skip - optimum)
        and row["saving_vs_myopic"] == float((prepaid if myopic else skip) - optimum)
        and plan.objective == float(optimum)
    )
    return dict(
        row,
        dp_objective=float(optimum),
        skip_objective=float(skip),
        buy_objective=None if prepaid is None else float(prepaid),
        passed=passed,
    )


def adaptive_vs_fixed(scenarios, rho, *, probabilities=None, c_local=1):
    """Compare screening-contingent DP with a single pre-screen buy/skip.

    Outcomes specify a joint distribution over entire panels, so a common
    shock is sampled once. No sibling independence assumption is needed.
    """
    rows = [_instance(s, rho, c_local) for s in scenarios]
    if len({len(s) for s, _, _ in rows}) != 1:
        raise ValueError("Supply one or more screens of the same panel")
    n = len(rows)
    weights = (Fraction(1, n),) * n if probabilities is None else _weights(probabilities, n)
    adaptive = skip = buy = surplus = shortfall = 0
    for (s, ratio, unit), w in zip(rows, weights, strict=True):
        opt, local, prepaid = _star_dp(tuple(unit * v for v in s), unit * ratio)
        adaptive += w * opt
        skip += w * local
        buy += w * prepaid
        surplus += w * max(0, sum(s) - ratio)
        shortfall += w * max(0, ratio - sum(s))
    fixed = min(skip, buy)
    gain = fixed - adaptive
    predicted = _amount(c_local) * min(surplus, shortfall)
    straddles = surplus > 0 and shortfall > 0
    return dict(
        K=len(rows[0][0]),
        rho=float(rho),
        straddles=straddles,
        fixed_buy=buy < skip,
        fixed_objective=float(fixed),
        adaptive_objective=float(adaptive),
        gain=float(gain),
        predicted_gain=float(predicted),
        abs_error=float(abs(gain - predicted)),
        passed=gain == predicted and (gain > 0) == straddles,
    )


def _boundary1_sweep():
    grid, adaptive = [], []
    for k, rho in product(HORIZONS, TARIFFS):
        grid.append(verify_boundary1_exact_dp([1] * k, rho))
        # One common shock switches the entire panel off. A second screen
        # features heterogeneous siblings, the third is uniformly active.
        screens = [[0] * k, [0.5 if i % 2 else 2 for i in range(k)], [1] * k]
        adaptive.append(
            adaptive_vs_fixed(screens, rho, probabilities=(0.25, 0.5, 0.25), c_local=2.5)
        )
    edges = [verify_boundary1_exact_dp([1, 2, 0], r, c_local=2.5) for r in (1, 2, 2.5, 3, 4)] + [
        verify_boundary1_exact_dp([1, 1], 0.25, valid=False),
        verify_boundary1_exact_dp([1, 1], 0.25, expired=True),
    ]
    cases = mismatches = 0
    for k in range(1, 5):
        for vector, rho in product(product((0, 0.5, 1, 2), repeat=k), TARIFFS):
            cases += 1
            mismatches += not verify_boundary1_exact_dp(vector, rho)["passed"]
    crosses = sum(r["straddles"] for r in adaptive)
    return dict(
        grid=grid,
        edges=edges,
        adaptive=adaptive,
        straddling_cases=crosses,
        exhaustive_cases=cases,
        exhaustive_mismatches=mismatches,
        max_adaptive_error=max(r["abs_error"] for r in adaptive),
        passed=mismatches == 0
        and crosses > 0
        and all(r["passed"] for r in grid + edges + adaptive),
    )


def _risk(p, c_fa, c_fr, c_d):
    if not 0 <= p <= 1:
        raise ValueError("Probability outside [0, 1]")
    return min(c_fa * p, c_fr * (1 - p), c_d)


def bayes_risk(p, c_fa=1, c_fr=1, c_d=0.25):
    """Expected loss of the best accept/reject/defer action at disqualification p."""
    return float(_risk(*map(_amount, (p, c_fa, c_fr, c_d))))


def _evsi(priors, posteriors, probabilities, discounts, costs):
    rows = [tuple(map(_amount, row)) for row in posteriors]
    weights = _weights(probabilities, len(rows))
    columns = zip(*rows, strict=True)
    total = 0
    for prior, posterior, d in zip(priors, columns, discounts, strict=True):
        p, d = _amount(prior), _amount(d)
        if d > 1 or sum(w * q for w, q in zip(weights, posterior)) != p:
            raise ValueError("Invalid discount or posterior inconsistent with prior")
        after = sum(w * _risk(q, *costs) for w, q in zip(weights, posterior))
        total += d * (_risk(p, *costs) - after)
    return total


def boundary2_evsi(priors, posteriors, probabilities, discounts, *, c_fa=1, c_fr=1, c_d=0.25):
    """Gross value of one explanation after the current decision is settled.

    Each posterior row gives the future disqualification probabilities under
    one possible test outcome. Each column corresponds to one future decision.
    Discounts are per-decision probabilities of continued validity.
    """
    costs = tuple(map(_amount, (c_fa, c_fr, c_d)))
    return float(_evsi(priors, posteriors, probabilities, discounts, costs))


def buy_explanation(
    priors, posteriors, probabilities, discounts, price, *, c_fa=1, c_fr=1, c_d=0.25
):
    """Buy only when valid future reductions in decision risk cover the test."""
    costs = tuple(map(_amount, (c_fa, c_fr, c_d)))
    return _evsi(priors, posteriors, probabilities, discounts, costs) > _amount(price)


def _pivotal_dp(h, pivots, d, defer):
    """Evaluate skip and diagnose branches directly in the latent world tree.

    Each signal branch carries *joint mass* over the two possible mechanisms.
    Expiry makes the signal unavailable. Following the test there is no label
    feedback, so the continuation cost is the same for all three actions.
    """
    half = Fraction(1, 2)
    skip = buy = 0
    for signal in (None, 0, 1):
        if signal is None:
            mass = (half, half)
        else:
            mass = tuple(half * Fraction(9 if signal == b else 1, 10) for b in (0, 1))
        continuation = 0
        for j in reversed(range(h)):
            # For non-pivotal futures both explanations imply the same fair
            # coin. For pivotal ones, disqualification is the latent bit.
            reject, accept = mass if j < pivots else (half * sum(mass),) * 2
            continuation = min(
                accept + continuation, reject + continuation, defer * sum(mass) + continuation
            )
        if signal is None:
            skip = continuation
        else:
            buy += continuation
    return skip, d * buy + (1 - d) * skip


def run_boundary2_pivotal_campaigns():
    """Vary pivotality while keeping each marginal disqualification rate at 1/2.

    The present action is already correct and has zero loss in both branches.
    The optional binary diagnostic costs 1/4 and has sensitivity and specificity
    9/10. The horizon-only rule prices every future as pivotal. We also bound
    mistakes of *any* rule that can see H, d and the tariff but not pivotality.
    """
    half, price = Fraction(1, 2), Fraction(1, 4)
    designs = [(4, p) for p in (0, 1, 2, 4)] + [(2, 2), (8, 2)]
    rows, counts = [], {}
    for (h, pivots), d, defer in product(designs, (0, half, 1), (price, 1)):
        prior = [half] * h
        posterior = [
            [q] * pivots + [half] * (h - pivots) for q in (Fraction(1, 10), Fraction(9, 10))
        ]
        value = _evsi(prior, posterior, (half, half), [d] * h, (1, 1, defer))
        skip, diagnosed = _pivotal_dp(h, pivots, d, defer)
        buy = buy_explanation(prior, posterior, (half, half), [d] * h, price, c_d=defer)
        dp_buy = diagnosed + price < skip
        unit = Fraction(2, 5) if defer == 1 else Fraction(3, 20)
        horizon_buy = h * d * unit > price
        best = min(skip, diagnosed + price)
        counts.setdefault((h, d, defer), [0, 0])[dp_buy] += 1
        rows.append(
            dict(
                H=h,
                H_pivot=pivots,
                d=float(d),
                c_d=float(defer),
                value=float(value),
                buy=buy,
                dp_buy=dp_buy,
                dp_objective=float(best),
                horizon_buy=horizon_buy,
                horizon_regret=float((diagnosed + price if horizon_buy else skip) - best),
                passed=value == skip - diagnosed == pivots * d * unit and buy == dp_buy,
            )
        )
    minimum_errors = sum(min(group) for group in counts.values())
    return dict(
        rows=rows,
        test_cost=float(price),
        horizon_mismatches=sum(r["horizon_buy"] != r["dp_buy"] for r in rows),
        minimum_horizon_mismatches=minimum_errors,
        dp_mismatches=sum(r["buy"] != r["dp_buy"] for r in rows),
        passed=minimum_errors > 0 and all(r["passed"] for r in rows),
    )


def run_g1a_v2_audit(n_trials=2000, seed=20261218):
    """Run the frozen G1a controls and both exact finite decision experiments."""
    v1 = run_g1a_theory_audit(n_trials, seed)
    boundary1 = verify_boundary1_exact_dp()
    boundary2 = run_boundary2_pivotal_campaigns()
    return dict(
        v1=v1,
        boundary1=boundary1,
        boundary2=boundary2,
        passed=all(r["passed"] for r in (v1, boundary1, boundary2)),
    )
