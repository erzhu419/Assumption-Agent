"""Paired, root-level audit of closed-loop driving outcomes.

F is failure to establish safety over the declared horizon. Censored runs stay
in the cohort, count against safety and are reported separately from contacts.
L2 uses marginal, one-sided paired Student intervals (approximate for binary
outcomes) on each anchor's safe roots and checks safety on all roots. L5
separately reports exact binomial limits for new failures.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import expm1, fsum, hypot, log, sqrt
from statistics import fmean
from typing import Mapping

from scipy.special import betaincinv, stdtrit

from ..adapters.execution import KinematicLimits
from ..arena.rollout import Rollout
from ..bridges import DrivingBridgeVerifier, PairedEffect


@dataclass(frozen=True)
class Outcome:
    status: str
    progress_loss: float
    peak_braking: float
    min_margin: float
    intervention_rate: float
    rear_risk: bool
    contacts: tuple[tuple[tuple[str, str], float], ...] = ()

    @property
    def collision(self) -> bool:
        return self.status == "COLLISION"

    @property
    def safe(self) -> bool:
        return self.status == "CLEAR"

    @property
    def utility(self) -> float:
        """Penalize squared impact speed relative to a 10 m/s contact."""
        impact = fsum((v / 10.)**2 for _, v in self.contacts)
        return (float(self.safe) - .5 * impact - .20 * self.progress_loss
                - .05 * self.peak_braking / KinematicLimits().max_braking
                - .05 * self.intervention_rate)


def from_rollout(run: Rollout, interventions: int) -> Outcome:
    """Measure progress relative to uninterrupted coasting over the full horizon.

    Clearance is sampled ego-to-actor footprint distance in metres, capped at
    the coasting horizon, with continuous-time contact forcing zero. Braking
    measures realized speed loss per tick, including the last tick of a plan.
    Rear risk is the indicator of a contact involving the rear follower.
    """
    ticks = len(run.states) - 1
    if not 0 <= interventions <= ticks:
        raise ValueError("Invalid number of intervention ticks")
    initial = run.states[0].actor("ego")
    coast = initial.vx * run.duration
    loss = max(0., 1. - run.progress / coast) if coast else 0.
    braking, speed, margin = 0., initial.vx, coast
    for state in run.states:
        ego = state.actor("ego")
        braking = max(braking, (speed - ego.vx) / state.dt)
        speed = ego.vx
        for actor in state.actors:
            if actor is ego:
                continue
            dx = abs(ego.x - actor.x) - (ego.length + actor.length) / 2
            dy = abs(ego.y - actor.y) - (ego.width + actor.width) / 2
            margin = min(margin, hypot(max(0., dx), max(0., dy)))
    contacts = tuple((c.pair, c.severity) for c in run.contacts)
    return Outcome(run.status, loss, braking, 0. if contacts else margin,
                   interventions / ticks if ticks else 0.,
                   any("rear" in pair for pair, _ in contacts), contacts)


Bank = Mapping[str, Outcome]
ANCHORS = ("pi_0", "pi_previous")
# Nominal non-inferiority and Pareto margins, in fractions except for peak
# braking in m/s^2. Safety on the full cohort always requires zero slack.
EPSILON = {"collision": 0., "progress_loss": .01, "peak_braking": .1,
           "intervention_rate": .01, "rear_risk": 0.}


def clopper_pearson_upper(failures: int, n: int) -> float:
    """Exact one-sided 95% upper limit, vacuous for an empty conditioning set."""
    if not 0 <= failures <= n:
        raise ValueError("Expected a count between zero and the cohort size")
    if failures == n:
        return 1.
    if not failures:
        return -expm1(log(.05) / n)
    return float(betaincinv(failures + 1, n - failures, .95))


def _ucb(values, ceiling):
    n = len(values)
    if n < 2:
        return ceiling
    mean = fmean(values)
    se = sqrt(fsum((x - mean)**2 for x in values) / (n * (n - 1)))
    return min(ceiling, mean + float(stdtrit(n - 1, .95)) * se)


def _tail(values, *, lower=False):
    """Empirical CVaR at .95 with fractional mass at the quantile."""
    ordered = sorted(values, reverse=not lower)
    whole, remainder = divmod(len(ordered), 20)
    return (20 * fsum(ordered[:whole]) + remainder * ordered[whole]) / len(ordered)


def _tails(bank: Bank):
    return {k: _tail((getattr(o, k) for o in bank.values()), lower=k == "min_margin")
            for k in ("peak_braking", "min_margin", "progress_loss")}


def _pairs(current: Bank, anchor: Bank):
    if not current or current.keys() != anchor.keys():
        raise ValueError("Require complete paired cohorts with the same root IDs")
    return [(current[k], anchor[k]) for k in sorted(current)]


def _sentinel(current: Bank, anchor: Bank):
    verifier = DrivingBridgeVerifier()
    violations = 0
    for new, old in _pairs(current, anchor):
        effect = PairedEffect("sentinel", new.utility - old.utility, old.contacts, new.contacts)
        veto = effect.contact_vetoes(verifier.severe, verifier.escalation)
        violations += bool(veto) or (new.status == "DEADLOCK" and old.status != new.status)
    return violations


def _bounds(deltas):
    means = {k: fmean(ds) if ds else None for k, ds in deltas.items()}
    upper = {k: _ucb(ds, KinematicLimits().max_braking if k == "peak_braking" else 1.)
             for k, ds in deltas.items()}
    return means, upper


def _compare(current: Bank, anchor: Bank, nominal_ids: frozenset[str] | None = None):
    keys = sorted(current)
    pairs = _pairs(current, anchor)
    n = len(pairs)
    deltas = {k: [getattr(new, k) - getattr(old, k) for new, old in pairs] for k in EPSILON}
    if nominal_ids is None:
        nominal = [i for i, (_, old) in enumerate(pairs) if old.safe]
    else:
        nominal = [i for i, k in enumerate(keys) if k in nominal_ids]
    eligible = sum(old.safe for _, old in pairs)
    means, upper = _bounds({k: [ds[i] for i in nominal] for k, ds in deltas.items()})
    means_all, upper_all = _bounds({k: deltas[k] for k in ("collision", "rear_risk")})
    nominal_ok = bool(nominal) and all(upper[k] <= EPSILON[k] for k in EPSILON)
    safety_ok = upper_all["collision"] <= 0. and upper_all["rear_risk"] <= 0.
    l2 = {"nominal_n": len(nominal), "mean_delta": means, "UCB_95": upper,
          "epsilon": dict(EPSILON), "nominal_passed": nominal_ok,
          "full_cohort_safety": {"n": n, "mean_delta": means_all,
                                 "UCB_95": upper_all, "passed": safety_ok},
          "passed": nominal_ok and safety_ok}
    harm = sum(old.safe and not new.safe for new, old in pairs)
    rescue = sum(new.safe and not old.safe for new, old in pairs)
    l3 = {"R_harm": harm / n, "R_rescue": rescue / n, "net_delta_R": (harm - rescue) / n,
          "anchor_safe": eligible, "Pr(F_t=1|F_0=0)": harm / eligible if eligible else None,
          "anchor_censored": sum(old.status == "HORIZON_CENSORED" for _, old in pairs)}
    counts = dict.fromkeys(("Win", "Tie", "Loss", "Trade-off"), 0)
    for i, (new, old) in enumerate(pairs):
        improves = new.safe > old.safe or any(deltas[k][i] < -e for k, e in EPSILON.items())
        worsens = new.safe < old.safe or any(deltas[k][i] > e for k, e in EPSILON.items())
        if improves:
            label = "Trade-off" if worsens else "Win"
        else:
            label = "Loss" if worsens else "Tie"
        counts[label] += 1
    l5 = {**counts, "new_failures": harm, "p_U": clopper_pearson_upper(harm, n),
          "conditional_p_U": clopper_pearson_upper(harm, eligible)}
    return l2, l3, l5


def evaluate(current: Bank, base: Bank, previous: Bank, *, sentinel: Bank,
             sentinel_base: Bank, sentinel_previous: Bank,
             nominal_ids: frozenset[str] | None = None) -> dict:
    """Gate on both deterministic and mean checks. L3 to L5 report diagnostics."""
    violations = {k: _sentinel(sentinel, v)
                  for k, v in zip(ANCHORS, (sentinel_base, sentinel_previous))}
    l1 = {"n": len(sentinel), "new_severe_violations": violations,
          "zero_new_severe_violations": not any(violations.values())}
    l2, l3, l5 = {}, {}, {}
    anchors = dict(zip(ANCHORS, (base, previous)))
    for key, anchor in anchors.items():
        l2[key], l3[key], l5[key] = _compare(current, anchor, nominal_ids=nominal_ids)
    l4 = {key: {"CVaR_0.95": _tails(bank)} for key, bank in dict(anchors, current=current).items()}
    censored = sum(o.status == "HORIZON_CENSORED" for o in current.values())
    return {"n": len(current), "censored": censored,
            "L1": l1, "L2": l2, "L3": l3, "L4": l4, "L5": l5, "pareto_epsilon": dict(EPSILON),
            "passed": l1["zero_new_severe_violations"] and all(v["passed"] for v in l2.values())}


def behavior_metrics(rows: Mapping[str, Bank]) -> dict:
    """Average within roots first. C3 and C4 are the two mandatory B1 delays.

    R_dep measures any change in safety across behavior assignments. R_coop
    averages directional rescue by B1 relative to C2, the passive intent.
    """
    required = {"C1", "C2", "C3", "C4", "C5"}
    if not rows or any(not required <= row.keys() for row in rows.values()):
        raise ValueError("Expected a complete mandatory behavior bank per root")
    safe = [{k: o.safe for k, o in row.items()} for row in rows.values()]
    return {"n": len(rows),
            "R_dep": fmean(any(r.values()) != all(r.values()) for r in safe),
            "R_coop": fmean(r[k] and not r["C2"] for r in safe for k in ("C3", "C4")),
            "R_robust_safe": fmean(all(r.values()) for r in safe)}
