"""Matched trigger ablations on one frozen, pre-decision policy library.

The arms only request activation. Controller authority, support and the nuisance
budget belong to the common executor. Calibrate the thresholds on the same
discovery panel before freezing them. The defaults are offline examples.
"""
from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from math import inf, isfinite
from numbers import Real

from . import boundary
from .lattice import BASE, GRID_V2, Feasibility, NestedPolicyLibrary


ARMS = ("G0", "G1", "G2", "G3", "G4", "G5", "G6")
# Gains are differences of bounded utilities. Treat roundoff as a tie.
_TIE_EPS = 1e-12


def _check(name: str, value: float, upper: float = 1.) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= upper:
        raise ValueError(f"invalid {name}")


@dataclass(frozen=True, slots=True)
class TriggerInputs:
    """A TTC of +inf means no predicted contact. Bounds refer to G6 utilities."""

    ttc_s: float
    threat_score: float
    nested_library: NestedPolicyLibrary
    guard_active: bool
    utility_error_eps: float = 0.
    j0_lo: float | None = None
    jd_hi: float | None = None

    def __post_init__(self):
        _check("ttc_s", self.ttc_s, inf)
        _check("threat_score", self.threat_score)
        _check("utility_error_eps", self.utility_error_eps)
        if type(self.guard_active) is not bool:
            raise ValueError("guard_active must be a Boolean")
        if self.j0_lo is not None or self.jd_hi is not None:
            _check("j0_lo", self.j0_lo)
            _check("jd_hi", self.jd_hi)


@dataclass(frozen=True, slots=True)
class TriggerThresholds:
    gamma_ttc: float = 2.
    gamma_threat: float = .5
    gamma_shrink: float = .1
    gamma_deadline: float = .25
    gamma_g4: float = .05
    gamma_d: float = .05
    gamma_b: float = .05
    delta: float = 0.

    def __post_init__(self):
        for name in ("gamma_ttc", "gamma_deadline"):
            _check(name, getattr(self, name), inf)
            if not isfinite(getattr(self, name)):
                raise ValueError(f"invalid {name}")
        for name in ("gamma_threat", "gamma_shrink", "gamma_g4", "gamma_d", "gamma_b", "delta"):
            _check(name, getattr(self, name))


@dataclass(frozen=True, slots=True)
class TriggerDecision:
    """G0 and G3 use seconds (lower is more urgent). G6 scores weighted VoP_d."""

    arm: str
    activate: bool
    score: float | None
    vop_b0: float
    vop_d: float
    delay_s: float
    raw_shrinkage: float
    latest_feasible_delay: float | None
    reason: str


@dataclass(frozen=True, slots=True)
class ActionConsistentDecision:
    """The best immediate candidate is reported even when the request is declined."""

    activate: bool
    status: str
    contract_id: str | None
    u_imm: float | None
    u_b0: float
    j_050_full: float
    w_wait_full: float
    vop_b0: float | None
    vop_d: float | None
    reason: str


_ZERO_SHIFT = frozenset(q.contract_id for q in GRID_V2 if q.lateral == 0.)


def _strict_gain(utility: float, reference: float, minimum: float, margin: float) -> bool:
    # Roundoff can turn a tie into a gain in one of the two equivalent
    # comparisons (e.g. .90 - .85 > .05). Defer to the tie in that case.
    return utility - reference > minimum + margin and reference < utility - minimum - margin


def evaluate_action_consistent_trigger(
    library: NestedPolicyLibrary, prior: float, *,
    mask: int | Collection[str] | None = None,
    thresholds: TriggerThresholds = TriggerThresholds(),
    guard_active: bool = True, eps_exec: float = 1e-9, eps_u: float = 0.,
) -> ActionConsistentDecision:
    """Compare the selected immediate action to the unrestricted waiting options.

    Bit i admits the i-th non-base contract in library order. A collection
    admits its named contracts. Neither form restricts the waiting pools.
    """
    _check("prior", prior)
    _check("eps_exec", eps_exec)
    _check("eps_u", eps_u)
    if type(guard_active) is not bool:
        raise ValueError("guard_active must be a Boolean")
    if isinstance(mask, int):
        if isinstance(mask, bool) or not 0 <= mask < (1 << (len(GRID_V2) - 1)):
            raise ValueError("expected a nonnegative mask of at most 28 bits")
        contracts = (q for q in library.contracts if q != BASE)
        mask = {q for i, q in enumerate(contracts) if mask & (1 << i)}
    elif mask is not None and (isinstance(mask, str) or not isinstance(mask, Collection)
                               or not all(isinstance(q, str) for q in mask)):
        raise ValueError("expected a collection of contract IDs")

    pools, u_b0 = library.weighted_pools(prior)
    if .5 not in pools:
        raise ValueError("expected a tested half-second delay")
    best_wait = {d: max(u for _, u in pool.values()) for d, pool in pools.items() if d > 0.}
    j_050_full = best_wait[.5]
    w_wait_full = max(best_wait.values())

    # pools[0] contains delayed rows too. Match verified immediate rows by
    # policy ID, and prefer no lateral shift on ties as in _best_now.
    now = pools[0.]
    candidates = (now[r.policy_id] for r in library.evaluations
                  if r.delay_s == 0. and r.status == Feasibility.FEASIBLE
                  and r.contract_id != BASE and (mask is None or r.contract_id in mask)
                  and r.policy_id in now and now[r.policy_id][0] == r.contract_id)
    best = max(candidates, key=lambda row: (row[1], row[0] in _ZERO_SHIFT), default=None)
    contract_id, u_imm = best if best is not None else (None, None)
    vop_b0 = None if u_imm is None else u_imm - u_b0
    vop_d = None if u_imm is None else u_imm - j_050_full
    margin = 2 * eps_u
    status = "PASS"
    if not library.complete:
        reason = "SEARCH_UNRESOLVED"
    elif not guard_active:
        reason = "guard_inactive"
    elif u_imm is None:
        reason = "no_immediate_contract"
    elif not _strict_gain(u_imm, w_wait_full, eps_exec, margin):
        status, reason = "DEFER", "delayed_option_superior"
    elif not _strict_gain(u_imm, u_b0, thresholds.gamma_b, margin):
        reason = "insufficient_base_gain"
    elif not _strict_gain(u_imm, j_050_full, thresholds.gamma_d, margin):
        reason = "insufficient_delay_gain"
    else:
        status, reason = "ACTIVATE", "threshold_met"
    return ActionConsistentDecision(status == "ACTIVATE", status, contract_id, u_imm, u_b0,
                                    j_050_full, w_wait_full, vop_b0, vop_d, reason)


@dataclass(frozen=True, slots=True)
class _Values:
    vop_b0: float
    vop_d: float
    raw_shrinkage: float
    latest_feasible_delay: float | None


def _values(inputs: TriggerInputs, delay_s: float, weighted: bool) -> _Values:
    library = inputs.nested_library
    if not (delay_s > 0 and delay_s in library.pools) or isinstance(delay_s, bool):
        raise ValueError("expected a tested positive delay")
    if weighted:
        # Mix each whole policy's outcomes before maximizing. The winning
        # policy can change with the prior, while physical support stays fixed.
        pools, base = library.weighted_pools(inputs.threat_score)
    else:
        pools, base = library.pools, library.base_utility
    now = pools[0.]
    loss, a0, ad = boundary.delay_frontier(library.contracts, now, pools[delay_s])
    j0 = max(score for _, score in now.values())
    # Reconstruct the integer count before dividing to avoid cancellation
    # at inclusive thresholds such as 1 - 0.9 >= 0.1.
    n = len(library.contracts)
    shrinkage = round(float(a0[0] - ad[0]) * n) / n
    return _Values(j0 - base, loss, shrinkage, library.latest_feasible_delay)


def _decide(arm: str, x: TriggerInputs, g: TriggerThresholds, delay_s: float,
            v: _Values) -> TriggerDecision:
    latest = v.latest_feasible_delay
    reason = ""
    if arm == "G0":
        score = x.ttc_s
        activate = score <= g.gamma_ttc
    elif arm == "G1":
        score = x.threat_score
        activate = score >= g.gamma_threat
    elif arm == "G2":
        # Redundant losses can move this fraction without changing J. Losing
        # the best policy can leave it fixed if every contract has a backup.
        score = v.raw_shrinkage
        activate = score >= g.gamma_shrink
    elif arm == "G3":
        score = latest
        activate = latest is not None and latest <= g.gamma_deadline
        if latest is None:
            reason = "no_verified_intervention"
    elif arm == "G4":
        score = x.threat_score * v.raw_shrinkage
        activate = score >= g.gamma_g4
    elif arm == "G5":
        score = v.vop_d
        activate = score > g.gamma_d + _TIE_EPS
    else:  # G6
        score = v.vop_d
        if not x.guard_active:
            reason = "guard_inactive"
        elif v.vop_b0 <= g.gamma_b + _TIE_EPS:
            reason = "insufficient_base_gain"
        elif score <= g.gamma_d + _TIE_EPS:
            reason = "insufficient_delay_gain"
        elif score <= 2 * x.utility_error_eps + _TIE_EPS:
            reason = "utility_error_bound"
        elif x.j0_lo is not None and x.j0_lo <= x.jd_hi + g.delta + _TIE_EPS:
            reason = "confidence_bounds"
        activate = not reason

    # Missing candidates could create fictitious shrinkage or an early
    # deadline. Geometry and threat remain observable without a search.
    if arm not in ("G0", "G1") and not x.nested_library.complete:
        activate, reason = False, "SEARCH_UNRESOLVED"
    return TriggerDecision(arm, bool(activate), score, v.vop_b0, v.vop_d, delay_s,
                           v.raw_shrinkage, latest,
                           reason or ("threshold_met" if activate else "threshold_missed"))


def evaluate_trigger(arm: str, inputs: TriggerInputs,
                     thresholds: TriggerThresholds = TriggerThresholds(),
                     delay_s: float = .5) -> TriggerDecision:
    """Evaluate one signal at a prespecified comparison delay."""
    if arm not in ARMS:
        raise ValueError("expected a trigger arm G0 through G6")
    return _decide(arm, inputs, thresholds, delay_s, _values(inputs, delay_s, arm == "G6"))


def evaluate_all_trigger_arms(inputs: TriggerInputs,
                              thresholds: TriggerThresholds = TriggerThresholds(),
                              delay_s: float = .5) -> dict[str, TriggerDecision]:
    """Compare all seven signals with the same policy IDs and delay."""
    plain = _values(inputs, delay_s, False)
    decisions = {arm: _decide(arm, inputs, thresholds, delay_s, plain) for arm in ARMS[:-1]}
    decisions["G6"] = evaluate_trigger("G6", inputs, thresholds, delay_s)
    return decisions


def evaluate_trigger_sweep(inputs: TriggerInputs,
                           thresholds: TriggerThresholds = TriggerThresholds()
                           ) -> dict[float, dict[str, TriggerDecision]]:
    """Report every positive delay. A supplied jd_hi must bound all these J_d."""
    return {d: evaluate_all_trigger_arms(inputs, thresholds, d)
            for d in inputs.nested_library.pools if d > 0}
