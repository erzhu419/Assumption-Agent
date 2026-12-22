"""Matched trigger ablations on one frozen, pre-decision policy library.

The arms only request activation. Controller authority, support and the nuisance
budget belong to the common executor. Calibrate the thresholds on the same
discovery panel before freezing them. The defaults are offline examples.
"""
from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from math import inf, isfinite
from numbers import Real

from . import boundary
from .lattice import BASE, GRID_V2, Feasibility, NestedPolicyLibrary


ARMS = ("G0", "G1", "G2", "G3", "G4", "G5", "G6")
WAIT_MODES = ("full_wait", "masked_wait", "policy_wait")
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
    j_050_full: float | None
    w_wait_full: float | None
    vop_b0: float | None
    vop_d: float | None
    reason: str
    wait_mode: str = "full_wait"
    best_wait_policy_id: str | None = None
    best_wait_contract_id: str | None = None
    best_wait_delay_s: float | None = None
    best_wait_utility: float | None = None
    best_wait_allowed_by_leaf: bool | None = None
    best_immediate_masked_id: str | None = None
    best_immediate_masked_utility: float | None = None
    full_wait_utility: float | None = None
    masked_wait_utility: float | None = None
    executable_wait_utility: float | None = None
    phantom_wait_gap: float | None = None
    j_imm_full: float | None = None


_ZERO_SHIFT = frozenset(q.contract_id for q in GRID_V2 if q.lateral == 0.)


def _allowed_contracts(library, mask):
    if mask is None:
        return set(library.contracts)
    if isinstance(mask, int):
        if isinstance(mask, bool) or not 0 <= mask < (1 << (len(GRID_V2) - 1)):
            raise ValueError("expected a nonnegative mask of at most 28 bits")
        contracts = (q for q in library.contracts if q != BASE)
        return {q for i, q in enumerate(contracts) if mask & (1 << i)}
    if (isinstance(mask, str) or not isinstance(mask, Collection)
            or not all(isinstance(q, str) for q in mask)):
        raise ValueError("expected a collection of contract IDs")
    return set(mask)


def evaluate_action_consistent_trigger(
    library: NestedPolicyLibrary, prior: float, *,
    mask: int | Collection[str] | None = None,
    thresholds: TriggerThresholds = TriggerThresholds(),
    guard_active: bool = True, eps_exec: float = 1e-9, eps_u: float = 0.,
    wait_mode: str = "full_wait", policy_wait_masks: Mapping[float, int] | None = None,
) -> ActionConsistentDecision:
    """Compare the selected immediate action to the specified waiting policy.

    Bit i admits the i-th non-base contract in library order. A collection
    admits its named contracts. Both gain tests use the executable options,
    while full-bank diagnostics remain independent of the leaf.
    """
    _check("prior", prior)
    _check("eps_exec", eps_exec)
    _check("eps_u", eps_u)
    if type(guard_active) is not bool:
        raise ValueError("guard_active must be a Boolean")
    if wait_mode not in WAIT_MODES:
        raise ValueError("invalid wait_mode")
    allowed = _allowed_contracts(library, mask)
    fallback = {BASE, "mitigation"}
    by_delay = {}
    if wait_mode == "policy_wait" and policy_wait_masks is not None:
        if not isinstance(policy_wait_masks, Mapping):
            raise ValueError("expected a mapping of delays to policy masks")
        for delay, bits in policy_wait_masks.items():
            if (type(delay) not in (int, float) or not isfinite(delay) or delay <= 0.
                    or type(bits) is not int):
                raise ValueError("invalid policy delay or mask")
            by_delay[delay] = _allowed_contracts(library, bits)

    pools, u_b0 = library.weighted_pools(prior)
    if wait_mode == "full_wait" and .5 not in pools:
        raise ValueError("expected a tested half-second delay")
    # Each suffix contains later policies too. Apply the mask at the actual
    # execution delay (the last suffix containing this policy) exactly once.
    waiting = {key: (d, q, u) for d in sorted(pools) if d > 0.
               for key, (q, u) in pools[d].items()}
    best_wait_id = max(waiting, key=lambda key: waiting[key][2], default=None)
    delay, wait_id, w_wait_full = waiting.get(best_wait_id, (None, None, None))
    j_050_full = max((u for _, u in pools.get(.5, {}).values()), default=None)
    masked = {key: u for key, (_, q, u) in waiting.items() if q in fallback or q in allowed}
    if wait_mode == "full_wait" or not library.complete:
        executable = {key: u for key, (_, _, u) in waiting.items()}
    elif wait_mode == "policy_wait":
        executable = {key: u for key, (d, q, u) in waiting.items()
                      if q in fallback or q in by_delay.get(d, allowed)}
    else:
        executable = masked
    w_exec = max(executable.values(), default=None)
    j_050_exec = max((executable[k] for k in pools.get(.5, {}) if k in executable), default=None)
    gap = (w_wait_full - w_exec
           if all(u is not None and isfinite(u) for u in (w_wait_full, w_exec)) else None)

    # pools[0] contains delayed rows too. Match verified immediate rows by
    # policy ID, and prefer no lateral shift on ties as in _best_now.
    now = pools[0.]
    immediate = [now[r.policy_id] for r in library.evaluations
                 if r.delay_s == 0. and r.status == Feasibility.FEASIBLE
                 and r.contract_id not in fallback
                 and r.policy_id in now and now[r.policy_id][0] == r.contract_id]
    candidates = ((q, u) for q, u in immediate if q in allowed)
    best = max(candidates, key=lambda row: (row[1], row[0] in _ZERO_SHIFT), default=None)
    contract_id, u_imm = best if best is not None else (None, None)
    vop_b0 = None if u_imm is None else u_imm - u_b0
    vop_d = None if u_imm is None or j_050_exec is None else u_imm - j_050_exec
    margin = 2 * eps_u
    status = "PASS"
    if not library.complete or w_exec is None or j_050_exec is None:
        reason = "SEARCH_UNRESOLVED"
    elif not guard_active:
        reason = "guard_inactive"
    elif u_imm is None:
        reason = "no_immediate_contract"
    elif u_imm - w_exec <= eps_exec + margin + _TIE_EPS:
        status, reason = "DEFER", "delayed_option_superior"
    else:
        # Defer a tie even when binary subtraction rounds the gain up.
        for gain, threshold, reason in (
            (vop_b0, thresholds.gamma_b, "insufficient_base_gain"),
            (vop_d, thresholds.gamma_d, "insufficient_delay_gain"),
        ):
            excess = gain - threshold - margin
            if excess <= _TIE_EPS:
                if excess >= -_TIE_EPS:
                    status = "DEFER"
                break
        else:
            status, reason = "ACTIVATE", "threshold_met"
    return ActionConsistentDecision(
        status == "ACTIVATE", status, contract_id, u_imm, u_b0,
        j_050_full, w_wait_full, vop_b0, vop_d, reason,
        wait_mode=wait_mode, best_wait_policy_id=best_wait_id, best_wait_contract_id=wait_id,
        best_wait_delay_s=delay, best_wait_utility=w_wait_full,
        best_wait_allowed_by_leaf=None if best_wait_id is None else best_wait_id in masked,
        best_immediate_masked_id=contract_id, best_immediate_masked_utility=u_imm,
        full_wait_utility=w_wait_full, masked_wait_utility=max(masked.values(), default=None),
        executable_wait_utility=w_exec, phantom_wait_gap=gap,
        j_imm_full=max((u for _, u in immediate), default=None))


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
