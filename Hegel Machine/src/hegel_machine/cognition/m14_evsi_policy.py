"""Zero-fit optional repair decisions. Mandatory checks are part of the plan."""

from dataclasses import dataclass
from math import isfinite

from .m14_admission import Resources, ValidationPlan, feasibility
from .m14_contracts import AttemptStatus
from .m14_privacy_ledger import Tariff

DEFAULT_P = 0.5
SENSITIVITY = (0.25, 0.75)
# Registered in units of the primary tariff, before observing any query stream.
V_LOCAL = 10.0
G_11_formal = "G_11_formal"
G_11_demand_blind = "G_11_demand_blind"


def break_even_probability(cost, delta_plus, delta_minus):
    if delta_plus <= delta_minus:
        raise ValueError("Success must improve on failure")
    return (cost - delta_minus) / (delta_plus - delta_minus)


@dataclass(frozen=True)
class RepairAction:
    action_id: str
    remaining_demand: float
    plan: ValidationPlan
    success_work: Resources
    failure_work: Resources
    delta_minus: float = 0
    p: float = DEFAULT_P
    opportunity_cost: float = 0
    safe: bool = True

    def __post_init__(self):
        if (not self.action_id or self.action_id == "stop" or not 0 <= self.p <= 1
                or not isfinite(self.delta_minus) or not isfinite(self.opportunity_cost)
                or self.opportunity_cost < 0 or not self.success_work.fits(self.plan.caps)
                or not self.failure_work.fits(self.plan.caps)):
            raise ValueError("Invalid repair or contingent cost")

    def expected_cost(self, tariff: Tariff):
        return (self.p * tariff.cost(self.success_work)
                + (1 - self.p) * tariff.cost(self.failure_work) + self.opportunity_cost)

    def score(self, controller, tariff):
        if controller not in (G_11_formal, G_11_demand_blind):
            raise ValueError("Unregistered controller")
        gain = V_LOCAL if controller == G_11_demand_blind else self.remaining_demand
        return self.p * gain + (1 - self.p) * self.delta_minus - self.expected_cost(tariff)


def select_action(controller, actions, tariff: Tariff, available: Resources):
    """Rank actions using the public admission balance, excluding evaluator telemetry."""
    if type(available) is not Resources:
        raise TypeError("Expected a public resource balance")
    ranked, seen = [], set()
    for a in actions:
        if a.action_id in seen:
            raise ValueError("Duplicate action")
        seen.add(a.action_id)
        if not a.safe or feasibility(a.plan, available, a.remaining_demand) != AttemptStatus.ATTEMPTED:
            continue
        score = a.score(controller, tariff)
        if score > 0:
            ranked.append((-score, a.expected_cost(tariff), a.action_id))
    return min(ranked)[2] if ranked else "stop"


def enumerate_guards_deterministic(vocabulary, *, excluded_by_public_evidence=()):
    """Enumerate finite typed applications by atom count, then frozen identifiers."""
    from .m14_spec_revision import GuardChoice, guard_applications

    excluded = set(excluded_by_public_evidence)
    options = [(entry.predicate.count("&") + 1, entry.guard_id, args)
               for entry in vocabulary for args in guard_applications(entry)
               if (entry.guard_id, args) not in excluded]
    return tuple(GuardChoice(key, args) for _, key, args in sorted(options))
