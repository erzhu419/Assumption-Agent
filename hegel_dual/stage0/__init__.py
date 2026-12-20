"""Prospective Stage-0 gates. Importing this package performs no acquisition."""

import math
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

_Loss = Fraction | int | Decimal | float


def _exact_loss(value: _Loss) -> Fraction:
    """Preserve the full decimal loss in both planning and observation."""
    if type(value) is Fraction:
        return value
    if type(value) is int:
        return Fraction(value)
    if type(value) is Decimal:
        if not value.is_finite():
            raise ValueError("nonfinite loss")
        return Fraction(value)
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("nonfinite loss")
        return Fraction(Decimal(str(value)))
    raise TypeError("expected an integer, fraction, decimal or float loss")


@dataclass(frozen=True, slots=True)
class CostPlan:
    """The same prospective episode budget applies across all arms."""

    budget: int = 16
    fixed_cost: int = 1
    probe_cost: int = 2

    def __post_init__(self):
        if (any(type(i) is not int or i < 1 for i in (self.budget, self.fixed_cost, self.probe_cost))
                or self.budget < self.fixed_cost):
            raise ValueError("invalid schedule")

    @property
    def max_probes(self) -> int:
        return (self.budget - self.fixed_cost) // self.probe_cost
