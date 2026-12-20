"""Prospective Stage-0 gates. Importing this package performs no acquisition."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CostPlan:
    """The same prospective episode budget applies across all arms."""

    budget: int = 16
    fixed_cost: int = 1
    probe_cost: int = 2

    def __post_init__(self):
        if (any(type(i) is not int or i < 0 for i in (self.budget, self.fixed_cost, self.probe_cost))
                or not self.probe_cost):
            raise ValueError("invalid schedule")

    @property
    def max_probes(self) -> int:
        return max(0, self.budget - self.fixed_cost) // self.probe_cost
