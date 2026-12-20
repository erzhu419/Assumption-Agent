"""Exact predictable stakes for fresh blocks and optional finite archives."""

from dataclasses import dataclass, field, replace
from fractions import Fraction

from .schema import EvidenceStatus, exact


def alpha_spend(j: int, m_j: int = 1) -> Fraction:
    if type(j) is not int or type(m_j) is not int or min(j, m_j) < 1:
        raise ValueError("positive test and family indices required")
    return Fraction(1, 20 * j * (j + 1) * m_j)


@dataclass(frozen=True)
class BettingProcess:
    """The stake for the next block is fixed before observe receives that block."""

    p: Fraction
    stake: Fraction
    j: int = 1
    m_j: int = 1
    archive_size: int | None = None
    archive_only: bool = field(init=False)
    n: int = 0
    total: Fraction = Fraction(0)
    wealth: Fraction = Fraction(1)
    first_crossing_step: int | None = None

    def __post_init__(self) -> None:
        alpha_spend(self.j, self.m_j)
        object.__setattr__(self, "archive_only", self.archive_size is not None)
        for name in ("p", "stake", "total", "wealth"):
            object.__setattr__(self, name, exact(getattr(self, name)))
        if not 0 < self.p <= 1 or not 0 <= self.stake <= 1 / self.p:
            raise ValueError("null mean or stake outside bounds")
        if self.archive_size is not None and (
            type(self.archive_size) is not int or self.archive_size < 1 or self.n > self.archive_size
        ):
            raise ValueError("bad archive size")

    @property
    def threshold(self) -> Fraction:
        return 1 / alpha_spend(self.j, self.m_j)

    @property
    def alarm_triggered(self) -> bool:
        return self.first_crossing_step is not None

    @property
    def status(self) -> EvidenceStatus:
        return EvidenceStatus.S_MINUS_STAT if self.alarm_triggered else EvidenceStatus.UNKNOWN

    @property
    def next_bound(self) -> Fraction:
        size = self.archive_size
        if size is None:
            return self.p
        if self.n == size:
            raise ValueError("archive exhausted")
        return min(Fraction(1), (size * self.p - self.total) / (size - self.n))

    def with_stake(self, stake: Fraction) -> "BettingProcess":
        return replace(self, stake=stake)

    def observe(self, z: Fraction | None) -> "BettingProcess":
        if z is None:  # no fresh block, including a failed acquisition
            return self
        bound = self.next_bound
        # Predictably cap the stake if the remaining mean bound has increased.
        stake = min(self.stake, 1 / bound) if bound > self.p else self.stake
        z = exact(z)
        if not 0 <= z <= 1:
            raise ValueError("block outside [0, 1]")
        wealth = self.wealth * (1 + stake * (z - bound))
        crossing = self.first_crossing_step
        if crossing is None and wealth >= self.threshold:
            crossing = self.n + 1
        return replace(self, n=self.n + 1, total=self.total + z, wealth=wealth,
                       first_crossing_step=crossing)

    def positive_support(self) -> EvidenceStatus:
        raise ValueError("S_PLUS_STAT is disabled")
