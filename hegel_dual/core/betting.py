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
    history: tuple[tuple[Fraction, Fraction], ...] = ()

    def __post_init__(self) -> None:
        alpha_spend(self.j, self.m_j)
        object.__setattr__(self, "archive_only", self.archive_size is not None)
        for name in ("p", "stake", "total", "wealth"):
            object.__setattr__(self, name, exact(getattr(self, name)))
        if not 0 < self.p <= 1 or not 0 <= self.stake <= 1 / self.p:
            raise ValueError("null mean or stake outside bounds")
        if (type(self.n) is not int or self.n != len(self.history)
                or (self.first_crossing_step is not None and type(self.first_crossing_step) is not int)):
            raise ValueError("inconsistent observation count or crossing")
        if self.archive_size is not None and (
            type(self.archive_size) is not int or self.archive_size < 1 or self.n > self.archive_size
        ):
            raise ValueError("bad archive size")
        history = tuple((exact(stake), exact(z)) for stake, z in self.history)
        object.__setattr__(self, "history", history)
        total, wealth, crossing = Fraction(), Fraction(1), None
        for i, (stake, z) in enumerate(history):
            if not 0 <= stake <= 1 / self.p or not 0 <= z <= 1:
                raise ValueError("invalid observation history")
            wealth *= self._factor(stake, z, self._bound(i, total))
            total += z
            if crossing is None and wealth >= self.threshold:
                crossing = i + 1
        if (total, wealth, crossing) != (self.total, self.wealth, self.first_crossing_step):
            raise ValueError("betting state disagrees with observation history")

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
        return self._bound(self.n, self.total)

    def _bound(self, n, total):
        size = self.archive_size
        if size is None:
            return self.p
        if n == size:
            raise ValueError("archive exhausted")
        return min(Fraction(1), (size * self.p - total) / (size - n))

    def _factor(self, stake, z, bound):
        # Predictably cap the stake if the remaining mean bound has increased.
        if bound > self.p:
            stake = min(stake, 1 / bound)
        return 1 + stake * (z - bound)

    def with_stake(self, stake: Fraction) -> "BettingProcess":
        return replace(self, stake=stake)

    def observe(self, z: Fraction | None) -> "BettingProcess":
        if z is None:
            return self
        z = exact(z)
        if not 0 <= z <= 1:
            raise ValueError("block outside [0, 1]")
        wealth = self.wealth * self._factor(self.stake, z, self.next_bound)
        crossing = self.first_crossing_step
        if crossing is None and wealth >= self.threshold:
            crossing = self.n + 1
        return replace(self, n=self.n + 1, total=self.total + z, wealth=wealth,
                       first_crossing_step=crossing, history=(*self.history, (self.stake, z)))

    def positive_support(self) -> EvidenceStatus:
        raise ValueError("S_PLUS_STAT is disabled")


@dataclass(frozen=True)
class RegisteredTest:
    """Immutable position of a test in the prospective block ledger."""

    process: BettingProcess
    blocks: tuple[str, ...]


class TestAllocationRegistry:
    """One prospective allocation ledger shared by all forks of an experiment."""

    __test__ = False

    def __init__(self):
        self._tests: dict[int, BettingProcess] = {}
        self._owners: dict[str, BettingProcess] = {}

    def allocate(self, process: BettingProcess) -> BettingProcess:
        if process.n or process.j in self._tests:
            raise ValueError("test must be fresh and its index unused")
        self._tests[process.j] = process
        return process

    def current(self, j: int) -> BettingProcess:
        if type(j) is not int or j not in self._tests:
            raise ValueError("unallocated test")
        return self._tests[j]

    def snapshot(self, process: BettingProcess, previous: RegisteredTest | None) -> RegisteredTest | None:
        """Require this ledger to have issued both the previous and the current head."""
        if self._tests.get(process.j) is not process:
            return None
        if previous and (not previous.blocks or self._owners.get(previous.blocks[-1]) is not previous.process):
            return None
        blocks = tuple(block for block, owner in self._owners.items() if owner.j == process.j)
        return RegisteredTest(process, blocks)

    def observe(self, j: int, block_id: str, z: Fraction | None) -> BettingProcess:
        test = self.current(j)
        if not isinstance(block_id, str) or not block_id or block_id in self._owners:
            raise ValueError("a fresh block is required")
        updated = test.observe(z)
        if z is not None:
            self._owners[block_id] = updated
            self._tests[j] = updated
        return updated

    def fork(self) -> "TestAllocationRegistry":
        # Forks cannot rewind wealth, recycle an index or reuse a consumed block.
        other = TestAllocationRegistry()
        other._tests, other._owners = self._tests, self._owners
        return other
