"""Matched driving costs, reuse economics and TABS proposal accounting."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import fsum, inf, isfinite

from hegel_machine.cognition.m13_contracts import AssetRetentionStatus
from hegel_machine.cognition.m13_credit import (
    AssetKey, Attribution, EconomicEntry, M13CreditLedger, Payoff, StructuralBits,
    compute_four_world_attribution,
)


@dataclass(frozen=True)
class CostPair:
    match_id: str
    slow: Payoff
    fast: Payoff
    elapsed: float
    budget: float

    @property
    def delta_kappa(self) -> float:
        return self.slow.C - self.fast.C

    @property
    def completed(self) -> bool:
        return self.elapsed <= self.budget


@dataclass(frozen=True)
class Proposal:
    shot_id: str
    cost: float
    rejection: str | None


class DrivingAmortizationTracker:
    def __init__(self, credit: M13CreditLedger | None = None):
        self.credit = credit if credit is not None else M13CreditLedger()
        self._pairs: dict[str, CostPair] = {}
        self._proposals: list[Proposal] = []

    def register_asset(self, key: AssetKey, bits: StructuralBits, *,
                       built_at: int, build_cost: float) -> None:
        """Attribute an existing build expenditure without billing it twice."""
        self.credit.register_asset(key, bits, built_at=built_at, build_cost=build_cost)

    def record_pair(self, key: AssetKey, slow: EconomicEntry, fast: EconomicEntry, *,
                    elapsed: float, budget: float) -> CostPair:
        """Compare equal-step runs. Only the deployed fast arm enters realized costs."""
        if (slow.match_id != fast.match_id or slow.step != fast.step
                or fast.match_id in self._pairs or slow.event_id == fast.event_id
                or any(e.event_id == fast.event_id for e in self.credit.events)
                or not all(isfinite(x) and x >= 0 for x in (elapsed, budget))):
            raise ValueError("Expected a fresh matched pair with a finite time budget")
        pair = CostPair(fast.match_id, Payoff(slow.utility, slow.c_probe + slow.c_llm),
                        Payoff(fast.utility, fast.c_probe + fast.c_llm), elapsed, budget)
        self.credit.record_gain(key, step=fast.step, delta_g=pair.fast.G - pair.slow.G)
        self.credit.record(fast)
        self._pairs[pair.match_id] = pair
        return pair

    @property
    def pairs(self) -> tuple[CostPair, ...]:
        return tuple(self._pairs.values())

    @property
    def delta_kappa(self) -> float:
        """Mean paired saving over all runs including missed deadlines."""
        if not self._pairs:
            raise ValueError("No matched pairs")
        return fsum(p.delta_kappa for p in self.pairs) / len(self._pairs)

    @property
    def completion_rate(self) -> float:
        if not self._pairs:
            raise ValueError("No matched pairs")
        return sum(p.completed for p in self.pairs) / len(self._pairs)

    @staticmethod
    def break_even(compile_cost: float, slow_cost: float, fast_cost: float) -> float:
        if not all(isfinite(x) and x >= 0 for x in (compile_cost, slow_cost, fast_cost)):
            raise ValueError("Expected finite nonnegative costs")
        return compile_cost / (slow_cost - fast_cost) if slow_cost > fast_cost else inf

    @staticmethod
    def attribution(x00: Payoff, x10: Payoff, x01: Payoff, x11: Payoff) -> dict[str, Attribution]:
        return compute_four_world_attribution(x00, x10, x01, x11)

    def retention(self, key: AssetKey, *, t: int, safe: bool, valid: bool,
                  forecast=(), maintenance: float = 0) -> AssetRetentionStatus:
        return self.credit.retention(key, t=t, safe=safe is True, valid=valid is True,
                                     forecast=forecast, maintenance=maintenance)

    def record_proposal(self, shot_id: str, cost: float, rejection: str | None = None) -> None:
        """Charge every attempted shot once, including rejected descendants."""
        if not shot_id or (rejection is not None and not rejection):
            raise ValueError("Expected a shot ID and an explicit reason for any rejection")
        self.credit.record(EconomicEntry(f"tabs:{shot_id}", shot_id, c_probe=cost))
        self._proposals.append(Proposal(shot_id, cost, rejection))

    @property
    def proposals(self) -> tuple[Proposal, ...]:
        return tuple(self._proposals)

    @property
    def proposal_cost(self) -> float:
        return fsum(p.cost for p in self._proposals)

    @property
    def rejections(self) -> Counter[str]:
        return Counter(p.rejection for p in self._proposals if p.rejection is not None)

    @property
    def yield_rate(self) -> float:
        if not self._proposals:
            return 0.0
        return sum(p.rejection is None for p in self._proposals) / len(self._proposals)
