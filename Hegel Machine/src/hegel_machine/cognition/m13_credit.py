"""Structural description lengths, irreversible economics and asset retention."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal
from math import fsum, isfinite
from typing import Sequence

from .m13_contracts import AssetRetentionStatus as Status


def _costs(*values):
    if any(not isfinite(v) or v < 0 for v in values):
        raise ValueError("Expected finite nonnegative costs or lengths")


@dataclass(frozen=True)
class StructuralBits:
    hypothesis: float
    observation: float
    decoder_given_both: float

    def __post_init__(self):
        _costs(self.hypothesis, self.observation, self.decoder_given_both)

    @property
    def total(self) -> float:
        return self.hypothesis + self.observation + self.decoder_given_both


@dataclass(frozen=True)
class EconomicEntry:
    """One realized event. Token pricing is an alternative to per-call pricing."""

    event_id: str
    match_id: str
    utility: float = 0
    c_probe: float = 0
    c_llm: float = 0
    c_tok: float = 0
    llm_calls: int = 0
    exploratory: bool = False
    step: int = 1

    def __post_init__(self):
        _costs(self.c_probe, self.c_llm, self.c_tok)
        if (not self.event_id or not self.match_id or not isfinite(self.utility)
                or type(self.step) is not int or self.step < 1
                or type(self.llm_calls) is not int or self.llm_calls < 0
                or (self.llm_calls == 0 and (self.c_llm or self.c_tok))):
            raise ValueError("Invalid economic event or unaccounted call")


@dataclass(frozen=True)
class Payoff:
    U: float
    C: float

    def __post_init__(self):
        _costs(self.C)
        if not isfinite(self.U):
            raise ValueError("Nonfinite utility")

    @property
    def G(self) -> float:
        return self.U - self.C


@dataclass(frozen=True)
class Attribution:
    phi_H: float
    phi_V: float
    interaction: float


def compute_four_world_attribution(
    x00: Payoff, x10: Payoff, x01: Payoff, x11: Payoff,
) -> dict[str, Attribution]:
    """Matched utility, expenditure and net payoff contrasts, in that order."""
    out = {}
    for metric in ("U", "C", "G"):
        a, b, c, d = (getattr(world, metric) for world in (x00, x10, x01, x11))
        out[metric] = Attribution(((b - a) + (d - c)) / 2,
                                  ((c - a) + (d - b)) / 2, d - b - c + a)
    return out


@dataclass(frozen=True)
class AssetKey:
    asset_id: str
    version: int
    scope: str
    calibration_version: int


@dataclass
class _Asset:
    built_at: int
    build_cost: float
    gains: dict[int, float] = field(default_factory=dict)
    status: Status = Status.PROVISIONAL


class M13CreditLedger:
    """Asset attribution never rebills costs already recorded in the journal."""

    def __init__(self, *, gamma: float = 1):
        if not 0 <= gamma <= 1:
            raise ValueError("Discount outside [0, 1]")
        self.gamma = gamma
        self._events: dict[str, EconomicEntry] = {}
        self._assets: dict[AssetKey, _Asset] = {}
        self.structure: dict[AssetKey, StructuralBits] = {}

    @property
    def structural_mdl_bits(self) -> float:
        return fsum(entry.total for entry in self.structure.values())

    @property
    def events(self) -> tuple[EconomicEntry, ...]:
        return tuple(self._events.values())

    def record(self, entry: EconomicEntry):
        if not isinstance(entry, EconomicEntry) or entry.event_id in self._events:
            raise ValueError("Expected a new economic event")
        self._events[entry.event_id] = entry

    @property
    def explore_spent(self) -> float:
        return float(sum(Decimal(str(x)) for e in self.events if e.exploratory
                         for x in (e.c_probe, e.c_llm)))

    def payoff(self, *, token_tariff=False, discounted=False) -> Payoff:
        """Use raw costs for accounting, optionally discount outcomes by event time."""
        gamma = self.gamma if discounted else 1.0
        return Payoff(
            fsum(gamma ** (e.step - 1) * e.utility for e in self.events),
            fsum(gamma ** (e.step - 1) * (e.c_probe + (e.c_tok if token_tariff else e.c_llm))
                 for e in self.events),
        )

    def incremental_call_savings(self, counterfactual: M13CreditLedger, *, match_id: str) -> int:
        """Require observations of both worlds. Extra calls are negative savings."""
        def count(ledger):
            matched = [e for e in ledger.events if e.match_id == match_id]
            if not matched:
                raise ValueError("Missing matched counterfactual or factual events")
            return sum(e.llm_calls for e in matched)

        return count(counterfactual) - count(self)

    def register_asset(self, key: AssetKey, bits: StructuralBits, *, built_at: int, build_cost: float):
        _costs(build_cost)
        if key in self._assets or type(built_at) is not int or built_at < 0:
            raise ValueError("Duplicate asset or invalid build time")
        self.structure[key] = bits
        self._assets[key] = _Asset(built_at, build_cost)

    def record_gain(self, key: AssetKey, *, step: int, delta_g: float):
        asset = self._assets[key]
        if (not isfinite(delta_g) or type(step) is not int or step < asset.built_at
                or step in asset.gains):
            raise ValueError("Invalid or duplicate matched incremental gain")
        asset.gains[step] = delta_g

    def lifecycle_value(self, key: AssetKey, t: int) -> float:
        asset = self._assets[key]
        if t < asset.built_at:
            raise ValueError("Asset not built yet")
        return -asset.build_cost + fsum(
            self.gamma ** (step - asset.built_at) * gain
            for step, gain in asset.gains.items() if step <= t
        )

    def future_value(self, forecast: Sequence[tuple[float, float]], *, maintenance: float) -> float:
        """Forecast entries are (probability of reuse, conditional incremental net)."""
        _costs(maintenance)
        if any(not 0 <= p <= 1 or not isfinite(g) for p, g in forecast):
            raise ValueError("Invalid forecast")
        return fsum(self.gamma**k * p * g for k, (p, g) in enumerate(forecast, 1)) - maintenance

    def retention(self, key: AssetKey, *, t: int, forecast=(), maintenance: float = 0,
                  safe: bool = True, valid: bool = True, retire: bool = False) -> Status:
        """Quarantines require a new asset version. Retirement is explicit."""
        asset = self._assets[key]
        if not safe or not valid:
            asset.status = Status.QUARANTINED
        elif asset.status not in (Status.QUARANTINED, Status.RETIRED):
            future = self.future_value(forecast, maintenance=maintenance)
            if future <= 0:
                asset.status = Status.RETIRED if retire else Status.DORMANT
            elif self.lifecycle_value(key, t) >= 0 or asset.status == Status.ACTIVE:
                asset.status = Status.ACTIVE
            else:
                asset.status = Status.PROVISIONAL
        return asset.status

    def structural_snapshot(self):
        """Only asset bindings and lengths participate in proposal rollback."""
        return self.structure.copy(), deepcopy(self._assets)

    def restore_structure(self, snapshot):
        self.structure, self._assets = snapshot
