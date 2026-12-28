"""Immutable wire-facing facts and separate host-only fixtures for G2a v3."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction as F

H = 8
K = 14
EXCEPTION_X = F(42)
LAMBDA_C = STALE_PENALTY = F(1, 4)
PROBE = ABSTAIN = F(2, 25)
PROBE_RECALL = F(32, 25)
INSPECT = VERIFY = F(1, 25)
PATCH = F(4, 25)
LIFT = F(11, 25)
REBIND = F(1, 50)
SUBMIT = F(1, 10)
ABSTAIN_CREDIT = F(1, 2)
SHIFT_BUDGET, RECALL_BUDGET = F(120, 100), F(260, 100)

Law = tuple[F, F]
Point = tuple[F, F]
NOMINAL: Law = (F(0), F(7))
Clauses = tuple[tuple[int, ...], ...]
Versions = tuple[tuple[int, int], ...]
Pins = tuple[Versions, ...]


class Split(str, Enum):
    TRAIN = "train"
    DEV = "dev"
    SEALED_CONFIRM = "sealed_confirm"


@dataclass(frozen=True)
class Probe:
    k: int
    query: F
    cost: F = PROBE


@dataclass(frozen=True)
class PublicEpisode:
    t: int
    regime: str
    query: F
    bias: F
    budget: F
    probes: tuple[Probe, ...]
    dv: Versions
    clauses: Clauses
    quarantine: tuple[int, ...] = ()
    required: tuple[Probe, ...] = ()
    relays: tuple[int, ...] = ()
    clamp: F | None = None

    @property
    def grounded(self) -> tuple[int, ...]:
        return tuple(d for d, _ in self.dv if d not in self.quarantine)

    @property
    def exception(self) -> bool:
        return self.regime == "A" and self.query == EXCEPTION_X


@dataclass(frozen=True)
class EpisodeSpec:
    public: PublicEpisode
    law: Law
    held_out: tuple[F, ...]
    verification: tuple[F, ...]
    exc_y: F | None = None
    # A monitor read returns a bundle of independent (channel, value) pairs.
    telemetry: tuple[tuple[int, tuple[tuple[int, F], ...]], ...] = ()

    def truth(self, x: F) -> F:
        if self.exc_y is not None and x == EXCEPTION_X:
            return self.exc_y
        a, b = self.law
        return a * x + b


@dataclass(frozen=True)
class World:
    split: Split
    block: int
    motif: str
    case: str
    episodes: tuple[EpisodeSpec, ...]


@dataclass(frozen=True)
class Deployment:
    law: Law = NOMINAL
    patch: Point | None = None
    binding: int = 0

    @property
    def active_mode(self) -> str:
        if self.patch is not None:
            return "local_patch"
        return "nominal" if self.law == NOMINAL else "schema_lift"

    def evaluate(self, x: F) -> F:
        if self.patch is not None and self.patch[0] == x:
            return self.patch[1]
        a, b = self.law
        return a * x + b


@dataclass(frozen=True)
class Reply:
    episode: PublicEpisode
    deployment: Deployment
    remaining: F
    receipts: tuple[str, ...] = ()
    op: str = ""
    value: object = None
    probe: Probe | None = None
    inspected: tuple[int, ...] = ()
    observed: tuple[Probe, ...] = ()


@dataclass(frozen=True)
class Score:
    task_b: F
    held_out: F
    cost: F
    stale: F
    evidence_backed_abstain: bool = False
