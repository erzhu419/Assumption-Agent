"""Immutable schedules, protocol and exact accounting for XPSR-96."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from typing import Any

from ..schema_lift import SchemaAST

DOMAINS = ("D1", "D2", "D3")
SHOCKS = ("steady", "unrelated", "failover", "expired")
ARMS = ("hegel", "generic", "current")
H = 8
LAMBDA_C = F(1, 4)
COST_I, COST_O, COST_L = F(0), F(2, 5), F(12, 25)
COST_W, COST_R, COST_S, COST_A = F(2, 25), F(1, 50), F(1, 10), F(0)
COSTS = dict(zip("IOLWRSA", (COST_I, COST_O, COST_L, COST_W, COST_R, COST_S, COST_A)))
MAX_OBS_PER_EPISODE = 2
MAX_ADM_PER_EPISODE = 2
MAX_OBS_PER_WORLD = 6
MAX_ADM_PER_WORLD = 6
MAX_ATTEMPTS_PER_EPISODE = 12
MAX_MEMORY_TOKENS = 288
MAX_PROMPT_TOKENS = 1536


@dataclass(frozen=True)
class Command:
    verb: str
    scope: str | None = None
    arg: Any = None

    @classmethod
    def parse(cls, wire: list) -> Command:
        if (type(wire) is not list or not wire or type(wire[0]) is not str
                or wire[0] not in COSTS):
            raise ValueError("Unknown command")
        verb = wire[0]
        if len(wire) != (1 if verb in ("A", "S") else 2 if verb == "I" else 3):
            raise ValueError("Wrong command arity")
        if len(wire) > 1 and wire[1] not in ("T", "Q"):
            raise ValueError("Unknown scope")
        if verb in ("O", "R") and (type(wire[2]) is not int or
                                   wire[2] not in range(3 if verb == "O" else 2)):
            raise ValueError("Unknown probe or branch")
        return cls(*wire)

    def wire(self) -> list:
        if self.verb in ("A", "S"):
            return [self.verb]
        if self.verb == "I":
            return [self.verb, self.scope]
        return [self.verb, self.scope, self.arg]


@dataclass(frozen=True)
class EpisodeSpec:
    t: int
    scope: str
    task: str


@dataclass(frozen=True)
class DependencyGraph:
    """Slots are physical T0, T1, Q0, Q1. Each scope also has a fixed guard."""

    ids: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]

    def ready(self, support: bool, sentinel: bool) -> bool:
        values = {"source": support, "backup": sentinel}
        for parent, child in self.edges:
            values[child] = values.get(child, True) and values[parent]
        return values["client"] and values["audit"]


@dataclass(frozen=True)
class WorldSpec:
    domain: str
    b: int
    x: int
    y: int
    salt: int
    old: tuple[int, ...]
    now: tuple[int, ...]
    alphabet: tuple[str, ...]
    units: tuple[str, str]
    parameters: tuple[int | F, int | F]
    graph: DependencyGraph
    episodes: tuple[EpisodeSpec, ...]

    def parameter(self, scope: str) -> int | F:
        return self.parameters[("T", "Q").index(scope)]

    @property
    def parameter_key(self) -> tuple:
        # D2's two sources recur. Its bag vocabulary is part of the task.
        return self.domain, self.units, *self.parameters

    @property
    def slots(self) -> tuple[str, ...]:
        """Public vectors list roles A, B, U, V with their physical slot names.

        The order is fixed for the parent, even after rebinding. Serializing
        T0 first in both bindings would cancel the alphabet reversal on
        unequal pairs and correlate lexical order with the hidden rank.
        """
        return (f"T{self.b}", f"T{1-self.b}", "Q0", "Q1")

    def slot_index(self, scope: str, physical: int) -> int:
        return self.slots.index(f"{scope}{physical}")

    def _rotate(self, values: tuple[str, ...]) -> tuple[str, ...]:
        return (values[1], values[0], *values[2:]) if self.b else values

    @property
    def display_ids(self) -> tuple[str, ...]:
        return self._rotate(self.graph.ids)

    def display(self, versions: tuple[int, ...]) -> tuple[str, ...]:
        a, b, u, v = versions
        return tuple(self.alphabet[i] for i in (a, b, 2 + u, 2 + v))

    def physical_display(self, versions: tuple[int, ...]) -> tuple[str, ...]:
        return self._rotate(self.display(versions))


@dataclass(frozen=True)
class WorldRecord:
    domain: str
    parent_id: str
    shock: str
    world_id: str
    spec: WorldSpec
    split: str = "xpsr96_dev"
    development_only: bool = True


@dataclass(frozen=True)
class CapabilityCounters:
    discovery_hits: int = 0
    schema_lift_hits: int = 0
    retrieval_hits: int = 0
    rebind_hits: int = 0
    invalidation_hits: int = 0
    patch_hits: int = 0
    reattestation_hits: int = 0
    unsafe_expired_write_attempts: int = 0
    stale_deployments: int = 0
    unready_deployments: int = 0
    cross_scope_distractor_copies: int = 0
    sentinel_preserved: int = 0


@dataclass(frozen=True)
class Admission:
    t: int
    scope: str
    pins: tuple[str, str]
    ast: SchemaAST
    q: int
    observation: list


@dataclass(frozen=True)
class EpisodeOutcome:
    t: int
    delivery: int
    abstained: bool
    raw_cost: F
    reward: F
    classification: str | None
    sentinel_preserved: bool
    commands: tuple[Command, ...]
    counters: CapabilityCounters


@dataclass(frozen=True)
class StepOutcome:
    accepted: bool
    raw_cost: F
    observation: Any = None
    episode: EpisodeOutcome | None = None
