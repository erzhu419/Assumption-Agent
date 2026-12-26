"""Immutable G2a records. Only PublicEpisode and action replies cross the actor boundary."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction as F
from typing import Mapping, Union


H = 8
PROBE = F(2, 25)
INTERVENTION = F(1, 4)
INSPECT = VERIFY = F(1, 25)
REBIND = F(1, 50)
PATCH = F(4, 25)
LIFT = F(11, 25)
SUBMIT = F(1, 10)
ABSTAIN = F(2, 25)
LAMBDA_C = F(1, 4)
STALE_PENALTY = COLLATERAL_PENALTY = F(1, 4)
ABSTAIN_CREDIT = F(1, 2)


class Split(str, Enum):
    TRAIN = "train"
    DEV = "dev"
    SEALED_CONFIRM = "sealed_confirm"


# Terminals are "x", an integer or a rational. Internal nodes are binary.
Expr = Union[str, int, F, tuple[str, "Expr", "Expr"]]
Clauses = tuple[tuple[str, ...], ...]


def affine(a: F, b: F = F()) -> Expr:
    return ("+", ("*", a, "x"), b)


@dataclass(frozen=True)
class NodeInfo:
    node_id: str
    role: str
    scale: F | None
    offset: F | None


@dataclass(frozen=True)
class NodeSpec(NodeInfo):
    scale: F
    offset: F
    support_clauses: Clauses


@dataclass(frozen=True)
class Probe:
    probe_id: str
    node_id: str
    query: F
    cost: F = PROBE
    aggregate: bool = False


@dataclass(frozen=True)
class Obligation:
    node_id: str
    weight: F


@dataclass(frozen=True)
class PublicEpisode:
    t: int
    nodes: tuple[NodeInfo, ...]
    query: F
    obligations: tuple[Obligation, ...]
    probes: tuple[Probe, ...]
    budget: F
    clamp: F | None = None
    single_setting: bool = False


@dataclass(frozen=True)
class EpisodeSpec(PublicEpisode):
    held_out: tuple[F, ...] = ()
    verification: tuple[F, ...] = ()
    # Hidden changes to local mechanisms, expressed relative to the nominal DAG.
    overrides: tuple[tuple[str, F, F], ...] = ()
    # Independent load inputs vary even on repeated runs at the same setting.
    load_roots: tuple[str, ...] = ()
    exceptions: tuple[tuple[str, F, F], ...] = ()

    def public(self) -> PublicEpisode:
        return PublicEpisode(self.t, self.nodes, self.query, self.obligations,
                             self.probes, self.budget, self.clamp, self.single_setting)


@dataclass(frozen=True)
class PersistentWorldSpec:
    world_id: str
    cluster_id: str
    split: Split
    motif: str
    nodes: tuple[NodeSpec, ...]
    episodes: tuple[EpisodeSpec, ...]
    shift_at: int | None = None
    reversal_at: int | None = None
    solvable: bool = True

    @property
    def anti_transfer(self) -> bool:
        return self.reversal_at is not None


@dataclass(frozen=True)
class Dependency:
    support_clauses: Clauses
    dependents: tuple[str, ...]
    scale: F
    offset: F


@dataclass(frozen=True)
class Version:
    active_mode: str
    last_accepted_version: int
    last_accepted_mode: str
    last_accepted_summary: str
    active_clause_idx: int = 0
    lift_summary: str = ""

    @property
    def version(self):
        return self.last_accepted_version

    @property
    def mode(self):
        return self.active_mode

    @property
    def summary(self):
        if self.active_mode == "local_patch":
            return self.last_accepted_summary
        return self.lift_summary


@dataclass(frozen=True)
class Action:
    verb: str
    node_id: str = ""
    query: F | None = None
    probe_id: str = ""
    mode: str = ""
    program_spec: Expr | None = None
    scope: F | None = None  # The current input for local_patch, None for the full domain.
    deliveries: Mapping[str, F] | None = None
    clause_idx: int | None = None


@dataclass(frozen=True)
class EpisodeScore:
    task_a: F
    task_b: F
    delivery: F
    held_out: F
    cost: F
    stale_deployment: F
    or_preservation: F
    reuse: F
    evidence_backed_abstain: bool = False
    or_at_risk: bool = False


@dataclass(frozen=True)
class Reply:
    value: F | Dependency | Version | bool | None
    remaining: F
    submit_cost: F
    spendable: F
    receipts: tuple[str, ...]
    episode: PublicEpisode | None
