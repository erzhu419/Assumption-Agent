"""Offline terminal proposals. Only a forward-reconstructed fork reaches takeover."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Sequence

from ..adapters.scene import Scene
from ..amortization import DrivingAmortizationTracker
from .rollout import Command, Policy, Rollout, rollout
from .world import Snapshot


@dataclass(frozen=True)
class TerminalShot:
    initial_speed: float
    distance: float
    final_speed: float
    max_acceleration: float

    @property
    def feasible(self) -> bool:
        """Constant acceleration preimage from v_f² = v_0² + 2ad, no reversal."""
        v, d, w, limit = self.initial_speed, self.distance, self.final_speed, self.max_acceleration
        if not all(isfinite(x) and x >= 0 for x in (v, d, w, limit)):
            return False
        return (d == 0 or v + w > 0) and abs(w*w - v*v) <= 2 * limit * d


def reconstruct(initial: Snapshot, commands: Sequence[Command], *,
                proposed: Snapshot | None = None) -> Snapshot:
    """Replay from the upstream reset, never seeding memory from the reverse shot."""
    replay = iter(commands)
    path = rollout(initial, len(commands) * initial.dt, lambda _: next(replay), track="Factual")
    if path.contacts or not path.live:
        raise ValueError("Terminal event before takeover")
    state = path.final
    if proposed is not None and proposed != state:
        raise ValueError("Reverse shot disagrees with forward causal reconstruction")
    return state


def takeover(fork: Snapshot, duration: float, reference: Command | Policy,
             candidate: Command | Policy) -> tuple[Rollout, Rollout]:
    """Detach the terminal constraint. Both trajectories evolve from the same fork."""
    return (rollout(fork, duration, reference, track="Reference"),
            rollout(fork, duration, candidate, track="Candidate"))


def public_prefix(records: Sequence[Mapping], cutoff: int) -> tuple[Scene, ...]:
    """Project by allowlist so new offline metadata is private by default."""
    if not 0 <= cutoff < len(records):
        raise ValueError("Missing decision tick")
    return tuple(Scene.from_raw(frame) for frame in records[:cutoff+1])


@dataclass(frozen=True)
class Proposal:
    shot_id: str
    event_id: str
    parent_drive_id: str
    split_group: str
    donor_id: str
    terminal: TerminalShot
    cost: float
    selection_inputs: frozenset[str]


class EvaluationDesign:
    """Freeze allowed sources before selection and charge every attempted shot."""

    def __init__(self, tracker: DrivingAmortizationTracker, *,
                 donors: Mapping[str, str], evaluation_group: str):
        self.tracker = tracker
        self._donors = dict(donors)
        self._group = evaluation_group
        self._events: set[str] = set()
        self._parents: set[str] = set()
        self._members: list[Proposal] = []

    @property
    def members(self) -> tuple[Proposal, ...]:
        return tuple(self._members)

    def submit(self, shot: Proposal) -> bool:
        rejection = None
        if not shot.terminal.feasible:
            rejection = "INFEASIBLE_PREIMAGE"
        elif (not shot.event_id or not shot.parent_drive_id or shot.split_group != self._group
              or self._donors.get(shot.donor_id) != self._group):
            rejection = "SPLIT_VIOLATION"
        elif shot.event_id in self._events or shot.parent_drive_id in self._parents:
            rejection = "DUPLICATE_DESCENDANT"
        elif not shot.selection_inputs <= {"prefix", "geometry", "reference", "terminal"}:
            rejection = "DEPENDENT_SELECTION"
        self.tracker.record_proposal(shot.shot_id, shot.cost, rejection)
        if rejection:
            return False
        self._events.add(shot.event_id)
        self._parents.add(shot.parent_drive_id)
        self._members.append(shot)
        return True
