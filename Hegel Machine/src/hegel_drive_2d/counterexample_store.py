"""Immutable driving evidence with versioned explanations and retractable scope."""
from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Callable

from hegel_machine.cognition.m13_contracts import (
    EvidenceVerdict, IndependentTrialLedger, MeasurementReceipt,
)

from .theory_graph import DrivingTheoryGraph, _qualified


@dataclass(frozen=True)
class Witness:
    receipt: MeasurementReceipt
    event_id: str
    split_group: str
    parent_drive_id: str
    state_origin: str
    failed_bridge: str
    proposed_action: str
    observed_outcome: str
    assumption_id: str | None
    predicate_versions: tuple[str, ...]
    affected_certificate_ids: tuple[str, ...]
    verdict: EvidenceVerdict


class ScopeStatus(str, Enum):
    ACTIVE = "ACTIVE"
    SUSPENDED = "SUSPENDED"
    RETRACTED = "RETRACTED"


@dataclass(frozen=True)
class Scope:
    condition: str
    status: ScopeStatus
    decision_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Explanation:
    witness_id: str
    revision: int
    cause: str
    scope: Scope


class CounterexampleStore:
    def __init__(self, graph: DrivingTheoryGraph | None = None):
        self.graph = graph if graph is not None else DrivingTheoryGraph()
        self.trials: IndependentTrialLedger = self.graph.hybrid.trials
        self._witnesses: dict[str, Witness] = {}
        self._history: dict[str, list[Explanation]] = {}

    @property
    def witnesses(self) -> tuple[Witness, ...]:
        return tuple(self._witnesses.values())

    def record(self, receipt: MeasurementReceipt, *, event_id: str, split_group: str,
               parent_drive_id: str, state_origin: str, failed_bridge: str,
               proposed_action: str, observed_outcome: str,
               affected_certificate_ids: tuple[str, ...] = (), assumption_id: str | None = None,
               predicate_versions: tuple[str, ...] = (),
               verdict: EvidenceVerdict = EvidenceVerdict.VERIFIED) -> Witness:
        """Retain valid adverse worlds irrespective of the fate of a proposed repair."""
        key = receipt.receipt_id
        if key in self._witnesses or not all((event_id, split_group, parent_drive_id, state_origin,
                                             failed_bridge, proposed_action, observed_outcome)):
            raise ValueError("Duplicate witness or incomplete lineage")
        if not isinstance(verdict, EvidenceVerdict) or not all(
            _qualified(v) for v in (*predicate_versions, *affected_certificate_ids)
        ) or (assumption_id is not None and not _qualified(assumption_id)):
            raise ValueError("Expected an evidence verdict and version-qualified references")
        # A measurement acquired via hybrid.measure already has a receipt.
        prior = next((r for r in self.trials.receipts if r.receipt_id == key), None)
        if prior is None:
            self.trials.append(receipt)
        elif prior != receipt:
            raise ValueError("Receipt identity reused with different evidence")
        affected = set(affected_certificate_ids)
        if assumption_id is not None:
            impacted = self.graph.blanket.compute_impacted_set({assumption_id})
            affected.update(impacted.intersection(self.graph.assumptions))
        witness = Witness(receipt, event_id, split_group, parent_drive_id, state_origin,
                          failed_bridge, proposed_action, observed_outcome, assumption_id,
                          tuple(predicate_versions), tuple(sorted(affected)), verdict)
        self._witnesses[key] = witness
        self._history[key] = []
        if verdict == EvidenceVerdict.VERIFIED:
            covered = self.graph.quarantine(assumption_id) if assumption_id is not None else set()
            for decision in sorted(affected - covered):
                self.graph.quarantine(decision)
        return witness

    def history(self, witness_id: str) -> tuple[Explanation, ...]:
        return tuple(self._history[witness_id])

    def repair(self, witness_id: str, cause: str, scope: str,
               propose: Callable[[DrivingTheoryGraph], None],
               validate: Callable[[DrivingTheoryGraph], bool]) -> Explanation:
        """Keep the diagnosis suspended on rejection or an interrupted transaction."""
        if not cause or not scope:
            raise ValueError("A repair requires both a cause and a scope")
        history = self._history[witness_id]
        revision = Explanation(witness_id, len(history) + 1, cause, Scope(scope, ScopeStatus.SUSPENDED))
        history.append(revision)
        before = set(self.graph.assumptions)
        if self.graph.revise_assumption(propose, validate):
            decisions = tuple(sorted(self.graph.assumptions.keys() - before))
            history[-1] = replace(revision, scope=Scope(scope, ScopeStatus.ACTIVE, decisions))
        return history[-1]

    def retract(self, witness_id: str) -> Explanation:
        history = self._history[witness_id]
        # A rejected later diagnosis leaves the earlier committed scope in force.
        current = next((h for h in reversed(history)
                        if h.scope.status != ScopeStatus.SUSPENDED), None)
        if current is None or current.scope.status != ScopeStatus.ACTIVE:
            raise ValueError("No active scope to retract")
        for decision_id in current.scope.decision_ids:
            self.graph.quarantine(decision_id)
        retracted = replace(current, revision=len(history) + 1,
                            scope=replace(current.scope, status=ScopeStatus.RETRACTED))
        history.append(retracted)
        return retracted
