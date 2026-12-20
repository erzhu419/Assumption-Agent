"""Versioned driving obligations on top of the frozen theory transaction."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Callable, Iterable, Mapping

from hegel_machine.cognition.m11_contracts import ConceptContract
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState
from hegel_machine.cognition.m13_calibration_graph import (
    DecisionMarginCertificate, IncrementalRecertificationIndex,
)
from hegel_machine.cognition.m13_hybrid_engine import Hegel2DHybridEngine
from hegel_machine.cognition.m13_transport import M13DependencyBlanket

if TYPE_CHECKING:
    from .bridges import TripleBridgeVerdict


def _qualified(node: str) -> bool:
    name, _, version = node.rpartition("@")
    return bool(name and version and "@" not in name)


@dataclass(frozen=True)
class DrivingAssumption:
    sensor: str
    decoder: str
    predicate: str
    assumption: str
    decision: str

    @property
    def premises(self) -> tuple[str, ...]:
        return self.sensor, self.decoder, self.predicate, self.assumption

    @property
    def bridges(self) -> tuple[str, ...]:
        return tuple(f"{kind}:{self.decision}" for kind in ("obs", "do", "exec"))

    def __post_init__(self):
        nodes = (*self.premises, *self.bridges, self.decision)
        if len(set(nodes)) != len(nodes) or not all(map(_qualified, nodes)):
            raise ValueError("Expected distinct version-qualified nodes")


@dataclass
class _DrivingIndex:
    assumptions: dict[str, DrivingAssumption] = field(default_factory=dict)
    concepts: dict[str, tuple[str, int]] = field(default_factory=dict)
    verified: dict[str, bool] = field(default_factory=dict)
    margins: IncrementalRecertificationIndex = field(default_factory=IncrementalRecertificationIndex)
    stale_versions: dict[str, int] = field(default_factory=dict)

    def stage(self) -> _DrivingIndex:
        # Frozen certificates contain read-only mapping proxies. Share only those
        # immutable records, copying the reverse index, queue and all other state.
        return deepcopy(self, {id(c): c for c in self.margins.certificates.values()})


class DrivingTheoryGraph:
    def __init__(self, hybrid: Hegel2DHybridEngine | None = None):
        self.hybrid = hybrid if hybrid is not None else Hegel2DHybridEngine()
        self._index = _DrivingIndex()
        self._adverse: list[str] = []

    @property
    def theory(self) -> GlobalTheoryState:
        return self.hybrid.theory

    @property
    def blanket(self) -> M13DependencyBlanket:
        # The hybrid engine replaces the blanket while staging.
        return self.hybrid.blanket

    @property
    def recertification(self) -> IncrementalRecertificationIndex:
        return self._index.margins

    @property
    def assumptions(self) -> Mapping[str, DrivingAssumption]:
        return MappingProxyType(self._index.assumptions)

    @property
    def verified(self) -> Mapping[str, bool]:
        return MappingProxyType(self._index.verified)

    @property
    def adverse_verdicts(self) -> tuple[str, ...]:
        return tuple(self._adverse)

    def register_assumption(self, chain: DrivingAssumption, certificate: DecisionMarginCertificate,
                            *, concept: ConceptContract | None = None) -> None:
        if (certificate.cert_id != chain.decision or not certificate.dependencies
                or not set(certificate.dependencies) <= set(chain.premises)):
            raise ValueError("Certificate must bind this decision to its premises")
        if concept is not None:
            if chain.assumption != f"{concept.concept_id}@{concept.version}":
                raise ValueError("Assumption and M11 concept version disagree")
            previous = self.theory.all_concept_contracts().get(concept.concept_id)
            if previous is not None and previous != concept and previous.version >= concept.version:
                raise ValueError("A concept revision requires a newer version")
        self.recertification.register(certificate)
        if concept is not None:
            if previous is None:
                self.theory.register_concept_node(concept)
            elif previous != concept:
                self.theory.revise_concept_version(concept.concept_id, concept)
            self._index.concepts[chain.assumption] = concept.concept_id, concept.version
        self._index.assumptions[chain.decision] = chain
        for parent, child in zip(chain.premises, chain.premises[1:]):
            self.blanket.add_dependency(parent, child)
        for bridge in chain.bridges:
            self.blanket.add_obligation(bridge, (chain.assumption,))
        self.blanket.add_obligation(chain.decision, chain.bridges)

    def is_eligible(self, decision_id: str) -> bool:
        chain = self.assumptions.get(decision_id)
        cert = self.recertification.certificates.get(decision_id)
        if (chain is None or cert is None or cert.status != "CERTIFIED"
                or cert.version <= self._index.stale_versions.get(decision_id, 0)):
            return False
        if chain.assumption in self._index.concepts:
            name, version = self._index.concepts[chain.assumption]
            live = self.theory.active_concept_index().get(name)
            if live is None or live.version != version:
                return False
        return all(self.blanket.is_eligible(node, self.verified)
                   for node in (*chain.bridges, decision_id))

    def _observe(self, node: str, verdict: bool) -> bool:
        if verdict is not True:
            self._adverse.append(node)
        return verdict is True

    def authorize(self, decision_id: str, verdict: TripleBridgeVerdict) -> bool:
        chain = self.assumptions[decision_id]
        results = (verdict.obs, verdict.intervention, verdict.execution, verdict)
        for node, result in zip((*chain.bridges, decision_id), results):
            self._index.verified[node] = self._observe(node, result.passed)
        return self.is_eligible(decision_id)

    def invalidate(self, changed: Iterable[str]) -> set[str]:
        impacted = self.blanket.compute_impacted_set(changed)
        self._index.verified.update(dict.fromkeys(impacted, False))
        return impacted

    def quarantine(self, node: str) -> set[str]:
        if not _qualified(node):
            raise ValueError("Quarantine requires a version-qualified node")
        self._adverse.append(node)
        impacted = self.blanket.compute_impacted_set({node})
        self._index.verified = self.blanket.quarantine(node, self.verified)
        return impacted

    def verify_parity(self, changed: Iterable[str], verify: Callable[[str], bool]) -> bool:
        return self.blanket.verify_blanket_parity_with_full_reverify(changed, self.verified, verify)

    def reverify(self, changed: Iterable[str], verify: Callable[[str], bool],
                 *, budget: int | None = None) -> Mapping[str, bool]:
        """Invalidate first so interrupted and over-budget checks fail closed."""
        if budget is not None and (type(budget) is not int or budget < 0):
            raise ValueError("Invalid verification budget")
        changed = set(changed)
        self.invalidate(changed)

        def check(node):
            nonlocal budget
            if budget is not None:
                if not budget:
                    return False
                budget -= 1
            return self._observe(node, verify(node))

        self._index.verified = self.blanket.reverify(changed, self.verified, check)
        return self.verified

    def revise_assumption(self, propose: Callable[[DrivingTheoryGraph], None],
                          validate: Callable[[DrivingTheoryGraph], bool]) -> bool:
        """Callbacks operate on the staged graph, including its live hybrid engine."""
        original = self._index
        start = len(self._adverse)
        self._index = original.stage()
        committed = False
        try:
            committed = self.hybrid.apply_proposal_transaction(
                lambda _: propose(self), lambda _: validate(self) is True,
            )
            return committed
        finally:
            if not committed:
                staged = self.recertification.certificates
                self._index = original
                for key, cert in self.recertification.certificates.items():
                    if staged[key] == cert:
                        continue
                    if staged[key].status == "REVOKED":
                        self.quarantine(key)
                    elif staged[key].status == "NEEDS_RECERTIFICATION":
                        # A fresh bridge cannot restore a now-stale margin.
                        original.stale_versions[key] = cert.version
                        self._adverse.append(key)
                # Apply adverse observations to the restored topology. The frozen
                # engine already retained revocations, trials and economic events.
                self.invalidate(self._adverse[start:])
