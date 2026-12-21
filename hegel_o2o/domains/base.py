"""Shared host-only family custody, public observations and finite decision tasks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Mapping

from ..kernel import DomainVerifiers, HegelKernel
from ..manifest import (
    DecisionFamily, ExperimentManifest, Split, SplitCustodyError, SplitManifest,
    family_hash, parent_for_split, public_alias,
)
from ..types import EpistemicNode, EvidenceKind, Obligation, ProbeQuery, TariffTable, exact


@dataclass(frozen=True)
class ObservationView:
    """The only pre-decision projection. No host dictionaries are passed through."""

    channels: tuple[tuple[str, int | Fraction], ...]
    probes: tuple[ProbeQuery, ...]
    weights: tuple[Fraction, ...]
    client_probe_aliases: tuple[str, ...] = ()
    probe_prices: tuple[Fraction, ...] = ()
    estimated_prior: tuple[Fraction, ...] = ()
    estimated_operation: str = ""
    lambda_c: Fraction = Fraction(1)


def redundant_support_nodes(primary: str, guard: str, backup: str) -> tuple[EpistemicNode, ...]:
    """A client served by a checked primary path or an independent backup."""
    return (
        EpistemicNode("fallback", support_clauses=((primary, guard), (backup,))),
        EpistemicNode("fallback.client", support_clauses=(("fallback",),)),
    )


@dataclass(frozen=True)
class VerificationResult:
    kind: EvidenceKind
    parity: bool
    counterexamples: tuple[tuple[str, object], ...] = ()
    backend: str | None = None
    bindings: tuple[tuple[str, int, str], ...] = ()


class DomainAdapter(ABC):
    """Host API. The actor receives observe() and paid probe receipts only."""

    domain: str
    probe_names: tuple[str, ...]
    public_channels: tuple[str, ...]
    obligations: tuple[Obligation, ...]

    def __init__(self, parent_id: str = "g0", *, tariffs: TariffTable | None = None,
                 world: int = 0, manifest: ExperimentManifest | SplitManifest | None = None,
                 split: Split | None = None, budget: Fraction | None = None):
        if type(world) is not int or not 0 <= world < 4:
            raise ValueError("Invalid world index")
        self._world = world
        self._parent_id = parent_id
        self._sealed_task = None
        if tariffs is None:
            tariffs = manifest.tariffs if type(manifest) is ExperimentManifest else TariffTable()
        if manifest is None:
            manifest = ExperimentManifest.allocate((parent_id,), self.domain, tariffs)
        elif type(manifest) is SplitManifest:
            manifest = ExperimentManifest(manifest, self.domain, tariffs)
        if type(manifest) is not ExperimentManifest or manifest.domain != self.domain:
            raise SplitCustodyError("Wrong experiment for this domain")
        self._manifest = manifest
        self.manifest.check(tariffs, self.obligations)
        assigned = self.split
        if split is not None and split is not assigned:
            raise SplitCustodyError("Parent belongs to a different split")
        self._salt = (self.domain, family_hash(parent_id))
        self._probes = {self._alias("p", p): p for p in self.probe_names}
        self._signals = {self._alias("p", f"measurement{i}"): i for i in range(2)}
        registry = DomainVerifiers(
            self.domain, self.frozen_obligations, self._run_probe, self.decode_witness,
            self._contradicts, self._verify_lift, self._verify_delivery, self._find_counterexample,
        )
        self.kernel = HegelKernel(self._nodes(), tariffs, budget=budget, domain=self.domain,
                                  registry=registry, manifest_digest=self.manifest.manifest_digest())
        self._manifest = manifest._for_episode(self.kernel.journal)

    @property
    def frozen_obligations(self):
        return self.manifest.obligations

    def _result(self, kind, failures=(), *, backend=None, targets=()):
        names = dict.fromkeys((*targets, *(name for name, _ in failures)))
        bindings = tuple(self.kernel.nodes[name].binding for name in names)
        return VerificationResult(kind, self.kernel.full_rebuild_verify(), tuple(failures),
                                  backend, bindings)

    def _check_sentinel(self, node: EpistemicNode, query) -> bool:
        """Quarantine the installed sentinel independently of candidate evaluation."""
        try:
            witness = self._find_counterexample(node)
        except (ValueError, TypeError, ArithmeticError) as error:
            self.kernel.record_verified_contradiction(node, query, backend=type(error).__name__)
            return False
        if witness is not None:
            self.kernel.record_verified_contradiction(node, witness)
            return False
        return node.node_id in self.kernel.grounded

    def _contradicts(self, target, witness):
        failed = self._check_witness(target, witness)
        if failed and self.kernel._checking_direct:
            self.kernel.record_verified_contradiction(self.kernel.nodes[target], witness)
        return failed

    @property
    def manifest(self) -> ExperimentManifest:
        return self._manifest

    @property
    def split(self) -> Split:
        return self.manifest.split_for(self._parent_id)

    def _alias(self, kind: str, name: str) -> str:
        return public_alias(self._salt, kind, name)

    def decision_family(self, name: str) -> DecisionFamily:
        """Privileged calibration access to the frozen finite support."""
        return self.manifest.decision_family(self._parent_id, name)

    def score_family(self, name: str, decisions: tuple[int, ...]) -> Fraction:
        """Host-only raw numerator used to check individual G0 oracle fixtures."""
        self.manifest.check(self.kernel.tariffs, self.obligations)
        clients = self.manifest.decision_family(self._parent_id, name).clients
        if len(decisions) != len(clients) or any(type(d) is not int or d not in (0, 1) for d in decisions):
            raise ValueError("A complete binary decision vector is required")
        return sum((w for d, (y, w) in zip(decisions, clients) if d == y[self._world]), Fraction())

    def seal_family(self, name: str, decisions: tuple[int, ...],
                    lambda_c: Fraction = Fraction(1)) -> None:
        if exact(lambda_c) < 0:
            raise ValueError("Negative cost coefficient")
        task = self.manifest.decision_family(self._parent_id, name)
        self.kernel.seal_decisions(decisions, len(task.clients))
        self._sealed_task = (name, lambda_c)

    def evaluate_family(self, name: str, decisions: tuple[int, ...],
                        lambda_c: Fraction = Fraction(1)) -> Fraction:
        """Score a sealed vector in normalized utility units with full episode spend."""
        if ((name, exact(lambda_c)) != self._sealed_task
                or decisions != self.kernel.terminal_decisions):
            raise ValueError("Evaluation requires the sealed task, decisions and cost coefficient")
        payout = self.score_family(name, decisions)
        clients = self.manifest.decision_family(self._parent_id, name).clients
        spent = self.manifest.expenditure(self.kernel.journal)
        return payout / sum(weight for _, weight in clients) - lambda_c * spent

    def observe(self, family: str | None = None, *, lambda_c: Fraction = Fraction(1)) -> ObservationView:
        # Project a closed list of public numeric fields, never private keys or strings.
        if exact(lambda_c) < 0:
            raise ValueError("Negative cost coefficient")
        fields = self._observables()
        channels = []
        for name in self.public_channels:
            value = fields[name]
            if type(value) not in (int, Fraction):
                raise TypeError("Expected a public numeric observation")
            channels.append((self._alias("c", name), value))
        if family is None:
            probes = tuple(ProbeQuery(key) for key in sorted(self._probes))
            weights = tuple(o.weight for o in self.frozen_obligations)
        else:
            task = self.manifest.decision_family(self._parent_id, family)
            probes = tuple(task.queries.values())
            weights = tuple(w for _, w in task.clients)
        # In a demand twin the client specifies what to measure. Pair each
        # public weight with the corresponding alias, never the world outcome.
        aliases = tuple(self._signals) if family in ("demand", "swap") else ()
        prices = tuple(self.manifest.tariffs.price("probe." + q.name, self.domain) for q in probes)
        prior = (Fraction(1, 4),) * 4 if family is not None else ()
        # All anonymous single-client tasks share this public model assumption.
        # Actual contract and prevalence remain hidden even when the estimate is wrong.
        model = "linked" if aliases else "parity" if family is not None else ""
        return ObservationView(tuple(sorted(channels)), probes, weights, aliases, prices, prior, model,
                               exact(lambda_c))

    def _run_probe(self, query: ProbeQuery) -> int | Fraction:
        """Host callback for HegelKernel.probe. There is no arbitrary field lookup."""
        if query.arguments:
            raise ValueError("These finite queries take no arguments")
        if query.name in self._signals:
            measured = self._measure(self._world, self._signals[query.name])
            signals = self.manifest.decision_family(self._parent_id, "demand").tests
            if measured != signals[query.name][self._world]:
                raise SplitCustodyError("Paid measurement disagrees with the frozen calibration task")
            return measured
        if query.name not in self._probes:
            raise ValueError("Unknown probe")
        return self._read(self._probes[query.name])

    def probe(self, query: ProbeQuery) -> int | Fraction:
        return self.kernel.probe(query)

    run_probe = probe

    @abstractmethod
    def _nodes(self) -> Iterable[EpistemicNode]:
        """Build versioned certificates under the original interface."""

    @abstractmethod
    def _observables(self) -> Mapping[str, int | Fraction]:
        """Public task inputs before the decision."""

    @abstractmethod
    def _measure(self, world: int, index: int) -> int:
        """Executable binary measurement for one of the four calibration worlds."""

    @abstractmethod
    def _read(self, name: str) -> int | Fraction:
        """Run the named domain intervention in isolation."""

    @abstractmethod
    def verify(self) -> VerificationResult:
        """Verify current contracts and quarantine independently confirmed failures."""
