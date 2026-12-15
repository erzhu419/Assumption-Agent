"""Shared event graph and its proof, inquiry and causal projections."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from itertools import product
from typing import Any, Iterable, Iterator

from .contracts import (
    ClaimContract,
    ClaimKind,
    CounterexampleRecord,
    EvidenceRef,
    EvidenceStatus,
    ExecutionReceipt,
    GuardClause,
    KleeneGuard,
    KleeneValue,
    ObservationMap,
    PermissionTier,
    ScaleMap,
    ShadowRepresentationCandidate,
    SupportEnvelope,
    TaskView,
    WithdrawalReceipt,
    canonical_sha256,
)
from .sandbox import ReceiptLedger
from .wormholes import WormholeBridge, compose_non_transitive_error, support_class


def representation_scope(features: dict, protocol: int) -> tuple:
    """Use the same public interface and budgets for dispatch, proof and invalidation."""
    scope = (features.get("family_tag"), features.get("deploy_mode", ""), features.get("action_budget"),
             features.get("probe_budget"), protocol)
    if "public_schema_digest" in features:
        return (*scope, features["public_schema_digest"])
    return scope


def score_consistent(utility: float, maximum: float, passed: bool, tolerance: float) -> bool:
    """A passing score must also meet the task's relative tolerance."""
    try:
        return (type(passed) is bool
                and all(type(v) in (int, float) and math.isfinite(v) for v in (utility, maximum))
                and utility <= maximum + 1e-9
                and (not passed or utility >= maximum * (1 - tolerance) - 1e-9))
    except OverflowError:
        return False


@dataclass
class EpistemicNode:
    """The executable, strength and version live in the claim. The envelope owns the gray zone."""

    node_id: str
    claim: ClaimContract
    task_view: TaskView = field(default_factory=lambda: TaskView("prediction", "error", 0.05))
    observation_map: ObservationMap = field(default_factory=lambda: ObservationMap("default"))
    scale_map: ScaleMap = field(default_factory=ScaleMap)
    guard: KleeneGuard = field(default_factory=KleeneGuard)
    support: SupportEnvelope = field(default_factory=SupportEnvelope)
    justifications: list[frozenset[str]] = field(default_factory=list)
    limiting_case_of: str | None = None
    error_bound: float = 0.0
    credit: dict[str, float] = field(default_factory=dict)
    proven_scopes: set[str] = field(default_factory=set)
    scoped_failures: dict[str, EvidenceStatus] = field(default_factory=dict)
    # None retains the ordinary proof rules for claims without budget bindings.
    proof_overrides: dict[str, frozenset[str]] | None = None
    local_failure_scopes: set[str] = field(default_factory=set)

    @property
    def status(self) -> EvidenceStatus:
        return self.claim.evidence_status

    @status.setter
    def status(self, value: EvidenceStatus) -> None:
        self.claim.evidence_status = value

    def status_for(self, features: dict[str, Any]) -> EvidenceStatus:
        if not self.scoped_failures:
            return self.status
        scope = canonical_sha256(representation_scope(features, self.observation_map.protocol_version))
        if scope in self.proven_scopes or scope in self.scoped_failures:
            return self.scoped_failures.get(scope, self.status)
        # A different, untested budget cannot revive a failed extrapolation.
        deployment = canonical_sha256((features.get("family_tag"), features.get("deploy_mode", "")))
        return self.scoped_failures.get(deployment, self.status)

    def permission_for(self, scope: str) -> PermissionTier:
        if self.proof_overrides is not None and scope not in self.proven_scopes:
            return min(self.claim.permission_tier, PermissionTier.BOUNDED_TRIAL)
        return self.claim.permission_tier

    def invalidate(self, scope: str, status: EvidenceStatus, *, deployment: str = "") -> EvidenceStatus:
        """An extrapolation can fail while the source law remains grounded."""
        local = scope in self.local_failure_scopes
        if scope and self.claim.claim_kind == ClaimKind.LAW and (local or self.proven_scopes - {scope}):
            if deployment and not local:
                self.scoped_failures.setdefault(deployment, EvidenceStatus.SUSPENDED)
            if self.scoped_failures.get(scope) != EvidenceStatus.REFUTED_IN_SCOPE:
                self.scoped_failures[scope] = status
            return self.scoped_failures[scope]
        if self.status != EvidenceStatus.REFUTED_IN_SCOPE:
            self.status = status
        return self.status

    @property
    def version(self) -> int:
        return self.claim.node_version

    def interface_fingerprint(self) -> str:
        """Behavioral contract only. The blanket projects activation and proven guarantees separately."""
        claim = self.claim
        return canonical_sha256((
            claim.claim_kind, claim.statement, claim.preconditions, claim.tolerance,
            claim.artifact_code, claim.artifact_digest, self.task_view.to_dict(),
            self.observation_map.to_dict(), self.scale_map.to_dict(),
        ), length=64)

    def active(self, features: dict[str, Any], representation: int, protocol: int) -> bool:
        return (
            self.status_for(features) not in (EvidenceStatus.SUSPENDED, EvidenceStatus.REFUTED_IN_SCOPE)
            and self.scale_map.representation_version == representation
            and self.observation_map.protocol_version == protocol
            and self.guard.evaluate(features) == KleeneValue.TRUE
            and all(GuardClause(**clause).evaluate(features) == KleeneValue.TRUE
                    for clause in self.claim.preconditions)
            and support_class(self.support, features) == "IN_SUPPORT"
        )


@dataclass(frozen=True)
class ProofLabel:
    """One complete derivation, including transitive assumptions for downstream Nogoods."""

    assumptions: frozenset[str]
    permission_tier: PermissionTier
    error_bound: float


@dataclass(frozen=True)
class InquiryObligation:
    obligation_digest: str
    premise_set: frozenset[str]
    payload: dict[str, Any]


class UnifiedEventGraph:
    """A single ID space for proof premises, with independent control and diagnostic edges."""

    def __init__(
        self,
        ledger: ReceiptLedger | None = None,
        *,
        representation_version: int = 1,
        observation_protocol_version: int = 1,
        evaluation_epoch: int = 1,
    ) -> None:
        self.ledger = ledger if ledger is not None else ReceiptLedger()
        self.representation_version = representation_version
        self._default_version: int | None = None
        self.shadow_candidates: dict[str, ShadowRepresentationCandidate] = {}
        self.representation_bindings: dict[tuple[str, str], int] = {}
        self.observation_protocol_version = observation_protocol_version
        # The external evaluation anchor is fixed for the lifetime of this Phase 1 graph.
        self._evaluation_epoch = evaluation_epoch
        self.nodes: dict[str, EpistemicNode] = {}
        self._claim_ids: dict[str, str] = {}
        self.axioms: dict[str, ProofLabel] = {}
        self.bridges: dict[str, WormholeBridge] = {}
        self._counterexamples: dict[str, CounterexampleRecord] = {}
        # Keep the versions at execution time even after representation lifts.
        self.evidence_refs: dict[str, EvidenceRef] = {}
        # A bridge receipt identifies a deployment. A law in that deployment
        # can have independent proofs for different resource budgets.
        self.law_scopes: dict[str, str] = {}
        self.withdrawals: dict[str, WithdrawalReceipt] = {}
        self._pending: deque[InquiryObligation] = deque()
        self._visited: set[tuple[str, frozenset[str]]] = set()
        self._parents: dict[str, set[str]] = defaultdict(set)
        self._children: dict[str, set[str]] = defaultdict(set)
        self.latent_causes: set[str] = set()
        self.proof = ProofProjection(self)
        self.inquiry = InquiryProjection(self)
        self.causal = CausalProjection(self)

    @property
    def evaluation_epoch(self) -> int:
        return self._evaluation_epoch

    def version_for(self, features: dict) -> int:
        """A publication allocates a generation without revoking other predicates."""
        key = features.get("family_tag"), features.get("representation")
        return self.representation_bindings.get(key, self._default_version or self.representation_version)

    def law_scope(self, receipt: ExecutionReceipt) -> str:
        return self.law_scopes.get(receipt.receipt_id, receipt.scope_digest)

    def publish_version(self, features: dict, *, scoped: bool = False) -> None:
        # The same predicate can be certified independently on multiple
        # budgets or deployments. Preserve each earlier proof on its schema.
        key = features["family_tag"], features["representation"]
        previous = self.version_for({})
        if key not in self.representation_bindings:
            self.representation_version += 1
            self.representation_bindings[key] = self.representation_version
        # A passive overlay does not change the version used for discovery
        # or for a template before the target predicate is selected.
        self._default_version = previous if scoped else self.representation_bindings[key]

    def _has_id(self, key: str) -> bool:
        stores = self.nodes, self._claim_ids, self.axioms, self.bridges, self.latent_causes
        return any(key in store for store in stores) or self.ledger.get(key) is not None

    def _check_id(self, key: str) -> None:
        if not key or self._has_id(key):
            raise ValueError(f"Empty or ambiguous proof ID {key!r}")

    def add_node(self, node: EpistemicNode) -> None:
        self._check_id(node.node_id)
        self._check_id(node.claim.claim_id)
        self.nodes[node.node_id] = node
        self._claim_ids[node.claim.claim_id] = node.node_id

    def nodes_of_kind(self, *kinds: ClaimKind) -> dict[str, EpistemicNode]:
        """Select e.g. predicates or probes/options without maintaining duplicate node stores."""
        return {key: node for key, node in self.nodes.items() if node.claim.claim_kind in kinds}

    def add_axiom(
        self,
        axiom_id: str,
        permission_tier: PermissionTier = PermissionTier.VALIDATED_PRUNING,
        error_bound: float = 0.0,
    ) -> None:
        self._check_id(axiom_id)
        if error_bound < 0 or not math.isfinite(error_bound):
            raise ValueError("Invalid axiom error")
        self.axioms[axiom_id] = ProofLabel(frozenset({axiom_id}), permission_tier, error_bound)

    def add_bridge(self, bridge: WormholeBridge) -> None:
        self._check_id(bridge.bridge_id)
        self.bridges[bridge.bridge_id] = bridge

    def resolve(self, premise: str) -> str:
        return self._claim_ids.get(premise, premise)

    def _rules(self, scope: str = "") -> Iterator[tuple[str, tuple[str, ...], WormholeBridge | None]]:
        incoming: dict[str, list[WormholeBridge]] = defaultdict(list)
        for w in self.bridges.values():
            incoming[self.resolve(w.target_id)].append(w)
        for key, node in self.nodes.items():
            roots = node.justifications
            if node.proof_overrides:
                if not scope:
                    roots = [*roots, *node.proof_overrides.values()]
                elif scope in node.proof_overrides:
                    roots = [node.proof_overrides[scope]]
                    if not roots[0]:
                        continue  # The local conditional selector supersedes this law.
            # Empty ANDs are never implicit axioms.
            groups = {frozenset(map(self.resolve, group)) for group in roots if group}
            ordinary = groups.copy()
            for w in incoming.get(key, ()):
                pair = self.resolve(w.source_id), self.resolve(w.bridge_claim_id)
                # An explicitly listed transfer still has to satisfy its guard and pay its
                # hop error. Keep any additional AND premises on that same proof.
                matching = {group for group in groups if set(pair) <= group}
                ordinary -= matching
                for group in matching or [frozenset(pair)]:
                    extra = sorted(group.difference(pair, {w.bridge_id}))
                    yield key, (*pair, *extra), w
            for group in ordinary:
                yield key, tuple(sorted(group)), None

    def dependencies(self) -> dict[str, set[str]]:
        """Structural inputs, including inapplicable rules that could become active on revision."""
        inputs: dict[str, set[str]] = {key: set() for key in self.nodes}
        for target, premises, bridge in self._rules():
            if target in inputs:
                inputs[target].update(premises)
                if bridge is not None:
                    inputs[target].add(bridge.bridge_id)
        return inputs

    @property
    def counterexamples(self) -> dict[str, CounterexampleRecord]:
        # The shared contract permits in-place edits, including edits to nested witness data.
        return deepcopy(self._counterexamples)

    def add_counterexample(self, record: CounterexampleRecord, *, suspend_node_id: str | None = None) -> None:
        if record.ce_id in self._counterexamples or not record.conflict_assumptions:
            raise ValueError("A new counterexample needs a unique ID and a nonempty conflict")
        failure = record.witness.get("receipt_id")
        if failure is not None and not self.proof.is_mismatch(failure):
            raise ValueError("A witness receipt must document a scientific mismatch")
        if suspend_node_id is not None:
            if self.resolve(suspend_node_id) not in {self.resolve(p) for p in record.conflict_assumptions}:
                raise ValueError("Suspension must concern a conflicting assumption")
            self.proof.suspend(suspend_node_id, failure)
        self._counterexamples[record.ce_id] = deepcopy(record)

    def revise_interpretation(self, ce_id: str, assumptions: frozenset[str], note: str) -> None:
        if not assumptions:
            raise ValueError("A conflict must be nonempty")
        record = self._counterexamples[ce_id]
        record.conflict_assumptions = frozenset(assumptions)
        record.interpretation_note = note

    def withdraw_counterexample(self, ce_id: str, ticket: WithdrawalReceipt) -> None:
        """Retire applicability alone. Keep the permanent witness and its interpretation."""
        record = self._counterexamples[ce_id]
        if (not self.proof.verify_withdrawal(ticket)
                or ticket.target_node_id not in {self.resolve(p) for p in record.conflict_assumptions}
                or record.witness.get("receipt_id", ticket.rho_fail) != ticket.rho_fail):
            raise ValueError("Withdrawal does not substantiate this conflict")
        self.proof.apply_withdrawal(ticket)
        record.active = False
        record.withdrawal_receipt_id = ticket.ticket_id


class ProofProjection:
    def __init__(self, graph: UnifiedEventGraph):
        self.graph = graph

    def active_nogoods(self, features: dict[str, Any]) -> tuple[frozenset[str], ...]:
        g = self.graph
        return tuple(
            record.conflict_assumptions
            for record in g._counterexamples.values()
            if record.active
            and record.representation_version == g.version_for(features)
            and record.protocol_version == g.observation_protocol_version
            and record.scope_guard.evaluate(features) == KleeneValue.TRUE
        )

    def grounded(self, features: dict[str, Any] | None = None) -> dict[str, set[ProofLabel]]:
        """Least fixed point over all finite, consistent proofs in the current context.

        Each AND combines a Cartesian product of premise proofs. Keeping the assumptions
        in each label lets a later Nogood reject one combination without losing the rest.
        """
        g = self.graph
        features = features or {}
        nogoods = self.active_nogoods(features)
        labels: dict[str, set[ProofLabel]] = {}
        consumers = defaultdict(list)
        roots = set(g.axioms)
        version = g.version_for(features)
        scope = canonical_sha256(representation_scope(features, g.observation_protocol_version))
        for target, premises, bridge in g._rules(scope):
            node = g.nodes.get(target)
            if not node or not node.active(features, version, g.observation_protocol_version):
                continue
            if bridge is not None:
                proposition = g.nodes.get(premises[1])
                if (not bridge.is_active(features) or not proposition
                        or proposition.claim.claim_kind != ClaimKind.BRIDGE or premises[0] == premises[1]):
                    continue
            for key in premises:
                if key not in g.nodes and key not in g.bridges:
                    roots.add(key)
                consumers[key].append((node, premises, bridge))

        pending: deque[tuple[str, ProofLabel]] = deque()
        for key in roots:
            label = g.axioms.get(key)
            if label is None:
                if self._evidence_receipt(key, passed=True) is None:
                    continue
                label = ProofLabel(frozenset({key}), PermissionTier.VALIDATED_PRUNING, 0.0)
            pending.append((key, label))

        # Publish one new label at a time. Each combination fires once, when the
        # last of its inputs is grounded, independently of node insertion order.
        while pending:
            key, label = pending.popleft()
            if label in labels.get(key, ()) or any(conflict <= label.assumptions for conflict in nogoods):
                continue
            labels.setdefault(key, set()).add(label)
            for node, premises, bridge in consumers[key]:
                if any(p not in labels for p in premises):
                    continue
                for inputs in product(*((label,) if p == key else labels[p] for p in premises)):
                    proof = self._derive(node, inputs, bridge, scope)
                    if proof is not None:
                        pending.append((node.node_id, proof))
        return labels

    @staticmethod
    def _derive(
        node: EpistemicNode, inputs: tuple[ProofLabel, ...], bridge: WormholeBridge | None, scope: str,
    ) -> ProofLabel | None:
        # Positive error and weakest-link permission mean a repeated node can never improve a proof.
        if any(node.node_id in p.assumptions for p in inputs):
            return None
        if not math.isfinite(node.error_bound) or node.error_bound < 0:
            return None
        assumptions = frozenset((node.node_id, node.claim.claim_id)).union(*(p.assumptions for p in inputs))
        tier = min(node.permission_for(scope), *(p.permission_tier for p in inputs))
        errors = [p.error_bound for p in inputs]
        if bridge is not None:
            assumptions |= {bridge.bridge_id}
            tier = min(tier, bridge.permission_tier)
            errors[0] = compose_non_transitive_error(errors[0], [(bridge.hop_error, bridge.lipschitz_amp)])
        error = sum(errors, node.error_bound)
        if math.isfinite(error) and error <= node.claim.tolerance:
            return ProofLabel(assumptions, tier, error)
        return None

    def is_valid(
        self,
        node_id: str,
        features: dict[str, Any] | None = None,
        permission: PermissionTier = PermissionTier.RETRIEVE_CANDIDATE,
        tolerance: float | None = None,
    ) -> bool:
        proofs = self.grounded(features).get(self.graph.resolve(node_id), ())
        return any(p.permission_tier >= permission and (tolerance is None or p.error_bound <= tolerance)
                   for p in proofs)

    def _evidence_receipt(self, receipt_id: str | None, *, passed: bool) -> ExecutionReceipt | None:
        """Resolve an exact receipt ID to either a success or a scientific mismatch."""
        receipt = self.graph.ledger.get(receipt_id) if receipt_id else None
        error = "none" if passed else "scientific_mismatch"
        if (receipt and receipt.receipt_id == receipt_id and receipt.passed is passed
                and receipt.error_kind == error):
            return receipt
        return None

    def is_mismatch(self, receipt_id: str | None) -> bool:
        return self._evidence_receipt(receipt_id, passed=False) is not None

    def _receipt_scored_consistent(self, receipt: ExecutionReceipt, target: EpistemicNode) -> bool:
        if receipt.kind not in ("production", "replay"):
            return True
        result = receipt.output
        node = self.graph.nodes.get(self.graph.resolve(receipt.subject_id), target)
        # Legacy abstract graphs may carry unscored replay witnesses.
        if (not node.claim.artifact_code and not node.claim.artifact_digest
                and not (isinstance(result, dict) and {"utility", "max_possible_utility"} & result.keys())):
            return True
        return (isinstance(result, dict) and result.get("episode_id") == receipt.episode_id
                and result.get("passed") is receipt.passed
                and type(receipt.utility) in (int, float) and result.get("utility") == receipt.utility
                and score_consistent(result["utility"], result.get("max_possible_utility"),
                                     receipt.passed, node.task_view.tolerance)
                and (receipt.kind != "replay" or result.get("error_kind") == receipt.error_kind))

    def _scored_ref(self, receipt: ExecutionReceipt) -> EvidenceRef | None:
        """Authenticate a scored law execution at its original version, even after a lift."""
        node = self.graph.nodes.get(self.graph.resolve(receipt.subject_id))
        if (not node or node.claim.claim_kind != ClaimKind.LAW
                or not node.claim.artifact_code or receipt.code_digest != node.claim.artifact_digest
                or receipt.code_digest != canonical_sha256(node.claim.artifact_code)):
            return None
        # The host freezes these bindings when it executes the artifact. Current
        # graph versions cannot reconstruct a missing historical reference.
        recorded = self.graph.evidence_refs.get(receipt.receipt_id)
        if (not isinstance(recorded, EvidenceRef) or type(recorded.rep_version) is not int
                or type(recorded.protocol_version) is not int or recorded != EvidenceRef(
                    receipt.receipt_id, receipt.kind, receipt.subject_id, receipt.code_digest,
                    receipt.episode_id, receipt.scope_digest, recorded.rep_version, recorded.protocol_version)):
            return None
        return recorded

    def suspend(self, node_id: str, rho_fail: str | None) -> EvidenceStatus:
        failed = self._evidence_receipt(rho_fail, passed=False)
        if failed is None:
            raise ValueError("Suspension requires a verified scientific mismatch")
        node = self.graph.nodes[self.graph.resolve(node_id)]
        return node.invalidate(self.graph.law_scope(failed), EvidenceStatus.SUSPENDED, deployment=failed.scope_digest)

    def _valid_evidence(self, ticket: WithdrawalReceipt) -> bool:
        target = self.graph.nodes.get(ticket.target_node_id)
        if (not ticket.ticket_id or target is None
                or ticket.withdrawal_kind not in {"law_replacement", "bridge_isolation"}):
            return False
        previous = self.graph.withdrawals.get(ticket.ticket_id)
        if previous and previous != ticket and (
            previous.rho_new is not None or previous.target_node_id != ticket.target_node_id
            or previous.withdrawal_kind != ticket.withdrawal_kind
            or previous.rho_prior != ticket.rho_prior or previous.rho_fail != ticket.rho_fail
            or previous.rho_pres not in (None, ticket.rho_pres)
        ):
            return False
        prior = self._evidence_receipt(ticket.rho_prior, passed=True)
        pres = self._evidence_receipt(ticket.rho_pres, passed=True)
        fail = self._evidence_receipt(ticket.rho_fail, passed=False)
        new = self._evidence_receipt(ticket.rho_new, passed=True)
        if (prior is None or fail is None or (ticket.rho_pres is not None and pres is None)
                or (ticket.rho_new is not None and (new is None or pres is None))):
            return False
        successes = [r for r in (prior, pres, new) if r is not None]
        if not all(self._receipt_scored_consistent(r, target) for r in (fail, *successes)):
            return False
        if len({r.receipt_id for r in (fail, *successes)}) != 1 + len(successes):
            return False

        subjects = {target.node_id, target.claim.claim_id}
        kind = target.claim.claim_kind
        if ticket.withdrawal_kind == "bridge_isolation":
            controls = {"canary", "bridge_check"}
            if target.claim.artifact_code and any(
                r.kind in {"production", "replay"} and self._scored_ref(r) is None
                for r in (fail, *successes)
            ):
                return False
            legacy_prior = prior.kind in {"production", "replay"} and prior.subject_id in subjects
            if (kind != ClaimKind.BRIDGE
                    or (prior.kind not in controls and not legacy_prior)
                    or (pres and pres.kind not in controls | {"production", "replay"})
                    or fail.kind not in controls | {"production"}
                    or (new and new.kind not in {"production", "replay"})):
                return False
            # Bind the ledger receipts themselves, even without optional evidence_refs.
            # The historical bridge can differ from the failed extrapolation.
            for receipt in successes:
                if not receipt.subject_id or receipt.subject_id in subjects:
                    continue
                subject = self.graph.nodes.get(self.graph.resolve(receipt.subject_id))
                if receipt.kind in controls:
                    if (not subject or subject.claim.claim_kind != ClaimKind.BRIDGE
                            or subject.observation_map.channel_id != target.observation_map.channel_id):
                        return False
                elif not subject or subject.claim.claim_kind != ClaimKind.LAW:
                    return False
            # Preserve an independent source witness. Recovery must score the
            # failed sample itself, even when multiple episodes share a scope.
            if pres:
                if prior.scope_digest and pres.scope_digest and prior.scope_digest != pres.scope_digest:
                    return False
                if pres.episode_id and fail.episode_id:
                    if pres.episode_id == fail.episode_id:
                        return False
                elif not ((prior.subject_id and prior.subject_id == pres.subject_id)
                          or (prior.scope_digest and prior.scope_digest == pres.scope_digest)):
                    return False
            if new and fail.episode_id and new.episode_id and fail.episode_id != new.episode_id:
                return False
            if new and fail.scope_digest and new.scope_digest and fail.scope_digest != new.scope_digest:
                return False
            if not fail.subject_id or fail.subject_id in subjects:
                return True
            # Production names the deployed law. Only a graph witness linking that
            # failure to this bridge can justify isolation in the recovery scope.
            if (fail.kind != "production" or not fail.scope_digest or new is None
                    or fail.scope_digest != new.scope_digest):
                return False
            return any(
                record.witness.get("receipt_id") == fail.receipt_id
                and subjects.intersection(record.conflict_assumptions)
                for record in self.graph._counterexamples.values()
            )

        scored = {"production", "replay"}
        if kind != ClaimKind.LAW or prior.kind not in scored or fail.kind not in scored:
            return False
        if fail.subject_id and fail.subject_id not in subjects:
            return False
        if (prior.subject_id and prior.subject_id not in subjects
                and not any(prior.receipt_id in group for group in target.justifications)):
            return False
        # A legal solve says nothing about the score of its returned actions.
        for original, replay in ((prior, pres), (fail, new)):
            if replay and (replay.kind != "replay" or not original.episode_id
                           or original.episode_id != replay.episode_id
                           or original.scope_digest != replay.scope_digest):
                return False
        if new is None:
            return True  # A partial ticket can only suspend the claim.
        if (not pres.code_digest or pres.code_digest != new.code_digest
                or pres.subject_id != new.subject_id):
            return False

        receipts = dict(prior=prior, pres=pres, fail=fail, new=new)
        # Legacy abstract graphs have no executable claim or host bindings.
        # This exception cannot authorize replacement of an executable law.
        if (not target.claim.artifact_code and not target.claim.artifact_digest
                and not ticket.evidence_refs and not self.graph.evidence_refs
                and all(r.kind == "replay" and not r.subject_id and not r.scope_digest
                        for r in receipts.values())):
            return True
        if (self.graph.resolve(pres.subject_id) == target.node_id
                or not isinstance(ticket.evidence_refs, dict) or ticket.evidence_refs.keys() != receipts.keys()):
            return False
        for role, receipt in receipts.items():
            if role in ("prior", "fail") and receipt.code_digest != target.claim.artifact_digest:
                return False
            recorded = self._scored_ref(receipt)
            supplied = ticket.evidence_refs[role]
            if (not recorded or not isinstance(supplied, dict)
                    or type(supplied.get("rep_version")) is not int
                    or type(supplied.get("protocol_version")) is not int
                    or supplied != asdict(recorded)):
                return False
        return True

    def verify_withdrawal(self, ticket: WithdrawalReceipt) -> bool:
        """A partial ticket can suspend a node but cannot certify a completed withdrawal."""
        return ticket.rho_new is not None and self._valid_evidence(ticket)

    def apply_withdrawal(self, ticket: WithdrawalReceipt) -> EvidenceStatus:
        if not self._valid_evidence(ticket):
            raise ValueError("Invalid withdrawal evidence")
        node = self.graph.nodes[ticket.target_node_id]
        if ticket.rho_new is None:
            status = self.suspend(node.node_id, ticket.rho_fail)
        else:
            failed = self.graph.ledger.get(ticket.rho_fail)
            status = node.invalidate(self.graph.law_scope(failed), EvidenceStatus.REFUTED_IN_SCOPE,
                                     deployment=failed.scope_digest)
        self.graph.withdrawals[ticket.ticket_id] = deepcopy(ticket)
        return status


class InquiryProjection:
    """Control may revisit an obligation as soon as its premises change."""

    def __init__(self, graph: UnifiedEventGraph):
        self.graph = graph

    @property
    def pending(self) -> tuple[InquiryObligation, ...]:
        return tuple(deepcopy(self.graph._pending))

    def enqueue(self, obligation: dict[str, Any], premise_set: Iterable[str] = ()) -> bool:
        digest = canonical_sha256(obligation, length=64)
        premises = frozenset(premise_set)
        key = (digest, premises)
        if key in self.graph._visited:
            return False
        self.graph._visited.add(key)
        self.graph._pending.append(InquiryObligation(digest, premises, deepcopy(obligation)))
        return True

    def pop(self) -> InquiryObligation:
        return self.graph._pending.popleft()


class CausalProjection:
    """Diagnostic hypotheses are local to the causal model and grant no proof permissions."""

    def __init__(self, graph: UnifiedEventGraph):
        self.graph = graph

    def add_link(self, parent: str, child: str) -> None:
        self.graph._parents[child].add(parent)
        self.graph._children[parent].add(child)

    def parents(self, node_id: str) -> set[str]:
        return set(self.graph._parents.get(node_id, ()))

    def children(self, node_id: str) -> set[str]:
        return set(self.graph._children.get(node_id, ()))

    def spouses(self, node_id: str) -> set[str]:
        return {p for child in self.children(node_id) for p in self.parents(child) if p != node_id}

    def blanket(self, node_id: str) -> set[str]:
        return self.parents(node_id) | self.children(node_id) | self.spouses(node_id)

    def expand(self, node_id: str) -> str:
        """Introduce an unmodeled co-cause after local intervention failed."""
        g = self.graph
        index = len(g.latent_causes) + 1
        while True:
            latent = f"latent:{node_id}:{index}"
            if not g._has_id(latent) and latent not in g._parents and latent not in g._children:
                break
            index += 1
        g.latent_causes.add(latent)
        self.add_link(latent, node_id)
        return latent
