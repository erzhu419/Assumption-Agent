"""Consumer-relative proof revision and local, interventional fault diagnosis."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from typing import TYPE_CHECKING, Any

from .contracts import DecisionEvidence, DecisionLoss, ExecutionReceipt, KleeneValue, PermissionTier, canonical_sha256
from .wormholes import support_class

if TYPE_CHECKING:
    from .arenas.base import ArenaSemantics
    from .state import CausalProjection, EpistemicNode, UnifiedEventGraph


# Keep a permission, its error and the sets of additional premises that would
# complete a Nogood together. All three are properties of the same proof.
_Option = tuple[PermissionTier, float, frozenset[frozenset[str]]]


@dataclass(frozen=True)
class InterfaceProjection:
    """A provider's guarantees, compared at the consumer's tier and tolerance."""

    behavior_hash: str
    guard_active: bool
    support_class: str
    permission_tier: PermissionTier | None
    error_bound: float
    version: int
    alternatives: frozenset[_Option] = frozenset()

    def _options(self, consumer: EpistemicNode | None) -> frozenset[_Option]:
        if self.permission_tier is None:
            return frozenset()
        options = self.alternatives or {(self.permission_tier, self.error_bound, frozenset())}
        # A weaker consumer cannot distinguish extra permission. Errors still
        # matter inside its tolerance because AND siblings may use the slack.
        if consumer is not None:
            claim = consumer.claim
            options = {
                (min(tier, claim.permission_tier), error, conflicts)
                for tier, error, conflicts in options
                if error <= claim.tolerance
            }
        # A redundant proof need not invalidate consumers when it disappears.
        return frozenset(
            (tier, error, conflicts)
            for tier, error, conflicts in options
            if not any(
                other >= tier and bound <= error and restrictions <= conflicts
                and (other, bound, restrictions) != (tier, error, conflicts)
                for other, bound, restrictions in options
            )
        )


def interface_projection_equivalent(
    old_proj: InterfaceProjection | None,
    new_proj: InterfaceProjection | None,
    consumer_z: EpistemicNode | None = None,
) -> bool:
    """A missing edge differs from a present one, even if currently inactive."""
    if old_proj is None or new_proj is None:
        return old_proj is new_proj
    return (
        old_proj.behavior_hash == new_proj.behavior_hash
        and old_proj.guard_active == new_proj.guard_active
        and old_proj.support_class == new_proj.support_class
        and old_proj.version == new_proj.version
        and old_proj._options(consumer_z) == new_proj._options(consumer_z)
    )


@dataclass(frozen=True)
class BlanketSets:
    edit: frozenset[str]
    verify: frozenset[str]
    inspect: frozenset[str]
    causal: frozenset[str]


_Snapshot = dict[tuple[str, str], InterfaceProjection]


def _reachable(start: set[str], links: dict[str, set[str]]) -> set[str]:
    seen = set(start)
    pending = list(start)
    while pending:
        for node_id in links.get(pending.pop(), set()) - seen:
            pending.append(node_id)
            seen.add(node_id)
    return seen


class RevisionBlanket2D:
    """Snapshot before editing, then compute the boundary on the updated graph."""

    def __init__(self, graph: UnifiedEventGraph):
        self.graph = graph

    def record_decision(self, evidence: DecisionEvidence, production: ExecutionReceipt) -> None:
        """Link actual inputs to this use, without making them premises of every future use."""
        causal = self.graph.causal
        for uid in (evidence.law_id, evidence.predicate_id, evidence.bridge_id, evidence.probe_id,
                    *evidence.seen_receipts):
            if uid:
                causal.add_link(uid, production.receipt_id)
        for rid in evidence.paid_receipts:
            observation = self.graph.ledger.get(rid)
            if rid not in evidence.seen_receipts:
                route = "routing:" + production.receipt_id
                causal.add_link(rid, route)
                causal.add_link(route, production.receipt_id)
            if observation.subject_id:
                causal.add_link(observation.subject_id, rid)
            if evidence.probe_id and observation.code_digest == evidence.probe_digest:
                causal.add_link(evidence.probe_id, rid)

    def decision_loss(self, evidence: DecisionEvidence, production: ExecutionReceipt,
                      semantics: ArenaSemantics, *, bridge_verified: bool) -> DecisionLoss:
        """Compare committed utility only with same-window, host-sealed measurements."""
        unresolved = DecisionLoss(0.0, 0.0, 0.0, False, bridge_verified, True)
        ledger = self.graph.ledger
        seen = set(evidence.seen_receipts)
        if (production.kind != "production" or not seen.issubset(evidence.paid_receipts)
                or ledger.get(production.receipt_id) != production
                or ledger.position(production.receipt_id) <= evidence.frozen_at
                or production.subject_id != evidence.law_id or production.code_digest != evidence.solver_digest
                or semantics.action_key(production.output["chosen_actions"]) != evidence.chosen_action):
            return unresolved
        utility = production.utility
        maximum = production.output["max_possible_utility"]
        best_seen = best_paid = utility
        values = {}
        for rid in evidence.paid_receipts:
            receipt = ledger.get(rid)
            if (not receipt or receipt.receipt_id != rid or ledger.position(rid) > evidence.frozen_at
                    or not receipt.passed or receipt.episode_id != production.episode_id
                    or receipt.kind not in ("measurement", "passive_measurement")
                    or (receipt.kind == "measurement" and not bridge_verified)):
                return unresolved
            for row in receipt.output["payload"]["observations"]:
                action = semantics.action_key(row["actions"])
                value = row["utility"]
                if (not math.isfinite(value) or value > maximum + 1e-9
                        or (action == evidence.chosen_action and abs(value - utility) > 1e-9)
                        or abs(values.setdefault(action, value) - value) > 1e-9):
                    return unresolved
                best_paid = max(best_paid, value)
                if rid in seen:
                    best_seen = max(best_seen, value)
        return DecisionLoss(max(0.0, best_seen - utility), max(0.0, best_paid - best_seen),
                            max(0.0, maximum - best_paid), True, bridge_verified, False)

    def snapshot(self, features: dict[str, Any] | None = None) -> _Snapshot:
        features = {} if features is None else features
        proof = self.graph.proof
        grounded = proof.grounded(features)
        edges = self.graph.dependencies()
        outputs = defaultdict(set)
        for z, inputs in edges.items():
            for uid in inputs:
                outputs[uid].add(z)

        # A Nogood can only be completed where all of its premises can meet.
        # Preserve its restrictions along paths to those joins, sparing branches
        # that never consume the conflicting combination.
        relevant = defaultdict(list)
        for conflict in proof.active_nogoods(features):
            paths = (_reachable({self.graph.resolve(p)}, outputs) for p in conflict)
            joins = set.intersection(*paths)
            for consumer in _reachable(joins, edges):
                relevant[consumer].append(conflict)

        @cache
        def project(uid: str, nogoods: tuple[frozenset[str], ...]) -> InterfaceProjection:
            node = self.graph.nodes.get(uid)
            bridge = self.graph.bridges.get(uid)
            if bridge is not None:
                behavior = canonical_sha256((
                    bridge.kind, bridge.source_id, bridge.target_id, bridge.bridge_claim_id,
                    bridge.role_mapping, bridge.lipschitz_amp, bridge.postcondition_contract,
                ))
                return InterfaceProjection(
                    behavior, bridge.active and bridge.guard.evaluate(features) is KleeneValue.TRUE,
                    support_class(bridge.support, features),
                    bridge.permission_tier if bridge.is_active(features) else None,
                    bridge.hop_error, 1,
                )

            options = frozenset(
                (label.permission_tier, label.error_bound, frozenset(
                    conflict - label.assumptions for conflict in nogoods
                    if conflict & label.assumptions
                ))
                for label in grounded.get(uid, ())
            )
            # The displayed pair is one actual proof, never independent extrema.
            tier, error, _ = min(
                options, key=lambda row: (-row[0], row[1]), default=(None, math.inf, frozenset())
            )
            if node is None:  # Receipt or axiom
                return InterfaceProjection(uid, bool(options), "ROOT", tier, error, 1, options)
            return InterfaceProjection(
                node.interface_fingerprint(), node.guard.evaluate(features) is KleeneValue.TRUE,
                support_class(node.support, features), tier, error, node.version, options,
            )

        return {
            (uid, z): project(uid, tuple(relevant[z]))
            for z, inputs in edges.items() for uid in inputs
        }

    def compute(
        self, edited: Iterable[str], before: _Snapshot, features: dict[str, Any] | None = None,
        *, symptom: str | None = None,
    ) -> BlanketSets:
        """Verify past a changed edge only. Inspect the stopped frontier and co-inputs."""
        after = self.snapshot(features)
        outputs = defaultdict(set)
        inputs = defaultdict(set)
        for uid, z in before.keys() | after.keys():
            outputs[uid].add(z)
            inputs[z].add(uid)
        affected = [edited] if isinstance(edited, str) else edited
        edit = frozenset(self.graph.resolve(uid) for uid in affected)
        verify = set(edit)
        inspect = set(edit)
        pending = list(edit)
        while pending:
            uid = pending.pop()
            inspect.update(inputs[uid])
            inspect.update(outputs[uid])
            for z in outputs[uid] - verify:
                edge = (uid, z)
                if not interface_projection_equivalent(
                    before.get(edge), after.get(edge), self.graph.nodes.get(z)
                ):
                    verify.add(z)
                    pending.append(z)
        if symptom is None:
            causal = edit.union(*(self.graph.causal.blanket(uid) for uid in edit))
        else:
            # A shared artifact may have thousands of other uses. Walk back
            # from this failure to its inputs and their measurement sources,
            # retaining complete historical links in the graph for other uses.
            parents = self.graph.causal.parents(symptom)
            causal = edit.union({symptom}, parents, *(self.graph.causal.parents(p) for p in parents))
        return BlanketSets(edit, frozenset(verify), frozenset(inspect), causal)


@dataclass(frozen=True)
class Diagnosis:
    faults: frozenset[str]
    deltas: dict[frozenset[str], float]
    minimal_repair: frozenset[str] | None
    latent_cause: str | None = None


class BayesianDiagnosisEngine:
    """Local independent fault priors with an observed OR failure."""

    def __init__(self, priors: Mapping[str, float]):
        if any(not 0 <= p <= 1 for p in priors.values()):
            raise ValueError("Fault probabilities must lie in [0, 1]")
        self.priors = dict(priors)

    def posterior(
        self, confirmed: Mapping[str, bool] | None = None, *, failed: bool = True,
    ) -> dict[str, float]:
        """Return posterior fault probabilities in decreasing investigation priority."""
        confirmed = confirmed or {}
        for key, value in confirmed.items():
            if key not in self.priors or value not in (False, True):
                raise ValueError("Expected a binary observation of a modeled fault")
            if self.priors[key] == 1 - value:
                raise ValueError("Inconsistent fault evidence")
        unknown = self.priors.keys() - confirmed.keys()
        explained = any(confirmed.values())
        if not failed and (explained or any(self.priors[k] == 1 for k in unknown)):
            raise ValueError("Confirmed faults contradict an absent OR failure")
        # Once a parent is known faulty, observing F supplies no more information
        # about its spouses. Otherwise condition on at least one remaining fault.
        normalizer = 1.0
        if failed and not explained and all(self.priors[k] < 1 for k in unknown):
            normalizer = -math.expm1(math.fsum(math.log1p(-self.priors[k]) for k in unknown))
            if not normalizer:
                raise ValueError("OR failure has zero probability given this evidence")
        posterior = {
            k: float(confirmed[k]) if k in confirmed else (p / normalizer if failed else 0.0)
            for k, p in self.priors.items()
        }
        return dict(sorted(posterior.items(), key=lambda item: -item[1]))

    def diagnose(
        self,
        faults: Mapping[str, bool],
        repair: Callable[[frozenset[str]], bool | float],
        *,
        causal: CausalProjection | None = None,
        symptom: str | None = None,
    ) -> Diagnosis:
        """Measure repairs from a common baseline and stop at the smallest restoring set.

        Supply measured fault indicators and a replay callback that reports
        recovery under exactly the given interventions, resetting between calls.
        Scores in [0, 1] allow partial improvements. Only 1 indicates recovery.
        """
        if (causal is None) != (symptom is None):
            raise ValueError("Supply both causal projection and symptom for expansion")

        def measure(intervention: frozenset[str]) -> float:
            score = float(repair(intervention))
            if not 0 <= score <= 1:
                raise ValueError("Recovery scores must lie in [0, 1]")
            return score

        if any(value not in (True, False) for value in faults.values()):
            raise ValueError("Fault indicators must be binary")
        positive = frozenset(k for k, present in faults.items() if present)
        candidates = sorted(positive, key=lambda k: (-self.priors.get(k, 0.0), k))
        baseline = measure(frozenset())
        deltas = {frozenset(): 0.0}
        if baseline == 1:
            return Diagnosis(positive, deltas, frozenset())
        for size in range(1, len(candidates) + 1):
            for subset in combinations(candidates, size):
                intervention = frozenset(subset)
                score = measure(intervention)
                deltas[intervention] = score - baseline
                if score == 1:
                    return Diagnosis(positive, deltas, intervention)

        latent = causal.expand(symptom) if causal is not None else None
        return Diagnosis(positive, deltas, None, latent)
