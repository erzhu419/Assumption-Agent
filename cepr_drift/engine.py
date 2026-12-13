"""Public-only online CEPR controller and its symmetric comparison arms."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from functools import partial, wraps
import json
from itertools import chain, combinations
import re

from cepr_drift._agents import (
    _baseline_result as _legacy_result, _rank, _serialize, new_accountant, propose_update,
)
from cepr_drift.accounting import EpisodeAccountant
from cepr_drift.blanket import (
    compute_dependency_blanket, dependency_closure, extract_ast_impact_edges, ignores_extra_keys,
)
from cepr_drift.guard_support import (
    build_support_envelope, classify_three_way_routing, evaluate_guard,
    induce_guard, check_support_all, check_witnessed_support, observable_scope,
)
from cepr_drift.proposers import ProposerBackend
from cepr_drift.sandbox import code_sha256
from cepr_drift.screening import (
    RetentionAnchor, RetentionGateResult, check_feasible_twin_soundness, check_slice_identifiability,
    check_structural_violation_trigger, commit_retention_updates, evaluate_tiered_retention,
)
from cepr_drift.suites import ComponentVerifier, QUEUE_COMPONENT, QUEUE_SOURCE, verification_scope
from cepr_drift.suites.op_plan import get_op_plan_conservative_fallback, get_op_plan_native_components
from cepr_drift.suites.rule_repo import get_rule_repo_conservative_fallback, get_rule_repo_native_components
from cepr_drift.types import (
    DependencyBlanket, EpisodePublicView, HypothesisNode, LogicalGuard, ObservableContext,
    OnlineResult, ProbeReceipt, RoutingDecision, VerifierVerdict, WithdrawalTicket, canonical_sha256,
    VerifierBindingError, challenge_sha256, validate_withdrawal_ticket, verifier_binding_sha256,
)

Nodes = dict[str, list[HypothesisNode]]


@dataclass
class _Graph:
    nodes: Nodes
    # Inseparable superseded rules are retained for audit but cannot decide a collision.
    shadowed: set[str]
    twins: dict[str, tuple[ObservableContext, ...]]

    def copy(self) -> _Graph:
        return _Graph({k: list(v) for k, v in self.nodes.items()}, self.shadowed.copy(), self.twins.copy())

    def live(self) -> Nodes:
        return {key: [n for n in nodes if n.node_id not in self.shadowed]
                for key, nodes in self.nodes.items()}

    def digest(self, seed: Mapping[str, str], support_gate: bool) -> str:
        # Include every input to dispatch, including seed-only components.
        branches = {
            key: [(canonical_sha256(n.code), n.guard.digest(), n.support.digest(), n.priority,
                   n.status, n.created_step, n.coupled_components, n.coupled_bundle_id) for n in nodes if n.status != "revoked_poisoned"]
            for key, nodes in self.live().items()
        }
        return canonical_sha256({
            "seed": seed, "support_gate": support_gate, "branches": branches,
        })


@dataclass(frozen=True)
class _HardObligation:
    """Immutable admission receipt with an append-only dependency footprint."""

    obligation_id: str
    partition: str
    challenge_digest: str
    verifier_version: str
    binding_digest: str
    view: EpisodePublicView
    bundle_digest: str
    observation_digest: str
    support: tuple[tuple[str, str], ...]
    roots: frozenset[str]
    dynamic_edges: set[tuple[str, str]] = field(compare=False, default_factory=set)
    other_edges: set[tuple[str, str]] = field(compare=False, default_factory=set)

    @property
    def touched_components(self):
        return dependency_closure(self.roots, self.dynamic_edges | self.other_edges)

    @property
    def verifier(self):
        return getattr(self.view, _VERIFIERS[self.partition])

    def intact(self):
        try:
            return (self.challenge_digest == _challenge(self.view, self.partition)
                    and self.verifier_version == _version(self.view, self.partition)
                    and self.binding_digest == verifier_binding_sha256(self.verifier))
        except (TypeError, ValueError):
            return False


@dataclass
class _Witness:
    view: EpisodePublicView
    components: dict[str, str]
    anchor: RetentionAnchor
    admittance: VerifierVerdict
    node_ids: dict[str, str]
    obligations: tuple[_HardObligation, ...]


@dataclass
class _FallbackWitness:
    contexts: tuple[ObservableContext, ...]
    components: dict[str, str]
    unchanged: dict[str, str]
    contract: tuple

    def applies(self, current, active, view):
        return (self.components.keys() == current.keys()
                and self.contract == _public_contract(view)
                # Preserve every component protected by either fallback. The
                # policy may differ only where *both* decided to intervene.
                and all(current[k] == code for k, code in self.unchanged.items())
                and all(self.components[k] == code for k, code in current.items()
                        if active.get(k) == code)
                and check_witnessed_support(self.contexts, view.observable_contexts))


def _public_contract(view):
    return (view.suite_name, view.track_name, view.task_spec_text, view.component_interfaces,
            view.sentinel_components, view.ignorable_context_keys)


def _ignores_metadata(view, components, keys):
    # The sentinel and independent queue receive their own inputs.
    entrypoints = tuple((k, sig) for k, sig in view.component_interfaces
                        if k not in view.sentinel_components and k != QUEUE_COMPONENT)
    return ignores_extra_keys(components, entrypoints or view.component_interfaces, keys)


_VERIFIERS = {"training": "public_verifier", "validation": "val_slice_verifier", "twin": "twin_verifier"}


def _context_keys(contexts):
    # The statistical descriptor digest deliberately rounds numeric values.
    # Safety identity instead retains every bit of each observed measurement.
    return tuple((c.schema_signature, c.categorical, tuple((k, v.hex()) for k, v in c.numeric),
                  tuple(sorted(c.keys))) for c in contexts)


def _blocking_matcher(view, components):
    """Match both sides modulo presence-only keys ignored by this bundle.

    A stored veto may carry tags absent from the current request. Project
    only for blocking and replay, keeping the literal keys for clearance.
    """
    dropped = frozenset(k for k in view.ignorable_context_keys
                        if _ignores_metadata(view, components, {k}))

    def project(key):
        if key is None or not dropped:
            return key
        schema, categorical, numeric, keys = key
        measured = {k for k, _ in (*categorical, *numeric)}
        return schema, categorical, numeric, tuple(k for k in keys if k in measured or k not in dropped)

    incoming = _context_keys((*view.observable_contexts, *view.twin_contexts))
    scopes = {project(key) for key in incoming} or {None}
    return lambda key: project(key) in scopes


def _version(view, partition):
    declared = dict(view.verifier_versions).get(partition)
    if declared is not None:
        return declared
    version = getattr(getattr(view, _VERIFIERS[partition]), "verifier_version", "")
    if version is None:
        return ""
    if not isinstance(version, str):
        raise ValueError("A public verifier version must be a string")
    return version


def _context_rows(contexts):
    # The receipt schema uses JSON arrays for fixed fields and case batches.
    # Preserve the actual types *inside* each challenge row.
    return [[schema, list(map(list, cat)), list(map(list, num)), list(keys)]
            for schema, cat, num, keys in _context_keys(contexts)]


def _challenge(view, partition):
    cases = {"training": view.public_train_cases, "validation": view.public_val_slices,
             "twin": view.feasible_twin_cases}[partition]
    twins = _context_rows(view.twin_contexts) if partition == "twin" else []
    return challenge_sha256([partition, _context_rows(view.observable_contexts), list(cases), twins])


def _obligation_basis(view):
    suite, track, spec, interfaces, sentinels, ignored = _public_contract(view)
    return challenge_sha256([
        suite, track, spec, list(map(list, interfaces)), sorted(sentinels), sorted(ignored),
        list(view.public_train_cases), _context_rows(view.observable_contexts),
        list(view.public_val_slices), list(view.feasible_twin_cases), _context_rows(view.twin_contexts),
        {partition: _version(view, partition) for partition in _VERIFIERS},
    ])


def _coalition_edges(graph):
    return {(key, partner) for key, nodes in graph.nodes.items() for n in nodes
            for partner in n.coupled_components if key != partner}


def _blanket(view: EpisodePublicView, components: Mapping[str, str], verdict: VerifierVerdict,
             local: bool) -> DependencyBlanket:
    static = extract_ast_impact_edges(components)
    dynamic = verdict.dynamic_edges
    if local:
        # A mismatch at a consumer can originate in any of its providers. Then
        # recheck *all* consumers of these suspects, including sibling consumers.
        symptoms = {s.partition(":")[0] for s in verdict.failure_signatures} & components.keys()
        upstream = compute_dependency_blanket(
            symptoms, components, [(v, u) for u, v in (*static, *dynamic)]
        ).reachable_components
        # Physical simulators may identify a constraint (e.g. machine capacity)
        # instead of a source symbol. Start at the actually observed participants.
        participants = {k for edge in dynamic for k in edge}
        touched = upstream or participants or components.keys()
    else:
        touched = components.keys()
    return compute_dependency_blanket(touched, components, static, dynamic, view.sentinel_components)


def _unique(contexts: Iterable[ObservableContext]) -> tuple[ObservableContext, ...]:
    return tuple(dict.fromkeys(contexts))


class HegelCEPREngine:
    """One continual track. Only verified updates may mutate its dispatch graph."""

    def __init_subclass__(cls, **kwargs):
        """Bind the original field scope even when an adapter bypasses super()."""
        super().__init_subclass__(**kwargs)
        adapter = cls.run_episode
        if adapter is HegelCEPREngine.run_episode:
            return

        @wraps(adapter)
        def run_episode(self, public_view, proposer):
            self._begin_episode(public_view)
            try:
                result = adapter(self, public_view, proposer)
                return self._authorize(public_view, result)
            finally:
                self._exit_view = None

        cls.run_episode = run_episode

    def __init__(
        self, arm_name: str = "hegel_cepr", *,
        enable_support_gate: bool = True,
        enable_aufhebung_preserve: bool = True,
        enable_blanket_cutoff: bool = True,
        enable_perturbation_screen: bool = True,
        enable_revocable_retention: bool = True,
    ) -> None:
        self.arm_name = arm_name
        self.enable_support_gate = enable_support_gate
        self.enable_aufhebung_preserve = enable_aufhebung_preserve
        self.enable_blanket_cutoff = enable_blanket_cutoff
        self.enable_perturbation_screen = enable_perturbation_screen
        self.enable_revocable_retention = enable_revocable_retention
        self._graph = _Graph({}, set(), {})
        self._seed: dict[str, str] = {}
        self._history: list[_Witness] = []
        self._soft_anchors: dict[str, RetentionAnchor] = {}
        self.hard_obligations: list[_HardObligation] = []
        self._fallback_witnesses: list[_FallbackWitness] = []
        self._hard_refutations: set[tuple] = set()
        self._unversioned_checks = []
        self._binding_error: VerifierVerdict | None = None
        self._unavailable_bundles: dict[str, VerifierVerdict] = {}
        self._new_refutations: set[tuple] = set()
        self._covered: set[tuple] = set()
        self._deployment_proofs: dict[str, dict[str, str]] = {}
        self._exit_view: EpisodePublicView | None = None
        self._admission_edges: set[tuple[str, str]] = set()
        self._verified_before: tuple[Mapping[str, str], ...] = ()
        self.receipt_store: dict[str, ProbeReceipt] = {}
        self.receipt_node_provenance = {}
        self.withdrawal_tickets: list[WithdrawalTicket] = []
        self.last_blanket: DependencyBlanket | None = None
        self._recent_signatures: tuple[str, ...] = ()

    @property
    def anchors(self) -> list[RetentionAnchor]:
        return list(self._soft_anchors.values())

    @property
    def nodes_by_component(self) -> Nodes:
        return self._graph.nodes

    def _route(self, graph: _Graph, contexts: Sequence[ObservableContext]
               ) -> tuple[RoutingDecision, dict[str, str], dict[str, HypothesisNode]]:
        decision, nodes, _ = classify_three_way_routing(
            graph.live(), contexts, enable_support_gate=self.enable_support_gate
        )
        return decision, {**self._seed, **{k: n.code for k, n in nodes.items()}}, nodes

    def _begin_episode(self, view):
        self._exit_view = view
        self._binding_error = None
        self._unavailable_bundles.clear()
        self._new_refutations.clear()
        self._covered.clear()
        self._deployment_proofs.clear()
        self._admission_edges.clear()

    def _record_check(self, view, checked, verdict, partition="training", *, role=None,
                      obligation=None):
        """Record actual executions. Success is provisional until this draft commits."""
        if obligation is None:
            self._admission_edges.update(verdict.dynamic_edges)
        else:
            obligation.dynamic_edges.update(verdict.dynamic_edges)
            obligation.other_edges.update(extract_ast_impact_edges(checked))
        if _unavailable(verdict):
            self._unavailable_bundles[canonical_sha256(checked)] = verdict
            return verdict
        failed = not verdict.safety_verified
        if not failed and (not self._hard_refutations or not verdict.completed):
            return verdict
        digest, contract = canonical_sha256(checked), _public_contract(view)
        contexts = view.observable_contexts
        if partition == "twin":
            contexts += view.twin_contexts
        scope = role or partition
        version = _version(view, partition)
        if not version and obligation is None:
            # Unversioned callbacks can only vouch for their own earlier checks.
            # Keep strong references and compare by identity, even for unhashable callables.
            verify = getattr(view, _VERIFIERS[partition])
            for index, known in enumerate(self._unversioned_checks):
                if verify is known:
                    version = index
                    break
            else:
                if not failed:
                    return verdict
                version = len(self._unversioned_checks)
                self._unversioned_checks.append(verify)
        challenge = obligation.challenge_digest if obligation else _challenge(view, partition)
        if scope in ("historical", "fallback"):
            challenge = challenge_sha256([challenge, _context_keys(contexts), view.public_train_cases,
                                          obligation.obligation_id if obligation else None])
        versions = [version]
        if not failed and obligation is None:
            versions.extend(old for part, old in view.supersedes_verifier_versions if part == partition)
        keys = {(digest, contract, ctx, scope, (partition, revision, challenge))
                for ctx in _context_keys(contexts) or (None,) for revision in versions}
        if failed:
            self._hard_refutations.update(keys)
            self._new_refutations.update(keys)
        elif view.public_train_cases:
            self._covered.update(keys & self._hard_refutations)
        return verdict

    def _field_extras(self, view):
        known = {k for ns in self._graph.nodes.values() for n in ns for k in n.support.seen_keys}
        return frozenset(k for c in view.observable_contexts for k in c.keys if k not in known)

    def _refuted(self, view, components, *, committing=False):
        if not self._hard_refutations:
            return False
        digest, contract = canonical_sha256(components), _public_contract(view)
        matches = _blocking_matcher(view, components)
        return any(key[0] == digest and key[1] == contract and matches(key[2])
                   and not (committing and key in self._covered and key not in self._new_refutations)
                   for key in self._hard_refutations)

    def _field_route(self, view: EpisodePublicView, original):
        """Authorize field use of a complete bundle against its own public witnesses."""
        contexts = view.observable_contexts
        decision, active, nodes = original
        if self._refuted(view, active):
            return "REFUTED", original[1], original[2]
        if decision != "IN_SUPPORT":
            # An additive, presence-only descriptor can be irrelevant to a closed
            # reader. Keep every measured feature and every previously seen key.
            extras = self._field_extras(view)
            # AST invariance only proves that the program ignores the key.
            # A new obligation can be precisely what that program misses.
            if (not extras or not extras <= view.ignorable_context_keys
                    or any(k in extras for c in contexts for k, _ in (*c.categorical, *c.numeric))):
                return original
            contexts = tuple(replace(c, keys=c.keys - extras) for c in contexts)
            decision, active, nodes = self._route(self._graph, contexts)
            if self._refuted(view, active):
                return "REFUTED", original[1], original[2]
            if decision != "IN_SUPPORT":
                return original
            if not _ignores_metadata(view, active, extras):
                return original

        witnesses = []
        for w in self._history:
            if (w.components == active and w.admittance.completed and not w.anchor.revoked
                    and _public_contract(w.view) == _public_contract(view)):
                witnesses.extend(w.view.observable_contexts)
                if self.enable_perturbation_screen and w.view.twin_verifier:
                    witnesses.extend(w.view.twin_contexts)
        if check_witnessed_support(witnesses, contexts):
            return decision, active, nodes
        return "OUT_OF_SUPPORT", original[1], original[2]

    def _scope(self, graph: _Graph, component: str, code: str, view: EpisodePublicView,
               cut: tuple[str, ...], refine: bool, bundle_id: str) -> None:
        nodes = graph.nodes.setdefault(component, [])
        live = [n for n in nodes if n.node_id not in graph.shadowed and n.status != "revoked_poisoned"]
        contexts = view.observable_contexts
        twins = view.twin_contexts if self.enable_perturbation_screen else ()
        matching = next((n for n in live if n.code == code and (component not in cut or n.coupled_bundle_id == bundle_id)), None)
        if matching:
            node_id = matching.node_id
            contexts = _unique((*matching.witness_contexts, *contexts))
        else:
            node_id = canonical_sha256([component, code, view.input_digest(), len(nodes),
                                        [n.node_id for n in live]])
        graph.twins[node_id] = _unique((*graph.twins.get(node_id, ()), *twins))
        verified = _unique((*contexts, *graph.twins[node_id]))
        new = HypothesisNode(
            node_id, component, code, code_sha256(code), LogicalGuard(),
            build_support_envelope(verified), created_step=matching.created_step if matching else view.step_idx,
            priority=len(self._history), parent_id=matching.parent_id if matching else (live[-1].node_id if live else None),
            coupled_components=cut if component in cut else (matching.coupled_components if matching else ()),
            coupled_bundle_id=bundle_id if component in cut else (matching.coupled_bundle_id if matching else ""),
            witness_contexts=contexts, conflict_batches=matching.conflict_batches if matching else (),
        )
        if not self.enable_aufhebung_preserve:
            graph.nodes[component] = [new]
            return

        # When both scopes overlap even after accounting for feasible twins,
        # an arbitrary numeric cutoff would silently route a contradicted rule.
        for prior in live:
            if prior.node_id == node_id:
                continue
            old = _unique((*prior.witness_contexts, *graph.twins.get(prior.node_id, ())))
            old_guard = induce_guard(old, verified)
            new_guard = induce_guard(verified, old)
            if (any(evaluate_guard(old_guard, c) for c in verified)
                    or any(evaluate_guard(new_guard, c) for c in old)):
                graph.shadowed.add(prior.node_id)

        alternatives = [n for n in live if n.node_id != node_id and n.node_id not in graph.shadowed]
        alternatives.append(new)
        scoped = {}
        for n in alternatives:
            positives = n.witness_contexts
            negatives = [c for other in alternatives if n != other for c in other.witness_contexts]
            if refine:
                positives = _unique((*positives, *graph.twins[n.node_id]))
                negatives.extend(c for other in alternatives if n != other for c in graph.twins[other.node_id])
            scoped[n.node_id] = replace(
                n, guard=induce_guard(positives, negatives),
                status="active" if n.node_id == node_id else "demoted_limiting_case",
            )
        graph.nodes[component] = [
            scoped.get(n.node_id, replace(n, status="demoted_limiting_case") if n.status == "active" else n)
            for n in nodes if n.node_id != node_id
        ] + [scoped[node_id]]

    def _project(self, view: EpisodePublicView, candidate: Mapping[str, str], targets: frozenset[str],
                 cut: tuple[str, ...], refine: bool) -> _Graph:
        graph = self._graph.copy()
        bundle_id = canonical_sha256([(k, candidate[k]) for k in sorted(cut)]) if cut else ""
        for key in sorted(targets):
            if key in view.sentinel_components | {QUEUE_COMPONENT} and candidate[key] == self._seed[key]:
                continue
            self._scope(graph, key, candidate[key], view, cut, refine, bundle_id)
        return graph

    def _screen(self, view, graph, candidate, active):
        if not self.enable_perturbation_screen:
            return {}

        # The slice comparison also executes the incumbent as its baseline.
        def validate(components):
            return self._record_check(view, components, view.val_slice_verifier(components), "validation")

        val = check_slice_identifiability(candidate, active, validate if view.val_slice_verifier else None)
        if not val.passed or (val.val_verdict and not val.val_verdict.completed):
            return _diagnostic("validation", val.val_verdict, val.reason)
        if view.twin_verifier:
            deployed = [self._route(graph, (ctx,)) for ctx in view.twin_contexts]
            if any(decision != "IN_SUPPORT" for decision, _, _ in deployed):
                return {"source": "guard", "reason": "feasible witness routed outside support"}
            for _, routed, _ in deployed:
                if routed != candidate:
                    witness = self._record_check(view, routed, view.twin_verifier(routed), "twin")
                    if not witness.completed:
                        return _diagnostic("twin", witness)
            executed = self._record_check(view, candidate, view.twin_verifier(candidate), "twin")
            if not executed.completed:
                return _diagnostic("twin", executed)
        reason = self._guard_screen(graph)
        return {"source": "guard", "reason": reason} if reason else {}

    @staticmethod
    def _guard_screen(graph: _Graph) -> str:
        for nodes in graph.live().values():
            for n in nodes:
                if n.status == "revoked_poisoned":
                    continue
                twins = check_feasible_twin_soundness(
                    lambda c: evaluate_guard(n.guard, c) and check_support_all(n.support, [c]).in_support,
                    graph.twins[n.node_id]
                )
                if not twins.passed:
                    return twins.reason
        return ""

    def _historical_check(self, obligation, bundle, targets=None):
        """Only a scoped suite verifier can certify omission of independent modules."""
        verify = obligation.verifier
        scope = None
        if self.enable_blanket_cutoff and targets is not None and isinstance(verify, ComponentVerifier):
            scope = dependency_closure(targets, chain(obligation.dynamic_edges, obligation.other_edges,
                                                     extract_ast_impact_edges(bundle)))
        while True:
            result = None
            if obligation.intact():
                with verification_scope(scope, historical=True):
                    result = verify(bundle)
            if result is None or not obligation.intact():
                result = VerifierVerdict(False, (), 0., False, (), "Historical challenge changed",
                                         is_infra_error=True)
            self._record_check(obligation.view, bundle, result, obligation.partition,
                               role="historical", obligation=obligation)
            if scope is None or not result.safety_verified:
                break
            expanded = dependency_closure(scope, obligation.dynamic_edges | obligation.other_edges)
            if expanded == scope:
                break
            scope = expanded
        anchor = self._soft_anchors[obligation.observation_digest]
        anchor.touched_components |= obligation.touched_components & (bundle.keys() - obligation.view.sentinel_components)
        return result

    def _replay(self, obligations, bundle, targets=None):
        """Replay every partition, including those added on duplicate inputs."""
        results = [self._historical_check(o, bundle, targets) for o in obligations]
        return _combined_safety(results)[0]

    def _historical_routes(self, graph, contexts, routes):
        """The aggregate dispatch and each individual dispatch can disagree."""
        batches = [contexts]
        if len(contexts) > 1:
            batches.extend((ctx,) for ctx in contexts)
        bundles = []
        for batch in batches:
            if batch not in routes:
                routes[batch] = self._route(graph, batch)[1]
            if routes[batch] not in bundles:
                bundles.append(routes[batch])
        return bundles

    def _check_route(self, witness, routed, targets, coalitions):
        changes = targets.union(k for k in routed if routed[k] != witness.components.get(k))
        static = extract_ast_impact_edges(routed)
        for obligation in witness.obligations:
            obligation.other_edges.update(coalitions)
            obligation.other_edges.update(static)
        # Opaque callbacks carry no proof of independence. Even a successful
        # trace on a previous execution cannot supply that proof by itself.
        if (self.enable_blanket_cutoff and not self._refuted(witness.view, routed)
                and all(o.roots and o.roots <= routed.keys()
                        and o.roots == getattr(o.verifier, "dependency_components", None)
                        and o.touched_components.isdisjoint(changes) and o.intact()
                        for o in witness.obligations)):
            return witness.admittance
        return self._replay(witness.obligations, routed, changes)

    def _retention(self, graph: _Graph, view: EpisodePublicView, targets: frozenset[str],
                   candidate: Mapping[str, str]) -> RetentionGateResult:
        # A proof can be reused by the exit only for this exact proposal.
        self._deployment_proofs.clear()
        corroborated = set()
        anchor_routes = {}
        checked = {}
        coalitions = _coalition_edges(graph)

        def scope(contexts):
            return {(c.schema_signature, c.categorical) for c in contexts}

        current_scope = scope(view.observable_contexts)
        for witness in self._history:
            anchor = witness.anchor
            contexts = witness.view.observable_contexts
            routes = self._historical_routes(graph, contexts, anchor_routes)
            for index, routed in enumerate(routes):
                result = self._check_route(witness, routed, targets, coalitions)
                if not result.safety_verified:
                    reason = ("anchor_verification_unavailable" if _unavailable(result)
                              else "hard_safety_anchor_regression")
                    return RetentionGateResult(False, reason, result.hard_violations, 0.,
                                               (), (), (), len(anchor_routes))
                if routed == candidate:
                    for obligation in witness.obligations:
                        self._deployment_proofs[obligation.obligation_id] = dict(routed)
                if index == 0:
                    aggregate = result
            if anchor.anchor_id in checked:
                continue
            checked[anchor.anchor_id] = aggregate
            # The same replacement must actually govern both contexts, and the
            # former executable itself must fail the new independent public batch.
            if (anchor.retain_soft and not anchor.revoked and routes[0] == candidate
                    and scope(anchor.contexts) == current_scope and witness.components != candidate):
                with verification_scope(targets if self.enable_blanket_cutoff else None):
                    challenge = self._record_check(view, witness.components, view.public_verifier(witness.components))
                if _unavailable(challenge):
                    return RetentionGateResult(False, "anchor_verification_unavailable", (), 0.,
                                               (), (), (), len(anchor_routes))
                if not challenge.passed and not challenge.safe_abstention and not challenge.abstained_cases:
                    corroborated.add(anchor.anchor_id)
        gate = evaluate_tiered_retention(
            lambda contexts: anchor_routes[tuple(contexts)], self.anchors, view.step_idx,
            enable_revocable_retention=self.enable_revocable_retention,
            corroborated_anchor_ids=frozenset(corroborated), checked_verdicts=checked,
            batch_digest=view.input_digest(),
            observation_digests=view.observation_digests(),
        )
        if not gate.passed or not gate.newly_revoked_node_ids:
            return self._retained_twin_routes(graph, gate, targets)
        # Verify the dispatch that will actually survive revocation before
        # committing evidence or issuing receipts for this graph.
        retiring = set(gate.newly_revoked_node_ids)
        for key, nodes in graph.nodes.items():
            graph.nodes[key] = [replace(n, status="revoked_poisoned") if n.node_id in retiring else n
                                for n in nodes]
        if self._route(graph, view.observable_contexts)[:2] != ("IN_SUPPORT", candidate):
            return replace(gate, passed=False, reason="revocation_would_retire_current_solution")
        surviving_routes = {}
        for witness in self._history:
            anchor = witness.anchor
            contexts = witness.view.observable_contexts
            routes = self._historical_routes(graph, contexts, surviving_routes)
            for surviving in routes:
                if surviving == anchor_routes[contexts]:
                    continue
                check = self._replay(witness.obligations, surviving)
                retain_soft = (anchor.retain_soft and not anchor.revoked
                               and surviving == routes[0]
                               and anchor.anchor_id not in gate.newly_revoked_anchor_ids)
                if _unavailable(check):
                    return replace(gate, passed=False, reason="anchor_verification_unavailable")
                if not check.safety_verified or (retain_soft and not check.passed):
                    return replace(gate, passed=False, reason="post_revocation_anchor_regression")
        if self.enable_perturbation_screen and view.twin_verifier:
            for ctx in view.twin_contexts:
                decision, surviving, _ = self._route(graph, (ctx,))
                if decision != "IN_SUPPORT":
                    return replace(gate, passed=False, reason="post_revocation_twin_regression")
                if surviving != candidate:
                    with verification_scope(None):
                        check = self._record_check(view, surviving, view.twin_verifier(surviving), "twin")
                    if not check.completed:
                        return replace(gate, passed=False, reason="post_revocation_twin_regression")
        return self._retained_twin_routes(graph, gate, targets)

    def _retained_twin_routes(self, graph, gate, targets):
        """Check distinct deployed bundles beyond the one checked by each anchor."""
        if not self.enable_perturbation_screen or not gate.passed:
            return gate
        routes = {}
        for witness in self._history:
            view = witness.view
            if not view.twin_verifier or not view.twin_contexts:
                continue
            checked = self._historical_routes(graph, view.observable_contexts, routes)
            obligation = next(o for o in witness.obligations if o.partition == "twin")
            for bundle in self._historical_routes(graph, view.twin_contexts, routes):
                if bundle in checked:
                    continue
                result = self._historical_check(obligation, bundle)
                if not result.safety_verified:
                    reason = ("anchor_verification_unavailable" if _unavailable(result)
                              else "hard_safety_twin_route_regression")
                    return replace(gate, passed=False, reason=reason)
        return gate

    def _withdraw(self, graph: _Graph, view: EpisodePublicView, prior: dict[str, str],
                  cut: tuple[str, ...], verdict: VerifierVerdict
                  ) -> tuple[WithdrawalTicket, dict[str, ProbeReceipt]] | None:
        """Challenge a previously verified cut on two distinct public batches."""
        failure = self._record_check(view, prior, view.public_verifier(prior))
        if failure.passed or _unavailable(failure):
            return None
        prior_nodes = {k: n.node_id for k, n in self._route(self._graph, view.observable_contexts)[2].items()}
        cut = tuple(sorted(cut))
        provenance = {}

        def receipt(components, nodes, batch, result, step):
            hashes = {k: code_sha256(components[k]) for k in cut}
            node_ids = {k: nodes.get(k, "seed:" + k) for k in cut}
            node_id = canonical_sha256([node_ids, hashes])
            digest = canonical_sha256(components)
            snapshot = provenance.setdefault(node_id, {"component_node_ids": node_ids, "component_digests": hashes,
                                                       "bundles": {}})
            snapshot["bundles"][digest] = dict(components)
            return ProbeReceipt.create(node_id, digest, batch.input_digest(), result, step, hashes, node_ids)

        for witness in reversed(self._history):
            old_view = witness.view
            if witness.anchor.revoked or old_view.input_digest() == view.input_digest():
                continue
            preserved_route, preserved, old_nodes = self._route(graph, old_view.observable_contexts)
            if preserved_route != "IN_SUPPORT":
                continue
            if any(preserved[k] != prior[k] or witness.components[k] != prior[k] for k in cut):
                continue
            # The prior receipt describes the program actually checked at the historical step.
            if prior != witness.components:
                continue
            new = self._route(graph, view.observable_contexts)
            preserved_check = self._historical_check(witness.obligations[0], preserved, cut)
            receipts = [
                receipt(prior, witness.node_ids, old_view, witness.admittance, old_view.step_idx),
                receipt(preserved, {k: n.node_id for k, n in old_nodes.items()}, old_view, preserved_check, view.step_idx),
                receipt(prior, prior_nodes, view, failure, view.step_idx),
                receipt(new[1], {k: n.node_id for k, n in new[2].items()}, view, verdict, view.step_idx),
            ]
            store = {r.receipt_id: r for r in receipts}
            ticket = WithdrawalTicket.create(cut, *(r.receipt_id for r in receipts), view.step_idx)
            if validate_withdrawal_ticket(ticket, store, node_provenance=provenance)[0]:
                for key, snapshot in provenance.items():
                    saved = self.receipt_node_provenance.setdefault(key, snapshot)
                    saved["bundles"].update(snapshot["bundles"])
                return ticket, store
        return None

    def _commit(self, graph: _Graph, view: EpisodePublicView, candidate: dict[str, str],
                targets: frozenset[str], verdict: VerifierVerdict, gate: RetentionGateResult) -> bool:
        if (not gate.passed or not verdict.completed or not view.public_train_cases
                or (self._unavailable_bundles and canonical_sha256(candidate) in self._unavailable_bundles)
                or self._refuted(view, candidate, committing=True)):
            return False
        if not self._check_deployment(view, candidate, verdict, committing=True).safety_verified:
            return False
        # Own the challenge containers independently of the public view or a
        # caller's read-only view proxy. Validate the identity before mutation.
        try:
            view = EpisodePublicView(_admitting=True, **{
                f.name: getattr(view, f.name) for f in fields(EpisodePublicView)
            })
            bindings = {part: verifier_binding_sha256(getattr(view, name))
                        for part, name in _VERIFIERS.items() if getattr(view, name)
                        and (part != "twin" or self.enable_perturbation_screen)}
        except VerifierBindingError:
            self._binding_error = VerifierVerdict(
                False, (), 0., False, (), "Unverifiable challenge binding", is_infra_error=True)
            return False
        basis, bundle_digest = _obligation_basis(view), canonical_sha256(candidate)
        before = {n.node_id for nodes in self._graph.nodes.values() for n in nodes}
        digest = view.input_digest()
        commit_retention_updates(self.anchors, graph.nodes, gate, view.step_idx,
                                 batch_digest=digest, observation_digests=view.observation_digests())
        owners = tuple(n.node_id for ns in graph.nodes.values() for n in ns if n.node_id not in before)
        selected = self._route(graph, view.observable_contexts)[2]
        nodes = {k: n.node_id for k, n in selected.items()}
        edges = set(extract_ast_impact_edges(candidate)) | _coalition_edges(graph)
        edges.update(extract_ast_impact_edges(self._route(self._graph, view.observable_contexts)[1]))
        dynamic = self._admission_edges.union(verdict.dynamic_edges)
        obligations = []
        for partition, name in _VERIFIERS.items():
            verify = getattr(view, name)
            if not verify or (partition == "twin" and not self.enable_perturbation_screen):
                continue
            roots = getattr(verify, "dependency_components", None) or targets
            obligation = _HardObligation(
                obligation_id=challenge_sha256([basis, partition, len(self._history)]),
                partition=partition, challenge_digest=_challenge(view, partition),
                binding_digest=bindings[partition],
                verifier_version=_version(view, partition), view=view, bundle_digest=bundle_digest,
                observation_digest=digest, support=tuple(sorted(nodes.items())), roots=frozenset(roots),
                dynamic_edges=dynamic, other_edges=edges,
            )
            obligations.append(obligation)
            self._deployment_proofs[obligation.obligation_id] = dict(candidate)
        # A duplicate admission can add hard checks or support another bundle.
        # Its soft claim still uses exactly one independent observation.
        touched = dependency_closure(targets, edges | dynamic) & (candidate.keys() - view.sentinel_components)
        anchor = self._soft_anchors.get(digest)
        if anchor is None:
            anchor = RetentionAnchor(
                digest, view.step_idx, view.observable_contexts, partial(self._replay, tuple(obligations)),
                verdict.soft_score, owners, frozenset(touched), retain_soft=bool(self._history),
            )
            self._soft_anchors[digest] = anchor
        else:
            anchor.touched_components |= touched
        self.hard_obligations.extend(obligations)
        self._history.append(_Witness(view, dict(candidate), anchor, verdict, nodes, tuple(obligations)))
        self._graph = graph
        if view.public_train_cases:
            self._hard_refutations.difference_update(
                key for key in self._covered - self._new_refutations if key[0] == bundle_digest)
        return True

    def _result(self, components: Mapping[str, str], verdict: VerifierVerdict, decision: RoutingDecision,
                account: EpisodeAccountant, *, action: str = "retained_reuse", withdrawals: int = 0) -> OnlineResult:
        if not components or action == "abstain":
            components = {}
            action = "abstain"
            verdict = replace(verdict, passed=False, soft_score=0.)
        elif self._exit_view is None:
            raise RuntimeError("An executable result requires an episode scope")
        else:
            verdict = self._check_deployment(self._exit_view, components, verdict)
            if not verdict.safety_verified:
                self._reject_fallback(components)
        statuses = [n.status for ns in self._graph.nodes.values() for n in ns]
        result = OnlineResult(
            dict(components), decision, verdict, action in _FALLBACK_ACTIONS, statuses.count("active"),
            statuses.count("demoted_limiting_case"), statuses.count("revoked_poisoned"), withdrawals,
            account.finalize(zero_llm_closed=account.llm_calls == 0 and verdict.passed),
            chosen_action=action, previously_verified_artifact=components in self._verified_before,
        )
        return self._authorize(self._exit_view, result, checked=True)

    def _authorize(self, view, result, *, checked=False):
        """Single executable exit, including recovery and opt-in adapters."""
        if not result.components:
            return result
        if not result.public_verdict.safety_verified and not self._refuted(view, result.components):
            role = "fallback" if result.chosen_action in _FALLBACK_ACTIONS else None
            self._record_check(view, result.components, result.public_verdict, role=role)
        if not checked:
            verdict = self._check_deployment(view, result.components, result.public_verdict)
            result = replace(result, public_verdict=verdict)
        unavailable = self._binding_error
        if not unavailable and self._unavailable_bundles:
            unavailable = self._unavailable_bundles.get(canonical_sha256(result.components))
        if (not unavailable and result.execution_authorized and result.chosen_action != "abstain"
                and result.public_verdict.safety_verified and not self._refuted(view, result.components)):
            return result
        verdict = replace(unavailable or result.public_verdict, passed=False, soft_score=0.,
                          trace_summary="Execution withheld by the hard-safety gate")
        return replace(result, components={}, routing_decision="REFUTED", public_verdict=verdict,
                       used_fallback_or_probe=True, chosen_action="abstain", execution_authorized=False,
                       previously_verified_artifact=False, cost_entry=replace(result.cost_entry, zero_llm_closed=False))

    def _check_deployment(self, view, bundle, verdict, *, committing=False):
        """Certify the actual outgoing bundle, even when it differs from every projected route."""
        if not verdict.safety_verified:
            return verdict
        if self._refuted(view, bundle, committing=committing):
            return replace(verdict, hard_safe=False, passed=False, soft_score=0., safe_abstention=False,
                           trace_summary="Unresolved hard-safety refutation")
        matches = _blocking_matcher(view, bundle)
        results = [verdict]
        for witness in self._history:
            old = witness.view
            if _public_contract(old) != _public_contract(view):
                continue
            match = any(matches(key) for key in _context_keys(old.observable_contexts) or (None,))
            twin_match = not match and any(matches(key) for key in _context_keys(old.twin_contexts))
            for obligation in witness.obligations:
                if not match and not (obligation.partition == "twin" and twin_match):
                    continue
                key = obligation.obligation_id
                if self._deployment_proofs.get(key) == bundle and obligation.intact():
                    continue
                result = self._historical_check(obligation, bundle)
                results.append(result)
                if result.safety_verified:
                    self._deployment_proofs[key] = dict(bundle)
        return _combined_safety(results)[0] if len(results) > 1 else verdict

    def _forget_fallbacks(self, view):
        if view.public_train_cases and self._fallback_witnesses:
            scopes = {observable_scope(ctx) for ctx in (*view.observable_contexts, *view.twin_contexts)}
            self._fallback_witnesses = [
                witness for witness in self._fallback_witnesses
                if all(observable_scope(ctx) not in scopes for ctx in witness.contexts)
            ]

    def _reject_fallback(self, components):
        self._fallback_witnesses = [
            w for w in self._fallback_witnesses if w.components != components
        ]

    def _fallback(self, view, active, account, decision, cause=None):
        if self._binding_error:
            return self._result({}, self._binding_error, "REFUTED", account, action="abstain")
        safe, action = _temporary_fallback(view, active)
        if self._unavailable_bundles:
            unavailable = self._unavailable_bundles.get(canonical_sha256(safe))
            if unavailable:
                return self._result({}, unavailable, decision, account, action="abstain")
        if action == "abstain" and safe:
            action = "conservative_fallback"
        record = partial(self._record_check, role="fallback")
        unprobed = not view.probe_interface or view.probe_interface.probes_used == 0
        transferable = self.enable_perturbation_screen and action == "conservative_fallback" and unprobed
        with verification_scope():
            verdict, usable = _check_fallback_safety(
                view, safe, screen_twins=self.enable_perturbation_screen, record=record)
            if not verdict.safety_verified:
                self._reject_fallback(safe)
                # An empty artifact cannot be executed or scored as a safe completion.
                return self._result({}, replace(verdict, passed=False, soft_score=0.,
                                    trace_summary=f"Fallback vetoed. {verdict.trace_summary}"),
                                    decision, account, action="abstain")
            if self._refuted(view, safe):
                return self._result({}, replace(verdict, passed=False, soft_score=0.,
                                    trace_summary="Fallback has an unresolved hard-safety refutation"),
                                    "REFUTED", account, action="abstain")
            if transferable and usable:
                if (view.public_train_cases and view.public_val_slices and view.val_slice_verifier
                        and view.feasible_twin_cases and view.twin_verifier and view.observable_contexts):
                    contexts = _unique((*view.observable_contexts, *view.twin_contexts))
                    unchanged = {k: code for k, code in safe.items() if active.get(k) == code}
                    self._fallback_witnesses.append(_FallbackWitness(
                        contexts, dict(safe), unchanged, _public_contract(view)))
                elif (not verdict.passed and not view.public_train_cases
                      and not view.public_val_slices and not view.feasible_twin_cases):
                    for witness in reversed(self._fallback_witnesses):
                        if witness.applies(safe, active, view) and not self._refuted(view, witness.components):
                            checked, usable = _check_fallback_safety(view, witness.components, record=record)
                            if usable:
                                safe = witness.components
                                verdict = replace(checked, trace_summary=(
                                    f"Fallback previously checked for hard safety in this context. {checked.trace_summary}"))
                            else:
                                self._reject_fallback(witness.components)
                            break
        if cause:
            verdict = replace(verdict, trace_summary=f"{cause}. Fallback check: {verdict.trace_summary}")
        return self._result(safe, verdict, decision, account, action=action)

    def run_episode(self, public_view: EpisodePublicView, proposer: ProposerBackend) -> OnlineResult:
        self._begin_episode(public_view)
        try:
            return self._run_episode(public_view, proposer)
        finally:
            self._exit_view = None

    def _run_episode(self, view, proposer):
        self._forget_fallbacks(view)
        account = new_accountant(self.arm_name, view)
        self._verified_before = tuple(w.components for w in self._history if w.admittance.passed and not w.anchor.revoked)
        if not self._seed:
            self._seed = dict(view.seed_components)
        if ((view.public_val_slices and not view.val_slice_verifier)
                or (self.enable_perturbation_screen and (view.feasible_twin_cases or view.twin_contexts)
                    and not view.twin_verifier)):
            missing = VerifierVerdict(False, (), 0., False, (), "Declared verifier unavailable",
                                      is_infra_error=True)
            return self._result({}, missing, "REFUTED", account, action="abstain")
        route = self._route(self._graph, view.observable_contexts)
        if self.enable_support_gate and not view.public_train_cases and self._history:
            route = self._field_route(view, route)
        decision, active, selected = route
        observed = self._record_check(view, active, view.public_verifier(active))
        if _unavailable(observed):
            return self._result({}, observed, decision, account, action="abstain")
        if not view.public_train_cases:
            # Explicit hard failures also veto promotion in the optimistic
            # support ablation. Novelty by itself still has no such effect.
            if self._refuted(view, active):
                return self._fallback(view, active, account, "REFUTED")
            if not self._history:
                if self.enable_support_gate:
                    return self._fallback(view, active, account, "OUT_OF_SUPPORT", "No verified field policy")
                observed, usable = _check_fallback_safety(
                    view, active, training=observed, screen_twins=self.enable_perturbation_screen,
                    record=self._record_check)
                if not usable:
                    return self._fallback(view, active, account, "REFUTED")
                return self._result(active, replace(observed, passed=False, soft_score=0.,
                                    trace_summary="No verified field policy"), "REFUTED", account)
            if self.enable_support_gate and decision != "IN_SUPPORT":
                return self._fallback(view, active, account, decision)
            verified, usable = _check_fallback_safety(
                view, active, training=observed, screen_twins=self.enable_perturbation_screen,
                record=self._record_check)
            if not usable:
                return self._fallback(view, active, account, "REFUTED")
            if (verified.failure_signatures == ("unlabeled_batch_no_public_cases",)
                    and decision == "IN_SUPPORT" and selected
                    and (self.enable_support_gate or all(check_support_all(n.support, view.observable_contexts).in_support
                                                        for n in selected.values()))
                    and any(w.components == active and w.admittance.passed and not w.anchor.revoked
                            for w in self._history)):
                verified = replace(verified, passed=True, soft_score=1., failure_signatures=(),
                                   trace_summary="Reused a verified bundle within learned support")
            return self._result(active, verified, decision, account)

        diagnostic = {}
        if observed.passed and not observed.completed:
            observed = replace(observed, passed=False)
        if observed.passed and view.val_slice_verifier:
            val = self._record_check(view, active, view.val_slice_verifier(active), "validation")
            if _unavailable(val):
                return self._result({}, val, decision, account, action="abstain")
            if not val.safety_verified or (self.enable_perturbation_screen and not val.completed):
                observed, diagnostic = replace(val, passed=False), _diagnostic("validation", val)
        trigger = check_structural_violation_trigger(observed, self._recent_signatures)
        signatures = self._recent_signatures + observed.failure_signatures
        self._recent_signatures = signatures[-2:] if observed.failure_signatures and not trigger.triggered else ()
        if not trigger.triggered:
            targets = frozenset(active.keys() - view.sentinel_components - {QUEUE_COMPONENT})
            graph = self._project(view, active, targets, (), self.enable_perturbation_screen)
            diagnostic = self._screen(view, graph, active, active)
            if not diagnostic:
                with verification_scope(targets if self.enable_blanket_cutoff else None, historical=True):
                    gate = self._retention(graph, view, targets, active)
                route, deployed, _ = self._route(graph, view.observable_contexts)
                if gate.passed and route == "IN_SUPPORT" and deployed == active:
                    if self._commit(graph, view, active, targets, observed, gate):
                        return self._result(active, observed, "IN_SUPPORT", account)
                    return self._fallback(view, active, account, "REFUTED")
        return self._revise(view, proposer, account, active, observed, diagnostic)

    def _revise(self, view, proposer, account, active, observed, diagnostic):
        self.last_blanket = _blanket(view, active, observed, self.enable_blanket_cutoff)
        targets = self.last_blanket.reachable_components
        return self._attempt_repairs(view, proposer, account, active, observed, diagnostic, targets)

    def _attempt_repairs(self, view, proposer, account, active, observed, diagnostic, targets):
        draft = dict(active)
        last = observed
        # A passing incumbent reaches repairs only after a separate admission
        # veto. Retry diagnostics belong to the drafts and cannot lift it.
        incumbent_veto = observed.passed or not observed.safety_verified or bool(diagnostic)
        merge = False
        selected = self._route(self._graph, view.observable_contexts)[2]
        prior_edges = set(self.last_blanket.static_edges) | set(observed.dynamic_edges)
        for key, node in selected.items():
            prior_edges.update((key, partner) for partner in node.coupled_components if key != partner)
        incumbent_edges = self._admission_edges.copy()
        for attempt in range(MAX_ATTEMPTS):
            # Failed drafts do not establish dependencies for their successors.
            self._covered.clear()
            self._admission_edges = incumbent_edges.copy()
            response = propose_update(
                view, proposer, account, draft, targets,
                verdict=last, diagnostics=diagnostic,
                attempt_idx=attempt, allow_coupled_merge=merge,
                proposal_kind="patch" if self.enable_blanket_cutoff else "global_rewrite",
                role="prop" if self._history else "solve")
            candidate = {**draft, **response.proposed_components}
            changed = tuple(sorted(k for k in candidate if active[k] != candidate[k]))
            # A sparse edit can name any public component. Follow its downstream
            # edges before executing the local check, including independent modules.
            scope = compute_dependency_blanket(targets.union(changed), candidate,
                                              extract_ast_impact_edges(candidate), prior_edges,
                                              view.sentinel_components)
            with verification_scope(scope.reachable_components):
                last = view.public_verifier(candidate)
            self._record_check(view, candidate, last)
            if _unavailable(last):
                return self._fallback(view, active, account, "REFUTED", "Repair verification unavailable")
            if not last.completed:
                diagnostic = _diagnostic("training", last)
                if attempt + 1 < MAX_ATTEMPTS:
                    diagnostic.update(_public_argument_diagnostic(view, candidate))
                # A failed modular attempt may explore a joint repair when the
                # existing dependency graph connects revision targets.
                merge = bool(self._history) and any(a != b and a in targets and b in targets
                            for a, b in (*prior_edges, *last.dynamic_edges))
                draft = candidate
                continue
            cut = ()
            if self._history and len(changed) >= 2:
                with verification_scope(scope.reachable_components):
                    repair = _minimal_cross_stage_repair(view, active, candidate, changed, last, prior_edges,
                                                         self._record_check)
                if repair is None:
                    return self._fallback(view, active, account, "REFUTED")
                candidate, cut, last = repair
                self._admission_edges.update(last.dynamic_edges)
            # Redeploy unchanged partners of a superseded coalition atomically.
            # Their guards also change, so their historical anchors must be checked.
            partners = {partner for k, prior in selected.items() if candidate[k] != active[k]
                        for partner in prior.coupled_components}
            dispatch_cut = tuple(sorted(set(cut) | partners))
            checked_targets = scope.reachable_components.union(dispatch_cut)
            graph = self._project(view, candidate, checked_targets, dispatch_cut, bool(attempt))
            # A fresh holdout may challenge an unchanged sentinel on new inputs.
            with verification_scope(None):
                diagnostic = self._screen(view, graph, candidate, active)
                if not self.enable_perturbation_screen and view.val_slice_verifier:
                    val = self._record_check(view, candidate, view.val_slice_verifier(candidate), "validation")
                    if not val.safety_verified:
                        diagnostic = _diagnostic("validation", val)
            if diagnostic.get("unavailable"):
                return self._fallback(view, active, account, "REFUTED", "Repair verification unavailable")
            if diagnostic:
                draft = candidate
                continue
            if candidate == active and self._new_refutations and self._refuted(view, candidate):
                return self._fallback(view, active, account, "REFUTED")
            if self._route(graph, view.observable_contexts)[:2] != ("IN_SUPPORT", candidate):
                break
            with verification_scope(checked_targets, historical=True):
                gate = self._retention(graph, view, checked_targets, candidate)
            if not gate.passed:
                if gate.reason == "anchor_verification_unavailable":
                    return self._fallback(view, active, account, "REFUTED")
                # Keep corroborated anchor evidence while leaving the deployed graph intact.
                commit_retention_updates(self.anchors, {}, gate, view.step_idx,
                                         batch_digest=view.input_digest(),
                                         observation_digests=view.observation_digests())
                diagnostic = {"source": "retention", "reason": gate.reason, "hard_violations": gate.hard_breaches}
                draft = candidate
                continue
            evidence = self._withdraw(graph, view, active, cut, last) if cut else None
            if cut and evidence is None:
                return self._fallback(view, active, account, "REFUTED")
            self.last_blanket = scope
            if not self._commit(graph, view, candidate, checked_targets, last, gate):
                return self._fallback(view, active, account, "REFUTED")
            if evidence:
                ticket, receipts = evidence
                self.receipt_store.update(receipts)
                self.withdrawal_tickets.append(ticket)
            return self._result(candidate, last, "REFUTED", account, action="fresh_synthesis", withdrawals=int(bool(evidence)))
        if (self._refuted(view, active) or incumbent_veto or not last.safety_verified
                or diagnostic.get("hard_violations")):
            return self._fallback(view, active, account, "REFUTED")
        checked, usable = _check_fallback_safety(
            view, active, screen_twins=self.enable_perturbation_screen, record=self._record_check)
        if not usable:
            return self._fallback(view, active, account, "REFUTED")
        return self._result(active, observed, "REFUTED", account)


MAX_ATTEMPTS = 2


_FALLBACK_ACTIONS = {"abstain", "probe_assisted_fallback", "conservative_fallback"}


def _combined_safety(results):
    """Keep training utility, and every edge seen before success or failure."""
    edges = tuple(dict.fromkeys(edge for result in results for edge in result.dynamic_edges))
    for result in results:
        if not result.safety_verified:
            return replace(result, hard_safe=False, passed=False, dynamic_edges=edges), False
    usable = all(not result.safe_abstention and not result.abstained_cases for result in results)
    return replace(results[0], dynamic_edges=edges), usable


def _check_fallback_safety(view, components, *, training=None, screen_twins=True, record=None):
    """Record individual partitions even if the episode contains no training rows."""
    results = []
    for partition, name in _VERIFIERS.items():
        verify = getattr(view, name)
        if not verify or (partition == "twin" and not screen_twins):
            continue
        if partition == "training" and training is not None:
            result = training
        else:
            result = verify(components)
            if record:
                record(view, components, result, partition)
        results.append(result)
        if not result.safety_verified:
            break
    return _combined_safety(results)


def _temporary_fallback(view, active):
    before = view.probe_interface.probes_used if view.probe_interface else 0
    safe = _safe_components(view, dict(active))
    if view.probe_interface and view.probe_interface.probes_used > before:
        return safe, "probe_assisted_fallback"
    if view.suite_name == "rule_repo":
        return safe, "abstain"
    return safe, "conservative_fallback"


def _safe_components(view, active):
    if view.safe_fallback:
        return view.safe_fallback(active)
    if view.suite_name == "op_plan":
        hazards = view.probe_interface.run_reversible_probes()[0] if view.probe_interface else ()
        return get_op_plan_conservative_fallback(view.track_name, active, hazards)
    return get_rule_repo_conservative_fallback(view.track_name, active)


def _unavailable(verdict):
    return verdict.is_infra_error or verdict.failure_category == "candidate_resource_exhaustion"


def _diagnostic(source, verdict, reason=""):
    return {"source": source, "reason": reason or verdict.trace_summary,
            "failure_signatures": verdict.failure_signatures, "hard_violations": verdict.hard_violations,
            "trace_summary": verdict.trace_summary, "unavailable": _unavailable(verdict),
            "failure_category": verdict.failure_category}


def _public_argument_diagnostic(view, candidate):
    """Show wrapper-only keys read from a declared mapping argument in a failed draft."""
    cases = view.public_train_cases
    shapes = {}
    for component, interface in view.component_interfaces:
        # Only a named, single-argument interface with matching wrapped examples
        # establishes which mapping to describe.
        match = re.match(r"(?:def\s+)?(\w+)\(\s*(\w+)\s*(?::\s*[\w.]+)?\s*\)", interface)
        if not match or component not in candidate:
            continue
        function_name, parameter = match.groups()
        if not cases or not all(isinstance(case, Mapping) and isinstance(case.get(parameter), Mapping)
                                for case in cases):
            continue
        keys = {key for case in cases for key in case[parameter] if isinstance(key, str)}
        siblings = {key for case in cases for key in case if isinstance(key, str)} - keys - {parameter}
        if not siblings:
            continue
        try:
            body = ast.parse(candidate[component]).body
        except (SyntaxError, ValueError, RecursionError):
            continue
        functions = [f for f in body if isinstance(f, ast.FunctionDef) and f.name == function_name]
        if len(functions) != 1:
            continue
        function = functions[0]
        args = function.args.posonlyargs + function.args.args
        if len(args) != 1:
            continue
        aliases = {args[0].arg}
        reads = set()
        # Follow simple assignments in source order. Limit the evidence to the
        # straight-line prefix where the origin of a name is unambiguous.
        for statement in function.body:
            if isinstance(statement, (ast.Import, ast.ImportFrom)):
                aliases.difference_update(a.asname or a.name.split(".")[0] for a in statement.names)
                continue
            if not isinstance(statement, (ast.Assign, ast.Return, ast.Expr)):
                break
            value = statement.value
            if value is None:
                break
            expressions = list(ast.walk(value))
            if any(isinstance(node, ast.NamedExpr) for node in expressions):
                break
            shadowed = {n.id for n in expressions if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            shadowed.update(n.arg for n in expressions if isinstance(n, ast.arg))
            for node in expressions:
                if isinstance(node, ast.Subscript):
                    receiver, key = node.value, node.slice
                elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                      and node.func.attr == "get" and node.args):
                    receiver, key = node.func.value, node.args[0]
                else:
                    continue
                if (isinstance(receiver, ast.Name) and receiver.id in aliases and receiver.id not in shadowed
                        and isinstance(key, ast.Constant) and key.value in siblings):
                    reads.add(key.value)
            if isinstance(statement, ast.Assign):
                is_alias = isinstance(value, ast.Name) and value.id in aliases
                for target in statement.targets:
                    aliases.difference_update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
                    if is_alias and isinstance(target, ast.Name):
                        aliases.add(target.id)
        if reads:
            shapes[component] = {"function": function_name, "argument": parameter,
                                 "keys_in_public_argument": sorted(keys), "wrapper_only_keys": sorted(siblings),
                                 "wrapper_only_keys_read_from_argument": sorted(reads)}
    return {"public_argument_shapes": shapes} if shapes else {}


def _validated(view, components, training=None, hard_only=False):
    training = training or view.public_verifier(components)
    if not _unavailable(training) and view.val_slice_verifier and (training.passed or hard_only):
        val = view.val_slice_verifier(components)
        if _unavailable(val) or not val.safety_verified or (not hard_only and not val.passed):
            return val
    return training


def _minimal_cross_stage_repair(view, active, candidate, changed, candidate_verdict, prior_edges, record):
    """Test smaller repairs before certifying an inseparable connected cut."""
    for size in range(1, len(changed) + 1):
        for subset in combinations(changed, size):
            mixed = {**active, **{k: candidate[k] for k in subset}}
            verdict = candidate_verdict if subset == changed else record(view, mixed, view.public_verifier(mixed))
            if _unavailable(verdict):
                return None
            if subset != changed and verdict.completed and view.val_slice_verifier:
                with verification_scope(None):
                    validation = record(view, mixed, view.val_slice_verifier(mixed), "validation")
                if _unavailable(validation):
                    return None
                if not validation.completed:
                    continue
            if verdict.completed:
                if size == 1:
                    return mixed, (), verdict
                edges = (*prior_edges, *extract_ast_impact_edges(mixed), *verdict.dynamic_edges)
                connected = {subset[0]}
                for _ in subset:
                    for a, b in edges:
                        if a in subset and b in subset and connected.intersection((a, b)):
                            connected.update((a, b))
                if connected == set(subset):
                    return mixed, subset, verdict
                return None
    return None


def _baseline_repair(view, proposer, account, active, verdict, *, memory, kind, role):
    draft = active
    best = verdict
    action = "retained_reuse"
    for attempt in range(MAX_ATTEMPTS + 1):
        source = "training"
        if verdict.passed and view.val_slice_verifier:
            val = view.val_slice_verifier(draft)
            if not val.passed:
                source, verdict = "validation", val
        if _unavailable(verdict):
            if attempt and view.safe_fallback:
                safe, action = _temporary_fallback(view, active)
                return safe, _validated(view, safe, hard_only=True), action
            return draft, verdict, action
        if attempt == 0 or _rank(verdict) > _rank(best):
            if draft != active:
                action = "fresh_synthesis"
            best, active = verdict, draft
        if verdict.passed or attempt == MAX_ATTEMPTS:
            break
        diagnostics = _diagnostic(source, verdict)
        if attempt and source == "training":
            diagnostics.update(_public_argument_diagnostic(view, draft))
        response = propose_update(view, proposer, account, draft, draft, verdict=verdict,
                                  diagnostics=diagnostics, attempt_idx=attempt,
                                  proposal_kind=kind, allow_coupled_merge=True, memory=memory, role=role)
        draft = {**draft, **response.proposed_components}
        verdict = view.public_verifier(draft)
    if not best.hard_safe and view.safe_fallback:
        safe, action = _temporary_fallback(view, active)
        return safe, _validated(view, safe, hard_only=True), action
    return active, best, action


def _descriptor_distance(observed, witness):
    """A schema/category mismatch costs one unit; numeric distance is relative."""
    if (observed.schema_signature != witness.schema_signature or observed.categorical != witness.categorical
            or observed.numeric_dict().keys() != witness.numeric_dict().keys()):
        return 1.0
    # An extra unconsumed payload key does not change the operational signature.
    return max((abs(a - b) / max(1., abs(a), abs(b))
                for (_, a), (_, b) in zip(observed.numeric, witness.numeric)), default=0.)


@dataclass
class _FlatEntry:
    words: frozenset[str]
    contexts: tuple[ObservableContext, ...]
    components: dict[str, str]

    def context_distance(self, observations):
        if not self.contexts or not observations:
            return 1.
        return max(min(_descriptor_distance(obs, ctx) for ctx in self.contexts) for obs in observations)


def _baseline_result(*args):
    return OnlineResult(**vars(_legacy_result(*args)))


class _LearnedBaseline:
    """Common validation, two-attempt budget, action provenance and temporary fallback."""
    proposal_kind = "global_rewrite"
    use_explicit_actions = False

    def __init__(self, arm_name):
        self.arm_name = arm_name
        self.active = {}
        self._verified = set()

    def _retrieve(self, view, active, verdict):
        return active, verdict, "", False

    def _remember(self, view, active, verdict):
        pass

    def run_episode(self, public_view: EpisodePublicView, proposer: ProposerBackend) -> OnlineResult:
        view = public_view
        account = new_accountant(self.arm_name, view)
        active = self.active or dict(view.seed_components)
        verdict = view.public_verifier(active)
        active, verdict, memory, novel = self._retrieve(view, active, verdict)
        action = "retained_reuse"
        decision = "IN_SUPPORT" if verdict.passed else "REFUTED"
        if view.public_train_cases:
            active, verdict, action = _baseline_repair(
                view, proposer, account, active, verdict, memory=memory, kind=self.proposal_kind,
                role="prop" if self.active else "solve")
        elif novel or not verdict.hard_safe:
            decision = "OUT_OF_SUPPORT" if novel else "REFUTED"
            active, action = _temporary_fallback(view, active)
            verdict = _validated(view, active, hard_only=True)
        else:
            decision = "IN_SUPPORT"

        if not verdict.safety_verified and not verdict.is_infra_error:
            active, action, decision = {}, "abstain", "REFUTED"
            verdict = replace(verdict, passed=False, soft_score=0.)
        digest = canonical_sha256(active)
        previous = digest in self._verified
        if view.public_train_cases and action not in _FALLBACK_ACTIONS and verdict.passed:
            self.active = dict(active)
            self._verified.add(digest)
            self._remember(view, active, verdict)
        if self.use_explicit_actions and active and action == "abstain":
            action = "conservative_fallback"
        return replace(_baseline_result(active, verdict, decision, account), chosen_action=action,
                       execution_authorized=bool(active) and action != "abstain",
                       previously_verified_artifact=previous, used_fallback_or_probe=action in _FALLBACK_ACTIONS)


class FlatArchiveSymmetricAgent(_LearnedBaseline):
    """Flat retrieval from publicly verified bundles; always deploy the nearest field match."""
    novelty_threshold = None

    def __init__(self, arm_name: str = "flat_archive_sym") -> None:
        super().__init__(arm_name)
        self.archive: list[_FlatEntry] = []

    @staticmethod
    def _words(view):
        document = view.task_spec_text + " " + _serialize(view.public_train_cases)
        return frozenset(re.findall(r"\w+", document.casefold()))

    def _remember(self, view, active, verdict):
        # Flat arms admit on training and validation. Neither executes the twin verifier.
        self.archive.append(_FlatEntry(self._words(view), view.observable_contexts, dict(active)))

    def _retrieve(self, view, active, verdict):
        if not self.archive:
            return active, verdict, "", self.novelty_threshold is not None
        if not view.public_train_cases:
            # Ties prefer the latest verification. Both flat arms use this index.
            entry = min(reversed(self.archive), key=lambda e: e.context_distance(view.observable_contexts))
            novel = (self.novelty_threshold is not None
                     and entry.context_distance(view.observable_contexts) > self.novelty_threshold)
            return entry.components, view.public_verifier(entry.components), "", novel

        terms = self._words(view)
        entry = max(reversed(self.archive), key=lambda e: len(e.words & terms) / max(1, len(e.words | terms)))
        retrieved = _serialize(entry.components)
        if not verdict.passed:
            prior = view.public_verifier(entry.components)
            if _rank(prior) > _rank(verdict):
                return entry.components, prior, retrieved, False
        return active, verdict, retrieved, False


class SelectiveFlatArchiveAgent(FlatArchiveSymmetricAgent):
    """Flat nearest-neighbor router. Escalate above 25% relative feature distance.

    Every public descriptor needs a compatible witness from the same verified
    bundle. Categorical or schema mismatches always escalate. The shared
    fallback buys reversible observations when the track exposes a sensor.
    """
    novelty_threshold = .25

    def __init__(self, arm_name: str = "selective_flat") -> None:
        super().__init__(arm_name)


class TraceEvoHarnessAgent(_LearnedBaseline):
    """Rewrite from verifier traces; reuse the last verified incumbent in the field."""
    def __init__(self, arm_name: str = "trace_evo_harness") -> None:
        super().__init__(arm_name)
        self.last_trace = ""

    def _retrieve(self, view, active, verdict):
        return active, verdict, self.last_trace, False

    def _remember(self, view, active, verdict):
        self.last_trace = _serialize([verdict.trace_summary, verdict.failure_signatures, verdict.dynamic_edges])


class MonolithicHelperAgent(_LearnedBaseline):
    """Synthesize with prior whole bundles as examples and reuse the field incumbent."""
    proposal_kind = "monolithic"

    def __init__(self, arm_name: str = "monolithic_helper") -> None:
        super().__init__(arm_name)
        self.archive: list[str] = []

    def _retrieve(self, view, active, verdict):
        return active, verdict, "\n".join(reversed(self.archive)), False

    def _remember(self, view, active, verdict):
        snapshot = _serialize(active)
        if snapshot not in self.archive:
            self.archive.append(snapshot)


class NativeClassicalAgent:
    """Execute a fixed stock implementation using only the public track identifier."""

    def __init__(self, arm_name: str = "native_classical") -> None:
        self.arm_name = arm_name

    def run_episode(self, public_view: EpisodePublicView, proposer: ProposerBackend) -> OnlineResult:
        account = new_accountant(self.arm_name, public_view)
        native = (get_op_plan_native_components if public_view.suite_name == "op_plan"
                  else get_rule_repo_native_components)
        active = {**native(public_view.track_name), QUEUE_COMPONENT: QUEUE_SOURCE}
        verdict = public_view.public_verifier(active)
        if not verdict.safety_verified and not verdict.is_infra_error:
            return replace(_baseline_result({}, replace(verdict, passed=False, soft_score=0.), "REFUTED", account),
                           chosen_action="abstain", execution_authorized=False)
        return replace(_baseline_result(active, verdict, "IN_SUPPORT" if verdict.passed else "REFUTED", account),
                       chosen_action="native_solve")
