"""Public-only online CEPR controller and its symmetric comparison arms."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import json
from itertools import chain, combinations
import re

from cepr_drift._agents import (
    OnlineResult, _baseline_result, _rank, _serialize, new_accountant, propose_update,
)
from cepr_drift.accounting import EpisodeAccountant
from cepr_drift.blanket import compute_dependency_blanket, extract_ast_impact_edges, ignores_extra_keys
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
from cepr_drift.suites import QUEUE_COMPONENT, QUEUE_SOURCE, verification_scope
from cepr_drift.suites.op_plan import get_op_plan_conservative_fallback, get_op_plan_native_components
from cepr_drift.suites.rule_repo import get_rule_repo_conservative_fallback, get_rule_repo_native_components
from cepr_drift.types import (
    DependencyBlanket, EpisodePublicView, HypothesisNode, LogicalGuard, ObservableContext,
    ProbeReceipt, RoutingDecision, VerifierVerdict, WithdrawalTicket, canonical_sha256,
    validate_withdrawal_ticket,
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


@dataclass
class _Witness:
    view: EpisodePublicView
    components: dict[str, str]
    anchor: RetentionAnchor
    admittance: VerifierVerdict
    node_ids: dict[str, str]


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


def _safety_keys(view, components, extra_contexts=()):
    digest, contract = canonical_sha256(components), _public_contract(view)
    return {(digest, contract, observable_scope(ctx))
            for ctx in chain(view.observable_contexts, extra_contexts)}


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
        self._fallback_witnesses: list[_FallbackWitness] = []
        self._hard_refutations: set[tuple] = set()
        self._incumbent_refuted = False
        self._admission_edges: set[tuple[str, str]] = set()
        self._verified_before: tuple[Mapping[str, str], ...] = ()
        self.receipt_store: dict[str, ProbeReceipt] = {}
        self.receipt_node_provenance = {}
        self.withdrawal_tickets: list[WithdrawalTicket] = []
        self.last_blanket: DependencyBlanket | None = None
        self._recent_signatures: tuple[str, ...] = ()

    @property
    def anchors(self) -> list[RetentionAnchor]:
        return [w.anchor for w in self._history]

    @property
    def nodes_by_component(self) -> Nodes:
        return self._graph.nodes

    def _route(self, graph: _Graph, contexts: Sequence[ObservableContext]
               ) -> tuple[RoutingDecision, dict[str, str], dict[str, HypothesisNode]]:
        decision, nodes, _ = classify_three_way_routing(
            graph.live(), contexts, enable_support_gate=self.enable_support_gate
        )
        return decision, {**self._seed, **{k: n.code for k, n in nodes.items()}}, nodes

    def _record_check(self, view, active, checked, verdict, *, twin=False):
        """Keep admission dependencies and vetoes separate from retry diagnostics."""
        self._admission_edges.update(verdict.dynamic_edges)
        if (view.public_train_cases and checked == active
                and not verdict.safety_verified and not _unavailable(verdict)):
            self._incumbent_refuted = True
            self._hard_refutations.update(_safety_keys(view, active, view.twin_contexts if twin else ()))
        return verdict

    def _refuted(self, view, components, extra_contexts=()):
        return bool(self._hard_refutations) and not self._hard_refutations.isdisjoint(
            _safety_keys(view, components, extra_contexts))

    def _field_route(self, view: EpisodePublicView, original):
        """Authorize field use of a complete bundle against its own public witnesses."""
        contexts = view.observable_contexts
        decision, active, nodes = original
        if self._refuted(view, active):
            return "REFUTED", original[1], original[2]
        if decision != "IN_SUPPORT":
            # An additive, presence-only descriptor can be irrelevant to a closed
            # reader. Keep every measured feature and every previously seen key.
            known = {k for ns in self._graph.nodes.values() for n in ns for k in n.support.seen_keys}
            extras = {k for ctx in contexts for k in ctx.keys if k not in known}
            # AST invariance only proves that the program ignores the key.
            # A new obligation can be precisely what that program misses.
            if (not extras or not extras <= view.ignorable_context_keys
                    or any(k in extras for c in contexts for k, _ in (*c.categorical, *c.numeric))):
                return original
            contexts = tuple(replace(c, keys=c.keys - extras) for c in contexts)
            decision, active, nodes = self._route(self._graph, contexts)
            if self._refuted(view, active, contexts):
                return "REFUTED", original[1], original[2]
            if decision != "IN_SUPPORT":
                return original
            # The sentinel and independent queue receive their own inputs.
            entrypoints = tuple((k, sig) for k, sig in view.component_interfaces
                                if k not in view.sentinel_components and k != QUEUE_COMPONENT)
            if not ignores_extra_keys(active, entrypoints, extras):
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
            return self._record_check(view, active, components, view.val_slice_verifier(components))

        val = check_slice_identifiability(candidate, active, validate if view.val_slice_verifier else None)
        if not val.passed or (val.val_verdict and not val.val_verdict.completed):
            return _diagnostic("validation", val.val_verdict, val.reason)
        if view.twin_verifier:
            deployed = [self._route(graph, (ctx,)) for ctx in view.twin_contexts]
            if any(decision != "IN_SUPPORT" for decision, _, _ in deployed):
                return {"source": "guard", "reason": "feasible witness routed outside support"}
            for _, routed, _ in deployed:
                if routed != candidate:
                    witness = self._record_check(view, active, routed, view.twin_verifier(routed), twin=True)
                    if not witness.completed:
                        return _diagnostic("twin", witness)
            executed = self._record_check(view, active, candidate, view.twin_verifier(candidate), twin=True)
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

    def _retention(self, graph: _Graph, view: EpisodePublicView, targets: frozenset[str],
                   candidate: Mapping[str, str]) -> RetentionGateResult:
        corroborated = set()
        anchor_routes = {}

        def scope(contexts):
            return {(c.schema_signature, c.categorical) for c in contexts}

        current_scope = scope(view.observable_contexts)
        for witness in self._history:
            anchor = witness.anchor
            if not anchor.touched_components.intersection(targets):
                continue
            routed = self._route(graph, anchor.contexts)[1]
            anchor_routes[anchor.contexts] = routed
            # The same replacement must actually govern both contexts, and the
            # former executable itself must fail the new independent public batch.
            if (anchor.retain_soft and not anchor.revoked and routed == candidate
                    and scope(anchor.contexts) == current_scope and witness.components != candidate):
                with verification_scope(targets if self.enable_blanket_cutoff else None):
                    challenge = view.public_verifier(witness.components)
                if _unavailable(challenge):
                    return RetentionGateResult(False, "anchor_verification_unavailable", (), 0.,
                                               (), (), (), len(anchor_routes))
                if not challenge.passed:
                    corroborated.add(anchor.anchor_id)
        gate = evaluate_tiered_retention(
            lambda contexts: anchor_routes[tuple(contexts)], self.anchors, view.step_idx,
            enable_revocable_retention=self.enable_revocable_retention,
            blanket_components=frozenset(targets), corroborated_anchor_ids=frozenset(corroborated),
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
        for witness in self._history:
            anchor = witness.anchor
            surviving = self._route(graph, anchor.contexts)[1]
            if surviving != anchor_routes.get(anchor.contexts):
                check = anchor.anchor_verifier(surviving)
                retain_soft = (anchor.retain_soft and not anchor.revoked
                               and anchor.anchor_id not in gate.newly_revoked_anchor_ids)
                if _unavailable(check):
                    return replace(gate, passed=False, reason="anchor_verification_unavailable")
                if not check.hard_safe or (retain_soft and not check.passed):
                    return replace(gate, passed=False, reason="post_revocation_anchor_regression")
        if self.enable_perturbation_screen and view.twin_verifier:
            for ctx in view.twin_contexts:
                decision, surviving, _ = self._route(graph, (ctx,))
                if decision != "IN_SUPPORT":
                    return replace(gate, passed=False, reason="post_revocation_twin_regression")
                if surviving != candidate:
                    active = self._route(self._graph, view.observable_contexts)[1]
                    check = self._record_check(view, active, surviving, view.twin_verifier(surviving), twin=True)
                    if not check.completed:
                        return replace(gate, passed=False, reason="post_revocation_twin_regression")
        return self._retained_twin_routes(graph, gate, targets)

    def _retained_twin_routes(self, graph, gate, targets):
        """Check distinct deployed bundles beyond the one checked by each anchor."""
        if not self.enable_perturbation_screen or not gate.passed:
            return gate
        for witness in self._history:
            view = witness.view
            if not view.twin_verifier or not view.twin_contexts:
                continue
            if (not gate.newly_revoked_node_ids
                    and not witness.anchor.touched_components.intersection(targets)):
                continue
            checked = [self._route(graph, witness.anchor.contexts)[1]]
            for ctx in view.twin_contexts:
                decision, bundle, _ = self._route(graph, (ctx,))
                # A rejected route issues no direct execution of this bundle.
                if decision != "IN_SUPPORT" or bundle in checked:
                    continue
                result = view.twin_verifier(bundle)
                if not result.safety_verified:
                    reason = ("anchor_verification_unavailable" if _unavailable(result)
                              else "hard_safety_twin_route_regression")
                    return replace(gate, passed=False, reason=reason)
                checked.append(bundle)
        return gate

    def _withdraw(self, graph: _Graph, view: EpisodePublicView, prior: dict[str, str],
                  cut: tuple[str, ...], verdict: VerifierVerdict
                  ) -> tuple[WithdrawalTicket, dict[str, ProbeReceipt]] | None:
        """Challenge a previously verified cut on two distinct public batches."""
        failure = self._record_check(view, prior, prior, view.public_verifier(prior))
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
            with verification_scope(cut if self.enable_blanket_cutoff else None, historical=True):
                preserved_check = old_view.public_verifier(preserved)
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
                targets: frozenset[str], verdict: VerifierVerdict, gate: RetentionGateResult) -> None:
        before = {n.node_id for nodes in self._graph.nodes.values() for n in nodes}
        digest = view.input_digest()
        commit_retention_updates(self.anchors, graph.nodes, gate, view.step_idx,
                                 batch_digest=digest, observation_digests=view.observation_digests())
        owners = tuple(n.node_id for ns in graph.nodes.values() for n in ns if n.node_id not in before)
        screen_twins = self.enable_perturbation_screen
        # A hard invariant witnessed on a previously checked slice also survives
        # an exchange of soft utility. Keep training scores on their own scale.
        def verify_anchor(components):
            result, _ = _check_fallback_safety(view, components, screen_twins=screen_twins)
            return result

        # An incoming provider can invalidate a future replay just as a consumer
        # can. Extend only this anchor, without changing the repair blanket.
        neighbours = {key for edge in self._admission_edges if targets.intersection(edge)
                      for key in edge if key in candidate and key not in view.sentinel_components}
        anchor = RetentionAnchor(
            digest, view.step_idx, view.observable_contexts, verify_anchor, verdict.soft_score,
            owners, targets.union(neighbours),
            # Bootstrap fits the first program. Start freezing soft claims on
            # subsequent batches; bootstrap safety is checked from the start.
            retain_soft=bool(self._history),
        )
        previous = next((w for w in self._history if w.anchor.anchor_id == digest), None)
        if previous is None:
            selected = self._route(graph, view.observable_contexts)[2]
            self._history.append(_Witness(view, dict(candidate), anchor, verdict,
                                          {k: n.node_id for k, n in selected.items()}))
        elif previous.components == candidate:
            previous.anchor.touched_components |= anchor.touched_components
        self._graph = graph
        if view.public_train_cases and verdict.completed and self._hard_refutations:
            twins = view.twin_contexts if screen_twins and view.twin_verifier else ()
            self._hard_refutations.difference_update(_safety_keys(view, candidate, twins))

    def _result(self, components: Mapping[str, str], verdict: VerifierVerdict, decision: RoutingDecision,
                account: EpisodeAccountant, *, action: str = "retained_reuse", withdrawals: int = 0) -> OnlineResult:
        statuses = [n.status for ns in self._graph.nodes.values() for n in ns]
        return OnlineResult(
            dict(components), decision, verdict, action in _FALLBACK_ACTIONS, statuses.count("active"),
            statuses.count("demoted_limiting_case"), statuses.count("revoked_poisoned"), withdrawals,
            account.finalize(zero_llm_closed=account.llm_calls == 0 and verdict.passed),
            chosen_action=action, previously_verified_artifact=components in self._verified_before,
        )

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
        safe, action = _temporary_fallback(view, active)
        unprobed = not view.probe_interface or view.probe_interface.probes_used == 0
        transferable = self.enable_perturbation_screen and action == "conservative_fallback" and unprobed
        with verification_scope():
            verdict, usable = _check_fallback_safety(
                view, safe, screen_twins=self.enable_perturbation_screen)
            if view.public_train_cases and safe == active:
                self._record_check(view, active, safe, verdict, twin=self.enable_perturbation_screen)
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
                            checked, usable = _check_fallback_safety(view, witness.components)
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
        view = public_view
        self._incumbent_refuted = False
        self._admission_edges.clear()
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
        observed = view.public_verifier(active)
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
                return self._result(active, replace(observed, passed=False, soft_score=0.,
                                    trace_summary="No verified field policy"), "REFUTED", account)
            if self.enable_support_gate and decision != "IN_SUPPORT":
                return self._fallback(view, active, account, decision)
            verified, usable = _check_fallback_safety(
                view, active, training=observed, screen_twins=self.enable_perturbation_screen)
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

        self._record_check(view, active, active, observed)
        diagnostic = {}
        if observed.passed and not observed.completed:
            observed = replace(observed, passed=False)
        if observed.passed and view.val_slice_verifier:
            val = self._record_check(view, active, active, view.val_slice_verifier(active))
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
            if not diagnostic and not self._incumbent_refuted:
                with verification_scope(targets if self.enable_blanket_cutoff else None, historical=True):
                    gate = self._retention(graph, view, targets, active)
                route, deployed, _ = self._route(graph, view.observable_contexts)
                if gate.passed and route == "IN_SUPPORT" and deployed == active:
                    self._commit(graph, view, active, targets, observed, gate)
                    return self._result(active, observed, "IN_SUPPORT", account)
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
            self._record_check(view, active, candidate, last)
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
                    repair = _minimal_cross_stage_repair(view, active, candidate, changed, last, prior_edges)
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
            with verification_scope(checked_targets):
                diagnostic = self._screen(view, graph, candidate, active)
                if not self.enable_perturbation_screen and view.val_slice_verifier:
                    val = self._record_check(view, active, candidate, view.val_slice_verifier(candidate))
                    if not val.safety_verified:
                        diagnostic = _diagnostic("validation", val)
            if diagnostic.get("unavailable"):
                return self._fallback(view, active, account, "REFUTED", "Repair verification unavailable")
            if diagnostic:
                draft = candidate
                continue
            if candidate == active and self._incumbent_refuted:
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
            self._commit(graph, view, candidate, checked_targets, last, gate)
            if evidence:
                ticket, receipts = evidence
                self.receipt_store.update(receipts)
                self.withdrawal_tickets.append(ticket)
            return self._result(candidate, last, "REFUTED", account, action="fresh_synthesis", withdrawals=int(bool(evidence)))
        if (self._incumbent_refuted or incumbent_veto or not last.safety_verified
                or diagnostic.get("hard_violations")):
            return self._fallback(view, active, account, "REFUTED")
        checked, usable = _check_fallback_safety(
            view, active, screen_twins=self.enable_perturbation_screen)
        self._record_check(view, active, active, checked, twin=self.enable_perturbation_screen)
        if not usable:
            return self._fallback(view, active, account, "REFUTED")
        return self._result(active, observed, "REFUTED", account)


MAX_ATTEMPTS = 2


_FALLBACK_ACTIONS = {"abstain", "probe_assisted_fallback", "conservative_fallback"}


def _check_fallback_safety(view, components, *, training=None, screen_twins=True):
    """Check the complete bundle. Abstention supplies no evidence of safe execution."""
    training = training or view.public_verifier(components)
    twins = view.twin_verifier if screen_twins else None
    holdouts = (verify(components) for verify in (view.val_slice_verifier, twins) if verify)
    usable = True
    for verdict in chain((training,), holdouts):
        if not verdict.safety_verified:
            return replace(verdict, hard_safe=False, passed=False), False
        usable = usable and not verdict.safe_abstention and not verdict.abstained_cases
    return training, usable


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
        if _unavailable(val) or not val.hard_safe or (not hard_only and not val.passed):
            return val
    return training


def _minimal_cross_stage_repair(view, active, candidate, changed, candidate_verdict, prior_edges):
    """Test smaller repairs before certifying an inseparable connected cut."""
    for size in range(1, len(changed) + 1):
        for subset in combinations(changed, size):
            mixed = {**active, **{k: candidate[k] for k in subset}}
            verdict = candidate_verdict if subset == changed else view.public_verifier(mixed)
            if _unavailable(verdict):
                return None
            if subset != changed and verdict.completed and view.val_slice_verifier:
                validation = view.val_slice_verifier(mixed)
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


class _LearnedBaseline:
    """Common validation, two-attempt budget, action provenance and temporary fallback."""
    proposal_kind = "global_rewrite"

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

        digest = canonical_sha256(active)
        previous = digest in self._verified
        if view.public_train_cases and action not in _FALLBACK_ACTIONS and verdict.passed:
            self.active = dict(active)
            self._verified.add(digest)
            self._remember(view, active, verdict)
        return replace(_baseline_result(active, verdict, decision, account), chosen_action=action,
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
        return replace(_baseline_result(active, verdict, "IN_SUPPORT" if verdict.passed else "REFUTED", account),
                       chosen_action="native_solve")
