"""Public-only online CEPR controller and the four symmetric comparison arms."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import json
from itertools import combinations
import re

from cepr_drift._agents import (
    OnlineResult, _baseline_result, _rank, _serialize, new_accountant, propose_update,
)
from cepr_drift.accounting import EpisodeAccountant
from cepr_drift.blanket import compute_dependency_blanket, extract_ast_impact_edges
from cepr_drift.guard_support import (
    build_support_envelope, classify_three_way_routing, evaluate_guard,
    induce_guard, check_support_all,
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
        val = check_slice_identifiability(candidate, active, view.val_slice_verifier)
        if not val.passed:
            return _diagnostic("validation", val.val_verdict, val.reason)
        if view.twin_verifier:
            deployed = [self._route(graph, (ctx,)) for ctx in view.twin_contexts]
            if any(decision != "IN_SUPPORT" for decision, _, _ in deployed):
                return {"source": "guard", "reason": "feasible witness routed outside support"}
            for _, routed, _ in deployed:
                if routed != candidate:
                    witness = view.twin_verifier(routed)
                    if witness.is_infra_error or not witness.passed:
                        return _diagnostic("twin", witness)
            executed = view.twin_verifier(candidate)
            if executed.is_infra_error or not executed.passed:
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
                if challenge.is_infra_error:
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
            return gate
        # Verify the dispatch that will actually survive revocation before
        # committing evidence or issuing receipts for this graph.
        retiring = set(gate.newly_revoked_node_ids)
        for key, nodes in graph.nodes.items():
            graph.nodes[key] = [replace(n, status="revoked_poisoned") if n.node_id in retiring else n
                                for n in nodes]
        if self._route(graph, view.observable_contexts)[1] != candidate:
            return replace(gate, passed=False, reason="revocation_would_retire_current_solution")
        for witness in self._history:
            anchor = witness.anchor
            surviving = self._route(graph, anchor.contexts)[1]
            if surviving != anchor_routes.get(anchor.contexts):
                check = anchor.anchor_verifier(surviving)
                retain_soft = (anchor.retain_soft and not anchor.revoked
                               and anchor.anchor_id not in gate.newly_revoked_anchor_ids)
                if check.is_infra_error:
                    return replace(gate, passed=False, reason="anchor_verification_unavailable")
                if not check.hard_safe or (retain_soft and not check.passed):
                    return replace(gate, passed=False, reason="post_revocation_anchor_regression")
        return gate

    def _withdraw(self, graph: _Graph, view: EpisodePublicView, prior: dict[str, str],
                  cut: tuple[str, ...], verdict: VerifierVerdict
                  ) -> tuple[WithdrawalTicket, dict[str, ProbeReceipt]] | None:
        """Challenge a previously verified cut on two distinct public batches."""
        failure = view.public_verifier(prior)
        if failure.passed or failure.is_infra_error:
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
        verify_slice = view.val_slice_verifier
        # A hard invariant witnessed on a previously checked slice also survives
        # an exchange of soft utility. Keep training scores on their own scale.
        def verify_anchor(components):
            training = view.public_verifier(components)
            if verify_slice and training.hard_safe:
                validation = verify_slice(components)
                if validation.is_infra_error or not validation.hard_safe:
                    return validation
            return training

        anchor = RetentionAnchor(
            digest, view.step_idx, view.observable_contexts, verify_anchor, verdict.soft_score,
            owners, frozenset(targets),
            # Bootstrap fits the first program. Start freezing soft claims on
            # subsequent batches; bootstrap safety is checked from the start.
            retain_soft=bool(self._history),
        )
        if not any(w.anchor.anchor_id == digest for w in self._history):
            selected = self._route(graph, view.observable_contexts)[2]
            self._history.append(_Witness(view, dict(candidate), anchor, verdict,
                                          {k: n.node_id for k, n in selected.items()}))
        self._graph = graph

    def _result(self, components: Mapping[str, str], verdict: VerifierVerdict, decision: RoutingDecision,
                account: EpisodeAccountant, *, fallback: bool = False, withdrawals: int = 0) -> OnlineResult:
        statuses = [n.status for ns in self._graph.nodes.values() for n in ns]
        return OnlineResult(
            dict(components), decision, verdict, fallback, statuses.count("active"),
            statuses.count("demoted_limiting_case"), statuses.count("revoked_poisoned"), withdrawals,
            account.finalize(zero_llm_closed=account.llm_calls == 0 and verdict.passed),
        )

    def _fallback(self, view, active, account, decision, cause=None):
        safe = _safe_components(view, active)
        with verification_scope():
            verdict = _validated(view, safe, hard_only=True)
        if cause:
            verdict = replace(verdict, trace_summary=f"{cause}. Fallback check: {verdict.trace_summary}")
        return self._result(safe, verdict, decision, account, fallback=True)

    def run_episode(self, public_view: EpisodePublicView, proposer: ProposerBackend) -> OnlineResult:
        view = public_view
        account = new_accountant(self.arm_name, view)
        if not self._seed:
            self._seed = dict(view.seed_components)
        decision, active, selected = self._route(self._graph, view.observable_contexts)
        observed = view.public_verifier(active)
        if observed.is_infra_error:
            return self._result(active, observed, decision, account)
        if not view.public_train_cases:
            if not self._history:
                return self._result(active, replace(observed, passed=False, soft_score=0.,
                                    trace_summary="no verified policy or labeled observations"), "REFUTED", account)
            if self.enable_support_gate and decision != "IN_SUPPORT":
                return self._fallback(view, active, account, decision)
            verified = _validated(view, active, training=observed, hard_only=True)
            if verified.is_infra_error or not verified.hard_safe:
                return self._fallback(view, active, account, "REFUTED")
            if (verified.failure_signatures == ("unlabeled_batch_no_public_cases",)
                    and decision == "IN_SUPPORT" and selected
                    and all(check_support_all(n.support, view.observable_contexts).in_support
                            for n in selected.values())
                    and any(w.components == active and w.admittance.passed and not w.anchor.revoked
                            for w in self._history)):
                verified = replace(verified, passed=True, soft_score=1., failure_signatures=(),
                                   trace_summary="Reused a verified bundle within learned support")
            return self._result(active, verified, decision, account)

        diagnostic = {}
        if observed.passed and view.val_slice_verifier:
            val = view.val_slice_verifier(active)
            if val.is_infra_error:
                return self._result(active, val, decision, account)
            if not val.hard_safe or (self.enable_perturbation_screen and not val.passed):
                observed, diagnostic = val, _diagnostic("validation", val)
        trigger = check_structural_violation_trigger(observed, self._recent_signatures)
        signatures = self._recent_signatures + observed.failure_signatures
        self._recent_signatures = signatures[-2:] if observed.failure_signatures and not trigger.triggered else ()
        if not trigger.triggered:
            if self._history and decision == "OUT_OF_SUPPORT":
                return self._fallback(view, active, account, decision)
            targets = frozenset(active.keys() - view.sentinel_components - {QUEUE_COMPONENT})
            graph = self._project(view, active, targets, (), self.enable_perturbation_screen)
            diagnostic = self._screen(view, graph, active, active)
            if not diagnostic:
                with verification_scope(targets if self.enable_blanket_cutoff else None, historical=True):
                    gate = self._retention(graph, view, targets, active)
                if gate.passed and self._route(graph, view.observable_contexts)[1] == active:
                    self._commit(graph, view, active, targets, observed, gate)
                    return self._result(active, observed, "IN_SUPPORT", account)
        return self._revise(view, proposer, account, active, observed, diagnostic)

    def _revise(self, view, proposer, account, active, observed, diagnostic):
        self.last_blanket = _blanket(view, active, observed, self.enable_blanket_cutoff)
        targets = self.last_blanket.reachable_components
        with verification_scope(targets):
            return self._attempt_repairs(view, proposer, account, active, observed, diagnostic, targets)

    def _attempt_repairs(self, view, proposer, account, active, observed, diagnostic, targets):
        last = observed
        incumbent_unsafe = not observed.hard_safe
        merge = False
        selected = self._route(self._graph, view.observable_contexts)[2]
        prior_edges = set(self.last_blanket.static_edges) | set(observed.dynamic_edges)
        for key, node in selected.items():
            prior_edges.update((key, partner) for partner in node.coupled_components if key != partner)
        for attempt in range(MAX_ATTEMPTS):
            response = propose_update(
                view, proposer, account, active, targets - view.sentinel_components if self.enable_blanket_cutoff else targets,
                verdict=last, diagnostics=diagnostic,
                attempt_idx=attempt, allow_coupled_merge=merge,
                proposal_kind="patch" if self.enable_blanket_cutoff else "global_rewrite",
                role="prop" if self._history else "solve")
            candidate = {**active, **response.proposed_components}
            last = view.public_verifier(candidate)
            if last.is_infra_error:
                return self._fallback(view, active, account, "REFUTED", "Repair verification unavailable")
            if not last.passed:
                diagnostic = _diagnostic("training", last)
                # A failed modular attempt may explore a joint repair when the
                # existing dependency graph connects revision targets.
                merge = bool(self._history) and any(a != b and a in targets and b in targets
                            for a, b in (*prior_edges, *last.dynamic_edges))
                continue
            cut = ()
            changed = tuple(sorted(k for k in candidate if active[k] != candidate[k]))
            if self._history and len(changed) >= 2:
                repair = _minimal_cross_stage_repair(view, active, candidate, changed, last, prior_edges)
                if repair is None:
                    return self._fallback(view, active, account, "REFUTED")
                candidate, cut, last = repair
                if cut and not merge and attempt + 1 < MAX_ATTEMPTS:
                    # A live proposer may submit a full rewire on the modular
                    # attempt. Its measured proper-subset failures authorize a
                    # joint proposal under the same total retry budget.
                    merge = True
                    diagnostic = {"source": "training", "reason": "proper_subsets_failed",
                                  "required_components": cut}
                    continue
            # Redeploy unchanged partners of a superseded coalition atomically.
            # Their guards also change, so their historical anchors must be checked.
            partners = {partner for k in cut if k in selected for partner in selected[k].coupled_components}
            dispatch_cut = tuple(sorted(set(cut) | partners))
            checked_targets = targets.union(dispatch_cut)
            graph = self._project(view, candidate, checked_targets, dispatch_cut, bool(attempt))
            with verification_scope(checked_targets):
                diagnostic = self._screen(view, graph, candidate, active)
                if not self.enable_perturbation_screen and view.val_slice_verifier:
                    val = view.val_slice_verifier(candidate)
                    if val.is_infra_error or not val.hard_safe:
                        diagnostic = _diagnostic("validation", val)
            if diagnostic.get("is_infra_error"):
                return self._fallback(view, active, account, "REFUTED", "Repair verification unavailable")
            if diagnostic:
                continue
            if self._route(graph, view.observable_contexts)[1] != candidate:
                break
            with verification_scope(checked_targets, historical=True):
                gate = self._retention(graph, view, checked_targets, candidate)
            if not gate.passed:
                if gate.reason == "anchor_verification_unavailable":
                    return self._fallback(view, active, account, "REFUTED")
                commit_retention_updates(self.anchors, self._graph.nodes, gate, view.step_idx,
                                         batch_digest=view.input_digest(),
                                         observation_digests=view.observation_digests())
                diagnostic = {"source": "retention", "reason": gate.reason, "hard_violations": gate.hard_breaches}
                continue
            evidence = self._withdraw(graph, view, active, cut, last) if cut else None
            if cut and evidence is None:
                return self._fallback(view, active, account, "REFUTED")
            self._commit(graph, view, candidate, checked_targets, last, gate)
            if evidence:
                ticket, receipts = evidence
                self.receipt_store.update(receipts)
                self.withdrawal_tickets.append(ticket)
            return self._result(candidate, last, "REFUTED", account, withdrawals=int(bool(evidence)))
        if incumbent_unsafe or not last.hard_safe or diagnostic.get("hard_violations"):
            return self._fallback(view, active, account, "REFUTED")
        final_check = _validated(view, active, hard_only=True)
        if final_check.is_infra_error or not final_check.hard_safe:
            return self._fallback(view, active, account, "REFUTED")
        return self._result(active, observed, "REFUTED", account)


MAX_ATTEMPTS = 2


def _safe_components(view, active):
    if view.safe_fallback:
        return view.safe_fallback(active)
    if view.suite_name == "op_plan":
        hazards = view.probe_interface.run_reversible_probes()[0] if view.probe_interface else ()
        return get_op_plan_conservative_fallback(view.track_name, active, hazards)
    return get_rule_repo_conservative_fallback(view.track_name, active)


def _diagnostic(source, verdict, reason=""):
    return {"source": source, "reason": reason or verdict.trace_summary,
            "failure_signatures": verdict.failure_signatures, "hard_violations": verdict.hard_violations,
            "trace_summary": verdict.trace_summary, "is_infra_error": verdict.is_infra_error}


def _validated(view, components, training=None, hard_only=False):
    training = training or view.public_verifier(components)
    if not training.is_infra_error and view.val_slice_verifier and (training.passed or hard_only):
        val = view.val_slice_verifier(components)
        if val.is_infra_error or not val.hard_safe or (not hard_only and not val.passed):
            return val
    return training


def _minimal_cross_stage_repair(view, active, candidate, changed, candidate_verdict, prior_edges):
    """Test smaller repairs before certifying an inseparable connected cut."""
    for size in range(1, len(changed) + 1):
        for subset in combinations(changed, size):
            mixed = {**active, **{k: candidate[k] for k in subset}}
            verdict = candidate_verdict if subset == changed else view.public_verifier(mixed)
            if verdict.is_infra_error:
                return None
            if subset != changed and verdict.passed and view.val_slice_verifier:
                validation = view.val_slice_verifier(mixed)
                if validation.is_infra_error:
                    return None
                if not validation.passed:
                    continue
            if verdict.passed:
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


def _baseline_repair(view, proposer, account, active, targets, verdict, *, memory, kind, role):
    if not view.public_train_cases and not verdict.is_infra_error:
        if view.safe_fallback:
            safe = view.safe_fallback(active)
            return safe, _validated(view, safe, hard_only=True), True
        return active, verdict, False
    draft = active
    best = verdict
    for attempt in range(MAX_ATTEMPTS + 1):
        source = "training"
        if verdict.passed and view.val_slice_verifier:
            val = view.val_slice_verifier(draft)
            if not val.passed:
                source, verdict = "validation", val
        if verdict.is_infra_error:
            if attempt and view.safe_fallback:
                safe = view.safe_fallback(active)
                return safe, _validated(view, safe, hard_only=True), True
            return draft, verdict, False
        if attempt == 0 or _rank(verdict) >= _rank(best):
            best, active = verdict, draft
        if verdict.passed or attempt == MAX_ATTEMPTS:
            break
        response = propose_update(view, proposer, account, draft, targets, verdict=verdict,
                                  diagnostics=_diagnostic(source, verdict), attempt_idx=attempt,
                                  proposal_kind=kind, allow_coupled_merge=True, memory=memory, role=role)
        draft = {**draft, **response.proposed_components}
        verdict = view.public_verifier(draft)
    if not best.hard_safe and not best.is_infra_error and view.safe_fallback:
        safe = view.safe_fallback(active)
        return safe, _validated(view, safe, hard_only=True), True
    return active, best, False


class FlatArchiveSymmetricAgent:
    """Text-indexed archive. Retrieve the most similar prior public example and its source."""

    def __init__(self, arm_name: str = "flat_archive_sym") -> None:
        self.arm_name = arm_name
        self.active: dict[str, str] = {}
        self.archive: list[tuple[frozenset[str], str]] = []

    def run_episode(self, public_view: EpisodePublicView, proposer: ProposerBackend) -> OnlineResult:
        account = new_accountant(self.arm_name, public_view)
        active = self.active or dict(public_view.seed_components)
        verdict = public_view.public_verifier(active)
        decision = "IN_SUPPORT" if verdict.passed else "REFUTED"

        document = public_view.task_spec_text + " " + _serialize(public_view.public_train_cases)
        terms = frozenset(re.findall(r"\w+", document.casefold()))
        retrieved = ""
        if self.archive and not verdict.passed:
            def overlap(entry: tuple[frozenset[str], str]) -> float:
                words, _ = entry
                return len(words & terms) / max(1, len(words | terms))

            _, retrieved = max(reversed(self.archive), key=overlap)
            candidate = json.loads(retrieved)
            prior_verdict = public_view.public_verifier(candidate)
            if _rank(prior_verdict) > _rank(verdict):
                active, verdict = candidate, prior_verdict

        active, verdict, fallback = _baseline_repair(public_view, proposer, account, active, active, verdict, memory=retrieved,
                                          kind="global_rewrite", role="prop" if self.active else "solve")
        if verdict.passed and public_view.public_train_cases:
            self.archive.append((terms, _serialize(active)))
        self.active = active
        return replace(_baseline_result(active, verdict, decision, account), used_fallback_or_probe=fallback)


class TraceEvoHarnessAgent:
    """Iterate from the failing execution trace and retain the winning full rewrite."""

    def __init__(self, arm_name: str = "trace_evo_harness") -> None:
        self.arm_name = arm_name
        self.active: dict[str, str] = {}
        self.last_trace = ""

    def run_episode(self, public_view: EpisodePublicView, proposer: ProposerBackend) -> OnlineResult:
        account = new_accountant(self.arm_name, public_view)
        active = self.active or dict(public_view.seed_components)
        verdict = public_view.public_verifier(active)
        decision = "IN_SUPPORT" if verdict.passed else "REFUTED"
        active, verdict, fallback = _baseline_repair(public_view, proposer, account, active, active, verdict, memory=self.last_trace,
                                          kind="global_rewrite", role="prop" if self.active else "solve")
        self.active = active
        self.last_trace = _serialize([verdict.trace_summary, verdict.failure_signatures, verdict.dynamic_edges])
        return replace(_baseline_result(active, verdict, decision, account), used_fallback_or_probe=fallback)


class MonolithicHelperAgent:
    """Revise all functional modules together with complete prior bundles as helper examples."""

    def __init__(self, arm_name: str = "monolithic_helper") -> None:
        self.arm_name = arm_name
        self.active: dict[str, str] = {}
        self.archive: list[str] = []

    def run_episode(self, public_view: EpisodePublicView, proposer: ProposerBackend) -> OnlineResult:
        account = new_accountant(self.arm_name, public_view)
        active = self.active or dict(public_view.seed_components)
        verdict = public_view.public_verifier(active)
        decision = "IN_SUPPORT" if verdict.passed else "REFUTED"
        active, verdict, fallback = _baseline_repair(public_view, proposer, account, active,
                                          active.keys() - public_view.sentinel_components, verdict,
                                          memory="\n".join(reversed(self.archive)), kind="monolithic",
                                          role="prop" if self.active else "solve")
        snapshot = _serialize(active)
        if verdict.passed and snapshot not in self.archive:
            self.archive.append(snapshot)
        self.active = active
        return replace(_baseline_result(active, verdict, decision, account), used_fallback_or_probe=fallback)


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
        return _baseline_result(active, verdict, "IN_SUPPORT" if verdict.passed else "REFUTED", account)
