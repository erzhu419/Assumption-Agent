"""Public-only online CEPR controller and the four symmetric comparison arms."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import json
import re

from cepr_drift._agents import (
    OnlineResult, _baseline_result, _rank, _serialize, new_accountant, propose_update,
)
from cepr_drift.accounting import EpisodeAccountant
from cepr_drift.blanket import compute_dependency_blanket, extract_ast_impact_edges
from cepr_drift.guard_support import (
    build_support_envelope, classify_three_way_routing, evaluate_guard,
    induce_guard,
)
from cepr_drift.proposers import ProposerBackend
from cepr_drift.sandbox import code_sha256
from cepr_drift.screening import (
    RetentionAnchor, RetentionGateResult, check_feasible_twin_soundness, check_slice_identifiability,
    check_structural_violation_trigger, commit_retention_updates, evaluate_tiered_retention,
)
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
                   n.status, n.created_step) for n in nodes if n.status != "revoked_poisoned"]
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
        touched = upstream or components.keys() - view.sentinel_components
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
               cut: tuple[str, ...], refine: bool) -> None:
        nodes = graph.nodes.setdefault(component, [])
        live = [n for n in nodes if n.node_id not in graph.shadowed and n.status != "revoked_poisoned"]
        contexts = view.observable_contexts
        twins = tuple(view.feasible_twin_cases) if self.enable_perturbation_screen else ()
        matching = next((n for n in live if n.code == code), None)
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
            build_support_envelope(contexts), created_step=matching.created_step if matching else view.step_idx,
            priority=len(self._history), parent_id=matching.parent_id if matching else (live[-1].node_id if live else None),
            coupled_components=cut if component in cut else (matching.coupled_components if matching else ()),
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
        for key in sorted(targets):
            self._scope(graph, key, candidate[key], view, cut, refine)
        return graph

    def _screen(self, view: EpisodePublicView, graph: _Graph, candidate: Mapping[str, str],
                active: Mapping[str, str]) -> str:
        if not self.enable_perturbation_screen:
            return ""
        val = check_slice_identifiability(candidate, active, view.val_slice_verifier)
        if not val.passed:
            return val.reason
        return self._guard_screen(graph)

    @staticmethod
    def _guard_screen(graph: _Graph) -> str:
        for nodes in graph.live().values():
            for n in nodes:
                if n.status == "revoked_poisoned":
                    continue
                twins = check_feasible_twin_soundness(
                    lambda c: evaluate_guard(n.guard, c), graph.twins[n.node_id]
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
                challenge = view.public_verifier(witness.components)
                if not challenge.passed and not challenge.is_infra_error:
                    corroborated.add(anchor.anchor_id)
        gate = evaluate_tiered_retention(
            lambda contexts: anchor_routes[tuple(contexts)], self.anchors, view.step_idx,
            enable_revocable_retention=self.enable_revocable_retention,
            blanket_components=frozenset(targets), corroborated_anchor_ids=frozenset(corroborated),
            batch_digest=view.input_digest(),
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
                if check.is_infra_error or not check.hard_safe or (retain_soft and not check.passed):
                    return replace(gate, passed=False, reason="post_revocation_anchor_regression")
        return gate

    def _withdraw(self, graph: _Graph, view: EpisodePublicView, prior: dict[str, str],
                  cut: tuple[str, ...], verdict: VerifierVerdict
                  ) -> tuple[WithdrawalTicket, dict[str, ProbeReceipt]] | None:
        """Challenge a previously verified cut on two distinct public batches."""
        new_digest = graph.digest(self._seed, self.enable_support_gate)
        failure = view.public_verifier(prior)
        if failure.passed or failure.is_infra_error:
            return None
        prior_digest = canonical_sha256(prior)

        def receipt(digest, batch, result):
            return ProbeReceipt.create(digest, digest, batch.input_digest(), result, batch.step_idx)

        for witness in reversed(self._history):
            old_view = witness.view
            if witness.anchor.revoked or old_view.input_digest() == view.input_digest():
                continue
            _, preserved, _ = self._route(graph, old_view.observable_contexts)
            if self.enable_aufhebung_preserve and any(preserved[k] != prior[k] for k in cut):
                continue
            if any(witness.components[k] != prior[k] for k in cut):
                continue
            receipts = [
                receipt(prior_digest, old_view, old_view.public_verifier(prior)),
                receipt(new_digest, old_view, old_view.public_verifier(preserved)),
                receipt(prior_digest, view, failure), receipt(new_digest, view, verdict),
            ]
            store = {r.receipt_id: r for r in receipts}
            ticket = WithdrawalTicket.create(cut, *(r.receipt_id for r in receipts), view.step_idx)
            if validate_withdrawal_ticket(ticket, store)[0]:
                return ticket, store
        return None

    def _commit(self, graph: _Graph, view: EpisodePublicView, candidate: dict[str, str],
                targets: frozenset[str], verdict: VerifierVerdict, gate: RetentionGateResult) -> None:
        before = {n.node_id for nodes in self._graph.nodes.values() for n in nodes}
        digest = view.input_digest()
        commit_retention_updates(self.anchors, graph.nodes, gate, view.step_idx, batch_digest=digest)
        owners = tuple(n.node_id for ns in graph.nodes.values() for n in ns if n.node_id not in before)
        verify_slice = view.val_slice_verifier if self.enable_perturbation_screen else None
        # A hard invariant witnessed on a previously checked slice also survives
        # an exchange of soft utility. Keep training scores on their own scale.
        retain_slice = bool(verify_slice and verify_slice(candidate).hard_safe)

        def verify_anchor(components):
            training = view.public_verifier(components)
            if retain_slice and training.hard_safe:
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
            self._history.append(_Witness(view, dict(candidate), anchor))
        self._graph = graph

    def _result(self, components: Mapping[str, str], verdict: VerifierVerdict, decision: RoutingDecision,
                account: EpisodeAccountant, *, fallback: bool = False, withdrawals: int = 0) -> OnlineResult:
        statuses = [n.status for ns in self._graph.nodes.values() for n in ns]
        return OnlineResult(
            dict(components), decision, verdict, fallback, statuses.count("active"),
            statuses.count("demoted_limiting_case"), statuses.count("revoked_poisoned"), withdrawals,
            account.finalize(zero_llm_closed=account.llm_calls == 0 and verdict.passed),
        )

    def _fallback(self, view: EpisodePublicView, active: Mapping[str, str],
                  account: EpisodeAccountant) -> OnlineResult:
        hazards = ()
        if view.probe_interface is not None:
            hazards, usage = view.probe_interface.run_reversible_probes()
            account.record_usage("probe", usage)
        if view.suite_name == "op_plan":
            safe = get_op_plan_conservative_fallback(view.track_name, active, hazards)
        else:
            safe = get_rule_repo_conservative_fallback(view.track_name, active)
        return self._result(safe, view.public_verifier(safe), "OUT_OF_SUPPORT", account, fallback=True)

    def run_episode(self, public_view: EpisodePublicView, proposer: ProposerBackend) -> OnlineResult:
        view = public_view
        account = new_accountant(self.arm_name, view)
        if not self._seed:
            self._seed = dict(view.seed_components)
        decision, active, _ = self._route(self._graph, view.observable_contexts)
        observed = view.public_verifier(active)
        if not view.public_train_cases:
            if not observed.passed or (self.enable_support_gate and
                    (not self._history or decision != "IN_SUPPORT")):
                return self._fallback(view, active, account)
            return self._result(active, observed, decision, account)

        # Labeled counterexamples take precedence over empirical novelty. A
        # matching labeled batch is direct evidence to extend a known scope.
        if observed.is_infra_error:
            return self._result(active, observed, decision, account)
        trigger = check_structural_violation_trigger(observed, self._recent_signatures)
        signatures = self._recent_signatures + observed.failure_signatures
        self._recent_signatures = signatures[-2:] if observed.failure_signatures and not trigger.triggered else ()
        targets = frozenset(active.keys() - view.sentinel_components)
        if not trigger.triggered:
            if self._history and decision == "OUT_OF_SUPPORT":
                return self._fallback(view, active, account)
            graph = self._project(view, active, targets, (), self.enable_perturbation_screen)
            if self.enable_perturbation_screen:
                reason = self._guard_screen(graph)
                if reason:
                    return self._revise(view, proposer, account, active, observed)
            gate = self._retention(graph, view, targets, active)
            if gate.passed and self._route(graph, view.observable_contexts)[1] == active:
                self._commit(graph, view, active, targets, observed, gate)
                return self._result(active, observed, "IN_SUPPORT", account)
        return self._revise(view, proposer, account, active, observed)

    def _revise(self, view: EpisodePublicView, proposer: ProposerBackend, account: EpisodeAccountant,
                active: dict[str, str], observed: VerifierVerdict) -> OnlineResult:
        self.last_blanket = _blanket(view, active, observed, self.enable_blanket_cutoff)
        targets = self.last_blanket.reachable_components
        feedback = ""
        coupled = False
        last_verdict = observed
        for attempt in range(2):
            def draft(merge):
                response = propose_update(
                    view, proposer, account, active, targets, feedback=feedback, verdict=last_verdict,
                    attempt_idx=attempt, allow_coupled_merge=merge,
                    proposal_kind="patch" if self.enable_blanket_cutoff else "global_rewrite",
                    role="prop" if self._history else "solve",
                )
                components = {**active, **response.proposed_components}
                return components, view.public_verifier(components), response.coupled_components

            candidate, verdict, cut = draft(coupled)
            if not verdict.passed and not verdict.is_infra_error and not coupled:
                coupled = True
                last_verdict = verdict
                candidate, verdict, cut = draft(True)
            if not verdict.passed or verdict.is_infra_error:
                break
            if coupled and not cut:
                # Live proposals may identify the rewire by source alone.
                cut = tuple(sorted(k for k in targets - view.sentinel_components if candidate[k] != active[k]))
            if coupled:
                cut_set = set(cut)
                edges = (*extract_ast_impact_edges(candidate), *verdict.dynamic_edges,
                         *self.last_blanket.static_edges, *self.last_blanket.dynamic_edges)
                if (len(cut_set) < 2 or len(cut) != len(cut_set)
                        or not cut_set <= targets - view.sentinel_components
                        or not any(a in cut_set and b in cut_set and a != b for a, b in edges)):
                    break
            if check_structural_violation_trigger(verdict).triggered:
                break
            graph = self._project(view, candidate, targets, cut, bool(attempt))
            reason = self._screen(view, graph, candidate, active)
            if reason:
                feedback = f"PERTURBATION_SCREEN_FEEDBACK {reason}"
                last_verdict = verdict
                continue
            if self._route(graph, view.observable_contexts)[1] != candidate:
                break
            gate = self._retention(graph, view, targets, candidate)
            if not gate.passed:
                commit_retention_updates(self.anchors, self._graph.nodes, gate, view.step_idx,
                                         batch_digest=view.input_digest())
                if self.enable_perturbation_screen and gate.reason == "hard_safety_anchor_regression":
                    feedback = "PERTURBATION_SCREEN_FEEDBACK " + ", ".join(gate.hard_breaches)
                    last_verdict = verdict
                    continue
                break
            evidence = self._withdraw(graph, view, active, cut, verdict) if coupled else None
            if coupled and evidence is None:
                break
            self._commit(graph, view, candidate, targets, verdict, gate)
            if evidence:
                ticket, receipts = evidence
                self.receipt_store.update(receipts)
                self.withdrawal_tickets.append(ticket)
            return self._result(candidate, verdict, "REFUTED", account, withdrawals=int(bool(evidence)))
        return self._result(active, observed, "REFUTED", account)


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

        if not verdict.passed:
            response = propose_update(public_view, proposer, account, active, active,
                                      verdict=verdict, memory=retrieved, proposal_kind="global_rewrite",
                                      allow_coupled_merge=True, role="prop" if self.active else "solve")
            candidate = {**active, **response.proposed_components}
            revised = public_view.public_verifier(candidate)
            if _rank(revised) >= _rank(verdict):
                active, verdict = candidate, revised

        if verdict.passed and public_view.public_train_cases:
            self.archive.append((terms, _serialize(active)))
        self.active = active
        return _baseline_result(active, verdict, decision, account)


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
        draft, observed = active, verdict
        for attempt in range(2):
            if verdict.passed:
                break
            response = propose_update(public_view, proposer, account, draft, draft, verdict=observed,
                                      attempt_idx=attempt, proposal_kind="global_rewrite",
                                      allow_coupled_merge=True, memory=self.last_trace,
                                      role="prop" if self.active else "solve")
            draft = {**draft, **response.proposed_components}
            observed = public_view.public_verifier(draft)
            if _rank(observed) >= _rank(verdict):
                active, verdict = draft, observed
        self.active = active
        self.last_trace = _serialize([verdict.trace_summary, verdict.failure_signatures, verdict.dynamic_edges])
        return _baseline_result(active, verdict, decision, account)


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
        if not verdict.passed:
            targets = active.keys() - public_view.sentinel_components
            response = propose_update(public_view, proposer, account, active, targets, verdict=verdict,
                                      memory="\n".join(reversed(self.archive)), proposal_kind="monolithic",
                                      allow_coupled_merge=True, role="prop" if self.active else "solve")
            candidate = {**active, **response.proposed_components}
            revised = public_view.public_verifier(candidate)
            if _rank(revised) >= _rank(verdict):
                active, verdict = candidate, revised
                snapshot = _serialize(active)
                if verdict.passed and snapshot not in self.archive:
                    self.archive.append(snapshot)
        self.active = active
        return _baseline_result(active, verdict, decision, account)


class NativeClassicalAgent:
    """Execute a fixed stock implementation using only the public track identifier."""

    def __init__(self, arm_name: str = "native_classical") -> None:
        self.arm_name = arm_name

    def run_episode(self, public_view: EpisodePublicView, proposer: ProposerBackend) -> OnlineResult:
        account = new_accountant(self.arm_name, public_view)
        native = (get_op_plan_native_components if public_view.suite_name == "op_plan"
                  else get_rule_repo_native_components)
        active = native(public_view.track_name)
        verdict = public_view.public_verifier(active)
        return _baseline_result(active, verdict, "IN_SUPPORT" if verdict.passed else "REFUTED", account)
