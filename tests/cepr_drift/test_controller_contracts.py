from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import subprocess

import pytest

from cepr_drift.engine import (
    FlatArchiveSymmetricAgent, HegelCEPREngine, MonolithicHelperAgent, SelectiveFlatArchiveAgent, TraceEvoHarnessAgent,
)
from cepr_drift.guard_support import build_support_envelope, classify_three_way_routing
from cepr_drift.proposers import ControlledProposer, LiveCodexProposer, ProposalResponse
from cepr_drift.suites import QUEUE_COMPONENT
from cepr_drift.suites.op_plan import build_op_plan_suite
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import HypothesisNode, LogicalGuard, TokenUsage, VerifierVerdict, canonical_sha256, validate_withdrawal_ticket


def check(ok, signature="rule:mismatch", *, hard_safe=True):
    return VerifierVerdict(hard_safe, () if hard_safe else (signature,), float(ok), ok,
                           () if ok else (signature,), signature)


def single_rule():
    base = build_rule_repo_suite()["1A_etl_api"][0].public_view
    return replace(base, public_train_cases=({"input": 1},), public_val_slices=({"input": 2},),
                   component_interfaces=(("rule", "def f(x)"),), seed_components=(("rule", "seed"),),
                   sentinel_components=frozenset(), feasible_twin_cases=(), twin_contexts=(),
                   twin_verifier=None, safe_fallback=None)


class Repair:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.requests = []

    def propose(self, request):
        self.requests.append(request)
        return ProposalResponse(next(self.outputs), TokenUsage(output=1), "{}", "controlled_proposer")


@pytest.mark.parametrize("agent_type", [HegelCEPREngine, FlatArchiveSymmetricAgent,
                                        SelectiveFlatArchiveAgent, TraceEvoHarnessAgent, MonolithicHelperAgent])
@pytest.mark.parametrize("source", ["training", "validation"])
def test_learned_arms_can_retry_under_identical_public_contract(agent_type, source):
    view = replace(single_rule(), public_verifier=lambda c: check(c["rule"] == "fit" or
                   (source == "validation" and c["rule"] == "partial")),
                   val_slice_verifier=lambda c: check(c["rule"] == "fit", "rule:slice"))
    backend = Repair([{"rule":"partial"}, {"rule":"fit"}])
    result = agent_type().run_episode(view, backend)
    first, second = backend.requests
    assert [r.attempt_idx for r in backend.requests] == [0, 1]
    assert all(r.public_view.val_slice_verifier is view.val_slice_verifier for r in backend.requests)
    assert second.active_components == {"rule": "partial"}
    assert second.diagnostics["source"] == source
    assert result.public_verdict.passed and result.cost_entry.context_budget_cap == 6500
    assert not result.withdrawal_count
    if agent_type is HegelCEPREngine:
        assert second.last_verdict == view.public_verifier(second.active_components)
        assert not first.allow_coupled_merge and not second.allow_coupled_merge


def test_sparse_retries_require_withdrawal_for_all_edits_since_the_incumbent():
    cut = ("filter_eval", "query_planner")

    class SplitRepair(ControlledProposer):
        def propose(self, request):
            # Submit the known two-component repair one component at a time.
            response = super().propose(replace(request, allow_coupled_merge=True))
            key = cut[request.attempt_idx]
            return replace(response, proposed_components={key: response.proposed_components[key]})

    engine = HegelCEPREngine()
    proposer = ControlledProposer()
    for batch in build_rule_repo_suite()["1C_micro_repo"]:
        if batch.event_type.startswith("E4"):
            break
        engine.run_episode(batch.public_view, proposer)
    view = batch.public_view
    incumbent = engine._route(engine._graph, view.observable_contexts)[1]
    result = engine.run_episode(view, SplitRepair())
    assert result.public_verdict.passed and result.cost_entry.proposer_attempts == 2
    assert result.withdrawal_count == 1
    ticket = engine.withdrawal_tickets[-1]
    assert ticket.withdrawn_cut == cut
    failure = engine.receipt_store[ticket.rho_fail]
    assert failure.node_digest == canonical_sha256(incumbent)
    assert failure.verdict == view.public_verifier(incumbent)


def test_retention_veto_retries_the_screened_draft_and_falls_back_to_the_incumbent():
    engine = HegelCEPREngine()
    bootstrap = replace(single_rule(), public_verifier=lambda c: check(True),
                        public_val_slices=(), val_slice_verifier=None)
    engine.run_episode(bootstrap, Repair([]))
    learned = replace(bootstrap, step_idx=1, public_train_cases=({"input": 2},),
                      public_verifier=lambda c: check(c["rule"] == "fit"))
    engine.run_episode(learned, Repair([{"rule": "fit"}]))
    graph = engine._graph.copy()

    def fallback(components):
        assert components == {"rule": "fit"}
        return {"rule": "stop"}

    drift = replace(learned, step_idx=2, public_train_cases=({"input": 3},),
                    public_verifier=lambda c: check(c["rule"] == "draft", hard_safe=c["rule"] != "fit"),
                    safe_fallback=fallback)
    proposer = Repair([{"rule": "draft"}, {}])
    result = engine.run_episode(drift, proposer)
    first, retry = proposer.requests
    assert first.active_components == {"rule": "fit"} and retry.active_components == {"rule": "draft"}
    assert retry.diagnostics["source"] == "retention" and retry.last_verdict == check(True)
    assert result.used_fallback_or_probe and result.components == {"rule": "stop"}
    assert engine._graph == graph
    assert engine.anchors[-1].conflict_steps == {2}


def test_failed_hard_revalidation_cannot_extend_support_or_return_refuted_code():
    checks = []
    def validate(active):
        checks.append(active["rule"])
        return check(False, "rule:hard_failure", hard_safe=active["rule"] == "stop")
    view = replace(single_rule(), public_verifier=lambda c: check(c["rule"] == "fit"),
                   val_slice_verifier=lambda c: check(c["rule"] == "fit"))
    engine = HegelCEPREngine()
    engine.run_episode(view, Repair([{"rule":"fit"}]))
    anchors = list(engine.anchors)
    graph = engine._graph.digest(engine._seed, True)
    failed = replace(view, public_train_cases=({"input": 7},), val_slice_verifier=validate,
                     safe_fallback=lambda _: {"rule":"stop"})
    result = engine.run_episode(failed, Repair([{}, {}]))
    assert result.components == {"rule": "stop"} and result.routing_decision == "REFUTED"
    assert result.used_fallback_or_probe and result.public_verdict.hard_safe
    assert checks[0] == "fit" and checks[-1] == "stop"
    assert engine.anchors == anchors and engine._graph.digest(engine._seed, True) == graph


def test_all_live_arms_render_identical_execution_abi_and_edit_schema(monkeypatch, simulated_provider_wire):
    batch = build_rule_repo_suite()["1A_etl_api"][0]
    view = batch.public_view
    seed = dict(view.seed_components)
    solution = {k: src for k, src in batch.native_classical_components.items() if seed[k] != src}
    delivery = []

    def fake_cli(cmd, *, input, **kwargs):
        instructions = input.split("\n\n### Interfaces\n", 1)[0]
        schema = json.loads(Path(cmd[cmd.index("--output-schema") + 1]).read_text())
        delivery.append((instructions, schema))
        # Force one public-verifier retry in every arm.
        edits = {} if len(delivery) % 2 else solution
        Path(cmd[cmd.index("-o") + 1]).write_text(json.dumps({"edits": edits}))
        usage = {"input_tokens": 10, "output_tokens": 2}
        return subprocess.CompletedProcess(cmd, 0, json.dumps({"type": "turn.completed", "usage": usage}), "")

    monkeypatch.setattr("cepr_drift.proposers._run_process", fake_cli)
    for agent in (HegelCEPREngine(), SelectiveFlatArchiveAgent(), FlatArchiveSymmetricAgent(),
                  TraceEvoHarnessAgent(), MonolithicHelperAgent()):
        live = LiveCodexProposer(codex_bin="mock", reserve_attempt=lambda _: None)
        result = agent.run_episode(view, live)
        assert result.public_verdict.passed and result.cost_entry.proposer_attempts == 2

    first, schema = delivery[0]
    assert len(delivery) == 10 and all(pair == (first, schema) for pair in delivery)
    restrictions = first.split("No ", 1)[1].split(".", 1)[0]
    for rule in ("classes", "yield", "leading-underscore names", "_helper", "type", "getattr", "format"):
        assert rule in restrictions
    assert "Use isinstance for type checks" in first
    assert "Cross-component rewiring is allowed on every attempt." in first
    assert "Return sparse edits. Omitted components retain their current implementation." in first
    editable = sorted(seed)
    assert f"Editable keys: {', '.join(editable)}." in first
    alternatives = schema["properties"]["edits"]["anyOf"]
    assert {tuple(alt["required"]) for alt in alternatives} == {
        subset for size in range(len(editable) + 1) for subset in combinations(editable, size)
    }
    for alt in alternatives:
        assert alt["additionalProperties"] is False
        assert alt["properties"] == {k: {"type": "string"} for k in alt["required"]}


def test_split_dispatch_never_combines_a_rewire_with_stale_partner():
    view = single_rule()
    ctx = view.observable_contexts
    env = build_support_envelope(ctx)
    def node(k, code, priority, joint=""):
        return HypothesisNode(k + code, k, code, code, LogicalGuard(), env, priority=priority,
                              coupled_components=("a","b") if joint else (), coupled_bundle_id=joint,
                              witness_contexts=ctx)
    a, b = node("a", "joint-a", 4, "pair"), node("b", "joint-b", 4, "pair")
    old_a, old_b = node("a", "legacy-a", 1), node("b", "legacy-b", 5)
    for kwargs in ({}, {"enable_support_gate":False}, {"last_verdict":check(False)}):
        _, chosen, _ = classify_three_way_routing({"a":[a, old_a], "b":[old_b, b]}, ctx, **kwargs)
        assert chosen == {"a":old_a, "b":old_b}
    assert classify_three_way_routing({"a":[a], "b":[b]}, ctx)[1] == {"a":a, "b":b}


def test_empty_history_grid_field_uses_temporary_probe_fallback():
    stream = build_op_plan_suite()["2B_interactive_plan_drift"]
    stress = next(b for b in stream if b.is_ood)
    bootstrap = stream[0].public_view
    direct = replace(stress.public_view, seed_components=bootstrap.seed_components)
    assert direct.probe_interface and direct.safe_fallback
    engine = HegelCEPREngine()
    cold = engine.run_episode(direct, Repair([]))
    assert cold.routing_decision == "OUT_OF_SUPPORT" and cold.used_fallback_or_probe
    assert cold.chosen_action == "probe_assisted_fallback" and direct.probe_interface.probes_used > 0
    assert "No verified field policy" in cold.public_verdict.trace_summary
    assert stress.private_oracle(cold.components).hard_safe
    assert not engine.anchors and not engine.nodes_by_component


def test_learned_grid_envelope_routes_field_batches():
    stream = build_op_plan_suite()["2B_interactive_plan_drift"]
    learned = HegelCEPREngine()
    backend = ControlledProposer()
    for batch in stream:
        result = learned.run_episode(batch.public_view, backend)
        if batch.is_ood:
            assert result.routing_decision == "OUT_OF_SUPPORT" and result.used_fallback_or_probe
            assert batch.public_view.probe_interface.probes_used > 0
        elif not batch.public_view.public_train_cases:
            assert result.routing_decision == "IN_SUPPORT" and not result.used_fallback_or_probe


def test_initial_full_check_and_scoped_repair_protect_outside_writes():
    stream = build_rule_repo_suite()["1A_etl_api"]
    class OutOfScope(ControlledProposer):
        def propose(self, req):
            response = super().propose(req)
            injected = {QUEUE_COMPONENT:"def overdue_ids(queue, now): return []",
                        "telemetry_sentinel":"def summarize_ping(ping): return {}"}
            return replace(response, proposed_components={**response.proposed_components, **injected})
    engine, backend = HegelCEPREngine(), ControlledProposer()
    for batch in stream:
        if batch.event_type.startswith("E3"):
            backend = OutOfScope()
        result = engine.run_episode(batch.public_view, backend)
        if batch.event_type.startswith("E3"):
            outside = {QUEUE_COMPONENT, *batch.public_view.sentinel_components}
            assert engine.last_blanket.reachable_components.isdisjoint(outside)
            for k in outside:
                assert result.components[k] == stream[0].native_classical_components[k]
            assert result.used_fallback_or_probe and not batch.private_oracle(result.components).passed
            assert not any(w.view is batch.public_view for w in engine._history)
            break


@pytest.mark.parametrize("rename_diagnostic", [False, True])
def test_first_draft_rewire_still_requires_verified_withdrawal(rename_diagnostic):
    stream = build_rule_repo_suite()["1C_micro_repo"]
    engine = HegelCEPREngine()
    class FirstDraft(ControlledProposer):
        mode = "live_llm"  # In-process live backend double; no provider is launched.

        def propose(self, request):
            # A live backend can supply the whole repair without declaring a cut.
            assert request.attempt_idx == 0 and request.allow_coupled_merge
            result = super().propose(request)
            return replace(result, coupled_components=())
    for batch in stream:
        if batch.event_type.startswith("E4"):
            view = batch.public_view
            if rename_diagnostic:
                verify = view.public_verifier
                def reword(components):
                    verdict = verify(components)
                    return replace(verdict, failure_signatures=tuple(
                        s.partition(":")[0] + ":changed_wording" for s in verdict.failure_signatures))
                view = replace(view, public_verifier=reword)
            count = len(engine.withdrawal_tickets)
            result = engine.run_episode(view, FirstDraft())
            assert result.withdrawal_count == 1 and result.cost_entry.llm_calls == 1
            assert len(engine.withdrawal_tickets) == count + 1
            ticket = engine.withdrawal_tickets[-1]
            assert len(ticket.withdrawn_cut) == 2
            assert validate_withdrawal_ticket(ticket, engine.receipt_store,
                                              node_provenance=engine.receipt_node_provenance) == (True, "ok")
            if rename_diagnostic:
                assert all(s.endswith(":changed_wording") for s in
                           engine.receipt_store[ticket.rho_fail].verdict.failure_signatures)
            assert batch.private_oracle(result.components).passed
            break
        engine.run_episode(batch.public_view, ControlledProposer())


@pytest.mark.parametrize("fallback_infra", [False, True])
def test_grid_repair_verifier_outage_after_refutation_scores_only_fallback(fallback_infra):
    from cepr_drift.runner import _evaluate

    batch = build_op_plan_suite()["2B_interactive_plan_drift"][0]
    incumbent = dict(batch.public_view.seed_components)
    fallback = dict(batch.native_classical_components)
    repair = {"macro_planner": "def plan_box_trajectory(grid_spec): return {}"}
    outage = replace(check(False, "timeout", hard_safe=False), is_infra_error=True)
    verified, scored = [], []
    def verify(components):
        verified.append(dict(components))
        if components == incumbent:
            return check(False, "macro_planner:unsafe", hard_safe=False)
        if components == fallback and not fallback_infra:
            return check(True)
        return outage
    def score(components):
        scored.append(components)
        return batch.private_oracle(components)

    view = replace(batch.public_view, public_verifier=verify, public_val_slices=(),
                   val_slice_verifier=None, safe_fallback=lambda _: fallback)
    engine = HegelCEPREngine()
    backend = Repair([repair])
    backend.mode = "controlled_proposer"
    labels = {"arm_name": engine.arm_name, "track_name": view.track_name, "suite_name": view.suite_name}
    row = _evaluate(replace(batch, public_view=view, private_oracle=score), engine, backend, labels)
    assert verified == [incumbent, {**incumbent, **repair}, fallback]
    assert row["used_fallback_or_probe"] and not engine.anchors
    assert row["private_verdict"]["is_infra_error"] == fallback_infra
    assert scored == ([] if fallback_infra else [fallback])
    assert row["private_completed_pass"] == (not fallback_infra)


def test_short_probe_budget_always_leaves_a_verified_return_route():
    from cepr_drift.suites.grid_probe import ReversibleGridProbeInterface
    grid = {"height": 2, "width": 8, "agent": [0, 0], "box": [1, 6],
            "walls": [[1, 1]], "special_tiles": {"0,6": "?"}}
    probe = ReversibleGridProbeInterface(grid, (), max_probe_steps=5)
    _, usage = probe.run_reversible_probes()
    assert probe.position == probe.origin and 0 < probe.probes_used <= 5
    assert usage.output == 8 * probe.probes_used
