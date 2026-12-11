from dataclasses import replace

import pytest

from cepr_drift.engine import FlatArchiveSymmetricAgent, MonolithicHelperAgent, NativeClassicalAgent, TraceEvoHarnessAgent
from cepr_drift.proposers import ControlledProposer, ProposalResponse
from cepr_drift.suites.op_plan import build_op_plan_suite
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import TokenUsage, VerifierVerdict


def _slice(template, label):
    def verify(sources):
        ok = sources["rule"] == label
        return VerifierVerdict(True, (), float(ok), ok,
                               () if ok else ("rule:mismatch",), f"rule observed {sources['rule']}")

    return replace(template, task_spec_text="apply public rule", public_train_cases=({"rule": label},),
                   public_verifier=verify, val_slice_verifier=None, component_interfaces=(("rule", "f()"),),
                   seed_components=(("rule", "seed"), ("sentinel", "untouched")),
                   sentinel_components=frozenset(["sentinel"]))


class _PublicExamplesProposer:
    def __init__(self, fail_first=False):
        self.fail_first = fail_first
        self.requests = []

    def propose(self, request):
        self.requests.append(request)
        code = request.public_view.public_train_cases[0]["rule"]
        if self.fail_first and request.attempt_idx == 0:
            code = "tentative"
        return ProposalResponse({"rule": code}, TokenUsage(output=1), code, "controlled_proposer")


@pytest.mark.parametrize("agent_type", [FlatArchiveSymmetricAgent, TraceEvoHarnessAgent, MonolithicHelperAgent])
def test_initial_fit_is_solve_and_subsequent_revision_is_prop(agent_type):
    view = build_rule_repo_suite()["1A_etl_api"][0].public_view
    agent, backend = agent_type(), _PublicExamplesProposer()
    first = agent.run_episode(_slice(view, "first"), backend).cost_entry
    second = agent.run_episode(_slice(view, "second"), backend).cost_entry
    assert first.total_cost == first.solve_cost > 0 and first.prop_cost == 0
    assert second.total_cost == second.prop_cost > 0 and second.solve_cost == 0


def test_flat_archive_retrieves_earlier_rule_without_proposal():
    view = build_rule_repo_suite()["1A_etl_api"][0].public_view
    flat = FlatArchiveSymmetricAgent()
    backend = _PublicExamplesProposer()
    for label in ("first", "second", "first"):
        result = flat.run_episode(_slice(view, label), backend)
        assert result.public_verdict.passed
    assert len(backend.requests) == 2
    assert result.components["rule"] == "first" and result.cost_entry.zero_llm_closed


def test_trace_rewrite_retries_with_observed_trace_and_draft_source():
    view = build_rule_repo_suite()["1A_etl_api"][0].public_view
    backend = _PublicExamplesProposer(fail_first=True)
    result = TraceEvoHarnessAgent().run_episode(_slice(view, "fixed"), backend)
    first, retry = backend.requests
    assert result.public_verdict.passed and result.cost_entry.llm_calls == 2
    assert first.active_components["rule"] == "seed" and retry.active_components["rule"] == "tentative"
    assert "rule observed tentative" in retry.budgeted_context
    assert retry.last_verdict.failure_signatures == ("rule:mismatch",)
    assert result.preserved_node_count == 0


def test_monolithic_prompts_with_complete_historical_helper_bundles():
    view = build_rule_repo_suite()["1A_etl_api"][0].public_view
    mono, backend = MonolithicHelperAgent(), _PublicExamplesProposer()
    for label in ("first", "second", "third"):
        result = mono.run_episode(_slice(view, label), backend)
        assert result.public_verdict.passed and result.components["sentinel"] == "untouched"
    last = backend.requests[-1]
    assert last.proposal_kind == "monolithic" and last.target_components == ("rule",)
    memory = last.budgeted_context.split("### Retrieved history")[-1]
    assert '"rule":"first"' in memory and '"rule":"second"' in memory


def test_native_deploys_actual_stock_sources_in_both_suites():
    for stream in (build_rule_repo_suite() | build_op_plan_suite()).values():
        agent = NativeClassicalAgent()
        result = agent.run_episode(stream[0].public_view, ControlledProposer())
        assert result.components == stream[0].native_classical_components
        assert result.cost_entry.total_cost == result.cost_entry.llm_calls == 0
        assert result.cost_entry.cpu_sec > 0 and result.cost_entry.wall_sec > 0
