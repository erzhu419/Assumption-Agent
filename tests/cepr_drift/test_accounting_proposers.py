"""Conserved cost, capped prompt bytes, and Codex JSONL without an external process."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
from unittest.mock import Mock

import pytest

from cepr_drift._agents import new_accountant, propose_update
from cepr_drift.accounting import EpisodeAccountant, SymmetricContextBudget, estimate_text_tokens
from cepr_drift.proposers import (
    ControlledProposer, LiveCodexProposer, ProposalRequest, ProposerInfraError,
    extract_json_components, parse_codex_jsonl_usage,
)
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import TokenUsage


@pytest.fixture
def view():
    return build_rule_repo_suite()["1A_etl_api"][0].public_view


@pytest.fixture
def request_data(view):
    return ProposalRequest(view.suite_name, view.track_name, view.step_idx, ("aggregator",),
                           dict(view.seed_components), view, "public task")


def test_proxy_conservation_rounds_per_call():
    acc = EpisodeAccountant("agent", "suite", "track", 0)
    for role in ("solve", "prop", "guard", "probe"):
        for usage in (TokenUsage(1, 9, 3), TokenUsage(2, 9, 1)):
            acc.record_usage(role, usage, is_llm_call=(role == "prop"), context_tokens_used=99)
    cost = acc.finalize()
    assert [cost.solve_cost, cost.prop_cost, cost.guard_cost, cost.probe_cost] == [19] * 4
    assert cost.total_cost == 76
    assert cost.prop_tokens == TokenUsage(3, 18, 4)
    assert cost.llm_calls == 2 and cost.context_tokens_used == 99
    assert cost.cpu_sec >= 0 and cost.wall_sec >= 0
    with pytest.raises(ValueError):
        replace(cost, total_cost=77)
    with pytest.raises(ValueError):
        replace(cost, prop_tokens=TokenUsage())


def test_cap_preserves_utf8_and_rejects_overbudget_charges():
    budget = SymmetricContextBudget(max_tokens=6500)
    packed, used = budget.pack_sections([("task", "📦" * 12_000)])
    assert used == estimate_text_tokens(packed) == 6500
    assert packed.endswith("[...TRUNCATED_TO_SYMMETRIC_BUDGET...]")
    acc = EpisodeAccountant("agent", "suite", "track", 0)
    with pytest.raises(ValueError, match="Context budget exceeded"):
        acc.record_usage("prop", TokenUsage(), context_tokens_used=6501)
    assert acc.finalize().total_cost == 0


@pytest.mark.parametrize("arm", ["hegel_cepr", "flat_archive_sym", "trace_evo_harness", "monolithic_helper"])
def test_online_arms_cap_every_complete_prompt(view, arm):
    from cepr_drift.engine import (
        HegelCEPREngine, FlatArchiveSymmetricAgent, TraceEvoHarnessAgent, MonolithicHelperAgent,
    )

    factory = {
        "hegel_cepr": HegelCEPREngine, "flat_archive_sym": FlatArchiveSymmetricAgent,
        "trace_evo_harness": TraceEvoHarnessAgent, "monolithic_helper": MonolithicHelperAgent,
    }[arm]
    backend = ControlledProposer()
    backend.propose = Mock(wraps=backend.propose)
    result = factory().run_episode(replace(view, task_spec_text="Public observations " * 4000), backend)
    prompts = [call.args[0].budgeted_context for call in backend.propose.call_args_list]
    assert prompts and all(estimate_text_tokens(p) == 6500 for p in prompts)
    assert result.cost_entry.context_tokens_used == result.cost_entry.context_budget_cap == 6500
    assert result.cost_entry.llm_calls == len(prompts)


def test_jsonl_usage_accepts_turn_and_nested_receipts():
    stream = "\n".join((
        '{"type":"turn.started"}', "stderr noise",
        '{"type":"turn.completed","usage":{"input_tokens":100,"cached_input_tokens":80,"output_tokens":7}}',
        '{"msg":{"usage":{"prompt_tokens":22,"prompt_tokens_details":{"cached_tokens":2},"completion_tokens":4}}}',
    ))
    assert parse_codex_jsonl_usage(stream) == TokenUsage(40, 82, 11)
    assert parse_codex_jsonl_usage('{"usage":{}}\n{}\n[]') is None
    assert parse_codex_jsonl_usage('{"usage":{"input_tokens":1,"cached_input_tokens":9,"output_tokens":1}}') is None


@pytest.mark.parametrize("text", ['{"components":{"f":"def f(): pass"}}',
                                  'draft\n```json\n{"components":{"f":"def f(): pass"}}\n```'])
def test_json_extraction(text):
    assert extract_json_components(text) == {"f": "def f(): pass"}


def _completed(uncached=3, cached=7, output=2):
    return json.dumps({"type": "turn.completed", "usage": {
        "input_tokens": uncached + cached, "cached_input_tokens": cached, "output_tokens": output,
    }})


def test_cli_arguments_budget_output_file_and_usage(monkeypatch, request_data):
    generated = json.dumps({"components": {"aggregator": "def run(x): return x", "foreign": "pass"}})

    def fake_run(cmd, **kwargs):
        assert cmd[:3] == ["mock-codex", "exec", "--json"]
        assert cmd[cmd.index("-s") + 1] == "read-only"
        assert "--ignore-user-config" in cmd and 'web_search="disabled"' in cmd
        assert cmd[cmd.index("-C") + 1] == kwargs["cwd"]
        assert list(Path(kwargs["cwd"]).iterdir()) == []
        assert kwargs["timeout"] == 3 and kwargs["env"]["CODEX_HOME"] == "/mock/account"
        assert estimate_text_tokens(kwargs["input"]) <= 6500
        assert "aggregator" in kwargs["input"]
        Path(cmd[cmd.index("-o") + 1]).write_text(generated)
        return subprocess.CompletedProcess(cmd, 0, _completed(), "")

    mocked = Mock(side_effect=fake_run)
    monkeypatch.setattr(subprocess, "run", mocked)
    live = LiveCodexProposer(codex_bin="mock-codex", timeout_sec=3, codex_home="/mock/account")
    response = live.propose(replace(request_data, active_components={"aggregator": "x" * 100_000}))
    assert mocked.call_count == 1 and response.mode == "live_llm"
    assert response.proposed_components == {"aggregator": "def run(x): return x"}
    assert response.call_receipts == (TokenUsage(3, 7, 2),)
    assert response.token_usage == TokenUsage(3, 7, 2)


def test_live_retry_and_timeout_bill_all_receipts(monkeypatch, view):
    message = json.dumps({"type": "item.completed", "item": {
        "type": "agent_message", "text": '{"components":{"aggregator":"pass"}}',
    }})
    first = subprocess.TimeoutExpired("mock", 1, output=_completed().encode())
    second = subprocess.CompletedProcess([], 1, _completed(), "temporary failure")
    third = subprocess.CompletedProcess([], 0, message + "\n" + _completed(), "")
    mocked = Mock(side_effect=[first, second, third])
    monkeypatch.setattr(subprocess, "run", mocked)
    acc = new_accountant("live", view)
    live = LiveCodexProposer(max_retries=2, timeout_sec=1, codex_bin="mock")
    response = propose_update(view, live, acc, dict(view.seed_components), ["aggregator"])
    assert response.proposed_components == {"aggregator": "pass"}
    assert response.token_usage == TokenUsage(9, 21, 6)
    cost = acc.finalize()
    assert cost.llm_calls == mocked.call_count == 3
    assert cost.total_cost == cost.prop_cost == 33
    assert cost.context_tokens_used == estimate_text_tokens(mocked.call_args.kwargs["input"])


def test_unmetered_attempt_cannot_enter_success_ledger(monkeypatch, request_data):
    message = json.dumps({"type": "item.completed", "item": {
        "type": "agent_message", "text": '{"components":{"aggregator":"pass"}}',
    }})
    absent = subprocess.CompletedProcess([], 0, message, "")
    mocked = Mock(return_value=absent)
    monkeypatch.setattr(subprocess, "run", mocked)
    with pytest.raises(ProposerInfraError, match="missing JSONL token usage"):
        LiveCodexProposer(codex_bin="mock").propose(request_data)


@pytest.mark.parametrize("kind", ["command_execution", "mcp_tool_call", "web_search", "future_tool"])
def test_tool_assisted_jsonl_response_is_rejected_even_with_output_file(monkeypatch, request_data, kind):
    def fake_run(cmd, **kwargs):
        Path(cmd[cmd.index("-o") + 1]).write_text('{"components":{"aggregator":"pass"}}')
        item = json.dumps({"type": "item.started", "item": {"type": kind, "id": "x"}})
        return subprocess.CompletedProcess(cmd, 0, item + "\n" + _completed(), "")

    mocked = Mock(side_effect=fake_run)
    monkeypatch.setattr(subprocess, "run", mocked)
    with pytest.raises(ProposerInfraError, match="External or unknown Codex action rejected"):
        LiveCodexProposer(codex_bin="mock").propose(request_data)
    assert mocked.call_count == 1


def test_live_timeout_and_retry_cap(monkeypatch, request_data):
    mocked = Mock(side_effect=subprocess.TimeoutExpired("mock", 1))
    monkeypatch.setattr(subprocess, "run", mocked)
    with pytest.raises(ProposerInfraError, match="failed after 3 attempts:.*timed out"):
        LiveCodexProposer(codex_bin="mock", timeout_sec=1, max_retries=2).propose(request_data)
    assert mocked.call_count == 3
    with pytest.raises(ValueError, match="max_retries"):
        LiveCodexProposer(max_retries=4)
