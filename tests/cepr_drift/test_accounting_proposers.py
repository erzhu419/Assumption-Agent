"""Conserved cost, capped prompt bytes, and Codex JSONL without an external process."""

from dataclasses import replace
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from unittest.mock import Mock

import pytest

from cepr_drift._agents import new_accountant, propose_update
from cepr_drift.accounting import EpisodeAccountant, SymmetricContextBudget, estimate_text_tokens
from cepr_drift.proposers import (
    ControlledProposer, LiveCodexProposer, LiveIntegrityFailure, ProposalRequest, ProposerInfraError,
    extract_json_components, parse_codex_jsonl_usage, PaidMalformedOutput, CandidateResourceExhaustion,
)
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import TokenUsage


def mock_live(**kwargs):
    # Individual unit cases use an uncharged subprocess double. The journal integration
    # cases exercise the real budget reservation across retries, restarts and tracks.
    return LiveCodexProposer(reserve_attempt=lambda key: None, **kwargs)


@pytest.fixture
def view(simulated_provider_wire):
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
    assert parse_codex_jsonl_usage(stream) == TokenUsage(20, 80, 7)
    assert parse_codex_jsonl_usage('{"usage":{}}\n{}\n[]') is None
    assert parse_codex_jsonl_usage('{"usage":{"input_tokens":1,"cached_input_tokens":9,"output_tokens":1}}') is None


@pytest.mark.parametrize("total_field", ["input_tokens", "prompt_tokens"])
@pytest.mark.parametrize(("total", "cached", "uncached", "output", "valid"), [
    (4000, 100, 3900, 10, True),
    (4000, 100, 1, 10, False),
    (100, 101, 0, 10, False),
    (10, 11, -1, 10, False),
    (10, -1, 11, 10, False),
    (10, 0, 10, -1, False),
    (True, 0, 1, 10, False),
    (0, 0, 0, 10, False),
])
def test_redundant_input_counts_reconcile_exactly(total_field, total, cached, uncached, output, valid):
    from cepr_drift.proposers import _codex_turn_usage

    usage = {total_field: total, "cached_input_tokens": cached, "uncached_input_tokens": uncached,
             "output_tokens": output}
    receipts, conflict = _codex_turn_usage(json.dumps({"type": "turn.completed", "usage": usage}))
    assert conflict is not valid
    if valid:
        assert receipts == (TokenUsage(3900, 100, 10),)


@pytest.mark.parametrize("text", ['{"edits":{"f":"def f(): pass"}}',
                                  'draft\n```json\n{"edits":{"f":"def f(): pass"}}\n```'])
def test_json_extraction(text):
    assert extract_json_components(text) == {"f": "def f(): pass"}


def _completed(uncached=3, cached=7, output=2):
    return json.dumps({"type": "turn.completed", "usage": {
        "input_tokens": uncached + cached, "cached_input_tokens": cached, "output_tokens": output,
    }})


def test_cli_arguments_budget_output_file_and_usage(monkeypatch, request_data):
    generated = json.dumps({"edits": {"aggregator": "def run(x): return x"}})

    def fake_run(cmd, **kwargs):
        assert cmd[:3] == ["mock-codex", "exec", "--json"]
        assert cmd[cmd.index("-s") + 1] == "read-only"
        assert "--ignore-user-config" in cmd and 'web_search="disabled"' in cmd
        assert cmd[cmd.index("-C") + 1] == kwargs["cwd"]
        schema = json.loads(Path(cmd[cmd.index("--output-schema") + 1]).read_text())
        assert [x["required"] for x in schema["properties"]["edits"]["anyOf"]] == [[], ["aggregator"]]
        assert kwargs["timeout"] == 3 and kwargs["env"]["CODEX_HOME"] == "/mock/account"
        assert estimate_text_tokens(kwargs["input"]) <= 6500
        assert "aggregator" in kwargs["input"]
        Path(cmd[cmd.index("-o") + 1]).write_text(generated)
        return subprocess.CompletedProcess(cmd, 0, _completed(), "")

    mocked = Mock(side_effect=fake_run)
    monkeypatch.setattr("cepr_drift.proposers._run_process", mocked)
    live = mock_live(codex_bin="mock-codex", timeout_sec=3, codex_home="/mock/account")
    with pytest.raises(CandidateResourceExhaustion, match="required ABI"):
        live.propose(replace(request_data, active_components={"aggregator": "x" * 100_000}))
    response = live.propose(replace(request_data, budgeted_context="x" * 100_000))
    assert mocked.call_count == 1 and response.mode == "live_llm"
    assert response.proposed_components == {"aggregator": "def run(x): return x"}
    assert response.call_receipts == (TokenUsage(3, 7, 2),)
    assert response.token_usage == TokenUsage(3, 7, 2)


def test_live_retry_and_timeout_bill_all_receipts(monkeypatch, view):
    message = json.dumps({"type": "item.completed", "item": {
        "type": "agent_message", "text": '{"edits":{"aggregator":"pass"}}',
    }})
    first = subprocess.TimeoutExpired("mock", 1, output=_completed().encode())
    second = subprocess.CompletedProcess([], 1, _completed(), "temporary failure")
    third = subprocess.CompletedProcess([], 0, message + "\n" + _completed(), "")
    mocked = Mock(side_effect=[first, second, third])
    monkeypatch.setattr("cepr_drift.proposers._run_process", mocked)
    acc = new_accountant("live", view)
    live = mock_live(max_retries=2, timeout_sec=1, codex_bin="mock")
    response = propose_update(view, live, acc, dict(view.seed_components), ["aggregator"])
    assert response.proposed_components == {"aggregator": "pass"}
    assert response.token_usage == TokenUsage(9, 21, 6)
    cost = acc.finalize()
    assert cost.llm_calls == mocked.call_count == 3
    assert cost.total_cost == cost.prop_cost == 33
    assert cost.context_tokens_used == estimate_text_tokens(mocked.call_args.kwargs["input"])


def test_unmetered_attempt_cannot_enter_success_ledger(monkeypatch, request_data):
    message = json.dumps({"type": "item.completed", "item": {
        "type": "agent_message", "text": '{"edits":{"aggregator":"pass"}}',
    }})
    absent = subprocess.CompletedProcess([], 0, message, "")
    mocked = Mock(return_value=absent)
    monkeypatch.setattr("cepr_drift.proposers._run_process", mocked)
    reserve = Mock(return_value=None)
    live = LiveCodexProposer(codex_bin="mock", reserve_attempt=reserve)
    with pytest.raises(LiveIntegrityFailure, match="missing JSONL token usage"):
        live.propose(request_data)
    with pytest.raises(LiveIntegrityFailure, match="unresolved") as blocked:
        live.propose(replace(request_data, step_idx=request_data.step_idx + 1))
    assert blocked.value.attempts == 0 and not blocked.value.call_receipts
    reserve.assert_called_once()
    mocked.assert_called_once()


@pytest.mark.parametrize("kind", ["command_execution", "mcp_tool_call", "web_search", "future_tool"])
def test_tool_assisted_jsonl_response_is_rejected_even_with_output_file(monkeypatch, request_data, kind):
    def fake_run(cmd, **kwargs):
        Path(cmd[cmd.index("-o") + 1]).write_text('{"edits":{"aggregator":"pass"}}')
        item = json.dumps({"type": "item.started", "item": {"type": kind, "id": "x"}})
        return subprocess.CompletedProcess(cmd, 0, item + "\n" + _completed(), "")

    mocked = Mock(side_effect=fake_run)
    monkeypatch.setattr("cepr_drift.proposers._run_process", mocked)
    with pytest.raises(PaidMalformedOutput, match="External or unknown Codex action rejected"):
        mock_live(codex_bin="mock").propose(request_data)
    assert mocked.call_count == 1


def test_unmetered_timeout_stops_immediately(monkeypatch, request_data):
    mocked = Mock(side_effect=subprocess.TimeoutExpired("mock", 1))
    monkeypatch.setattr("cepr_drift.proposers._run_process", mocked)
    with pytest.raises(LiveIntegrityFailure, match="timeout: missing JSONL token usage"):
        mock_live(codex_bin="mock", timeout_sec=1, max_retries=2).propose(request_data)
    mocked.assert_called_once()
    with pytest.raises(ValueError, match="max_retries"):
        mock_live(max_retries=4)


def test_timeout_returns_while_separate_session_holds_cli_outputs(tmp_path, request_data, monkeypatch):
    # This fixture launches a local sleeper executable with no provider.
    pid_file = tmp_path / "detached.pid"
    wrapper = tmp_path / "mock-routed-codex"
    wrapper.write_text(
        f"#!{sys.executable}\n"
        "import os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(2)'], start_new_session=True)\n"
        f"Path({str(pid_file)!r}).write_text(str(p.pid))\n"
        f"print({_completed()!r}, flush=True)\n"
        "p.wait()\n"
    )
    wrapper.chmod(0o700)
    live = mock_live(codex_bin=str(wrapper), timeout_sec=0.15, max_retries=0)
    try:
        start = time.monotonic()
        with pytest.raises(ProposerInfraError, match="timed out") as failure:
            live.propose(request_data)
        elapsed = time.monotonic() - start
        pid = int(pid_file.read_text())
        assert os.getsid(pid) == pid  # The separate-session output holder survived the wrapper.
        assert failure.value.call_receipts == (TokenUsage(3, 7, 2),)
        assert elapsed < 0.35
    finally:
        if pid_file.exists():
            try:
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_only_distinct_completed_turns_can_be_billed():
    terminal = json.loads(_completed())
    a = dict(terminal, turn_id="a", event_id="1")
    b = dict(terminal, turn_id="b", event_id="2")
    events = [dict(a, type="thread.started"), dict(a, type="item.completed"), a,
              dict(a, event_id="again"), b, b]
    assert parse_codex_jsonl_usage("\n".join(map(json.dumps, events))) == TokenUsage(6, 14, 4)
    assert parse_codex_jsonl_usage("\n".join(map(json.dumps, events[:2]))) is None
    assert parse_codex_jsonl_usage(_completed() + "\n" + _completed()) == TokenUsage(3, 7, 2)


def test_last_valid_json_survives_prose_braces_and_multiple_fences():
    msg = """{names} Draft:
```json
{"edits":{"a":"old"}}
```
Another } thought {bad}:
```
{"edits":{"a":"x = {'a': '}'}"}}
```
{irrelevant}"""
    assert extract_json_components(msg) == {"a": "x = {'a': '}'}"}


def test_invalid_responses_conserve_known_usage_before_retry_and_error(monkeypatch, view):
    acc = new_accountant("live", view)
    attempts = []
    def malformed(cmd, **kwargs):
        attempts.append(acc.llm_calls)
        return subprocess.CompletedProcess(cmd, 0, _completed(30, 4, 5), "")

    monkeypatch.setattr("cepr_drift.proposers._run_process", malformed)
    with pytest.raises(PaidMalformedOutput) as raised:
        propose_update(view, mock_live(max_retries=1), acc, dict(view.seed_components), ["aggregator"])
    err = raised.value
    assert attempts == [0, 1]
    assert err.accumulated_calls == err.attempts == err.cost_entry.llm_calls == 2
    assert err.accumulated_usage == err.cost_entry.prop_tokens == TokenUsage(60, 8, 10)
    assert err.cost_entry.prop_cost == 100
    assert err.cost_entry.provider_input_tokens == 68


def test_partial_timeout_and_unmetered_429_preserve_known_cost(monkeypatch, view):
    attempts = [
        subprocess.TimeoutExpired("mock", 1, output=(_completed() + '\n{"type":').encode()),
        subprocess.CompletedProcess([], 1, "", "429 rate limit"),
    ]
    mocked = Mock(side_effect=attempts)
    monkeypatch.setattr("cepr_drift.proposers._run_process", mocked)
    acc = new_accountant("live", view)
    with pytest.raises(LiveIntegrityFailure) as failure:
        propose_update(view, mock_live(max_retries=2), acc, dict(view.seed_components), ["aggregator"])
    cost = failure.value.cost_entry
    assert mocked.call_count == failure.value.attempts == cost.proposer_attempts == 2
    assert failure.value.unmetered_attempts == cost.unmetered_attempts == 1
    assert cost.llm_calls == 1
    assert cost.provider_input_tokens == 10
    assert 0 < cost.context_tokens_used <= 6500
    assert cost.prop_cost == TokenUsage(3, 7, 2).proxy_v2_cost


def test_overlapping_accountants_own_disjoint_thread_intervals(monkeypatch):
    from cepr_drift.accounting import charge_subprocess_cpu
    clock = iter([0.0, 2.0, 7.0, 11.0])
    monkeypatch.setattr("cepr_drift.accounting.time.thread_time", lambda: next(clock))
    outer = EpisodeAccountant("outer", "s", "t", 0)
    inner = EpisodeAccountant("inner", "s", "t", 0)
    charge_subprocess_cpu(3.0)
    assert inner.finalize().cpu_sec == 8.0
    assert outer.finalize().cpu_sec == 6.0


def test_abi_and_full_source_survive_large_history_and_spec(monkeypatch, view):
    backend = Mock()
    backend.mode = "controlled_proposer"
    from cepr_drift.proposers import ProposalResponse
    backend.propose.return_value = ProposalResponse({}, TokenUsage(), "", backend.mode)
    source = {"aggregator": "def f(): return 'TAIL_REQUIRED'"}
    v = replace(view, task_spec_text="X" * 70_000)
    acc = new_accountant("learned", v)
    propose_update(v, backend, acc, source, source, memory="H" * 40_000, diagnostics={"kind": "validation"})
    prompt = backend.propose.call_args.args[0].budgeted_context
    assert prompt.index("Execution ABI") < prompt.index("Interfaces") < prompt.index("TAIL_REQUIRED")
    assert prompt.index("TAIL_REQUIRED") < prompt.index("Public specification")
    assert acc.finalize().context_tokens_used <= 6500


@pytest.mark.parametrize(("source", "cases_attr", "heading"), [
    ("twin", "feasible_twin_cases", "Feasible twin cases"),
    ("validation", "public_val_slices", "Validation slices"),
])
def test_failed_validation_payload_has_head_priority(view, source, cases_attr, heading):
    backend = ControlledProposer()
    backend.propose = Mock(wraps=backend.propose)
    v = replace(view, task_spec_text="optional context " * 5000)
    acc = new_accountant("public", v)
    propose_update(v, backend, acc, dict(v.seed_components), ["aggregator"], diagnostics={"source": source})
    prompt = backend.propose.call_args.args[0].budgeted_context
    from cepr_drift._agents import _serialize
    evidence = _serialize(getattr(v, cases_attr))
    assert prompt.index("Current components") < prompt.index(heading) < prompt.index(evidence, prompt.index(heading))
    assert prompt.index(evidence, prompt.index(heading)) < prompt.index("Public specification")
    acc.finalize()


def test_callback_free_error_replay_conserves_unmetered_attempt_and_cpu(view):
    backend = Mock(mode="live_llm")
    backend.propose.side_effect = ProposerInfraError("429 then invalid response", (TokenUsage(10, 2, 3),), 2, 1, .25)
    acc = new_accountant("live", view)
    with pytest.raises(ProposerInfraError) as failure:
        propose_update(view, backend, acc, dict(view.seed_components), ["aggregator"])
    cost = failure.value.cost_entry
    assert cost.proposer_attempts == 2 and cost.llm_calls == cost.unmetered_attempts == 1
    assert cost.cpu_sec >= .25 and cost.provider_input_tokens == 12


@pytest.mark.parametrize("schema_mode", ["strict_sparse", "prompt_sparse"])
def test_sparse_permissions_and_delivery_receipts_for_both_cli_modes(view, monkeypatch, schema_mode):
    active = dict(view.seed_components)
    output = json.dumps({"edits": {"parser": "def parse(payload): return []"}})
    cli = Mock(return_value=subprocess.CompletedProcess([], 0, "\n".join([
        json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": output}}),
        _completed(10, 3, 5),
    ]), ""))
    monkeypatch.setattr("cepr_drift.proposers._run_process", cli)
    live = mock_live()
    live._supports_schema = schema_mode == "strict_sparse"
    v = replace(view, task_spec_text="x" * 80000)
    account = new_accountant("test", v)
    # "aggregator" is a focus hint. Every arm can patch another component.
    result = propose_update(v, live, account, active, ["aggregator"])
    assert result.proposed_components == {"parser": "def parse(payload): return []"}
    assert {**active, **result.proposed_components}["aggregator"] == active["aggregator"]
    cost = account.finalize()
    assert cost.schema_mode == schema_mode
    assert cost.output_bytes == len(output.encode())
    assert (cost.actual_provider_input_tokens, cost.actual_provider_cached_tokens,
            cost.actual_provider_output_tokens) == (13, 3, 5)
    assert "Interfaces" in cost.sections_surviving_truncation
    assert "Public specification" in cost.sections_surviving_truncation
    assert "Observations" not in cost.sections_surviving_truncation
    assert extract_json_components('{"edits":{}}') == {}
