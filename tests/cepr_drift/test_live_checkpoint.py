import json
import subprocess
from dataclasses import replace
from io import BytesIO
from unittest.mock import Mock

import pytest

from cepr_drift._agents import _baseline_result, new_accountant, propose_update
from cepr_drift.checkpoint import BlockJournal, EpisodeJournal
from cepr_drift.live_transport import ATTEMPT_ALLOWANCE, OneResponse
from cepr_drift.proposers import LiveIntegrityFailure
from cepr_drift.runner import run_benchmark, _without_timings
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import VerifierVerdict, canonical_sha256


@pytest.fixture
def live_stream(monkeypatch, simulated_provider_wire):
    ok = VerifierVerdict(True, (), 1.0, True, (), "ok")
    def fixtures(seed):
        stream = build_rule_repo_suite(seed)["1A_etl_api"][:7]
        return {"1A_etl_api": [replace(b, private_oracle=lambda components: ok) for b in stream]}

    class StatefulAgent:
        arm_name = "flat_archive_sym"
        def __init__(self):
            self.active = {}

        def run_episode(self, view, proposer):
            acc = new_accountant(self.arm_name, view)
            self.active = self.active or dict(view.seed_components)
            response = propose_update(view, proposer, acc, self.active, ["aggregator"])
            self.active.update(response.proposed_components)
            return _baseline_result(self.active, ok, "IN_SUPPORT", acc)

    monkeypatch.setitem(__import__("cepr_drift.runner", fromlist=["SUITES"]).SUITES, "rule_repo", fixtures)
    monkeypatch.setattr("cepr_drift.runner._new_agent", lambda _: StatefulAgent())
    return dict(suites=["rule_repo"], arms=["flat_archive_sym"], mode="live_llm",
                max_live_calls=32, max_spend_proxy=32 * ATTEMPT_ALLOWANCE)


def _result(index, *, valid=True):
    output = json.dumps({"edits": {"aggregator": f"def test(): return {index}"}}) if valid else "bad"
    message = {"type": "item.completed", "item": {"type": "agent_message", "text": output}}
    usage = {"type": "turn.completed", "usage": {"input_tokens": 13, "output_tokens": 2}}
    return subprocess.CompletedProcess([], 0, json.dumps(message) + "\n" + json.dumps(usage), "")


def _read_journal(path, *, episodes, attempts):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    usage = [r for r in records if r.get("kind") == "attempt_usage"]
    assert len(usage) == len({tuple(r["attempt_key"]) for r in usage}) == attempts
    assert len([r for r in records if "row" in r]) == episodes
    reservations = [r for r in records if r.get("kind") == "attempt_reservation"]
    assert len({tuple(r["attempt_key"]) for r in reservations}) == len(reservations)
    assert len(records) == 1 + attempts + episodes + len(reservations)
    return usage


@pytest.mark.parametrize(("effort", "override", "expected"), [
    ("medium", None, 120.0), ("xhigh", None, 300.0), ("max", None, 300.0),
    ("ultra", None, 300.0), ("max", 415.5, 415.5),
])
def test_live_proposer_timeout_reaches_process(tmp_path, monkeypatch, live_stream, effort, override, expected):
    process = Mock(return_value=_result(0))
    monkeypatch.setattr("cepr_drift.proposers._run_process", process)
    options = {**live_stream, "max_live_calls": 1, "checkpoint_jsonl": tmp_path / "timeout.jsonl"}
    run_benchmark(**options, reasoning_effort=effort, proposer_timeout_sec=override)
    process.assert_called_once()
    assert process.call_args.kwargs["timeout"] == expected


def test_partial_live_resume_never_reissues_completed_calls(tmp_path, monkeypatch, live_stream):
    path = tmp_path / "journal.jsonl"
    mocked = Mock(side_effect=[_result(0), _result(1), KeyboardInterrupt()])
    monkeypatch.setattr("cepr_drift.proposers._run_process", mocked)
    with pytest.raises(KeyboardInterrupt):
        run_benchmark(**live_stream, checkpoint_jsonl=path)
    _read_journal(path, episodes=2, attempts=2)
    with path.open("ab") as f:
        f.write(b'{"torn":')
    mocked.reset_mock(side_effect=True)
    mocked.side_effect = [_result(i) for i in range(3, 7)]
    resumed = run_benchmark(**live_stream, checkpoint_jsonl=path, proposer_timeout_sec=180.0)
    mocked.assert_not_called()
    assert resumed["spend"]["unreconciled_reservations_proxy"] == ATTEMPT_ALLOWANCE
    assert resumed["episodes"][2]["failure_category"] == "provider_transport_outage"
    assert resumed["status"] == "halted_integrity_failure" and len(resumed["episodes"]) == 3
    _read_journal(path, episodes=3, attempts=2)
    mocked.reset_mock(side_effect=True)
    again = run_benchmark(**live_stream, checkpoint_jsonl=path)
    mocked.assert_not_called()
    assert again["evidence_sha256"] == resumed["evidence_sha256"]
    assert again["content_sha256"] == resumed["content_sha256"]
    _read_journal(path, episodes=3, attempts=2)
    with pytest.raises(ValueError, match="configuration"):
        run_benchmark(**live_stream, checkpoint_jsonl=path, seed=43)


def test_resume_stops_after_unmetered_cli_schema_error(tmp_path, monkeypatch, live_stream):
    path = tmp_path / "older-cli.jsonl"
    unsupported = subprocess.CompletedProcess([], 2, "", "unexpected argument --output-schema")
    first = Mock(side_effect=[unsupported, _result(0)])
    monkeypatch.setattr("cepr_drift.proposers._run_process", first)
    append = EpisodeJournal.append
    def interrupt_before_retry(journal, row):
        append(journal, row)
        if row.get("kind") == "attempt_usage":
            raise KeyboardInterrupt
    with monkeypatch.context() as mp:
        mp.setattr(EpisodeJournal, "append", interrupt_before_retry)
        with pytest.raises(KeyboardInterrupt):
            run_benchmark(**live_stream, checkpoint_jsonl=path)
    _read_journal(path, episodes=0, attempts=1)
    report = run_benchmark(**live_stream, checkpoint_jsonl=path)
    first.assert_called_once()
    assert report["status"] == "halted_integrity_failure"
    assert report["overall"]["flat_archive_sym"]["total_llm_calls"] == 0
    assert report["spend"]["live_launches"] == 1


@pytest.mark.parametrize("crash_at", ["before_retry", "before_episode_append"])
def test_crash_between_attempt_and_episode_append_conserves_cost(tmp_path, monkeypatch, live_stream, crash_at):
    path = tmp_path / "interrupted.jsonl"
    append = EpisodeJournal.append

    def interrupted(journal, record):
        if crash_at == "before_episode_append" and "row" in record:
            raise KeyboardInterrupt
        append(journal, record)
        if crash_at == "before_retry" and record.get("kind") == "attempt_usage":
            raise KeyboardInterrupt

    with monkeypatch.context() as mp:
        mp.setattr(EpisodeJournal, "append", interrupted)
        cli = Mock(side_effect=[_result(0, valid=False), _result(0)])
        mp.setattr("cepr_drift.proposers._run_process", cli)
        with pytest.raises(KeyboardInterrupt):
            run_benchmark(**live_stream, checkpoint_jsonl=path)
    persisted = 1 if crash_at == "before_retry" else 2
    attempts = _read_journal(path, episodes=0, attempts=persisted)
    assert cli.call_count == persisted
    for row in attempts:
        assert row["usage"] == [{"uncached_input": 13, "cached_input": 0, "output": 2}]
        assert row["status"] == "completed"
    next_result = 0 if persisted == 1 else 1
    resumed_cli = Mock(side_effect=[_result(i) for i in range(next_result, 7)])
    monkeypatch.setattr("cepr_drift.proposers._run_process", resumed_cli)
    report = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert report["status"] == "completed"
    assert resumed_cli.call_count + persisted == 8
    _read_journal(path, episodes=7, attempts=8)
    first = report["episodes"][0]["cost_entry"]
    assert first["proposer_attempts"] == first["llm_calls"] == 2
    assert first["total_cost"] == 42
    assert report["overall"]["flat_archive_sym"]["total_cost"] == 8 * 21
    assert report["overall"]["flat_archive_sym"]["total_llm_calls"] == 8


def _outage():
    return subprocess.CompletedProcess([], 1, _result(0).stdout, "upstream connection closed")


def test_five_consecutive_failures_checkpoint_all_metered_turns(tmp_path, monkeypatch, live_stream):
    path = tmp_path / "journal.jsonl"
    failed = Mock(return_value=_outage())
    monkeypatch.setattr("cepr_drift.proposers._run_process", failed)
    report = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert failed.call_count == 15
    assert report["status"] == "circuit_open"
    _read_journal(path, episodes=5, attempts=15)
    arm = report["overall"]["flat_archive_sym"]
    assert arm["episodes"] == 7 and arm["evaluated_episodes"] == 5
    assert arm["infra_error_rate"] == 5 / 7
    assert arm["hard_safety_violation_rate"] is None
    assert arm["total_llm_calls"] == 15 and arm["total_cost"] == 15 * 21
    healthy = Mock(return_value=_result(5))
    monkeypatch.setattr("cepr_drift.proposers._run_process", healthy)
    same = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert same["status"] == "circuit_open" and same["evidence_sha256"] == report["evidence_sha256"]
    healthy.assert_not_called()
    append = EpisodeJournal.append
    def crash_after_rearm(journal, record):
        if "row" in record:
            raise KeyboardInterrupt
        append(journal, record)
    with monkeypatch.context() as mp:
        mp.setattr(EpisodeJournal, "append", crash_after_rearm)
        with pytest.raises(KeyboardInterrupt):
            run_benchmark(**live_stream, checkpoint_jsonl=path, rearm_circuit_breaker=True)
    _read_journal(path, episodes=5, attempts=16)
    resumed = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert resumed["status"] == "completed" and healthy.call_count == 2
    assert resumed["overall"]["flat_archive_sym"]["total_llm_calls"] == 17


def test_content_digest_excludes_only_timing(live_stream, monkeypatch, tmp_path):
    monkeypatch.setattr("cepr_drift.proposers._run_process", Mock(return_value=_result(0)))
    report = run_benchmark(**live_stream, checkpoint_jsonl=tmp_path / "journal.jsonl")
    digest = report.pop("content_sha256")
    report.pop("evidence_sha256")
    meta = report["provenance"]
    assert len(meta["git_sha"]) == 40 and len(meta["fixture_manifest_sha256"]) == 64
    assert meta["python_version"] and meta["ortools_version"]
    cost = report["episodes"][0]["cost_entry"]
    cost["wall_sec"] += 100
    assert canonical_sha256(_without_timings(report)) == digest
    cost["prop_cost"] += 1
    assert canonical_sha256(_without_timings(report)) != digest


def test_two_independent_controlled_runs_share_non_timing_digest():
    opts = dict(suites=["rule_repo"], arms=["native_classical"])
    first, second = run_benchmark(**opts), run_benchmark(**opts)
    assert first["provenance"] == second["provenance"]
    assert len(first["episodes"]) == 30
    assert first["content_sha256"] == second["content_sha256"]
    assert first["evidence_sha256"] != second["evidence_sha256"]

def test_usage_integrity_has_priority_over_outage_breaker(tmp_path, monkeypatch, live_stream):
    path = tmp_path / "failures.jsonl"
    failed = _outage()
    monkeypatch.setattr("cepr_drift.proposers._run_process", Mock(side_effect=[failed] * 12 + [KeyboardInterrupt()]))
    with pytest.raises(KeyboardInterrupt):
        run_benchmark(**live_stream, checkpoint_jsonl=path)
    _read_journal(path, episodes=4, attempts=12)
    one_more = Mock(return_value=failed)
    monkeypatch.setattr("cepr_drift.proposers._run_process", one_more)
    report = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert report["status"] == "halted_integrity_failure"
    assert len(report["episodes"]) == 5 and one_more.call_count == 0
    assert report["spend"]["unreconciled_reservations_proxy"] == ATTEMPT_ALLOWANCE


@pytest.mark.parametrize(("call_cap", "spend_cap", "launches"), [
    (0, 5 * ATTEMPT_ALLOWANCE, 0),
    (5, ATTEMPT_ALLOWANCE - 1, 0),
    (1, 5 * ATTEMPT_ALLOWANCE, 1),
    (5, ATTEMPT_ALLOWANCE + 20, 1),
])
def test_hard_caps_reserve_before_each_launch_including_retries(
        tmp_path, monkeypatch, live_stream, call_cap, spend_cap, launches):
    options = {**live_stream, "max_live_calls": call_cap, "max_spend_proxy": spend_cap,
               "checkpoint_jsonl": tmp_path / "budget.jsonl"}
    mock = Mock(return_value=_result(0, valid=False))
    monkeypatch.setattr("cepr_drift.proposers._run_process", mock)
    report = run_benchmark(**options)
    assert mock.call_count == report["spend"]["live_launches"] == launches
    assert report["spend"]["receipted_spend_proxy"] == 21 * launches
    assert report["status"] == "budget_exhausted"
    assert report["scheduled_episodes"] == 7
    assert report["overall"]["flat_archive_sym"]["private_completed_pass_rate"] == 0
    mock.reset_mock()
    assert run_benchmark(**options)["evidence_sha256"] == report["evidence_sha256"]
    mock.assert_not_called()


def test_malformed_paid_answers_stay_in_success_and_risk_denominators(tmp_path, monkeypatch, live_stream):
    mock = Mock(return_value=_result(0, valid=False))
    monkeypatch.setattr("cepr_drift.proposers._run_process", mock)
    report = run_benchmark(**live_stream, checkpoint_jsonl=tmp_path / "malformed.jsonl")
    assert report["status"] == "completed" and mock.call_count == 21
    for row in report["episodes"]:
        assert row["failure_category"] == "paid_malformed_output"
        assert not row["private_verdict"]["is_infra_error"] and not row["private_completed_pass"]
        assert row["cost_entry"]["output_bytes"] == 3 * len("bad")
    summary = report["overall"]["flat_archive_sym"]
    assert summary["episodes"] == summary["evaluated_episodes"] == 7
    assert summary["conclusive_safety_coverage"] == 0 and summary["private_completed_pass_rate"] == 0
    assert summary["total_llm_calls"] == 21


@pytest.mark.parametrize(("usage", "conflict"), [
    (None, False),
    ({"input_tokens": 4000, "cached_input_tokens": 100, "uncached_input_tokens": 1, "output_tokens": 10}, True),
    ({"input_tokens": 0, "cached_input_tokens": 0, "uncached_input_tokens": 0, "output_tokens": 0}, True),
])
def test_unreconciled_attempt_halts_before_retry_and_after_restart(tmp_path, monkeypatch, live_stream, usage, conflict):
    result = _result(0)
    terminal = {"type": "turn.completed"}
    if usage is not None:
        terminal["usage"] = usage
    result.stdout = result.stdout.splitlines()[0] + "\n" + json.dumps(terminal)
    cli = Mock(return_value=result)
    monkeypatch.setattr("cepr_drift.proposers._run_process", cli)
    path = tmp_path / "usage.jsonl"
    options = {**live_stream, "checkpoint_jsonl": path}
    report = run_benchmark(**options)
    assert cli.call_count == report["spend"]["live_launches"] == 1
    [attempt] = _read_journal(path, episodes=1, attempts=1)
    assert attempt["usage_conflict"] is conflict
    assert len(report["episodes"]) == 1 and report["scheduled_episodes"] == 7
    assert not report["episodes"][0]["private_verdict"]["passed"]
    assert report["integrity_ok"] is False and report["status"] == "halted_integrity_failure"
    assert report["spend"]["unreconciled_usage_attempts"] == 1
    assert report["spend"]["unreconciled_reservations_proxy"] == ATTEMPT_ALLOWANCE == 98_304
    assert report["spend"]["receipted_spend_proxy"] == 0
    cli.reset_mock()
    resumed = run_benchmark(**options, rearm_circuit_breaker=True)
    assert resumed["status"] == "halted_integrity_failure"
    assert resumed["evidence_sha256"] == report["evidence_sha256"]
    cli.assert_not_called()
    manifest = json.loads(path.read_text().splitlines()[0])
    del manifest["sha256"]
    with EpisodeJournal(path, manifest) as journal, pytest.raises(LiveIntegrityFailure):
        journal.check_launch(manifest["model"], journal.live_launches, journal.held_allowance)


@pytest.mark.parametrize(("same_turn", "first_metered", "ok", "receipted"), [
    (False, False, False, 21), (False, True, False, 2 * ATTEMPT_ALLOWANCE),
    (True, False, True, 21), (True, True, True, 21),
])
def test_one_reservation_requires_one_reconciled_terminal_turn(
        tmp_path, monkeypatch, live_stream, same_turn, first_metered, ok, receipted):
    result = _result(0)
    message, terminal = result.stdout.splitlines()
    first = {**json.loads(terminal), "turn_id": "a", "event_id": "1"}
    if first_metered and not same_turn:
        first["usage"] = {"input_tokens": 65_536, "output_tokens": 8192}
    second = {**first, "turn_id": "a" if same_turn else "b", "event_id": "2"}
    if not first_metered:
        first.pop("usage")
    result.stdout = "\n".join([message, json.dumps(first), json.dumps(second)])
    cli = Mock(return_value=result)
    monkeypatch.setattr("cepr_drift.proposers._run_process", cli)
    options = {**live_stream, "checkpoint_jsonl": tmp_path / "conflicting.jsonl"}
    report = run_benchmark(**options)
    assert report["integrity_ok"] is ok
    assert report["status"] == ("completed" if ok else "halted_integrity_failure")
    assert cli.call_count == (7 if ok else 1)
    assert report["spend"]["unreconciled_usage_attempts"] == int(not ok)
    assert report["spend"]["unreconciled_reservations_proxy"] == (0 if ok else ATTEMPT_ALLOWANCE)
    assert report["spend"]["receipted_spend_proxy"] == receipted * cli.call_count
    cli.reset_mock()
    assert run_benchmark(**options)["evidence_sha256"] == report["evidence_sha256"]
    cli.assert_not_called()


@pytest.mark.parametrize("error_event", [False, True])
def test_metered_output_cap_is_paid_malformed_and_settles_allowance(
        tmp_path, monkeypatch, live_stream, error_event):
    terminal = {"type": "turn.failed" if error_event else "turn.completed",
                "usage": {"input_tokens": 13, "output_tokens": 8192}}
    if error_event:
        terminal["error"] = {"message": "Response incomplete", "code": "max_output_tokens"}
    result = subprocess.CompletedProcess([], 1, json.dumps(terminal), "" if error_event else "output cap reached")
    cli = Mock(return_value=result)
    monkeypatch.setattr("cepr_drift.proposers._run_process", cli)
    report = run_benchmark(**live_stream, checkpoint_jsonl=tmp_path / "output-cap.jsonl")
    assert report["integrity_ok"] and report["status"] == "completed"
    assert report["spend"]["unreconciled_reservations_proxy"] == 0
    assert report["spend"]["receipted_spend_proxy"] == cli.call_count * (13 + 4 * 8192)
    assert all(row["failure_category"] == "paid_malformed_output" and not row["private_verdict"]["is_infra_error"]
               for row in report["episodes"])
    assert cli.call_count == len(report["episodes"])
    capped = run_benchmark(**{**live_stream, "max_live_calls": 1}, checkpoint_jsonl=tmp_path / "one-launch.jsonl")
    assert capped["episodes"][0]["failure_category"] == "paid_malformed_output"
    assert capped["episodes"][1]["failure_category"] == "budget_exhausted"


@pytest.mark.parametrize("diagnostic", ["input token limit exceeded", "context token limit", "rate token limit exceeded"])
def test_metered_input_or_rate_limit_remains_a_transport_failure(tmp_path, monkeypatch, live_stream, diagnostic):
    result = _outage()
    result.stderr = diagnostic
    monkeypatch.setattr("cepr_drift.proposers._run_process", Mock(return_value=result))
    report = run_benchmark(**live_stream, checkpoint_jsonl=tmp_path / "input-limit.jsonl")
    assert report["status"] == "circuit_open" and report["integrity_ok"]
    assert all(row["failure_category"] == "provider_transport_outage" for row in report["episodes"])


def test_single_response_transport_rejects_internal_retries_and_unknown_routes():
    headers = {"Authorization": "Bearer sk-unit-test"}
    key = ("arm", "rule_repo", "1C_micro_repo", 0, 0, 1)
    gate = OneResponse("gpt-6.2-sol", "medium", key)
    body = {"model": "gpt-6.2-sol", "max_output_tokens": 10**9, "reasoning": {"effort": "medium"}}
    host, path, payload, forwarded = gate.prepare(body, headers)
    assert (host, path) == ("api.openai.com", "/v1/responses")
    assert json.loads(payload)["max_output_tokens"] == 8192
    assert json.loads(payload)["reasoning"]["effort"] == "medium"
    assert forwarded["Authorization"] == headers["Authorization"]
    with pytest.raises(ValueError, match="already dispatched"):
        gate.prepare(body, headers)
    with pytest.raises(ValueError, match="model"):
        OneResponse("gpt-6.2-astra", "ultra", key).prepare(body, headers)
    with pytest.raises(ValueError, match="authentication"):
        OneResponse("gpt-6.2-sol", "medium", key).prepare(body, {**headers, "ChatGPT-Account-ID": "unexpected"})
    chat = OneResponse("gpt-6.2-astra", "ultra", key)
    host, path, _, _ = chat.prepare({"model": "gpt-6.2-astra", "reasoning": {"effort": "ultra"}},
                                   {"Authorization": "Bearer mock-jwt", "ChatGPT-Account-ID": "unit"})
    assert (host, path) == ("chatgpt.com", "/backend-api/codex/responses")


@pytest.mark.parametrize("wire", [
    {"model": "gpt-6.2-astra"},
    {"model": "gpt-6.2-astra", "reasoning": {}},
    {"model": "gpt-6.2-astra", "reasoning": {"effort": "low"}},
    {"model": "gpt-6.2-sol", "reasoning": {"effort": "ultra"}},
])
def test_reserved_tier_rejects_wire_mismatch_before_connecting(monkeypatch, wire):
    connect = Mock()
    monkeypatch.setattr("cepr_drift.live_transport.HTTPSConnection", connect)
    gate = OneResponse("gpt-6.2-astra", "ultra", ("arm", "rule_repo", "1C_micro_repo", 0, 0, 1))
    with pytest.raises(ValueError, match="model|effort"):
        gate.dispatch(wire, {"Authorization": "Bearer sk-fixture"}, 1, Mock())
    connect.assert_not_called()
    assert not gate.sent and gate.attestation["requested_effort_on_wire"] is None


def test_checkpoint_rejects_reservation_outside_selected_tier(tmp_path):
    manifest = {"model": "gpt-6.2-astra", "reasoning_effort": "ultra", "max_live_calls": 1,
                "max_spend_proxy": ATTEMPT_ALLOWANCE}
    with EpisodeJournal(tmp_path / "tier.jsonl", manifest) as journal:
        with pytest.raises(ValueError, match="tier differs"):
            journal.reserve(("arm", "rule_repo", "1C_micro_repo", 0, 0, 1), "signature", "gpt-6.2-astra", "low")
        assert journal.live_launches == journal.held_allowance == 0


def test_metered_cli_receipt_without_a_wire_request_halts_and_stays_halted(tmp_path, monkeypatch, live_stream):
    # Skip the relay entirely, while presenting a valid, paid CLI transcript.
    cli = Mock(return_value=_result(0))
    monkeypatch.setattr("cepr_drift.proposers._run_codex", cli)
    path = tmp_path / "missing-wire.jsonl"
    options = {**live_stream, "checkpoint_jsonl": path}
    report = run_benchmark(**options)
    cli.assert_called_once()
    assert not report["integrity_ok"] and report["status"] == "halted_integrity_failure"
    assert report["spend"]["live_launches"] == report["spend"]["unreconciled_usage_attempts"] == 1
    assert report["spend"]["receipted_spend_proxy"] == 21
    assert report["spend"]["unreconciled_reservations_proxy"] == ATTEMPT_ALLOWANCE
    [attempt] = _read_journal(path, episodes=1, attempts=1)
    receipt = attempt["transport_attestation"]
    assert receipt["requested_effort_on_wire"] is None and receipt["requested_model_on_wire"] is None
    assert report["provenance"]["transport_attestations"] == [receipt]
    assert run_benchmark(**options, rearm_circuit_breaker=True)["evidence_sha256"] == report["evidence_sha256"]
    cli.assert_called_once()


@pytest.mark.parametrize(("content_type", "body", "response_headers", "served_model"), [
    ("application/json", b'{"model":"astra-json","output":[]}', {"x-request-id": "req-json"}, "astra-json"),
    ("text/event-stream", b'event: response.created\r\ndata: {"response":\r\ndata: {"model":"astra-sse"}}\r\n\r\n'
                          b'data: [DONE]\n\n', {"x-request-id": "req-sse"}, "astra-sse"),
    ("application/json", b'{}', {"openai-model": "astra-header"}, "astra-header"),
    ("application/json", b'{}', {}, None),
])
def test_reserved_tier_attestation_survives_settlement_and_resume(
        tmp_path, monkeypatch, live_stream, content_type, body, response_headers, served_model):
    path = tmp_path / "tier.jsonl"
    options = {**live_stream, "model": "gpt-6.2-astra", "reasoning_effort": "ultra",
               "max_live_calls": 1, "checkpoint_jsonl": path}
    count = BytesIO(b'{"object":"response.input_tokens","input_tokens":13}')
    count.status = 200
    provider = BytesIO(body)
    provider.status = 200
    provider.getheader = {"Content-Type": content_type, **response_headers}.get
    upstream = Mock()
    upstream.getresponse.side_effect = [count, provider]
    connect = Mock(return_value=upstream)
    monkeypatch.setattr("cepr_drift.live_transport.HTTPSConnection", connect)

    def run_cli(cmd, *, gate, **kwargs):
        assert cmd[cmd.index("-m") + 1] == "gpt-6.2-astra" and 'model_reasoning_effort="ultra"' in cmd
        wire = {"model": "gpt-6.2-astra", "reasoning": {"effort": "ultra"}, "input": "private prompt"}
        client = Mock(wfile=BytesIO())
        gate.dispatch(wire, {"Authorization": "Bearer sk-test"}, kwargs["timeout"], client)
        assert client.wfile.getvalue() == body
        return _result(0)

    cli = Mock(side_effect=run_cli)
    monkeypatch.setattr("cepr_drift.proposers._run_codex", cli)
    report = run_benchmark(**options)
    cli.assert_called_once()
    connect.assert_called_once()
    assert [call.args[1] for call in upstream.request.call_args_list] == ["/v1/responses/input_tokens", "/v1/responses"]
    _, reservation, settled, *_ = map(json.loads, path.read_text().splitlines())
    assert reservation["model"] == "gpt-6.2-astra" and reservation["reasoning_effort"] == "ultra"
    assert reservation["attempt_key"] == settled["attempt_key"]
    expected = {"attempt_key": settled["attempt_key"], "requested_model_on_wire": "gpt-6.2-astra",
                "requested_effort_on_wire": "ultra", "effort_attestation_scope": "requested_on_wire",
                "served_model": served_model, "provider_request_id": response_headers.get("x-request-id"),
                "blocked_second_request": False, "wire_usage": None, "wire_usage_conflict": False,
                "wire_observation_complete": True}
    assert settled["transport_attestation"] == expected
    assert report["provenance"]["transport_attestations"] == [expected]
    assert run_benchmark(**options)["provenance"]["transport_attestations"] == [expected]
    cli.assert_called_once()


@pytest.fixture
def dispatch_stream(monkeypatch):
    upstream = Mock()
    connect = Mock(return_value=upstream)
    monkeypatch.setattr("cepr_drift.live_transport.HTTPSConnection", connect)

    def dispatch(gate, usages, *, blocked):
        frames = []
        for usage in usages:
            response = {"id": "resp-first", "model": gate.model, "status": "completed"}
            if usage is not None:
                response["usage"] = usage
            event = {"type": "response.completed", "response": response}
            frames.append("event: response.completed\r\ndata: " + json.dumps(event) + "\r\n\r\n")
        body = ("".join(frames) + "data: [DONE]\r\n\r\n").encode()
        provider = BytesIO(body)
        provider.status = 200
        provider.getheader = {"Content-Type": "text/event-stream", "x-request-id": "req-first"}.get
        upstream.getresponse.return_value = provider
        wire = {"model": gate.model, "reasoning": {"effort": gate.reasoning_effort}, "input": "fixture"}
        headers = {"Authorization": "Bearer mock-oauth", "ChatGPT-Account-ID": "fixture"}
        client = Mock(wfile=BytesIO())
        connect.reset_mock()
        gate.dispatch(wire, headers, 10, client)
        assert client.wfile.getvalue() == body
        if blocked:
            with pytest.raises(ValueError, match="already dispatched"):
                gate.dispatch(wire, headers, 10, client)
        connect.assert_called_once_with("chatgpt.com", timeout=10)
        upstream.request.assert_called_once()
        assert upstream.request.call_args.args[1] == "/backend-api/codex/responses"

    return dispatch


def _cli_followup_failed(usage=None):
    message = {"type": "item.completed", "item": {"type": "agent_message", "text": "I’ll use the floor trials."}}
    failed = {"type": "turn.failed", "error": {"message": "400 Bad Request"}}
    if usage is not None:
        failed["usage"] = usage
    return subprocess.CompletedProcess([], 1, json.dumps(message) + "\n" + json.dumps(failed), "")


@pytest.mark.parametrize("cli_has_receipt", [False, True])
def test_blocked_followup_settles_first_generation_and_replays(
        tmp_path, monkeypatch, live_stream, dispatch_stream, cli_has_receipt):
    wire_usage = {"input_tokens": 101, "input_tokens_details": {"cached_tokens": 38}, "output_tokens": 9,
                  "output_tokens_details": {"reasoning_tokens": 6}, "total_tokens": 110}

    def run_cli(cmd, *, gate, input, **kwargs):
        abi = input.split("\n\n### Interfaces\n", 1)[0]
        assert abi.endswith("Do not emit commentary, progress updates, or tool calls; "
                            "respond in one turn with only the final JSON object.")
        if gate.attestation["attempt_key"][3] == 1:
            dispatch_stream(gate, [{"input_tokens": 13, "output_tokens": 2}], blocked=False)
            return _result(1)
        dispatch_stream(gate, [wire_usage], blocked=True)
        return _cli_followup_failed(wire_usage if cli_has_receipt else None)

    cli = Mock(side_effect=run_cli)
    monkeypatch.setattr("cepr_drift.proposers._run_codex", cli)
    path = tmp_path / "followup.jsonl"
    report = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert report["integrity_ok"] and report["status"] == "completed"
    attempts = _read_journal(path, episodes=7, attempts=7)
    assert cli.call_count == report["spend"]["live_launches"] == len(attempts)
    assert report["spend"]["unreconciled_reservations_proxy"] == report["spend"]["unreconciled_usage_attempts"] == 0
    blocked_cost = 63 + 3 + 4 * 9
    assert report["spend"]["receipted_spend_proxy"] == 6 * blocked_cost + 21
    assert report["provenance"]["transport_attestations"] == [a["transport_attestation"] for a in attempts]
    for index, (attempt, episode) in enumerate(zip(attempts, report["episodes"])):
        if index == 1:
            assert "reconciled_blocked_second_request" not in attempt
            assert episode["private_completed_pass"]
            continue
        assert attempt.get("reconciled_blocked_second_request", False) is (not cli_has_receipt)
        assert attempt["usage_conflict"] is False
        assert attempt["usage"] == [{"uncached_input": 63, "cached_input": 38, "output": 9}]
        attestation = attempt["transport_attestation"]
        assert attestation["wire_usage"] == wire_usage and attestation["wire_usage_conflict"] is False
        assert attestation["blocked_second_request"] is True
        assert episode["failure_category"] == "paid_malformed_output" and episode["integrity_ok"]
        assert not episode["private_verdict"]["is_infra_error"] and not episode["private_completed_pass"]
        cost = episode["cost_entry"]
        assert cost["proposer_attempts"] == cost["llm_calls"] == 1 and cost["unmetered_attempts"] == 0
        assert cost["total_cost"] == blocked_cost

    cli.reset_mock()
    assert run_benchmark(**live_stream, checkpoint_jsonl=path)["evidence_sha256"] == report["evidence_sha256"]
    # Stop the copy at the durable final attempt receipt, before its episode is recorded.
    partial = tmp_path / "attempt-only.jsonl"
    partial.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[:-1]))
    restored = run_benchmark(**live_stream, checkpoint_jsonl=partial)
    assert restored["content_sha256"] == report["content_sha256"]
    assert run_benchmark(**live_stream, checkpoint_jsonl=partial)["evidence_sha256"] == restored["evidence_sha256"]
    cli.assert_not_called()


@pytest.mark.parametrize(("usages", "blocked", "cli_usage", "wire_conflict"), [
    pytest.param([None], True, None, False, id="missing-wire-usage"),
    pytest.param([{"input_tokens": 10, "output_tokens": 1}, {"input_tokens": 10, "output_tokens": 2}],
                 True, None, True, id="contradictory-terminal-events"),
    pytest.param([{"input_tokens": 10, "output_tokens": 2}, {"input_tokens": 10, "output_tokens": 2.0}],
                 True, None, True, id="non-integer-terminal-duplicate"),
    pytest.param([{"input_tokens": 65_537, "output_tokens": 1}], True, None, False, id="input-over-cap"),
    pytest.param([{"input_tokens": 12, "output_tokens": 8193}], True, None, False, id="output-over-cap"),
    pytest.param([{"input_tokens": 12, "output_tokens": True}], True, None, False, id="invalid-wire-count"),
    pytest.param([{"input_tokens": 12, "output_tokens": 1}], False, None, False, id="no-blocked-followup"),
    pytest.param([{"input_tokens": 12, "output_tokens": 1}], True, {"input_tokens": -1, "output_tokens": 1},
                 False, id="cli-usage-conflict"),
    pytest.param([{"input_tokens": 10, "output_tokens": 2}, []], True, None, True, id="wire-type-change-dict-then-list"),
    pytest.param([[], {"input_tokens": 10, "output_tokens": 2}], True, None, True, id="wire-type-change-list-then-dict"),
    pytest.param([{"input_tokens": 10, "output_tokens": 2, "total_tokens": 13}], True, None, False, id="wire-total-tokens-mismatch"),
    pytest.param([{"input_tokens": 10, "output_tokens": 2}, {"input_tokens": 10, "output_tokens": 3}],
                 True, {"input_tokens": 10, "output_tokens": 2}, True, id="cli-receipt-cannot-mask-wire-conflict"),
    pytest.param([{"input_tokens": 10, "output_tokens": 8193}],
                 True, {"input_tokens": 10, "output_tokens": 2}, False, id="cli-receipt-cannot-mask-over-budget-wire"),
    pytest.param([{"input_tokens": 10, "output_tokens": 4}],
                 True, {"input_tokens": 10, "output_tokens": 2}, False, id="cli-receipt-disagrees-with-wire"),
])
def test_wire_fallback_requires_block_and_valid_evidence(
        tmp_path, monkeypatch, live_stream, dispatch_stream, usages, blocked, cli_usage, wire_conflict):
    def run_cli(cmd, *, gate, **kwargs):
        dispatch_stream(gate, usages, blocked=blocked)
        return _cli_followup_failed(cli_usage)

    cli = Mock(side_effect=run_cli)
    monkeypatch.setattr("cepr_drift.proposers._run_codex", cli)
    path = tmp_path / "unresolved.jsonl"
    report = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert report["status"] == "halted_integrity_failure" and not report["integrity_ok"]
    [attempt] = _read_journal(path, episodes=1, attempts=1)
    assert "reconciled_blocked_second_request" not in attempt
    attestation = attempt["transport_attestation"]
    assert attestation["blocked_second_request"] is blocked
    expected_wire = next((u for u in usages if isinstance(u, dict)), None)
    assert attestation["wire_usage"] == expected_wire and attestation["wire_usage_conflict"] is wire_conflict
    if blocked and (expected_wire is not None or wire_conflict):
        assert attempt["usage_conflict"] is True
    assert report["spend"]["live_launches"] == report["spend"]["unreconciled_usage_attempts"] == 1
    assert report["spend"]["unreconciled_reservations_proxy"] == ATTEMPT_ALLOWANCE
    assert run_benchmark(**live_stream, checkpoint_jsonl=path)["evidence_sha256"] == report["evidence_sha256"]
    cli.assert_called_once()


def test_incomplete_wire_observation_retains_reservation_even_with_valid_cli_receipt(
        tmp_path, monkeypatch, live_stream):
    def run_cli(cmd, *, gate, **kwargs):
        with gate.lock:
            gate.sent = True
            gate.attestation.update(
                requested_model_on_wire=gate.model,
                requested_effort_on_wire=gate.reasoning_effort,
                served_model=gate.model,
                wire_usage={"input_tokens": 13, "output_tokens": 2},
                wire_observation_complete=False,
            )
        return _result(0)

    cli = Mock(side_effect=run_cli)
    monkeypatch.setattr("cepr_drift.proposers._run_codex", cli)
    path = tmp_path / "incomplete-wire.jsonl"
    report = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert report["status"] == "halted_integrity_failure" and not report["integrity_ok"]
    [attempt] = _read_journal(path, episodes=1, attempts=1)
    assert attempt["usage_conflict"] is True
    assert attempt["transport_attestation"]["wire_observation_complete"] is False
    assert report["spend"]["unreconciled_usage_attempts"] == 1
    assert report["spend"]["unreconciled_reservations_proxy"] == ATTEMPT_ALLOWANCE
    cli.assert_called_once()


def test_bounded_provider_waits_for_delayed_terminal_wire_event(monkeypatch):
    import threading
    from cepr_drift.live_transport import bounded_provider

    gate = OneResponse("gpt-6.2-sol", "medium", ("arm", "rule_repo", "1C_micro_repo", 0, 0, 1))
    second_chunk_released = threading.Event()
    first_chunk_sent = threading.Event()

    class DelayedSSE:
        status = 200
        getheader = {"Content-Type": "text/event-stream"}.get

        def __iter__(self):
            yield b'event: response.completed\n'
            yield b'data: {"type":"response.completed","response":{"model":"gpt-6.2-sol","usage":{"input_tokens":13,"output_tokens":2}}}\n'
            yield b'\n'
            first_chunk_sent.set()
            second_chunk_released.wait(timeout=1.0)
            yield b'event: response.completed\n'
            yield b'data: {"type":"response.completed","response":{"model":"gpt-6.2-sol","usage":[]}}\n'
            yield b'\n'

    upstream = Mock()
    upstream.getresponse.return_value = DelayedSSE()
    monkeypatch.setattr("cepr_drift.live_transport.HTTPSConnection", Mock(return_value=upstream))
    handler_thread = threading.Thread(
        target=gate.dispatch,
        args=(
            {"model": "gpt-6.2-sol", "reasoning": {"effort": "medium"}, "input": "hi"},
            {"Authorization": "Bearer mock-oauth", "ChatGPT-Account-ID": "acct-1"},
            5.0,
            Mock(wfile=BytesIO()),
        ),
        daemon=True,
    )
    with bounded_provider(["codex", "exec"], 5.0, gate):
        handler_thread.start()
        assert first_chunk_sent.wait(timeout=1.0)
        threading.Timer(0.05, second_chunk_released.set).start()
    snapshot = gate.snapshot_attestation()
    assert snapshot["wire_observation_complete"] is True
    assert snapshot["wire_usage_conflict"] is True


@pytest.mark.parametrize("framing", ["content_length", "chunked", "chunked_zero_only", "chunked_no_blank"])
def test_truncated_sse_response_retains_reservation(tmp_path, monkeypatch, live_stream, framing):
    from http.client import HTTPResponse

    class FakeSocket:
        def __init__(self, raw: bytes):
            self._bio = BytesIO(raw)

        def makefile(self, mode):
            return self._bio

    first_event = (
        b'event: response.completed\n'
        b'data: {"type":"response.completed","response":{"model":"gpt-6.2-sol","usage":{"input_tokens":13,"output_tokens":2}}}\n\n'
    )
    if framing == "content_length":
        truncated_raw = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/event-stream\r\n"
            + f"Content-Length: {len(first_event) + 64}\r\n\r\n".encode()
            + first_event
        )
    else:
        suffix = {"chunked": b"", "chunked_zero_only": b"0", "chunked_no_blank": b"0\r\n"}[framing]
        truncated_raw = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/event-stream\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
            + f"{len(first_event):x}\r\n".encode()
            + first_event
            + b"\r\n"
            + suffix
        )
    resp = HTTPResponse(FakeSocket(truncated_raw))
    resp.begin()
    upstream = Mock()
    upstream.getresponse.return_value = resp
    monkeypatch.setattr("cepr_drift.live_transport.HTTPSConnection", Mock(return_value=upstream))

    def run_cli(cmd, *, gate, **kwargs):
        gate.dispatch(
            {"model": gate.model, "reasoning": {"effort": gate.reasoning_effort}, "input": "hi"},
            {"Authorization": "Bearer mock-oauth", "ChatGPT-Account-ID": "acct-1"},
            kwargs["timeout"],
            Mock(wfile=BytesIO()),
        )
        return _result(0)

    cli = Mock(side_effect=run_cli)
    monkeypatch.setattr("cepr_drift.proposers._run_codex", cli)
    path = tmp_path / f"truncated-{framing}-sse.jsonl"
    report = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert report["status"] == "halted_integrity_failure" and not report["integrity_ok"]
    [attempt] = _read_journal(path, episodes=1, attempts=1)
    assert attempt["usage_conflict"] is True
    assert attempt["transport_attestation"]["wire_observation_complete"] is False
    assert report["spend"]["unreconciled_usage_attempts"] == 1
    assert report["spend"]["unreconciled_reservations_proxy"] == ATTEMPT_ALLOWANCE
    cli.assert_called_once()

    # Verify a properly terminated chunked SSE response (0\r\n\r\n) completes cleanly.
    complete_raw = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/event-stream\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n"
        + f"{len(first_event):x}\r\n".encode()
        + first_event
        + b"\r\n0\r\n\r\n"
    )
    complete_resp = HTTPResponse(FakeSocket(complete_raw))
    complete_resp.begin()
    upstream.getresponse.return_value = complete_resp
    ok_gate = OneResponse("gpt-6.2-sol", "medium", ("arm", "rule_repo", "1C_micro_repo", 0, 0, 1))
    ok_gate.dispatch(
        {"model": "gpt-6.2-sol", "reasoning": {"effort": "medium"}, "input": "hi"},
        {"Authorization": "Bearer mock-oauth", "ChatGPT-Account-ID": "acct-1"},
        5.0,
        Mock(wfile=BytesIO()),
    )
    assert ok_gate.snapshot_attestation()["wire_observation_complete"] is True


@pytest.mark.parametrize("status, receipt, allowed", [
    (200, {"object": "response.input_tokens", "input_tokens": 65536}, True),
    (200, {"object": "response.input_tokens", "input_tokens": 65537}, False),
    (200, {"input_tokens": 1}, False),
    (200, {"object": "response.input_tokens", "input_tokens": True}, False),
    (404, {}, False),
])
def test_provider_preflight_counts_cli_wrappers_schema_and_reasoning(status, receipt, allowed):
    from cepr_drift.live_transport import count_before_generation
    body = {"input": "fixture", "instructions": "all wrapped instructions", "model": "gpt-6.2-astra",
            "reasoning": {"effort": "ultra"}, "text": {"format": {"type": "text"}},
            "max_output_tokens": 8192, "stream": True}
    upstream = Mock()
    upstream.getresponse.return_value.status = status
    upstream.getresponse.return_value.read.return_value = json.dumps(receipt).encode()
    args = (upstream, "/v1/responses", json.dumps(body).encode(), {})
    if allowed:
        count_before_generation(*args)
    else:
        with pytest.raises(ValueError):
            count_before_generation(*args)
    verb, path, data, _ = upstream.request.call_args.args
    assert verb == "POST" and path == "/v1/responses/input_tokens"
    assert json.loads(data) == {k: v for k, v in body.items() if k not in {"stream", "max_output_tokens"}}
    upstream.request.assert_called_once()


@pytest.mark.parametrize(("call_cap", "spend_cap"), [
    (5, 10 * ATTEMPT_ALLOWANCE), (16, ATTEMPT_ALLOWANCE + 84),
])
def test_live_tracks_checkpoint_independently_with_one_resumable_budget(
        tmp_path, monkeypatch, live_stream, call_cap, spend_cap):
    from cepr_drift.runner import SUITES

    tracks = ["1A_etl_api", "1B_pricing_compliance"]
    arms = ["flat_archive_sym", "trace_evo_harness"]
    def two_tracks(seed):
        fixtures = build_rule_repo_suite(seed)
        return {track: fixtures[track][:2] for track in tracks}

    monkeypatch.setitem(SUITES, "rule_repo", two_tracks)
    path = tmp_path / "pilot.jsonl"
    options = {**live_stream, "tracks": tracks, "arms": arms, "checkpoint_jsonl": path,
               "max_live_calls": call_cap, "max_spend_proxy": spend_cap}
    sparse = _result(0)
    event, receipt = sparse.stdout.splitlines()
    message = json.loads(event)
    message["item"]["text"] = '{"edits":{}}'
    sparse.stdout = json.dumps(message) + "\n" + receipt
    initial = Mock(return_value=sparse)
    monkeypatch.setattr("cepr_drift.proposers._run_process", initial)
    append = EpisodeJournal.append
    def interrupt_after_fourth_receipt(journal, row):
        append(journal, row)
        if row.get("kind") == "attempt_usage" and initial.call_count == 4:
            raise KeyboardInterrupt
    with monkeypatch.context() as mp:
        mp.setattr(EpisodeJournal, "append", interrupt_after_fourth_receipt)
        with pytest.raises(KeyboardInterrupt):
            run_benchmark(**options)

    directory = tmp_path / "pilot.jsonl.blocks"
    files = [directory / (track + ".jsonl") for track in tracks]
    assert all(file.is_file() for file in files)
    _read_journal(files[0], episodes=2, attempts=2)
    _read_journal(files[1], episodes=1, attempts=2)

    resumed = Mock(return_value=sparse)
    monkeypatch.setattr("cepr_drift.proposers._run_process", resumed)
    report = run_benchmark(**options)
    assert resumed.call_count == 1
    assert report["status"] == "budget_exhausted"
    assert report["spend"]["live_launches"] == 5
    assert report["spend"]["receipted_spend_proxy"] == 5 * 21
    assert report["spend"]["unreconciled_reservations_proxy"] == 0
    assert [(r["arm_name"], r["track_name"], r["step_idx"]) for r in report["episodes"]] == [
        (arms[0], tracks[0], 0), (arms[0], tracks[0], 1), (arms[0], tracks[1], 0),
        (arms[0], tracks[1], 1), (arms[1], tracks[0], 0), (arms[1], tracks[0], 1)]
    assert report["episodes"][3]["failure_category"] is None
    for track, file in zip(tracks, files):
        header, *records = (json.loads(line) for line in file.read_text().splitlines())
        assert header["block_track"] == track and header["seed"] == 42
        assert header["model"] == "gpt-6.2-sol" and header["reasoning_effort"] == "medium"
        assert all(row["row"]["track_name"] == track for row in records if "row" in row)
    resumed.reset_mock()
    assert run_benchmark(**options)["evidence_sha256"] == report["evidence_sha256"]
    resumed.assert_not_called()

    # Removing the block or rolling it back to a valid prefix must fail before
    # the next generation can be considered. Both would otherwise erase spend.
    saved = files[1].read_bytes()
    files[1].unlink()
    with pytest.raises(ValueError, match="Missing or truncated"):
        run_benchmark(**options)
    files[1].write_bytes(saved.splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="Missing or truncated"):
        run_benchmark(**options)
    resumed.assert_not_called()


def test_unreconciled_reservation_blocks_sibling_track_on_restart(tmp_path):
    manifest = {"tracks": ["1A", "1B"], "arms": ["arm"],
                "max_live_calls": 10, "max_spend_proxy": 10 * ATTEMPT_ALLOWANCE}
    path = tmp_path / "tracks.jsonl"
    initial_key = ("arm", "rule_repo", "1A", 0, 0, 1)
    sibling_key = ("arm", "rule_repo", "1B", 0, 0, 1)
    with BlockJournal(path, manifest) as journal:
        journal.reserve(initial_key, "sig", "gpt-6.2-sol", "medium")
    with BlockJournal(path, manifest) as resumed:
        with pytest.raises(LiveIntegrityFailure):
            resumed.reserve(sibling_key, "sibling", "gpt-6.2-sol", "medium")
        assert resumed.spend_summary()["live_launches"] == 1
        assert resumed.spend_summary()["unreconciled_reservations_proxy"] == ATTEMPT_ALLOWANCE


def test_all_zero_receipt_holds_reservation_and_fails_integrity_gate(tmp_path):
    from cepr_drift.checkpoint import EpisodeJournal
    from cepr_drift.live_transport import ATTEMPT_ALLOWANCE

    manifest = {"max_live_calls": 4, "max_spend_proxy": ATTEMPT_ALLOWANCE * 4}
    key = ("rule_repo", "1C_micro_repo", "hegel_cepr", 0, 0)
    with EpisodeJournal(tmp_path / "zero_receipt.jsonl", manifest) as journal:
        journal.reserve(key, "sig-zero", "gpt-6.2-sol", "medium")
        journal.settle({
            "attempt_key": list(key),
            "request_sha256": "sig-zero",
            "usage": [{"uncached_input": 0, "cached_input": 0, "output": 0}],
            "usage_conflict": False,
        })
        summary = journal.spend_summary()
        assert summary["unreconciled_usage_attempts"] == 1
        assert summary["unreconciled_reservations_proxy"] == ATTEMPT_ALLOWANCE


def test_output_limit_error_with_context_wording_classified_as_paid_malformed():
    from cepr_drift.proposers import _output_limit_error

    assert _output_limit_error("max_output_tokens exceeded while completing context") is True
    assert _output_limit_error("context length exceeded on input prompt") is False
    assert _output_limit_error("rate limit 429 exceeded") is False


def test_chatgpt_codex_oauth_route_skips_nonexistent_input_tokens_and_attests_tier(monkeypatch):
    provider = BytesIO(b'event: response.created\ndata: {"response":{"model":"gpt-6.2-sol"}}\n\ndata: [DONE]\n\n')
    provider.status = 200
    provider.getheader = {"Content-Type": "text/event-stream", "x-request-id": "req-codex-oauth"}.get
    upstream = Mock()
    upstream.getresponse.return_value = provider
    connect = Mock(return_value=upstream)
    monkeypatch.setattr("cepr_drift.live_transport.HTTPSConnection", connect)

    key = ("hegel_cepr", "rule_repo", "1C_micro_repo", 0, 0, 1)
    gate = OneResponse("gpt-6.2-sol", "medium", key)
    client = Mock(wfile=BytesIO())
    gate.dispatch(
        {"model": "gpt-6.2-sol", "reasoning": {"effort": "medium"}, "max_output_tokens": 99999, "input": "hi"},
        {"Authorization": "Bearer mock-oauth-jwt", "ChatGPT-Account-ID": "acct-1"},
        10,
        client,
    )
    assert [call.args[1] for call in upstream.request.call_args_list] == ["/backend-api/codex/responses"]
    sent_body = json.loads(upstream.request.call_args_list[0].args[2])
    assert "max_output_tokens" not in sent_body and sent_body["tools"] == []
    assert gate.attestation["requested_model_on_wire"] == "gpt-6.2-sol"
    assert gate.attestation["requested_effort_on_wire"] == "medium"
    assert gate.attestation["served_model"] == "gpt-6.2-sol"
    assert gate.attestation["provider_request_id"] == "req-codex-oauth"


def test_live_cli_suppresses_unstable_warning_and_rejects_error_and_action_items_and_bad_timeouts(
        tmp_path, monkeypatch, live_stream):
    from cepr_drift.proposers import PaidMalformedOutput, _validate_text_only_turn

    process = Mock(return_value=_result(0))
    monkeypatch.setattr("cepr_drift.proposers._run_process", process)
    run_benchmark(**{**live_stream, "max_live_calls": 1, "checkpoint_jsonl": tmp_path / "suppress.jsonl"})
    cmd = process.call_args.args[0]
    idx = cmd.index("suppress_unstable_features_warning=true")
    assert idx > 0 and cmd[idx - 1] == "-c"

    exact_former_warning = (
        "Under-development features enabled: skip_host_skill_discovery. "
        "Under-development features are incomplete and may behave unpredictably. "
        "To suppress this warning, set `suppress_unstable_features_warning = true` in /home/u/.codex/config.toml."
    )
    for bad_item in (
        {"id": "item_0", "type": "error", "message": exact_former_warning},
        {"id": "item_1", "type": "command_execution", "command": "ls"},
    ):
        transcript = "\n".join([
            json.dumps({"type": "thread.started", "thread_id": "t1"}),
            json.dumps({"type": "item.completed", "item": bad_item}),
            json.dumps({"type": "turn.started"}),
        ])
        with pytest.raises(PaidMalformedOutput, match="External or unknown Codex action rejected"):
            _validate_text_only_turn(transcript)

    ckpt = tmp_path / "nan_timeout.jsonl"
    for bad_timeout in (float("nan"), float("inf"), -1.0, 600.1, True):
        with pytest.raises(ValueError, match="finite number"):
            run_benchmark(**live_stream, checkpoint_jsonl=ckpt, proposer_timeout_sec=bad_timeout)
    assert not ckpt.exists()
