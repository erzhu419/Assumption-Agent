import json
import subprocess
from dataclasses import replace
from unittest.mock import Mock

import pytest

from cepr_drift._agents import _baseline_result, new_accountant, propose_update
from cepr_drift.checkpoint import EpisodeJournal
from cepr_drift.runner import run_benchmark, _without_timings
from cepr_drift.suites.rule_repo import build_rule_repo_suite
from cepr_drift.types import VerifierVerdict, canonical_sha256


@pytest.fixture
def live_stream(monkeypatch):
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
    return dict(suites=["rule_repo"], arms=["flat_archive_sym"], mode="live_llm")


def _result(index, *, valid=True):
    output = json.dumps({"components": {"aggregator": f"def test(): return {index}"}}) if valid else "bad"
    message = {"type": "item.completed", "item": {"type": "agent_message", "text": output}}
    usage = {"type": "turn.completed", "usage": {"input_tokens": 13, "output_tokens": 2}}
    return subprocess.CompletedProcess([], 0, json.dumps(message) + "\n" + json.dumps(usage), "")


def _read_journal(path, *, episodes, attempts):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    usage = [r for r in records if r.get("kind") == "attempt_usage"]
    assert len(usage) == len({tuple(r["attempt_key"]) for r in usage}) == attempts
    assert len([r for r in records if "row" in r]) == episodes
    assert len(records) == 1 + attempts + episodes
    return usage


def test_partial_live_resume_never_reissues_completed_calls(tmp_path, monkeypatch, live_stream):
    path = tmp_path / "journal.jsonl"
    mocked = Mock(side_effect=[_result(0), _result(1), KeyboardInterrupt()])
    monkeypatch.setattr("cepr_drift.proposers._run_codex", mocked)
    with pytest.raises(KeyboardInterrupt):
        run_benchmark(**live_stream, checkpoint_jsonl=path)
    _read_journal(path, episodes=2, attempts=2)
    with path.open("ab") as f:
        f.write(b'{"torn":')
    mocked.reset_mock(side_effect=True)
    mocked.side_effect = [_result(i) for i in range(2, 7)]
    resumed = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert mocked.call_count == 5
    assert resumed["status"] == "completed" and len(resumed["episodes"]) == 7
    _read_journal(path, episodes=7, attempts=7)
    mocked.reset_mock(side_effect=True)
    again = run_benchmark(**live_stream, checkpoint_jsonl=path)
    mocked.assert_not_called()
    assert again["evidence_sha256"] == resumed["evidence_sha256"]
    assert again["content_sha256"] == resumed["content_sha256"]
    _read_journal(path, episodes=7, attempts=7)
    with pytest.raises(ValueError, match="configuration"):
        run_benchmark(**live_stream, checkpoint_jsonl=path, seed=43)


def test_resume_restores_negotiated_cli_schema_support(tmp_path, monkeypatch, live_stream):
    path = tmp_path / "older-cli.jsonl"
    unsupported = subprocess.CompletedProcess([], 2, "", "unexpected argument --output-schema")
    first = Mock(side_effect=[unsupported, _result(0), KeyboardInterrupt()])
    monkeypatch.setattr("cepr_drift.proposers._run_codex", first)
    with pytest.raises(KeyboardInterrupt):
        run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert ["--output-schema" in call.args[0] for call in first.call_args_list] == [True, False, False]
    _read_journal(path, episodes=1, attempts=2)
    resumed = Mock(side_effect=[_result(i) for i in range(1, 7)])
    monkeypatch.setattr("cepr_drift.proposers._run_codex", resumed)
    report = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert all("--output-schema" not in call.args[0] for call in resumed.call_args_list)
    assert report["overall"]["flat_archive_sym"]["total_llm_calls"] == 7
    assert resumed.call_count == 6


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
        mp.setattr("cepr_drift.proposers._run_codex", cli)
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
    monkeypatch.setattr("cepr_drift.proposers._run_codex", resumed_cli)
    report = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert report["status"] == "completed"
    assert resumed_cli.call_count + persisted == 8
    _read_journal(path, episodes=7, attempts=8)
    first = report["episodes"][0]["cost_entry"]
    assert first["proposer_attempts"] == first["llm_calls"] == 2
    assert first["total_cost"] == 42
    assert report["overall"]["flat_archive_sym"]["total_cost"] == 8 * 21
    assert report["overall"]["flat_archive_sym"]["total_llm_calls"] == 8


def test_five_consecutive_failures_checkpoint_all_metered_turns(tmp_path, monkeypatch, live_stream):
    path = tmp_path / "journal.jsonl"
    failed = Mock(return_value=_result(0, valid=False))
    monkeypatch.setattr("cepr_drift.proposers._run_codex", failed)
    report = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert failed.call_count == 15
    assert report["status"] == "circuit_open"
    _read_journal(path, episodes=5, attempts=15)
    arm = report["overall"]["flat_archive_sym"]
    assert arm["episodes"] == 5 and arm["infra_error_rate"] == 1.0
    assert arm["hard_safety_violation_rate"] is None
    assert arm["total_llm_calls"] == 15 and arm["total_cost"] == 15 * 21
    healthy = Mock(return_value=_result(5))
    monkeypatch.setattr("cepr_drift.proposers._run_codex", healthy)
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


def test_content_digest_excludes_only_timing(live_stream, monkeypatch):
    monkeypatch.setattr("cepr_drift.proposers._run_codex", Mock(return_value=_result(0)))
    report = run_benchmark(**live_stream)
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

def test_breaker_counts_failures_on_both_sides_of_interruption(tmp_path, monkeypatch, live_stream):
    path = tmp_path / "failures.jsonl"
    failed = _result(0, valid=False)
    monkeypatch.setattr("cepr_drift.proposers._run_codex", Mock(side_effect=[failed] * 12 + [KeyboardInterrupt()]))
    with pytest.raises(KeyboardInterrupt):
        run_benchmark(**live_stream, checkpoint_jsonl=path)
    _read_journal(path, episodes=4, attempts=12)
    one_more = Mock(return_value=failed)
    monkeypatch.setattr("cepr_drift.proposers._run_codex", one_more)
    report = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert report["status"] == "circuit_open"
    assert len(report["episodes"]) == 5 and one_more.call_count == 3
