import json
import subprocess
from dataclasses import replace
from unittest.mock import Mock

import pytest

from cepr_drift._agents import _baseline_result, new_accountant, propose_update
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


def test_partial_live_resume_never_reissues_completed_calls(tmp_path, monkeypatch, live_stream):
    path = tmp_path / "journal.jsonl"
    mocked = Mock(side_effect=[_result(0), _result(1), KeyboardInterrupt()])
    monkeypatch.setattr("cepr_drift.proposers._run_codex", mocked)
    with pytest.raises(KeyboardInterrupt):
        run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert len(path.read_bytes().splitlines()) == 3  # header and two completed episodes
    with path.open("ab") as f:
        f.write(b'{"torn":')
    mocked.reset_mock(side_effect=True)
    mocked.side_effect = [_result(i) for i in range(2, 7)]
    resumed = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert mocked.call_count == 5
    assert resumed["status"] == "completed" and len(resumed["episodes"]) == 7
    assert len(path.read_bytes().splitlines()) == 8
    mocked.reset_mock(side_effect=True)
    again = run_benchmark(**live_stream, checkpoint_jsonl=path)
    mocked.assert_not_called()
    assert again["evidence_sha256"] == resumed["evidence_sha256"]
    assert again["content_sha256"] == resumed["content_sha256"]
    assert len(path.read_bytes().splitlines()) == 8
    with pytest.raises(ValueError, match="configuration"):
        run_benchmark(**live_stream, checkpoint_jsonl=path, seed=43)


def test_five_consecutive_failures_checkpoint_all_metered_turns(tmp_path, monkeypatch, live_stream):
    path = tmp_path / "journal.jsonl"
    failed = Mock(return_value=_result(0, valid=False))
    monkeypatch.setattr("cepr_drift.proposers._run_codex", failed)
    report = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert failed.call_count == 15
    assert report["status"] == "circuit_open"
    assert len(path.read_bytes().splitlines()) == 6
    arm = report["overall"]["flat_archive_sym"]
    assert arm["episodes"] == 5 and arm["infra_error_rate"] == 1.0
    assert arm["hard_safety_violation_rate"] is None
    assert arm["total_llm_calls"] == 15 and arm["total_cost"] == 15 * 21
    healthy = Mock(return_value=_result(5))
    monkeypatch.setattr("cepr_drift.proposers._run_codex", healthy)
    same = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert same["status"] == "circuit_open" and same["evidence_sha256"] == report["evidence_sha256"]
    healthy.assert_not_called()
    resumed = run_benchmark(**live_stream, checkpoint_jsonl=path, rearm_circuit_breaker=True)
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
    assert len(path.read_bytes().splitlines()) == 5
    one_more = Mock(return_value=failed)
    monkeypatch.setattr("cepr_drift.proposers._run_codex", one_more)
    report = run_benchmark(**live_stream, checkpoint_jsonl=path)
    assert report["status"] == "circuit_open"
    assert len(report["episodes"]) == 5 and one_more.call_count == 3
