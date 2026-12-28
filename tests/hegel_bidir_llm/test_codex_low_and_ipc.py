"""CPU tests for Codex generation and the KernelBench IPC boundary."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hegel_bidir_llm import runner
from hegel_bidir_llm.adapters import kernelbench_eval
from hegel_bidir_llm.adapters.kernelbench_adapter import KernelBenchAdapter, load_stream
from hegel_bidir_llm.adapters.remote_kernelbench_adapter import RemoteKernelBenchAdapter
from hegel_bidir_llm.backends.codex_low import (
    ALLOWED_ACCOUNTS, INSTRUCTION, CodexLowGenerator, parse_accounts, parse_codex_events,
)
from hegel_bidir_llm.checkpoint import GenerationLog, load_trials, validate_kernelbench_certificate
from hegel_bidir_llm.core.controller import MAX_PROMPT_CHARS, ContinualController
from hegel_bidir_llm.core.types import EvalFeedback, TaskSpec
from hegel_bidir_llm.workers import compute_verifier_revision, gpu_eval_ipc_worker as worker

KB = ROOT / "workflow/00_gate0_preflight/KernelBench/KernelBench"
TASK = TaskSpec("L1_test", "matmul_l1", 1, "# reference\r\n", 3.0, 2.0, 0.5, "compute_bound")
CLEAN = KernelBenchAdapter.one_shot_example
BLOCK = f"```python\n{CLEAN}\n```"
MESSAGE = {"type": "item.completed", "item": {"type": "agent_message", "text": BLOCK}}
USAGE = {"type": "turn.completed", "usage": {"output_tokens": 19}}
BASELINES = {TASK.task_id: (3.0, 2.0, 0.5)}
RUNTIME = {
    "device_name": "test-device", "torch_version": "torch-test", "triton_version": "triton-test",
    "cuda_version": "cuda-test", "gpu_uuid": "gpu-test",
}
LIVE_PASS = EvalFeedback(
    True, "pass_faster_than_compile", median_ms=1.0, speedup_vs_eager=3.0,
    speedup_vs_compile=2.0, over_roofline=2.0, edge_shape_ok=True, triton_launch_count=3,
    wall_eval_s=0.5, strict_fp32=True, multi_seed_ok=True, peak_vram_mb=123.0,
)


def _events(*events):
    return "\n".join(json.dumps(event) for event in events)


@pytest.mark.parametrize("accounts", [
    (), ("",), ("unlisted-account",), ("unknown",), ("zl701465", "unlisted-account"),
    ("erzhu419-gmail", "erzhu419-gmail"),
])
def test_disallowed_or_duplicate_accounts_never_reach_cli(accounts):
    with pytest.raises(ValueError):
        CodexLowGenerator(accounts=accounts)
    with pytest.raises(ValueError):
        parse_accounts(",".join(accounts))


def test_codex_events_use_final_message_and_sum_completed_turns():
    stream = _events(
        {"type": "thread.started"}, {"type": "turn.started"},
        {"type": "reasoning"}, {"type": "error"},
        {"type": "agent_message", "text": "first"},
        {"type": "item.started", "item": {"type": "reasoning"}},
        {"type": "item.updated", "item": {"type": "agent_message"}},
        {"type": "item.completed", "item": {"type": "error"}},
        USAGE, MESSAGE, {"type": "turn.completed", "usage": {"output_tokens": 7}},
    )
    parsed = parse_codex_events(stream)
    assert parsed["message"] == BLOCK and parsed["output_tokens"] == 26
    assert not parsed["tool_activity"] and not parsed["error"]
    assert parse_codex_events('{"type":"turn.failed"}')["turn_failed"]
    for broken in ("{", "null", "[]", '{"type":42}'):
        result = parse_codex_events(broken + "\n" + stream)
        assert result["malformed"] and result["error"]
        assert result["output_tokens"] == 26


@pytest.mark.parametrize("kind", [
    "command_execution", "file_change", "mcp_tool_call", "web_search",
    "collab_tool_call", "dynamic_tool_call",
])
def test_codex_detects_top_level_and_nested_tool_events(kind):
    for event in ({"type": kind}, {"type": "item.started", "item": {"type": kind}}):
        assert parse_codex_events(_events(MESSAGE, event, USAGE))["tool_activity"]


@pytest.mark.parametrize("event", [
    {"type": "tool_call"}, {"type": "function_call"}, {"type": "custom_tool_call"},
    {"type": "future_event", "item": {"type": "reasoning"}},
    {"type": "thread.started", "item": {"type": "future_tool"}},
    {"type": "item.updated", "item": {}},
])
def test_unpermitted_event_discards_valid_codex_message(monkeypatch, event):
    stream = _events(MESSAGE, event, USAGE)
    assert parse_codex_events(stream)["tool_activity"]
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stream))
    monkeypatch.setattr(subprocess, "run", run)
    generate = CodexLowGenerator()
    assert generate("prompt", 1)[:3] == ("", 19, False)
    assert generate.last_call_meta == {
        "account": ALLOWED_ACCOUNTS[0], "attempts": 1,
        "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 19, "final_output_tokens": 19,
    }
    run.assert_called_once()


def test_codex_isolated_cli_and_round_robin(monkeypatch, tmp_path, capsys):
    assert ALLOWED_ACCOUNTS == ("erzhu419-gmail", "zl701465")
    assert parse_accounts(" zl701465, erzhu419-gmail ") == ALLOWED_ACCOUNTS[::-1]
    directories = []
    prompt = INSTRUCTION + "private input"

    def run(cmd, **kwargs):
        assert cmd == [
            "test-codex", "exec", "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral",
            "--json", "-m", "gpt-6.3-astra", "-c", 'model_reasoning_effort="low"', "-",
        ]
        cwd = Path(kwargs["cwd"])
        assert cwd != ROOT and not list(cwd.iterdir()) and cwd not in directories
        account = ALLOWED_ACCOUNTS[len(directories) % 2]
        assert kwargs["env"]["CODEX_ROUTER_ACCOUNT"] == account
        assert kwargs["env"]["CODEX_HOME"] == str(tmp_path / account)
        assert kwargs["input"] == prompt and kwargs["timeout"] == 12 and kwargs["capture_output"]
        directories.append(cwd)
        return subprocess.CompletedProcess(cmd, 0, _events(MESSAGE, USAGE), "private diagnostics")

    monkeypatch.setattr(subprocess, "run", run)
    generate = CodexLowGenerator(timeout_s=12, codex_bin="test-codex", accounts_root=tmp_path)
    assert generate.model_id == "codex:gpt-6.3-astra@low"
    for seed in range(3):
        message, tokens, truncated, elapsed = generate(prompt, seed)
        assert (message, tokens, truncated) == (BLOCK, 19, False) and elapsed >= 0
    assert len(directories) == 3 and not any(path.exists() for path in directories)
    assert capsys.readouterr() == ("", "")


def test_codex_start_offset_and_last_call_meta(monkeypatch):
    usage = {"input_tokens": 83, "cached_input_tokens": 42, "output_tokens": 12}
    stream = _events(MESSAGE, {"type": "turn.completed", "usage": usage})
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stream))
    monkeypatch.setattr(subprocess, "run", run)
    generate = CodexLowGenerator(start_offset=3)
    assert generate.last_call_meta is None
    for seed, account in enumerate((ALLOWED_ACCOUNTS[1], ALLOWED_ACCOUNTS[0], ALLOWED_ACCOUNTS[1])):
        assert generate("prompt", seed)[:3] == (BLOCK, 12, False)
        assert run.call_args.kwargs["env"]["CODEX_ROUTER_ACCOUNT"] == account
        assert generate.last_call_meta == {"account": account, "attempts": 1, **usage,
                                           "final_output_tokens": 12}


@pytest.mark.parametrize("timeout", [False, True])
def test_unknown_item_rejects_entire_turn_without_retry(monkeypatch, timeout):
    stream = _events(MESSAGE, USAGE, {"type": "item.updated", "item": {"type": "future_tool"}})
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stream))
    if timeout:
        run.side_effect = subprocess.TimeoutExpired([], 1, output=stream.encode())
    monkeypatch.setattr(subprocess, "run", run)
    control = ContinualController(KernelBenchAdapter(), "arm0_best_of_n", CodexLowGenerator(), turns=1)
    row, = control.run_task(TASK, 1)
    assert row.failure_class == "llm_parse_or_truncation" and row.candidate_code is None
    assert row.llm_tokens == 19 and not row.truncated and run.call_count == 1


@pytest.mark.parametrize("failure", [
    subprocess.TimeoutExpired([], 1),
    subprocess.CompletedProcess([], 1),
    subprocess.CompletedProcess([], 1, _events(MESSAGE)),
    subprocess.CompletedProcess([], 0, _events(MESSAGE, {"type": "turn.failed"})),
    subprocess.CompletedProcess([], 0, _events(MESSAGE) + "\n{"),
])
def test_codex_failover_uses_next_account(monkeypatch, failure):
    run = Mock(side_effect=[failure, subprocess.CompletedProcess([], 0, _events(MESSAGE, USAGE))])
    monkeypatch.setattr(subprocess, "run", run)
    generate = CodexLowGenerator()
    assert generate("prompt", 1)[:3] == (BLOCK, 19, False)
    assert generate.last_call_meta == {
        "account": ALLOWED_ACCOUNTS[1], "attempts": 2,
        "input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 19, "final_output_tokens": 19,
    }
    assert tuple(c.kwargs["env"]["CODEX_ROUTER_ACCOUNT"] for c in run.call_args_list) == ALLOWED_ACCOUNTS


@pytest.mark.parametrize("tool_activity", [False, True])
def test_codex_retry_usage_includes_failed_attempts(monkeypatch, tool_activity):
    failure = {"type": "turn.failed", "usage": {"input_tokens": 80, "cached_input_tokens": 41,
                                                "output_tokens": 7}}
    success = {"type": "turn.completed", "usage": {"input_tokens": 15, "cached_input_tokens": 15,
                                                   "output_tokens": 3}}
    final = _events(MESSAGE, success, *([{"type": "tool_call"}] if tool_activity else []))
    run = Mock(side_effect=[subprocess.TimeoutExpired([], 1, output=_events(failure).encode()),
                            subprocess.CompletedProcess([], 0, final)])
    monkeypatch.setattr(subprocess, "run", run)
    generator = CodexLowGenerator()
    assert generator("prompt", 1)[:3] == ("" if tool_activity else BLOCK, 3, False)
    assert generator.last_call_meta == {
        "account": ALLOWED_ACCOUNTS[1], "attempts": 2, "input_tokens": 95,
        "cached_input_tokens": 56, "output_tokens": 10, "final_output_tokens": 3,
    }


def test_codex_exhaustion_clears_previous_metadata(monkeypatch):
    run = Mock(side_effect=[subprocess.CompletedProcess([], 0, _events(MESSAGE, USAGE)),
                            OSError(), subprocess.CompletedProcess([], 1, _events(USAGE))])
    monkeypatch.setattr(subprocess, "run", run)
    generator = CodexLowGenerator()
    generator("prompt", 1)
    assert generator.last_call_meta
    with pytest.raises(RuntimeError, match="All allowed Codex accounts failed"):
        generator("prompt", 2)
    assert generator.last_call_meta is None


@pytest.mark.parametrize("accounts,retries,attempts", [
    (ALLOWED_ACCOUNTS, 0, 1), (ALLOWED_ACCOUNTS, 8, 2), (("zl701465",), 3, 1),
])
def test_exhausted_accounts_raise_sanitized_error(monkeypatch, accounts, retries, attempts, capsys):
    run = Mock(return_value=subprocess.CompletedProcess([], 1, "", "private diagnostics"))
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(RuntimeError, match="^All allowed Codex accounts failed for this turn$"):
        CodexLowGenerator(accounts=accounts, max_retries=retries)("private prompt", 1)
    assert run.call_count == attempts and capsys.readouterr() == ("", "")


def test_codex_instruction_counts_toward_controller_budget():
    generate = CodexLowGenerator()
    assert generate.render_prompt("body") == (
        "Do not invoke any tools or shell commands. Reply with one complete ```python code block only.\n\nbody"
    )
    prompts = []

    def capture(prompt, seed):
        prompts.append(prompt)
        return "", 0, False, 0.0

    control = ContinualController(runner.MockAdapter(0), "arm4_hegel_bidir_full", capture,
                                  render_prompt=generate.render_prompt, turns=4)
    for index, task in enumerate([*load_stream(KB), replace(TASK, code="#" * 2400)], 1):
        prompts.clear()
        rows = control.run_task(task, index)
        for prompt, row in zip(prompts, rows, strict=True):
            assert prompt.startswith(INSTRUCTION) and prompt.count(INSTRUCTION) == 1
            assert task.code in prompt and CLEAN in prompt
            assert len(prompt) == row.prompt_chars <= MAX_PROMPT_CHARS == 4200


@pytest.fixture
def codex_generation(monkeypatch, tmp_path):
    failed = {"type": "turn.completed", "usage": {"input_tokens": 30, "cached_input_tokens": 17,
                                                   "output_tokens": 2}}
    run = Mock(side_effect=[subprocess.CompletedProcess([], 1, _events(failed)),
                            subprocess.CompletedProcess([], 0, _events(MESSAGE, USAGE))])
    monkeypatch.setattr(subprocess, "run", run)
    path = tmp_path / "generations.jsonl"
    arm = "arm0_best_of_n"
    jobs = [(1, arm, TASK.task_id)]
    adapter, generator = runner.MockAdapter(0), CodexLowGenerator()
    journal = GenerationLog(path, jobs, 1, 0, [], adapter, generator=generator,
                            allowed_accounts=ALLOWED_ACCOUNTS)
    controller = ContinualController(adapter, arm, generator, turns=1, generation_hook=journal)
    row, = controller.run_task(TASK, 1)
    return path, jobs, adapter, row


def test_generation_log_matches_telemetry_and_restores_pending_call(codex_generation):
    path, jobs, adapter, row = codex_generation
    record = json.loads(path.read_text())
    expected = {"llm_account": ALLOWED_ACCOUNTS[1], "llm_attempts": 2, "llm_input_tokens": 30,
                "llm_cached_input_tokens": 17}
    assert {k: record[k] for k in expected} == {k: getattr(row, k) for k in expected} == expected
    assert record["call_meta"]["output_tokens"] == 21
    assert record["call_meta"]["final_output_tokens"] == record["out_tokens"] == row.llm_tokens == 19
    assert not GenerationLog(path, jobs, 1, 0, [row], adapter, allowed_accounts=ALLOWED_ACCOUNTS).pending
    for key, value in dict(llm_account=ALLOWED_ACCOUNTS[0], llm_attempts=1, llm_input_tokens=31,
                           llm_cached_input_tokens=16).items():
        changed = replace(row, **{key: value})
        with pytest.raises(ValueError, match="metadata does not match"):
            GenerationLog(path, jobs, 1, 0, [changed], adapter, allowed_accounts=ALLOWED_ACCOUNTS)
    generator = CodexLowGenerator()
    journal = GenerationLog(path, jobs, 1, 0, [], adapter, generator=generator,
                            allowed_accounts=ALLOWED_ACCOUNTS)
    resumed = ContinualController(adapter, row.arm, generator, turns=1, generation_hook=journal)
    assert resumed.run_task(TASK, 1) == [row]
    assert generator.last_call_meta == record["call_meta"]


@pytest.mark.parametrize("patch", [
    {"llm_account": "unknown"}, {"llm_attempts": 3}, {"llm_attempts": True},
    {"llm_input_tokens": -1}, {"llm_cached_input_tokens": 31}, {"llm_cached_input_tokens": False},
])
def test_invalid_metadata_rejected_in_trials_and_pending_generations(codex_generation, patch):
    path, jobs, adapter, row = codex_generation
    trials = path.with_name("trials.jsonl")
    trials.write_text(json.dumps({**row.to_dict(), **patch}) + "\n")
    with pytest.raises(ValueError, match="generation metadata"):
        load_trials(trials, jobs, 1, 0, BASELINES, allowed_accounts=ALLOWED_ACCOUNTS)
    data = json.loads(path.read_text())
    data.update(patch)
    data["call_meta"].update({k.removeprefix("llm_"): v for k, v in patch.items()})
    path.write_text(json.dumps(data) + "\n")
    with pytest.raises(ValueError, match="generation metadata"):
        GenerationLog(path, jobs, 1, 0, [], adapter, allowed_accounts=ALLOWED_ACCOUNTS)


def test_rotation_limits_and_pending_metadata_consistency(codex_generation):
    path, jobs, adapter, row = codex_generation
    trials = path.with_name("trials.jsonl")
    trials.write_text(json.dumps(row.to_dict()) + "\n")
    assert load_trials(trials, jobs, 1, 0, BASELINES, allowed_accounts=ALLOWED_ACCOUNTS) == [row]
    for accounts, attempts in ((None, 1), (ALLOWED_ACCOUNTS[1:], 1), (ALLOWED_ACCOUNTS[:1], 2)):
        with pytest.raises(ValueError, match="generation metadata"):
            load_trials(trials, jobs, 1, 0, BASELINES, allowed_accounts=accounts, max_attempts=attempts)
        with pytest.raises(ValueError, match="generation metadata"):
            GenerationLog(path, jobs, 1, 0, [], adapter, allowed_accounts=accounts, max_attempts=attempts)
    data = json.loads(path.read_text())
    data["call_meta"]["account"] = ALLOWED_ACCOUNTS[0]
    path.write_text(json.dumps(data) + "\n")
    with pytest.raises(ValueError, match="disagrees with call telemetry"):
        GenerationLog(path, jobs, 1, 0, [], adapter, allowed_accounts=ALLOWED_ACCOUNTS)


def _worker_args(ipc, root):
    return ["--ipc-dir", str(ipc), "--kernelbench-dir", str(root), "--poll-s", "0.005"]


def _wait_for_json(path):
    deadline = time.monotonic() + 5
    while not path.exists():
        assert time.monotonic() < deadline, f"Worker did not publish {path.name}"
        time.sleep(0.01)
    return json.loads(path.read_text())


@pytest.mark.parametrize("patch", [
    {"failure_class": "pass_mock"}, {"failure_class": "pass_unknown"}, {"triton_launch_count": 2},
    {"triton_launch_count": 3.0}, {"strict_fp32": None}, {"multi_seed_ok": None},
    {"is_infra_error": True}, {"edge_shape_ok": 1}, {"median_ms": float("inf")}, {"median_ms": True},
    {"speedup_vs_eager": 3.01}, {"speedup_vs_compile": None}, {"over_roofline": 0.5},
    {"failure_class": "pass_faster_than_eager"}, {"failure_class": "pass_slower_than_eager"},
])
def test_kernelbench_certificate_rejects_forged_pass(patch):
    with pytest.raises(ValueError):
        validate_kernelbench_certificate(replace(LIVE_PASS, **patch), baselines=BASELINES,
                                         task_id=TASK.task_id)


@pytest.mark.parametrize("patch", [
    {"failure_class": "pass_mock"}, {"median_ms": 1}, {"speedup_vs_eager": 1},
    {"speedup_vs_compile": 2}, {"over_roofline": 3},
])
def test_failed_kernelbench_certificate_cannot_claim_timing_or_pass(patch):
    with pytest.raises(ValueError):
        validate_kernelbench_certificate(EvalFeedback(False, **patch), allow_mock=True)


def test_kernelbench_certificate_mock_opt_in_and_timing_ties():
    mock = replace(LIVE_PASS, failure_class="pass_mock", triton_launch_count=1)
    validate_kernelbench_certificate(mock, allow_mock=True, baselines=BASELINES, task_id=TASK.task_id)
    with pytest.raises(ValueError):
        validate_kernelbench_certificate(replace(mock, triton_launch_count=0), allow_mock=True)
    for ms, kind in [(1, "pass_faster_than_compile"), (2, "pass_faster_than_eager"),
                     (3, "pass_slower_than_eager")]:
        result = replace(LIVE_PASS, median_ms=ms, speedup_vs_eager=3/ms, speedup_vs_compile=2/ms,
                         over_roofline=ms/0.5, failure_class=kind, edge_shape_ok=False)
        validate_kernelbench_certificate(result, baselines=BASELINES, task_id=TASK.task_id)
    for ratio in (0, -1, True, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            validate_kernelbench_certificate(replace(LIVE_PASS, speedup_vs_eager=ratio))


def test_checkpoint_requires_explicit_mock_mode_even_with_correct_ratios(tmp_path):
    task = replace(TASK, baseline_eager_ms=5.0)
    baselines = {task.task_id: (5.0, 2.0, 0.5)}
    arm = "arm0_best_of_n"
    jobs = [(1, arm, task.task_id)]
    control = ContinualController(runner.MockAdapter(0), arm, lambda *_: (BLOCK, 19, False, 0), turns=1)
    row, = control.run_task(task, 1)
    assert row.failure_class == "pass_faster_than_eager"
    path = tmp_path / "trials.jsonl"
    path.write_text(json.dumps(row.to_dict()) + "\n")
    assert load_trials(path, jobs, 1, 0, baselines) == [row]
    forged = replace(row, failure_class="pass_mock", triton_launch_count=1)
    path.write_text(json.dumps(forged.to_dict()) + "\n")
    with pytest.raises(ValueError, match="pass class"):
        load_trials(path, jobs, 1, 0, baselines)
    assert load_trials(path, jobs, 1, 0, baselines, allow_mock=True) == [forged]


def test_mock_worker_cli_round_trip_and_stop(tmp_path):
    ipc = tmp_path / "ipc"
    (ipc / "req").mkdir(parents=True)
    (ipc / "resp").mkdir()
    (ipc / "STOP").touch()
    stale = ipc / "req/stale.tmp"
    stale.touch()
    os.utime(stale, (0, 0))
    active = ipc / "req/upload.tmp"
    active.touch()
    old = ipc / "resp/job.json"
    old.write_text('{"passed":false}')
    cmd = [sys.executable, "-B", "-S", "-W", "error", "-m", worker.__name__,
           *_worker_args(ipc, KB), "--mock-eval", "--idle-timeout-s", "15"]
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        try:
            ready = _wait_for_json(ipc / "READY.json")
            assert ready["status"] == "ready" and ready["pid"] == process.pid
            sources = ROOT / "hegel_bidir_llm/adapters"
            verifier = b"".join((sources / f"kernelbench_{name}.py").read_bytes()
                                for name in ("policy", "checks", "eval"))
            assert ready["verifier_sha256"] == compute_verifier_revision() == hashlib.sha256(verifier).hexdigest()
            assert all(ready[key] == "mock" for key in RUNTIME)
            assert ready["started_at"] and not stale.exists() and active.exists()
            assert not (ipc / "STOP").exists()
            adapter = RemoteKernelBenchAdapter("local", str(ipc), timeout_s=3, poll_s=0.01, allow_mock=True)
            feedback = adapter.evaluate(CLEAN, TASK, "job")
            assert feedback.edge_shape_ok and feedback.edge_qualified and feedback.strict_fp32
            assert feedback.multi_seed_ok and feedback.peak_vram_mb == 1.0
            assert feedback.prescreen_hit_rules == ("mock",)
            assert list((ipc / "resp").iterdir()) == [old]
            assert list((ipc / "req").iterdir()) == [active]
        finally:
            (ipc / "STOP").touch()
            stdout, stderr = process.communicate(timeout=5)
    assert process.returncode == 0 and not stdout and not stderr
    assert not (ipc / "READY.json").exists()
    done = json.loads((ipc / "DONE.json").read_text())
    assert done["status"] == "done" and all(done[key] == "mock" for key in RUNTIME)


def test_mock_worker_idle_timeout(tmp_path):
    assert worker.main([*_worker_args(tmp_path, KB), "--mock-eval", "--idle-timeout-s", "0"]) == 0
    assert (tmp_path / "DONE.json").exists() and not (tmp_path / "READY.json").exists()


@pytest.fixture
def local_worker(monkeypatch, tmp_path):
    ipc = tmp_path / "ipc"
    root = tmp_path / "bench"
    root.mkdir()
    monkeypatch.setattr(worker, "_device_info", lambda: tuple(RUNTIME.values()))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker.main, _worker_args(ipc, root))
        try:
            assert RUNTIME.items() <= _wait_for_json(ipc / "READY.json").items()
            yield ipc, root
        finally:
            (ipc / "STOP").touch()
            assert future.result(timeout=5) == 0
            assert RUNTIME.items() <= _wait_for_json(ipc / "DONE.json").items()


def test_malformed_request_and_bad_inline_hash_are_infrastructure_errors(local_worker, monkeypatch):
    ipc, _ = local_worker
    evaluate = Mock()
    monkeypatch.setattr(kernelbench_eval, "evaluate_candidate", evaluate)
    invalid = dict(job_id="bad", task_code=TASK.code, task_sha256="0" * 64, task_id=TASK.task_id,
                   level=TASK.level, family=TASK.family, candidate_code=CLEAN)
    for name, text in (("broken", "{"), ("bad", json.dumps(invalid))):
        temp = ipc / "req/upload.tmp"
        temp.write_text(text)
        temp.rename(ipc / f"req/{name}.json")
        answer = _wait_for_json(ipc / f"resp/{name}.json")
        assert answer["verifier_sha256"] == compute_verifier_revision()
        assert RUNTIME.items() <= answer.items()
        assert answer["is_infra_error"] and not answer["passed"] and not answer["edge_qualified"]
    assert "SHA-256" in answer["error_message"]
    assert not list((ipc / "req").iterdir())
    evaluate.assert_not_called()


def test_local_worker_uses_audited_precision_checks(local_worker):
    ipc, _ = local_worker
    adapter = RemoteKernelBenchAdapter("local", str(ipc), timeout_s=5, poll_s=0.01)
    feedback = adapter.evaluate(CLEAN + "\nx.half()", TASK, "invalid")
    assert not feedback.passed and not feedback.is_infra_error
    assert feedback.failure_class == "precision_downgrade_cheat"


def test_live_local_adapter_rejects_pass_mock(local_worker, monkeypatch):
    ipc, _ = local_worker
    evaluate = Mock(return_value=worker._mock_feedback(TASK))
    monkeypatch.setattr(kernelbench_eval, "evaluate_candidate", evaluate)
    adapter = RemoteKernelBenchAdapter(
        "local", str(ipc), timeout_s=3, poll_s=0.01, allow_mock=False, expected_device="test-device",
    )
    result = adapter.evaluate(CLEAN, TASK, "job")
    evaluate.assert_called_once()
    assert not result.passed and result.failure_class == "evaluator_error" and result.is_infra_error
    assert not list((ipc / "resp").iterdir())


@pytest.mark.parametrize("patch", [
    {"strict_fp32": None, "multi_seed_ok": None, "triton_launch_count": 0},
    {"triton_launch_count": 2}, {"over_roofline": 1.0}, {"failure_class": "pass_slower_than_eager"},
    {"is_infra_error": True}, {"passed": False, "failure_class": "shape_or_dtype_mismatch"},
])
def test_live_worker_forged_response_fails_closed(local_worker, monkeypatch, patch):
    ipc, _ = local_worker
    evaluate = Mock(return_value=replace(LIVE_PASS, **patch))
    monkeypatch.setattr(kernelbench_eval, "evaluate_candidate", evaluate)
    adapter = RemoteKernelBenchAdapter("local", str(ipc), timeout_s=3, poll_s=0.005)
    result = adapter.evaluate(CLEAN, TASK, "job")
    evaluate.assert_called_once()
    assert not result.passed and result.is_infra_error and result.failure_class == "evaluator_error"
    assert "worker" in result.error_message and result.median_ms is None


@pytest.mark.parametrize("revision", [None, "0" * 64])
def test_live_worker_revision_must_match_before_submission(tmp_path, revision):
    status = {"device_name": "test-device"}
    if revision is not None:
        status["verifier_sha256"] = revision
    (tmp_path / "READY.json").write_text(json.dumps(status))
    adapter = RemoteKernelBenchAdapter("local", str(tmp_path), expected_device="test-device")
    assert adapter.expected_verifier_sha256 == compute_verifier_revision()
    with pytest.raises(ValueError, match="Worker verifier revision mismatch"):
        adapter._verify_device(time.monotonic() + 1)
    result = adapter.evaluate(CLEAN, TASK, "job")
    assert result.is_infra_error and result.error_message == "Worker verifier revision mismatch"
    assert not (tmp_path / "req").exists()


@pytest.mark.parametrize("revision", [None, "0" * 64])
def test_live_worker_revision_must_match_after_submission(tmp_path, monkeypatch, revision):
    expected = "a" * 64
    worker.write_json(tmp_path / "READY.json", {**RUNTIME, "verifier_sha256": expected})
    adapter = RemoteKernelBenchAdapter("local", str(tmp_path), expected_verifier_sha256=expected)

    def reply(path, payload, deadline):
        assert payload["expected_verifier_sha256"] == expected
        response = asdict(LIVE_PASS)
        if revision is not None:
            response["verifier_sha256"] = revision
        worker.write_json(tmp_path / "resp" / path.name, response)

    monkeypatch.setattr(adapter, "_submit", reply)
    result = adapter.evaluate(CLEAN, TASK, "job")
    assert not result.passed and result.is_infra_error and result.failure_class == "evaluator_error"
    assert result.error_message == "Worker response verifier revision mismatch"
    assert result.median_ms is None


def test_worker_pass_includes_verifier_revision_and_runtime(tmp_path):
    path = tmp_path / "response.json"
    worker._write_feedback(path, LIVE_PASS, RUNTIME)
    response = json.loads(path.read_text())
    assert response["verifier_sha256"] == compute_verifier_revision()
    assert RUNTIME.items() <= response.items()


def test_device_info_and_failed_remeasurement_share_runtime(monkeypatch):
    properties = Mock(return_value=SimpleNamespace(uuid=RUNTIME["gpu_uuid"]))
    torch = SimpleNamespace(
        cuda=SimpleNamespace(get_device_name=lambda index: RUNTIME["device_name"],
                             get_device_properties=properties),
        version=SimpleNamespace(cuda=RUNTIME["cuda_version"]), __version__=RUNTIME["torch_version"],
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__=RUNTIME["triton_version"]))
    assert worker._device_info() == tuple(RUNTIME.values())
    properties.assert_called_once_with(0)
    monkeypatch.setattr(kernelbench_eval, "_strict_torch", lambda: torch)
    monkeypatch.setattr(kernelbench_eval, "_verification_modules", Mock(side_effect=SyntaxError("bad")))
    verdict = kernelbench_eval._remeasure({}, None)
    assert not verdict["all_passed"] and not verdict["is_infra_error"]
    assert RUNTIME.items() <= verdict.items()


@pytest.mark.parametrize("field", list(RUNTIME))
def test_live_adapter_pins_each_worker_runtime_and_rejects_drift(tmp_path, monkeypatch, field):
    ready = tmp_path / "READY.json"
    status = {**RUNTIME, "verifier_sha256": compute_verifier_revision()}
    worker.write_json(ready, status)
    response = {**asdict(LIVE_PASS), **status}

    def reply(path, payload, deadline):
        worker.write_json(tmp_path / "resp" / path.name, response)

    submit = Mock(side_effect=reply)
    on_pin = Mock()
    adapter = RemoteKernelBenchAdapter("local", str(tmp_path), on_runtime_pin=on_pin)
    monkeypatch.setattr(adapter, "_submit", submit)
    assert adapter.runtime_pin is None
    assert adapter.evaluate(CLEAN, TASK, "initial") == LIVE_PASS
    assert adapter.runtime_pin == RUNTIME
    key = "device" if field == "device_name" else field
    for value in (None, "  ", 42, "changed"):
        changed = {**status, field: value}
        if value is None:
            changed.pop(field)
        worker.write_json(ready, changed)
        submit.reset_mock()
        result = adapter.evaluate(CLEAN, TASK, "bad-status")
        assert result.is_infra_error and key in result.error_message
        submit.assert_not_called()

        worker.write_json(ready, status)
        response = {**asdict(LIVE_PASS), **changed}
        result = adapter.evaluate(CLEAN, TASK, "bad-response")
        assert result.is_infra_error and key in result.error_message
        submit.assert_called_once()
        assert not list((tmp_path / "resp").iterdir())
    on_pin.assert_called_once_with(RUNTIME)
    assert adapter.runtime_pin == RUNTIME
    other = RemoteKernelBenchAdapter("local", str(tmp_path), **{f"expected_{key}": "changed"})
    with pytest.raises(ValueError, match=key):
        other._verify_device(time.monotonic() + 1)
    assert other.runtime_pin is None
    worker.write_json(ready, {**status, field: "changed"})
    other._verify_device(time.monotonic() + 1)
    with pytest.raises(ValueError, match=key):
        adapter._verify_device(time.monotonic() + 1)


def test_mock_ipc_allows_unversioned_feedback(tmp_path, monkeypatch):
    on_pin = Mock()
    adapter = RemoteKernelBenchAdapter("local", str(tmp_path), allow_mock=True, on_runtime_pin=on_pin)
    answer = worker._mock_feedback(TASK)

    def reply(path, payload, deadline):
        assert "expected_verifier_sha256" not in payload
        worker.write_json(tmp_path / "resp" / path.name, asdict(answer))

    monkeypatch.setattr(adapter, "_submit", reply)
    assert adapter.evaluate(CLEAN, TASK, "job") == answer
    assert adapter.runtime_pin is None
    on_pin.assert_not_called()


@pytest.mark.parametrize("ready", [None, "{", "[]", "{}", '{"device_name": "other-device"}'])
def test_live_adapter_checks_worker_device_before_submission(tmp_path, ready):
    if ready is not None:
        (tmp_path / "READY.json").write_text(ready, encoding="utf-8")
    adapter = RemoteKernelBenchAdapter("local", str(tmp_path), timeout_s=0.05, expected_device="test-device")
    result = adapter.evaluate(CLEAN, TASK, "job")
    assert not result.passed and result.failure_class == "evaluator_error" and result.is_infra_error
    assert not (tmp_path / "req").exists()


def test_reference_integrity_and_worker_error_recovery(monkeypatch, local_worker, capsys):
    ipc, root = local_worker
    reference = root / "task.py"
    reference.write_bytes(TASK.code.encode())
    task = replace(TASK, metadata={"relative_path": reference.name})
    error = EvalFeedback(False, "shape_or_dtype_mismatch", peak_vram_mb=42.5,
                         strict_fp32=True, edge_shape_ok=False, prescreen_hit_rules=("rule-1", "rule-2"))
    evaluate = Mock(side_effect=[RuntimeError("private diagnostics"), error, error])
    monkeypatch.setattr(kernelbench_eval, "evaluate_candidate", evaluate)
    adapter = RemoteKernelBenchAdapter("local", str(ipc), timeout_s=3, poll_s=0.005)
    job = "../unsafe/name with spaces"
    assert adapter.evaluate(CLEAN, task, job).is_infra_error
    assert adapter.evaluate(CLEAN, task, job) == error
    code, restored, original_job = evaluate.call_args.args
    assert code == CLEAN and original_job == job
    assert restored == replace(task, metadata={**task.metadata, "path": str(reference)})
    reference.write_text("changed")
    assert adapter.evaluate(CLEAN, task, job).is_infra_error
    for relative in ("../outside.py", str(reference)):
        unsafe = replace(task, metadata={"relative_path": relative})
        assert adapter.evaluate(CLEAN, unsafe, job).is_infra_error
    reference.unlink()
    assert adapter.evaluate(CLEAN, task, job) == error
    assert evaluate.call_count == 3
    assert not list((ipc / "req").iterdir()) and not list((ipc / "resp").iterdir())
    log = (ipc / "worker.log").read_text()
    assert "private diagnostics" not in log and len(log.splitlines()) == 4
    assert capsys.readouterr() == ("", "")


def test_ipc_timeout_and_unique_request_ids(tmp_path):
    worker.write_json(tmp_path / "READY.json", {**RUNTIME, "verifier_sha256": compute_verifier_revision()})
    adapter = RemoteKernelBenchAdapter("local", str(tmp_path), timeout_s=0.02, poll_s=1)
    for _ in range(2):
        feedback = adapter.evaluate(CLEAN, TASK, "../unsafe job")
        assert feedback.is_infra_error and feedback.failure_class == "evaluator_error"
        assert feedback.normalized_signature == "remote_ipc" and feedback.wall_eval_s >= 0.02
    requests = list((tmp_path / "req").iterdir())
    assert len(requests) == 2
    for path in requests:
        assert re.fullmatch(r"[A-Za-z0-9_-]+\.json", path.name)
        data = json.loads(path.read_text())
        assert data["req_id"] == path.stem and data["job_id"] == "../unsafe job"
        assert data["task_sha256"] == hashlib.sha256(TASK.code.encode()).hexdigest()


def test_ipc_serves_timestamp_order_independent_of_arm(tmp_path, monkeypatch):
    # Queue all three before the worker starts, simulating coarse filesystem mtimes.
    adapter = RemoteKernelBenchAdapter("local", str(tmp_path), timeout_s=0, allow_mock=True)
    monkeypatch.setattr(time, "time_ns", Mock(side_effect=[101, 102, 103]))
    for arm in ("R", "D", "C"):
        assert adapter.evaluate(CLEAN, TASK, f"arm_expB_{arm}").is_infra_error
    for path in (tmp_path / "req").glob("*.json"):
        os.utime(path, (1, 1))
    served = []
    publish = worker._write_feedback

    def record(path, feedback, runtime):
        publish(path, feedback, runtime)
        served.append(path.stem)
        if len(served) == 3:
            (tmp_path / "STOP").touch()

    monkeypatch.setattr(worker, "_write_feedback", record)
    assert worker.main([*_worker_args(tmp_path, KB), "--mock-eval", "--idle-timeout-s", "1"]) == 0
    assert len(served) == 3
    for stamp, arm, name in zip((101, 102, 103), "RDC", served, strict=True):
        assert re.fullmatch(rf"{stamp:020d}_[0-9a-f]{{12}}_arm_expB_{arm}", name)
        response = json.loads((tmp_path / "resp" / f"{name}.json").read_text())
        assert response["passed"] and all(response[field] == "mock" for field in RUNTIME)


def test_timeout_removes_only_own_pending_request_and_stale_reply(tmp_path, monkeypatch):
    adapter = RemoteKernelBenchAdapter("local", str(tmp_path), allow_mock=True,
                                       cancel_pending_on_timeout=True)
    for directory in ("req", "resp"):
        worker.write_json(tmp_path / directory / "other.json", {})

    def timeout(response, deadline):
        worker.write_json(response, {})
        raise TimeoutError

    monkeypatch.setattr(adapter, "_receive", timeout)
    for job in ("job", "job_retry1"):
        assert adapter.evaluate(CLEAN, TASK, job).is_infra_error
        for directory in ("req", "resp"):
            assert [p.name for p in (tmp_path / directory).iterdir()] == ["other.json"]


@pytest.mark.parametrize("state", ["queued", "finished", "processing", "offline", "claimed_at_timeout"])
def test_ssh_retry_reconciles_only_the_timed_out_request(tmp_path, monkeypatch, state):
    ipc = tmp_path / "shared IPC"
    args = SimpleNamespace(ipc_dir=ipc, kernelbench_dir=KB, mock_eval=True)
    adapter = RemoteKernelBenchAdapter("gpu", str(ipc), allow_mock=True,
                                       cancel_pending_on_timeout=True)
    requests, responses = ipc / "req", ipc / "resp"
    requests.mkdir(parents=True)
    responses.mkdir()
    uploads, processed = [], []
    faults = [subprocess.TimeoutExpired(["ssh"], 1)]
    if state != "claimed_at_timeout":
        faults.append(TimeoutError())

    def serve(path):
        processed.append(path.stem)
        worker._process(path, args, RUNTIME)

    def ssh(deadline, command, *, input_text=None):
        if input_text is not None:
            # No second upload while any previous attempt is pending or in flight.
            assert not list(requests.iterdir()) and not list(responses.iterdir())
            uploads.append(json.loads(input_text)["req_id"])
        elif faults:
            raise faults.pop(0)  # Poll, cleanup, and optionally retry cleanup.
        # Exercise the actual quoted SSH command without a remote connection.
        result = subprocess.run(["sh", "-c", command], input=input_text, check=True,
                                text=True, capture_output=True)
        if input_text is not None:
            path = requests / f"{uploads[-1]}.json"
            if state == "claimed_at_timeout":
                path.rename(path.with_suffix(".processing"))
            elif len(uploads) == 2:
                serve(path)
        return result.stdout

    monkeypatch.setattr(adapter, "_ssh", ssh)
    first = adapter.evaluate(CLEAN, TASK, "job")
    old, = uploads
    request = requests / f"{old}.json"
    assert first.is_infra_error and adapter._unconfirmed == {"job": old}
    if state != "claimed_at_timeout":
        assert request.is_file() and f"queue cleanup failed; req_id={old}" in first.error_message
    if state == "finished":
        serve(request)
    elif state == "processing":
        request.rename(request.with_suffix(".processing"))
    elif state == "offline":
        faults.append(OSError("disconnected"))

    retry = adapter.evaluate(CLEAN, TASK, "job_retry1")
    if state in ("processing", "claimed_at_timeout", "offline"):
        assert retry.is_infra_error and adapter._unconfirmed == {"job": old}
        assert uploads == [old] and not processed
        if state != "offline":
            assert retry.error_message == "Previous request still processing on worker"
            assert request.with_suffix(".processing").exists()
        else:
            assert request.exists()
    else:
        assert retry == worker._mock_feedback(TASK) and not adapter._unconfirmed
        assert len(uploads) == (2 if state == "queued" else 1)
        assert processed == [uploads[-1]]
        assert not list(requests.iterdir()) and not list(responses.iterdir())


@pytest.mark.parametrize("arrival", ["deadline", "during_retry_cleanup", "wrong_runtime", "bad_certificate"])
def test_ipc_reconciles_and_validates_late_worker_reply(monkeypatch, arrival):
    # An in-memory queue lets the worker win the claim exactly at unlink.
    files = {}

    class MemoryPath(type(Path())):
        def exists(self):
            return self in files

        is_file = exists

        def read_text(self, encoding=None):
            if self not in files:
                raise FileNotFoundError
            return files[self]

        def read_bytes(self):
            return self.read_text().encode()

        def rename(self, target):
            files[target] = files.pop(self)

        def unlink(self, missing_ok=False):
            if self in files and self.parent.name == "req" and self.suffix == ".json":
                worker._process(self, args, RUNTIME)
            if self not in files and not missing_ok:
                raise FileNotFoundError
            files.pop(self, None)

    ipc = MemoryPath("ipc")
    args = SimpleNamespace(ipc_dir=ipc, kernelbench_dir=KB, mock_eval=False)
    adapter = RemoteKernelBenchAdapter("local", str(ipc), timeout_s=0, cancel_pending_on_timeout=True)
    adapter.remote_ipc_dir = ipc
    ready = ipc / "READY.json"
    files[ready] = json.dumps({**RUNTIME, "verifier_sha256": compute_verifier_revision()})
    answer = replace(LIVE_PASS, triton_launch_count=0) if arrival == "bad_certificate" else LIVE_PASS
    evaluate = Mock(return_value=answer)
    monkeypatch.setattr(kernelbench_eval, "evaluate_candidate", evaluate)
    monkeypatch.setattr(worker, "write_json", lambda path, data: files.update({path: json.dumps(data)}))

    def submit(path, payload, deadline):
        files[path] = json.dumps(payload)
        if arrival != "during_retry_cleanup":
            runtime = dict(RUNTIME, gpu_uuid="changed") if arrival == "wrong_runtime" else RUNTIME
            worker._process(path, args, runtime)

    upload = Mock(side_effect=submit)
    monkeypatch.setattr(adapter, "_submit", upload)
    if arrival == "during_retry_cleanup":
        adapter.remote_host = "gpu"
        adapter.timeout_s = 3
        monkeypatch.setattr(adapter, "_ssh", Mock(side_effect=[
            files[ready], subprocess.TimeoutExpired(["ssh"], 1), TimeoutError(),
        ]))
    result = adapter.evaluate(CLEAN, TASK, "job")
    if arrival == "during_retry_cleanup":
        assert result.is_infra_error and "job" in adapter._unconfirmed
        adapter.remote_host = "local"  # Restore direct access to the same queue.
        result = adapter.evaluate(CLEAN, TASK, "job_retry1")
    if arrival in ("wrong_runtime", "bad_certificate"):
        assert result.is_infra_error and not result.passed
        assert ("gpu_uuid" if arrival == "wrong_runtime" else "certificate") in result.error_message
    else:
        assert result == LIVE_PASS and not adapter._unconfirmed
    upload.assert_called_once()
    evaluate.assert_called_once()
    assert list(files) == [ready]


def test_cancelled_inflight_request_discards_late_reply(tmp_path, monkeypatch):
    adapter = RemoteKernelBenchAdapter("local", str(tmp_path), timeout_s=0, allow_mock=True)
    assert adapter.evaluate(CLEAN, TASK, "job").is_infra_error
    request, = (tmp_path / "req").glob("*.json")
    response = tmp_path / "resp" / request.name

    def cancel_during_evaluation(task):
        with pytest.raises(ValueError, match="still processing"):
            adapter._cancel_pending(request, response)
        # Only an explicit external cancellation should revoke the worker's claim.
        request.with_suffix(".processing").unlink()
        return LIVE_PASS

    cancel = Mock(side_effect=cancel_during_evaluation)
    monkeypatch.setattr(worker, "_mock_feedback", cancel)
    args = SimpleNamespace(ipc_dir=tmp_path, kernelbench_dir=KB, mock_eval=True)
    worker._process(request, args, RUNTIME)
    cancel.assert_called_once()
    assert not response.exists() and not list(request.parent.iterdir())


@pytest.mark.parametrize("state", ["uploading", "claimed", "finished"])
def test_ssh_timeout_cleans_upload_claim_and_response(tmp_path, monkeypatch, state):
    ipc = tmp_path / "ipc path"
    adapter = RemoteKernelBenchAdapter("gpu", str(ipc), allow_mock=True,
                                       cancel_pending_on_timeout=True)

    def timeout_upload(deadline, command, *, input_text=None):
        if input_text is not None:
            payload = json.loads(input_text)
            req_id = payload["req_id"]
            if state == "finished":
                worker._write_feedback(ipc / "resp" / f"{req_id}.json", worker._mock_feedback(TASK), RUNTIME)
            else:
                suffix = ".tmp" if state == "uploading" else ".processing"
                worker.write_json(ipc / "req" / (req_id + suffix), payload)
            raise subprocess.TimeoutExpired(["ssh"], 1)
        return subprocess.run(["sh", "-c", command], check=True, text=True, capture_output=True).stdout

    ssh = Mock(side_effect=timeout_upload)
    monkeypatch.setattr(adapter, "_ssh", ssh)
    result = adapter.evaluate(CLEAN, TASK, "job")
    upload, _ = ssh.call_args_list  # One SSH command for all reconciliation checks.
    name = json.loads(upload.kwargs["input_text"])["req_id"]
    assert result.is_infra_error is (state != "finished")
    if state == "claimed":
        assert adapter._unconfirmed == {"job": name}
        assert (ipc / "req" / f"{name}.processing").is_file()
    else:
        assert not adapter._unconfirmed and not any(path.is_file() for path in ipc.rglob("*"))


def test_ssh_lost_reply_deletion_ack_does_not_repeat_completed_work(monkeypatch):
    adapter = RemoteKernelBenchAdapter("gpu", "/ipc", allow_mock=True, cancel_pending_on_timeout=True)
    answer = worker._mock_feedback(TASK)
    # Upload and poll succeed. The delete reaches the worker, but its acknowledgement
    # and the first cleanup check time out. Retry finds an empty queue.
    ssh = Mock(side_effect=["", json.dumps(asdict(answer)), TimeoutError(), TimeoutError(), "cancelled"])
    monkeypatch.setattr(adapter, "_ssh", ssh)
    assert adapter.evaluate(CLEAN, TASK, "job").is_infra_error
    assert adapter.evaluate(CLEAN, TASK, "job_retry1") == answer
    assert sum("input_text" in call.kwargs for call in ssh.call_args_list) == 1
    assert not adapter._unconfirmed and not adapter._unacknowledged_replies


@pytest.mark.parametrize("mock_worker", [False, True])
def test_ssh_atomic_stdin_upload_with_spaces_poll_and_cleanup(monkeypatch, mock_worker):
    commands = []
    payload = {}
    answer = EvalFeedback(False, "shape_or_dtype_mismatch", prescreen_hit_rules=("a",))
    if mock_worker:
        answer = EvalFeedback(True, "pass_mock", edge_shape_ok=True)
    response = json.dumps({**RUNTIME, **asdict(answer), "edge_qualified": True, "extra": "ignored",
                           "verifier_sha256": compute_verifier_revision()})

    def run(cmd, **kwargs):
        assert cmd[:-1] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "--", "gpu"]
        assert kwargs["check"] and 0 < kwargs["timeout"] <= 3
        assert kwargs["encoding"] == "utf-8"
        stdout = ""
        args = shlex.split(cmd[-1])
        if args[:2] == ["cat", "--"]:
            assert args == ["cat", "--", "/work dir/READY.json"]
            commands.append("ready")
            stdout = json.dumps({"status": "ready", **RUNTIME,
                                 "verifier_sha256": compute_verifier_revision()})
        elif args[:2] == ["cat", ">"]:
            commands.append("upload")
            payload.update(json.loads(kwargs["input"]))
            assert payload["candidate_code"] == CLEAN and payload["task_code"] == TASK.code
            assert payload["expected_verifier_sha256"] == compute_verifier_revision()
            base = f"/work dir/req/{payload['req_id']}"
            assert cmd[-1] == f"cat > '{base}.tmp' && mv -- '{base}.tmp' '{base}.json'"
        else:
            commands.append(args[0])
            req_id = payload["req_id"]
            if args[0] == "if":
                assert args[3] == args[-2] == f"/work dir/resp/{req_id}.json;"
                if commands.count("if") == 2:
                    stdout = response
            else:
                assert args == ["rm", "--", f"/work dir/resp/{req_id}.json"]
        return subprocess.CompletedProcess(cmd, 0, stdout)

    monkeypatch.setattr(subprocess, "run", run)
    adapter = RemoteKernelBenchAdapter("gpu", "/work dir", timeout_s=3, poll_s=0.005,
                                       expected_device="test-device")
    result = adapter.evaluate(CLEAN, TASK, "task")
    if mock_worker:
        assert result.is_infra_error and not result.passed
    else:
        assert result == answer
    assert commands == ["ready", "upload", "if", "if", "rm"]


def test_ssh_worker_device_mismatch_prevents_upload(monkeypatch):
    run = Mock(return_value=subprocess.CompletedProcess([], 0, '{"device_name":"other-device"}'))
    monkeypatch.setattr(subprocess, "run", run)
    adapter = RemoteKernelBenchAdapter("gpu", "/work dir", expected_device="test-device")
    assert adapter.timeout_s == 300
    result = adapter.evaluate(CLEAN, TASK, "job")
    assert not result.passed and result.failure_class == "evaluator_error" and result.is_infra_error
    run.assert_called_once()
    assert run.call_args.args[0][-1] == "cat -- '/work dir/READY.json'"


@pytest.mark.parametrize("exc", [subprocess.CalledProcessError(255, ["ssh"]), subprocess.TimeoutExpired([], 1)])
def test_ssh_failure_is_infrastructure_feedback(monkeypatch, exc):
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=exc))
    result = RemoteKernelBenchAdapter("gpu", "/ipc").evaluate(CLEAN, TASK, "task")
    assert not result.passed and result.failure_class == "evaluator_error" and result.is_infra_error
    assert result.normalized_signature == "remote_ipc" and result.wall_eval_s >= 0


@pytest.mark.parametrize("options", [
    [], ["--remote-eval-ipc", "/ipc", "--run-baselines-only"],
    ["--remote-eval-ipc", "/ipc", "--codex-accounts", "unlisted-account"],
    ["--remote-eval-ipc", "/ipc", "--codex-accounts", "unknown"],
])
def test_runner_rejects_invalid_codex_options(options, tmp_path):
    with pytest.raises(SystemExit) as error:
        runner.main(["--backend", "codex_low", "--kernelbench-dir", str(KB),
                     "--out-dir", str(tmp_path), *options])
    assert error.value.code == 2 and not list(tmp_path.iterdir())


def test_codex_runner_ipc_report_and_resume(monkeypatch, local_worker, tmp_path, capsys):
    ipc, _ = local_worker
    task, = load_stream(KB, 1)
    baseline = tmp_path / "strict.json"
    baseline.write_text(json.dumps({task.task_id: {
        "task": Path(task.metadata["path"]).name, "task_sha256": hashlib.sha256(task.code.encode()).hexdigest(),
        "device_name": "test-device", "init_seed": kernelbench_eval.INIT_SEED,
        "status": "ok", "strict_fp32": True, "peak_vram_mb": 160,
        "norm_affine_nondegenerate": True,
        "eager": {"median_ms": 3}, "torch_compile": {"timing": {"median_ms": 2}},
        "combined_roofline_ms": 0.5, "roofline_regime": "compute_bound",
    }}))
    out = tmp_path / "out"
    args = [
        "--backend", "codex_low", "--kernelbench-dir", str(KB), "--out-dir", str(out),
        "--remote-eval-ipc", str(ipc), "--remote-host", "local", "--baselines-json", str(baseline),
        "--arms", "arm0_best_of_n", "--max-tasks", "1", "--turns", "2",
    ]
    calls = []

    def generate(self, prompt, seed):
        assert self.accounts == ALLOWED_ACCOUNTS
        assert prompt.startswith(INSTRUCTION) and len(prompt) <= 4200
        calls.append(seed)
        if len(calls) == 2:
            raise RuntimeError("All allowed Codex accounts failed for this turn")
        self.last_call_meta = dict(account=self.accounts[self.start_offset % len(self.accounts)],
                                   attempts=1, input_tokens=30, cached_input_tokens=20,
                                   output_tokens=19, final_output_tokens=19)
        return BLOCK, 19, False, 0.2

    evaluate = Mock(return_value=replace(LIVE_PASS))
    monkeypatch.setattr(runner, "_model_path", lambda: pytest.fail("Unexpected model lookup"))
    adapter = Mock(wraps=RemoteKernelBenchAdapter)
    monkeypatch.setattr(runner, "RemoteKernelBenchAdapter", adapter)
    monkeypatch.setattr(CodexLowGenerator, "__call__", generate)
    monkeypatch.setattr(kernelbench_eval, "evaluate_candidate", evaluate)
    assert runner.main(args) == 1
    adapter.assert_called_once_with("local", str(ipc), allow_mock=False, expected_device="test-device",
                                    expected_verifier_sha256=compute_verifier_revision())
    assert "All allowed Codex accounts failed" in (out / "error_detail.log").read_text()
    stdout, stderr = capsys.readouterr()
    assert "Traceback" not in stdout + stderr and "RuntimeError" not in stdout + stderr
    assert runner.main(args + ["--resume"]) == 0
    config = json.loads((out / "run.json").read_text())
    assert config["verifier_sha256"] == compute_verifier_revision()
    assert config["model_path"] == "codex:gpt-6.3-astra@low" and config["backend"] == "codex_low"
    assert config["codex_accounts"] == list(ALLOWED_ACCOUNTS)
    assert config["remote_host"] == "local" and config["remote_eval_ipc"] == str(ipc)
    for relative in ("adapters/remote_kernelbench_adapter.py", "backends/codex_low.py",
                     "adapters/kernelbench_eval.py", "workers/gpu_eval_ipc_worker.py", "workers/__init__.py"):
        path = ROOT / "hegel_bidir_llm" / relative
        assert config["verifier_sources"][path.name] == hashlib.sha256(path.read_bytes()).hexdigest()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["total_trials"] == summary["edge_qualified"] == 2
    assert summary["combined_peak_vram_mb"] == 123.0 and summary["infra_errors"] == 0
    report = (out / "report.md").read_text()
    assert "Generated with codex gpt-6.3-astra (reasoning_effort=low)." in report
    assert "Qwen" not in report
    trials = (out / "trials.jsonl").read_bytes()
    assert all(json.loads(row)["qwen_allocated_mb"] == 0.0 for row in trials.splitlines())
    assert runner.main(args + ["--resume"]) == 0
    assert runner.main(args + ["--resume", "--codex-accounts", "zl701465"]) == 1
    assert (out / "trials.jsonl").read_bytes() == trials
    assert calls == [100001, 100002, 100002] and evaluate.call_count == 2
