"""Candidate initialization, calls, termination and cleanup cross a real process boundary."""

import os
from pathlib import Path
import resource
import time

import pytest

from cepr_drift.accounting import EpisodeAccountant
from cepr_drift.sandbox import (
    SandboxBundle, SandboxError, SandboxOutputError, SandboxSecurityError, SandboxTimeoutError,
    ScorerUnavailable, clear_compilation_cache, validate_ast_safety,
)


@pytest.mark.parametrize("body", [
    "match row:\n        case Point(_label=x): return x",
    "match row:\n        case {'public': x, **_rest}: return x",
    "match row:\n        case [x as _alias]: return x",
    "match row:\n        case [*_items]: return 0",
    "match row:\n        case {'_field': x}: return x",
    "return f'{row:{width.size}}'",
    "return [item._label for item in row]",
    "return (lambda _item: 1)(row)",
    "import math as _alias",
    "return row['public']()",
])
def test_candidate_grammar_rejects_unsafe_syntax_before_execution(body):
    with pytest.raises(SandboxSecurityError):
        validate_ast_safety(f"def examine(row):\n    {body}")


@pytest.mark.parametrize("name", [
    "getattr", "setattr", "delattr", "vars", "globals", "locals", "__import__", "type", "object", "super",
])
def test_reflective_names_cannot_be_bound_or_referenced(name):
    with pytest.raises(SandboxSecurityError):
        validate_ast_safety(f"def examine(): return {name}")


def test_worker_allows_public_data_and_checks_computed_keys():
    candidate = SandboxBundle({"data": """
def label(rows, field):
    match rows:
        case [first, *rest]:
            return f"{first[field]:.2f}"
        case _:
            return ""
"""})
    assert candidate.call("data", "label", [{"price": 1.5}], "price") == "1.50"
    with pytest.raises(SandboxSecurityError, match="Subscript outside data ABI"):
        candidate.call("data", "label", [{"_unused": 1.5}], "_unused")


def test_worker_process_limits_environment_and_temporary_directory(monkeypatch):
    from cepr_drift.sandbox import _Worker

    monkeypatch.setenv("CEPR_PARENT_TEST_MARKER", "parent-only")
    worker = _Worker()
    try:
        process = Path("/proc") / str(worker.process.pid)
        cwd = (process / "cwd").resolve()
        assert cwd.name.startswith("cepr-drift-worker-")
        assert cwd.stat().st_mode & 0o777 == 0o700 and not list(cwd.iterdir())
        env = (process / "environ").read_bytes().split(b"\0")
        assert b"PATH=" in env and not any(entry.startswith(b"CEPR_PARENT_TEST_MARKER=") for entry in env)
        for kind, cap in ((resource.RLIMIT_NOFILE, 16), (resource.RLIMIT_AS, 192 << 20),
                          (resource.RLIMIT_CPU, 3600)):
            soft, hard = resource.prlimit(worker.process.pid, kind)
            assert 0 < soft <= hard <= cap
    finally:
        worker.close()
    assert not cwd.exists()


def test_request_cpu_includes_large_output_serialization_in_own_episode():
    candidate = SandboxBundle({"data": "rows = [0] * 250000\ndef large(): return rows\ndef small(): return 1"})
    first = EpisodeAccountant("sandbox", "test", "output", 0)
    assert len(candidate.call("data", "large")) == 250000
    assert first.extra_cpu_sec == candidate.last_worker_cpu_sec
    first.finalize()

    second = EpisodeAccountant("sandbox", "test", "output", 1)
    assert candidate.call("data", "small") == 1
    assert second.extra_cpu_sec == candidate.last_worker_cpu_sec
    assert 0 < second.extra_cpu_sec < first.extra_cpu_sec
    second.finalize()


@pytest.mark.parametrize("source", ["def broken(:", "import missing_module", "initial = 1 / 0"])
def test_init_errors_stay_in_worker(source):
    with pytest.raises(SandboxError):
        SandboxBundle({"candidate": source})
    healthy = SandboxBundle({"candidate": "def answer(): return 7"})
    assert healthy._worker.process.pid != os.getpid()
    assert healthy.call("candidate", "answer") == 7


@pytest.mark.parametrize("source, invoke", [
    ("initial = sum(range(50_000_000))", False),
    ("def compute(): return sum(range(50_000_000))", True),
    ("def compute():\n    while True: pass", True),
])
def test_parent_enforces_deadline_and_survives(source, invoke):
    # Start a healthy interpreter before timing the hostile workload.
    warm = SandboxBundle({"ready": "def is_ready(): return True"})
    worker = warm._worker
    acc = EpisodeAccountant("sandbox", "test", "deadline", 0)
    start = time.monotonic()
    with pytest.raises(SandboxTimeoutError):
        candidate = SandboxBundle({"candidate": source}, max_ticks=1_000_000_000, timeout_sec=0.025)
        if invoke:
            candidate.call("candidate", "compute")
    elapsed = time.monotonic() - start
    assert elapsed < 0.5
    assert acc.extra_cpu_sec > 0 and acc.finalize().cpu_sec > 0
    if "sum(" in source:
        assert worker.process.returncode is not None
        assert worker.process.stdin.closed and worker.process.stdout.closed
    # Stream transitions after a killed worker recover normally.
    clear_compilation_cache()
    fresh = SandboxBundle({"fresh": "def f(): return 11"})
    assert fresh.call("fresh", "f") == 11


def test_address_space_limit_fails_cleanly_and_state_isolated():
    bounded = SandboxBundle({"candidate": "def allocate(): return [0] * 100_000_000"})
    with pytest.raises(SandboxTimeoutError, match="memory"):
        bounded.call("candidate", "allocate")
    source = {"counter": "state = []\ndef bump():\n    state.append(1)\n    return len(state)"}
    first, second = SandboxBundle(source), SandboxBundle(source)
    assert first.call("counter", "bump") == 1
    assert first.call("counter", "bump") == 2
    assert second.call("counter", "bump") == 1


def test_serialization_errors_are_structured_and_do_not_poison_next_call():
    candidate = SandboxBundle({"candidate": "def invalid(): return {1, 2}\ndef healthy(): return 17"})
    with pytest.raises(SandboxOutputError, match="malformed_output"):
        candidate.call("candidate", "invalid")
    assert candidate.call("candidate", "healthy") == 17


def test_native_solver_capability_returns_real_result_through_worker():
    original = {"jobs": [{"duration": 3}]}
    calls = []
    def trusted(instance):
        assert instance is original
        calls.append(instance)
        return {"feasible": True, "starts": [2]}

    candidate = SandboxBundle({"builder": "def build(i):\n    solved = solve_jssp_cpsat(i)\n    return solved['starts'][0] + 1"})
    assert candidate.call("builder", "build", original, native_solver=trusted) == 3
    assert calls == [original] and candidate.last_used_native_solver
    assert candidate.last_native_solver_result == {"feasible": True, "starts": [2]}
    with pytest.raises(SandboxError, match="capability unavailable"):
        candidate.call("builder", "build", original)
    assert not candidate.last_used_native_solver and candidate.last_native_solver_result is None


@pytest.mark.parametrize(("snippet", "expected_calls", "error"), [
    ("i['load'] = True\n    return solve_jssp_cpsat(i)", 0, "unmodified instance"),
    ("solve_jssp_cpsat(i)\n    return solve_jssp_cpsat(i)", 1, "already used"),
])
def test_native_solver_rejects_changed_input_and_duplicate_calls(snippet, expected_calls, error):
    original = {"load": 1}
    calls = []
    candidate = SandboxBundle({"builder": f"def build(i):\n    {snippet}\ndef healthy(): return 7"})
    with pytest.raises(SandboxError, match=error):
        candidate.call("builder", "build", original, native_solver=lambda i: calls.append(i))
    assert len(calls) == expected_calls and original == {"load": 1}
    assert candidate.call("builder", "healthy") == 7


def test_solver_exception_reentry_and_deadline_recover_without_stuck_worker():
    original = {"jobs": []}
    builder = {"b": "def build(i): return solve_jssp_cpsat(i)\ndef ready(): return 7"}
    candidate = SandboxBundle(builder, timeout_sec=.05)
    def fail(instance):
        raise ValueError("solver unavailable")
    with pytest.raises(ScorerUnavailable, match="solver unavailable"):
        candidate.call("b", "build", original, native_solver=fail)
    with pytest.raises(ScorerUnavailable, match="Reentrant"):
        candidate.call("b", "build", original, native_solver=lambda _: candidate.call("b", "ready"))
    assert candidate.call("b", "ready") == 7
    with pytest.raises(SandboxTimeoutError):
        candidate.call("b", "build", original, native_solver=lambda _: time.sleep(.07))
    assert SandboxBundle(builder).call("b", "ready") == 7
