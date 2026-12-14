"""Offline concurrency, failure handling, and paired benchmark regressions."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import StringIO
import json
from pathlib import Path
from queue import Queue
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rht_2d import CodexAccountPool, llm, runner, sandbox
from rht_2d.arenas import HyperProtoArena
from rht_2d.engine import MODES, RHT2DEngine
from rht_2d.llm import DEFAULT_POOL_ACCOUNTS, CodexCLIProposer, ScriptedProposer, classify_cli_failure
from rht_2d.runner import run_episode_stream, run_multi_seed_suite, run_synergy_suite


ALIASES = ("first", "second", "third")
SUCCESS = subprocess.CompletedProcess([], 0, stdout='{"hypotheses": []}')


def test_pool_validates_auth_json_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_ACCOUNTS_ROOT", str(tmp_path))
    for alias in ALIASES:
        (tmp_path / alias).mkdir()
    (tmp_path / "first/auth.json").touch()
    with pytest.raises(ValueError, match="auth.json.*second.*third"):
        CodexAccountPool(ALIASES)
    for alias in ALIASES[1:]:
        (tmp_path / alias / "auth.json").touch()
    pool = CodexAccountPool(ALIASES)
    assert pool.accounts_root == tmp_path
    assert pool.max_concurrency == 24
    with pytest.raises(ValueError):
        pool.resolve_env("unknown")
    with pytest.raises(RuntimeError, match="All pooled Codex accounts excluded/exhausted"):
        pool.acquire(excluded=set(ALIASES))


def test_pool_validates_configuration_and_classifies_failures():
    for accounts in ((), ("",), (" ",), ("a", "a"), (None,), ("../outside",), "alias"):
        with pytest.raises(ValueError):
            CodexAccountPool(accounts, verify_auth=False)
    for options in ({"per_account_concurrency": 0}, {"per_account_concurrency": 1.5},
                    {"cooldown_sec": -1}, {"quota_cooldown_sec": float("nan")}, {"cooldown_sec": float("inf")}):
        with pytest.raises(ValueError):
            CodexAccountPool(verify_auth=False, **options)
    for marker in ("usage limit", "quota", "insufficient_quota", "credit balance", "out of credits", "weekly limit"):
        assert classify_cli_failure(marker.upper()) == (True, True)
    for marker in ("rate limit", "429", "too many requests", "overloaded", "capacity", "temporarily unavailable",
                   "503", "unauthorized", "401", "403", "token expired", "authentication"):
        assert classify_cli_failure(marker.upper()) == (True, False)
    assert classify_cli_failure("invalid argument") == (False, False)


def test_pool_balances_and_caps_per_account_concurrency():
    pool = CodexAccountPool(ALIASES, per_account_concurrency=2, verify_auth=False)
    assert pool.max_concurrency == 6
    start = threading.Barrier(18, timeout=5)
    wave = threading.Barrier(6, timeout=5)
    lock = threading.Lock()
    active = dict.fromkeys(ALIASES, 0)
    peak = 0

    def request(_):
        nonlocal peak
        start.wait()
        alias = pool.acquire()
        try:
            with lock:
                active[alias] += 1
                peak = max(peak, sum(active.values()))
                assert active[alias] <= 2
            wave.wait()
            time.sleep(0.025)
        finally:
            with lock:
                active[alias] -= 1
            pool.release(alias)

    with ThreadPoolExecutor(max_workers=18) as workers:
        list(workers.map(request, range(18)))
    assert 4 <= peak <= 6
    stats = pool.snapshot_stats()
    for account in stats.values():
        assert account["calls"] == account["ok"] == 6
        assert account["max_in_flight"] == 2
        assert account["in_flight"] == 0
    stats["first"]["calls"] = -1
    assert pool.snapshot_stats()["first"]["calls"] == 6


def test_pool_prefers_idle_accounts_and_waits_for_earliest_cooldown(monkeypatch):
    now = 100.0
    monkeypatch.setattr(llm, "time", SimpleNamespace(monotonic=lambda: now))
    pool = CodexAccountPool(ALIASES, verify_auth=False, cooldown_sec=10, quota_cooldown_sec=30)
    assert [pool.acquire() for _ in range(3)] == list(ALIASES)
    pool.release("third")
    # The cursor points to first, but third is idle.
    assert pool.acquire() == "third"
    pool.release("first", ok=False, quota_exhausted=True)
    pool.release("second", ok=False, rate_limited=True)
    pool.release("third")

    def advance(timeout):
        nonlocal now
        assert timeout == 10
        now += timeout

    monkeypatch.setattr(pool._cond, "wait", advance)
    assert pool.acquire(excluded={"third"}) == "second"
    pool.release("second")
    assert now == 110.0


@pytest.mark.parametrize("message,quota", [("HTTP 429", False), ("HTTP 429 Usage Limit", True)])
def test_pool_failover_and_cooldown_on_rate_limit_and_quota(monkeypatch, message, quota):
    now = 100.0
    monkeypatch.setattr(llm, "time", SimpleNamespace(monotonic=lambda: now))
    pool = CodexAccountPool(ALIASES, verify_auth=False, cooldown_sec=10, quota_cooldown_sec=30)
    proposer = CodexCLIProposer(account_pool=pool)
    # The classifier must see the beginning of stderr even when the ledger truncates it.
    failure = subprocess.CompletedProcess([], 1, stdout="{}", stderr=message + "x" * 600)
    with patch("rht_2d.llm.subprocess.run", side_effect=[failure, SUCCESS]) as run:
        assert proposer.propose_hypotheses_and_inquiries({}) == {"hypotheses": []}
    assert all("--output-schema" in call.args[0] for call in run.call_args_list)
    assert [r.account for r in proposer.call_ledger] == ["first", "second"]
    assert not proposer.call_ledger[0].ok and proposer.call_ledger[1].ok
    assert pool.snapshot_stats()["first"] == dict(
        calls=1, errors=1, ok=0, rate_limits=1, failovers=1, max_in_flight=1, in_flight=0,
    )
    with patch("rht_2d.llm.subprocess.run", return_value=SUCCESS):
        assert [proposer._invoke("test").account for _ in range(4)] == ["third", "second"] * 2
        now += 10
        accounts = {proposer._invoke("test").account for _ in range(3)}
        assert ("first" in accounts) is not quota
        now += 20
        assert {proposer._invoke("test").account for _ in range(3)} == set(ALIASES)

    for error in (subprocess.TimeoutExpired("codex", 1), OSError("no executable")):
        with patch("rht_2d.llm.subprocess.run", side_effect=error) as run, pytest.raises(RuntimeError):
            proposer._invoke("test")
        assert run.call_count == 1 and not proposer.call_ledger[-1].ok
        assert all(not s["in_flight"] for s in pool.snapshot_stats().values())
    with patch("rht_2d.llm.subprocess.run", side_effect=LookupError), pytest.raises(LookupError):
        proposer._invoke("test")
    assert all(not s["in_flight"] for s in pool.snapshot_stats().values())


def test_failover_stops_at_last_alias_and_skips_permanent_errors():
    pool = CodexAccountPool(ALIASES, verify_auth=False, cooldown_sec=0)
    proposer = CodexCLIProposer(account_pool=pool)
    failed = subprocess.CompletedProcess([], 1, stderr="503 overloaded")
    with patch("rht_2d.llm.subprocess.run", return_value=failed), pytest.raises(RuntimeError, match="503"):
        proposer._invoke("test")
    assert tuple(r.account for r in proposer.call_ledger) == ALIASES
    stats = pool.snapshot_stats()
    assert [s["failovers"] for s in stats.values()] == [1, 1, 0]
    assert all(s["rate_limits"] == s["errors"] == 1 and s["in_flight"] == 0 for s in stats.values())
    failed = subprocess.CompletedProcess([], 1, stderr="bad argument")
    with patch("rht_2d.llm.subprocess.run", return_value=failed) as run, pytest.raises(RuntimeError, match="bad"):
        proposer._invoke("test")
    assert run.call_count == 1


def test_proposer_pooled_env_and_ephemeral_flag_vs_legacy(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "conflict")
    monkeypatch.setenv("CODEX_HOME", "old")
    pool = CodexAccountPool(["alias"], accounts_root=tmp_path, verify_auth=False)
    base = {"KEEP": "value", "CODEX_ROUTER_ACCOUNT": "other"}
    expected = {"CODEX_ROUTER_DISABLED": "1", "CODEX_HOME": str(tmp_path / "alias")}
    assert pool.resolve_env("alias", base) == {**expected, "KEEP": "value"}
    assert base["CODEX_ROUTER_ACCOUNT"] == "other"
    assert pool.resolve_env("alias", {}) == expected
    legacy = [
        "/home/erzhu419/.local/bin/codex", "exec", "--sandbox", "read-only", "-m", "gpt-6.3-astra",
        "-c", 'model_reasoning_effort="medium"', "-",
    ]
    ephemeral = legacy[:2] + ["--ephemeral"] + legacy[2:]
    with patch("rht_2d.llm.subprocess.run", return_value=SUCCESS) as run:
        assert CodexCLIProposer(account_pool=pool)._invoke("test").account == "alias"
        assert run.call_args.args[0] == ephemeral
        env = run.call_args.kwargs["env"]
        assert expected.items() <= env.items() and "CODEX_ROUTER_ACCOUNT" not in env
        assert CodexCLIProposer()._invoke("test").account == ""
        assert run.call_args.args[0] == legacy and "env" not in run.call_args.kwargs
        CodexCLIProposer(ephemeral=True)._invoke("test")
        assert run.call_args.args[0] == ephemeral and "env" not in run.call_args.kwargs
        CodexCLIProposer(account_pool=pool, ephemeral=False)._invoke("test")
        assert run.call_args.args[0] == legacy and run.call_args.kwargs["env"] == env


def test_live_prompt_has_no_domain_formula_spoilers():
    proposer = CodexCLIProposer(structured_output=True)
    observation = "Active probing was spent even though partial_incidence_events covered all num_tasks"
    hint = "refine predicate_code and solver_code to infer uniform relaxation shift"
    with patch("rht_2d.llm.subprocess.run", return_value=SUCCESS) as run:
        proposer.propose_hypotheses_and_inquiries({})
        proposer.invent_probe_and_predicate({})
        proposer.propose_horizontal_revision({})
        proposer.abstract_diagonal_template({})
        proposer.propose_horizontal_revision({"refinement_reason": f"{observation}; {hint}"})

    prompts = [call.kwargs["input"] for call in run.call_args_list]
    assert len(prompts) == 5
    assert observation in prompts[-1]
    for prompt in [llm._PROGRAM_REQUEST, *prompts]:
        for spoiler in (
            "total_deg - total_def", "(signal - rank) %", "(signal - calibration", "(signal - offset) %",
            'len(e["actions"]) - relaxation', 'len(set(batch) & set(e["actions"]))',
            "uniform relaxation", "uniform threshold relaxation",
        ):
            assert spoiler not in prompt
        for contract in (
            "replica.reset()", "ProbeResult", "prior_observations", "passive_decision", "action_budget >= 2",
        ):
            assert contract in prompt


@pytest.mark.parametrize("method,extra_types", [
    ("propose_hypotheses_and_inquiries", {"hypotheses": "array", "inquiries": "array"}),
    ("invent_probe_and_predicate", {"explanation": "string"}),
    ("propose_horizontal_revision", {"revision": "string", "limiting_guard": "array"}),
    ("abstract_diagonal_template", {"template": "object"}),
])
def test_proposer_passes_output_schema_when_structured_and_cleans_up_temp_file(method, extra_types):
    pool = CodexAccountPool(ALIASES, verify_auth=False)
    proposer = CodexCLIProposer(account_pool=pool)
    schemas = []

    def run(command, **kwargs):
        assert command[-1] == "-" and kwargs["input"]
        assert command.count("--output-schema") == 1
        path = Path(command[command.index("--output-schema") + 1])
        assert path.suffix == ".json" and path.is_file()
        schemas.append((path, json.loads(path.read_text())))
        return SUCCESS

    def strict_fields(schema):
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])
        return schema["properties"]

    with patch("rht_2d.llm.subprocess.run", side_effect=run):
        getattr(proposer, method)({})
    (path, schema), = schemas
    assert not path.exists()
    fields = strict_fields(schema)
    programs = {"predicate_code", "probe_code", "bridge_code"}
    if method != "abstract_diagonal_template":
        programs.add("solver_code")
    expected_types = {**dict.fromkeys(programs, "string"), **extra_types}
    assert {name: field["type"] for name, field in fields.items()} == expected_types
    if "hypotheses" in fields:
        assert fields["hypotheses"]["items"]["type"] == fields["inquiries"]["items"]["type"] == "string"
    if "limiting_guard" in fields:
        guard = strict_fields(fields["limiting_guard"]["items"])
        assert set(guard) == {"field_name", "op", "value"}
        assert guard["field_name"]["type"] == guard["op"]["type"] == "string"
        assert {option["type"] for option in guard["value"]["anyOf"]} == {"string", "number", "boolean"}
    if "template" in fields:
        template = strict_fields(fields["template"])
        assert template["strategy"]["type"] == "string"
        assert template["surface_independent"]["type"] == "boolean"


@pytest.mark.parametrize("pooled,structured,expected", [
    (False, None, False), (False, True, True), (True, False, False),
])
def test_proposer_legacy_default_and_structured_output_overrides(pooled, structured, expected):
    pool = CodexAccountPool(ALIASES, verify_auth=False) if pooled else None
    proposer = CodexCLIProposer(account_pool=pool, structured_output=structured)
    with patch("rht_2d.llm.subprocess.run", return_value=SUCCESS) as run:
        assert proposer.propose_hypotheses_and_inquiries({}) == {"hypotheses": []}
    command = run.call_args.args[0]
    assert ("--output-schema" in command) == expected
    assert command[-1] == "-"


@pytest.mark.parametrize("message,repeat_error", [
    ("Invalid schema for response_format 'proposal'", False),
    ("error: unexpected argument '--output-schema' found", False),
    ("The schema is not supported", False),
    ("Schema validation failed", True),
])
def test_proposer_retries_schema_rejection_once_without_output_schema(message, repeat_error):
    pool = CodexAccountPool(ALIASES, verify_auth=False)
    proposer = CodexCLIProposer(account_pool=pool)
    rejected = subprocess.CompletedProcess([], 1, stderr=message)
    with patch("rht_2d.llm.subprocess.run", side_effect=[rejected, rejected if repeat_error else SUCCESS]) as run:
        if repeat_error:
            with pytest.raises(RuntimeError, match=message):
                proposer.propose_hypotheses_and_inquiries({})
        else:
            assert proposer.propose_hypotheses_and_inquiries({}) == {"hypotheses": []}
    first, retry = run.call_args_list
    command = first.args[0]
    index = command.index("--output-schema")
    assert not Path(command[index + 1]).exists()
    assert retry.args[0] == command[:index] + command[index + 2:]
    assert retry.kwargs["input"] == first.kwargs["input"]
    assert [record.ok for record in proposer.call_ledger] == [False, not repeat_error]
    stats = pool.snapshot_stats()
    assert sum(record["calls"] for record in stats.values()) == 2
    assert all(record["rate_limits"] == record["in_flight"] == 0 for record in stats.values())


@pytest.mark.parametrize("stderr,budget", [
    ("codex exec --output-schema proposal.json\nerror: unknown model", 2),
    ("Invalid schema for response_format", 1),
])
def test_proposer_skips_schema_fallback_on_unrelated_errors_or_last_call(stderr, budget):
    proposer = CodexCLIProposer(account_pool=CodexAccountPool(ALIASES, verify_auth=False))
    failed = subprocess.CompletedProcess([], 1, stdout="Invalid schema for response_format", stderr=stderr)
    with patch("rht_2d.llm.subprocess.run", return_value=failed) as run:
        with pytest.raises(RuntimeError, match=stderr.splitlines()[-1]):
            proposer.propose_hypotheses_and_inquiries({"remaining_llm_calls": budget})
    run.assert_called_once()
    command = run.call_args.args[0]
    assert not Path(command[command.index("--output-schema") + 1]).exists()


@pytest.fixture
def scripted_worker(monkeypatch):
    """Run only the trusted ScriptedProposer's pure programs without starting child interpreters."""
    def run(command, *, input, **kwargs):
        assert command[0] == sys.executable
        code, name, args = json.loads(input)
        output = sandbox._invoke(code, name, args)
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(["none", output, ""]))

    monkeypatch.setattr(subprocess, "run", run)
    return run


@pytest.mark.parametrize("mode", ["flat_base", "vertical_only"])
def test_parallel_stateless_stream_matches_sequential_exactly(mode, tmp_path, scripted_worker):
    build = partial(HyperProtoArena.build_standard_stream, 42)
    keys = ("episode_id", "actions", "utility", "G_tau", "probe_cost", "llm_calls", "optimal", "abstained")

    def decisions(rows):
        return [tuple(row[key] for key in keys) for row in rows]

    def run(workers):
        directory = tmp_path / str(workers)
        progress = StringIO()
        report = run_episode_stream(
            build(), mode, ScriptedProposer(), output_dir=directory,
            proposer_factory=ScriptedProposer, arena_factory=build, max_episode_workers=workers,
            progress_stream=progress,
        )
        lines = (directory / "trace.jsonl").read_text().splitlines()
        assert len(progress.getvalue().splitlines()) == len(lines) == 20
        assert [row["episode_id"] for row in report["episodes"]] == build().episode_ids()
        assert decisions(map(json.loads, lines)) == decisions(report["episodes"])
        return report

    sequential = run(1)
    parallel = run(6)
    assert sequential["summary"] == parallel["summary"]
    assert sequential["phases"] == parallel["phases"]
    assert decisions(sequential["episodes"]) == decisions(parallel["episodes"])
    assert (tmp_path / "1/summary.json").read_bytes() == (tmp_path / "6/summary.json").read_bytes()


def test_trace_flushes_contiguous_prefix_before_the_last_episode(tmp_path, monkeypatch):
    gates = {eid: threading.Event() for eid in ("a", "b", "c", "d")}
    completed = Queue()

    class Progress(StringIO):
        def flush(self):
            completed.put(self.getvalue().splitlines()[-1])

    def controlled(self, episode_id):
        assert gates[episode_id].wait(5)
        return dict(episode_id=episode_id, utility=1, G_tau=1, D_tau=1, probe_cost=0, llm_cost=0,
                    optimal=True, abstained=False, llm_calls=0)

    def trace_ids():
        return [json.loads(line)["episode_id"] for line in (tmp_path / "trace.jsonl").read_text().splitlines()]

    monkeypatch.setattr(RHT2DEngine, "run_episode", controlled)
    arena = SimpleNamespace(episode_ids=lambda: list(gates))
    with ThreadPoolExecutor(max_workers=1) as driver:
        future = driver.submit(
            run_episode_stream, arena, "flat_base", output_dir=tmp_path, max_episode_workers=4,
            arena_factory=lambda: arena, proposer_factory=ScriptedProposer, progress_stream=Progress(),
        )
        try:
            gates["b"].set()
            assert " b " in completed.get(timeout=5)
            assert trace_ids() == []
            gates["a"].set()
            assert " a " in completed.get(timeout=5)
            gates["d"].set()
            assert " d " in completed.get(timeout=5)
            assert trace_ids() == ["a", "b"]
        finally:
            for gate in gates.values():
                gate.set()
        future.result(timeout=5)
    assert trace_ids() == list(gates)


def test_parallel_synergy_suite_and_multi_seed_summary(tmp_path, scripted_worker):
    sequential = run_multi_seed_suite(MODES, [42], ScriptedProposer, tmp_path / "sequential")
    assert not (tmp_path / "sequential/seed_42").exists()
    progress = StringIO()
    parallel = run_synergy_suite(
        42, ScriptedProposer, tmp_path / "parallel", max_arm_workers=5, max_episode_workers=4,
        progress_stream=progress,
    )
    assert tuple(parallel["arms"]) == MODES
    assert len(progress.getvalue().splitlines()) == 20 * len(MODES)
    assert sequential["synergy"] == parallel["synergy"]
    # The retained S2 solver saves one 0.20 revision on the first negative bridge.
    assert parallel["synergy"]["I_VH"] == pytest.approx(23.50)
    assert parallel["synergy"]["delta_D"] == pytest.approx(1.55)
    saved = (tmp_path / "sequential/summary.json").read_bytes()
    assert saved == (tmp_path / "parallel/summary.json").read_bytes()

    pool = CodexAccountPool(verify_auth=False)
    multi = run_multi_seed_suite(MODES, [42, 43], ScriptedProposer, tmp_path, max_workers=8, account_pool=pool)
    assert list(multi["per_seed"]) == [42, 43]
    assert saved == (tmp_path / "seed_42/summary.json").read_bytes()
    for seed, report in multi["per_seed"].items():
        persisted = json.loads((tmp_path / f"seed_{seed}/summary.json").read_text())
        assert persisted["synergy"] == report["synergy"]
        assert tuple(persisted["arms"]) == MODES
        assert all("episodes" not in run for run in persisted["arms"].values())

    summary = json.loads((tmp_path / "multi_seed_summary.json").read_text())
    assert summary == {"seeds": [42, 43], "aggregate": multi["aggregate"], "pool_stats": pool.snapshot_stats()}
    aggregate = summary["aggregate"]
    assert tuple(aggregate["arms"]) == MODES
    assert set(aggregate["synergy"]) == {"I_VH", "phi_V", "phi_H", "delta_D", "delta_kappa"}
    assert aggregate["synergy"]["I_VH"] == pytest.approx({"mean": 20.75, "std": 2.75})
    for mode, metrics in aggregate["arms"].items():
        assert set(metrics) == {"utility", "optimal_rate", "probe_cost", "llm_calls", "G_tau", "S5_cost"}
        runs = [report["arms"][mode] for report in multi["per_seed"].values()]
        for key, stats in metrics.items():
            a, b = [r["phases"]["S5"]["cost"] if key == "S5_cost" else r["summary"][key] for r in runs]
            assert stats == pytest.approx({"mean": (a + b) / 2, "std": abs(a - b) / 2})


@pytest.mark.parametrize("limit", [24, 3])
def test_live_cli_shared_worker_cap_and_account_stats(limit, tmp_path, scripted_worker, monkeypatch, capsys):
    for alias in DEFAULT_POOL_ACCOUNTS:
        (tmp_path / alias).mkdir()
        (tmp_path / alias / "auth.json").touch()
    argv = ["runner", "--mode", "live", "--seed", "1", "--seeds", "42,43", "--arms", "flat_base",
            "--quiet", "--accounts-root", str(tmp_path), "--output-dir", str(tmp_path)]
    if limit != 24:
        argv.extend(["--max-workers", str(limit)])
    monkeypatch.setattr(sys, "argv", argv)
    first_wave = threading.Barrier(limit, timeout=10)
    lock = threading.Lock()
    calls = active = peak = 0
    program = json.dumps(ScriptedProposer().propose_hypotheses_and_inquiries({}))

    def run(command, **kwargs):
        nonlocal calls, active, peak
        if command[0] == sys.executable:
            return scripted_worker(command, **kwargs)
        assert "--ephemeral" in command
        assert Path(kwargs["env"]["CODEX_HOME"]).name in DEFAULT_POOL_ACCOUNTS
        with lock:
            calls += 1
            active += 1
            peak = max(peak, active)
            wait = calls <= limit
        try:
            if wait:
                first_wave.wait()
            return subprocess.CompletedProcess(command, 0, stdout=program)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(subprocess, "run", run)
    runner.main()
    output = capsys.readouterr()
    assert output.err == ""
    assert "seed=42" in output.out and "seed=43" in output.out and "Multi-seed aggregate" in output.out
    assert calls == 40 and peak == limit
    summary = json.loads((tmp_path / "multi_seed_summary.json").read_text())
    assert summary["aggregate"]["synergy"] == {}
    stats = summary["pool_stats"]
    assert tuple(stats) == DEFAULT_POOL_ACCOUNTS
    assert sum(s["ok"] for s in stats.values()) == 40
    for alias, account in stats.items():
        assert alias in output.out and f"calls={account['calls']}" in output.out
        assert account["in_flight"] == account["errors"] == 0
        assert account["max_in_flight"] == limit // 3


@pytest.mark.parametrize("accounts", ["none", "", "custom"])
def test_live_cli_single_seed_layout_and_router_opt_out(accounts, tmp_path, scripted_worker, monkeypatch, capsys):
    if accounts == "custom":
        (tmp_path / accounts).mkdir()
        (tmp_path / accounts / "auth.json").touch()
    monkeypatch.setattr(sys, "argv", [
        "runner", "--mode", "live", "--accounts", accounts, "--accounts-root", str(tmp_path),
        "--output-dir", str(tmp_path), "--arms", "flat_base", "--no-parallel-episodes",
    ])
    program = json.dumps(ScriptedProposer().propose_hypotheses_and_inquiries({}))

    def run(command, **kwargs):
        if command[0] == sys.executable:
            return scripted_worker(command, **kwargs)
        assert ("env" in kwargs) == ("--ephemeral" in command) == (accounts == "custom")
        return subprocess.CompletedProcess(command, 0, stdout=program)

    monkeypatch.setattr(subprocess, "run", run)
    runner.main()
    output = capsys.readouterr()
    assert len(output.err.splitlines()) == 20
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert (tmp_path / "flat_base/trace.jsonl").is_file()
    assert not (tmp_path / "seed_42").exists()
    if accounts == "custom":
        assert summary["pool_stats"]["custom"]["max_in_flight"] == 1
        assert summary["pool_stats"]["custom"]["calls"] == 20
    else:
        assert "pool_stats" not in summary
