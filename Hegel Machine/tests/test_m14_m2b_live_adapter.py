"""Offline qualification of the single-shot M2-B transport and staged analysis."""

import base64
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, time
from types import SimpleNamespace

import pytest

HEGEL = Path(__file__).resolve().parents[1]
ROOT = HEGEL.parent
CLI = HEGEL / "scripts/m14_run_m2b_live_experiment.py"
sys.path.insert(0, str(HEGEL / "src"))

from hegel_machine.cognition import m14_m2b_live_adapter as live, m14_m2b_stats as stats
from hegel_machine.cognition.m14_contracts import JournalConflictError, LiveDispatchDisabledError
from hegel_machine.cognition.m14_journal import digest, dispatch_snapshot
from hegel_machine.cognition.m14_m2b_engine import BLIND, ENUM, FORMAL, M2B_ARMS
from hegel_machine.cognition.m14_m2b_families import M2B_FAMILY_IDS
from hegel_machine.cognition.m14_m2b_repair import M2BGuardChoice, M2BSubmission, RepairProvenance

SMOKE, REMAINING = "smoke_f1_f2", "remaining_f3_f8"
F1, F2 = M2B_FAMILY_IDS[:2]
_BASE_EPOCH, _BASE_MONO = time(), monotonic()
QUOTA_RESET = int(_BASE_EPOCH) + 86400
QUOTA_TERMS = dict(quota_limit_id="codex", quota_window_duration_mins=10080)
PROOF = {"proof_body": "exact True.intro", "proof_is_term": False}
REPAIR = dict(PROOF, guard_id="nonunit", arguments=["m"])
USAGE = dict(input_tokens=5000, cached_input_tokens=500, cache_write_input_tokens=25,
             output_tokens=1500, reasoning_output_tokens=1000)

# The adapter accepts only this reviewed executable in offline mode. All data
# come from stdin and a temporary account directory within a network namespace.
STUB = r'''#!/usr/bin/python3 -I
import json
import os
from pathlib import Path
import sys
import time

account = Path(os.environ["CODEX_HOME"])
mode = json.loads((account / "fixture.json").read_bytes())["mode"]
out = Path(sys.argv[sys.argv.index("-o") + 1])
schema = Path(sys.argv[sys.argv.index("--output-schema") + 1])
assert sys.argv[1] == "exec" and sys.argv[-1] == "-"
assert schema.parent == out.parent and schema.name == "schema.json" and out.name == "output.json"
if mode == "inspect":
    home = Path("/home/erzhu419")
    for directory in (home / "mine_code", Path("/mnt"), home / ".cache", home / ".local/state", home / ".codex"):
        assert not list(directory.iterdir())
    assert account == home / ".codex-accounts/offline"
    assert list(account.parent.iterdir()) == [account]
    assert list(account.iterdir()) == [account / "fixture.json"]
    assert set(out.parent.iterdir()) <= {schema, out} and schema.is_file()
    assert not out.exists() or not out.read_bytes()
    print("isolated")
    sys.exit(0)

prompt = sys.stdin.buffer.read()
assert 0 < len(prompt) <= 4096
view = json.loads(prompt.splitlines()[-1])
repair = "guard_id" in json.loads(schema.read_bytes())["required"]
assert bool(view["actions"]) == repair
serial = os.urandom(16).hex()
(account / ("call-" + serial)).touch(exist_ok=False)
thread = "repeated" if mode == "repeat" else serial

def emit(kind, **fields):
    print(json.dumps(dict(type=kind, **fields)), flush=True)

emit("thread.started", thread_id=thread)
if mode == "crash":
    sys.exit(25)
emit("turn.started")
if mode in ("command_execution", "web_search", "mcp_tool_call"):
    emit("item.started", item={"type": mode})
answer = dict(proof_body="exact True.intro", proof_is_term=False)
if repair:
    answer.update(guard_id="unknown", arguments=["x"])
    choices = {a["guard_id"] for a in view["actions"]}
    if "nonunit" in choices:
        answer.update(guard_id="nonunit", arguments=["m"], proof_is_term=True,
                      proof_body="fun m n dvd neq h1 hp => Nat.not_prime_of_dvd_of_ne dvd h1 neq hp")
    elif "gt_one" in choices:
        answer.update(guard_id="gt_one", arguments=["m"])
elif mode == "campaign" and "Nat.Prime" in view["target"] and not (account / "sampled").exists():
    (account / "sampled").touch()
    mode = "malformed"
text = "{" if mode == "malformed" else json.dumps(answer)
emit("item.completed", item=dict(type="agent_message", text=text))
if mode != "fallback":
    out.write_text(text)
emit("turn.completed", usage=dict(input_tokens=5000, cached_input_tokens=500,
     cache_write_input_tokens=25, output_tokens=1500, reasoning_output_tokens=1000))
if mode == "timeout":
    time.sleep(60)
'''


def _offline_epoch():
    """Keep synthetic quota and dispatch UTC on one clock across host clock steps."""
    return _BASE_EPOCH + (monotonic() - _BASE_MONO)


@pytest.fixture(scope="module", autouse=True)
def offline():
    assert os.environ["M14_ALLOW_LIVE_LLM"] == "0"
    assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1" and sys.dont_write_bytecode
    before = dispatch_snapshot()
    assert before["experimental_dispatches"] == 0
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(live, "time", _offline_epoch)
        patch.setattr(live, "datetime", SimpleNamespace(
            now=lambda tz: datetime.fromtimestamp(_offline_epoch(), tz), fromisoformat=datetime.fromisoformat))
        yield
    assert os.environ["M14_ALLOW_LIVE_LLM"] == "0"
    assert dispatch_snapshot() == before


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


class LocalRun:
    """Each independent simulation uses a distinct temporary account and ledger."""

    def __init__(self, directory):
        assert directory.resolve().is_relative_to("/tmp")
        self.directory = directory
        self.cli = directory / "local-stub"
        self.cli.write_text(STUB)
        self.cli.chmod(0o700)
        self.account = directory / "offline"
        self.account.mkdir()
        self.configure("normal")
        self.head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()

    def configure(self, mode):
        (self.account / "fixture.json").write_text(json.dumps({"mode": mode}))

    def count(self):
        return len(list(self.account.glob("call-*")))

    def write(self, stage=SMOKE, **changes):
        grant = dict(explicit_user_approval=True, local_stub=True, stage=stage, families=live.STAGE_FAMILIES[stage],
                     pinned_account="offline", pinned_cli_bin=str(self.cli),
                     pinned_cli_sha256=file_hash(self.cli), pinned_model="gpt-6.3-astra",
                     pinned_effort="ultra", max_stage_dispatches=live.STAGE_MAX_DISPATCHES[stage],
                     cumulative_primary_cap=40, per_call_timeout_seconds=5.0,
                     live_provider_token_cap=32768, max_usd_cap=1000, max_quota_pct_cap=5.0,
                     authorized_commit_sha=self.head)
        grant.update(changes)
        path = self.directory / (stage + ".json")
        path.write_text(json.dumps(grant))
        return path

    def validate(self, path, expected=None, cli=None):
        return live.validate_authorization_grant(
            path, expected or file_hash(path), repo_root=ROOT, cli_bin_override=cli or self.cli,
            allow_local_test_stub=True)

    def transport(self, mode="normal", **changes):
        self.configure(mode)
        grant = self.validate(self.write(**changes))
        ledger = live.MirroredLiveDispatchLedger(self.directory / "ledger", grant)
        return ledger, live.M2BLiveTransport(grant, ledger)


@pytest.fixture
def sample(tmp_path):
    return LocalRun(tmp_path)


def _prepared_cell(arm):
    family = live.build_m2b_family(F1)
    return dict(
        cuts=[[d.artifact.artifact_id for d in f.clean_declarations] for f in live.engine._forks(family)],
        prompts={"fork_a": {live._mode(arm == "H_10"):
                            live.live_prompt(F1, "fork_a", prove_only=arm == "H_10").decode()}})


def _local_request(op, on_progress=None, **args):
    return live._worker_call(op, args, tick=on_progress)


def _assert_aborted_charges(folder, charged, cost, private_checks=None):
    for copy in ("primary", "mirror"):
        outcome, = (folder / copy).glob("*.outcome")
        record = json.loads(outcome.read_bytes())["record"]["payload"]
        work = record["work"]
        assert (work["llm_calls"], work["tokens"], work["lean_ops"]) == (1, 6500, charged)
        assert record["realized_cost"] == cost
        if private_checks is not None:
            audit = folder / copy / "private-audit" / (digest("final") + ".json")
            assert json.loads(audit.read_bytes())["record"]["evaluator_lean_ops"] == private_checks
    state = live.Journal(folder / "primary", mirror=folder / "mirror", run_id="m2b").recover()
    assert state.states["final"] == live.TxState.ABORTED


@pytest.mark.parametrize("arm,performed,charged,cost", [("H_10", 1, 1, 1.05), (FORMAL, 3, 16, 1.80)])
def test_worker_failure_preserves_lean_charges(sample, monkeypatch, arm, performed, charged, cost):
    _, transport = sample.transport()
    folder = sample.directory / "cell"
    prepared = _prepared_cell(arm)
    check = live.kernel._check
    completed = []

    def interrupt_after_check(*args, **kwargs):
        completed.append(check(*args, **kwargs))
        if len(completed) == performed:
            raise RuntimeError("Interrupted evaluation")
        return completed[-1]

    monkeypatch.setattr(live.kernel, "_check", interrupt_after_check)
    with pytest.raises(live._WorkerCallError, match="Interrupted evaluation") as failure:
        live._cell(F1, arm, prepared, transport, _local_request, folder)
    assert failure.value.checks_performed == len(completed) == performed
    _assert_aborted_charges(folder, charged, cost, performed if arm == FORMAL else None)
    assert transport.receipt["settlement_status"] == "SETTLED_REJECTED" and sample.count() == 1


def test_worker_exit_preserves_prove_only_charge(sample, monkeypatch):
    _, transport = sample.transport()
    folder = sample.directory / "cell"
    popen = subprocess.Popen
    crash_worker = """
import os
from hegel_machine.cognition import m14_m2b_live_adapter as live

verify = live._verify_submission
def exit_after_check(*args, **kwargs):
    result = verify(*args, **kwargs)
    assert result["checks"] == 1
    os._exit(1)

live._verify_submission = exit_after_check
live._worker()
"""

    def start(argv, **kwargs):
        if argv[-1] == "--zero-live-worker":
            argv = [sys.executable, "-B", "-c", crash_worker, "--zero-live-worker"]
        return popen(argv, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", start)
    with pytest.raises(live._WorkerCallError, match="Zero-live worker ended without a result") as failure:
        with live._verifier() as request:
            live._cell(F1, "H_10", _prepared_cell("H_10"), transport, request, folder)
    assert failure.value.checks_performed == 1
    _assert_aborted_charges(folder, 1, 1.05)


def test_private_deadline_preserves_completed_repair_checks(sample, monkeypatch):
    from hegel_machine.cognition.m14_tx_manager import _EvaluatorStage

    _, transport = sample.transport()
    folder = sample.directory / "cell"
    charge = _EvaluatorStage.charge

    def expire_before_fourth_check(stage, work):
        if stage.used.lean_ops == 3:
            stage.started -= stage.caps.wall_seconds
        charge(stage, work)

    monkeypatch.setattr(_EvaluatorStage, "charge", expire_before_fourth_check)
    with pytest.raises(ValueError, match="Private evaluation reservation exhausted"):
        with live._verifier() as request:
            live._cell(F1, FORMAL, _prepared_cell(FORMAL), transport, request, folder)
    _assert_aborted_charges(folder, 16, 1.80, private_checks=3)


def test_offline_summary_uses_verifier(monkeypatch):
    def parent_summary(*args, **kwargs):
        pytest.fail("Summary evaluated in the coordinator")

    monkeypatch.setattr(live, "_summarize", parent_summary)
    summary = live.summarize_m2b_live_campaign({"stage": REMAINING}, stage=SMOKE)
    assert summary["pause_gate_passed"] is False and summary["inspection_error"] == "Stage mismatch"


def test_registered_protocol():
    assert live.STAGE_FAMILIES == {SMOKE: M2B_FAMILY_IDS[:2], REMAINING: M2B_FAMILY_IDS[2:]}
    assert live.STAGE_MAX_DISPATCHES == {SMOKE: 10, REMAINING: 30}
    assert live.PRIMARY_LIVE_BUDGET == 40 and live.OUTER_SAFETY_INTERLOCK == 120
    assert (live.REQUIRED_MODEL, live.REQUIRED_EFFORT) == ("gpt-6.3-astra", "ultra")
    assert live.DEFAULT_LIVE_TIMEOUT_SECONDS == 120.0
    assert live.DEFAULT_MAX_QUOTA_AGE_SECONDS == 120.0
    assert live.DEFAULT_LIVE_PROVIDER_TOKEN_CAP == 32768
    assert live.DEFAULT_LIVE_CLI_BIN == "/home/erzhu419/.local/bin/codex-real"
    assert live.max_call_usd_reserve(32768) == 1.96608


def test_default_offline_mode(sample):
    path = sample.write()
    with pytest.raises(LiveDispatchDisabledError):
        live.validate_authorization_grant(path, file_hash(path), repo_root=ROOT)
    assert isinstance(sample.validate(path), live.LiveAuthorizationGrant)
    assert sample.count() == 0


@pytest.mark.parametrize("field,invalid", [
    ("explicit_user_approval", False), ("explicit_user_approval", 1),
    ("local_stub", 1), ("local_stub", False),
    ("pinned_model", "gpt-6.2-astra"), ("pinned_model", "other"), ("pinned_effort", "high"),
    ("families", [F2, F1]), ("families", [F1]), ("pinned_account", "auto"),
    ("pinned_account", ["offline"]), ("pinned_account", "../offline"),
    ("pinned_cli_sha256", "0" * 64), ("max_stage_dispatches", 11),
    ("max_stage_dispatches", 0), ("max_stage_dispatches", True),
    ("cumulative_primary_cap", 41), ("per_call_timeout_seconds", 120.01),
    ("per_call_timeout_seconds", 0), ("live_provider_token_cap", 4095),
    ("live_provider_token_cap", 131073), ("live_provider_token_cap", 4500.5),
    ("max_usd_cap", 0), ("max_usd_cap", -1), ("max_usd_cap", float("nan")),
    ("max_quota_pct_cap", 0), ("max_quota_pct_cap", 100.1),
])
def test_grant_parameter_ranges(sample, field, invalid):
    with pytest.raises(ValueError):
        sample.validate(sample.write(**{field: invalid}))


@pytest.mark.parametrize("name", ["a" * 129, "a!", ".alice", "AuTo", "_router_state"])
def test_account_name_consistency(sample, name):
    assert live._valid_account_name("a" * 128) and not live._valid_account_name(name)
    with pytest.raises(ValueError, match="Unapproved account"):
        sample.validate(sample.write(pinned_account=name))
    with pytest.raises(ValueError, match="Invalid isolation paths"):
        live.build_isolated_codex_command(live.DEFAULT_LIVE_CLI_BIN, live._ACCOUNTS / name, sample.directory)
    grant = sample.validate(sample.write())
    with pytest.raises(ValueError, match="Invalid quota account"):
        live._quota(replace(grant, pinned_account=name))


def test_offline_review_of_live_grant_terms(sample):
    # Exercise metadata validation alone. No release files or live accounts are accessed.
    records = [dict(step=step, path=f"/reviews/{step}", sha256=digest(step)) for step in live._RELEASE]
    path = sample.write(local_stub=False, pinned_account="reviewed", pinned_cli_bin=live.DEFAULT_LIVE_CLI_BIN,
                        pinned_cli_sha256=live._CODEX_REAL_LAUNCHER_SHA256,
                        quota_cache_path=str(sample.directory / "quota.json"), max_quota_age_seconds=120.0,
                        release_checks=records, usd_per_million=live.USD_PER_MILLION, **QUOTA_TERMS)
    obj = json.loads(path.read_bytes())
    assert live._grant_terms(path.read_text(), file_hash(path), False) == obj
    for field in ("quota_cache_path", "max_quota_age_seconds", *QUOTA_TERMS):
        raw = json.dumps({k: v for k, v in obj.items() if k != field})
        with pytest.raises(ValueError, match="quota"):
            live._grant_terms(raw, sha256(raw.encode()).hexdigest(), False)
    for change in (dict(pinned_cli_sha256="a" * 64), dict(pinned_account="offline"),
                   dict(quota_cache_path=None), dict(quota_cache_path="/home/erzhu419/shared.json"),
                   dict(quota_limit_id=" "), dict(quota_limit_id="x" * 129),
                   *(dict(quota_window_duration_mins=duration) for duration in (300, 10080.0, True)),
                   *(dict(max_quota_age_seconds=age) for age in (None, False, 0, -1, 300.001, "120")),
                   dict(pinned_cli_bin=str(sample.cli)), dict(usd_per_million={}),
                   dict(usd_per_million=dict(live.USD_PER_MILLION, cached_input=True)),
                   dict(release_checks=records[:-1]), dict(release_checks=records[::-1]),
                   dict(release_checks=[dict(records[0], path=" "), *records[1:]]),
                   dict(release_checks=[dict(records[0], sha256="wrong"), *records[1:]])):
        raw = json.dumps(dict(obj, **change))
        with pytest.raises(ValueError):
            live._grant_terms(raw, sha256(raw.encode()).hexdigest(), False)


def test_stub_grant_requires_complete_weekly_quota_terms(sample):
    assert live.DEFAULT_QUOTA_LIMIT_ID == "codex" and live.WEEKLY_QUOTA_WINDOW_MINUTES == 10080
    none = dict(max_quota_age_seconds=None, quota_limit_id=None, quota_window_duration_mins=None)
    assert sample.validate(sample.write(**none)).quota_cache_path is None
    tracked = dict(quota_cache_path=str(sample.directory / "quota.json"), max_quota_age_seconds=120)
    for key, value in dict(QUOTA_TERMS, max_quota_age_seconds=120).items():
        with pytest.raises(ValueError):
            sample.validate(sample.write(**{key: value}))
    for change in (dict(quota_limit_id=None), dict(quota_limit_id=" "), dict(quota_limit_id="x" * 129),
                   *(dict(quota_window_duration_mins=d) for d in (None, 300, 1440, 10080.0, "10080"))):
        with pytest.raises(ValueError):
            sample.validate(sample.write(**tracked, **dict(QUOTA_TERMS, **change)))
    grant = sample.validate(sample.write(**tracked, **QUOTA_TERMS))
    assert {k: live._identity(grant)[k] for k in QUOTA_TERMS} == QUOTA_TERMS
    assert set(QUOTA_TERMS) <= set(live._CALL_PINS)


@pytest.mark.parametrize("change", [dict(step="unreviewed"), dict(commit="0" * 40), dict(passed=1), "symlink"])
def test_pinned_release_records(sample, change):
    checks = []
    for step in live._RELEASE:
        record = dict(step=step, commit=sample.head, passed=True)
        if step == live._RELEASE[-1] and change != "symlink":
            record.update(change)
        path = sample.directory / step
        path.write_bytes(live._bytes(record))
        if step == live._RELEASE[-1] and change == "symlink":
            link = sample.directory / "linked-record"
            link.symlink_to(path)
            path = link
        checks.append(dict(path=str(path), sha256=file_hash(path)))
    with pytest.raises(ValueError, match="Unverified release check|linked path"):
        live._verify_release_checks(dict(release_checks=checks), sample.head)


@pytest.mark.parametrize("cap", [4096, 65536, 131072])
def test_approved_provider_token_cap(sample, cap):
    assert sample.validate(sample.write(live_provider_token_cap=cap)).live_provider_token_cap == cap


@pytest.mark.parametrize("limit", [30, 31])
def test_remaining_requires_verified_pause(sample, limit):
    with pytest.raises(ValueError):
        sample.validate(sample.write(REMAINING, max_stage_dispatches=limit))


def test_grant_and_executable_identity(sample):
    path = sample.write()
    with pytest.raises(ValueError):
        sample.validate(path, "0" * 64)
    link = sample.directory / "grant-link"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        sample.validate(link)
    link = sample.directory / "cli-link"
    link.symlink_to(sample.cli)
    with pytest.raises(ValueError):
        sample.validate(sample.write(pinned_cli_bin=str(link)), cli=link)
    with pytest.raises(ValueError):
        sample.validate(sample.write(), cli=link)
    sample.cli.write_text(STUB + "\n")
    with pytest.raises(ValueError):
        sample.validate(sample.write())
    assert sample.count() == 0


def test_registered_stage_only(sample):
    path = sample.write()
    path.write_text(json.dumps(dict(json.loads(path.read_bytes()), stage="full_n8")))
    with pytest.raises(ValueError):
        sample.validate(path)


@pytest.mark.parametrize("field", ["max_stage_dispatches", "cumulative_primary_cap"])
def test_stage_requires_complete_funding(sample, field):
    grant = sample.validate(sample.write(**{field: 9}))
    with pytest.raises(ValueError):
        live.run_live_stage(grant, sample.directory / "incomplete")
    assert sample.count() == 0


def test_local_executable_selection(sample):
    with pytest.raises(ValueError):
        sample.validate(sample.write(), cli=live.DEFAULT_LIVE_CLI_BIN)
    ledger, transport = sample.transport()
    sample.cli.write_text(STUB + "\n")
    with pytest.raises(ValueError):
        dispatch(transport)
    assert sample.count() == 0 and not ledger.records()


def test_single_account_filesystem(sample):
    sample.configure("inspect")
    (sample.directory / "sibling").mkdir()
    scratch = sample.directory / "call"
    scratch.mkdir()
    (scratch / "schema.json").write_text(json.dumps(live.PROVE_ONLY_RESPONSE_SCHEMA))
    argv, env = live.build_isolated_codex_command(sample.cli, sample.account, scratch, local_stub=True)
    assert set(env) == {"PATH", "HOME", "LANG", "CODEX_HOME"} and env["LANG"] == "C.UTF-8"
    assert argv[0] == "/usr/bin/bwrap" and "--unshare-net" in argv
    assert ("--tmpfs", "/home/erzhu419/.local/state") in zip(argv, argv[1:])
    live._masked(live._MIRRORS / SMOKE / "mirror.jsonl")
    assert {"--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
            "--json", "--new-session", "--die-with-parent"} <= set(argv)
    for option, value in (("-s", "read-only"), ("-C", str(scratch)), ("--color", "never"),
                          ("-m", "gpt-6.3-astra"), ("-c", 'model_reasoning_effort="ultra"')):
        assert argv[argv.index(option) + 1] == value
    disabled = {argv[i + 1] for i, x in enumerate(argv) if x == "--disable"}
    assert {"shell_tool", "unified_exec", "shell_snapshot", "unbounded_connection_retries", "apps",
            "browser_use", "computer_use", "multi_agent", "plugins", "hooks", "memories",
            "sleep_tool", "view_image", "image_generation"} <= disabled
    result = subprocess.run(argv, env=env, cwd="/", timeout=10, capture_output=True, check=True)
    assert result.stdout == b"isolated\n"
    assert sample.count() == 0


def test_pinned_forwarding_script(tmp_path):
    cli = Path(live.DEFAULT_LIVE_CLI_BIN)
    raw = cli.read_bytes()
    assert len(raw) == 167 and raw.startswith(b"#!/usr/bin/env sh\n")
    assert sha256(raw).hexdigest() == live._CODEX_REAL_LAUNCHER_SHA256
    argv, _ = live.build_isolated_codex_command(cli, live._ACCOUNTS / "sample", tmp_path)
    start = argv.index("--") + 1
    assert argv[start:start + 2] == [str(cli), "exec"]
    assert ("--tmpfs", "/home/erzhu419/.local/state") in zip(argv, argv[1:])
    live.check_cli_runtime()


@pytest.mark.parametrize("missing", ["primary", "mirror"])
def test_missing_dispatch_copy(sample, missing):
    ledger, _ = sample.transport()
    getattr(ledger, missing).unlink()
    with pytest.raises(JournalConflictError):
        live.MirroredLiveDispatchLedger(ledger.directory, ledger.grant)
    assert not getattr(ledger, missing).exists()


def test_permanent_stage_receipt(tmp_path, monkeypatch):
    from types import SimpleNamespace

    assert live._LEDGERS == live._HOME / ".cache/m14-m2b" / live.PREREGISTRATION_SHA256
    assert live._MIRRORS == live._HOME / ".local/state/m14-m2b" / live.PREREGISTRATION_SHA256
    monkeypatch.setattr(live, "_LEDGERS", tmp_path / ".cache/m14-m2b")
    monkeypatch.setattr(live, "_MIRRORS", tmp_path / ".local/state/m14-m2b")
    # Exercise only the file layout, using a synthetic receipt in temporary roots.
    fixture = SimpleNamespace(local_stub=False, stage=SMOKE, grant_sha256="1" * 64, recheck=lambda: None)
    ledger = live.MirroredLiveDispatchLedger(tmp_path, fixture)
    assert ledger.primary == live._LEDGERS / SMOKE / "primary.jsonl"
    assert ledger.mirror == live._MIRRORS / SMOKE / "mirror.jsonl"
    with ledger._locked():
        row = ledger._append([], dict(settlement_status="DISPATCHED", execution_id="sample",
                                      family_id=F1, arm="F_00", run_id=fixture.grant_sha256,
                                      local_stub=False, pinned_cli_sha256=live._CODEX_REAL_LAUNCHER_SHA256))
    live._verify_ledger_copies(ledger.directory, [row])
    assert ledger.marker.read_text() == row["sha256"]
    for path in (ledger.primary, ledger.mirror):
        path.write_bytes(b"")
    with pytest.raises(JournalConflictError):
        ledger.records()
    for path in (ledger.primary, ledger.mirror):
        path.unlink()
    with pytest.raises(JournalConflictError):
        live.MirroredLiveDispatchLedger(tmp_path, fixture)


def test_verifier_interlock():
    observed = live.zero_live_preflight()
    assert observed["M14_ALLOW_LIVE_LLM"] == "0" and observed["experimental_dispatches"] == 0
    assert observed["host_pins"]["canaries"] == {"positive": True, "negative": False}


def test_wire_invariance():
    audit = live.run_live_transport_canary_audit()
    assert set(audit) == set(M2B_FAMILY_IDS)
    for family in M2B_FAMILY_IDS:
        assert audit[family]["all_pass"] is True
        for fork in ("fork_a", "fork_b"):
            _, repair, proof, _ = stats._prompt_bytes(family, fork)
            for prove, expected in ((True, live.LIVE_PROVE_ONLY_FRAMING_PREFIX + proof),
                                    (False, live.LIVE_REPAIR_FRAMING_PREFIX + repair)):
                wire = live.live_prompt(family, fork, prove_only=prove)
                assert len(wire) <= 4096 and wire == expected
                with pytest.raises(ValueError):
                    live.check_wire_bytes(wire + b"SECRET_private_witnesses")


@pytest.mark.parametrize("prove_only", [True, False])
@pytest.mark.parametrize("term", [True, False])
def test_typed_submission(prove_only, term):
    schema = live.PROVE_ONLY_RESPONSE_SCHEMA if prove_only else live.REPAIR_RESPONSE_SCHEMA
    keys = (["proof_body", "proof_is_term"] if prove_only else
            ["guard_id", "arguments", "proof_body", "proof_is_term"])
    assert schema["required"] == keys and set(schema["properties"]) == set(keys)
    assert schema["additionalProperties"] is False
    answer = dict(PROOF if prove_only else REPAIR, proof_is_term=term,
                  proof_body="True.intro" if term else PROOF["proof_body"])
    result = live.parse_live_response(json.dumps(answer), prove_only=prove_only)
    choice = None if prove_only else M2BGuardChoice("nonunit", ("m",))
    origin = (RepairProvenance.MODEL_GENERATED_PROOF if prove_only
              else RepairProvenance.MODEL_SELECTED_GUARD_WITH_MODEL_PROOF)
    assert result == M2BSubmission(origin, choice, answer["proof_body"], term)
    for key in keys:
        partial = {k: v for k, v in answer.items() if k != key}
        with pytest.raises(live.MalformedResponseError):
            live.parse_live_response(json.dumps(partial), prove_only=prove_only)


@pytest.mark.parametrize("change", [
    {"extra": True}, {"provenance": "MODEL_SELECTED_GUARD_WITH_EVALUATOR_PROOF"},
    {"proof_body": ""}, {"proof_body": None}, {"proof_body": " "}, {"proof_body": 1},
    pytest.param({"proof_body": "x" * 4097}, id="characters"),
    pytest.param({"proof_body": "λ" * 2048}, id="encoded_length"),
    {"proof_is_term": "false"}, {"proof_is_term": 0}, {"guard_id": ""}, {"guard_id": "x" * 129},
    {"guard_id": 2}, {"arguments": "m"}, {"arguments": []}, {"arguments": [2]},
    {"arguments": [""]}, {"arguments": ["x" * 65]}, {"arguments": ["x"] * 9},
])
def test_response_shape(change):
    raw = json.dumps(dict(REPAIR, **change), ensure_ascii=False)
    with pytest.raises(live.MalformedResponseError):
        live.parse_live_response(raw, prove_only=False)


@pytest.mark.parametrize("raw", [
    "{", "null", "[]", json.dumps(REPAIR),
    '{"proof_body":"exact a","proof_body":"exact b","proof_is_term":false}',
    json.dumps(PROOF) + " trailing",
])
def test_single_proof_response(raw):
    with pytest.raises(live.MalformedResponseError):
        live.parse_live_response(raw, prove_only=True)


def test_response_byte_limit():
    raw = json.dumps(PROOF).ljust(4096)
    assert live.parse_live_response(raw, prove_only=True).proof_body == PROOF["proof_body"]
    with pytest.raises(live.MalformedResponseError):
        live.parse_live_response(raw + " ", prove_only=True)


def events(*, thread="sample", usage=USAGE, extra=(), message=json.dumps(PROOF)):
    records = [
        dict(type="thread.started", thread_id=thread), dict(type="turn.started"),
        dict(type="item.started", item={"type": "reasoning"}), *extra,
        dict(type="item.completed", item={"type": "agent_message", "text": message}),
        dict(type="turn.completed", usage=usage),
    ]
    return b"".join(json.dumps(row).encode() + b"\n" for row in records)


def test_provider_usage_and_thread_identity():
    values = live.parse_codex_jsonl_events(events())
    assert values["thread_id"] == "sample" and values["provider_usage"] == USAGE
    assert values["total_provider_tokens"] == 6500 and values["estimated_usd"] > 0
    assert json.loads(values["final_message"]) == PROOF
    with pytest.raises(live.MalformedResponseError):
        live.parse_codex_jsonl_events(events(), seen_thread_ids={"sample"})
    for invalid in (events(thread=""), events(thread=5), events() * 2, b"invalid\n" + events(),
                    events().split(b'{"type": "turn.completed"')[0]):
        with pytest.raises(live.MalformedResponseError):
            live.parse_codex_jsonl_events(invalid)


@pytest.mark.parametrize("order", [
    (0, 2, 3, 4), (1, 0, 2, 3, 4), (0, 2, 1, 3, 4), (0, 1, 1, 2, 3, 4),
    (0, 1, 2, 4), (0, 1, 2, 3, 3, 4),
], ids=["missing-start", "early-start", "early-item", "two-turns", "missing-message", "two-messages"])
def test_single_completed_turn(order):
    lines = events().splitlines(keepends=True)
    with pytest.raises(live.MalformedResponseError):
        live.parse_codex_jsonl_events(b"".join(lines[i] for i in order))


@pytest.mark.parametrize("event", [
    dict(type="error"), dict(type="turn.failed"), dict(type="item.completed", item=dict(type="error")),
])
def test_provider_error_before_completion(event):
    stream = events(extra=[event])
    with pytest.raises(live.MalformedResponseError):
        live.parse_codex_jsonl_events(stream)
    receipt, failure = live._measurement(stream, json.dumps(PROOF).encode(), 0, False, True, set())
    assert isinstance(failure, live.MalformedResponseError) and receipt["protocol_error"]
    assert receipt["provider_usage"] == USAGE and receipt["response"] is None


@pytest.mark.parametrize("usage", [
    USAGE,
    dict(input_tokens=5000, cached_input_tokens=500, output_tokens=1500),
    dict(input_tokens=5000, output_tokens=1500),
    dict(input_tokens=5000, output_tokens=1500, additional_tokens=10),
])
def test_normalized_turn_usage(usage):
    values = live.parse_codex_jsonl_events(events(usage=usage))
    assert values["provider_usage"] == {key: usage.get(key, 0) for key in USAGE}
    assert values["total_provider_tokens"] == 6500
    cached = usage.get("cached_input_tokens", 0)
    assert values["estimated_usd"] == pytest.approx(((5000 - cached) * 10 + cached + 1500 * 60) / 1e6)


@pytest.mark.parametrize("usage", [
    None, [], {}, {"input_tokens": 1}, {"output_tokens": 1},
    dict(USAGE, cached_input_tokens=5001), dict(USAGE, reasoning_output_tokens=1501),
    dict(input_tokens=10, output_tokens=1, cache_write_input_tokens=999),
    dict(input_tokens=10, output_tokens=1, cached_input_tokens=7, cache_write_input_tokens=4),
    dict(USAGE, additional_tokens="unknown"), dict(USAGE, output_tokens=10**400),
])
def test_invalid_turn_usage(usage):
    with pytest.raises(live.MalformedResponseError):
        live.parse_codex_jsonl_events(events(usage=usage))


@pytest.mark.parametrize("inputs,outputs", [(0, 15), (50, 0), (0, 0)])
def test_provider_usage_requires_both_positive_counts(inputs, outputs):
    raw = events(usage=dict(input_tokens=inputs, output_tokens=outputs))
    with pytest.raises(live.MalformedResponseError, match="Missing or zero provider usage"):
        live.parse_codex_jsonl_events(raw)
    for expired in (False, True):
        with pytest.raises(JournalConflictError, match="UNRESOLVED missing provider usage"):
            live._measurement(raw, None, 0, expired, True, set())


def test_timeout_measurement_requires_terminal_usage():
    raw = events()
    measurement, failure = live._measurement(raw, None, -9, True, True, set())
    assert isinstance(failure, TimeoutError) and measurement["timed_out"] is True
    assert measurement["response"] is None and measurement["provider_usage"] == USAGE
    assert measurement["total_provider_tokens"] == 6500 and measurement["estimated_usd"] > 0
    partial = b"".join(raw.splitlines(keepends=True)[:-1])
    with pytest.raises(TimeoutError, match="UNRESOLVED"):
        live._measurement(partial, None, -9, True, True, set())


def test_conflicting_valid_proofs():
    output = json.dumps(dict(PROOF, proof_body="exact trivial")).encode()
    receipt, failure = live._measurement(events(), output, 0, False, True, set())
    assert isinstance(failure, live.MalformedResponseError)
    assert str(failure) == receipt["protocol_error"] == "Conflicting output file and agent_message"
    assert receipt["response"] is None and receipt["provider_usage"] == USAGE


@pytest.mark.parametrize("source", ["agent", "output", "both"])
def test_visible_limit_across_response_sources(source):
    large = "λ" * 2048 + "x"
    small = '{"proof_body":"intro","proof_is_term":true}'
    assert len(large.encode()) == 4097 and len(small.encode()) == 43
    stream = events(message=small if source == "output" else large)
    output = (small if source == "agent" else large).encode()
    receipt, failure = live._measurement(stream, output, 0, False, True, set())
    assert isinstance(failure, live.MalformedResponseError)
    assert str(failure) == "Visible response exceeds 4096 UTF-8 bytes"
    assert receipt["visible_response_bytes"] == 4097 and receipt["response"] is None
    if source != "both":
        assert receipt["protocol_error"] == "Conflicting output file and agent_message"


@pytest.mark.parametrize("key", USAGE)
def test_usage_measurements(key):
    for invalid in (True, -1, 0.5, "0", None):
        with pytest.raises(live.MalformedResponseError):
            live.parse_codex_jsonl_events(events(usage={**USAGE, key: invalid}))


@pytest.mark.parametrize("event", ["item.started", "item.completed"])
@pytest.mark.parametrize("kind", ["command_execution", "mcp_tool_call", "web_search", "file_change"])
def test_event_classification(event, kind):
    raw = events(extra=[dict(type=event, item=dict(type=kind))])
    with pytest.raises(live.MalformedResponseError, match="Forbidden tool invocation in live transport"):
        live.parse_codex_jsonl_events(raw)


def dispatch(transport, arm="F_00"):
    return transport.dispatch(F1, "a", arm, live.live_prompt(F1, "fork_a", prove_only=True))


@pytest.mark.parametrize("change", ["size", "text"])
def test_exact_prompt_before_dispatch(sample, change):
    ledger, transport = sample.transport()
    prompt = live.live_prompt(F1, "fork_a", prove_only=True)
    changed = prompt.ljust(4097) if change == "size" else b"X" + prompt[1:]
    with pytest.raises(ValueError):
        transport.dispatch(F1, "a", "F_00", changed)
    assert sample.count() == 0 and not ledger.records()


@pytest.mark.parametrize("mode", ["normal", "fallback"])
def test_final_response_sources(sample, mode):
    ledger, transport = sample.transport(mode)
    assert dispatch(transport) == PROOF
    transport.settle("SETTLED_REJECTED")
    started, settled = ledger.records()
    assert started["execution_id"] == settled["execution_id"]
    assert started["settlement_status"] == "DISPATCHED" and started["attempt_index"] == 1
    prompt = live.live_prompt(F1, "fork_a", prove_only=True)
    assert started["prompt_sha256"] == sha256(prompt).hexdigest()
    assert started["visible_prompt_bytes"] == len(prompt)
    assert settled["settlement_status"] == "SETTLED_REJECTED" and not ledger.unresolved()
    assert settled["provider_usage"] == USAGE and settled["total_provider_tokens"] == 6500
    assert settled["visible_response_bytes"] == len(json.dumps(PROOF).encode())
    assert settled["wall_seconds"] > 0 and settled["exit_code"] == 0
    assert len(settled["raw_jsonl_sha256"]) == 64
    if mode == "normal":
        assert settled["raw_output_sha256"] == sha256(json.dumps(PROOF).encode()).hexdigest()
    copies = list((sample.directory / "ledger").rglob("*.jsonl"))
    assert len(copies) == 2 and copies[0].read_bytes() == copies[1].read_bytes()
    with pytest.raises(JournalConflictError):
        dispatch(transport)
    assert sample.count() == 1


def test_duplicate_thread(sample):
    ledger, transport = sample.transport("repeat")
    dispatch(transport)
    transport.settle("SETTLED_REJECTED")
    with pytest.raises(live.MalformedResponseError):
        dispatch(transport, "H_10")
    assert sample.count() == 2


@pytest.mark.parametrize("mode", ["command_execution", "web_search", "mcp_tool_call", "malformed"])
def test_one_shot_recording(sample, mode):
    ledger, transport = sample.transport(mode)
    with pytest.raises(live.MalformedResponseError):
        dispatch(transport)
    receipt = ledger.records()[-1]
    assert receipt["settlement_status"] == "SETTLED_MALFORMED" and not ledger.unresolved()
    assert receipt["total_provider_tokens"] == 6500
    assert sample.count() == 1


@pytest.mark.parametrize("arm", [FORMAL, "F_00"])
@pytest.mark.parametrize("elapsed,expected", [(0.0, 120.0), (500.0, 95.0)])
def test_dispatch_timeout_budget(sample, monkeypatch, arm, elapsed, expected):
    ledger, transport = sample.transport(per_call_timeout_seconds=120.0)
    prompt = live.live_prompt(F1, "fork_a", prove_only=arm == "F_00")
    times = iter((1000.0, 1000.0, 1000.25))
    monkeypatch.setattr(live, "monotonic", lambda: next(times, 1000.25))
    transport.dispatch(F1, "a", arm, prompt, decision_time=1000.0 - elapsed)
    transport.settle("SETTLED_REJECTED")
    assert ledger.records()[0]["timeout_seconds"] == expected > 35.0
    assert sample.count() == 1


@pytest.mark.parametrize("arm", [FORMAL, "F_00"])
@pytest.mark.parametrize("elapsed", [595.0, 600.0, -1.0])
def test_invalid_dispatch_window(sample, monkeypatch, arm, elapsed):
    ledger, transport = sample.transport(per_call_timeout_seconds=120.0)
    prompt = live.live_prompt(F1, "fork_a", prove_only=arm == "F_00")
    monkeypatch.setattr(live, "monotonic", lambda: 1000.0)
    with pytest.raises(ValueError, match="Insufficient time for dispatch|Invalid decision time"):
        transport.dispatch(F1, "a", arm, prompt, decision_time=1000.0 - elapsed)
    assert not ledger.records() and sample.count() == 0


@pytest.mark.parametrize("delay", ["lock", "append"])
def test_deadline_during_ledger_write(sample, monkeypatch, delay):
    ledger, transport = sample.transport()
    now = [594.0]
    original_lock, original_append = ledger._locked, ledger._append

    @contextmanager
    def delayed_lock():
        with original_lock():
            if delay == "lock":
                now[0] = 601.0
            yield

    def delayed_append(rows, data):
        result = original_append(rows, data)
        if delay == "append":
            now[0] = 601.0
        return result

    monkeypatch.setattr(ledger, "_locked", delayed_lock)
    monkeypatch.setattr(ledger, "_append", delayed_append)
    monkeypatch.setattr(live, "_execute", lambda *args: pytest.fail("Launched after deadline"))
    prompt = live.live_prompt(F1, "fork_a", prove_only=True)
    error = ValueError if delay == "lock" else TimeoutError
    with pytest.raises(error, match="Insufficient time for dispatch|Decision deadline reached before process launch"):
        transport.dispatch(F1, "a", "F_00", prompt, decision_time=0, clock=lambda: now[0])
    assert sample.count() == 0
    if delay == "lock":
        assert not ledger.records()
    else:
        assert ledger.unresolved()[0]["timeout_seconds"] == 1.0
        assert not ledger._active_tokens and transport.pending is transport._settlement_token is None


def test_launch_timeout_uses_remaining_seconds(sample, monkeypatch):
    ledger, transport = sample.transport()
    times = iter((590.0, 594.0, 599.75, 600.0, 600.0))
    observed = []

    def execute(argv, env, prompt, timeout):
        observed.append(timeout)
        return events(), 0, False

    monkeypatch.setattr(live, "_execute", execute)
    prompt = live.live_prompt(F1, "fork_a", prove_only=True)
    transport.dispatch(F1, "a", "F_00", prompt, decision_time=0, clock=lambda: next(times))
    transport.settle("SETTLED_REJECTED")
    assert ledger.records()[0]["timeout_seconds"] == 1.0 and observed == [0.25]
    assert transport.receipt["started_monotonic"] == 590.0 and transport.receipt["wall_seconds"] == 10.0


def test_proof_preflight_cannot_satisfy_provider_timeout(sample, monkeypatch):
    ledger, transport = sample.transport(per_call_timeout_seconds=5.0)
    monkeypatch.setattr(live, "_execute", lambda *args: (events(), -9, True))
    # Four seconds of setup and 1.014 seconds of execution cannot settle a five-second timeout.
    times = iter((0.0, 4.0, 4.0, 5.014))
    prompt = live.live_prompt(F1, "fork_a", prove_only=True)
    with pytest.raises(JournalConflictError, match="matching transport evidence") as conflict:
        transport.dispatch(F1, "a", "F_00", prompt, decision_time=0, clock=lambda: next(times, 5.014))
    assert "precedes the dispatch deadline" in str(conflict.value.__cause__)
    assert ledger.records() == ledger.unresolved() and len(ledger.unresolved()) == 1


def test_timeout_preserves_charge(sample, monkeypatch):
    ledger, transport = sample.transport("timeout", per_call_timeout_seconds=1.0)
    signals = []
    original = os.killpg

    def record(pid, sig):
        signals.append((pid, sig))
        return original(pid, sig)

    monkeypatch.setattr(os, "killpg", record)
    with pytest.raises(TimeoutError):
        dispatch(transport)
    assert len(signals) == 1 and signals[0][0] > 0 and signals[0][1] == signal.SIGKILL
    receipt = ledger.records()[-1]
    assert receipt["settlement_status"] == "SETTLED_TIMEOUT" and not ledger.unresolved()
    assert receipt["total_provider_tokens"] == 6500 and receipt["provider_usage"] == USAGE
    with pytest.raises(JournalConflictError):
        dispatch(transport)
    assert sample.count() == 1


def test_incomplete_run_requires_reconciliation(sample):
    ledger, transport = sample.transport("crash")
    with pytest.raises(JournalConflictError):
        dispatch(transport)
    [outstanding] = ledger.unresolved()
    sample.configure("normal")
    with pytest.raises(JournalConflictError):
        dispatch(transport, "H_10")
    assert sample.count() == 1
    eid = outstanding["execution_id"]
    with pytest.raises(JournalConflictError, match="Use reconcile_abort"):
        ledger.finish(eid, "RECONCILED_ABORTED", {})
    for evidence, usage in (("", USAGE), ("Fixture exited before usage", None)):
        with pytest.raises(JournalConflictError):
            ledger.reconcile_abort(eid, operator_evidence=evidence, provider_usage=usage)
    assert ledger.unresolved() == [outstanding]
    ledger.reconcile_abort(eid, operator_evidence="Fixture exited before usage",
                           provider_usage=dict.fromkeys(USAGE, 0))
    assert not ledger.unresolved() and ledger.records()[-1]["settlement_status"] == "RECONCILED_ABORTED"
    for invalid in ({"operator_evidence": ""}, {"provider_usage": None}, {"estimated_usd": 10}):
        row = dict(ledger.records()[-1], **invalid)
        row["sha256"] = digest({k: v for k, v in row.items() if k != "sha256"})
        with pytest.raises(JournalConflictError):
            live._verify_chain([outstanding, row])
    with pytest.raises(JournalConflictError):
        dispatch(transport)
    assert dispatch(transport, "H_10") == PROOF
    transport.settle("SETTLED_REJECTED")
    assert sample.count() == 2


def test_zero_usage_cannot_release_unresolved_dispatch(sample):
    ledger, transport = sample.transport("crash")
    with pytest.raises(JournalConflictError, match="UNRESOLVED"):
        dispatch(transport)
    outstanding, = ledger.unresolved()
    zero_usage = dict(provider_usage=dict.fromkeys(USAGE, 0), total_provider_tokens=0,
                      estimated_usd=0.0, thread_id=None,
                      visible_response_bytes=0, response=None, protocol_error=None)
    with pytest.raises(JournalConflictError, match="UNRESOLVED"):
        ledger.finish(outstanding["execution_id"], "SETTLED_REJECTED", zero_usage)
    reopened = live.MirroredLiveDispatchLedger(ledger.directory, ledger.grant)
    assert reopened.records() == reopened.unresolved() == [outstanding]
    with pytest.raises(JournalConflictError, match="UNRESOLVED"):
        dispatch(transport, "H_10")
    assert sample.count() == 1


def _stub_timeout_receipt(tmp_path_factory, timeout, wall):
    """Capture terminal bytes from a real local timeout with a reproducible clock."""
    source = LocalRun(tmp_path_factory.mktemp("timeout"))
    ledger, sender = source.transport("timeout", per_call_timeout_seconds=timeout)
    prompt = live.live_prompt(F1, "fork_a", prove_only=True)
    with pytest.raises(TimeoutError):
        sender.dispatch(F1, "a", "F_00", prompt, clock=iter((0.0, wall, wall)).__next__)
    start, end = ledger.records()
    assert start["timeout_seconds"] == timeout and end["timed_out"] and end["wall_seconds"] == wall
    assert end["settlement_status"] == "SETTLED_TIMEOUT" and not ledger._active_tokens
    assert not ledger._bound_measurements
    envelope = {"previous", "sha256", "settlement_status", "finished_utc"}
    return {key: value for key, value in end.items() if key not in envelope and not key.startswith("post_quota_")}


@pytest.fixture(scope="module")
def five_second_receipt(tmp_path_factory):
    return _stub_timeout_receipt(tmp_path_factory, 5.0, 5.014125)


def _assert_revoked(ledger, transport, captured, foreign):
    assert transport.pending is transport._settlement_token is transport.receipt is None
    details = foreign.copy()
    source_id = details.pop("execution_id")
    outstanding, = ledger.unresolved()
    (eid, revoked), = captured
    assert eid == outstanding["execution_id"] != source_id and outstanding["timeout_seconds"] == 5.0
    assert ledger._clock() - outstanding["started_monotonic"] > details["wall_seconds"]
    before = ledger.primary.read_bytes()
    reopened = live.MirroredLiveDispatchLedger(ledger.directory, ledger.grant)
    conflict = "Crashed or reopened UNRESOLVED dispatch requires reconcile_abort"
    for target in (ledger, reopened):
        assert not target._active_tokens and not target._bound_measurements and not hasattr(target, "_latest_token")
        for identity in ({}, dict(execution_id=source_id), dict(execution_id=eid)):
            for token in ({}, dict(settlement_token=revoked)):
                with pytest.raises(JournalConflictError, match=conflict):
                    target.finish(eid, "SETTLED_TIMEOUT", dict(details, **identity), **token)
                assert target.records() == target.unresolved() == [outstanding]
                assert target.primary.read_bytes() == target.mirror.read_bytes() == before
        with pytest.raises(JournalConflictError, match="UNRESOLVED"):
            dispatch(live.M2BLiveTransport(ledger.grant, target), "H_10")


@pytest.mark.parametrize("short", [True, False])
def test_foreign_timeout_cannot_settle_crashed_dispatch(sample, tmp_path_factory, monkeypatch,
                                                        five_second_receipt, short):
    foreign = _stub_timeout_receipt(tmp_path_factory, 1.0, 1.015) if short else five_second_receipt
    ledger, transport = sample.transport("crash", per_call_timeout_seconds=5.0)
    prompt = live.live_prompt(F1, "fork_a", prove_only=True)
    now = 10.0
    execute = live._execute
    captured = []

    def observe_launch(*args):
        captured.extend(ledger._active_tokens.items())
        return execute(*args)

    monkeypatch.setattr(live, "_execute", observe_launch)
    with pytest.raises(JournalConflictError, match="UNRESOLVED"):
        transport.dispatch(F1, "a", "F_00", prompt, clock=lambda: now)
    now += 6.0
    _assert_revoked(ledger, transport, captured, foreign)
    assert sample.count() == 1


@pytest.mark.parametrize("boundary", ["after_begin", "execute", "measurement", "after_binding", "automatic_settle",
                                      "automatic_finish", "deferred_finish"])
def test_interrupted_dispatch_revokes_handle(sample, five_second_receipt, boundary):
    ledger, transport = sample.transport("malformed" if boundary.startswith("automatic") else "normal")
    prompt = live.live_prompt(F1, "fork_a", prove_only=True)
    begin, captured, now = ledger.begin, [], 10.0

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt(boundary)

    def observe_begin(*args, **kwargs):
        nonlocal now
        result = begin(*args, **kwargs)
        captured.extend(ledger._active_tokens.items())
        now += 0.25
        if boundary == "after_begin":
            interrupt()
        return result

    bind = ledger.bind_measurement

    def interrupt_after_binding(*args):
        bind(*args)
        interrupt()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ledger, "begin", observe_begin)
        if boundary in ("execute", "measurement"):
            patch.setattr(live, "_" + boundary, interrupt)
        elif boundary == "after_binding":
            patch.setattr(ledger, "bind_measurement", interrupt_after_binding)
        elif boundary == "automatic_settle":
            patch.setattr(transport, "settle", interrupt)
        elif boundary.endswith("finish"):
            patch.setattr(ledger, "finish", interrupt)
        with pytest.raises(KeyboardInterrupt, match=boundary):
            transport.dispatch(F1, "a", "F_00", prompt, clock=lambda: now)
            assert boundary == "deferred_finish"
            transport.settle("SETTLED_REJECTED")
    now += 6.0
    _assert_revoked(ledger, transport, captured, five_second_receipt)
    assert sample.count() == (0 if boundary in ("after_begin", "execute") else 1)


@pytest.mark.parametrize("interrupt", [False, True])
def test_deferred_settlement_through_validation(sample, interrupt):
    ledger, transport = sample.transport()
    observed = []

    def validate(op, **kwargs):
        assert op == "evaluate" and transport.receipt is None
        eid, details = transport.pending
        assert details["execution_id"] == eid and ledger._active_tokens[eid] is transport._settlement_token
        assert ledger._bound_measurements == {eid: digest(details)}
        observed.append(eid)
        if interrupt:
            raise KeyboardInterrupt("validation")
        return _local_request(op, **kwargs)

    args = (F1, "H_10", _prepared_cell("H_10"), transport, validate, sample.directory / "cell")
    if interrupt:
        with pytest.raises(KeyboardInterrupt, match="validation"):
            live._cell(*args)
        assert ledger.unresolved() == ledger.records() and transport.receipt is None
    else:
        row = live._cell(*args)
        assert row["provider_receipts"] == [transport.receipt] and not ledger.unresolved()
    assert observed == [ledger.records()[0]["execution_id"]] and sample.count() == 1
    assert not ledger._bound_measurements
    assert not ledger._active_tokens and transport.pending is transport._settlement_token is None
    assert ledger.primary.read_bytes() == ledger.mirror.read_bytes()


def test_incomplete_timeout_revokes_settlement_token(sample, monkeypatch):
    ledger, transport = sample.transport()
    monkeypatch.setattr(live, "_execute", lambda *args: (b"", -9, True))
    with pytest.raises(TimeoutError, match="UNRESOLVED timeout without terminal usage"):
        dispatch(transport)
    assert ledger.unresolved() and not ledger._active_tokens
    assert transport.pending is transport._settlement_token is None


def test_settlement_requires_single_use_dispatch_token(sample):
    ledger, transport = sample.transport()
    dispatch(transport)
    eid, details = transport.pending
    token = transport._settlement_token
    assert token is ledger._active_tokens[eid] and not hasattr(ledger, "_latest_token")
    reopened = live.MirroredLiveDispatchLedger(ledger.directory, ledger.grant)
    with pytest.raises(JournalConflictError, match="requires reconcile_abort"):
        reopened.finish(eid, "SETTLED_REJECTED", details, settlement_token=token)
    assert reopened.unresolved() == ledger.unresolved()
    transport.settle("SETTLED_REJECTED")
    assert not ledger._active_tokens and not ledger._bound_measurements
    assert transport.pending is transport._settlement_token is None
    with pytest.raises(JournalConflictError):
        ledger.finish(eid, "SETTLED_REJECTED", details, settlement_token=token)
    dispatch(transport, "H_10")
    other, measured = transport.pending
    with pytest.raises(JournalConflictError, match="originating settlement token"):
        ledger.finish(other, "SETTLED_REJECTED", measured, settlement_token=token)
    assert not ledger._active_tokens and not ledger._bound_measurements
    with pytest.raises(JournalConflictError, match="requires reconcile_abort"):
        transport.settle("SETTLED_REJECTED")
    assert len(ledger.records()) == 3 and ledger.unresolved()[0]["execution_id"] == other


@pytest.mark.parametrize("change", ["65_tokens", "foreign_timeout", "missing_id", "other_id", "other_argument",
                                    "no_token", "null_token", "wrong_token", "wrong_status", "changed_wall"])
def test_failed_direct_finish_revokes_deferred_measurement(sample, five_second_receipt, change):
    ledger, transport = sample.transport()
    prompt = live.live_prompt(F1, "fork_a", prove_only=True)
    # Allow both candidate durations to fit the elapsed interval at settlement.
    times = iter((1000.0, 1000.25))
    transport.dispatch(F1, "a", "F_00", prompt, clock=lambda: next(times, 1006.0))
    eid, original = transport.pending
    token = transport._settlement_token
    assert original["execution_id"] == eid and original["wall_seconds"] == 0.25
    assert original["total_provider_tokens"] == 6500 and original["estimated_usd"] == 0.1355
    assert ledger._bound_measurements == {eid: digest(original)}
    before = ledger.primary.read_bytes()
    attempted_id, status, details, kwargs = eid, "SETTLED_REJECTED", original.copy(), dict(settlement_token=token)
    if change == "65_tokens":
        raw = events(usage=dict(input_tokens=50, output_tokens=15))
        details, error = live._measurement(raw, None, 0, False, True, set())
        assert error is None and details["total_provider_tokens"] == 65 and details["estimated_usd"] == 0.0014
        details.update(execution_id=eid, wall_seconds=original["wall_seconds"])
    elif change == "foreign_timeout":
        details = dict(five_second_receipt, execution_id=eid)
        assert details["wall_seconds"] == 5.014125
        status = "SETTLED_TIMEOUT"
    elif change == "missing_id":
        del details["execution_id"]
    elif change == "other_id":
        details["execution_id"] = "another-execution"
    elif change == "other_argument":
        attempted_id = "another-execution"
    elif change == "no_token":
        kwargs = {}
    elif change == "null_token":
        kwargs["settlement_token"] = None
    elif change == "wrong_token":
        kwargs["settlement_token"] = object()
    elif change == "wrong_status":
        status = "RECONCILED_ABORTED"
    elif change == "changed_wall":
        details["wall_seconds"] += 2 * stats._WALL_TOLERANCE
    if change in ("65_tokens", "foreign_timeout"):
        # Both substitutions independently reconstruct from valid original bytes.
        evidence = {k: v for k, v in details.items() if k != "execution_id"}
        assert live._verified_measurement(evidence, status, True, set()) == evidence
    with pytest.raises(JournalConflictError) as conflict:
        ledger.finish(attempted_id, status, details, **kwargs)
    if change in ("65_tokens", "foreign_timeout"):
        assert "differs from the original measurement" in str(conflict.value.__cause__)
    _assert_settlement_retry_blocked(ledger, eid, original, token, before)
    assert sample.count() == 1


def _assert_settlement_retry_blocked(ledger, eid, original, token, before):
    assert not ledger._active_tokens and not ledger._bound_measurements
    for target in (ledger, live.MirroredLiveDispatchLedger(ledger.directory, ledger.grant)):
        with pytest.raises(JournalConflictError, match="requires reconcile_abort"):
            target.finish(eid, "SETTLED_REJECTED", original, settlement_token=token)
        with pytest.raises(JournalConflictError, match="UNRESOLVED"):
            dispatch(live.M2BLiveTransport(ledger.grant, target), "H_10")
        assert target.records() == target.unresolved() and len(target.records()) == 1
        assert target.primary.read_bytes() == target.mirror.read_bytes() == before


@pytest.mark.parametrize("boundary", ["flock", "open"])
def test_settlement_lock_failure_revokes_authority(sample, monkeypatch, boundary):
    ledger, transport = sample.transport()
    dispatch(transport)
    eid, measured = transport.pending
    token = transport._settlement_token
    before = ledger.primary.read_bytes()
    assert measured["total_provider_tokens"] == 6500 and ledger._bound_measurements == {eid: digest(measured)}

    def interrupt(fd, operation):
        assert operation == live.fcntl.LOCK_EX
        raise KeyboardInterrupt("Interrupted ledger lock")

    def fail_open(path, flags):
        assert path == ledger.directory and flags & os.O_DIRECTORY
        raise OSError("Cannot open ledger directory")

    with monkeypatch.context() as patch:
        if boundary == "flock":
            patch.setattr(live.fcntl, "flock", interrupt)
            with pytest.raises(KeyboardInterrupt, match="Interrupted ledger lock"):
                ledger.finish(eid, "SETTLED_REJECTED", measured, settlement_token=token)
        else:
            # The same failure prevents reading the ledger to recover a receipt.
            patch.setattr(os, "open", fail_open)
            with pytest.raises(OSError, match="Cannot open ledger directory"):
                transport.settle("SETTLED_REJECTED")
            assert transport.pending is transport._settlement_token is transport.receipt is None
            with pytest.raises(JournalConflictError, match="No measured dispatch"):
                transport.settle("SETTLED_REJECTED")
        assert not ledger._active_tokens and not ledger._bound_measurements
        ledger.revoke_active(eid)
    _assert_settlement_retry_blocked(ledger, eid, measured, token, before)
    assert sample.count() == 1


def _direct_reservation(ledger):
    eid = live.uuid4().hex
    _, _, token = ledger._begin_handle(
        F1, "a", "F_00", live.live_prompt(F1, "fork_a", prove_only=True),
        live._wire(True)[1], clock=iter((10.0, 16.0)).__next__, execution_id=eid)
    return eid, token


@pytest.mark.parametrize("wall,reason", [(1.015, "precedes the dispatch deadline"), (5.014125, None),
                                         (6.0 + 2 * stats._WALL_TOLERANCE, "exceeds elapsed dispatch time")])
def test_bound_timeout_respects_dispatch_interval(sample, wall, reason):
    ledger, _ = sample.transport(per_call_timeout_seconds=5.0)
    eid, token = _direct_reservation(ledger)
    details, failure = live._measurement(events(), None, -9, True, True, set())
    assert isinstance(failure, TimeoutError)
    details.update(execution_id=eid, wall_seconds=wall)
    for wrong_token, changed in ((object(), details), (token, {}), (token, dict(details, execution_id="other"))):
        with pytest.raises(JournalConflictError):
            ledger.bind_measurement(eid, wrong_token, changed)
    assert not ledger._bound_measurements
    ledger.bind_measurement(eid, token, details)
    for repeated in (details, dict(details, wall_seconds=5.5)):
        with pytest.raises(JournalConflictError, match="already bound"):
            ledger.bind_measurement(eid, token, repeated)
    assert ledger._bound_measurements == {eid: digest(details)}
    if reason:
        with pytest.raises(JournalConflictError, match="matching transport evidence") as conflict:
            ledger.finish(eid, "SETTLED_TIMEOUT", details, settlement_token=token)
        assert reason in str(conflict.value.__cause__)
        assert ledger.unresolved() == ledger.records()
    else:
        receipt = ledger.finish(eid, "SETTLED_TIMEOUT", details, settlement_token=token)
        assert receipt["execution_id"] == eid and not ledger.unresolved()
    assert not ledger._active_tokens and not ledger._bound_measurements


def test_unbound_measurement_cannot_settle(sample):
    ledger, _ = sample.transport()
    eid, token = _direct_reservation(ledger)
    measured, _ = live._measurement(events(), None, 0, False, True, set())
    measured.update(execution_id=eid, wall_seconds=0.25)
    with pytest.raises(JournalConflictError, match="matching transport evidence"):
        ledger.finish(eid, "SETTLED_REJECTED", measured, settlement_token=token)
    assert not ledger._active_tokens and not ledger._bound_measurements
    with pytest.raises(JournalConflictError):
        ledger.bind_measurement(eid, token, measured)
    assert ledger.unresolved() == ledger.records()


@pytest.mark.parametrize("boundary", ["verification", "before_write", "after_write"])
def test_interrupted_direct_finish_consumes_bound_measurement(sample, monkeypatch, boundary):
    ledger, _ = sample.transport()
    eid, token = _direct_reservation(ledger)
    measured, _ = live._measurement(events(), None, 0, False, True, set())
    measured.update(execution_id=eid, wall_seconds=0.25)
    ledger.bind_measurement(eid, token, measured)
    append = ledger._append

    def interrupt(*args):
        if boundary == "after_write":
            append(*args)
        raise KeyboardInterrupt(boundary)

    if boundary == "verification":
        monkeypatch.setattr(live, "_verified_measurement", interrupt)
    else:
        monkeypatch.setattr(ledger, "_append", interrupt)
    with pytest.raises(KeyboardInterrupt, match=boundary):
        ledger.finish(eid, "SETTLED_REJECTED", measured, settlement_token=token)
    assert not ledger._active_tokens and not ledger._bound_measurements
    with pytest.raises(JournalConflictError):
        ledger.finish(eid, "SETTLED_REJECTED", measured, settlement_token=token)
    assert ledger.primary.read_bytes() == ledger.mirror.read_bytes()
    if boundary == "after_write":
        _, settled = ledger.records()
        assert not ledger.unresolved() and settled["total_provider_tokens"] == 6500
    else:
        assert len(ledger.records()) == 1 and ledger.records() == ledger.unresolved()


def test_finish_requires_exact_transport_evidence(sample):
    grant = sample.validate(sample.write())
    measured, _ = live._measurement(events(), None, 0, False, True, set())
    measured["wall_seconds"] = 0.25
    changes = (dict(raw_jsonl="!"), dict(raw_output="!"), dict(exit_code=False), dict(timed_out=0),
               dict(wall_seconds=0), dict(wall_seconds=601), dict(thread_id="substituted"),
               dict(operator_evidence="unmeasured"),
               dict(provider_usage=dict.fromkeys(USAGE, 0), total_provider_tokens=0, estimated_usd=0.0))
    cases = [("SETTLED_REJECTED", dict(measured, **change)) for change in changes]
    cases.extend(("SETTLED_REJECTED", {k: v for k, v in measured.items() if k != key}) for key in measured)
    for code, expired, status in ((0, False, "SETTLED_MALFORMED"), (0, False, "SETTLED_TIMEOUT"),
                                  (1, False, "SETTLED_COMMITTED"), (-9, True, "SETTLED_REJECTED")):
        details, _ = live._measurement(events(), None, code, expired, True, set())
        cases.append((status, dict(details, wall_seconds=5.0)))
    # Each invalid measurement has its own reservation so verification runs on every case.
    for index, (status, details) in enumerate(cases):
        ledger = live.MirroredLiveDispatchLedger(sample.directory / str(index), grant)
        eid, token = _direct_reservation(ledger)
        details["execution_id"] = eid
        ledger.bind_measurement(eid, token, details)
        with pytest.raises(JournalConflictError, match="matching transport evidence"):
            ledger.finish(eid, status, details, settlement_token=token)
        assert not ledger._active_tokens and not ledger._bound_measurements
        assert ledger.unresolved() == ledger.records()


def test_router_state_location():
    live._masked(live._ACCOUNTS / "_router_state" / "quota_cache.json")
    for path in (live._ACCOUNTS, live._ACCOUNTS / "offline", live._ACCOUNTS / "offline/quota_cache.json"):
        with pytest.raises(ValueError):
            live._masked(path)


def _quota_sample(used_pct=15, *, router=False, resets_at=QUOTA_RESET, **changes):
    entry = dict(limit_id="codex", ordinary_usage_allowed=True, fetched_at=_offline_epoch())
    if router:
        entry.update(alias="offline", primary_used_pct=used_pct, primary_resets_at=resets_at, primary_window_mins=10080)
        entry.update(changes)
        return dict(entries=dict(offline=entry))
    entry.update(account="offline", used_pct=used_pct, resets_at=resets_at,
                 window_slot="primary", window_duration_mins=10080)
    entry.update(changes)
    return entry


@pytest.mark.parametrize("router", [False, True])
def test_quota_timestamp_boundaries(sample, router):
    path = sample.directory / "quota.json"
    grant = sample.validate(sample.write(quota_cache_path=str(path), max_quota_age_seconds=300.0, **QUOTA_TERMS))

    def observe(fetched_at, reset=2000):
        snapshot = _quota_sample(12, router=router, resets_at=reset, fetched_at=fetched_at)
        path.write_text(json.dumps(snapshot))
        return live._quota(grant, now_epoch=1000)

    for stamp in (700, 999.5, 1005):
        reading = observe(stamp)
        assert reading.used_pct == 12 and reading.resets_at == 2000 and reading.fetched_at == stamp
        assert reading.account_id is None and reading.ordinary_usage_allowed is True
    for reset in (1000.1, "1970-01-01T00:16:41Z", "1970-01-01T01:16:41+01:00"):
        assert observe(1000, reset) == replace(reading, resets_at=reset, fetched_at=1000)
    for reset in (999.9, 1000, "1970-01-01T00:16:40Z", "1970-01-01T01:16:39+01:00", "invalid"):
        with pytest.raises(ValueError, match="quota reset"):
            observe(1000, reset)
    for fetched, reset in ((999.9, 1000), (999.9, "1970-01-01T00:16:40Z"), (1001, 1000.5)):
        with pytest.raises(ValueError, match="Expired quota reset window"):
            observe(fetched, reset)
    for stamp in (699.999, 1005.001, None, False, -1, 0, "1000", 10**400, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            observe(stamp)
    with pytest.raises(ValueError, match="quota reset window"):
        observe(1000, reset=None)
    with pytest.raises(LiveDispatchDisabledError):
        live.refresh_pinned_account_quota(grant)


def _quota_rpc(directory, result, *, case="ok", **pins):
    from io import BytesIO

    account = directory / "rpc" / "offline"
    account.mkdir(parents=True, exist_ok=True)
    (account / "auth.json").write_bytes(live._bytes(dict(tokens=dict(account_id="synthetic"))))
    home = str(directory if case == "wrong_home" else account)
    replies = [dict(id=1, result=dict(codexHome=home)), dict(method="account/rateLimits/updated", params={})]
    if case != "eof":
        replies.append(dict(id=2, error={"code": -1}) if case == "error" else dict(id=2, result=result))
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb") as stdout:
        with os.fdopen(write_fd, "wb") as stream:
            stream.writelines(live._bytes(row) + b"\n" for row in replies)
        process = SimpleNamespace(stdin=BytesIO(), stdout=stdout)
        before = _offline_epoch()
        snapshot = live._read_weekly_quota(process, account, **pins)
        assert before <= snapshot["fetched_at"] <= _offline_epoch()
        requests = [json.loads(row) for row in process.stdin.getvalue().splitlines()]
        assert [r["method"] for r in requests] == ["initialize", "initialized", "account/rateLimits/read"]
        return snapshot


def _quota_rpc_result():
    window = dict(usedPercent=15, resetsAt=QUOTA_RESET, windowDurationMins=10080)
    return dict(accountId="synthetic", rateLimits=dict(limitId="codex", primary=window, secondary=None))


@pytest.mark.parametrize("case", ["ok", "wrong_home", "wrong_account", "missing_id",
                                  "missing_window", "expired", "error", "eof"])
def test_read_only_quota_rpc(tmp_path, case):
    result = _quota_rpc_result()
    if case == "missing_id":
        result.pop("accountId")
    elif case == "wrong_account":
        result["accountId"] = "other"
    elif case in ("missing_window", "expired"):
        result["rateLimits"]["primary"]["resetsAt"] = None if case == "missing_window" else 1000
    if case == "ok":
        snapshot = _quota_rpc(tmp_path, result)
        assert snapshot == _quota_sample(account_id="synthetic", ordinary_usage_allowed=None,
                                         fetched_at=snapshot["fetched_at"])
    else:
        with pytest.raises(ValueError, match="quota|Quota"):
            _quota_rpc(tmp_path, result, case=case)


def test_quota_rpc_selects_pinned_bucket(tmp_path):
    result = _quota_rpc_result()
    bucket = dict(limitId="project", primary=dict(result["rateLimits"]["primary"], usedPercent=41))
    result["rateLimits"]["spendControlReached"] = True
    result["rateLimitsByLimitId"] = dict(codex=result["rateLimits"], project=bucket)
    for inner_id in ("project", None):
        bucket["limitId"] = inner_id
        snapshot = _quota_rpc(tmp_path, result, limit_id="project", window_duration_mins=10080)
        assert snapshot["limit_id"] == "project" and snapshot["used_pct"] == 41
        assert snapshot["ordinary_usage_allowed"] is None


def _dual_quota_result():
    result = _quota_rpc_result()
    result["ordinaryUsageAllowed"] = True
    legacy = result["rateLimits"]
    legacy.update(spendControlReached=False, rateLimitReachedType=None)
    result["rateLimitsByLimitId"] = {"codex": dict(legacy)}
    return result


def test_quota_rpc_unidentified_legacy_view(tmp_path):
    result = _dual_quota_result()
    result["rateLimits"].update(limitId=None, spendControlReached=True)
    assert _quota_rpc(tmp_path, result)["ordinary_usage_allowed"] is False
    result["rateLimitsByLimitId"]["project"] = dict(result["rateLimits"], limitId="project")
    assert _quota_rpc(tmp_path, result)["ordinary_usage_allowed"] is True


@pytest.mark.parametrize("field,value", [
    ("spendControlReached", 0), ("rateLimitReachedType", " "), ("rateLimitReachedType", "x" * 129),
])
def test_quota_rpc_validates_matching_legacy_even_after_denial(tmp_path, field, value):
    result = _dual_quota_result()
    result["rateLimitsByLimitId"]["codex"]["spendControlReached"] = True
    result["rateLimits"][field] = value
    with pytest.raises(ValueError, match="Invalid quota usage permission"):
        _quota_rpc(tmp_path, result)


@pytest.mark.parametrize("case", [
    "missing_duration", "short", "daily", "float", "dual", "bad_slot", "bad_pct",
    "missing_id", "wrong_id", "bad_map", "missing_bucket", "bad_bucket", "wrong_bucket",
    "conflicting_slot", "conflicting_pct", "conflicting_reset", "bad_ordinary", "bad_spend", "bad_reached",
])
def test_quota_rpc_rejects_invalid_evidence(tmp_path, case):
    result = _quota_rpc_result()
    bucket = result["rateLimits"]
    window = bucket["primary"]
    if case == "missing_duration":
        del window["windowDurationMins"]
    elif case in ("short", "daily", "float"):
        window["windowDurationMins"] = {"short": 300, "daily": 1440, "float": 10080.0}[case]
    elif case in ("dual", "bad_slot"):
        bucket["secondary"] = window if case == "dual" else []
    elif case == "bad_pct":
        window["usedPercent"] = True
    elif case == "missing_id":
        del bucket["limitId"]
    elif case == "wrong_id":
        bucket["limitId"] = "other"
    elif case == "bad_map":
        result["rateLimitsByLimitId"] = []
    elif case == "missing_bucket":
        result["rateLimitsByLimitId"] = {"other": bucket}
    elif case == "bad_bucket":
        result["rateLimitsByLimitId"] = {"codex": None}
    elif case == "wrong_bucket":
        result["rateLimitsByLimitId"] = {"codex": dict(bucket, limitId="other")}
    elif case.startswith("conflicting"):
        result["rateLimitsByLimitId"] = {"codex": deepcopy(bucket)}
        if case == "conflicting_slot":
            bucket.update(primary=None, secondary=window)
        elif case == "conflicting_pct":
            window["usedPercent"] += 1
        else:
            window["resetsAt"] += 1
    elif case == "bad_ordinary":
        result["ordinaryUsageAllowed"] = 1
    elif case == "bad_spend":
        bucket["spendControlReached"] = 0
    elif case == "bad_reached":
        bucket["rateLimitReachedType"] = " "
    with pytest.raises(ValueError):
        _quota_rpc(tmp_path, result)


@pytest.mark.parametrize("source", ["account_id", "id_token", "access_token"])
@pytest.mark.parametrize("router", [False, True])
def test_quota_matches_underlying_account(sample, monkeypatch, source, router):
    path = sample.directory / "quota.json"
    grant = sample.validate(sample.write(quota_cache_path=str(path), max_quota_age_seconds=120, **QUOTA_TERMS))
    monkeypatch.setattr(live, "_ACCOUNTS", sample.directory)
    grant = replace(grant, local_stub=False)
    claims = {"https://api.openai.com/auth": {"chatgpt_account_id": "A"}}
    segment = base64.urlsafe_b64encode(live._bytes(claims)).decode().rstrip("=")
    tokens = {source: "A" if source == "account_id" else f"header.{segment}.signature"}
    auth = sample.account / "auth.json"
    auth.write_bytes(live._bytes(dict(tokens=tokens)))
    snapshot = _quota_sample(router=router)
    entry = snapshot["entries"]["offline"] if router else snapshot
    for fields in ({}, {"account_id": None}, {"account_id": " "}, {"account_id": 1}, {"account_id": "B"}):
        entry.update(fields)
        path.write_bytes(live._bytes(snapshot))
        with pytest.raises(ValueError, match="quota account"):
            live._quota(grant)
    entry["account_id"] = "A"
    path.write_bytes(live._bytes(snapshot))
    observation = live._quota(grant)
    assert observation.account_id == "A" and observation.fetched_at == entry["fetched_at"]
    assert observation.used_pct == 15 and observation.resets_at == QUOTA_RESET
    auth.write_bytes(live._bytes(dict(tokens={})))
    with pytest.raises(ValueError, match="quota account"):
        live._quota(grant)


def _tracked_transport(sample, refresher):
    grant = sample.validate(sample.write(quota_cache_path=str(sample.directory / "quota.json"),
                                         max_quota_age_seconds=120.0, **QUOTA_TERMS))
    ledger = live.MirroredLiveDispatchLedger(sample.directory / "ledger", grant, quota_refresher=refresher)
    return ledger, live.M2BLiveTransport(grant, ledger)


@pytest.mark.parametrize("source", ["rpc", "router"])
@pytest.mark.parametrize("slot,weekly,short", [
    ("secondary", (80, 86), (15, 15)),
    ("primary", (15, 18), (10, 90)),
])
def test_weekly_quota_independent_of_five_hour_window(sample, source, slot, weekly, short):
    readings = iter(zip(weekly, short, strict=True))
    other = "secondary" if slot == "primary" else "primary"

    def refresh(grant):
        used, short_used = next(readings)
        if source == "rpc":
            bucket = dict(limitId="codex", spendControlReached=False, rateLimitReachedType=None)
            bucket[slot] = dict(usedPercent=used, windowDurationMins=10080, resetsAt=QUOTA_RESET)
            bucket[other] = dict(usedPercent=short_used, windowDurationMins=300, resetsAt=QUOTA_RESET - 3600)
            result = dict(accountId="synthetic", ordinaryUsageAllowed=True, rateLimits=bucket,
                          rateLimitsByLimitId=dict(codex=bucket))
            snapshot = _quota_rpc(sample.directory, result)
        else:
            snapshot = _quota_sample(router=True, account_id="synthetic")
            entry = snapshot["entries"]["offline"]
            for key, pct, mins, reset in ((slot, used, 10080, QUOTA_RESET),
                                          (other, short_used, 300, QUOTA_RESET - 3600)):
                entry.update({f"{key}_used_pct": pct, f"{key}_window_mins": mins, f"{key}_resets_at": reset})
        Path(grant.quota_cache_path).write_bytes(live._bytes(snapshot))

    ledger, transport = _tracked_transport(sample, refresh)
    assert ledger.grant.max_quota_pct_cap == 5
    dispatch(transport)
    if weekly[1] - weekly[0] > 5:
        with pytest.raises(JournalConflictError, match="Quota ceiling"):
            transport.settle("SETTLED_REJECTED")
    else:
        assert transport.settle("SETTLED_REJECTED")["protocol_error"] is None
    first, last = ledger.records()
    assert (first["quota_used_pct"], last["post_quota_used_pct"]) == weekly
    for record, prefix in ((first, "quota_"), (last, "post_quota_")):
        assert record[prefix + "limit_id"] == "codex" and record[prefix + "window_slot"] == slot
        assert record[prefix + "window_duration_mins"] == 10080 and record[prefix + "resets_at"] == QUOTA_RESET
        assert record[prefix + "account_id"] == "synthetic" and record[prefix + "ordinary_usage_allowed"] is True
    assert last["provider_usage"] == USAGE and ledger.primary.read_bytes() == ledger.mirror.read_bytes()


@pytest.mark.parametrize("signal,value", [
    ("ordinaryUsageAllowed", False), ("spendControlReached", True), ("rateLimitReachedType", "rate_limit_reached"),
])
@pytest.mark.parametrize("postflight", [False, True])
def test_quota_explicit_denial_stops_included_usage(sample, signal, value, postflight):
    result = dict(_quota_rpc_result(), ordinaryUsageAllowed=True)
    target = result if signal == "ordinaryUsageAllowed" else result["rateLimits"]
    target[signal] = value
    _check_quota_denial(sample, result, postflight)


@pytest.mark.parametrize("view", ["legacy", "keyed"])
@pytest.mark.parametrize("signal,value", [
    ("spendControlReached", True), ("rateLimitReachedType", "rate_limit_reached"),
])
@pytest.mark.parametrize("postflight", [False, True])
def test_conflicting_quota_denial(sample, stages, view, signal, value, postflight):
    result = _dual_quota_result()
    target = result["rateLimits"] if view == "legacy" else result["rateLimitsByLimitId"]["codex"]
    target[signal] = value
    snapshot = _quota_rpc(sample.directory, result)
    assert snapshot["ordinary_usage_allowed"] is False
    _check_quota_denial(sample, result, postflight)

    campaign = _synthetic_smoke(stages, quota_cache_path=str(sample.directory / "quota.json"), **QUOTA_TERMS)
    _supply_quota_readings(campaign)
    prefix = "post_quota_" if postflight else "quota_"
    campaign["ledger"][1 if postflight else 0][prefix + "ordinary_usage_allowed"] = snapshot["ordinary_usage_allowed"]
    _refresh_receipts(campaign)
    with pytest.raises(ValueError, match="Invalid ordinary quota usage permission"):
        live._replay_ledger(campaign, (SMOKE,))


def _check_quota_denial(sample, denial, postflight):
    allowed = dict(_quota_rpc_result(), ordinaryUsageAllowed=True)
    readings = iter([allowed, denial] if postflight else [denial])

    def refresh(grant):
        snapshot = _quota_rpc(sample.directory, next(readings))
        Path(grant.quota_cache_path).write_bytes(live._bytes(snapshot))

    ledger, transport = _tracked_transport(sample, refresh)
    if not postflight:
        with pytest.raises(JournalConflictError, match="Ordinary included usage is disallowed"):
            dispatch(transport)
        assert ledger.records() == [] and sample.count() == 0
        return
    dispatch(transport)
    with pytest.raises(JournalConflictError, match="Ordinary included usage disallowed after settlement"):
        transport.settle("SETTLED_REJECTED")
    first, last = ledger.records()
    assert first["quota_ordinary_usage_allowed"] is True and last["post_quota_ordinary_usage_allowed"] is False
    assert last["provider_usage"] == USAGE and last["total_provider_tokens"] == 6500
    assert last["estimated_usd"] == live._usage(USAGE)["estimated_usd"]
    assert ledger.primary.read_bytes() == ledger.mirror.read_bytes() and transport.receipt == {**first, **last}
    with pytest.raises(JournalConflictError, match="protocol violation"):
        dispatch(transport, "H_10")
    assert sample.count() == 1 and len(ledger.records()) == 2


@pytest.mark.parametrize("postflight", [False, True])
def test_quota_window_slot_switch_stops_dispatch(sample, postflight):
    ledger, transport = _tracked_transport(sample, None)
    path = Path(ledger.grant.quota_cache_path)
    path.write_bytes(live._bytes(_quota_sample()))
    dispatch(transport)
    if not postflight:
        transport.settle("SETTLED_REJECTED")
    path.write_bytes(live._bytes(_quota_sample(window_slot="secondary")))
    with pytest.raises(JournalConflictError, match="window change"):
        if postflight:
            transport.settle("SETTLED_REJECTED")
        else:
            dispatch(transport, "H_10")
    first, last = ledger.records()
    assert first["quota_window_slot"] == "primary"
    assert last["post_quota_window_slot"] == ("secondary" if postflight else "primary")
    assert last["provider_usage"] == USAGE and sample.count() == 1
    assert ledger.primary.read_bytes() == ledger.mirror.read_bytes()


def _observation_times(monkeypatch, *instants):
    times = iter(instants)
    monkeypatch.setattr(live, "datetime", SimpleNamespace(
        now=lambda tz: next(times, instants[-1]), fromisoformat=datetime.fromisoformat))


@pytest.mark.parametrize("postflight", [False, True])
def test_cached_quota_expires_at_observation(sample, monkeypatch, postflight):
    ledger, transport = _tracked_transport(sample, None)
    reset = 1800000000
    fetched = datetime.fromtimestamp(reset - 0.1, timezone.utc)
    expired = datetime.fromtimestamp(reset + 0.1, timezone.utc)
    Path(ledger.grant.quota_cache_path).write_bytes(live._bytes(
        _quota_sample(resets_at=reset, fetched_at=fetched.timestamp())))
    if postflight:
        _observation_times(monkeypatch, fetched, expired)
        dispatch(transport)
        with pytest.raises(JournalConflictError, match="Missing or stale post-settlement quota"):
            transport.settle("SETTLED_REJECTED")
        first, last = ledger.records()
        assert first["quota_resets_at"] == reset and last["total_provider_tokens"] == 6500
        assert last["protocol_error"] == "Missing or stale post-settlement quota"
        with pytest.raises(JournalConflictError, match="protocol violation"):
            dispatch(transport, "H_10")
        assert sample.count() == 1
    else:
        _observation_times(monkeypatch, expired)
        with pytest.raises(JournalConflictError, match="Missing or stale pre-dispatch quota") as conflict:
            dispatch(transport)
        assert str(conflict.value.__cause__) == "Expired quota reset window"
        assert ledger.records() == [] and sample.count() == 0
    assert ledger.primary.read_bytes() == ledger.mirror.read_bytes()


@pytest.mark.parametrize("tracked", [False, True])
def test_reversed_settlement_utc_preserves_debit_and_stops_dispatch(sample, monkeypatch, tracked):
    start = datetime.fromisoformat("2026-12-18T20:14:59.251698+00:00")
    finish = datetime.fromisoformat("2026-12-18T20:14:59.229048+00:00")
    _observation_times(monkeypatch, start, finish)
    stamps = iter((finish.timestamp() - 0.1, finish.timestamp()))

    def refresh(grant):
        Path(grant.quota_cache_path).write_bytes(live._bytes(
            _quota_sample(resets_at=start.timestamp() + 300, fetched_at=next(stamps))))

    ledger, transport = _tracked_transport(sample, refresh) if tracked else sample.transport()
    dispatch(transport)
    with pytest.raises(JournalConflictError, match="Settlement UTC precedes dispatch start"):
        transport.settle("SETTLED_REJECTED")
    first, last = ledger.records()
    assert first["started_utc"] == start.isoformat() and last["finished_utc"] == finish.isoformat()
    if tracked:
        assert first["quota_fetched_at"] < last["post_quota_fetched_at"]
    assert last["protocol_error"] == "Settlement UTC precedes dispatch start"
    assert last["total_provider_tokens"] == 6500 and last["provider_usage"] == USAGE
    assert transport.receipt == {**first, **last} and not ledger.unresolved()
    assert not ledger._active_tokens and not ledger._bound_measurements
    assert transport.pending is transport._settlement_token is None
    reopened = live.MirroredLiveDispatchLedger(ledger.directory, ledger.grant)
    for target in (transport, live.M2BLiveTransport(ledger.grant, reopened)):
        with pytest.raises(JournalConflictError, match="protocol violation"):
            dispatch(target, "H_10")
    assert reopened.records() == [first, last] and sample.count() == 1
    assert ledger.primary.read_bytes() == ledger.mirror.read_bytes()


@pytest.mark.parametrize("failure", ["missing", "stale", "future", "read_error", "expired", "equal", "iso_expired",
                                     "wrong_limit", "wrong_duration"])
@pytest.mark.parametrize("postflight", [False, True])
def test_quota_refresh_failure(sample, failure, postflight):
    observations = []

    def refresh(grant):
        path = Path(grant.quota_cache_path)
        stamp = _offline_epoch()
        reset = QUOTA_RESET
        changes = {}
        if observations or not postflight:
            if failure == "missing":
                path.unlink(missing_ok=True)
                return
            if failure == "read_error":
                raise TimeoutError("Quota read timed out")
            if failure == "iso_expired":
                reset = datetime.fromtimestamp(stamp - 1, timezone.utc).isoformat()
            elif failure in ("expired", "equal"):
                reset = stamp - (failure == "expired")
            elif failure == "wrong_limit":
                changes["limit_id"] = "other"
            elif failure == "wrong_duration":
                changes["window_duration_mins"] = 300
            else:
                stamp += -121 if failure == "stale" else 10
        observations.append(stamp)
        path.write_bytes(live._bytes(_quota_sample(resets_at=reset, fetched_at=stamp, **changes)))

    ledger, transport = _tracked_transport(sample, refresh)
    if not postflight:
        with pytest.raises(JournalConflictError, match="Missing or stale pre-dispatch quota"):
            dispatch(transport)
        assert ledger.records() == [] and sample.count() == 0
    else:
        dispatch(transport)
        with pytest.raises(JournalConflictError, match="Missing or stale post-settlement quota"):
            transport.settle("SETTLED_REJECTED")
        first, last = ledger.records()
        assert first["quota_fetched_at"] == observations[0]
        assert last["protocol_error"] == "Missing or stale post-settlement quota"
        assert last["provider_usage"] == USAGE and last["total_provider_tokens"] == 6500
        assert last["post_quota_fetched_at"] is last["post_quota_used_pct"] is None
        assert transport.receipt == {**first, **last} and not ledger._active_tokens
        reopened = live.MirroredLiveDispatchLedger(ledger.directory, ledger.grant)
        for target in (transport, live.M2BLiveTransport(ledger.grant, reopened)):
            with pytest.raises(JournalConflictError, match="protocol violation"):
                dispatch(target, "H_10")
        assert len(ledger.records()) == 2 and sample.count() == 1
    assert ledger.primary.read_bytes() == ledger.mirror.read_bytes()


@pytest.mark.parametrize("arm", ["H_10", FORMAL])
@pytest.mark.parametrize("mode", ["normal", "malformed"])
def test_delayed_quota_refresh_counted_once(sample, monkeypatch, arm, mode):
    from hegel_machine.cognition import m14_tx_manager

    sample.configure(mode)
    prepared = _prepared_cell(arm)
    monotonic = live.monotonic
    delay = 0.0

    def clock():
        return monotonic() + delay

    def refresh(grant):
        nonlocal delay
        delay += 3.0
        Path(grant.quota_cache_path).write_bytes(live._bytes(_quota_sample()))

    monkeypatch.setattr(live, "monotonic", clock)
    monkeypatch.setattr(m14_tx_manager, "monotonic", clock)
    ledger, transport = _tracked_transport(sample, refresh)
    row = live._cell(F1, arm, prepared, transport, _local_request, sample.directory / "cell")
    row = json.loads(live._bytes(row))  # Match the coordinator's verifier round trip.
    receipt, = row["provider_receipts"]
    assert delay == 6.0 and receipt["wall_seconds"] >= 3.0 and receipt["post_quota_wall_seconds"] >= 3.0
    assert row["wall_seconds"] >= receipt["wall_seconds"] + receipt["post_quota_wall_seconds"]
    _, _, post, _ = live._validate_row(row, receipt, ledger.grant.live_provider_token_cap)
    assert post >= receipt["post_quota_wall_seconds"]


def test_quota_refresh_equal_percent_and_order(sample):
    start = _offline_epoch() - 10
    stamps = iter([start, start + 1, start, start + 3, start + 2])

    def refresh(grant):
        Path(grant.quota_cache_path).write_bytes(live._bytes(_quota_sample(fetched_at=next(stamps))))

    ledger, transport = _tracked_transport(sample, refresh)
    dispatch(transport)
    settled = transport.settle("SETTLED_REJECTED")
    assert settled["quota_fetched_at"] == start < settled["post_quota_fetched_at"] == start + 1
    assert settled["quota_used_pct"] == settled["post_quota_used_pct"] == 15
    with pytest.raises(JournalConflictError, match="moved backwards"):
        dispatch(transport, "H_10")
    assert sample.count() == 1
    dispatch(transport, "H_10")
    with pytest.raises(JournalConflictError, match="moved backwards"):
        transport.settle("SETTLED_REJECTED")
    assert len(ledger.records()) == 4 and ledger.records()[-1]["provider_usage"] == USAGE


@pytest.mark.parametrize("snapshot", [
    {"used_pct": 15}, _quota_sample(account="another"), _quota_sample(None), _quota_sample(unexpected=1),
    _quota_sample(resets_at=1000), _quota_sample(account_id=""), _quota_sample(router=True, account_id=None),
    {"entries": None}, {"entries": {"another": {"primary_used_pct": 12}}},
    {"entries": {"offline": None}}, {"entries": {"offline": {}}},
    _quota_sample(router=True, alias="another"), _quota_sample(router=True, error="missing measurement"),
    dict(_quota_sample(router=True), account="offline", used_pct=12),
    *(_quota_sample(used, router=True) for used in (None, True, -1, 101, "15")),
    _quota_sample(window_slot=None), _quota_sample(window_slot="weekly"),
    _quota_sample(router=True, secondary_window_mins=10080, secondary_used_pct=30, secondary_resets_at=QUOTA_RESET),
])
def test_invalid_quota_snapshot(sample, snapshot):
    quota = sample.directory / "quota_cache.json"
    quota.write_text(json.dumps(snapshot))
    with pytest.raises(ValueError):
        sample.validate(sample.write(quota_cache_path=str(quota), **QUOTA_TERMS))
    assert sample.count() == 0


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("field,value", [
    ("limit_id", None), ("limit_id", "other"), ("duration", None), ("duration", 300), ("duration", 1440),
    ("duration", 10080.0), ("duration", "10080"), ("ordinary_usage_allowed", 1), ("ordinary_usage_allowed", "true"),
])
def test_quota_snapshot_requires_pinned_weekly_window(sample, router, field, value):
    ledger, transport = _tracked_transport(sample, None)
    snapshot = _quota_sample(router=router)
    entry = snapshot["entries"]["offline"] if router else snapshot
    if field == "duration":
        field = "primary_window_mins" if router else "window_duration_mins"
    if value is None:
        del entry[field]
    else:
        entry[field] = value
    Path(ledger.grant.quota_cache_path).write_bytes(live._bytes(snapshot))
    with pytest.raises(JournalConflictError, match="Missing or stale pre-dispatch quota"):
        dispatch(transport)
    assert sample.count() == 0 and ledger.records() == []


@pytest.mark.parametrize("router", [False, True])
def test_quota_account_change_between_families(sample, router):
    account_id = "A"

    def refresh(grant):
        snapshot = _quota_sample(router=router, account_id=account_id)
        Path(grant.quota_cache_path).write_bytes(live._bytes(snapshot))

    ledger, transport = _tracked_transport(sample, refresh)
    for fid, arm in product((F1, F2), live.M2B_LIVE_ARMS):
        side = stats._ORIENTATION[fid]
        key = stats._expected_decision(stats._inventory()[fid], arm, side)["selected"]
        prompt = live.live_prompt(fid, key, prove_only=arm in stats._PROVE_ONLY)
        if fid == F2:
            account_id = "B"
            with pytest.raises(JournalConflictError, match="Quota account changed"):
                transport.dispatch(fid, side, arm, prompt)
            break
        transport.dispatch(fid, side, arm, prompt)
        receipt = transport.settle("SETTLED_REJECTED")
        assert receipt["quota_account_id"] == receipt["post_quota_account_id"] == "A"
    assert sample.count() == 5 and len(ledger.records()) == 10


@pytest.mark.parametrize("change", [{"account_id": "B"}, {}])
def test_quota_account_change_after_dispatch_retains_debit(sample, change):
    identities = iter([{"account_id": "A"}, change])

    def refresh(grant):
        Path(grant.quota_cache_path).write_bytes(live._bytes(_quota_sample(**next(identities))))

    ledger, transport = _tracked_transport(sample, refresh)
    dispatch(transport)
    with pytest.raises(JournalConflictError, match="Quota account changed"):
        transport.settle("SETTLED_REJECTED")
    first, last = ledger.records()
    assert first["quota_account_id"] == "A" and last["post_quota_account_id"] == change.get("account_id")
    assert last["total_provider_tokens"] == 6500 and last["protocol_error"]
    with pytest.raises(JournalConflictError, match="protocol violation"):
        dispatch(transport, "H_10")
    assert sample.count() == 1


def test_fractional_quota_ceiling_stops_next_dispatch(sample):
    path = sample.directory / "quota.json"
    ledger, transport = sample.transport(quota_cache_path=str(path), max_quota_age_seconds=120,
                                         max_quota_pct_cap=0.1, **QUOTA_TERMS)
    snapshot = _quota_sample(15.0, account_id="A")
    path.write_bytes(live._bytes(snapshot))
    dispatch(transport)
    path.write_bytes(live._bytes(dict(snapshot, used_pct=15.1, fetched_at=_offline_epoch())))
    assert transport.settle("SETTLED_REJECTED")["post_quota_used_pct"] == 15.1
    with pytest.raises(JournalConflictError, match="Quota ceiling"):
        dispatch(transport, "H_10")
    assert sample.count() == 1 and len(ledger.records()) == 2


def test_quota_integer_range(sample):
    quota = sample.directory / "quota_cache.json"
    quota.write_text(json.dumps(_quota_sample(0)))
    grant = sample.validate(sample.write(quota_cache_path=str(quota), **QUOTA_TERMS))
    quota.write_text(json.dumps(_quota_sample(10**400)))
    with pytest.raises(ValueError, match="Invalid quota snapshot"):
        live._quota(grant)


@pytest.mark.parametrize("resource", ["quota", "router"])
def test_next_dispatch_within_limits(sample, resource):
    quota = sample.directory / "quota_cache.json"

    def record_quota(used):
        snapshot = _quota_sample(used, router=resource == "router")
        if resource == "router":
            snapshot["entries"]["offline"].update(error=None, secondary_used_pct=0, secondary_window_mins=300)
            snapshot["generations"] = {}
        quota.write_text(json.dumps(snapshot))

    record_quota(15)
    ledger, transport = sample.transport(quota_cache_path=str(quota), **QUOTA_TERMS)
    dispatch(transport)
    transport.settle("SETTLED_REJECTED")
    assert ledger.records()[0]["quota_used_pct"] == ledger.records()[1]["post_quota_used_pct"] == 15
    record_quota(20)
    with pytest.raises(JournalConflictError, match="Quota ceiling"):
        dispatch(transport, "H_10")
    assert sample.count() == 1 and len(ledger.records()) == 2


@pytest.mark.parametrize("router", [False, True])
def test_quota_rollback_and_reset_block_dispatch(sample, router):
    quota = sample.directory / "quota_cache.json"
    fetched = _offline_epoch()

    def observe(used, reset):
        snapshot = _quota_sample(used, router=router, resets_at=reset, fetched_at=fetched)
        quota.write_text(json.dumps(snapshot))

    observe(15, QUOTA_RESET)
    ledger, transport = sample.transport(quota_cache_path=str(quota), **QUOTA_TERMS)
    reading = live._quota(ledger.grant)
    assert reading.used_pct == 15 and reading.resets_at == QUOTA_RESET
    assert reading.fetched_at == fetched and reading.account_id is None
    dispatch(transport)
    observe(20, QUOTA_RESET)
    transport.settle("SETTLED_REJECTED")
    first, last = ledger.records()
    assert first["quota_used_pct"] == 15 and last["post_quota_used_pct"] == 20
    assert first["quota_resets_at"] == last["post_quota_resets_at"] == QUOTA_RESET
    for used, reset in ((15, QUOTA_RESET), (15, QUOTA_RESET + 1), (20, QUOTA_RESET)):
        observe(used, reset)
        with pytest.raises(JournalConflictError, match="Quota ceiling"):
            dispatch(transport, "H_10")
    assert sample.count() == 1 and len(ledger.records()) == 2


@pytest.mark.parametrize("post,reset", [(16, QUOTA_RESET), (18, QUOTA_RESET + 1), (18, None)])
def test_post_quota_continuity_retains_debit(sample, post, reset):
    quota = sample.directory / "quota.json"
    fetched = _offline_epoch()

    def observe(used, window=QUOTA_RESET):
        quota.write_text(json.dumps(_quota_sample(used, resets_at=window, fetched_at=fetched)))

    observe(15)
    ledger, transport = sample.transport(quota_cache_path=str(quota), **QUOTA_TERMS)
    dispatch(transport)
    observe(16)
    transport.settle("SETTLED_REJECTED")
    observe(17, QUOTA_RESET + 1)
    with pytest.raises(JournalConflictError, match="window change"):
        dispatch(transport, "H_10")
    observe(17)
    dispatch(transport, "H_10")
    observe(post, reset)
    message = "Quota ceiling" if reset is not None else "Missing or stale post-settlement quota"
    with pytest.raises(JournalConflictError, match=message):
        transport.settle("SETTLED_REJECTED")
    last = ledger.records()[-1]
    assert last["provider_usage"] == USAGE and last["post_quota_used_pct"] == (post if reset is not None else None)
    assert last["post_quota_resets_at"] == reset and last["protocol_error"]


def test_first_call_requires_usd_reserve(sample, monkeypatch):
    ledger, transport = sample.transport(max_usd_cap=1e-8)
    monkeypatch.setattr(live, "_execute", lambda *args: pytest.fail("Unfunded dispatch"))
    with pytest.raises(JournalConflictError, match="USD ceiling"):
        dispatch(transport)
    assert sample.count() == 0 and ledger.records() == []


_USD_USAGE = {
    4096: dict(input_tokens=1100, output_tokens=2000),
    # Keep the smoke journals' 6,500 tokens per call when repricing the replay cases.
    32768: dict(input_tokens=5897, cached_input_tokens=30, output_tokens=603),
    131072: dict(input_tokens=5197, cached_input_tokens=70, output_tokens=1303),
}
_USD_BOUNDARIES = [
    # Nine debits plus the next reserve cost exactly $2.82 or $9.03.
    (32768, 2.819999, 0.09488, 9),
    (32768, 2.820000, 0.09488, 10),
    (32768, 2.820001, 0.09488, 10),
    (131072, 9.03, 0.12952, 10),
]


@pytest.mark.parametrize("tokens,cap,price,expected_calls", [(4096, 1.30, 0.131, 9), *_USD_BOUNDARIES])
def test_tenth_call_requires_usd_reserve(sample, monkeypatch, tokens, cap, price, expected_calls):
    ledger, transport = sample.transport(max_usd_cap=cap, live_provider_token_cap=tokens)
    calls = []

    def execute(argv, env, prompt, timeout):
        calls.append(prompt)
        assert len(calls) <= expected_calls
        answer = REPAIR if prompt.startswith(live.LIVE_REPAIR_FRAMING_PREFIX) else PROOF
        return events(thread=str(len(calls)), usage=_USD_USAGE[tokens], message=json.dumps(answer)), 0, False

    monkeypatch.setattr(live, "_execute", execute)
    for index, (fid, arm) in enumerate(product((F1, F2), live.M2B_LIVE_ARMS), start=1):
        side = stats._ORIENTATION[fid]
        key = stats._expected_decision(stats._inventory()[fid], arm, side)["selected"]
        prompt = live.live_prompt(fid, key, prove_only=arm in stats._PROVE_ONLY)
        if index > expected_calls:
            with pytest.raises(JournalConflictError, match="USD ceiling"):
                transport.dispatch(fid, side, arm, prompt)
        else:
            transport.dispatch(fid, side, arm, prompt)
            transport.settle("SETTLED_REJECTED")
    assert len(calls) == expected_calls and len(ledger.records()) == 2 * expected_calls
    assert [r["estimated_usd"] for r in ledger.records()[1::2]] == [price] * expected_calls


@pytest.mark.parametrize("resource", ["USD", "Quota"])
def test_settlement_breach_preserves_debit(sample, monkeypatch, resource):
    quota = sample.directory / "quota.json"
    quota.write_text(json.dumps(_quota_sample(12)))
    ledger, transport = sample.transport(quota_cache_path=str(quota), live_provider_token_cap=6500,
                                         max_usd_cap=0.39, **QUOTA_TERMS)
    usage = dict(input_tokens=1, output_tokens=6500) if resource == "USD" else USAGE
    monkeypatch.setattr(live, "_execute", lambda *args: (events(usage=usage), 0, False))
    dispatch(transport)
    post = 12 if resource == "USD" else 17.01
    quota.write_text(json.dumps(_quota_sample(post)))
    with pytest.raises(JournalConflictError, match=resource + " ceiling"):
        transport.settle("SETTLED_REJECTED")
    start, end = ledger.records()
    assert start["quota_used_pct"] == 12 and end["post_quota_used_pct"] == post
    assert end["estimated_usd"] == live._usage(usage)["estimated_usd"]
    assert resource + " ceiling" in end["protocol_error"]
    with pytest.raises(JournalConflictError):
        dispatch(transport, "H_10")


@pytest.mark.parametrize("copies_written", [1, 2])
def test_interrupted_mirrored_reservation(sample, monkeypatch, copies_written):
    ledger, transport = sample.transport()
    sync = os.fsync
    writes = 0

    def interrupt(fd):
        nonlocal writes
        sync(fd)
        if os.readlink(f"/proc/self/fd/{fd}") in (str(ledger.primary), str(ledger.mirror)):
            writes += 1
            if writes == copies_written:
                raise KeyboardInterrupt("during mirrored reservation")

    monkeypatch.setattr(os, "fsync", interrupt)
    with pytest.raises(KeyboardInterrupt, match="during mirrored reservation"):
        dispatch(transport)
    assert not ledger._active_tokens and not ledger._bound_measurements
    reopened = live.MirroredLiveDispatchLedger(ledger.directory, ledger.grant)
    outstanding, = reopened.unresolved()
    assert outstanding["settlement_status"] == "DISPATCHED"
    assert ledger.primary.read_bytes() == ledger.mirror.read_bytes()
    with pytest.raises(JournalConflictError, match="UNRESOLVED"):
        dispatch(live.M2BLiveTransport(ledger.grant, reopened), "H_10")
    assert sample.count() == 0


@pytest.mark.parametrize("copies_written", [1, 2])
def test_interrupted_mirrored_settlement(sample, monkeypatch, copies_written):
    ledger, transport = sample.transport()
    dispatch(transport)
    reserved = ledger.primary.read_bytes()
    sync = os.fsync
    writes = 0

    def interrupt(fd):
        nonlocal writes
        sync(fd)
        writes += 1
        if writes == copies_written:
            raise KeyboardInterrupt("during mirrored settlement")

    monkeypatch.setattr(os, "fsync", interrupt)
    with pytest.raises(KeyboardInterrupt, match="during mirrored settlement"):
        transport.settle("SETTLED_REJECTED")
    assert not ledger._active_tokens and transport.pending is transport._settlement_token is None
    reopened = live.MirroredLiveDispatchLedger(ledger.directory, ledger.grant)
    assert ledger.primary.read_bytes() == ledger.mirror.read_bytes()
    if copies_written == 1:
        assert ledger.primary.read_bytes() == reserved and transport.receipt is None
        assert reopened.unresolved() == ledger.records()
    else:
        first, last = reopened.records()
        assert transport.receipt == {**first, **last} and not reopened.unresolved()
        assert last["provider_usage"] == USAGE


@pytest.mark.parametrize("stop", ["ceiling", "interruption"])
def test_terminal_debit_consumes_handle_once(sample, monkeypatch, stop):
    ledger, transport = sample.transport(live_provider_token_cap=4096 if stop == "ceiling" else 32768)
    dispatch(transport)
    eid, details = transport.pending
    token = transport._settlement_token
    append = ledger._append

    def interrupt_after_debit(rows, settlement):
        append(rows, settlement)
        raise KeyboardInterrupt("after debit")

    if stop == "interruption":
        monkeypatch.setattr(ledger, "_append", interrupt_after_debit)
    error = KeyboardInterrupt if stop == "interruption" else JournalConflictError
    with pytest.raises(error, match="after debit|Provider token ceiling"):
        transport.settle("SETTLED_REJECTED")
    started, settled = ledger.records()
    assert transport.receipt == {**started, **settled} and settled["total_provider_tokens"] == 6500
    assert not ledger._active_tokens and transport.pending is transport._settlement_token is None
    with pytest.raises(JournalConflictError, match="No measured dispatch"):
        transport.settle("SETTLED_REJECTED")
    for target in (ledger, live.MirroredLiveDispatchLedger(ledger.directory, ledger.grant)):
        with pytest.raises(JournalConflictError, match="one outstanding attempt"):
            target.finish(eid, "SETTLED_REJECTED", details, settlement_token=token)
        assert target.records() == [started, settled] and not target.unresolved()
        assert target.primary.read_bytes() == target.mirror.read_bytes()


@pytest.mark.parametrize("cap", [0.24576, 1.0])
def test_provider_token_overrun_stops_after_durable_debit(sample, monkeypatch, cap):
    ledger, transport = sample.transport(live_provider_token_cap=4096, max_usd_cap=cap)
    usage = dict(input_tokens=1000, output_tokens=4000)
    monkeypatch.setattr(live, "_execute", lambda *args: (events(usage=usage), 0, False))
    dispatch(transport)
    with pytest.raises(JournalConflictError, match="Provider token ceiling"):
        transport.settle("SETTLED_REJECTED")
    last = ledger.records()[-1]
    assert last["total_provider_tokens"] == 5000 and last["estimated_usd"] == 0.25
    assert ledger.primary.read_bytes() == ledger.mirror.read_bytes()
    with pytest.raises(JournalConflictError, match="protocol violation"):
        dispatch(transport, "H_10")


@pytest.mark.parametrize("mode,status", [("normal", "SETTLED_REJECTED"), ("malformed", "SETTLED_MALFORMED")])
def test_cell_preserves_original_overrun_receipt(sample, mode, status):
    ledger, transport = sample.transport(mode, live_provider_token_cap=4096)
    with pytest.raises(JournalConflictError, match="Provider token ceiling"):
        live._cell(F1, "H_10", _prepared_cell("H_10"), transport, _local_request, sample.directory / "cell")
    start, end = ledger.records()
    assert end["settlement_status"] == status and end["total_provider_tokens"] == 6500
    assert transport.receipt == {**start, **end} and transport.pending is None
    assert not ledger._active_tokens and transport.pending is transport._settlement_token is None
    assert sample.count() == 1 and not ledger.unresolved()


def test_mirrored_record_consistency(sample):
    ledger, transport = sample.transport()
    dispatch(transport)
    transport.settle("SETTLED_REJECTED")
    copies = list((sample.directory / "ledger").rglob("*.jsonl"))
    assert len(copies) == 2
    rows = copies[0].read_bytes().splitlines(keepends=True)
    copies[0].write_bytes(rows[0])
    with pytest.raises(JournalConflictError):
        dispatch(transport, "H_10")
    assert sample.count() == 1


def _record_checked_work(request, checked):
    """Save deterministic worker outputs for replay under different coordinator clocks."""
    def record(op, on_progress=None, **args):
        result = request(op, on_progress=on_progress, **args)
        if op in ("host_preflight", "canary_audit", "prepare", "coarse", "evaluate", "enumerate"):
            checked[op, digest(args)] = deepcopy(result)
        return result

    return record


def _smoke_with_slow_coarse_phase(grant, directory, checked):
    """Advance both coordinator clocks during the six real F1 coarse checks."""
    from hegel_machine.cognition import m14_tx_manager

    monotonic, verifier = live.monotonic, live._verifier
    delay = 0.0

    def clock():
        return monotonic() + delay

    @contextmanager
    def delayed_verifier():
        with verifier() as worker:
            request = _record_checked_work(worker, checked)

            def timed_request(op, **args):
                nonlocal delay
                if op == "coarse" and args["fid"] == F1 and args["arm"] == "F_01":
                    delay += 33.0
                return request(op, **args)

            yield timed_request

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(live, "monotonic", clock)
        patch.setattr(m14_tx_manager, "monotonic", clock)
        patch.setattr(live, "_verifier", delayed_verifier)
        return live.run_live_stage(grant, directory)


def _remaining_with_timed_f3(grant, directory, checked):
    """Fix dispatch intervals for the F3–F8 timing probes independently of host load."""
    from hegel_machine.cognition import m14_tx_manager

    monotonic, execute, verifier = live.monotonic, live._execute, live._verifier
    begin = live.MirroredLiveDispatchLedger.begin
    public_phase, settle = live.engine._public_phase, live.M2BLiveTransport.settle
    # Each Report 127 interval spans BLIND -> FORMAL -> ENUM -> F_00 -> H_10.
    previous = {M2B_FAMILY_IDS[i] for i in (2, 3, 6)}
    following = {M2B_FAMILY_IDS[i] for i in (3, 4, 7)}
    now, resumed, combined = monotonic(), None, False
    durations = {("F_00", "coarse"): 2.0, ("F_00", "evaluate"): 1.604587,
                 ("H_10", "evaluate"): 1.350705, ("F_01", "coarse"): 3.312037}

    def clock():
        return now if resumed is None else now + (monotonic() - resumed)

    def timed_phase(manager, event, *args, **kwargs):
        nonlocal now
        result = public_phase(manager, event, *args, **kwargs)
        if combined and event == "coarse":
            now += 0.050  # F_00 setup between the coarse and final transactions
        return result

    def timed_settle(transport, status):
        nonlocal now
        receipt = settle(transport, status)
        if receipt["family_id"] in previous and receipt["arm"] == FORMAL:
            now += 0.050  # FORMAL cleanup, after its evaluation
        return receipt

    def timed_begin(ledger, fid, side, arm, *args, **kwargs):
        nonlocal now, resumed, combined
        if fid == M2B_FAMILY_IDS[2] and arm == "F_00":
            # Setup precedes the ledger write and must never consume H_10's interval.
            now += 4.0
        if fid in previous and arm == BLIND:
            now, resumed, combined = clock(), None, True
        if fid in following and arm == "H_10":
            resumed, combined = monotonic(), False
        if fid == M2B_FAMILY_IDS[5] and arm == FORMAL:
            now, resumed = clock(), None
        return begin(ledger, fid, side, arm, *args, **kwargs)

    def timed_execute(*args):
        nonlocal now
        result = execute(*args)
        if resumed is None:
            now += 0.030
        return result

    @contextmanager
    def timed_verifier():
        with verifier() as worker:
            request = _record_checked_work(worker, checked)

            def timed_request(op, **args):
                nonlocal now, resumed
                if op == "enumerate" and resumed is None and args["fid"] != M2B_FAMILY_IDS[2]:
                    row = request(op, **args)
                    # Keep the worker's measured phases and fix setup at 100 ms.
                    row["wall_seconds"] = (_journal_wall(row, "enumerate")
                                           + row["private_audit"]["evaluator_wall_seconds"] + 0.100)
                    # Preserve the original allowances in Reports 127 and 120.
                    gap = (4.035400000 - 3.841183552 - 0.005288320) if combined else (6.760615 - 6.525404)
                    now += row["wall_seconds"] + gap
                    return row
                if combined:
                    if op in ("coarse", "evaluate"):
                        now += 1.0
                elif args.get("fid") == M2B_FAMILY_IDS[2] and resumed is None:
                    now += durations.get((args.get("arm"), op), 0.0)
                    if op == "evaluate" and args["arm"] == "F_01":
                        resumed = monotonic()
                elif args.get("fid") == M2B_FAMILY_IDS[5] and op == "evaluate" and args["arm"] == FORMAL:
                    now += 1.0
                elif args.get("fid") == M2B_FAMILY_IDS[6] and resumed is None:
                    if op == "coarse":
                        now += 2.0
                    if op == "evaluate":
                        resumed = monotonic()
                return request(op, **args)

            yield timed_request

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(live, "monotonic", clock)
        patch.setattr(m14_tx_manager, "monotonic", clock)
        patch.setattr(live.engine, "_public_phase", timed_phase)
        patch.setattr(live.M2BLiveTransport, "settle", timed_settle)
        patch.setattr(live.MirroredLiveDispatchLedger, "begin", timed_begin)
        patch.setattr(live, "_execute", timed_execute)
        patch.setattr(live, "_verifier", timed_verifier)
        return live.run_live_stage(grant, directory)


@pytest.fixture(scope="module")
def stages(tmp_path_factory):
    sample = LocalRun(tmp_path_factory.mktemp("stages"))
    sample.configure("campaign")
    settings = dict(per_call_timeout_seconds=120.0, live_provider_token_cap=131072)
    first = sample.validate(sample.write(**settings))
    before = dispatch_snapshot()
    smoke_dir = sample.directory / SMOKE
    sample.checked_work = {}
    smoke = _smoke_with_slow_coarse_phase(first, smoke_dir, sample.checked_work)
    assert sample.count() == 10 and smoke["summary"]["pause_gate_passed"] is True
    gate = smoke_dir / "evidence_manifest.json"
    assert live.read_live_archive(smoke_dir) == smoke
    approval = dict(smoke_pause_audit_path=str(gate), smoke_pause_audit_sha256=file_hash(gate), **settings)
    with pytest.raises(ValueError):
        sample.validate(sample.write(REMAINING, **dict(approval, smoke_pause_audit_sha256="0" * 64)))
    with pytest.raises(ValueError):
        sample.validate(sample.write(REMAINING, **approval, max_stage_dispatches=31))
    second = sample.validate(sample.write(REMAINING, **approval))
    for grant, limit in ((first, 10), (second, 30)):
        ledger = live.MirroredLiveDispatchLedger(sample.directory / ("limits-" + grant.stage), grant)
        ledger.check_budget(limit - 1)
        with pytest.raises(JournalConflictError):
            ledger.check_budget(limit)
    assert sample.count() == 10
    remaining_dir = sample.directory / REMAINING
    remaining = _remaining_with_timed_f3(second, remaining_dir, sample.checked_work)
    assert sample.count() == 40 and live.read_live_archive(remaining_dir) == remaining
    assert dispatch_snapshot() == before
    return smoke, remaining, sample


def _refresh_receipts(campaign):
    """Rebuild all links and row receipts after varying one stage observation."""
    previous = "0" * 64
    ledger = campaign["ledger"]
    for entry in ledger:
        entry["previous"] = previous
        previous = entry["sha256"] = digest({k: v for k, v in entry.items() if k != "sha256"})
    rows = [row for row in campaign["rows"] if row["arm"] != ENUM]
    for row, start, end in zip(rows, ledger[::2], ledger[1::2], strict=True):
        row["provider_receipts"] = [{**start, **end}]
        row["provider_receipts_sha256"] = digest(row["provider_receipts"])


def _synthetic_smoke(stages, **terms):
    """Create a separately pinned simulation to exercise settlement checks with different caps."""
    return _stage_with_terms(stages[0], **terms)


def _stage_with_terms(archive, **terms):
    campaign = deepcopy(archive["campaign"])
    limits = campaign["limits"][campaign["stage"]]
    obj = dict(json.loads(limits["grant_raw"]), **terms)
    limits["grant_raw"] = json.dumps(obj)
    limits["grant_sha256"] = sha256(limits["grant_raw"].encode()).hexdigest()
    limits.update({k: obj[k] for k in live._GRANT_LIMITS})
    campaign.update({k: obj.get(k) for k in live._CALL_PINS})
    for start in campaign["ledger"][::2]:
        start["run_id"] = limits["grant_sha256"]
    _refresh_receipts(campaign)
    return campaign


def _supply_quota_readings(campaign, prior=None, *, slot="primary", used=15):
    """Use the archived observation times to simulate an unchanged account percentage."""
    stage = campaign["stage"]
    limits = campaign["limits"][stage]
    if prior is not None:
        last = prior["ledger"][-1]
        used = last["post_quota_used_pct"]
        limits.update(prior_quota=prior["ledger"][0]["quota_used_pct"], prior_quota_latest=used,
                      prior_quota_resets_at=last["post_quota_resets_at"],
                      prior_quota_account_id=last["post_quota_account_id"],
                      prior_quota_limit_id=last["post_quota_limit_id"],
                      prior_quota_window_slot=last["post_quota_window_slot"],
                      prior_quota_window_duration_mins=last["post_quota_window_duration_mins"],
                      prior_quota_fetched_at=last["post_quota_fetched_at"])
    for first, last in zip(campaign["ledger"][::2], campaign["ledger"][1::2], strict=True):
        first.update(quota_used_pct=used, quota_resets_at=QUOTA_RESET, quota_account_id="A",
                     quota_limit_id=campaign["quota_limit_id"], quota_window_slot=slot,
                     quota_window_duration_mins=10080, quota_ordinary_usage_allowed=True,
                     quota_fetched_at=datetime.fromisoformat(first["started_utc"]).timestamp())
        last.update(post_quota_used_pct=used, post_quota_resets_at=QUOTA_RESET, post_quota_account_id="A",
                    post_quota_limit_id=campaign["quota_limit_id"], post_quota_window_slot=slot,
                    post_quota_window_duration_mins=10080, post_quota_ordinary_usage_allowed=True,
                    post_quota_fetched_at=datetime.fromisoformat(last["finished_utc"]).timestamp())
    _refresh_receipts(campaign)


@pytest.mark.parametrize("change", [
    dict(per_call_timeout_seconds=119.0), dict(live_provider_token_cap=32768),
    dict(max_quota_age_seconds=120.0, quota_cache_path="/tmp/observations.json", **QUOTA_TERMS),
])
def test_continuation_requires_identical_call_settings(stages, tmp_path, change):
    smoke, remaining, sample = stages
    limits = remaining["campaign"]["limits"][REMAINING]
    path = tmp_path / "remaining-grant.json"
    path.write_text(json.dumps(dict(json.loads(limits["grant_raw"]), **change)))
    with pytest.raises(ValueError, match="unchanged, verified smoke"):
        sample.validate(path)
    revised = _stage_with_terms(remaining, **change)
    combined = dict(smoke["campaign"], stage=live._FULL,
                    rows=smoke["campaign"]["rows"] + revised["rows"],
                    ledger=smoke["campaign"]["ledger"] + revised["ledger"],
                    limits={**smoke["campaign"]["limits"], **revised["limits"]},
                    audits={**smoke["campaign"]["audits"], **revised["audits"]},
                    wire_audits={**smoke["campaign"]["wire_audits"], **revised["wire_audits"]})
    with pytest.raises(ValueError, match="differs from approved grant"):
        live._summarize(combined, live._FULL)


def test_merge_compares_independently_validated_timeouts(stages):
    smoke, remaining, _ = stages
    revised = _stage_with_terms(remaining, per_call_timeout_seconds=119.0)
    for first in revised["ledger"][::2]:
        first["timeout_seconds"] = 119.0
    _refresh_receipts(revised)
    summary = live._summarize(revised, REMAINING)
    with pytest.raises(ValueError, match="Stage mismatch"):
        live.merge_smoke_and_remaining_campaigns(smoke, live._archive(revised, summary))


def test_independent_stage_spending_limits(stages, tmp_path):
    smoke, remaining, sample = stages
    revised = _stage_with_terms(remaining, max_usd_cap=900, max_quota_pct_cap=4.5)
    path = tmp_path / "remaining-grant.json"
    path.write_text(revised["limits"][REMAINING]["grant_raw"])
    assert sample.validate(path).max_quota_pct_cap == 4.5
    archive = live._archive(revised, live._summarize(revised, REMAINING))
    merged = live.merge_smoke_and_remaining_campaigns(smoke, archive)
    assert merged["limits"][REMAINING]["max_usd_cap"] == 900


@pytest.mark.parametrize("stage", [SMOKE, REMAINING])
@pytest.mark.parametrize("case", ["missing_pre", "missing_post", "stale_pre", "stale_post", "future",
                                  "reversed", "rollback", "no_reset", "changed_reset", "postflight_error",
                                  "expired_pre", "expired_post", "changed_id", "changed_post_id", "missing_id"])
def test_quota_freshness_replay_across_stages(stages, stage, case):
    terms = dict(max_quota_age_seconds=120.0, quota_cache_path="/tmp/observations.json", **QUOTA_TERMS)
    smoke, remaining = [_stage_with_terms(archive, **terms) for archive in stages[:2]]
    _supply_quota_readings(smoke)
    _supply_quota_readings(remaining, smoke)
    combined = dict(smoke, stage=live._FULL, ledger=smoke["ledger"] + remaining["ledger"],
                    limits={**smoke["limits"], **remaining["limits"]})
    assert len(live._replay_ledger(combined, (SMOKE, REMAINING))) == 40
    campaign = smoke if stage == SMOKE else remaining
    # For continuation, compare the first new observation directly with the inspected smoke tail.
    previous, first, last = combined["ledger"][1:4] if stage == SMOKE else combined["ledger"][19:22]
    if case == "missing_pre":
        first.pop("quota_fetched_at")
    elif case == "missing_post":
        last["post_quota_fetched_at"] = None
    elif case == "stale_pre":
        first["quota_fetched_at"] -= 121
    elif case == "stale_post":
        last["post_quota_fetched_at"] -= 121
    elif case == "future":
        last["post_quota_fetched_at"] += 6
    elif case == "reversed":
        last["post_quota_fetched_at"] = first["quota_fetched_at"] - 1
    elif case == "rollback":
        first["quota_fetched_at"] = previous["post_quota_fetched_at"] - 1
    elif case == "no_reset":
        last["post_quota_resets_at"] = None
    elif case == "changed_reset":
        first["quota_resets_at"] += 1
    elif case == "expired_pre":
        first["quota_resets_at"] = first["quota_fetched_at"]
    elif case == "expired_post":
        last["post_quota_resets_at"] = last["post_quota_fetched_at"] - 1
    elif case == "changed_id":
        first["quota_account_id"] = "B"
    elif case == "changed_post_id":
        last["post_quota_account_id"] = "B"
    elif case == "missing_id":
        last.pop("post_quota_account_id")
    else:
        last.update(post_quota_used_pct=None, post_quota_resets_at=None, post_quota_fetched_at=None,
                    protocol_error="Missing or stale post-settlement quota")
    _refresh_receipts(campaign)
    with pytest.raises(ValueError, match="quota"):
        live._replay_ledger(combined, (SMOKE, REMAINING))


@pytest.mark.parametrize("case", ["account_change", "expired", "equal", "iso_expired", "fractional_cap",
                                  "cached_pre", "cached_post"])
def test_quota_smoke_replay_and_continuation(stages, tmp_path, case):
    smoke = _synthetic_smoke(stages, max_quota_age_seconds=120, quota_cache_path=str(tmp_path / "quota.json"),
                             max_quota_pct_cap=0.1, **QUOTA_TERMS)
    _supply_quota_readings(smoke)
    ledger = smoke["ledger"]
    stamp = ledger[0]["quota_fetched_at"]
    first_finish = ledger[1]["post_quota_fetched_at"]
    for first, last in zip(ledger[::2], ledger[1::2], strict=True):
        if case == "account_change":
            if first["family_id"] == F2:
                first["quota_account_id"] = last["post_quota_account_id"] = "B"
        elif case == "fractional_cap":
            first["quota_used_pct"] = 15.0 if first is ledger[0] else 15.1
            last["post_quota_used_pct"] = 15.1
        elif case in ("cached_pre", "cached_post"):
            # The cached window was open at fetch but expired by the first start or finish.
            first["quota_fetched_at"] = last["post_quota_fetched_at"] = stamp - 0.2
            reset = stamp - 0.1 if case == "cached_pre" else first_finish
            first["quota_resets_at"] = last["post_quota_resets_at"] = reset
        else:
            reset = stamp if case == "equal" else stamp - 1
            if case == "iso_expired":
                reset = datetime.fromtimestamp(reset, timezone.utc).isoformat()
            first["quota_resets_at"] = last["post_quota_resets_at"] = reset
    _refresh_receipts(smoke)
    with pytest.raises(ValueError, match="Expired quota reset window" if case.startswith("cached") else "quota"):
        live._replay_ledger(smoke, (SMOKE,))
    assert live.summarize_m2b_live_campaign(smoke, stage=SMOKE)["pause_gate_passed"] is False
    # Even a newly pinned manifest claiming the original pass must be rechecked.
    directory = tmp_path / SMOKE
    archive = live.write_live_archive(directory, smoke, stages[0]["summary"])
    with pytest.raises(ValueError, match="Smoke inspection failed"):
        live.read_live_archive(directory)
    terms = json.loads(stages[1]["campaign"]["limits"][REMAINING]["grant_raw"])
    terms.update(max_quota_age_seconds=120, quota_cache_path=str(tmp_path / "quota.json"), **QUOTA_TERMS,
                 smoke_pause_audit_path=str(directory / live._MANIFEST),
                 smoke_pause_audit_sha256=archive["manifest_sha256"])
    path = tmp_path / "continuation.json"
    path.write_text(json.dumps(terms))
    with pytest.raises(ValueError, match="Smoke inspection failed"):
        stages[2].validate(path)


def test_replay_requires_full_reserve(stages):
    campaign = _synthetic_smoke(stages, max_usd_cap=1.30)
    with pytest.raises(ValueError, match="Insufficient USD reserve"):
        live._replay_ledger(campaign, (SMOKE,))
    assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is False


@pytest.mark.parametrize("tokens,cap,price,expected_calls", _USD_BOUNDARIES)
def test_replay_tenth_call_usd_boundary(stages, tokens, cap, price, expected_calls):
    campaign = _synthetic_smoke(stages, max_usd_cap=cap, live_provider_token_cap=tokens)
    rows = (row for row in campaign["rows"] if row["arm"] != ENUM)
    for row, last in zip(rows, campaign["ledger"][1::2], strict=True):
        records = [json.loads(line) for line in base64.b64decode(last["raw_jsonl"]).splitlines()]
        records[-1]["usage"] = _USD_USAGE[tokens]
        raw = b"".join(json.dumps(record).encode() + b"\n" for record in records)
        last.update(live._usage(_USD_USAGE[tokens]), raw_jsonl=live._encode(raw),
                    raw_jsonl_sha256=sha256(raw).hexdigest())
        assert last["estimated_usd"] == price and last["total_provider_tokens"] == row["tokens"]
        row["estimated_usd"] = price
    _refresh_receipts(campaign)
    if expected_calls == 9:
        with pytest.raises(ValueError, match="Insufficient USD reserve"):
            live._replay_ledger(campaign, (SMOKE,))
    else:
        assert len(live._replay_ledger(campaign, (SMOKE,))) == 10
    if tokens == 131072:  # Original smoke journal reservation.
        assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is True


@pytest.mark.parametrize("field", ["prior_usd", "prior_quota", "prior_quota_latest", "prior_quota_limit_id",
                                   "prior_quota_window_slot", "prior_quota_window_duration_mins",
                                   "prior_quota_resets_at", "prior_quota_fetched_at", "prior_quota_account_id"])
def test_replay_uses_measured_smoke_carryover(stages, field):
    smoke, remaining, _ = stages
    first, last = smoke["campaign"], remaining["campaign"]
    limits = dict(last["limits"][REMAINING], **{field: 0})
    campaign = dict(first, stage="full_n8", ledger=first["ledger"] + last["ledger"],
                    limits={SMOKE: first["limits"][SMOKE], REMAINING: limits})
    with pytest.raises(ValueError, match="Incorrect smoke spending or quota carryover"):
        live._replay_ledger(campaign, (SMOKE, REMAINING))


def test_final_usd_overrun_fails_pause(stages):
    # Nine measured calls cost $1.2195. The final reserve is $7.86432.
    campaign = _synthetic_smoke(stages, max_usd_cap=9.084)
    assert len(live._replay_ledger(campaign, (SMOKE,))) == 10
    last = campaign["ledger"][-1]
    raw = base64.b64decode(last["raw_jsonl"])
    records = [json.loads(line) for line in raw.splitlines()]
    records[-1]["usage"] = dict(input_tokens=6, output_tokens=131079)
    raw = b"".join(json.dumps(r).encode() + b"\n" for r in records)
    details, failure = live._measurement(raw, base64.b64decode(last["raw_output"]), 0, False, False, set())
    assert failure is None and details["estimated_usd"] == 7.8648
    last.update(details)
    _refresh_receipts(campaign)
    with pytest.raises(ValueError, match="USD ceiling exceeded after settlement"):
        live._replay_ledger(campaign, (SMOKE,))
    assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is False


@pytest.mark.parametrize("post", [20.01, 14.99, None, False])
def test_post_quota_replay(stages, post):
    campaign = _synthetic_smoke(stages, quota_cache_path="/tmp/observations.json", **QUOTA_TERMS)
    _supply_quota_readings(campaign)
    ledger = campaign["ledger"]
    ledger[-1]["post_quota_used_pct"] = 20
    _refresh_receipts(campaign)
    assert len(live._replay_ledger(campaign, (SMOKE,))) == 10
    ledger[-1]["post_quota_used_pct"] = post
    _refresh_receipts(campaign)
    with pytest.raises(ValueError, match="post-settlement quota"):
        live._replay_ledger(campaign, (SMOKE,))
    assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is False


@pytest.mark.parametrize("change", ["rollback", "pre_reset", "post_reset", "missing_reset"])
def test_quota_window_replay_and_pause(stages, change):
    campaign = _synthetic_smoke(stages, quota_cache_path="/tmp/observations.json", **QUOTA_TERMS)
    _supply_quota_readings(campaign)
    ledger = campaign["ledger"]
    assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is True
    if change == "rollback":
        for last in ledger[1::2]:
            last["post_quota_used_pct"] = 20
    elif change == "pre_reset":
        ledger[2]["quota_resets_at"] = QUOTA_RESET + 1
    else:
        ledger[3]["post_quota_resets_at"] = None if change == "missing_reset" else QUOTA_RESET + 1
    _refresh_receipts(campaign)
    with pytest.raises(ValueError, match="quota"):
        live._replay_ledger(campaign, (SMOKE,))
    assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is False


@pytest.mark.parametrize("postflight", [False, True])
@pytest.mark.parametrize("field,value", [
    ("ordinary_usage_allowed", False), ("ordinary_usage_allowed", 1), ("window_slot", "secondary"),
    ("window_duration_mins", 300), ("window_duration_mins", 10080.0), ("limit_id", "other"),
    ("limit_id", None), ("window_slot", None), ("window_duration_mins", None), ("ordinary_usage_allowed", None),
])
def test_weekly_quota_required_on_every_receipt(stages, postflight, field, value):
    campaign = _synthetic_smoke(stages, quota_cache_path="/tmp/observations.json", **QUOTA_TERMS)
    _supply_quota_readings(campaign)
    record = campaign["ledger"][11 if postflight else 10]
    key = ("post_quota_" if postflight else "quota_") + field
    if value is None:
        del record[key]
    else:
        record[key] = value
    _refresh_receipts(campaign)
    with pytest.raises(ValueError, match="quota"):
        live._replay_ledger(campaign, (SMOKE,))


def test_weekly_quota_report_across_pause_and_merge(stages, tmp_path):
    terms = dict(quota_cache_path=str(tmp_path / "quota.json"), max_quota_age_seconds=120, **QUOTA_TERMS)
    smoke = _synthetic_smoke(stages, **terms)
    _supply_quota_readings(smoke, slot="secondary", used=15.1)
    smoke["ledger"][-1]["post_quota_used_pct"] = 16.2
    _refresh_receipts(smoke)
    first = live._archive(smoke, live._summarize(smoke, SMOKE))
    remaining = _stage_with_terms(stages[1], **terms, smoke_pause_audit_sha256=first["manifest_sha256"])
    remaining["limits"][REMAINING]["smoke_pause_audit_sha256"] = first["manifest_sha256"]
    _supply_quota_readings(remaining, smoke, slot="secondary")
    remaining["ledger"][-1]["post_quota_used_pct"] = 18.3
    _refresh_receipts(remaining)
    second = live._archive(remaining, live._summarize(remaining, REMAINING))
    merged = live.merge_smoke_and_remaining_campaigns(first, second)
    full = live.write_live_archive(tmp_path / "merged", merged, live._summarize(merged, live._FULL))
    assert live.read_live_archive(tmp_path / "merged") == full
    for archive, latest, delta in ((first, 16.2, 1.1), (second, 18.3, 3.2), (full, 18.3, 3.2)):
        summary = archive["summary"]
        verified = archive is not second
        assert {k: archive["manifest"][k] for k in QUOTA_TERMS} == QUOTA_TERMS
        assert summary["quota"] == dict(tracked=True, limit_id="codex", window_slot="secondary",
                                        window_duration_mins=10080, resets_at=QUOTA_RESET, baseline_used_pct=15.1,
                                        baseline_verified_against_smoke=verified,
                                        stage_baseline_used_pct=15.1 if verified else 16.2,
                                        stage_delta_pct=delta if verified else 2.1,
                                        latest_used_pct=latest, delta_pct=delta, ordinary_usage_only=True)
        costs, quota = live.render_m2b_live_markdown_report(summary).split("## Weekly quota")
        assert "estimated_usd" in costs and f"{summary['estimated_usd']:.6f}" in costs
        assert "limit_id | window_slot | window_duration_mins | resets_at" in quota
        assert f"| codex | secondary | 10080 | {QUOTA_RESET} |" in quota
        if verified:
            assert (f"Smoke baseline 15.1%. Latest reading {latest}%. "
                    f"Cumulative increase {delta} percentage points.") in quota
            assert "unverified" not in quota
        else:
            assert "carried-over smoke baseline (15.1%) and cumulative increase (3.2 percentage points)" in quota
            assert "unverified until merge with the pinned smoke archive" in quota
            assert "Verified continuation-stage start 16.2%. Latest reading 18.3%. Stage increase 2.1 percentage points." in quota

    # Changing only the claimed baseline leaves the local readings and external pins intact.
    changed = deepcopy(remaining)
    changed["limits"][REMAINING]["prior_quota"] = 13.8
    revised = live._archive(changed, live._summarize(changed, REMAINING))
    assert revised["summary"]["quota"] == dict(second["summary"]["quota"], baseline_used_pct=13.8, delta_pct=4.5)
    with pytest.raises(ValueError, match="Incomplete campaign evidence"):
        live.merge_smoke_and_remaining_campaigns(
            first, revised, expected_smoke_manifest_sha256=first["manifest_sha256"],
            expected_remaining_grant_sha256=remaining["limits"][REMAINING]["grant_sha256"])

    # A consistent rewrite of the continuation alone cannot rebind the inspected window.
    for field, value in (("limit_id", "project"), ("window_slot", "primary"), ("window_duration_mins", 300)):
        change = {} if field == "window_slot" else {"quota_" + field: value}
        changed = _stage_with_terms(second, **change)
        changed["limits"][REMAINING]["prior_quota_" + field] = value
        for start, end in zip(changed["ledger"][::2], changed["ledger"][1::2], strict=True):
            start["quota_" + field] = end["post_quota_" + field] = value
        _refresh_receipts(changed)
        if field == "window_duration_mins":
            with pytest.raises(ValueError, match="weekly quota"):
                live._replay_ledger(changed, (REMAINING,))
            revised = live._archive(changed, second["summary"])
        else:
            revised = live._archive(changed, live._summarize(changed, REMAINING))
        with pytest.raises(ValueError):
            live.merge_smoke_and_remaining_campaigns(first, revised)


def _write_quota_smoke(sample, directory, smoke, summary):
    from shutil import copytree

    copytree(sample.directory / SMOKE / "journals", directory / "journals")
    (directory / "transport").mkdir()
    for copy in ("primary", "mirror"):
        (directory / "transport" / f"{copy}.jsonl").write_bytes(
            b"".join(live._bytes(r) + b"\n" for r in smoke["ledger"]))
    return live.write_live_archive(directory, smoke, summary)


def test_immediate_failure_postflight_rejected_on_replay_and_pinned_merge(stages, tmp_path):
    directory = tmp_path / SMOKE
    terms = dict(quota_cache_path=str(tmp_path / "quota.json"), max_quota_age_seconds=120, **QUOTA_TERMS)
    smoke = _synthetic_smoke(stages, **terms)
    _supply_quota_readings(smoke)
    summary = live._summarize(smoke, SMOKE)
    failure, = (r for r in smoke["ledger"] if r.get("settlement_status") == "SETTLED_MALFORMED")
    failure["post_quota_wall_seconds"] = 599.0
    _refresh_receipts(smoke)
    first = _write_quota_smoke(stages[2], directory, smoke, summary)
    live._verify_stage_storage(directory, smoke)
    with pytest.raises(ValueError, match="Immediate settlement exceeds journaled work"):
        live._summarize(smoke, SMOKE)
    assert live.summarize_m2b_live_campaign(smoke, stage=SMOKE)["pause_gate_passed"] is False
    with pytest.raises(ValueError, match="Smoke inspection failed"):
        live.read_live_archive(directory)

    # Bind the continuation to the rehashed smoke so neither external pin causes the rejection.
    pin = first["manifest_sha256"]
    remaining = _stage_with_terms(stages[1], **terms, smoke_pause_audit_path=str(directory / live._MANIFEST),
                                  smoke_pause_audit_sha256=pin)
    remaining["limits"][REMAINING]["smoke_pause_audit_sha256"] = pin
    _supply_quota_readings(remaining, smoke)
    second = live._archive(remaining, live._summarize(remaining, REMAINING))
    with pytest.raises(ValueError, match="Smoke inspection failed"):
        live.merge_smoke_and_remaining_campaigns(
            first, second, expected_smoke_manifest_sha256=pin,
            expected_remaining_grant_sha256=remaining["limits"][REMAINING]["grant_sha256"])


def test_quota_continuity_across_smoke_pause(stages, tmp_path):
    _, remaining, sample = stages
    quota = tmp_path / "quota.json"
    smoke = _synthetic_smoke(stages, quota_cache_path=str(quota), max_quota_age_seconds=120.0, **QUOTA_TERMS)
    _supply_quota_readings(smoke)
    smoke["ledger"][-1]["post_quota_used_pct"] = 18
    _refresh_receipts(smoke)
    directory = tmp_path / SMOKE
    gate = _write_quota_smoke(sample, directory, smoke, live.summarize_m2b_live_campaign(smoke, stage=SMOKE))
    campaign = deepcopy(remaining["campaign"])
    campaign.update(max_quota_age_seconds=120.0, **QUOTA_TERMS)
    _supply_quota_readings(campaign, smoke)
    limits = campaign["limits"][REMAINING]
    terms = dict(json.loads(limits["grant_raw"]), quota_cache_path=str(quota),
                 max_quota_age_seconds=120.0, **QUOTA_TERMS,
                 smoke_pause_audit_path=str(directory / live._MANIFEST),
                 smoke_pause_audit_sha256=gate["manifest_sha256"])
    path = tmp_path / "continuation.json"
    path.write_text(json.dumps(terms))
    snapshot = _quota_sample(18, account_id="A")
    quota.write_bytes(live._bytes(dict(snapshot, account_id="B")))
    with pytest.raises(ValueError, match="Changed quota account after smoke"):
        sample.validate(path)
    quota.write_bytes(live._bytes(dict(snapshot, window_slot="secondary")))
    with pytest.raises(ValueError, match="Changed quota window after smoke"):
        sample.validate(path)
    quota.write_bytes(live._bytes(snapshot))
    for change in (dict(quota_limit_id="project"), dict(quota_window_duration_mins=300)):
        path.write_text(json.dumps(dict(terms, **change)))
        with pytest.raises(ValueError, match="unchanged, verified smoke|weekly quota"):
            sample.validate(path)
    path.write_text(json.dumps(terms))
    grant = sample.validate(path)
    assert grant.prior_quota_fetched_at == smoke["ledger"][-1]["post_quota_fetched_at"]
    assert grant.prior_quota_account_id == "A"
    assert grant.prior_quota_limit_id == "codex" and grant.prior_quota_window_slot == "primary"
    assert grant.prior_quota_window_duration_mins == 10080
    assert (grant.prior_quota, grant.prior_quota_latest, grant.prior_quota_resets_at) == (15, 18, QUOTA_RESET)
    ledger = live.MirroredLiveDispatchLedger(tmp_path / "ledger", grant)
    limits.update(grant_raw=grant.grant_raw, grant_sha256=grant.grant_sha256,
                  smoke_pause_audit_sha256=gate["manifest_sha256"])
    for first in campaign["ledger"][::2]:
        first["run_id"] = grant.grant_sha256
    _refresh_receipts(campaign)
    combined = dict(smoke, stage=live._FULL, ledger=smoke["ledger"] + campaign["ledger"],
                    limits={**smoke["limits"], **campaign["limits"]})
    assert len(live._replay_ledger(combined, (SMOKE, REMAINING))) == 40
    limits["prior_quota_resets_at"] = float(QUOTA_RESET)
    with pytest.raises(ValueError, match="Incorrect smoke spending or quota carryover"):
        live._replay_ledger(combined, (SMOKE, REMAINING))
    limits["prior_quota_resets_at"] = QUOTA_RESET
    start = campaign["ledger"][0]
    quota.write_bytes(live._bytes(dict(snapshot, window_slot="secondary")))
    with pytest.raises(JournalConflictError, match="window change"):
        ledger.begin(start["family_id"], start["orientation"], start["arm"], b"prompt", b"schema")
    quota.write_bytes(live._bytes(dict(snapshot, account_id="B")))
    with pytest.raises(JournalConflictError, match="Quota account changed"):
        ledger.begin(start["family_id"], start["orientation"], start["arm"], b"prompt", b"schema")
    for used, window in ((17, QUOTA_RESET), (18, QUOTA_RESET + 1)):
        quota.write_bytes(live._bytes(dict(snapshot, used_pct=used, resets_at=window)))
        with pytest.raises(JournalConflictError, match="Quota ceiling"):
            ledger.begin(start["family_id"], start["orientation"], start["arm"], b"prompt", b"schema")
        start.update(quota_used_pct=used, quota_resets_at=window)
        _refresh_receipts(campaign)
        with pytest.raises(ValueError, match="Invalid account quota"):
            live._replay_ledger(combined, (SMOKE, REMAINING))
    assert ledger.records() == []


def test_operational_pause(stages):
    smoke, _, _ = stages
    campaign = smoke["campaign"]
    summary = live.summarize_m2b_live_campaign(campaign, stage=SMOKE)
    assert summary == smoke["summary"] and summary["pause_gate_passed"] is True
    assert summary["physical_dispatches"] == 10 and summary["n_families"] == 2
    assert summary["experimental_dispatches"] == 0
    report = live.render_m2b_live_markdown_report(summary)
    assert summary["quota"] == {"tracked": False} and "did not track" in report
    assert "SMOKE_PAUSE_INSPECTION_ONLY — NO_INFERENCE_UNTIL_N8" in report
    assert all(text in report for text in ("token-cap-compliant", "max_output_tokens",
                                            "weekly quota percentage", "full debit", "immediately halts"))
    assert "exact_sign_flip_p_value" not in json.dumps(summary)
    rows = campaign["rows"]
    assert len(rows) == 12
    cells = {(row["family_id"], row["arm"]): row for row in rows}
    assert set(cells) == {(fid, arm) for fid in (F1, F2) for arm in M2B_ARMS}
    success = cells[F1, FORMAL]
    assert success["provider_receipts"][0]["timeout_seconds"] == 120.0
    assert success["reservation"]["tokens"] == 131072
    assert success["layer"] == "ADMITTED" and success["private_audit"]["evaluator_lean_ops"] == 16
    assert len(success["deliveries"]) == 2 and success["U"] == 24
    assert success["provider_receipts"][0]["response"]["proof_is_term"] is True
    assert cells[F2, FORMAL]["layer"] == "L3" and cells[F2, BLIND]["layer"] == "L1"
    assert cells[F1, FORMAL]["decision"]["scores"] == pytest.approx(dict(fork_a=10.2, fork_b=4.2))
    assert cells[F1, BLIND]["decision"]["scores"] == pytest.approx(dict(fork_a=3.2, fork_b=3.2))
    failures = [r for r in rows if r["arm"] != ENUM
                and r["provider_receipts"][0]["settlement_status"] == "SETTLED_MALFORMED"]
    assert len(failures) == 1 and failures[0]["tokens"] == 6500 and failures[0]["llm_calls"] == 1


@pytest.mark.parametrize("key", ["framing_sha256", "schema_sha256", "pinned_model",
                                 "pinned_effort", "preregistration_sha256"])
def test_stage_consistency(stages, key):
    smoke, remaining, _ = stages
    changed = deepcopy(remaining)
    changed["campaign"][key] = "changed"
    with pytest.raises(ValueError):
        live.merge_smoke_and_remaining_campaigns(smoke, changed)


def test_smoke_integrity(stages):
    smoke, remaining, _ = stages
    with pytest.raises(ValueError):
        live.merge_smoke_and_remaining_campaigns(dict(smoke, manifest_sha256="0" * 64), remaining)
    changed = deepcopy(smoke)
    changed["campaign"]["rows"].pop()
    with pytest.raises(ValueError):
        live.merge_smoke_and_remaining_campaigns(changed, remaining)
    with pytest.raises(ValueError):
        live.merge_smoke_and_remaining_campaigns(smoke, smoke)


def test_original_grant_bytes_and_dispatch_pins(stages):
    smoke, remaining, sample = stages
    for archive in (smoke, remaining):
        campaign = archive["campaign"]
        stage = campaign["stage"]
        limits = campaign["limits"][stage]
        raw = (sample.directory / (stage + ".json")).read_bytes()
        assert limits["grant_raw"].encode("utf-8") == raw
        assert limits["grant_sha256"] == sha256(raw).hexdigest()
        for start in campaign["ledger"][::2]:
            assert start["run_id"] == limits["grant_sha256"]
            assert start["local_stub"] is True and start["pinned_cli_sha256"] == live._STUB_SHA256
        changed = deepcopy(campaign)
        changed["limits"][stage]["grant_raw"] += "\n"
        with pytest.raises(ValueError, match="Grant SHA-256 mismatch"):
            live._replay_ledger(changed, (stage,))


@pytest.mark.parametrize("key", live._GRANT_LIMITS + live._GRANT_PINS)
def test_replay_compares_every_grant_term(stages, key):
    campaign = deepcopy(stages[0]["campaign"])
    fields = campaign if key in live._GRANT_PINS else campaign["limits"][SMOKE]
    value = fields[key]
    fields[key] = "different" if isinstance(value, str) else value - 1
    with pytest.raises(ValueError):
        live._replay_ledger(campaign, (SMOKE,))


def test_substituted_smoke_manifest(stages):
    smoke, remaining, _ = stages
    revised = deepcopy(smoke["campaign"])
    # The leading enumerator has no preceding dispatch, isolating the manifest pin.
    next(row for row in revised["rows"] if row["family_id"] == F1 and row["arm"] == ENUM)["wall_seconds"] += 1
    summary = live.summarize_m2b_live_campaign(revised, stage=SMOKE)
    assert summary["pause_gate_passed"] is True
    assert summary["wall_seconds"] == pytest.approx(smoke["summary"]["wall_seconds"] + 1)
    changed_smoke = live._archive(revised, summary)
    revised_remaining = deepcopy(remaining["campaign"])
    limits = revised_remaining["limits"][REMAINING]
    limits["smoke_pause_audit_sha256"] = changed_smoke["manifest_sha256"]
    assert json.loads(limits["grant_raw"])["smoke_pause_audit_sha256"] == smoke["manifest_sha256"]
    assert revised_remaining["ledger"] == remaining["campaign"]["ledger"]
    assert revised["ledger"] == smoke["campaign"]["ledger"]
    changed_remaining = live._archive(revised_remaining, remaining["summary"])
    with pytest.raises(ValueError, match="differs from approved grant"):
        live._replay_ledger(revised_remaining, (REMAINING,))
    with pytest.raises(ValueError):
        live.merge_smoke_and_remaining_campaigns(changed_smoke, changed_remaining)
    merged = live.merge_smoke_and_remaining_campaigns(smoke, remaining)
    merged.update(rows=revised["rows"] + revised_remaining["rows"],
                  smoke_rows_sha256=digest(revised["rows"]), smoke_manifest_sha256=changed_smoke["manifest_sha256"])
    merged["limits"][REMAINING] = limits
    with pytest.raises(ValueError):
        live.summarize_m2b_live_campaign(merged)


def _journal_wall(row, phase):
    history = stats._replay_journal(row, live.Resources(**row["family_budget"]))
    return history.outcomes[phase]["work"]["wall_seconds"]


def _physical_hashes(directory):
    return {p.relative_to(directory): file_hash(p) for name in ("transport", "journals")
            for p in (directory / name).rglob("*") if p.is_file()}


def _check_wall_time_archive_and_pinned_merge(stages, tmp_path, campaign):
    from math import fsum
    from shutil import copytree

    smoke, remaining, sample = stages
    stage = campaign["stage"]
    original = smoke if stage == SMOKE else remaining
    assert campaign["ledger"] == original["campaign"]["ledger"]
    assert campaign["limits"] == original["campaign"]["limits"]
    directory = tmp_path / stage
    originals = _physical_hashes(sample.directory / stage)
    assert originals and (stage == SMOKE or len(originals) == 350)
    for name in ("transport", "journals"):
        copytree(sample.directory / stage / name, directory / name)
    summary = dict(original["summary"], wall_seconds=fsum(r["wall_seconds"] for r in campaign["rows"]))
    live.write_live_archive(directory, campaign, summary)
    assert _physical_hashes(directory) == originals
    reason = "Smoke inspection failed" if stage == SMOKE else "Incomplete campaign evidence"
    with pytest.raises(ValueError, match=reason):
        live.read_live_archive(directory)
    output = tmp_path / "merged"
    result = subprocess.run(
        [sys.executable, CLI, "--mode", "merge-and-summarize",
         "--smoke-dir", directory if stage == SMOKE else sample.directory / SMOKE,
         "--remaining-dir", directory if stage == REMAINING else sample.directory / REMAINING,
         "--output-dir", output, "--expected-smoke-sha256", smoke["manifest_sha256"],
         "--expected-remaining-grant-sha256", remaining["campaign"]["limits"][REMAINING]["grant_sha256"]],
        cwd=ROOT, text=True, capture_output=True, timeout=120)
    assert result.returncode == 1 and reason in result.stderr and not output.exists()
    assert _physical_hashes(directory) == originals


@pytest.mark.parametrize("increase", [1.9, 5, 12, 50, 10_000])
def test_inflated_remaining_wall_time_rejected_with_original_pins(stages, tmp_path, increase):
    smoke, remaining, _ = stages
    campaign = deepcopy(remaining["campaign"])
    family = {r["arm"]: r for r in campaign["rows"] if r["family_id"] == M2B_FAMILY_IDS[2]}
    row = family["H_10"]
    row["wall_seconds"] += increase
    if increase == 1.9:
        # This passes the row's overhead check and the unadjusted physical bound.
        live._validate_row(row, row["provider_receipts"][0], campaign["limits"][REMAINING]["live_provider_token_cap"])
        first, end, _, _, following = campaign["ledger"][:5]
        span = following["started_monotonic"] - (first["started_monotonic"] + end["wall_seconds"])
        coarse = _journal_wall(family["F_01"], "coarse")
        post = _journal_wall(family["F_00"], "final") - end["wall_seconds"]
        assert end["wall_seconds"] == pytest.approx(4.030) and post == pytest.approx(1.604587)
        assert row["wall_seconds"] == pytest.approx(3.280705)
        assert row["wall_seconds"] <= span
        assert row["wall_seconds"] - (span - coarse) == pytest.approx(0.295413)
        assert span - coarse - post == pytest.approx(1.380705)
    with pytest.raises(ValueError, match="Combined sequential reported durations" if increase == 1.9 else "wall time"):
        live._summarize(campaign, REMAINING)
    merged = live.merge_smoke_and_remaining_campaigns(smoke, remaining)
    merged["rows"] = smoke["campaign"]["rows"] + campaign["rows"]
    with pytest.raises(ValueError):
        live.summarize_m2b_live_campaign(merged)
    _check_wall_time_archive_and_pinned_merge(stages, tmp_path, campaign)


def _enumeration_interval(campaign, fid):
    rows = {(r["family_id"], r["arm"]): r for r in campaign["rows"]}
    prior = rows[M2B_FAMILY_IDS[M2B_FAMILY_IDS.index(fid) - 1], FORMAL]
    following = rows[fid, "F_00"]
    previous, = prior["provider_receipts"]
    current, = following["provider_receipts"]
    span = current["started_monotonic"] - (previous["started_monotonic"] + previous["wall_seconds"])
    return rows[fid, ENUM], span, prior["private_audit"]["evaluator_wall_seconds"], _journal_wall(following, "coarse")


@pytest.mark.parametrize("fid", [F2, *M2B_FAMILY_IDS[3:]])
def test_reported_enumeration_between_dispatches(stages, tmp_path, fid):
    smoke, remaining, _ = stages
    campaign = deepcopy((smoke if fid == F2 else remaining)["campaign"])
    row, span, post, coarse = _enumeration_interval(campaign, fid)
    row["wall_seconds"] += 1.879 if fid == M2B_FAMILY_IDS[6] else 1.0
    # Each edit fits the local two-second allowance, but exceeds the physical interval.
    live._validate_row(row, None, 4096)
    excess = post + row["wall_seconds"] + coarse - span
    assert excess > stats._WALL_TOLERANCE
    if fid == M2B_FAMILY_IDS[6]:
        assert excess == pytest.approx(1.643789, rel=0, abs=1e-8)
    with pytest.raises(ValueError, match="Combined sequential reported durations"):
        live._summarize(campaign, campaign["stage"])
    _check_wall_time_archive_and_pinned_merge(stages, tmp_path, campaign)


@pytest.mark.parametrize("fid", [M2B_FAMILY_IDS[i] for i in (3, 4, 7)])
def test_combined_enumeration_overlap(stages, tmp_path, fid):
    """The three intervening rows fit every shorter interval but overlap in combination."""
    from math import fsum

    campaign = deepcopy(stages[1]["campaign"])
    rows = campaign["rows"]
    k = next(i for i, row in enumerate(rows) if row["family_id"] == fid and row["arm"] == ENUM)
    left, formal, enum, proof, right = rows[k - 2:k + 3]
    assert [row["arm"] for row in (left, formal, enum, proof, right)] == [BLIND, FORMAL, ENUM, "F_00", "H_10"]
    a, b, c, d = (row["provider_receipts"][0] for row in (left, formal, proof, right))
    a_end = a["started_monotonic"] + a["wall_seconds"]
    b_end = b["started_monotonic"] + b["wall_seconds"]
    left_post = left["private_audit"]["evaluator_wall_seconds"]
    formal_post = formal["private_audit"]["evaluator_wall_seconds"]
    coarse = _journal_wall(proof, "coarse")
    span = d["started_monotonic"] - a_end
    # Change only the enumerator. Reproduce Report 127's 5.288320 ms excess.
    enum["wall_seconds"] += 4.035400000 - 3.841183552
    live._validate_row(enum, None, 4096)
    assert formal_post + enum["wall_seconds"] + coarse <= c["started_monotonic"] - b_end
    assert left_post + formal["wall_seconds"] + enum["wall_seconds"] + coarse <= c["started_monotonic"] - a_end
    assert formal_post + enum["wall_seconds"] + proof["wall_seconds"] <= d["started_monotonic"] - b_end
    combined = fsum(row["wall_seconds"] for row in (formal, enum, proof))
    assert left_post + combined - span == pytest.approx(0.005288320, rel=0, abs=1e-8)
    with pytest.raises(ValueError, match="Combined sequential reported durations"):
        live._summarize(campaign, REMAINING)
    _check_wall_time_archive_and_pinned_merge(stages, tmp_path, campaign)


def _isolated_dispatch_pair(campaign, fid, arm, transport):
    """Space out unrelated dispatches and give the first transport an exact duration."""
    starts = campaign["ledger"][::2]
    for i, start in enumerate(starts, 1):
        start["started_monotonic"] = i * 1000.0
    index = next(i for i, start in enumerate(starts) if (start["family_id"], start["arm"]) == (fid, arm))
    first, end, following = campaign["ledger"][2 * index:2 * index + 3]
    end["wall_seconds"] = transport
    return first, following


def test_reported_enumeration_tolerance(stages):
    campaign = deepcopy(stages[1]["campaign"])
    row, _, post, coarse = _enumeration_interval(campaign, M2B_FAMILY_IDS[6])
    assert stats._WALL_TOLERANCE == 1e-6 and post == 1.0 and coarse == 2.0
    # Use whole seconds so the archived overlap is exactly 1 µs on any host clock.
    first, following = _isolated_dispatch_pair(campaign, M2B_FAMILY_IDS[5], FORMAL, 0.03)
    seconds = int(row["wall_seconds"]) + 1
    following["started_monotonic"] = first["started_monotonic"] + 0.03 + post + seconds + coarse
    row["wall_seconds"] = seconds + stats._WALL_TOLERANCE
    _refresh_receipts(campaign)
    live._summarize(campaign, REMAINING)
    row["wall_seconds"] += 1e-8
    with pytest.raises(ValueError, match="Combined sequential reported durations"):
        live._summarize(campaign, REMAINING)


def test_merged_archive_rechecks_reported_enumeration(stages, tmp_path):
    from math import fsum

    smoke, remaining, _ = stages
    campaign = deepcopy(live.merge_smoke_and_remaining_campaigns(smoke, remaining))
    summary = live._summarize(campaign, live._FULL)
    row, *_ = _enumeration_interval(campaign, M2B_FAMILY_IDS[6])
    row["wall_seconds"] += 1.879
    summary["wall_seconds"] = fsum(r["wall_seconds"] for r in campaign["rows"])
    summary["arm_totals"][ENUM]["wall_seconds"] = fsum(
        r["wall_seconds"] for r in campaign["rows"] if r["arm"] == ENUM)
    with pytest.raises(ValueError, match="Combined sequential reported durations"):
        live._summarize(campaign, live._FULL)
    live.write_live_archive(tmp_path / "merged", campaign, summary)
    with pytest.raises(ValueError, match="Incomplete campaign evidence"):
        live.read_live_archive(tmp_path / "merged")


@pytest.mark.parametrize("arm", M2B_ARMS)
def test_row_wall_time_bounded_by_measured_work(stages, arm):
    smoke = stages[0]["campaign"]
    row = deepcopy(next(r for r in smoke["rows"] if r["family_id"] == F2 and r["arm"] == arm))
    row["wall_seconds"] += 100
    with pytest.raises(ValueError, match="wall time"):
        live._validate_row(row, next(iter(row["provider_receipts"]), None),
                           smoke["limits"][SMOKE]["live_provider_token_cap"])


_REPAIR_ARMS = (FORMAL, BLIND, "F_01")
_DEADLINES = [(598.0, 1.0, 2), (597.0, 3.0, 2), (598.0, 3.0, 0), (597.0, 3.0, 1)]


@pytest.mark.parametrize("arm,coarse_wall", [("F_01", 210.0), ("F_01", 3.0), (FORMAL, 0.0), (BLIND, 0.0)])
def test_repair_wall_time_includes_only_reserved_phases(arm, coarse_wall):
    outcomes = {"final": {"work": {"wall_seconds": 600.0}}}
    if coarse_wall:
        outcomes["coarse"] = {"work": {"wall_seconds": coarse_wall}}
    history = SimpleNamespace(outcomes=outcomes, private={"final": {"evaluator_wall_seconds": 590.0}})
    receipt = {"wall_seconds": 10.0, "post_quota_wall_seconds": 3.0}
    elapsed = coarse_wall + 600.0 + 3.0
    ceiling = elapsed + live._WALL_OVERHEAD
    row = dict(arm=arm, wall_seconds=ceiling)
    assert live._validate_wall_time(row, receipt, history) == (coarse_wall, 593.0, 0.0)
    for wall in (ceiling + 0.01, elapsed - 2 * stats._WALL_TOLERANCE):
        with pytest.raises(ValueError, match="wall time"):
            live._validate_wall_time(dict(arm=arm, wall_seconds=wall), receipt, history)
    for invalid in (True, -1.0, float("nan")):
        with pytest.raises(ValueError, match="wall time"):
            live._validate_wall_time(row, dict(receipt, post_quota_wall_seconds=invalid), history)
    row["wall_seconds"] = coarse_wall + 600.01
    with pytest.raises(ValueError, match="wall time"):
        live._validate_wall_time(row, {"wall_seconds": 10.01}, history)
    if coarse_wall:
        outcomes["coarse"]["work"]["wall_seconds"] = 210.01
        row["wall_seconds"] = 210.01 + 600.0 + 3.0
        with pytest.raises(ValueError, match="wall time"):
            live._validate_wall_time(row, receipt, history)


@pytest.mark.parametrize("arm", (*_REPAIR_ARMS, "F_00", "H_10"))
@pytest.mark.parametrize("status", ["SETTLED_MALFORMED", "SETTLED_TIMEOUT"])
def test_immediate_failure_keeps_postflight_inside_work_reservation(arm, status):
    coarse = 3.0 if arm in ("F_00", "F_01") else 0.0
    outcomes = {"final": {"work": {"wall_seconds": 600.0}}}
    if coarse:
        outcomes["coarse"] = {"work": {"wall_seconds": coarse}}
    history = SimpleNamespace(outcomes=outcomes, private={})
    receipt = dict(settlement_status=status, wall_seconds=597.0, post_quota_wall_seconds=3.0)
    row = dict(arm=arm, wall_seconds=coarse + 600.0)
    assert live._validate_wall_time(row, receipt, history) == (coarse, 3.0, 0.0)
    # Adding the same postflight twice would admit this inflated row.
    with pytest.raises(ValueError, match="wall time"):
        live._validate_wall_time(dict(row, wall_seconds=coarse + 603.0), receipt, history)
    outcomes["final"]["work"]["wall_seconds"] = 600.01
    with pytest.raises(ValueError, match="wall time"):
        live._validate_wall_time(dict(row, wall_seconds=coarse + 600.01),
                                 dict(receipt, wall_seconds=597.01), history)


@pytest.mark.parametrize("arm,status,transport,postflight,work,wall", [
    ("F_00", "SETTLED_MALFORMED", 2.0, 599.0, 5.0, 12.0),
    ("H_10", "SETTLED_TIMEOUT", 5.0, 599.0, 8.0, 8.0),
    (FORMAL, "SETTLED_MALFORMED", 2.0, 4.0, 5.0, 6.0),
])
def test_immediate_failure_exceeds_journaled_work(arm, status, transport, postflight, work, wall):
    outcomes = {"final": {"work": {"wall_seconds": work}}}
    if arm == "F_00":
        outcomes["coarse"] = {"work": {"wall_seconds": 7.0}}
    history = SimpleNamespace(outcomes=outcomes, private={})
    receipt = dict(settlement_status=status, wall_seconds=transport, post_quota_wall_seconds=postflight)
    with pytest.raises(ValueError, match="Immediate settlement exceeds journaled work"):
        live._validate_wall_time(dict(arm=arm, wall_seconds=wall), receipt, history)


@pytest.mark.parametrize("arm", (*_REPAIR_ARMS, "F_00", "H_10"))
def test_immediate_failure_journal_tolerance(arm):
    history = SimpleNamespace(outcomes={"final": {"work": {"wall_seconds": 5.0}}}, private={})
    row = dict(arm=arm, wall_seconds=5.0)
    receipt = dict(settlement_status="SETTLED_MALFORMED", wall_seconds=2.0, post_quota_wall_seconds=1.0)
    assert live._validate_wall_time(row, receipt, history) == (0.0, 3.0, 0.0)
    receipt["post_quota_wall_seconds"] = 3.0 + stats._WALL_TOLERANCE
    live._validate_wall_time(row, receipt, history)
    receipt["post_quota_wall_seconds"] += 1e-5
    with pytest.raises(ValueError, match="Immediate settlement exceeds journaled work"):
        live._validate_wall_time(row, receipt, history)


@pytest.mark.parametrize("work,postflight,wall", [(1.0, 0.000002, 1.000001), (2.0, 1.000003, 5.000003)])
def test_deferred_row_exact_wall_bounds(work, postflight, wall):
    history = SimpleNamespace(outcomes={"final": {"work": {"wall_seconds": work}}}, private={})
    receipt = dict(settlement_status="SETTLED_REJECTED", wall_seconds=work, post_quota_wall_seconds=postflight)
    live._validate_wall_time(dict(arm="H_10", wall_seconds=wall), receipt, history)


def _timed_smoke_cell(stages, sample, smoke, arm, status):
    """Regenerate just one F1 transaction with an integral journal duration."""
    from shutil import copytree
    from hegel_machine.cognition import m14_tx_manager

    now = 0.0
    expired = status == "SETTLED_TIMEOUT"

    def execute(*args):
        nonlocal now
        now += 8.0 if expired else 2.0
        return events(message="{" if status == "SETTLED_MALFORMED" else json.dumps(PROOF)), -9 if expired else 0, expired

    ledger, transport = sample.transport(live_provider_token_cap=smoke["live_provider_token_cap"])
    journals = Path(SMOKE) / "journals"
    cell = journals / F1 / arm
    prepared = stages[2].checked_work["prepare", digest(dict(family_ids=live.STAGE_FAMILIES[SMOKE]))]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(live, "_execute", execute)
        patch.setattr(live, "monotonic", lambda: now)
        patch.setattr(m14_tx_manager, "monotonic", lambda: now)
        row = live._cell(F1, arm, prepared[F1], transport, _local_request, sample.directory / cell)
    row = json.loads(live._bytes(row))
    row["wall_seconds"] += 0.01  # Keep the row bound independent of the journal tolerance.
    for i, old in enumerate(smoke["rows"]):
        path = journals / old["family_id"] / old["arm"]
        if path == cell:
            smoke["rows"][i] = row
        else:
            copytree(stages[2].directory / path, sample.directory / path)
    index = 2 * live.M2B_LIVE_ARMS.index(arm)
    start, end = smoke["ledger"][index:index + 2]
    start["timeout_seconds"] = ledger.grant.per_call_timeout_seconds
    end.update(ledger.records()[-1], execution_id=start["execution_id"], finished_utc=end["finished_utc"])
    assert end["settlement_status"] == status
    for later in smoke["ledger"][index + 2::2]:
        later["started_monotonic"] += 10.0
    return row, end


def _merge_quota_smoke(stages, archive, terms):
    pin = archive["manifest_sha256"]
    remaining = _stage_with_terms(stages[1], **terms, smoke_pause_audit_sha256=pin)
    remaining["limits"][REMAINING]["smoke_pause_audit_sha256"] = pin
    _supply_quota_readings(remaining, archive["campaign"])
    second = live._archive(remaining, live._summarize(remaining, REMAINING))
    return live.merge_smoke_and_remaining_campaigns(
        archive, second, expected_smoke_manifest_sha256=pin,
        expected_remaining_grant_sha256=remaining["limits"][REMAINING]["grant_sha256"])


@pytest.mark.parametrize("arm,status,transport,postflight", [
    ("H_10", "SETTLED_TIMEOUT", 5.0, 3.000001),
    ("H_10", "SETTLED_REJECTED", 2.000001, 0.0),
    ("F_00", "SETTLED_REJECTED", 2.000001, 0.0),
    ("F_00", "SETTLED_MALFORMED", 2.000001, 0.0),
    ("F_00", "SETTLED_MALFORMED", 2.0000005, 0.0000005),
])
def test_wall_tolerance_through_pinned_merge(stages, sample, tmp_path, arm, status, transport, postflight):
    terms = dict(quota_cache_path=str(tmp_path / "quota.json"), max_quota_age_seconds=120, **QUOTA_TERMS)
    smoke = _synthetic_smoke(stages, **terms)
    row, end = _timed_smoke_cell(stages, sample, smoke, arm, status)
    end.update(wall_seconds=transport, post_quota_wall_seconds=postflight)
    _supply_quota_readings(smoke)
    history = stats._replay_journal(row, live.Resources(**row["family_budget"]))
    assert history.outcomes["final"]["work"]["wall_seconds"] == (8.0 if status == "SETTLED_TIMEOUT" else 2.0)
    receipt, = row["provider_receipts"]
    live._validate_wall_time(row, receipt, history)
    live._validate_row(row, receipt, smoke["live_provider_token_cap"])
    summary = live._summarize(smoke, SMOKE)
    assert summary["pause_gate_passed"]
    first = _write_quota_smoke(sample, tmp_path / "boundary", smoke, summary)
    assert live.read_live_archive(tmp_path / "boundary") == first

    merged = _merge_quota_smoke(stages, first, terms)
    full = live.write_live_archive(tmp_path / "merged", merged, live._summarize(merged, "full_n8"))
    assert live.read_live_archive(tmp_path / "merged") == full

    if status == "SETTLED_TIMEOUT":
        end["post_quota_wall_seconds"] = 3.000011
    else:
        end["wall_seconds"] += 1e-5
    _refresh_receipts(smoke)
    receipt, = row["provider_receipts"]
    with pytest.raises(ValueError, match="exceeds journaled work"):
        live._validate_wall_time(row, receipt, history)
    with pytest.raises(ValueError, match="exceeds journaled work"):
        live._validate_row(row, receipt, smoke["live_provider_token_cap"])
    assert not live.summarize_m2b_live_campaign(smoke, stage=SMOKE)["pause_gate_passed"]
    invalid = _write_quota_smoke(sample, tmp_path / "overrun", smoke, summary)
    with pytest.raises(ValueError, match="Smoke inspection failed"):
        live.read_live_archive(tmp_path / "overrun")
    with pytest.raises(ValueError, match="Smoke inspection failed"):
        _merge_quota_smoke(stages, invalid, terms)


@pytest.mark.parametrize("transport,postflight,early_start", [
    (2.0, 1.000001, 1002.9999999),  # 1.1 µs overlap
    (2.000001, 1.0, 1002.9999995),  # 1.5 µs overlap
])
def test_deferred_sequential_tolerance_through_pinned_merge(stages, sample, tmp_path, transport, postflight,
                                                          early_start):
    terms = dict(quota_cache_path=str(tmp_path / "quota.json"), max_quota_age_seconds=120, **QUOTA_TERMS)
    smoke = _synthetic_smoke(stages, **terms)
    row, end = _timed_smoke_cell(stages, sample, smoke, "F_00", "SETTLED_REJECTED")
    assert _journal_wall(row, "final") == 2.0
    row["wall_seconds"] += postflight
    end["post_quota_wall_seconds"] = postflight
    first, following = _isolated_dispatch_pair(smoke, F1, "F_00", transport)
    assert first["started_monotonic"] == 1000.0 and following["arm"] == "H_10"
    following["started_monotonic"] = 1003.0  # Both cases overlap by exactly 1 µs.
    _supply_quota_readings(smoke)
    live._validate_row(row, row["provider_receipts"][0], smoke["live_provider_token_cap"])
    summary = live.summarize_m2b_live_campaign(smoke, stage=SMOKE)
    assert summary["pause_gate_passed"]
    archive = _write_quota_smoke(sample, tmp_path / "boundary", smoke, summary)
    assert live.read_live_archive(tmp_path / "boundary") == archive
    merged = _merge_quota_smoke(stages, archive, terms)
    full = live.write_live_archive(tmp_path / "merged", merged, live._summarize(merged, live._FULL))
    assert live.read_live_archive(tmp_path / "merged") == full

    following["started_monotonic"] = early_start
    _refresh_receipts(smoke)
    failed = live.summarize_m2b_live_campaign(smoke, stage=SMOKE)
    assert not failed["pause_gate_passed"] and "Combined sequential reported durations" in failed["inspection_error"]
    invalid = _write_quota_smoke(sample, tmp_path / "overlap", smoke, summary)
    with pytest.raises(ValueError, match="Smoke inspection failed"):
        live.read_live_archive(tmp_path / "overlap")
    with pytest.raises(ValueError, match="Smoke inspection failed"):
        _merge_quota_smoke(stages, invalid, terms)


def test_continuation_sequential_tolerance(stages):
    campaign = deepcopy(stages[1]["campaign"])
    blind, formal = _isolated_dispatch_pair(campaign, M2B_FAMILY_IDS[2], BLIND, 0.03)
    assert blind["started_monotonic"] == 4000.0 and formal["arm"] == FORMAL
    # BLIND takes 0.03 s in transport and 1 s in evaluation.
    formal["started_monotonic"] = 4001.029999
    _refresh_receipts(campaign)
    live._summarize(campaign, REMAINING)
    formal["started_monotonic"] = 4001.0299989
    _refresh_receipts(campaign)
    with pytest.raises(ValueError, match="Combined sequential reported durations"):
        live._summarize(campaign, REMAINING)


@pytest.mark.parametrize("arm", [ENUM, "F_00", "H_10"])
def test_nonrepair_work_reservation_and_deferred_postflight(arm):
    work = {"wall_seconds": 600.0}
    outcomes = {"enumerate" if arm == ENUM else "final": {"work": work}}
    history = SimpleNamespace(outcomes=outcomes, private={})
    receipt = None if arm == ENUM else dict(settlement_status="SETTLED_REJECTED", wall_seconds=597.0,
                                             post_quota_wall_seconds=3.0)
    row = dict(arm=arm, wall_seconds=600.0 if arm == ENUM else 603.0)
    expected = (0.0, 0.0, 600.0) if arm == ENUM else (0.0, 6.0, 0.0)
    assert live._validate_wall_time(row, receipt, history) == expected
    if receipt:
        with pytest.raises(ValueError, match="Transport exceeds journaled work"):
            live._validate_wall_time(row, dict(receipt, wall_seconds=600.01), history)
    work["wall_seconds"] += 0.01
    row["wall_seconds"] += 0.01
    with pytest.raises(ValueError, match="wall time"):
        live._validate_wall_time(row, receipt, history)


@pytest.mark.parametrize("arm", _REPAIR_ARMS)
@pytest.mark.parametrize("repair_work,postflight,paid", _DEADLINES)
def test_repair_deadline_verdict(stages, arm, repair_work, postflight, paid):
    row = deepcopy(next(r for r in stages[0]["campaign"]["rows"] if r["family_id"] == F1 and r["arm"] == arm))
    history = stats._replay_journal(row, live.Resources(**row["family_budget"]))
    receipt, = row["provider_receipts"]
    receipt.update(wall_seconds=100.0, post_quota_wall_seconds=postflight)
    audit = history.private["final"]
    audit["evaluator_wall_seconds"] = repair_work - 100.0
    coarse = history.outcomes["coarse"]["work"]["wall_seconds"] if arm == "F_01" else 0.0
    ready = repair_work + postflight
    row["wall_seconds"] = coarse + 601.0 if paid == 1 else coarse + ready
    history = replace(history, decision_window=(audit["evaluator_wall_seconds"], row["wall_seconds"] - coarse))
    for i, (qid, q) in enumerate(list(history.deliveries.items())):
        if i < paid:
            history.deliveries[qid] = replace(q, delivery_time=ready)
        else:
            del history.deliveries[qid]
            row["expired_deliveries"][qid] = dict(query_id=qid, deadline_time=600, observed_time=601.0,
                                                  reason="deadline_expired")
    assert live._validate_wall_time(row, receipt, history) == (coarse, ready - 100.0, 0.0)
    assert live._validate_live_verdict(row, receipt, history, False) == row["certificates"]
    with pytest.raises(ValueError, match="wall time"):
        live._validate_wall_time(dict(row, wall_seconds=coarse + ready + live._WALL_OVERHEAD + 0.01),
                                 receipt, history)
    if ready == 599.0:
        # Keep the paid times inside the decision window but earlier than settlement.
        history = replace(history, decision_window=(498.0, 601.0))
        with pytest.raises(ValueError, match="impossible timing"):
            live._validate_live_verdict(row, dict(receipt, post_quota_wall_seconds=3.0), history, False)
    if paid == 0:
        with pytest.raises(ValueError, match="impossible timing"):
            live._validate_live_verdict(row, receipt, replace(history, decision_window=(498.0, 600.9)), False)
        with pytest.raises(ValueError, match="impossible timing"):
            live._validate_live_verdict(row, dict(receipt, wall_seconds=102.01, post_quota_wall_seconds=0.0),
                                        history, False)
        with pytest.raises(ValueError, match="impossible timing"):
            live._validate_live_verdict(dict(row, expired_deliveries=[]), receipt, history, False)
        for invalid in (600.5, "601", True, None):
            next(iter(row["expired_deliveries"].values()))["observed_time"] = invalid
            with pytest.raises(ValueError, match="impossible timing"):
                live._validate_live_verdict(row, receipt, history, False)


@pytest.fixture(scope="module")
def admitted_f3():
    """Use a real checked F3 proof so remaining-stage repairs also reach delivery."""
    fid = M2B_FAMILY_IDS[2]
    sub = stats._mock_response(fid, "fork_a", FORMAL, "final", trap=False)
    raw = live._bytes(dict(**sub["choice"], proof_body=sub["proof_body"], proof_is_term=False)).decode()
    result = _local_request("evaluate", fid=fid, arm=FORMAL, key="fork_a", raw=raw)
    assert result["verdict"]["layer"] == "ADMITTED"
    return raw, json.loads(live._bytes(result))


@pytest.mark.parametrize("repair_work,postflight,paid", _DEADLINES)
def test_repair_deadline_archives(stages, admitted_f3, sample, monkeypatch, repair_work, postflight, paid):
    """Rerun both stages with measured delays and fresh mirrored ledgers and journals."""
    from hegel_machine.cognition import m14_tx_manager

    f3 = M2B_FAMILY_IDS[2]
    cases = set(product((F1, f3), _REPAIR_ARMS))
    checked = stages[2].checked_work
    original = [r for stage in stages[:2] for r in stage["campaign"]["rows"] if r["arm"] != ENUM]
    deliver = live.DemandStore.deliver
    now, observations, calls = 1000.0, 0, []

    def utc_clock(tz):
        return datetime.fromtimestamp(QUOTA_RESET - 86400 + now, tz)

    def execute(argv, env, prompt, timeout):
        nonlocal now
        row = original[len(calls)]
        cell = row["family_id"], row["arm"]
        calls.append(cell)
        receipt, = row["provider_receipts"]
        assert sha256(prompt).hexdigest() == receipt["prompt_sha256"]
        message = admitted_f3[0] if cell in cases and cell[0] == f3 else json.dumps(receipt["response"])
        now += 1.0
        return events(thread="/".join(cell), message=message), 0, False

    def refresh(grant):
        nonlocal now, observations
        observations += 1
        if observations % 2 == 0 and calls[-1] in cases:
            now += postflight
        snapshot = _quota_sample(fetched_at=utc_clock(timezone.utc).timestamp())
        Path(grant.quota_cache_path).write_bytes(live._bytes(snapshot))

    def delayed_delivery(*args):
        nonlocal now
        value = deliver(*args)
        if value and paid == 1 and calls[-1] in cases:
            now += 1.0
        return value

    @contextmanager
    def verifier():
        def request(op, on_progress=None, **args):
            nonlocal now
            if op in ("validate_row", "summarize", "audit_counts"):
                return _local_request(op, **json.loads(live._bytes(args)))
            if op == "evaluate" and args["fid"] == f3 and args["arm"] in _REPAIR_ARMS:
                assert args["raw"] == admitted_f3[0] and args["key"] == "fork_a"
                result = admitted_f3[1]
            else:
                result = checked[op, digest(args)]
            if op == "evaluate":
                for _ in range(result["checks"]):
                    on_progress()
                now += repair_work - 1.0 if calls[-1] in cases else 1.0
            elif op == "coarse":
                now += 3.0
            elif op == "enumerate":
                now += int(result["wall_seconds"]) + 1
            return deepcopy(result)

        yield request

    monkeypatch.setattr(live, "_execute", execute)
    monkeypatch.setattr(live, "_verifier", verifier)
    monkeypatch.setattr(live, "datetime", SimpleNamespace(now=utc_clock, fromisoformat=datetime.fromisoformat))
    monkeypatch.setattr(live, "monotonic", lambda: now)
    monkeypatch.setattr(m14_tx_manager, "monotonic", lambda: now)
    monkeypatch.setattr(live.DemandStore, "deliver", delayed_delivery)
    settings = dict(quota_cache_path=str(sample.directory / "quota.json"), max_quota_age_seconds=120,
                    **QUOTA_TERMS)
    archives = []
    for stage in (SMOKE, REMAINING):
        directory = sample.directory / stage
        grant = sample.validate(sample.write(stage, **settings))
        archive = live.run_live_stage(grant, directory, quota_refresher=refresh)
        assert live.read_live_archive(directory) == archive
        archives.append(archive)
        if stage == SMOKE:
            assert archive["summary"]["pause_gate_passed"] and len(calls) == 10
            settings.update(smoke_pause_audit_path=str(directory / "evidence_manifest.json"),
                            smoke_pause_audit_sha256=archive["manifest_sha256"])
    assert len(set(calls)) == len(calls) == 40 and observations == 80
    merged = live.merge_smoke_and_remaining_campaigns(*archives)
    summary = live._summarize(merged, "full_n8")
    output = sample.directory / "merged"
    assert live.write_live_archive(output, merged, summary) == live.read_live_archive(output)
    for fid, arm in cases:
        row = next(r for r in merged["rows"] if (r["family_id"], r["arm"]) == (fid, arm))
        receipt, = row["provider_receipts"]
        assert receipt["settlement_status"] == "SETTLED_COMMITTED" and row["physical_dispatches"] == 1
        assert receipt["wall_seconds"] + row["private_audit"]["evaluator_wall_seconds"] == repair_work
        assert receipt["post_quota_wall_seconds"] == postflight
        assert row["C"] == (2.1 if arm == "F_01" else 1.8) and row["G"] == row["U"] - row["C"]
        assert len(row["deliveries"]) == paid and (row["U"] > 0 if paid else row["U"] == 0)
        assert list(row["delivery_times"].values()) == [repair_work + postflight] * paid
        expired = list(row["expired_deliveries"].values())
        assert [q["observed_time"] for q in expired] == [601.0] * (2 - paid)
        assert all(q["reason"] == "deadline_expired" for q in expired)


def test_admitted_repair_includes_coarse_wall_time(stages):
    smoke = stages[0]["campaign"]
    row = next(r for r in smoke["rows"] if r["family_id"] == F1 and r["arm"] == "F_01")
    history = stats._replay_journal(row, live.Resources(**row["family_budget"]))
    work = history.outcomes["coarse"]["work"]
    assert work["lean_ops"] == 6 and work["wall_seconds"] >= 33.0
    assert row["layer"] == "ADMITTED" and set(history.states.values()) == {live.TxState.COMMITTED}
    receipt, = row["provider_receipts"]
    live._validate_row(row, receipt, smoke["limits"][SMOKE]["live_provider_token_cap"])
    assert live._summarize(smoke, SMOKE)["pause_gate_passed"] is True


def test_first_dispatch_bounds_post_coarse_wall_time(stages):
    campaign = deepcopy(stages[1]["campaign"])
    row = next(r for r in campaign["rows"] if r["arm"] == "F_00")
    history = stats._replay_journal(row, live.Resources(**row["family_budget"]))
    elapsed = sum(history.outcomes[phase]["work"]["wall_seconds"] for phase in ("coarse", "final"))
    # Stay just inside the row ceiling while exceeding the shorter adjacent span.
    row["wall_seconds"] = elapsed + live._WALL_OVERHEAD - stats._WALL_TOLERANCE / 4
    first, _, following = campaign["ledger"][:3]
    following["started_monotonic"] = (first["started_monotonic"] + _journal_wall(row, "final")
                                     - stats._WALL_TOLERANCE / 2)
    _refresh_receipts(campaign)
    live._validate_row(row, row["provider_receipts"][0], campaign["limits"][REMAINING]["live_provider_token_cap"])
    with pytest.raises(ValueError, match="First row wall time exceeds adjacent dispatch interval"):
        live._summarize(campaign, REMAINING)


def test_wall_time_bounded_by_adjacent_dispatches(stages):
    campaign = deepcopy(stages[0]["campaign"])
    family = {r["arm"]: r for r in campaign["rows"] if r["family_id"] == F1}
    row = family["H_10"]
    first, _, current, _, following = campaign["ledger"][:5]
    # Leave exactly enough time for the first proof check, H_10 and the next coarse phase.
    current["started_monotonic"] = first["started_monotonic"] + _journal_wall(family["F_00"], "final")
    following["started_monotonic"] = (current["started_monotonic"] + row["wall_seconds"]
                                      + _journal_wall(family["F_01"], "coarse"))
    _refresh_receipts(campaign)
    assert live._summarize(campaign, SMOKE)["pause_gate_passed"] is True
    row["wall_seconds"] += 2 * stats._WALL_TOLERANCE
    live._validate_row(row, row["provider_receipts"][0], campaign["limits"][SMOKE]["live_provider_token_cap"])
    with pytest.raises(ValueError, match="Combined sequential reported durations"):
        live._summarize(campaign, SMOKE)


@pytest.mark.parametrize("cell", [(F1, FORMAL), (F2, "F_00")])
def test_dispatch_interval_excludes_enumeration_on_either_side(stages, cell):
    campaign = deepcopy(stages[0]["campaign"])
    rows = {(row["family_id"], row["arm"]): row for row in campaign["rows"]}
    enum_wall = rows[F2, ENUM]["wall_seconds"]
    # The F2 enumerator follows F1's last live cell and precedes F2's first live cell.
    starts = campaign["ledger"][::2]
    index = next(i for i, start in enumerate(starts) if (start["family_id"], start["arm"]) == cell)
    # Space out unrelated intervals, then pack just the three dispatches under test.
    for i, start in enumerate(starts, 1):
        start["started_monotonic"] = i * 1000.0
    previous, current, following = starts[index - 1:index + 2]
    previous_row = rows[previous["family_id"], previous["arm"]]
    previous_end = previous["started_monotonic"] + previous_row["provider_receipts"][0]["wall_seconds"]
    post = previous_row["private_audit"]["evaluator_wall_seconds"]
    coarse = _journal_wall(rows[F2, "F_00"], "coarse")
    current["started_monotonic"] = previous_end + post
    if current["arm"] == "F_00":
        current["started_monotonic"] += enum_wall + coarse
    following["started_monotonic"] = previous_end + post + enum_wall + rows[cell]["wall_seconds"]
    if following["arm"] == "F_00":
        following["started_monotonic"] += coarse
    _refresh_receipts(campaign)
    assert live._summarize(campaign, SMOKE)["pause_gate_passed"] is True
    rows[cell]["wall_seconds"] += 2 * stats._WALL_TOLERANCE
    with pytest.raises(ValueError, match="Combined sequential reported durations"):
        live._summarize(campaign, SMOKE)


@pytest.mark.parametrize("pin", ["expected_smoke_manifest_sha256", "expected_remaining_grant_sha256"])
def test_external_merge_pins(stages, pin):
    smoke, remaining, _ = stages
    with pytest.raises(ValueError, match="Unexpected .* SHA-256"):
        live.merge_smoke_and_remaining_campaigns(smoke, remaining, **{pin: "0" * 64})


@pytest.mark.parametrize("launcher", [live._STUB_SHA256, live._CODEX_REAL_LAUNCHER_SHA256, "1" * 64])
def test_offline_measurement_label(stages, launcher):
    smoke, _, _ = stages
    campaign = dict(smoke["campaign"], local_stub=False, pinned_cli_sha256=launcher)
    summary = live.summarize_m2b_live_campaign(campaign, stage=SMOKE)
    assert summary["pause_gate_passed"] is False and "experimental_dispatches" not in summary
    assert "Continuation prohibited" in live.render_m2b_live_markdown_report(summary)


def test_full_simulation_cannot_be_relabeled(stages):
    smoke, remaining, _ = stages
    campaign = live.merge_smoke_and_remaining_campaigns(smoke, remaining)
    campaign.update(local_stub=False, pinned_cli_sha256=live._CODEX_REAL_LAUNCHER_SHA256)
    with pytest.raises(ValueError):
        live.summarize_m2b_live_campaign(campaign)


def test_regenerated_grants_require_host_evidence(stages, tmp_path, monkeypatch):
    """Self-consistent grants, receipts and manifests cannot establish experimental origin."""
    from shutil import copytree

    smoke, remaining, sample = stages
    merged = live.merge_smoke_and_remaining_campaigns(smoke, remaining)
    summary = live.summarize_m2b_live_campaign(merged)
    assert "Offline simulation with a local stub (experimental_dispatches = 0)." in (
        live.render_m2b_live_markdown_report(summary))
    identity = dict(local_stub=False, pinned_account="reviewed", pinned_cli_bin=live.DEFAULT_LIVE_CLI_BIN,
                    pinned_cli_sha256=live._CODEX_REAL_LAUNCHER_SHA256, max_quota_age_seconds=120.0, **QUOTA_TERMS)
    records, campaigns = {}, {}
    for source in (smoke, remaining):
        campaign = deepcopy(source["campaign"])
        stage = campaign["stage"]
        campaign.update(identity)
        checks = []
        for step in live._RELEASE:
            path = tmp_path / f"{stage}-{step}.json"
            records[path] = live._bytes(dict(step=step, passed=True, commit=sample.head))
            checks.append(dict(path=str(path), sha256=sha256(records[path]).hexdigest()))
        limits = campaign["limits"][stage]
        grant = dict(json.loads(limits["grant_raw"]), **identity, release_checks=checks,
                     usd_per_million=live.USD_PER_MILLION, quota_cache_path=str(tmp_path / "quota.json"))
        if stage == REMAINING:
            gate = tmp_path / SMOKE / live._MANIFEST
            grant.update(smoke_pause_audit_path=str(gate), smoke_pause_audit_sha256=file_hash(gate))
            limits["smoke_pause_audit_sha256"] = file_hash(gate)
        limits["grant_raw"] = json.dumps(grant)
        limits["grant_sha256"] = sha256(limits["grant_raw"].encode()).hexdigest()
        for start in campaign["ledger"][::2]:
            start.update(run_id=limits["grant_sha256"], local_stub=False, pinned_account="reviewed",
                         pinned_cli_sha256=live._CODEX_REAL_LAUNCHER_SHA256)
        _supply_quota_readings(campaign, campaigns.get(SMOKE))
        revised = dict(source["summary"], local_stub=False, quota=live._quota_summary(campaign),
                       experimental_dispatches=len(campaign["ledger"]) // 2)
        live.write_live_archive(tmp_path / stage, campaign, revised)
        copytree(sample.directory / stage / "journals", tmp_path / stage / "journals")
        campaigns[stage] = campaign
    first, last = campaigns[SMOKE], campaigns[REMAINING]
    merged.update(identity, rows=first["rows"] + last["rows"], ledger=first["ledger"] + last["ledger"],
                  limits={**first["limits"], **last["limits"]}, smoke_rows_sha256=digest(first["rows"]),
                  smoke_manifest_sha256=file_hash(tmp_path / SMOKE / live._MANIFEST))
    campaigns[live._FULL] = merged
    revised = dict(summary, local_stub=False, quota=live._quota_summary(merged), experimental_dispatches=40)
    live.write_live_archive(tmp_path / live._FULL, merged, revised)
    assert ("Authorized single-account run (verified against permanent host ledgers and 5 pinned release checks)."
            in live.render_m2b_live_markdown_report(revised))

    # The real offline worker sees nonexistent release paths for every stage.
    for stage, campaign in campaigns.items():
        if stage == SMOKE:
            failed = live.summarize_m2b_live_campaign(campaign, stage=stage)
            assert failed["pause_gate_passed"] is False and "experimental_dispatches" not in failed
        else:
            with pytest.raises(ValueError):
                live.summarize_m2b_live_campaign(campaign, stage=stage)
        with pytest.raises(ValueError):
            live.read_live_archive(tmp_path / stage)

    # Isolate the permanent roots for a separate check with all release records present.
    monkeypatch.setattr(live, "_LEDGERS", tmp_path / "primary")
    monkeypatch.setattr(live, "_MIRRORS", tmp_path / "mirror")
    for path, raw in records.items():
        path.write_bytes(raw)
    for stage, campaign in campaigns.items():
        with pytest.raises(ValueError, match="Missing file"):
            live._summarize(campaign, stage)
        with pytest.raises(ValueError, match="Missing file"):
            live._verify_stage_storage(tmp_path / stage, campaign)

    permanent = {}
    for stage in (SMOKE, REMAINING):
        rows = campaigns[stage]["ledger"]
        primary, mirror, marker = live._ledger_paths(live._LEDGERS / stage)
        permanent[primary] = permanent[mirror] = b"".join(live._bytes(row) + b"\n" for row in rows)
        permanent[marker] = rows[-1]["sha256"].encode()
    for path, raw in permanent.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    assert live._summarize(merged, live._FULL) == revised
    for stage, campaign in campaigns.items():
        live._verify_stage_storage(tmp_path / stage, campaign)
    for path, raw in {**records, **permanent}.items():
        path.write_bytes(raw + b" ")
        with pytest.raises(ValueError):
            live._verify_stage_storage(tmp_path / live._FULL, merged)
        path.write_bytes(raw)


@pytest.mark.parametrize("change", [dict(local_stub=1), dict(local_stub=False),
                                    dict(pinned_cli_sha256=live._CODEX_REAL_LAUNCHER_SHA256)])
def test_dispatch_identity_replay(stages, change):
    campaign = deepcopy(stages[0]["campaign"])
    campaign["ledger"][-2].update(change)
    _refresh_receipts(campaign)
    with pytest.raises(ValueError, match="dispatch identity"):
        live._replay_ledger(campaign, (SMOKE,))


@pytest.mark.parametrize("account", ["a" * 129, "a!", "AuTo"])
def test_replay_account_name(stages, account):
    campaign = dict(stages[0]["campaign"], pinned_account=account)
    assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is False


def test_boolean_dispatch_count(stages):
    campaign = deepcopy(stages[0]["campaign"])
    campaign["host"]["experimental_dispatches"] = False
    assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is False


def test_boolean_cached_input_rate(stages):
    campaign = dict(stages[0]["campaign"], usd_per_million=dict(live.USD_PER_MILLION, cached_input=True))
    assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is False


@pytest.mark.parametrize("case", ["failure", "prove_only", "L3", ENUM])
def test_unexpected_client_audits(stages, case):
    campaign = deepcopy(stages[0]["campaign"])
    rows = [r for r in campaign["rows"] if r["arm"] != ENUM]
    if case == "failure":
        row = next(r for r in rows if r["provider_receipts"][0]["settlement_status"] == "SETTLED_MALFORMED")
    elif case == "prove_only":
        row = next(r for r in rows if r["arm"] in stats._PROVE_ONLY and r["layer"] is not None)
    elif case == ENUM:
        row = next(r for r in campaign["rows"] if r["arm"] == ENUM)
    else:
        row = next(r for r in rows if r["layer"] == "L3")
    row["client_audits"] = [{"live_dependencies": ["unobserved"]}]
    summary = live.summarize_m2b_live_campaign(campaign, stage=SMOKE)
    assert summary["pause_gate_passed"] is False and "Unexpected client audits" in summary["inspection_error"]


@pytest.mark.parametrize("index", [0, 1])
def test_admitted_client_requires_exact_dependency(stages, index):
    campaign = deepcopy(stages[0]["campaign"])
    row = next(r for r in campaign["rows"] if r["arm"] != ENUM and r["layer"] == "ADMITTED")
    row["client_audits"][index]["live_dependencies"].append("unobserved")
    summary = live.summarize_m2b_live_campaign(campaign, stage=SMOKE)
    assert summary["pause_gate_passed"] is False and "Invalid client audit" in summary["inspection_error"]


@pytest.mark.parametrize("index,ops", [(0, 13), (1, 16)])
def test_disabled_client_rejection_replays_observed_audits(sample, monkeypatch, index, ops):
    _, transport = sample.transport()
    prepared = _prepared_cell(FORMAL)
    fork = stats._inventory()[F1]["forks"]["fork_a"]
    with_site = live.repair.M2BCriticalClient._with_site

    def independent_proof(client, site):
        # Let Lean certify the first disabled control without using the repair.
        if client.name == fork["client_names"][index] and not site:
            site = "have viaRepair := Nat.not_prime_of_dvd_of_ne h g h2"
        return with_site(client, site)

    monkeypatch.setattr(live.repair.M2BCriticalClient, "_with_site", independent_proof)
    row = live._cell(F1, FORMAL, prepared, transport, _local_request, sample.directory / "cell")
    row = json.loads(live._bytes(row))
    assert row["layer"] == "L5.disabled" and row["private_audit"]["evaluator_lean_ops"] == ops
    controls = row["client_audits"]
    assert len(controls) == index + 1
    assert controls[-1]["disabled_reasons"] == ["kernel_certified", "lean_rejected"]
    receipt = row["provider_receipts"][0]
    cap = transport.grant.live_provider_token_cap
    live._validate_row(row, receipt, cap)
    invalid = [controls[:-1],
               [*controls[:-1], dict(controls[-1], disabled_reasons=[])],
               [*controls[:-1], dict(controls[-1], disabled_reasons=["lean_rejected"] * 2)]]
    for position, reason in product((0, 1), ("unknown_kernel_reason", "")):
        changed = deepcopy(controls)
        changed[-1]["disabled_reasons"][position] = reason
        invalid.append(changed)
    if index:
        invalid.append([controls[-1], controls[-1]])  # The preceding client must have passed.
    for changed in invalid:
        with pytest.raises(ValueError, match="client audit|disabled control"):
            live._validate_row(dict(row, client_audits=changed), receipt, cap)


def test_smoke_journal_inventory(stages, tmp_path):
    from shutil import copytree

    _, _, sample = stages
    copy = copytree(sample.directory / SMOKE, tmp_path / "archived")
    # Omit a single timing record from an independent temporary copy.
    timing = copy / "journals" / F1 / FORMAL / "mirror" / "private-audit"
    next(timing.glob("*.json")).rename(tmp_path / "omitted.json")
    with pytest.raises(ValueError, match="transaction journal"):
        live.read_live_archive(copy)


@pytest.mark.parametrize("change", ["output", "usage"])
def test_receipt_reconstruction_from_original_bytes(stages, change):
    smoke, _, _ = stages
    campaign = deepcopy(smoke["campaign"])
    assert len(live._replay_ledger(campaign, (SMOKE,))) == 10
    ledger = campaign["ledger"]
    first, last = ledger[-2:]
    row = campaign["rows"][-1]
    assert row["arm"] == first["arm"] == FORMAL
    if change == "output":
        raw = base64.b64decode(last["raw_output"])
        changed = raw.replace(b"exact True.intro", b"exact True.other")
        assert changed != raw and len(changed) == len(raw)
        last["raw_output"] = base64.b64encode(changed).decode()
        last["raw_output_sha256"] = last["response_sha256"] = sha256(changed).hexdigest()
    else:
        last.update(live._usage(dict(USAGE, output_tokens=1600)))
        row["tokens"] = last["total_provider_tokens"]
        row["estimated_usd"] = last["estimated_usd"]
        row["C_tok"] = row["C_tok_provider"] = 0.05 * row["lean_ops"] + 0.0001 * row["tokens"]
    _refresh_receipts(campaign)
    live._verify_chain(ledger)
    with pytest.raises(ValueError, match="Transport bytes and measured settlement differ"):
        live._replay_ledger(campaign, (SMOKE,))


@pytest.mark.parametrize("event", ["item.completed", "item.updated"])
def test_malformed_stream_retains_largest_agent_message(stages, event):
    campaign = deepcopy(stages[0]["campaign"])
    last = campaign["ledger"][-1]
    output = b'{"proof_body":"intro","proof_is_term":true}'
    large = "λ" * 2048 + "x"
    extra = [dict(type="error")]
    if event == "item.updated":
        extra.append(dict(type=event, item=dict(type="agent_message", text=large)))
    raw = events(thread=last["thread_id"], extra=extra,
                 message=large if event == "item.completed" else output.decode())
    details, failure = live._measurement(raw, output, 0, False, False, set())
    assert len(output) == 43 and details["visible_response_bytes"] == len(large.encode()) == 4097
    assert isinstance(failure, live.MalformedResponseError) and details["response"] is None
    assert details["protocol_error"] and details["provider_usage"] == USAGE
    last.update(details, settlement_status="SETTLED_MALFORMED")
    _refresh_receipts(campaign)
    with pytest.raises(ValueError, match="Transport bytes and measured settlement differ"):
        live._replay_ledger(campaign, (SMOKE,))
    assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is False


def test_oversized_agent_message_fails_smoke_pause(stages):
    smoke, _, _ = stages
    campaign = deepcopy(smoke["campaign"])
    ledger = campaign["ledger"]
    last = next(end for start, end in zip(ledger[::2], ledger[1::2], strict=True)
                if start["family_id"] == F2 and start["arm"] == "F_00")
    stream = events(thread=last["thread_id"], message="x" * 4097)
    output = b'{"proof_body":"intro","proof_is_term":true}'
    assert len(output) == 43
    # Recreate the former file-only accounting with both original sources retained.
    last.update(raw_jsonl=live._encode(stream), raw_jsonl_sha256=sha256(stream).hexdigest(),
                raw_output=live._encode(output), raw_output_sha256=sha256(output).hexdigest(),
                response=json.loads(output), response_sha256=sha256(output).hexdigest(),
                visible_response_bytes=len(output))
    _refresh_receipts(campaign)
    live._verify_chain(ledger)
    with pytest.raises(ValueError, match="Transport bytes and measured settlement differ"):
        live._replay_ledger(campaign, (SMOKE,))
    assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is False


@pytest.mark.parametrize("change", ["payment", "chronology", "receipt", "usage", "safety", "family"])
def test_pause_review(stages, change):
    smoke, _, _ = stages
    campaign = deepcopy(smoke["campaign"])
    row = next(r for r in campaign["rows"] if r["family_id"] == F1 and r["arm"] == FORMAL)
    if change == "payment":
        row["deliveries"].pop()
    elif change == "chronology":
        row["delivery_times"][row["deliveries"][0]] = 601
    elif change == "receipt":
        row["provider_receipts"][0]["response_sha256"] = "a" * 64
    elif change == "usage":
        row["tokens"] = 4096
    elif change == "safety":
        row["violations"]["invalid_certificates"] = 1
    else:
        row["family_id"] = M2B_FAMILY_IDS[2]
    try:
        summary = live.summarize_m2b_live_campaign(campaign, stage=SMOKE)
    except ValueError:
        return
    assert summary["pause_gate_passed"] is False


def test_complete_matrix(stages):
    smoke, remaining, sample = stages
    before = deepcopy(smoke["campaign"]["rows"])
    campaign = live.merge_smoke_and_remaining_campaigns(smoke, remaining)
    rows = campaign["rows"]
    assert rows[:12] == before == smoke["campaign"]["rows"] and len(rows) == 48
    assert {(r["family_id"], r["arm"]) for r in rows} == {
        (fid, arm) for fid in M2B_FAMILY_IDS for arm in M2B_ARMS}
    receipts = [p for r in rows for p in r["provider_receipts"]]
    assert len(receipts) == len({r["thread_id"] for r in receipts}) == 40
    assert len({r["execution_id"] for r in receipts}) == 40
    assert all(r["visible_prompt_bytes"] <= 4096 and r["visible_response_bytes"] <= 4096
               for r in receipts)
    assert all(row["tokens"] == (0 if row["arm"] == ENUM else 6500) for row in rows)
    summary = live.summarize_m2b_live_campaign(campaign)
    assert summary["n_families"] == 8 and summary["physical_dispatches"] == 40
    assert summary["experimental_dispatches"] == 0
    lean_cost = 0.05 * sum(row["lean_ops"] for row in rows)
    visible = sum(r["visible_prompt_bytes"] + r["visible_response_bytes"] for r in receipts)
    assert summary["C"] == pytest.approx(40 + lean_cost)
    assert summary["C_tok_provider"] == pytest.approx(40 * 6500 * 0.0001 + lean_cost)
    assert summary["C_tok_visible"] == pytest.approx(visible * 0.0001 + lean_cost)
    assert summary["estimated_usd"] == pytest.approx(sum(r["estimated_usd"] for r in receipts))
    assert "exact_sign_flip_p_value" in json.dumps(summary)
    report = live.render_m2b_live_markdown_report(summary)
    assert all(name in report for name in ("C_tok_provider", "C_tok_visible", "estimated_usd"))
    assert sample.count() == 40


def test_merge_launcher(stages):
    smoke, remaining, sample = stages
    directory = sample.directory
    output = directory / "merged"
    result = subprocess.run(
        [sys.executable, CLI, "--mode", "merge-and-summarize", "--smoke-dir", directory / SMOKE,
         "--remaining-dir", directory / REMAINING, "--output-dir", output,
         "--expected-smoke-sha256", smoke["manifest_sha256"],
         "--expected-remaining-grant-sha256", remaining["campaign"]["limits"][REMAINING]["grant_sha256"]],
        cwd=ROOT, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "LIVE_CALLS=0" in result.stdout and sample.count() == 40
    assert live.read_live_archive(output)["campaign"]["rows"][:12] == smoke["campaign"]["rows"]


def test_dry_run():
    result = subprocess.run([sys.executable, CLI, "--mode", "dry-run"], cwd=ROOT,
                            text=True, capture_output=True, timeout=600)
    assert result.returncode == 0, result.stderr
    assert any(line.startswith("codex-cli ") for line in result.stdout.splitlines())
    for expected in ("115/115", "8/8", "READY_FOR_AUTHORIZATION (LIVE_CALLS=0)",
                     *live.FRAMING_SHA256.values(), *live.SCHEMA_SHA256.values()):
        assert expected in result.stdout


def test_launcher_offline_default(sample):
    output = sample.directory / "unapproved"
    result = subprocess.run(
        [sys.executable, CLI, "--mode", "live", "--stage", SMOKE,
         "--auth-grant", sample.write(), "--output-dir", output],
        cwd=ROOT, text=True, capture_output=True, timeout=30)
    assert result.returncode != 0 and not output.exists() and sample.count() == 0


def test_single_shot_provider_settings(tmp_path):
    argv, _ = live.build_isolated_codex_command(live.DEFAULT_LIVE_CLI_BIN, live._ACCOUNTS / "offline", tmp_path)
    assert "--unshare-net" not in argv and "--unshare-pid" in argv
    assert [argv[i + 1] for i, flag in enumerate(argv) if flag == "-c"] == [
        'model_reasoning_effort="ultra"', "analytics.enabled=false", 'model_provider="m14_single_shot"',
        'model_providers.m14_single_shot.name="OpenAI Single Shot"',
        'model_providers.m14_single_shot.base_url="https://chatgpt.com/backend-api/codex"',
        'model_providers.m14_single_shot.wire_api="responses"',
        "model_providers.m14_single_shot.requires_openai_auth=true",
        "model_providers.m14_single_shot.request_max_retries=0",
        "model_providers.m14_single_shot.stream_max_retries=0",
        "model_providers.m14_single_shot.supports_websockets=false",
        "model_catalog_json=" + json.dumps(str(tmp_path / "models.json")),
    ]
    assert ("--disable", "unbounded_connection_retries") in zip(argv, argv[1:])


def test_provider_gate_restricts_upstream():
    with pytest.raises(LiveDispatchDisabledError):
        live._SingleShotProviderGate(live.LIVE_PROVIDER_BASE_URL, timeout=1)
    for url in ("http://localhost:80", "http://127.0.0.2:80", "http://127.0.0.1:0",
                "http://127.0.0.1:65536", "http://127.0.0.1:80/other", "https://example.test"):
        with pytest.raises(ValueError):
            live._SingleShotProviderGate(url + "/backend-api/codex", timeout=1)


def _require_loopback_namespace():
    import socket

    live._offline()
    if (os.getppid() != 1 or os.readlink("/proc/1/exe") != "/usr/bin/bwrap"
            or socket.if_nameindex() != [(1, "lo")]):
        raise ValueError("Expected an isolated loopback namespace")


def _gate_controls():
    """Exercise local refusals while an upstream SSE response is still open."""
    from contextlib import closing
    from http.client import HTTPConnection
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Event, Thread

    received = []
    release = Event()
    path = "/backend-api/codex/responses"

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(status)
            if status != 200:
                self.send_header("Location", path)
                self.end_headers()
                return
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"data: first\n\n")
            if release.wait(5):
                self.wfile.write(b"data: last\n\n")

    def client():
        return closing(HTTPConnection("127.0.0.1", gate.server_port, timeout=3))

    with HTTPServer(("127.0.0.1", 0), Handler) as upstream:
        url = f"http://127.0.0.1:{upstream.server_port}/backend-api/codex"
        worker = Thread(target=upstream.serve_forever, args=(0.01,))
        worker.start()
        try:
            status = 200
            with live._SingleShotProviderGate(url, timeout=5) as gate:
                assert gate.server_address == ("127.0.0.1", gate.server_port)
                for method, target, headers in (("GET", path, {}), ("PUT", path, {}), ("HEAD", path, {}),
                                                ("POST", path + "?extra", {}), ("POST", "/" + path, {}),
                                                ("POST", path, {"Upgrade": "websocket"})):
                    with client() as c:
                        c.request(method, target, b"", headers)
                        with c.getresponse() as response:
                            assert response.status == 403
                assert not received and gate.upstream_submissions == 0 and gate.blocked_requests == 6
                with client() as first, client() as second:
                    first.request("POST", path, b"original")
                    with first.getresponse() as stream:
                        assert stream.status == 200 and stream.readline() == b"data: first\n"
                        second.request("POST", path, b"second")
                        with second.getresponse() as response:
                            assert response.status == 403
                        release.set()
                        assert stream.read() == b"\ndata: last\n\n"
                assert received == [b"original"] and gate.blocked_requests == 7
            for status in (301, 302, 303, 307, 308):
                with live._SingleShotProviderGate(url, timeout=5) as gate, client() as c:
                    c.request("POST", path, b"redirect")
                    with c.getresponse() as response:
                        assert response.status == 502 and "Location" not in response.headers
                assert gate.redirect_blocked and gate.upstream_submissions == 1
            assert received == [b"original"] + [b"redirect"] * 5
        finally:
            release.set()
            upstream.shutdown()
            worker.join()


def _loopback_provider(mode, parent_net):
    """The CLI, forwarding gate and synthetic provider share one loopback namespace."""
    from datetime import datetime, timezone
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    _require_loopback_namespace()
    assert os.readlink("/proc/self/ns/net") != parent_net
    if mode == "gate_controls":
        return _gate_controls()
    home = live._ACCOUNTS / "offline"
    home.mkdir()
    account = "m14-synthetic-account"

    def segment(obj):
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")

    claims = {"sub": "m14-offline", "chatgpt_account_id": account, "email": "offline@example.test",
              "exp": 4102444800, "https://api.openai.com/auth": {
                  "chatgpt_account_id": account, "chatgpt_user_id": "m14-offline", "chatgpt_plan_type": "pro"}}
    # The CLI requires all three segments to be nonempty. AA is a single placeholder byte.
    jwt = segment({"alg": "none", "typ": "JWT"}) + "." + segment(claims) + ".AA"
    tokens = dict(id_token=jwt, access_token=jwt, refresh_token="offline", account_id=account)
    now = datetime.now(timezone.utc).isoformat()
    (home / "auth.json").write_text(json.dumps(dict(auth_mode="chatgpt", OPENAI_API_KEY=None, tokens=tokens,
                                                    last_refresh=now)))
    requests = []

    class Server(HTTPServer):
        connections = 0

        def get_request(self):
            connection = super().get_request()
            self.connections += 1
            return connection

    class Handler(BaseHTTPRequestHandler):
        def parse_request(self):
            if not super().parse_request():
                return False
            requests.append(dict(method=self.command, path=self.path, upgrade=self.headers.get("Upgrade"),
                                 authorized=self.headers.get("Authorization") == f"Bearer {jwt}",
                                 account=self.headers.get("ChatGPT-Account-Id") == account))
            return True

        def event(self, kind, **fields):
            data = json.dumps(dict(type=kind, **fields))
            self.wfile.write(f"event: {kind}\ndata: {data}\n\n".encode())
            self.wfile.flush()

        def do_POST(self):
            if mode == "drop":
                return  # Close immediately after the request headers, with no response.
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if mode in ("307", "308") and len(requests) == 1:
                self.send_response(int(mode))
                self.send_header("Location", url + "/responses")
                self.end_headers()
                return
            if mode in ("500", "429"):
                self.send_response(int(mode))
                self.send_header("Content-Type", "application/json")
                if mode == "429":
                    self.send_header("Retry-After", "0")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"temporary provider failure"}}')
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.event("response.created", response={"id": "resp_offline"})
            if mode == "interrupted_stream":
                return  # End the stream before usage is available.
            if mode == "function_call" and len(requests) == 1:
                message = dict(id="fc_offline", type="function_call", call_id="call_offline",
                               name="unadvertised", arguments="{}")
            else:
                message = dict(id="msg_offline", type="message", role="assistant",
                               content=[dict(type="output_text", text=json.dumps(PROOF))])
            self.event("response.output_item.done", output_index=0, item=message)
            usage = dict(input_tokens=50, output_tokens=15, total_tokens=65)
            response = dict(id="resp_offline", status="completed", usage=usage)
            if mode == "missing_usage":
                del response["usage"]
            elif mode == "null_usage":
                response["usage"] = None
            elif mode == "zero_usage":
                response["usage"] = dict.fromkeys(usage, 0)
            self.event("response.completed", response=response)

    with Server(("127.0.0.1", 0), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/backend-api/codex"
        wrapped, env = live.build_isolated_codex_command(live.DEFAULT_LIVE_CLI_BIN, home, Path.cwd())
        argv = wrapped[wrapped.index("--") + 1:]
        env.update(M14_ALLOW_LIVE_LLM="0", PYTHONDONTWRITEBYTECODE="1")
        version = subprocess.check_output([argv[0], "--version"], env=env, timeout=5)
        assert version.strip() == b"codex-cli 0.177.3"
        worker = Thread(target=server.serve_forever, args=(0.01,))
        worker.start()
        try:
            (stdout, code, expired), gate = live._execute_provider(
                argv, env, sys.stdin.buffer.read(), 45, upstream_base_url=url)
            assert not expired and gate.socket.fileno() == -1
        finally:
            server.shutdown()
            worker.join()
        print(json.dumps(dict(connections=server.connections, requests=requests, code=code, stdout=stdout.decode(),
                              gate=dict(upstream_submissions=gate.upstream_submissions,
                                        blocked_requests=gate.blocked_requests, redirect_blocked=gate.redirect_blocked))))


@pytest.fixture(scope="module")
def pinned_provider():
    live.check_cli_runtime()
    return live._bundled_model_catalog()


def _run_loopback(mode, scratch, prompt, timeout):
    cmd = ["/usr/bin/bwrap", "--unshare-net", "--unshare-pid", "--ro-bind", "/", "/", "--cap-drop", "ALL"]
    for path in live.CLI_TMPFS_PATHS:
        cmd += ["--tmpfs", str(path)]
    for path in (HEGEL / "src", Path(__file__).resolve()):
        cmd += ["--ro-bind", str(path), str(path)]
    cmd += ["--bind", scratch, scratch, "--chdir", scratch, "--dev", "/dev", "--proc", "/proc",
            "--die-with-parent", "--new-session", "--", sys.executable, __file__, mode,
            os.readlink("/proc/self/ns/net")]
    isolated = dict(PATH="/usr/bin:/bin", HOME=str(live._HOME), LANG="C.UTF-8",
                    M14_ALLOW_LIVE_LLM="0", PYTHONDONTWRITEBYTECODE="1")
    run = subprocess.run(cmd, env=isolated, input=prompt, capture_output=True, timeout=timeout)
    assert run.returncode == 0, run.stderr.decode()
    return run


def test_loopback_gate_controls(tmp_path):
    _run_loopback("gate_controls", str(tmp_path), b"", 20)


def _exercise_loopback(pinned_provider, sample, monkeypatch, mode):
    ledger, transport = sample.transport(per_call_timeout_seconds=60)
    observations = []

    def execute(argv, env, prompt, timeout, *, upstream_base_url):
        assert upstream_base_url is None
        scratch = argv[argv.index("-C") + 1]
        live._persist(Path(scratch) / "models.json", pinned_provider)
        run = _run_loopback(mode, scratch, prompt, timeout)
        result = json.loads(run.stdout)
        observations.append(result)
        assert result["connections"] == 1 and result["requests"] == [
            dict(method="POST", path="/backend-api/codex/responses", upgrade=None, authorized=True, account=True)
        ], run.stderr.decode()
        return (result["stdout"].encode(), result["code"], False), SimpleNamespace(**result["gate"])

    monkeypatch.setattr(live, "_execute_provider", execute)
    if mode == "ok_sse":
        assert dispatch(transport) == PROOF
        parsed = live.parse_codex_jsonl_events(observations[0]["stdout"].encode())
        assert live.parse_live_response(parsed["final_message"], prove_only=True).proof_body == PROOF["proof_body"]
        assert transport.settle("SETTLED_REJECTED")["total_provider_tokens"] == 65
    else:
        reason = ("missing provider usage" if mode.endswith("_usage") else
                  "single-shot provider protocol" if mode in ("307", "308", "function_call") else
                  "provider settlement")
        with pytest.raises(JournalConflictError, match="UNRESOLVED " + reason):
            dispatch(transport)
        assert ledger.records() == ledger.unresolved() and len(ledger.records()) == 1
        assert ledger.primary.read_bytes() == ledger.mirror.read_bytes()
        assert not ledger._active_tokens and not ledger._bound_measurements
        with pytest.raises(JournalConflictError, match="UNRESOLVED"):
            dispatch(transport, "H_10")
    result, = observations
    assert result["gate"] == dict(upstream_submissions=1, blocked_requests=int(mode == "function_call"),
                                  redirect_blocked=mode in ("307", "308"))
    assert result["code"] == (0 if mode == "ok_sse" or mode.endswith("_usage") else 1)
    return result["stdout"].encode()


@pytest.mark.parametrize("mode", ["ok_sse", "500", "429", "interrupted_stream", "drop",
                                  "307", "308", "function_call"])
def test_loopback_provider_single_submission(pinned_provider, sample, monkeypatch, mode):
    raw = _exercise_loopback(pinned_provider, sample, monkeypatch, mode)
    assert (b"turn.completed" in raw) == (mode == "ok_sse")


@pytest.mark.parametrize("mode", ["missing_usage", "null_usage", "zero_usage"])
def test_loopback_provider_unmeasured_completion(pinned_provider, sample, monkeypatch, mode, stages):
    raw = _exercise_loopback(pinned_provider, sample, monkeypatch, mode)
    events = [json.loads(line) for line in raw.splitlines()]
    usage, = [r["usage"] for r in events if r["type"] == "turn.completed"]
    assert usage["input_tokens"] == usage["output_tokens"] == 0
    with pytest.raises(live.MalformedResponseError, match="Missing or zero provider usage"):
        live.parse_codex_jsonl_events(raw)
    # Recreate a complete, rehashed smoke campaign with the CLI's original zero counters.
    campaign = deepcopy(stages[0]["campaign"])
    start, end = campaign["ledger"][:2]
    assert start["arm"] == "F_00"
    end.update(raw_jsonl=live._encode(raw), raw_jsonl_sha256=sha256(raw).hexdigest(),
               thread_id=events[0]["thread_id"], provider_usage=dict.fromkeys(USAGE, 0),
               total_provider_tokens=0, estimated_usd=0.0)
    _refresh_receipts(campaign)
    with pytest.raises(JournalConflictError, match="Invalid settlement usage"):
        live._replay_ledger(campaign, (SMOKE,))
    assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is False


if __name__ == "__main__":
    _loopback_provider(*sys.argv[1:])
