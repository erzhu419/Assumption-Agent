"""Offline qualification of the single-shot M2-B transport and staged analysis."""

import base64
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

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


@pytest.fixture(scope="module", autouse=True)
def offline():
    assert os.environ["M14_ALLOW_LIVE_LLM"] == "0"
    assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1" and sys.dont_write_bytecode
    before = dispatch_snapshot()
    assert before["experimental_dispatches"] == 0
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
                        release_checks=records, usd_per_million=live.USD_PER_MILLION)
    obj = json.loads(path.read_bytes())
    assert live._grant_terms(path.read_text(), file_hash(path), False) == obj
    for change in (dict(pinned_cli_sha256="a" * 64), dict(pinned_account="offline"),
                   dict(pinned_cli_bin=str(sample.cli)), dict(usd_per_million={}),
                   dict(usd_per_million=dict(live.USD_PER_MILLION, cached_input=True)),
                   dict(release_checks=records[:-1]), dict(release_checks=records[::-1]),
                   dict(release_checks=[dict(records[0], path=" "), *records[1:]]),
                   dict(release_checks=[dict(records[0], sha256="wrong"), *records[1:]])):
        raw = json.dumps(dict(obj, **change))
        with pytest.raises(ValueError):
            live._grant_terms(raw, sha256(raw.encode()).hexdigest(), False)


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
        assert not ledger._active_tokens and ledger._latest_token is None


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
    zero_usage = dict(**live._usage(dict.fromkeys(USAGE, 0)), thread_id=None,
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
    envelope = {"previous", "sha256", "settlement_status", "post_quota_used_pct", "post_quota_resets_at"}
    return {key: value for key, value in end.items() if key not in envelope}


@pytest.mark.parametrize("timeout,wall", [(1.0, 1.015), (5.0, 5.014125)])
def test_foreign_timeout_cannot_settle_crashed_dispatch(sample, tmp_path_factory, monkeypatch, timeout, wall):
    details = _stub_timeout_receipt(tmp_path_factory, timeout, wall)
    source_id = details.pop("execution_id")
    ledger, transport = sample.transport("crash", per_call_timeout_seconds=5.0)
    prompt = live.live_prompt(F1, "fork_a", prove_only=True)
    now = 10.0
    execute = live._execute
    captured = []

    def observe_launch(*args):
        captured.append(ledger._latest_token)
        return execute(*args)

    monkeypatch.setattr(live, "_execute", observe_launch)
    with pytest.raises(JournalConflictError, match="UNRESOLVED"):
        transport.dispatch(F1, "a", "F_00", prompt, clock=lambda: now)
    outstanding, = ledger.unresolved()
    (eid, revoked), = captured
    assert eid == outstanding["execution_id"] != source_id and outstanding["timeout_seconds"] == 5.0
    now += 6.0  # Both receipts fit the elapsed interval of the target dispatch.
    before = ledger.primary.read_bytes()
    reopened = live.MirroredLiveDispatchLedger(ledger.directory, ledger.grant)
    conflict = "Crashed or reopened UNRESOLVED dispatch requires reconcile_abort"
    for target in (ledger, reopened):
        assert not target._active_tokens and target._latest_token is None
        for identity in ({}, dict(execution_id=source_id), dict(execution_id=eid)):
            for token in ({}, dict(settlement_token=revoked)):
                with pytest.raises(JournalConflictError, match=conflict):
                    target.finish(eid, "SETTLED_TIMEOUT", dict(details, **identity), **token)
                assert target.records() == target.unresolved() == [outstanding]
                assert target.primary.read_bytes() == target.mirror.read_bytes() == before
    with pytest.raises(JournalConflictError, match="UNRESOLVED"):
        dispatch(live.M2BLiveTransport(ledger.grant, reopened), "H_10")
    assert sample.count() == 1


def test_incomplete_timeout_revokes_settlement_token(sample, monkeypatch):
    ledger, transport = sample.transport()
    monkeypatch.setattr(live, "_execute", lambda *args: (b"", -9, True))
    with pytest.raises(TimeoutError, match="UNRESOLVED timeout without terminal usage"):
        dispatch(transport)
    assert ledger.unresolved() and not ledger._active_tokens and ledger._latest_token is None
    assert transport.pending is transport._settlement_token is None


def test_settlement_requires_single_use_dispatch_token(sample):
    ledger, transport = sample.transport()
    dispatch(transport)
    eid, details = transport.pending
    token = transport._settlement_token
    assert token is ledger._active_tokens[eid] and ledger._latest_token == (eid, token)
    outstanding = ledger.unresolved()
    for kwargs in ({}, dict(settlement_token=None), dict(settlement_token=object())):
        with pytest.raises(JournalConflictError, match="originating settlement token"):
            ledger.finish(eid, "SETTLED_REJECTED", details, **kwargs)
        assert ledger.records() == ledger.unresolved() == outstanding
    reopened = live.MirroredLiveDispatchLedger(ledger.directory, ledger.grant)
    with pytest.raises(JournalConflictError, match="requires reconcile_abort"):
        reopened.finish(eid, "SETTLED_REJECTED", details, settlement_token=token)
    assert reopened.unresolved() == outstanding
    transport.settle("SETTLED_REJECTED")
    assert not ledger._active_tokens and ledger._latest_token is transport._settlement_token is None
    with pytest.raises(JournalConflictError):
        ledger.finish(eid, "SETTLED_REJECTED", details, settlement_token=token)
    dispatch(transport, "H_10")
    other, measured = transport.pending
    with pytest.raises(JournalConflictError, match="originating settlement token"):
        ledger.finish(other, "SETTLED_REJECTED", measured, settlement_token=token)
    transport.settle("SETTLED_REJECTED")
    assert len(ledger.records()) == 4 and not ledger.unresolved()


def test_active_token_does_not_bypass_timeout_floor(sample):
    ledger, _ = sample.transport(per_call_timeout_seconds=5.0)
    now = 10.0
    started, seen = ledger.begin(F1, "a", "F_00", live.live_prompt(F1, "fork_a", prove_only=True),
                                 live._wire(True)[1], clock=lambda: now)
    eid, token = ledger._latest_token
    details, failure = live._measurement(events(), None, -9, True, True, seen)
    assert isinstance(failure, TimeoutError)
    now += 6.0
    with pytest.raises(JournalConflictError, match="matching transport evidence") as failure:
        ledger.finish(eid, "SETTLED_TIMEOUT", dict(details, wall_seconds=1.015), settlement_token=token)
    assert "precedes the dispatch deadline" in str(failure.value.__cause__)
    assert ledger.unresolved() == [started]
    receipt = ledger.finish(eid, "SETTLED_TIMEOUT", dict(details, wall_seconds=5.014125), settlement_token=token)
    assert receipt["execution_id"] == eid and not ledger.unresolved() and not ledger._active_tokens


def test_settlement_matches_dispatch_identity_and_elapsed_time(sample):
    ledger, transport = sample.transport()
    prompt = live.live_prompt(F1, "fork_a", prove_only=True)
    times = iter((1000.0, 1000.25))
    transport.dispatch(F1, "a", "F_00", prompt, clock=lambda: next(times, 1000.25))
    eid, details = transport.pending
    outstanding, = ledger.unresolved()
    assert details["execution_id"] == eid and details["wall_seconds"] == 0.25
    for change in (dict(execution_id="another-execution"), dict(wall_seconds=0.25 + 2 * stats._WALL_TOLERANCE)):
        with pytest.raises(JournalConflictError, match="UNRESOLVED"):
            ledger.finish(eid, "SETTLED_REJECTED", dict(details, **change),
                          settlement_token=transport._settlement_token)
        assert ledger.records() == ledger.unresolved() == [outstanding]
    assert transport.settle("SETTLED_REJECTED")["execution_id"] == eid


def test_finish_requires_exact_transport_evidence(sample):
    ledger, transport = sample.transport()
    dispatch(transport)
    eid, measured = transport.pending
    token = transport._settlement_token
    outstanding = ledger.unresolved()
    for change in (dict(raw_jsonl="!"), dict(raw_output="!"), dict(exit_code=False), dict(timed_out=0),
                   dict(wall_seconds=0), dict(wall_seconds=601), dict(thread_id="substituted"),
                   dict(operator_evidence="unmeasured"), live._usage(dict.fromkeys(USAGE, 0))):
        with pytest.raises(JournalConflictError):
            ledger.finish(eid, "SETTLED_REJECTED", dict(measured, **change), settlement_token=token)
    for key in measured.keys() - {"execution_id"}:
        with pytest.raises(JournalConflictError):
            ledger.finish(eid, "SETTLED_REJECTED", {k: v for k, v in measured.items() if k != key},
                          settlement_token=token)
    for code, expired, status in ((0, False, "SETTLED_MALFORMED"), (0, False, "SETTLED_TIMEOUT"),
                                  (1, False, "SETTLED_COMMITTED"), (-9, True, "SETTLED_REJECTED")):
        details, _ = live._measurement(events(), None, code, expired, True, set())
        with pytest.raises(JournalConflictError):
            ledger.finish(eid, status, dict(details, wall_seconds=5.0), settlement_token=token)
    assert ledger.records() == ledger.unresolved() == outstanding
    transport.settle("SETTLED_REJECTED")
    assert not ledger.unresolved()


def test_router_state_location():
    live._masked(live._ACCOUNTS / "_router_state" / "quota_cache.json")
    for path in (live._ACCOUNTS, live._ACCOUNTS / "offline", live._ACCOUNTS / "offline/quota_cache.json"):
        with pytest.raises(ValueError):
            live._masked(path)


@pytest.mark.parametrize("snapshot", [
    {"used_pct": 15}, {"account": "another", "used_pct": 15}, {"account": "offline", "used_pct": None},
    {"entries": None}, {"entries": {"another": {"primary_used_pct": 12}}},
    {"entries": {"offline": None}}, {"entries": {"offline": {}}},
    {"entries": {"offline": {"alias": "another", "primary_used_pct": 12}}},
    {"entries": {"offline": {"error": "missing measurement", "primary_used_pct": 12}}},
    {"entries": {"offline": {"primary_used_pct": 12}}, "account": "offline", "used_pct": 12},
    *({"entries": {"offline": {"primary_used_pct": used}}} for used in (None, True, -1, 101, "15")),
])
def test_invalid_quota_snapshot(sample, snapshot):
    quota = sample.directory / "quota_cache.json"
    quota.write_text(json.dumps(snapshot))
    with pytest.raises(ValueError):
        sample.validate(sample.write(quota_cache_path=str(quota)))
    assert sample.count() == 0


def test_quota_integer_range(sample):
    quota = sample.directory / "quota_cache.json"
    quota.write_text(json.dumps(dict(account="offline", used_pct=0)))
    grant = sample.validate(sample.write(quota_cache_path=str(quota)))
    quota.write_text(json.dumps(dict(account="offline", used_pct=10**400)))
    with pytest.raises(ValueError, match="Invalid quota snapshot"):
        live._quota(grant)


@pytest.mark.parametrize("resource", ["quota", "router"])
def test_next_dispatch_within_limits(sample, resource):
    quota = sample.directory / "quota_cache.json"

    def record_quota(used):
        snapshot = {"account": "offline", "used_pct": used}
        if resource == "router":
            entry = dict(alias="offline", primary_used_pct=used, error=None, secondary_used_pct=0)
            snapshot = {"entries": {"offline": entry}, "generations": {}}
        quota.write_text(json.dumps(snapshot))

    record_quota(15)
    ledger, transport = sample.transport(quota_cache_path=str(quota))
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

    def observe(used, reset):
        snapshot = dict(account="offline", used_pct=used, resets_at=reset)
        if router:
            snapshot = dict(entries=dict(offline=dict(primary_used_pct=used, primary_resets_at=reset)))
        quota.write_text(json.dumps(snapshot))

    observe(15, 1000)
    ledger, transport = sample.transport(quota_cache_path=str(quota))
    assert live._quota(ledger.grant) == (15, 1000)
    dispatch(transport)
    observe(20, 1000)
    transport.settle("SETTLED_REJECTED")
    first, last = ledger.records()
    assert first["quota_used_pct"] == 15 and last["post_quota_used_pct"] == 20
    assert first["quota_resets_at"] == last["post_quota_resets_at"] == 1000
    for used, reset in ((15, 1000), (15, 2000), (20, 1000)):
        observe(used, reset)
        with pytest.raises(JournalConflictError, match="Quota ceiling"):
            dispatch(transport, "H_10")
    assert sample.count() == 1 and len(ledger.records()) == 2


@pytest.mark.parametrize("post,reset", [(16, 1000), (18, 2000), (18, None)])
def test_post_quota_continuity_retains_debit(sample, post, reset):
    quota = sample.directory / "quota.json"

    def observe(used, window=1000):
        quota.write_text(json.dumps(dict(account="offline", used_pct=used, resets_at=window)))

    observe(15)
    ledger, transport = sample.transport(quota_cache_path=str(quota))
    dispatch(transport)
    observe(16)
    transport.settle("SETTLED_REJECTED")
    observe(17, 2000)
    with pytest.raises(JournalConflictError, match="window change"):
        dispatch(transport, "H_10")
    observe(17)
    dispatch(transport, "H_10")
    observe(post, reset)
    with pytest.raises(JournalConflictError, match="Quota ceiling"):
        transport.settle("SETTLED_REJECTED")
    last = ledger.records()[-1]
    assert last["provider_usage"] == USAGE and last["post_quota_used_pct"] == post
    assert last["post_quota_resets_at"] == reset and last["protocol_error"]


def test_first_call_requires_usd_reserve(sample, monkeypatch):
    ledger, transport = sample.transport(max_usd_cap=1e-8)
    monkeypatch.setattr(live, "_execute", lambda *args: pytest.fail("Unfunded dispatch"))
    with pytest.raises(JournalConflictError, match="USD ceiling"):
        dispatch(transport)
    assert sample.count() == 0 and ledger.records() == []


def test_tenth_call_requires_usd_reserve(sample, monkeypatch):
    ledger, transport = sample.transport(max_usd_cap=1.30, live_provider_token_cap=4096)
    calls = []

    def execute(argv, env, prompt, timeout):
        calls.append(prompt)
        assert len(calls) < 10
        answer = REPAIR if prompt.startswith(live.LIVE_REPAIR_FRAMING_PREFIX) else PROOF
        # $0.131 per call. Nine calls fit with the $0.24576 reservation, ten would cost $1.31.
        usage = dict(input_tokens=1100, output_tokens=2000)
        return events(thread=str(len(calls)), usage=usage, message=json.dumps(answer)), 0, False

    monkeypatch.setattr(live, "_execute", execute)
    for index, (fid, arm) in enumerate(product((F1, F2), live.M2B_LIVE_ARMS), start=1):
        side = stats._ORIENTATION[fid]
        key = stats._expected_decision(stats._inventory()[fid], arm, side)["selected"]
        prompt = live.live_prompt(fid, key, prove_only=arm in stats._PROVE_ONLY)
        if index == 10:
            with pytest.raises(JournalConflictError, match="USD ceiling"):
                transport.dispatch(fid, side, arm, prompt)
        else:
            transport.dispatch(fid, side, arm, prompt)
            transport.settle("SETTLED_REJECTED")
    assert len(calls) == 9 and len(ledger.records()) == 18
    assert sum(r["estimated_usd"] for r in ledger.records()[1::2]) == pytest.approx(1.179)


@pytest.mark.parametrize("resource", ["USD", "Quota"])
def test_settlement_breach_preserves_debit(sample, monkeypatch, resource):
    quota = sample.directory / "quota.json"
    quota.write_text(json.dumps(dict(account="offline", used_pct=12)))
    ledger, transport = sample.transport(quota_cache_path=str(quota), live_provider_token_cap=6500, max_usd_cap=0.39)
    usage = dict(input_tokens=0, output_tokens=6501) if resource == "USD" else USAGE
    monkeypatch.setattr(live, "_execute", lambda *args: (events(usage=usage), 0, False))
    dispatch(transport)
    post = 12 if resource == "USD" else 17.01
    quota.write_text(json.dumps(dict(account="offline", used_pct=post)))
    with pytest.raises(JournalConflictError, match=resource + " ceiling"):
        transport.settle("SETTLED_REJECTED")
    start, end = ledger.records()
    assert start["quota_used_pct"] == 12 and end["post_quota_used_pct"] == post
    assert end["estimated_usd"] == live._usage(usage)["estimated_usd"]
    assert resource + " ceiling" in end["protocol_error"]
    with pytest.raises(JournalConflictError):
        dispatch(transport, "H_10")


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
    assert not ledger._active_tokens and ledger._latest_token is transport._settlement_token is None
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


def _smoke_with_slow_coarse_phase(grant, directory):
    """Advance both coordinator clocks during the six real F1 coarse checks."""
    from hegel_machine.cognition import m14_tx_manager

    monotonic, verifier = live.monotonic, live._verifier
    delay = 0.0

    def clock():
        return monotonic() + delay

    @contextmanager
    def delayed_verifier():
        with verifier() as request:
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


def _remaining_with_timed_f3(grant, directory):
    """Reproduce the F3 dispatch interval without depending on host load."""
    from hegel_machine.cognition import m14_tx_manager

    monotonic, execute, verifier = live.monotonic, live._execute, live._verifier
    begin = live.MirroredLiveDispatchLedger.begin
    now, resumed = monotonic(), None
    durations = {("F_00", "coarse"): 2.0, ("F_00", "evaluate"): 1.604587,
                 ("H_10", "evaluate"): 1.350705, ("F_01", "coarse"): 3.312037}

    def clock():
        return now if resumed is None else now + (monotonic() - resumed)

    def timed_begin(ledger, fid, side, arm, *args, **kwargs):
        nonlocal now
        if fid == M2B_FAMILY_IDS[2] and arm == "F_00":
            # Setup precedes the ledger write and must never consume H_10's interval.
            now += 4.0
        return begin(ledger, fid, side, arm, *args, **kwargs)

    def timed_execute(*args):
        nonlocal now
        result = execute(*args)
        if resumed is None:
            now += 0.030
        return result

    @contextmanager
    def timed_verifier():
        with verifier() as request:
            def timed_request(op, **args):
                nonlocal now, resumed
                if args.get("fid") == M2B_FAMILY_IDS[2] and resumed is None:
                    now += durations.get((args.get("arm"), op), 0.0)
                    if op == "evaluate" and args["arm"] == "F_01":
                        resumed = monotonic()
                return request(op, **args)

            yield timed_request

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(live, "monotonic", clock)
        patch.setattr(m14_tx_manager, "monotonic", clock)
        patch.setattr(live.MirroredLiveDispatchLedger, "begin", timed_begin)
        patch.setattr(live, "_execute", timed_execute)
        patch.setattr(live, "_verifier", timed_verifier)
        return live.run_live_stage(grant, directory)


@pytest.fixture(scope="module")
def stages(tmp_path_factory):
    sample = LocalRun(tmp_path_factory.mktemp("stages"))
    sample.configure("campaign")
    first = sample.validate(sample.write(per_call_timeout_seconds=120.0, live_provider_token_cap=131072))
    before = dispatch_snapshot()
    smoke_dir = sample.directory / SMOKE
    smoke = _smoke_with_slow_coarse_phase(first, smoke_dir)
    assert sample.count() == 10 and smoke["summary"]["pause_gate_passed"] is True
    gate = smoke_dir / "evidence_manifest.json"
    assert live.read_live_archive(smoke_dir) == smoke
    approval = dict(smoke_pause_audit_path=str(gate), smoke_pause_audit_sha256=file_hash(gate))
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
    remaining = _remaining_with_timed_f3(second, remaining_dir)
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
    campaign = deepcopy(stages[0]["campaign"])
    limits = campaign["limits"][SMOKE]
    obj = dict(json.loads(limits["grant_raw"]), **terms)
    limits["grant_raw"] = json.dumps(obj)
    limits["grant_sha256"] = sha256(limits["grant_raw"].encode()).hexdigest()
    limits.update({k: obj[k] for k in live._GRANT_LIMITS})
    for start in campaign["ledger"][::2]:
        start["run_id"] = limits["grant_sha256"]
    _refresh_receipts(campaign)
    return campaign


def test_replay_requires_full_reserve(stages):
    campaign = _synthetic_smoke(stages, max_usd_cap=1.30)
    with pytest.raises(ValueError, match="Insufficient USD reserve"):
        live._replay_ledger(campaign, (SMOKE,))
    assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is False


@pytest.mark.parametrize("field", ["prior_usd", "prior_quota", "prior_quota_latest", "prior_quota_resets_at"])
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
    records[-1]["usage"] = dict(input_tokens=0, output_tokens=131080)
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
    campaign = _synthetic_smoke(stages, quota_cache_path="/tmp/observations.json")
    ledger = campaign["ledger"]
    for first, last in zip(ledger[::2], ledger[1::2], strict=True):
        first["quota_used_pct"] = last["post_quota_used_pct"] = 15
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
    campaign = _synthetic_smoke(stages, quota_cache_path="/tmp/observations.json")
    ledger = campaign["ledger"]
    for first, last in zip(ledger[::2], ledger[1::2], strict=True):
        first.update(quota_used_pct=15, quota_resets_at=1000)
        last.update(post_quota_used_pct=15, post_quota_resets_at=1000)
    _refresh_receipts(campaign)
    assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is True
    if change == "rollback":
        for last in ledger[1::2]:
            last["post_quota_used_pct"] = 20
    elif change == "pre_reset":
        ledger[2]["quota_resets_at"] = 2000
    else:
        ledger[3]["post_quota_resets_at"] = None if change == "missing_reset" else 2000
    _refresh_receipts(campaign)
    with pytest.raises(ValueError, match="quota"):
        live._replay_ledger(campaign, (SMOKE,))
    assert live.summarize_m2b_live_campaign(campaign, stage=SMOKE)["pause_gate_passed"] is False


def test_quota_continuity_across_smoke_pause(stages, tmp_path):
    from shutil import copytree

    _, remaining, sample = stages
    quota = tmp_path / "quota.json"
    smoke = _synthetic_smoke(stages, quota_cache_path=str(quota))
    for first, last in zip(smoke["ledger"][::2], smoke["ledger"][1::2], strict=True):
        first.update(quota_used_pct=15, quota_resets_at=1000)
        last.update(post_quota_used_pct=15, post_quota_resets_at=1000)
    smoke["ledger"][-1]["post_quota_used_pct"] = 18
    _refresh_receipts(smoke)
    directory = tmp_path / SMOKE
    copytree(sample.directory / SMOKE / "journals", directory / "journals")
    (directory / "transport").mkdir()
    for copy in ("primary", "mirror"):
        (directory / "transport" / f"{copy}.jsonl").write_bytes(
            b"".join(live._bytes(r) + b"\n" for r in smoke["ledger"]))
    gate = live.write_live_archive(directory, smoke, live.summarize_m2b_live_campaign(smoke, stage=SMOKE))
    campaign = deepcopy(remaining["campaign"])
    limits = campaign["limits"][REMAINING]
    terms = dict(json.loads(limits["grant_raw"]), quota_cache_path=str(quota),
                 smoke_pause_audit_path=str(directory / live._MANIFEST),
                 smoke_pause_audit_sha256=gate["manifest_sha256"])
    path = tmp_path / "continuation.json"
    path.write_text(json.dumps(terms))
    quota.write_text(json.dumps(dict(account="offline", used_pct=18, resets_at=1000)))
    grant = sample.validate(path)
    assert (grant.prior_quota, grant.prior_quota_latest, grant.prior_quota_resets_at) == (15, 18, 1000)
    ledger = live.MirroredLiveDispatchLedger(tmp_path / "ledger", grant)
    limits.update(grant_raw=grant.grant_raw, grant_sha256=grant.grant_sha256,
                  smoke_pause_audit_sha256=gate["manifest_sha256"], prior_quota=15,
                  prior_quota_latest=18, prior_quota_resets_at=1000)
    for first, last in zip(campaign["ledger"][::2], campaign["ledger"][1::2], strict=True):
        first.update(run_id=grant.grant_sha256, quota_used_pct=18, quota_resets_at=1000)
        last.update(post_quota_used_pct=18, post_quota_resets_at=1000)
    _refresh_receipts(campaign)
    combined = dict(smoke, stage=live._FULL, ledger=smoke["ledger"] + campaign["ledger"],
                    limits={**smoke["limits"], **campaign["limits"]})
    assert len(live._replay_ledger(combined, (SMOKE, REMAINING))) == 40
    limits["prior_quota_resets_at"] = 1000.0
    with pytest.raises(ValueError, match="Incorrect smoke spending or quota carryover"):
        live._replay_ledger(combined, (SMOKE, REMAINING))
    limits["prior_quota_resets_at"] = 1000
    for used, window in ((17, 1000), (18, 2000)):
        quota.write_text(json.dumps(dict(account="offline", used_pct=used, resets_at=window)))
        start = campaign["ledger"][0]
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
    # Keep this substitution inside the elapsed-time tolerance to isolate the manifest pin.
    next(row for row in revised["rows"] if row["family_id"] == F2)["wall_seconds"] += 1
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


@pytest.mark.parametrize("increase", [1.9, 5, 12, 50, 10_000])
def test_inflated_remaining_wall_time_rejected_with_original_pins(stages, tmp_path, increase):
    from math import fsum
    from shutil import copytree

    smoke, remaining, sample = stages
    campaign = deepcopy(remaining["campaign"])
    family = {r["arm"]: r for r in campaign["rows"] if r["family_id"] == M2B_FAMILY_IDS[2]}
    row = family["H_10"]
    row["wall_seconds"] += increase
    assert campaign["ledger"] == remaining["campaign"]["ledger"]
    assert campaign["limits"] == remaining["campaign"]["limits"]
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
    with pytest.raises(ValueError, match="adjacent dispatch interval" if increase == 1.9 else "wall time"):
        live._summarize(campaign, REMAINING)
    merged = live.merge_smoke_and_remaining_campaigns(smoke, remaining)
    merged["rows"] = smoke["campaign"]["rows"] + campaign["rows"]
    with pytest.raises(ValueError):
        live.summarize_m2b_live_campaign(merged)
    directory = tmp_path / REMAINING
    originals = _physical_hashes(sample.directory / REMAINING)
    assert len(originals) == 350
    for name in ("transport", "journals"):
        copytree(sample.directory / REMAINING / name, directory / name)
    summary = dict(remaining["summary"], wall_seconds=fsum(r["wall_seconds"] for r in campaign["rows"]))
    live.write_live_archive(directory, campaign, summary)
    assert _physical_hashes(directory) == originals
    output = tmp_path / "merged"
    result = subprocess.run(
        [sys.executable, CLI, "--mode", "merge-and-summarize", "--smoke-dir", sample.directory / SMOKE,
         "--remaining-dir", directory, "--output-dir", output,
         "--expected-smoke-sha256", smoke["manifest_sha256"],
         "--expected-remaining-grant-sha256", remaining["campaign"]["limits"][REMAINING]["grant_sha256"]],
        cwd=ROOT, text=True, capture_output=True, timeout=120)
    assert result.returncode == 1 and "Incomplete campaign evidence" in result.stderr and not output.exists()
    assert _physical_hashes(directory) == originals


@pytest.mark.parametrize("arm", M2B_ARMS)
def test_row_wall_time_bounded_by_measured_work(stages, arm):
    smoke = stages[0]["campaign"]
    row = deepcopy(next(r for r in smoke["rows"] if r["family_id"] == F2 and r["arm"] == arm))
    row["wall_seconds"] += 100
    with pytest.raises(ValueError, match="wall time"):
        live._validate_row(row, next(iter(row["provider_receipts"]), None),
                           smoke["limits"][SMOKE]["live_provider_token_cap"])


@pytest.mark.parametrize("arm,coarse_wall", [("F_01", 210.0), (FORMAL, 0.0)])
def test_repair_wall_time_includes_only_reserved_phases(arm, coarse_wall):
    from types import SimpleNamespace

    outcomes = {"final": {"work": {"wall_seconds": 600.0}}}
    if coarse_wall:
        outcomes["coarse"] = {"work": {"wall_seconds": coarse_wall}}
    history = SimpleNamespace(outcomes=outcomes, private={"final": {"evaluator_wall_seconds": 590.0}})
    receipt = {"wall_seconds": 10.0}
    ceiling = coarse_wall + 600.0
    live._validate_wall_time(dict(arm=arm, wall_seconds=ceiling), receipt, history)
    for wall in (ceiling + 0.01, ceiling - 2 * stats._WALL_TOLERANCE):
        with pytest.raises(ValueError, match="wall time"):
            live._validate_wall_time(dict(arm=arm, wall_seconds=wall), receipt, history)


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
    row["wall_seconds"] = elapsed + live._WALL_OVERHEAD
    first, end, following = campaign["ledger"][:3]
    following["started_monotonic"] = first["started_monotonic"] + end["wall_seconds"]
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
    with pytest.raises(ValueError, match="adjacent dispatch interval"):
        live._summarize(campaign, SMOKE)


@pytest.mark.parametrize("cell", [(F1, FORMAL), (F2, "F_00")])
def test_dispatch_interval_excludes_enumeration_on_either_side(stages, cell):
    campaign = deepcopy(stages[0]["campaign"])
    rows = {(row["family_id"], row["arm"]): row for row in campaign["rows"]}
    enum = rows[F2, ENUM]
    history = stats._replay_journal(enum, live.Resources(**enum["family_budget"]))
    enum_wall = sum(history.private[event]["evaluator_wall_seconds"] if event in history.private
                    else outcome["work"]["wall_seconds"] for event, outcome in history.outcomes.items())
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
    with pytest.raises(ValueError, match="adjacent dispatch interval"):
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
                    pinned_cli_sha256=live._CODEX_REAL_LAUNCHER_SHA256)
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
                     usd_per_million=live.USD_PER_MILLION)
        if stage == REMAINING:
            gate = tmp_path / SMOKE / live._MANIFEST
            grant.update(smoke_pause_audit_path=str(gate), smoke_pause_audit_sha256=file_hash(gate))
            limits["smoke_pause_audit_sha256"] = file_hash(gate)
        limits["grant_raw"] = json.dumps(grant)
        limits["grant_sha256"] = sha256(limits["grant_raw"].encode()).hexdigest()
        for start in campaign["ledger"][::2]:
            start.update(run_id=limits["grant_sha256"], local_stub=False, pinned_account="reviewed",
                         pinned_cli_sha256=live._CODEX_REAL_LAUNCHER_SHA256)
        _refresh_receipts(campaign)
        revised = dict(source["summary"], local_stub=False, experimental_dispatches=len(campaign["ledger"]) // 2)
        live.write_live_archive(tmp_path / stage, campaign, revised)
        copytree(sample.directory / stage / "journals", tmp_path / stage / "journals")
        campaigns[stage] = campaign
    first, last = campaigns[SMOKE], campaigns[REMAINING]
    merged.update(identity, rows=first["rows"] + last["rows"], ledger=first["ledger"] + last["ledger"],
                  limits={**first["limits"], **last["limits"]}, smoke_rows_sha256=digest(first["rows"]),
                  smoke_manifest_sha256=file_hash(tmp_path / SMOKE / live._MANIFEST))
    campaigns[live._FULL] = merged
    revised = dict(summary, local_stub=False, experimental_dispatches=40)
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
