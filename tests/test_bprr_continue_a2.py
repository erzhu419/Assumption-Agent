"""Offline audits of the second continuation, including its routed subprocess boundary."""

from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ha_hegel_b2 import checkpoint as cp, lean_verifier as lean
from ha_hegel_b2.bprr import client, continue_a as cont1, continue_a2 as c, metrics, panels
from ha_hegel_b2.bprr import refute, repair, runner, scope


APPROVED = "a" * 40
OPERATOR_ACCOUNT = "erzhu419-gmail"
ACCOUNTS = frozenset({OPERATOR_ACCOUNT, "zl701465"})
ROUTED = "[codex-router] routed to zl701465 (fixture)\n"
OPERATOR_ROUTED = f"[codex-router] routed to {OPERATOR_ACCOUNT} (manual_override)\n"


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected model, process, preflight or Lean call")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(client.cli, "_HOST_HOME", tmp_path)
    monkeypatch.setattr(client.cli, "_CLI", tmp_path / "codex")
    monkeypatch.setattr(client.cli, "_REAL", tmp_path / "codex-real")
    monkeypatch.setattr(client, "_static_gate", forbidden)
    for module in (client.cli, client):
        monkeypatch.setattr(module, "live_response", forbidden)
        monkeypatch.setattr(module, "validate_cli_pin", forbidden)
    monkeypatch.setattr(runner.lean_preflight, "preflight", forbidden)
    monkeypatch.setattr(lean, "_run_lean", forbidden)


def _snapshot(directory):
    return cp.digest({p.name: sha256(p.read_bytes()).hexdigest()
                      for p in directory.iterdir() if p.name != "run.lock"})


def _fingerprint(*paths):
    def info(p):
        st = p.stat()
        return st.st_ino, st.st_mtime_ns, st.st_ctime_ns, p.read_bytes() if p.is_file() else None

    return {p: info(p) for path in paths
            for p in ([path, *path.iterdir()] if path.is_dir() else [path])}


def _reply(body="trivial"):
    return client.LLMResponse(body, dict.fromkeys(client.USAGE_KEYS, 1), 1.)


def _frozen_pin(effort, *, model):
    return dict(version="codex-cli 0.177.3", account="zl701465", effort=effort, model=model,
                distribution=dict(client.PINS), bundled_model_sha256=client.runtime.AB_MODEL_SHA,
                catalog_tool_overrides=client.cli._catalog_overrides({}),
                request_max_retries=0, stream_max_retries=0, supports_websockets=False)


def test_static_gate_checks_full_launch_chain(tmp_path, monkeypatch):
    cli = client.cli
    relay = tmp_path / "mine_code/Auto-claude-code-research-in-sleep/mcp-servers/web-md-relay"
    node = tmp_path / ".nvm/versions/node/v22.17.1"
    package = node / "lib/node_modules/@openai/codex"
    linux = package / "node_modules/@openai/codex-linux-x64"
    layout = linux / "vendor" / client.runtime.TARGET
    files = dict(cli=cli._CLI, real=cli._REAL, router=relay / "codex_routed_bin.py",
                 account_router=relay / "codex_account_router.py", quota=relay / "codex_quota.py",
                 node=node / "bin/node", entry=package / "bin/codex.js", npm=package / "package.json",
                 linux_npm=linux / "package.json", layout=layout / "codex-package.json",
                 elf=layout / "bin/codex")
    assert files.keys() == c.CONT2_PINS.keys()
    for key, path in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(key)
    cli._CLI.write_text(f'export CODEX_REAL_BIN="{cli._REAL}"\nexec python3 "{files["router"]}" "$@"')
    cli._REAL.write_text(f'exec {files["node"]} {files["entry"]} "$@"')
    executables = ("cli", "real", "node", "elf")
    for key in executables:
        files[key].chmod(0o700)
    pins = {key: sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
    monkeypatch.setattr(c, "CONT2_PINS", pins)
    embedded = MagicMock()
    monkeypatch.setattr(client.runtime, "_embedded_model", embedded)
    c._static_gate()
    embedded.assert_called_once_with(files["elf"], client.AB_MODEL)
    for key, path in files.items():
        original = path.read_bytes()
        path.write_bytes(original + b"drift")
        with pytest.raises(ValueError, match=f"runtime mismatch: {key}$"):
            c._static_gate()
        path.write_bytes(original)
    for key in executables:
        files[key].chmod(0o600)
        with pytest.raises(ValueError, match=f"non-executable runtime component: {key}$"):
            c._static_gate()
        files[key].chmod(0o700)
    cli._REAL.write_text('exec different-node different-entry "$@"')
    pins["real"] = sha256(cli._REAL.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="launcher path mismatch"):
        c._static_gate()
    embedded.assert_called_once()


def test_known_accounts_only_includes_configured_regular_entries(tmp_path, monkeypatch):
    root = tmp_path / ".codex-accounts"
    monkeypatch.setenv("CODEX_ACCOUNTS_ROOT", str(tmp_path / "shadow"))
    assert c._accounts_root() == root
    for name in (*ACCOUNTS, "other.2_test", "_backup", "bad alias", "bad@alias"):
        (root / name).mkdir(parents=True)
        (root / name / "auth.json").touch()
    (root / "empty").mkdir()
    (root / "file").touch()
    (root / "alias").symlink_to(root / OPERATOR_ACCOUNT, target_is_directory=True)
    (root / "auth-link").mkdir()
    (root / "auth-link" / "auth.json").symlink_to(root / OPERATOR_ACCOUNT / "auth.json")
    (root / "auth-dir" / "auth.json").mkdir(parents=True)
    aliases = c._known_accounts()
    assert isinstance(aliases, frozenset) and aliases == ACCOUNTS | {"other.2_test"}
    linked = tmp_path / "linked"
    linked.symlink_to(root, target_is_directory=True)
    for invalid in (linked, tmp_path / "absent", root / "file", root / "empty"):
        with pytest.raises(RuntimeError):
            c._known_accounts(invalid)


def _verdict(body):
    if body == "skip":
        return lean.LeanVerifyResult(False, False, [lean._error(4, 2, "failed")], 0, "failed")
    return lean.LeanVerifyResult(True, False, [], 0, "")


def _fixture_receipt(path, record):
    # The prior runs are static test data. The continuation uses the real atomic writer.
    path.write_text(json.dumps(dict(record, receipt_sha256=cp.digest(record))), encoding="utf-8")


def _write_segment(directory, config, rows, *, first):
    """Build the two historical journals from scratch, without any host data."""
    directory.mkdir(parents=True)
    (directory / "run.lock").touch()
    _fixture_receipt(directory / "protocol.json", dict(config, index_prep_sec=1.5 if first else 2.5))
    head = dict(count=53 if first else 0, sha256=config["protocol_sha256"])
    jobs = cont1._jobs(directory, rows)
    # Parent has 22 two-turn proofs and eight one-turn proofs. The first
    # continuation has 15 three-turn proofs, 15 two-turn proofs and a fragment.
    for j, (path, row, arm) in enumerate(jobs[31:62] if first else jobs[:30]):
        failures = (2 if j < 15 else 1) if first else int(j < 22)
        bodies = ["skip"] if j == 30 else ["skip"] * failures + ["trivial"]
        seq = []
        for body in bodies:
            key = runner._key(row, arm, seq, config, head)[1]
            attempt = dict(key, response=asdict(_reply(body)), original=dict(
                body=body, verification=asdict(_verdict(body)), elapsed_sec=1.))
            if body == "trivial":
                attempt["vacuity"] = asdict(scope.CertificateResult())
            else:
                if arm[0] == "1":
                    attempt["repair"] = dict(repaired=False, body=None, verification=None,
                                             checks=0, ledger=[], elapsed_sec=0.)
                if arm[1] == "1":
                    attempt["refute"] = asdict(refute.Intervention())
            seq.append(attempt)
            head = runner._next(attempt)
        _fixture_receipt(path, dict(theorem_id=row["id"], arm=arm, protocol_sha256=config["protocol_sha256"],
                                   attempts=seq))
    _, row, arm = jobs[61 if first else 30]
    assert head["count"] == (129 if first else 52)
    _fixture_receipt(directory / "cursor.json", head)
    _fixture_receipt(directory / "pending.json", runner._key(row, arm, seq if first else [], config, head)[1])
    return head


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    root = tmp_path / "campaign"
    account = tmp_path / "account"
    account.mkdir()
    monkeypatch.setattr(runner, "_LIVE_ROOT", root)
    monkeypatch.setattr(runner, "_LIVE_ACCOUNT_DIR", account)
    monkeypatch.setattr(cont1, "PARENT_DIR", runner.live_stage_dir("a"))
    monkeypatch.setattr(cont1, "CONT_DIR", root / "stage_a_proofnet32_cont1")
    monkeypatch.setattr(cont1, "CONT_REGISTRY_PATH", account / "live_cont_registry.json")
    monkeypatch.setattr(c, "PARENT_DIR", cont1.PARENT_DIR)
    monkeypatch.setattr(c, "CONT1_DIR", cont1.CONT_DIR)
    monkeypatch.setattr(c, "CONT2_DIR", root / "stage_a_proofnet32_cont2")
    monkeypatch.setattr(c, "CONT1_REGISTRY_PATH", cont1.CONT_REGISTRY_PATH)
    monkeypatch.setattr(c, "CONT2_REGISTRY_PATH", account / "live_cont2_registry.json")
    monkeypatch.setattr(runner, "_git_clean_head", lambda: APPROVED)
    monkeypatch.setattr(runner.lean_box, "runtime_digests", lambda: dict(lean="fixture"))
    monkeypatch.setattr(runner.lean_preflight, "preflight", lambda: dict(toolchain="fixture"))
    monkeypatch.setattr(client, "validate_cli_pin", _frozen_pin)
    monkeypatch.setattr(runner, "monotonic", lambda: 0.)
    monkeypatch.setattr(repair, "prepare_index", lambda: None)
    monkeypatch.setattr(repair, "index_ready", lambda: True)
    monkeypatch.setattr(repair, "attempt_local_repair", lambda *a: (
        False, None, None, dict(checks=0, ledger=[], elapsed_sec=0.)))
    monkeypatch.setattr(refute, "attempt_whole_refutation", lambda *a: refute.Intervention())
    monkeypatch.setattr(lean, "verify_proof", lambda h, s, body: _verdict(body))
    monkeypatch.setattr(scope, "audit_premise_vacuity", lambda *a, **kw: scope.CertificateResult())

    rows = panels.load_panel("a")
    parent = runner._protocol("a", "live", panels.ARMS, client.AB_MODEL, client.AB_EFFORT, rows, APPROVED)
    del parent["protocol_sha256"], parent["code"]["bprr/continue_a.py"], parent["code"]["bprr/continue_a2.py"]
    parent["approved_commit"] = "b" * 40
    parent["protocol_sha256"] = cp.digest(parent)
    _write_segment(c.PARENT_DIR, parent, rows, first=False)
    monkeypatch.setattr(cont1, "PARENT_PROTOCOL_SHA256", parent["protocol_sha256"])
    monkeypatch.setattr(cont1, "PARENT_SNAPSHOT_SHA256", _snapshot(c.PARENT_DIR))
    parent_registry = account / "live_registry.json"
    cp.save(parent_registry, dict(
        a=dict(out_dir=str(c.PARENT_DIR), approved_commit=parent["approved_commit"],
               protocol_sha256=parent["protocol_sha256"], max_calls=512, status="in_progress",
               dispatched_calls=53, committed_calls=52),
        b_diag=dict(out_dir=str(runner.live_stage_dir("b_diag")), approved_commit="b" * 40,
                    protocol_sha256="c" * 64, max_calls=96, status="completed",
                    dispatched_calls=51, committed_calls=51)))
    first = cont1._protocol(parent, "live", APPROVED)
    monkeypatch.setattr(cont1, "_protocol", forbidden)
    monkeypatch.setattr(client, "validate_cli_pin", forbidden)
    monkeypatch.setattr(c, "_static_gate", MagicMock())
    monkeypatch.setattr(client.cli, "_checked_catalog", MagicMock(return_value={"models": [{}]}))
    head = _write_segment(c.CONT1_DIR, first, rows, first=True)
    monkeypatch.setattr(c, "CONT1_PROTOCOL_SHA256", first["protocol_sha256"])
    monkeypatch.setattr(c, "CONT1_SNAPSHOT_SHA256", _snapshot(c.CONT1_DIR))
    monkeypatch.setattr(c, "CONT1_CURSOR_SHA256", head["sha256"])
    cp.save(c.CONT1_REGISTRY_PATH, dict(
        out_dir=str(c.CONT1_DIR), approved_commit=APPROVED, protocol_sha256=first["protocol_sha256"],
        status="in_progress", carried_dispatched=53, max_new_calls=459, new_dispatched_calls=77,
        new_committed_calls=76, new_quarantined_calls=0, cursor_sha256=head["sha256"]))
    return SimpleNamespace(out=c.CONT2_DIR, registry=c.CONT2_REGISTRY_PATH, rows=rows, parent=parent,
                           parent_registry=parent_registry,
                           run=lambda: c.run(c.CONT2_DIR, mode="live", approved_commit=APPROVED))


@pytest.fixture
def calls(campaign, monkeypatch):
    dispatched = []

    def respond(text, **kwargs):
        key = runner._read(campaign.out / "pending.json")
        assert "response" not in key
        assert kwargs == dict(model=client.AB_MODEL, effort=client.AB_EFFORT, timeout=client.TIMEOUT)
        assert key["prompt_sha256"] == sha256(text.encode()).hexdigest()
        entry = runner._read(campaign.registry)
        assert entry["new_dispatched_calls"] == len(dispatched) + 1 == key["ordinal"] - 130
        assert entry["new_committed_calls"] + entry["new_quarantined_calls"] == len(dispatched)
        assert entry["cursor_sha256"] == key["previous"] and entry["status"] == "in_progress"
        dispatched.append(key)
        return _reply(), OPERATOR_ACCOUNT

    monkeypatch.setattr(c, "_classified_live_response", respond)
    return dispatched


@pytest.fixture
def routed(campaign, monkeypatch):
    """Only the process is synthetic. Exercise the actual CLI arguments and parser."""
    cli = client.cli
    for name in ACCOUNTS:
        home = c._accounts_root() / name
        home.mkdir(parents=True)
        (home / "auth.json").write_text("{}")
    monkeypatch.setattr(c, "_validate_cli_pin", MagicMock(return_value=c._validate_cli_pin()))
    monkeypatch.setenv("CODEX_ACCOUNTS_ROOT", "/shadow")
    monkeypatch.setenv("CODEX_ROUTER_DISABLED", "1")
    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "other")
    monkeypatch.setenv("CODEX_ROUTER_JOB_SIZE", "light")
    monkeypatch.setenv("CODEX_ROUTER_BACKUP_AUTO_REDEEM", "1")
    monkeypatch.setenv("HTTPS_PROXY", "https://fixture.invalid")
    catalog = {"models": [dict(slug=client.AB_MODEL, **cli._catalog_overrides({}))]}
    gate = MagicMock()
    checked = MagicMock(return_value=catalog)
    monkeypatch.setattr(c, "_static_gate", gate)
    monkeypatch.setattr(cli, "_checked_catalog", checked)
    stub = SimpleNamespace(events=[], calls=[], stopped=[], roots=[])
    monkeypatch.setattr(client, "_stop_group", lambda proc: stub.stopped.append(proc))
    before = signal.getsignal(signal.SIGTERM)

    def launch(command, *, env, cwd, **kwargs):
        assert len(stub.calls) < len(stub.events), "unexpected additional dispatch"
        assert gate.call_count == checked.call_count == len(stub.calls) + 1
        checked.assert_called_with("ultra", "gpt-6.3-astra")
        root = cwd.parent
        assert cwd == root / "work" and not list(cwd.iterdir())
        stub.roots.append(root)
        assert json.loads((root / "model-catalog.json").read_text()) == catalog
        settings = ('model_reasoning_effort="ultra"', *cli.CLI_OVERRIDES,
                    f'model_catalog_json={json.dumps(str(root / "model-catalog.json"))}')
        last = cwd / "last-message.txt"
        assert command == [
            str(cli._CLI), "exec", "--strict-config", "--model", "gpt-6.3-astra",
            *(part for setting in settings for part in ("-c", setting)), "--sandbox", "read-only",
            "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
            "--output-last-message", str(last), "--json", "-",
        ]
        assert kwargs == dict(start_new_session=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, encoding="utf-8")
        assert set(root.iterdir()) == {cwd, root / "model-catalog.json"}
        proxies = {k: os.environ[k] for k in cli._PROXY_KEYS if k in os.environ}
        assert not {"CODEX_ACCOUNTS_ROOT", "CODEX_ROUTER_ACCOUNT", "CODEX_ROUTER_DISABLED"} & env.keys()
        assert env == dict(proxies, **c.CONT2_ROUTE, HOME=str(cli._HOST_HOME), PATH=cli._PATH,
                           LANG="C.UTF-8", CODEX_ROUTER_TERM_GRACE_SEC="0.2")
        event = stub.events[len(stub.calls)]
        proc = MagicMock()
        proc.__enter__.return_value = proc
        stub.calls.append(proc)

        def communicate(prompt, *, timeout):
            assert prompt and timeout == 3600
            if event == signal.SIGTERM:
                assert signal.getsignal(signal.SIGTERM) is not before
                signal.raise_signal(signal.SIGTERM)
                pytest.fail("SIGTERM was ignored")
            if isinstance(event, BaseException):
                raise event
            proc.returncode, stderr, *output = event
            if proc.returncode:
                return output[0] if output else "", stderr
            body = output[0] if output else "trivial"
            last.write_text(body + "\n")
            events = [dict(type="item.completed", item=dict(type="agent_message", text=body)),
                      dict(type="turn.completed", usage=dict.fromkeys(client.USAGE_KEYS, 1))]
            return "\n".join(map(json.dumps, events)), stderr

        proc.communicate.side_effect = communicate
        return proc

    monkeypatch.setattr(subprocess, "Popen", launch)
    yield stub
    assert signal.getsignal(signal.SIGTERM) is before
    assert all(not root.exists() for root in stub.roots)
    assert all(proc.communicate.call_count == 1 for proc in stub.calls)


def test_classified_success_and_binding(routed, monkeypatch):
    with pytest.raises(ValueError):
        c._classified_live_response("fixture", effort="low")
    with pytest.raises(ValueError):
        c._classified_live_response("fixture", timeout=1)
    routed.events.append((0, OPERATOR_ROUTED))
    reply, account = c._classified_live_response("fixture")
    assert account == OPERATOR_ACCOUNT
    assert reply.text == "trivial" and reply.usage == dict.fromkeys(client.USAGE_KEYS, 1)
    routed.calls[0].communicate.assert_called_once_with("fixture", timeout=3600)
    monkeypatch.setattr(c, "_accounts_root", lambda: client.cli._HOST_HOME / "missing")
    with pytest.raises(RuntimeError, match="unavailable"):
        c._classified_live_response("fixture")


def test_operator_account_switch_within_one_cell(campaign, routed):
    routed.events.extend([(0, OPERATOR_ROUTED, "skip"), (0, ROUTED)] + [(0, OPERATOR_ROUTED)] * 65)
    report = campaign.run()
    first, second = runner._read(campaign.out / "016-00.json")["attempts"]
    assert [(a["turn"], a["routed_account"]) for a in (first, second)] == [
        (1, "erzhu419-gmail"), (2, "zl701465")]
    assert second["previous"] == cp.digest(first)
    assert len(routed.calls) == report["accounting"]["new_dispatched_calls"] == 67
    assert list(report["accounting"]["cont2_routed_accounts"].items()) == [
        ("erzhu419-gmail", 66), ("zl701465", 1)]


def test_operator_route_transport_classification(routed):
    routed.events.extend([(1, OPERATOR_ROUTED + "HTTP 503"),
                          subprocess.TimeoutExpired("codex", 3600, stderr=OPERATOR_ROUTED.encode())])
    with pytest.raises(c.ClassifiedTransientTransportError, match="HTTP 503"):
        c._classified_live_response("fixture")
    with pytest.raises(TimeoutError, match="^Codex CLI turn timed out$"):
        c._classified_live_response("fixture")
    assert routed.stopped == routed.calls[1:]


@pytest.mark.parametrize("stderr", [
    ROUTED + "401 Unauthorized", ROUTED + "403 Forbidden", ROUTED + "429",
    ROUTED + "usage limit", ROUTED + "quota exhausted", ROUTED + "some unknown error",
    ROUTED + "503 401", ROUTED + "503 QUOTA", ROUTED + "502 billing",
    ROUTED + "stream disconnected after Account failure", ROUTED + "503 rate limit",
    ROUTED + "401 " + "x" * 500 + "\n\t503   Service Unavailable\n",
    ROUTED + "1503", ROUTED + "500", "503 service unavailable",
    "[codex-router] routed to other (fixture) 502", ROUTED * 2 + "503",
])
def test_nonzero_exit_requires_positive_classification(campaign, routed, stderr):
    routed.events.append((1, stderr))
    with pytest.raises(RuntimeError) as exc:
        campaign.run()
    assert type(exc.value) is RuntimeError
    assert str(exc.value) == "Routed Codex CLI exited with status 1: " + " ".join(stderr.split())[-400:]
    _assert_fatal_debit(campaign, routed)


@pytest.mark.parametrize("event, message", [
    ((1, "503 insufficient free headroom"), "Router declined for insufficient free headroom"),
    ((0, "[codex-router] routed to other (fixture)"), "did not confirm routing"),
    (TimeoutError("other timeout"), "other timeout"),
    (RuntimeError("Codex CLI turn timed out"), "Codex CLI turn timed out"),
    (RuntimeError("Transient post-route transport error (exit 1): 503"), "Transient post-route"),
])
def test_other_transport_failures_are_fatal(campaign, routed, event, message):
    routed.events.append(event)
    with pytest.raises((RuntimeError, TimeoutError), match=message):
        campaign.run()
    _assert_fatal_debit(campaign, routed)


def _assert_fatal_debit(campaign, routed):
    pending = runner._read(campaign.out / "pending.json")
    assert (pending["ordinal"], pending["arm"], pending["turn"]) == (131, "00", 1)
    assert "response" not in pending and not (campaign.out / "016-00.json").exists()
    entry = runner._read(campaign.registry)
    assert entry["new_dispatched_calls"] == 1 and entry["status"] == "in_progress"
    assert entry["new_committed_calls"] == entry["new_quarantined_calls"] == 0
    with pytest.raises(ValueError, match="pending"):
        campaign.run()
    assert len(routed.calls) == 1
    assert runner._read(campaign.out / "pending.json") == pending
    assert runner._read(campaign.registry) == entry


@pytest.mark.parametrize("reason", ["502 Bad Gateway", "STREAM disconnected", "econnreset"])
def test_classified_error_type_and_tail(routed, reason):
    routed.events.append((7, ROUTED + " " + reason))
    with pytest.raises(c.ClassifiedTransientTransportError) as exc:
        c._classified_live_response("fixture")
    assert str(exc.value) == f"Transient post-route transport error (exit 7): {ROUTED.strip()} {reason}"


@pytest.mark.parametrize("reason", ["502 Bad Gateway", "stream disconnected", "timeout"])
def test_quarantine_one_lost_call_then_advance_without_retry(campaign, routed, reason):
    event = subprocess.TimeoutExpired("fixture", 3600) if reason == "timeout" else (1, ROUTED + reason)
    routed.events.extend([event, (1, ROUTED + "halt after advance")])
    with pytest.raises(RuntimeError, match="halt after advance"):
        campaign.run()
    assert len(routed.calls) == 2
    assert routed.stopped == ([routed.calls[0]] if reason == "timeout" else [])
    cell = runner._read(campaign.out / "016-00.json")
    assert cell["status"] == "quarantined_transport_fault" and cell["attempts"] == []
    error = ("Codex CLI turn timed out" if reason == "timeout" else
             f"Transient post-route transport error (exit 1): {ROUTED.strip()} {reason}")
    prompt = routed.calls[0].communicate.call_args.args[0]
    assert cell["quarantine"] == dict(turn=1, ordinal=131, debited_calls=1,
                                     prompt_sha256=sha256(prompt.encode()).hexdigest(), error=error)
    pending = runner._read(campaign.out / "pending.json")
    assert (pending["ordinal"], pending["arm"], pending["turn"]) == (132, "11", 1)
    entry = runner._read(campaign.registry)
    assert entry["new_quarantined_calls"] == 1 and entry["new_committed_calls"] == 0
    assert entry["new_dispatched_calls"] == 2
    assert runner._read(campaign.out / "cursor.json") == dict(count=131, sha256=entry["cursor_sha256"])


@pytest.mark.parametrize("pattern", ["FF", "FSFSFSF"])
def test_circuit_breaker_survives_restart(campaign, routed, pattern):
    routed.events.extend((1, ROUTED + "HTTP 503") if ch == "F" else (0, ROUTED) for ch in pattern)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="circuit breaker"):
            campaign.run()
        assert len(routed.calls) == len(pattern)
        entry = runner._read(campaign.registry)
        assert entry["status"] == "in_progress" and entry["new_dispatched_calls"] == len(pattern)
        assert entry["new_quarantined_calls"] == pattern.count("F")
        assert entry["new_committed_calls"] == pattern.count("S")
        assert not (campaign.out / "pending.json").exists()


def test_sigterm_stops_group_and_restores_handler(routed):
    routed.events.append(signal.SIGTERM)
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as exc:
        c._classified_live_response("fixture")
    assert exc.value.code == 128 + signal.SIGTERM
    assert routed.stopped == routed.calls and len(routed.calls) == 1
    assert signal.getsignal(signal.SIGTERM) is before


def test_real_frozen_journals_are_read_only(monkeypatch):
    sources = c.PARENT_DIR, c.CONT1_DIR
    if not all(path.is_dir() for path in sources):
        pytest.skip("Frozen Stage A journals absent")
    for obj, attr in ((cp, "save"), (cp, "write_json"), (runner, "_request"),
                      (lean, "verify_proof"), (c, "_classified_live_response")):
        monkeypatch.setattr(obj, attr, forbidden)
    before = _fingerprint(*sources)
    with cont1._readonly_parent_lock(c.PARENT_DIR), cont1._readonly_parent_lock(c.CONT1_DIR):
        assert _snapshot(c.PARENT_DIR) == cont1.PARENT_SNAPSHOT_SHA256
        assert _snapshot(c.CONT1_DIR) == c.CONT1_SNAPSHOT_SHA256
        p, earlier, lost = cont1._verify_parent(c.PARENT_DIR)
        f, continued, fragment, pending = c._verify_cont1(c.CONT1_DIR)
    assert p["protocol_sha256"] == cont1.PARENT_PROTOCOL_SHA256
    assert f["protocol_sha256"] == c.CONT1_PROTOCOL_SHA256
    assert f["code"].keys() == {*p["code"], "bprr/continue_a.py"}
    assert len(earlier) == len(continued) == 30
    assert all(metrics.finished(r["attempts"]) for r in earlier + continued)
    assert [sum(len(r["attempts"]) for r in records) for records in (earlier, continued)] == [52, 75]
    assert lost["ordinal"] == 53 and "response" not in lost
    attempt, = fragment["attempts"]
    assert not metrics.finished([attempt]) and "status" not in fragment and "quarantine" not in fragment
    assert runner._next(attempt) == dict(count=129, sha256=c.CONT1_CURSOR_SHA256)
    assert (pending["theorem_id"], pending["arm"], pending["turn"], pending["ordinal"]) == (
        "exercise_2_24", "01", 2, 130)
    assert "response" not in pending and _fingerprint(*sources) == before


@pytest.mark.parametrize("source", ["PARENT_DIR", "CONT1_DIR"])
@pytest.mark.parametrize("damage", ["bytes", "extra", "symlink", "hardlink", "missing_lock"])
def test_frozen_snapshot_and_lock_guards(campaign, source, damage, tmp_path):
    directory = getattr(c, source)
    cursor = directory / "cursor.json"
    if damage == "bytes":
        cursor.write_bytes(cursor.read_bytes() + b" ")
    elif damage == "extra":
        (directory / "unexpected").touch()
    elif damage == "missing_lock":
        (directory / "run.lock").unlink()
    else:
        target = cursor.rename(tmp_path / "aliased")
        if damage == "symlink":
            cursor.symlink_to(target)
        else:
            cursor.hardlink_to(target)
    before = _fingerprint(directory)
    with pytest.raises(ValueError):
        campaign.run()
    assert before == _fingerprint(directory)
    assert not campaign.registry.exists()


@pytest.mark.parametrize("name", ["client.py", "runner.py", "metrics.py", "continue_a.py"])
def test_code_drift_without_editing_tracked_files(campaign, monkeypatch, name):
    read = Path.read_bytes
    target = runner._HERE / name
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b" " if p == target else b""))
    with pytest.raises(ValueError, match=f"Frozen code drift: bprr/{name}"):
        campaign.run()
    # The cont1 manifest independently authenticates the original modules too.
    with pytest.raises(ValueError, match="Frozen code drift"):
        c._verify_cont1(c.CONT1_DIR)


@pytest.mark.parametrize("file,field,value", [
    ("protocol.json", "carried_dispatched", 52), ("cursor.json", "count", 128),
    ("cursor.json", "sha256", "0" * 64), ("pending.json", "response", None),
    ("pending.json", "turn", 1), ("pending.json", "ordinal", 131),
    ("pending.json", "arm", "10"), ("pending.json", "theorem_id", "exercise_18_4"),
    ("pending.json", "prompt_sha256", "0" * 64), ("pending.json", "previous", "0" * 64),
    ("016-01.json", "status", "finished"), ("016-01.json", "quarantine", None),
    ("016-01.json", "attempts", []), ("008-10.json", "arm", "01"),
])
def test_replay_checks_cont1_even_with_updated_snapshot(campaign, monkeypatch, file, field, value):
    path = c.CONT1_DIR / file
    cp.save(path, dict(runner._read(path), **{field: value}))
    monkeypatch.setattr(c, "CONT1_SNAPSHOT_SHA256", _snapshot(c.CONT1_DIR))
    with pytest.raises(ValueError):
        campaign.run()
    assert not campaign.registry.exists()


@pytest.mark.parametrize("stage,field,value", [
    ("a", "dispatched_calls", 54), ("a", "committed_calls", 53), ("b_diag", "status", "in_progress"),
    ("cont1", "status", "completed"), ("cont1", "approved_commit", "d" * 40),
    ("cont1", "out_dir", "/elsewhere"), ("cont1", "protocol_sha256", "0" * 64),
    ("cont1", "carried_dispatched", 130), ("cont1", "max_new_calls", 382),
    ("cont1", "new_dispatched_calls", 76), ("cont1", "new_committed_calls", 77),
    ("cont1", "new_quarantined_calls", False), ("cont1", "cursor_sha256", "0" * 64),
])
def test_frozen_registries_are_checked_read_only(campaign, stage, field, value):
    path = c.CONT1_REGISTRY_PATH if stage == "cont1" else campaign.parent_registry
    stored = runner._read(path)
    target = stored if stage == "cont1" else stored[stage]
    target[field] = value
    cp.save(path, stored)
    before = _fingerprint(campaign.parent_registry, c.CONT1_REGISTRY_PATH)
    with pytest.raises(ValueError, match="registry"):
        campaign.run()
    assert before == _fingerprint(campaign.parent_registry, c.CONT1_REGISTRY_PATH)
    assert not campaign.registry.exists()


@pytest.mark.parametrize("name", ["live_registry.json", "live_cont_registry.json", "live_cont2_registry.json"])
@pytest.mark.parametrize("damage", ["digest", "symlink", "hardlink"])
def test_reject_registry_corruption_or_alias(campaign, tmp_path, name, damage):
    path = runner._LIVE_ACCOUNT_DIR / name
    if damage == "digest":
        cp.write_json(path, dict(receipt_sha256="stale"))
    else:
        target = tmp_path / "copy"
        if path.exists():
            path.rename(target)
        else:
            cp.save(target, {})
        if damage == "hardlink":
            path.hardlink_to(target)
        else:
            path.symlink_to(target)
    before = _fingerprint(path)
    with pytest.raises(ValueError):
        campaign.run()
    assert before == _fingerprint(path)


def test_unaliased_paths_and_protected_outputs(campaign, tmp_path):
    for i, path in enumerate((c.PARENT_DIR, c.CONT1_DIR, campaign.out)):
        alias = tmp_path / f"alias{i}"
        alias.symlink_to(path, target_is_directory=True)
        for substitute in (alias, tmp_path / "other"):
            args = dict(parent_dir=c.PARENT_DIR, cont1_dir=c.CONT1_DIR, out_dir=campaign.out)
            args[("parent_dir", "cont1_dir", "out_dir")[i]] = substitute
            with pytest.raises(ValueError, match="canonical"):
                c.run(**args, mode="live", approved_commit=APPROVED)
    for path in (c.PARENT_DIR, c.CONT1_DIR, campaign.out, runner._LIVE_ACCOUNT_DIR,
                 runner.live_stage_dir("b_diag"), alias):
        for output in (path, path / "child"):
            with pytest.raises(ValueError, match="protected"):
                c.run(output)
    for arg in ("parent_dir", "cont1_dir"):
        with pytest.raises(ValueError, match="protected"):
            c.run(tmp_path / "custom" / "child", **{arg: tmp_path / "custom"})
    assert not campaign.out.exists() and not (tmp_path / "custom").exists()


def test_all_writer_locks_and_read_only_open_flags(campaign, monkeypatch):
    for lock in (runner._live_account_lock(), runner._live_account_lock("operator_router"),
                 cont1._readonly_parent_lock(c.PARENT_DIR),
                 cont1._readonly_parent_lock(c.CONT1_DIR), runner._locked(campaign.out)):
        with lock, pytest.raises(BlockingIOError):
            campaign.run()
    opened = []
    original = os.open

    def check(path, flags, *args, **kwargs):
        if Path(path).suffix == ".lock":
            opened.append(Path(path))
        if Path(path) in (c.PARENT_DIR / "run.lock", c.CONT1_DIR / "run.lock"):
            assert flags & os.O_ACCMODE == os.O_RDONLY
            assert flags & os.O_NOFOLLOW and not flags & os.O_CREAT
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", check)
    with pytest.raises(ValueError, match="approved commit"):
        c.run(campaign.out, mode="live", approved_commit=None)
    assert opened == [runner._LIVE_ACCOUNT_DIR / "account_zl701465.lock",
                      runner._LIVE_ACCOUNT_DIR / "account_operator_router.lock",
                      c.PARENT_DIR / "run.lock", c.CONT1_DIR / "run.lock", campaign.out / "run.lock"]


@pytest.mark.parametrize("approved", [None, "c" * 40, "a" * 39, "a" * 40 + "\n", "A" * 40])
def test_approval_required(campaign, approved):
    with pytest.raises(ValueError, match="approved commit"):
        c.run(campaign.out, mode="live", approved_commit=approved)
    assert not campaign.registry.exists()


@pytest.mark.parametrize("attr", ["preflight", "runtime_digests", "_validate_cli_pin", "_git_clean_head"])
def test_runtime_and_clean_head_guards(campaign, monkeypatch, attr):
    owner = dict(preflight=runner.lean_preflight, runtime_digests=runner.lean_box,
                 _validate_cli_pin=c, _git_clean_head=runner)[attr]

    def drift(*args, **kwargs):
        if attr == "_git_clean_head":
            raise ValueError("dirty")
        return {}

    monkeypatch.setattr(owner, attr, drift)
    with pytest.raises(ValueError, match="Runtime|dirty"):
        campaign.run()
    assert not campaign.registry.exists()


def test_operator_protocol_keeps_frozen_runtime_except_routing(campaign, monkeypatch):
    monkeypatch.setattr(c, "_known_accounts", forbidden)
    parent = campaign.parent
    before = cp.digest(parent)
    with pytest.raises(ValueError, match="Unregistered"):
        c._validate_cli_pin("low")
    c._static_gate.assert_not_called()
    config = c._protocol(parent, "live", APPROVED)
    c._static_gate.assert_called_once_with()
    client.cli._checked_catalog.cache_clear.assert_called_once_with()
    client.cli._checked_catalog.assert_called_once_with(client.AB_EFFORT, client.AB_MODEL)
    assert cp.digest(parent) == before
    assert config.pop("protocol_sha256") == cp.digest(config)
    assert config["route"] == c.CONT2_ROUTE == dict(
        CODEX_ROUTER_BACKUP_AUTO_REDEEM="0", CODEX_ROUTER_JOB_SIZE="heavy")
    assert config["routing_policy"] == c.ROUTING_POLICY == "operator_router"
    assert config["code"] == {
        **parent["code"], "bprr/continue_a.py": sha256(Path(cont1.__file__).read_bytes()).hexdigest(),
        "bprr/continue_a2.py": sha256(Path(c.__file__).read_bytes()).hexdigest()}
    assert c.CONT2_PINS == dict(
        client.PINS, router="9867f922273e658863904e0e5753de0b5837178d419063c92dacb2b0037bd88b",
        account_router="fe29e424b9dfb9eb775e49403bff582e153aa197c8bf81960941ab7fe89d368d")
    assert config["runtime"] == dict(parent["runtime"], account="operator_router", distribution=c.CONT2_PINS)
    assert config["runtime"]["distribution"] is not c.CONT2_PINS
    assert parent["runtime"]["distribution"] == client.PINS != c.CONT2_PINS
    for field in ("lean", "executables", "timeout"):
        assert config[field] == parent[field]


@pytest.mark.parametrize("field,value", [
    ("version", "codex-cli other"), ("model", "other"), ("effort", "high"),
    ("account", "zl701465"), ("bundled_model_sha256", "0" * 64),
    ("catalog_tool_overrides", {}), ("request_max_retries", False), ("stream_max_retries", 1),
    ("supports_websockets", 0),
    *((key, "0" * 64) for key in ("cli", "real", "quota", "node", "entry", "npm", "linux_npm",
                                  "layout", "elf", "router", "account_router")),
])
def test_protocol_rejects_runtime_drift(campaign, monkeypatch, field, value):
    runtime = c._validate_cli_pin()
    target = runtime["distribution"] if field in c.CONT2_PINS else runtime
    target[field] = value
    monkeypatch.setattr(c, "_validate_cli_pin", lambda *a, **kw: runtime)
    with pytest.raises(ValueError, match="^Runtime differs from the frozen Stage A protocol$"):
        c._protocol(campaign.parent, "live", APPROVED)


@pytest.mark.parametrize("field", ["account", "job_size", "extra", "missing", "timeout", "elf"])
def test_protocol_checks_frozen_parent(campaign, field):
    parent = campaign.parent
    parent["route"] = dict(parent["route"])
    if field == "timeout":
        parent["timeout"] = float(client.TIMEOUT)
    elif field == "elf":
        parent["runtime"]["distribution"]["elf"] = "f" * 64
    elif field == "missing":
        parent["route"].pop("CODEX_ROUTER_ACCOUNT")
    elif field == "extra":
        parent["route"]["CODEX_ACCOUNTS_ROOT"] = "/shadow"
    else:
        parent["route"]["CODEX_ROUTER_" + field.upper()] = "other"
    with pytest.raises(ValueError, match="^Runtime differs from the frozen Stage A protocol$"):
        c._protocol(parent, "live", APPROVED)


def test_exact_selection_charges_report_and_summary_recovery(campaign, calls, monkeypatch):
    rows, out = campaign.rows, campaign.out
    jobs = [(f"{i:03d}-{a}.json", row["id"], a)
            for i, row in enumerate(rows, 1) for a in row["order"]]
    assert [name for name, _, _ in jobs[62:64]] == ["016-00.json", "016-11.json"]
    assert {name for name, _, _ in jobs[64:]} == {
        f"{i:03d}-{a}.json" for i in range(17, 33) for a in panels.ARMS}
    frozen = c.PARENT_DIR, c.CONT1_DIR, campaign.parent_registry, c.CONT1_REGISTRY_PATH
    before = _fingerprint(*frozen)
    save = cp.save

    def crash_on_completion(path, value):
        if path == campaign.registry and value["status"] == "completed":
            raise RuntimeError("summary durable")
        save(path, value)

    def check_locked():
        for lock in (runner._live_account_lock(), runner._live_account_lock("operator_router"),
                     cont1._readonly_parent_lock(c.PARENT_DIR),
                     cont1._readonly_parent_lock(c.CONT1_DIR), runner._locked(out)):
            with pytest.raises(BlockingIOError), lock:
                pytest.fail("writer lock released early")
        return APPROVED

    heads = MagicMock(side_effect=check_locked)
    clock = iter([1., 4.25])
    monkeypatch.setattr(runner, "monotonic", lambda: next(clock, 5.))
    with monkeypatch.context() as patch:
        patch.setattr(cp, "save", crash_on_completion)
        patch.setattr(runner, "_git_clean_head", heads)
        with pytest.raises(RuntimeError, match="summary durable"):
            campaign.run()
    assert heads.call_count == 67  # startup plus all 66 dispatches
    assert [k["ordinal"] for k in calls] == list(range(131, 197))
    assert [(k["theorem_id"], k["arm"], k["turn"]) for k in calls] == [
        (tid, arm, 1) for _, tid, arm in jobs[62:]]
    assert {p.name for p in out.glob("[0-9]*.json")} == {name for name, _, _ in jobs[62:]}
    assert not (out / "pending.json").exists()
    assert runner._read(campaign.registry)["status"] == "in_progress"
    expected = json.loads((out / "summary.json").read_text())
    monkeypatch.setattr(c, "_classified_live_response", forbidden)
    monkeypatch.setattr(lean, "verify_proof", forbidden)
    monkeypatch.setattr(repair, "index_ready", lambda: False)
    monkeypatch.setattr(repair, "prepare_index", forbidden)
    report = campaign.run()
    assert report == expected
    with pytest.raises(ValueError, match="already completed"):
        campaign.run()
    assert _fingerprint(*frozen) == before

    entry = runner._read(campaign.registry)
    protocol = runner._read(out / "protocol.json")
    assert protocol.pop("index_prep_sec") == 3.25
    assert protocol.pop("protocol_sha256") == cp.digest(protocol) == calls[0]["previous"]
    assert protocol["carried_committed"] == 128 and protocol["max_new_quarantined_cells"] == 3
    assert protocol["code"]["bprr/continue_a2.py"] == sha256(Path(c.__file__).read_bytes()).hexdigest()
    for field in ("parent_protocol_sha256", "parent_snapshot_sha256",
                  "cont1_protocol_sha256", "cont1_snapshot_sha256"):
        assert protocol[field] == report[field] == getattr(cont1 if field.startswith("parent") else c,
                                                           field.upper())
    cursor = runner._read(out / "cursor.json")
    assert cursor["count"] == 196
    assert entry == dict(out_dir=str(out), approved_commit=APPROVED, protocol_sha256=cp.digest(protocol),
                         carried_dispatched=130, max_new_calls=382, new_dispatched_calls=66,
                         new_committed_calls=66, new_quarantined_calls=0,
                         status="completed", cursor_sha256=cursor["sha256"])
    intact = [runner._read((c.PARENT_DIR if j < 30 else c.CONT1_DIR if j < 61 else out) / name)
              for j, (name, _, _) in enumerate(jobs) if j // 4 not in (7, 15)]
    assert report["complete_problem_ids"] == [r["id"] for j, r in enumerate(rows) if j not in (7, 15)]
    assert report["incomplete_problem_ids"] == ["exercise_18_4", "exercise_2_24"]
    assert report["complete_paired"] == metrics.summarize(
        intact, stage="a", arms=panels.ARMS, index_prep_sec=7.25)
    observed = report["observed_all_completed_cells"]
    assert {a: stats["n"] for a, stats in observed.items()} == {
        "00": 32, "10": 32, "01": 30, "11": 32, "Stop-at-2": 32}
    assert sum(observed[a]["calls"] for a in panels.ARMS) == 193
    assert observed["Stop-at-2"]["proved"] == 29
    assert [(q["file"], q["ordinal"], q["turn"], q["fragment_calls"], q["lost_pending_calls"])
            for q in report["quarantined"]] == [
        ("008-01.json", 53, 1, 0, 1), ("016-01.json", 130, 2, 1, 1)]
    a = report["accounting"]
    assert (a["completed_calls"], a["fragment_calls"], a["lost_pending_calls"]) == (193, 1, 2)
    assert a["cont2_routed_accounts"] == {OPERATOR_ACCOUNT: 66}
    assert a["carried_dispatched"] == 130 and a["new_dispatched_calls"] == 66
    assert a["total_dispatched_calls"] == 196 and not a["uninterrupted_timing"]
    assert [a[f"{source}_index_prep_sec"] for source in ("parent", "cont1", "cont2", "total")] == [
        2.5, 1.5, 3.25, 7.25]
    zero = dict(wins=[0, 0], losses=[0, 0], mean_delta=[0, 0])
    same = dict(proved=zero, certified_refuted=zero)
    proved = dict(proved=[1, 1], certified_refuted=[0, 0])
    assert report["sensitivity_bounds_32"] == dict(
        problems=32, scenarios=4,
        rates={"00": proved, "10": proved, "11": proved,
               "01": dict(proved=[30/32, 1], certified_refuted=[0, 0]),
               "Stop-at-2": dict(proved=[29/32, 29/32], certified_refuted=[0, 0])},
        contrasts={"11 vs 10": same, "11 vs 00": same, "10 vs 00": same,
                   "01 vs 00": dict(proved=dict(wins=[0, 0], losses=[0, 2], mean_delta=[-2/32, 0]),
                                    certified_refuted=zero),
                   "11 vs Stop-at-2": dict(proved=dict(wins=[3, 3], losses=[0, 0], mean_delta=[3/32, 3/32]),
                                           certified_refuted=zero)})


def test_three_new_gaps_including_two_turn_baseline_fragment(campaign, calls, monkeypatch):
    respond = c._classified_live_response
    targets = {(campaign.rows[i]["id"], arm) for i, arm in [(16, "00"), (17, "11"), (18, "01")]}

    def faults(text, **kwargs):
        result = respond(text, **kwargs)
        key = calls[-1]
        if (key["theorem_id"], key["arm"]) in targets:
            if key["arm"] == "00" and key["turn"] < 3:
                return _reply("skip"), "zl701465"
            raise TimeoutError("Codex CLI turn timed out")
        return result

    summarize = MagicMock(wraps=c.summarize_continued2)
    monkeypatch.setattr(c, "summarize_continued2", summarize)
    monkeypatch.setattr(c, "_classified_live_response", faults)
    report = campaign.run()
    entry = runner._read(campaign.registry)
    assert len(calls) == entry["new_dispatched_calls"] == 68
    assert entry["new_quarantined_calls"] == 3 and entry["new_committed_calls"] == 65
    assert report["complete_paired"]["problems"] == 27
    assert [q["fragment_calls"] for q in report["quarantined"]] == [0, 1, 2, 0, 0]
    a = report["accounting"]
    assert (a["completed_calls"], a["fragment_calls"], a["lost_pending_calls"]) == (190, 3, 5)
    assert a["cont2_routed_accounts"] == {OPERATOR_ACCOUNT: 63, "zl701465": 2}
    assert a["total_dispatched_calls"] == 198
    bounds = report["sensitivity_bounds_32"]
    # All siblings prove. The two failed baseline attempts rule out success by turn two.
    assert bounds["scenarios"] == 32
    assert bounds["rates"]["Stop-at-2"] == dict(proved=[28/32, 28/32], certified_refuted=[0, 0])
    assert bounds["contrasts"]["11 vs Stop-at-2"]["proved"] == dict(
        wins=[4, 4], losses=[0, 1], mean_delta=[3/32, 4/32])

    # Fragment responses must meet the same metadata requirements as completed cells.
    args, kwargs = summarize.call_args
    fragment = next(r for r in args[2] if r.get("status") == cont1._FAULT and r["attempts"])
    attempt = fragment["attempts"][0]
    assert attempt["routed_account"] == "zl701465"
    for metadata in ({}, {"routed_account": "bad alias"}, {"routed_account": None}):
        attempt.pop("routed_account", None)
        attempt.update(metadata)
        with pytest.raises(ValueError, match="^Inconsistent routed_account metadata in cont2$"):
            c.summarize_continued2(*args, **kwargs)


def test_mock_maximum_and_replay_without_live_state(campaign, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_git_clean_head", forbidden)
    monkeypatch.setattr(c, "_classified_live_response", forbidden)
    monkeypatch.setattr(c, "_validate_cli_pin", forbidden)
    monkeypatch.setattr(runner.lean_preflight, "preflight", forbidden)
    monkeypatch.setattr(lean, "verify_proof", lambda *args: _verdict("skip"))
    out = tmp_path / "offline"
    report = c.run(out, mode="mock", parent_dir=c.PARENT_DIR, cont1_dir=c.CONT1_DIR)
    a = report["accounting"]
    assert report["mode"] == "mock" and a["new_dispatched_calls"] == 66 * 4 == 264
    assert a["cont2_routed_accounts"] == {}
    assert all("routed_account" not in attempt for path in out.glob("[0-9]*.json")
               for attempt in runner._read(path)["attempts"])
    assert a["completed_calls"] + a["fragment_calls"] + a["lost_pending_calls"] == 394
    assert a["total_dispatched_calls"] == runner._read(out / "cursor.json")["count"] == 394
    assert a["total_dispatched_calls"] + 51 == 445 <= runner._LIVE_TOTAL_BUDGET
    assert not campaign.registry.exists() and not campaign.out.exists()
    monkeypatch.setattr(runner, "_request", forbidden)
    monkeypatch.setattr(lean, "verify_proof", forbidden)
    assert c.run(out) == report
    cp.write_json(out / "summary.json", dict(report, mode="live"))
    with pytest.raises(ValueError, match="Changed continuation summary"):
        c.run(out)
    cell = out / "016-00.json"
    record = runner._read(cell)
    record["attempts"][0]["routed_account"] = OPERATOR_ACCOUNT
    cp.save(cell, record)
    with pytest.raises(ValueError, match="Unexpected routed_account"):
        c.run(out)


def _interrupt_after_response(run, monkeypatch):
    save = cp.save

    def crash(path, record):
        save(path, record)
        if path.name == "pending.json" and "response" in record:
            raise RuntimeError("response durable")

    with monkeypatch.context() as patch:
        patch.setattr(cp, "save", crash)
        with pytest.raises(RuntimeError, match="response durable"):
            run()


def test_mock_pending_rejects_account_metadata(campaign, tmp_path, monkeypatch):
    out = tmp_path / "mock"
    _interrupt_after_response(lambda: c.run(out), monkeypatch)
    pending = out / "pending.json"
    received = runner._read(pending)
    assert "response" in received and "routed_account" not in received
    cp.save(pending, dict(received, routed_account=None))
    monkeypatch.setattr(runner, "_request", forbidden)
    with pytest.raises(ValueError, match="Unexpected routed_account"):
        c.run(out)


@pytest.mark.parametrize("alias", [None, 3, "", "bad/alias", "alias\n"])
def test_live_dispatch_rejects_invalid_account_before_journaling(campaign, monkeypatch, alias):
    monkeypatch.setattr(c, "_classified_live_response", lambda *a, **kw: (_reply(), alias))
    with pytest.raises(ValueError, match="invalid routed_account"):
        campaign.run()
    pending = runner._read(campaign.out / "pending.json")
    assert pending["ordinal"] == 131 and "response" not in pending and "routed_account" not in pending
    assert runner._read(campaign.registry)["new_dispatched_calls"] == 1


def test_ordinal_and_budget_ceiling_before_dispatch(campaign, monkeypatch, tmp_path):
    assert c.MAX_NEW_CALLS == 382 and c.CARRIED_DISPATCHED == 130
    with monkeypatch.context() as patch:
        patch.setattr(c, "MAX_NEW_CALLS", 383)
        with pytest.raises(ValueError, match="budget"):
            campaign.run()
    config = dict(mode="mock", model=client.AB_MODEL, effort=client.AB_EFFORT)
    pending = tmp_path / "pending.json"
    entry = dict(new_dispatched_calls=381)
    for ordinal in (511, 513, 512.0):
        with pytest.raises(ValueError, match="budget"):
            c._dispatch("fixture", dict(ordinal=ordinal, turn=1), config, pending, entry)
        assert not pending.exists() and entry["new_dispatched_calls"] == 381
    active, fault = c._dispatch("fixture", dict(ordinal=512, turn=1), config, pending, entry)
    assert entry["new_dispatched_calls"] == 382 and fault is None
    with pytest.raises(ValueError, match="budget"):
        c._dispatch("fixture", dict(ordinal=513, turn=1), config, pending, entry)
    assert runner._read(pending) == active and entry["new_dispatched_calls"] == 382


def _stop_before_next_request(campaign, monkeypatch):
    with monkeypatch.context() as patch:
        heads = iter([APPROVED, "d" * 40])
        patch.setattr(runner, "_git_clean_head", lambda: next(heads))
        patch.setattr(c, "_classified_live_response", forbidden)
        with pytest.raises(ValueError, match="approved commit"):
            campaign.run()


@pytest.mark.parametrize("after_debit", [False, True])
def test_bare_pending_never_redispatched(campaign, calls, monkeypatch, after_debit):
    save = cp.save

    def crash(path, record):
        save(path, record)
        if (path == campaign.registry and record["new_dispatched_calls"] == 1 if after_debit
                else path == campaign.out / "pending.json"):
            raise RuntimeError("bare key")

    with monkeypatch.context() as patch:
        patch.setattr(cp, "save", crash)
        with pytest.raises(RuntimeError, match="bare key"):
            campaign.run()
    path = campaign.out / "pending.json"
    before = _fingerprint(path, campaign.registry)
    with pytest.raises(ValueError, match="pending request"):
        campaign.run()
    assert not calls and _fingerprint(path, campaign.registry) == before
    assert runner._read(path)["ordinal"] == 131
    assert runner._read(campaign.registry)["new_dispatched_calls"] == int(after_debit)


@pytest.fixture
def journaled(campaign, calls, monkeypatch):
    _interrupt_after_response(campaign.run, monkeypatch)
    assert runner._read(campaign.registry)["new_dispatched_calls"] == len(calls) == 1
    return campaign.out / "pending.json"


def test_resume_saved_response_once(campaign, calls, journaled, monkeypatch):
    received = runner._read(journaled)
    assert received["routed_account"] == OPERATOR_ACCOUNT
    _stop_before_next_request(campaign, monkeypatch)
    attempt, = runner._read(campaign.out / "016-00.json")["attempts"]
    runner._match(attempt, received)
    assert not journaled.exists() and len(calls) == 1
    entry = runner._read(campaign.registry)
    assert entry["new_dispatched_calls"] == entry["new_committed_calls"] == 1


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("metadata", [{}, {"routed_account": None}, {"routed_account": 42},
                                      {"routed_account": ""}, {"routed_account": "bad/name"}])
def test_live_replay_requires_valid_routed_account(campaign, calls, journaled, monkeypatch,
                                                  committed, metadata):
    if committed:
        _stop_before_next_request(campaign, monkeypatch)
    path = campaign.out / "016-00.json" if committed else journaled
    record = runner._read(path)
    attempt = record["attempts"][0] if committed else record
    assert attempt.pop("routed_account") == OPERATOR_ACCOUNT
    attempt.update(metadata)
    cp.save(path, record)
    before = _fingerprint(path, campaign.registry)
    with pytest.raises(ValueError, match="invalid routed_account"):
        campaign.run()
    assert len(calls) == 1 and _fingerprint(path, campaign.registry) == before


def test_committed_route_is_bound_to_cursor(campaign, calls, journaled, monkeypatch):
    _stop_before_next_request(campaign, monkeypatch)
    path = campaign.out / "016-00.json"
    record = runner._read(path)
    record["attempts"][0]["routed_account"] = "zl701465"
    cp.save(path, record)
    with pytest.raises(ValueError, match="changed receipt at committed cursor"):
        campaign.run()
    assert len(calls) == 1


@pytest.mark.parametrize("field,value", [
    ("approved_commit", "b" * 40), ("protocol_sha256", "e" * 64), ("out_dir", "/other"),
    ("max_new_calls", 383), ("carried_dispatched", 129), ("new_dispatched_calls", 0),
    ("new_dispatched_calls", 2), ("new_dispatched_calls", True), ("new_committed_calls", 1),
    ("new_quarantined_calls", 1), ("status", "unknown"), ("cursor_sha256", "0" * 64)])
def test_cont2_registry_must_match_exactly(campaign, calls, journaled, field, value):
    entry = dict(runner._read(campaign.registry), **{field: value})
    cp.save(campaign.registry, entry)
    before = _fingerprint(journaled, campaign.registry)
    with pytest.raises(ValueError, match="registry"):
        campaign.run()
    assert len(calls) == 1 and _fingerprint(journaled, campaign.registry) == before


@pytest.mark.parametrize("damage", [
    "missing_registry", "missing_protocol", "missing_pending", "cursor", "turn", "ordinal",
    "previous", "protocol_drift", "extra_cell", "summary", "index"])
def test_reject_stale_or_corrupt_tail(campaign, calls, journaled, damage):
    out = campaign.out
    protocol = out / "protocol.json"
    if damage == "missing_registry":
        campaign.registry.unlink()
    elif damage == "missing_protocol":
        protocol.unlink()
    elif damage == "missing_pending":
        journaled.unlink()
    elif damage == "cursor":
        cp.save(out / "cursor.json", dict(count=131, sha256="a" * 64))
    elif damage in ("turn", "ordinal", "previous"):
        value = dict(turn=True, ordinal=131., previous="c" * 64)[damage]
        cp.save(journaled, dict(runner._read(journaled), **{damage: value}))
    elif damage == "protocol_drift":
        cp.save(protocol, dict(runner._read(protocol), max_calls=513))
    else:
        (out / {"extra_cell": "016-01.json", "summary": "summary.json",
                "index": "index_prep.pending"}[damage]).touch()
    with pytest.raises(ValueError):
        campaign.run()
    assert len(calls) == 1


@pytest.mark.parametrize("phase", ["original", "repair", "refute", "vacuity"])
def test_interrupted_lean_phase_halts_without_retry(campaign, calls, monkeypatch, phase):
    def fail(*args, **kwargs):
        raise TimeoutError("Codex CLI turn timed out")  # Even an identical message is outside dispatch.

    if phase in ("repair", "refute"):
        # The first job is 016-00. Fail the proof on 016-11 to enter the desired phase.
        monkeypatch.setattr(lean, "verify_proof",
                            lambda *a: _verdict("trivial" if len(calls) == 1 else "skip"))
    owner, attr = dict(original=(lean, "verify_proof"), repair=(repair, "attempt_local_repair"),
                       refute=(refute, "attempt_whole_refutation"),
                       vacuity=(scope, "audit_premise_vacuity"))[phase]
    monkeypatch.setattr(owner, attr, fail)
    with pytest.raises(TimeoutError):
        campaign.run()
    path = campaign.out / "pending.json"
    pending = runner._read(path)
    assert pending["verification_in_progress"] == phase and "response" in pending
    with pytest.raises(ValueError, match="Interrupted Lean"):
        campaign.run()
    entry = runner._read(campaign.registry)
    assert entry["new_dispatched_calls"] == len(calls) == 1 + int(phase in ("repair", "refute"))
    assert entry["new_quarantined_calls"] == 0 and runner._read(path) == pending


@pytest.mark.parametrize("boundary", ["cell", "cursor", "unlink", "registry"])
@pytest.mark.parametrize("fault", [False, True])
def test_interrupted_commit_only_repairs_one_step(campaign, calls, monkeypatch, boundary, fault):
    save = cp.save
    respond = c._classified_live_response

    def transient(text, **kwargs):
        respond(text, **kwargs)
        raise c.ClassifiedTransientTransportError("Transient post-route transport error (exit 1): 502")

    def crash(path, record):
        committing = (path == campaign.registry
                      and record["new_committed_calls"] + record["new_quarantined_calls"] == 1)
        if boundary == "unlink" and committing:
            assert not (campaign.out / "pending.json").exists()
            raise RuntimeError("interrupted commit")
        save(path, record)
        if ((boundary == "cell" and path.name == "016-00.json")
                or (boundary == "cursor" and path.name == "cursor.json")
                or (boundary == "registry" and committing)):
            raise RuntimeError("interrupted commit")

    with monkeypatch.context() as patch:
        patch.setattr(cp, "save", crash)
        if fault:
            patch.setattr(c, "_classified_live_response", transient)
        with pytest.raises(RuntimeError, match="interrupted commit"):
            campaign.run()
    entry = runner._read(campaign.registry)
    assert entry["new_committed_calls"] + entry["new_quarantined_calls"] == int(boundary == "registry")
    _stop_before_next_request(campaign, monkeypatch)
    entry = runner._read(campaign.registry)
    assert entry["new_dispatched_calls"] == len(calls) == 1
    assert entry["new_committed_calls"] == int(not fault)
    assert entry["new_quarantined_calls"] == int(fault)
    assert runner._read(campaign.out / "cursor.json") == dict(count=131, sha256=entry["cursor_sha256"])
    assert not (campaign.out / "pending.json").exists()


@pytest.mark.parametrize("error", [
    "changed", "Codex CLI turn timed out ", "Routed Codex CLI exited with status 1: 502",
    "Transient post-route transport error (exit nonsense",
    "Transient post-route transport error (exit 0): 503",
    "Transient post-route transport error (exit 1): ",
    "Transient post-route transport error (exit 1): 503 quota",
    "Transient post-route transport error (exit 1): 503 insufficient_quota",
    "Transient post-route transport error (exit 1): stream disconnected usage_limit_reached",
    "Transient post-route transport error (exit 1): 503 headroom exhausted",
    "Transient post-route transport error (exit 1): 502 TOKEN EXPIRED",
    "Transient post-route transport error (exit 1): invalid_grant stream disconnected",
    "Transient post-route transport error (exit 1): refresh_token_reused stream disconnected",
    "Transient post-route transport error (exit 1): 401",
    "Transient post-route transport error (exit 1): 503",
])
def test_quarantine_reason_and_registry_anchor(campaign, calls, monkeypatch, error):
    respond = c._classified_live_response

    def timeout(text, **kwargs):
        respond(text, **kwargs)
        raise TimeoutError("Codex CLI turn timed out")

    with monkeypatch.context() as patch:
        patch.setattr(c, "_classified_live_response", timeout)
        patch.setattr(runner, "_git_clean_head", lambda: "c" * 40 if calls else APPROVED)
        with pytest.raises(ValueError, match="approved commit"):
            campaign.run()
    path = campaign.out / "016-00.json"
    record = runner._read(path)
    record["quarantine"]["error"] = error
    cp.save(path, record)
    cp.save(campaign.out / "cursor.json", runner._next(dict(calls[0], quarantine=record["quarantine"])))
    # A syntactically admissible replacement must still fail the host anchor.
    expected = ("registry" if error == "Transient post-route transport error (exit 1): 503"
                else "Invalid transport quarantine receipt")
    with pytest.raises(ValueError, match=expected):
        campaign.run()
    assert len(calls) == 1


@pytest.mark.parametrize("stdout,stderr", [
    ('{"message":"\\u0034\\u0032\\u0039"}', OPERATOR_ROUTED + "stream disconnected"),
    ("", OPERATOR_ROUTED + '{"message":"\\u0071uota"}\nstream disconnected'),
    ("", OPERATOR_ROUTED.rstrip() + " stream disconnected\nunknown failure"),
    ("", "HTTP 502\n" + OPERATOR_ROUTED + "unknown failure"),
    ("", "[codex-router] routed to zl701465 (fixture)\nstream disconnected: usage_limit_reached"),
    ("", "[codex-router] routed to zl701465 (fixture)\n503 insufficient_quota"),
    ("", "[codex-router] routed to zl701465 (fixture)\n503 headroom exhausted"),
    ("", "503 transient before routing\n[codex-router] routed to zl701465 (fixture)\nunknown failure"),
    ("", "[codex-router] routed to zl701465 (503 ms)\nunknown failure"),
    ("", "[codex-router] routed to zl701465 (fixture)\nelapsed: 503 ms\nunknown failure"),
    ("", "[codex-router] routed to zl701465 (fixture)\nline 503: syntax error"),
    ('{"type":"turn.failed","error":{"message":"API failure:\\n429 Too Many Requests"}}\n',
     "[codex-router] routed to zl701465 (fixture)\nstream disconnected"),
    ('{"type":"turn.failed","error":{"message":"usage_limit_reached"}}\n',
     "[codex-router] routed to zl701465 (fixture)\nstream disconnected"),
])
def test_strict_exit_classification_halts_on_compound_preroute_and_stdout_fatals(stdout, stderr):
    with pytest.raises(RuntimeError) as exc:
        c._raise_exit_error(1, stdout, stderr, allowed_accounts=ACCOUNTS)
    assert not isinstance(exc.value, c.ClassifiedTransientTransportError)


@pytest.mark.parametrize("allowed", [None, [], ["zl701465"], set(), frozenset(), {"zl701465", ""},
                                     {"zl701465", 1}, {"bad/name"}, {"bad\n"}])
def test_exit_requires_valid_account_set(allowed):
    with pytest.raises(ValueError, match="account"):
        c._raise_exit_error(1, "", ROUTED + "HTTP 503", allowed_accounts=allowed)


def test_headroom_and_routing_mismatch_preserve_stderr_tail(routed):
    with pytest.raises(RuntimeError, match="sufficient free headroom.*detail_42"):
        c._raise_exit_error(1, "", "sufficient free headroom detail_42", allowed_accounts=ACCOUNTS)
    routed.events.append((0, "[codex-router] routed to other (mismatch_tail_99)"))
    with pytest.raises(RuntimeError, match="mismatch_tail_99"):
        c._classified_live_response("probe")


def test_timeout_with_partial_fatal_stderr_raises_fatal_runtime_error(routed):
    routed.events.append(subprocess.TimeoutExpired(
        "codex", client.TIMEOUT, output=b"", stderr=b"HTTP 429 rate_limit_exceeded"))
    with pytest.raises(RuntimeError, match="fatal diagnostic.*429") as exc:
        c._classified_live_response("probe")
    assert type(exc.value) is RuntimeError
    assert routed.stopped == routed.calls


@pytest.mark.parametrize("kind,out,err", [
    ("exit", "", ROUTED + "elapsed: 503 ms\nunknown failure"),
    ("exit", '{"type":"turn.failed","error":{"message":"API failure:\\n429 Too Many Requests"}}\n',
     ROUTED + "stream disconnected"),
    ("timeout", b'{"type":"turn.failed","error":{"message":"API failure:\\n429 Too Many Requests"}}\n', b""),
    ("exit", "", ROUTED + "invalid_grant\nstream disconnected"),
    ("exit", "", ROUTED + "refresh_token_reused\nstream disconnected"),
    ("timeout", b"", b"invalid_grant: please sign in again\n"),
    ("timeout", b"", b"[codex-router] routed to other (fixture)\n"),
    ("timeout", b"", (ROUTED * 2).encode()),
    ("timeout", b"", (OPERATOR_ROUTED + ROUTED).encode()),
    ("exit", "", OPERATOR_ROUTED + ROUTED + "HTTP 503"),
    ("exit", "", "[codex-router] routed to other (fixture)\nHTTP 503"),
    ("success", "", OPERATOR_ROUTED + ROUTED),
    ("success", "", OPERATOR_ROUTED * 2),
    ("success", "", ""),
    ("success", "", "[codex-router] routed to bad/name (fixture)\n"),
])
def test_subprocess_boundary_halts_at_131_and_never_dispatches_132(campaign, routed, kind, out, err):
    if kind == "timeout":
        routed.events.append(subprocess.TimeoutExpired("codex", client.TIMEOUT, output=out, stderr=err))
    elif kind == "exit":
        routed.events.append((1, err, out))
    else:
        routed.events.append((0, err))
    with pytest.raises(RuntimeError) as exc:
        campaign.run()
    assert type(exc.value) is RuntimeError
    if kind == "success":
        assert "did not confirm routing to a configured account" in str(exc.value)
    if kind == "timeout":
        assert routed.stopped == routed.calls
        assert ("contradictory routing" if b"routed to" in err else "fatal diagnostic") in str(exc.value)
    _assert_fatal_debit(campaign, routed)
