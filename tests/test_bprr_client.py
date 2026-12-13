"""Host preflight is offline. All turn processes and accounts are synthetic."""

import json
import os
from pathlib import Path
import subprocess
from unittest.mock import MagicMock

import pytest

from ha_hegel_b2 import cli_client, runtime_static
from ha_hegel_b2.bprr import client


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected preflight or process")


def test_installed_pin_offline_only(monkeypatch):
    popen = subprocess.Popen
    calls = []

    def offline(command, **kwargs):
        binary, *args = command
        assert binary in (cli_client._REAL, cli_client._CLI)
        assert "exec" not in args
        assert (args in (["--version"], ["debug", "models", "--bundled"]) or
                args[-2:] in (["debug", "models"], ["app-server", "--print-startup-config"]))
        assert set(kwargs["env"]) == {"LANG", "PATH", "CODEX_HOME"}
        calls.append(command)
        return popen(command, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", offline)
    monkeypatch.setattr(cli_client, "validate_cli_pin", forbidden)
    monkeypatch.setattr(cli_client, "live_response", forbidden)
    pin = client.validate_cli_pin()
    assert len(calls) == 5
    assert (pin["version"], pin["model"], pin["effort"], pin["account"]) == (
        "codex-cli 0.177.3", "gpt-6.3-astra", "ultra", "zl701465")
    assert pin["distribution"]["account_router"] == (
        "0a2b3f91e2283d8773b484dafdba8c0cb1c943b0e1b52488e229196100bebb53")
    assert pin["bundled_model_sha256"] == runtime_static.AB_MODEL_SHA
    assert pin["catalog_tool_overrides"]["shell_type"] == "disabled"
    assert not pin["catalog_tool_overrides"]["supports_search_tool"]
    assert pin["request_max_retries"] == pin["stream_max_retries"] == 0
    assert pin["supports_websockets"] is False


@pytest.mark.parametrize("model,effort", [
    ("gpt-6.2-sol", "low"), ("gpt-6.2-sol", "medium"), ("gpt-6.2-sol", "ultra"),
    ("gpt-6.3-astra", "medium"), ("other", "ultra"),
])
def test_reject_pair_before_preflight(monkeypatch, model, effort):
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(client, "_static_gate", forbidden)
    with pytest.raises(ValueError, match="Unregistered"):
        client.validate_cli_pin(effort, model=model)
    with pytest.raises(ValueError, match="Unregistered"):
        client.live_response("fixture", model=model, effort=effort)


def test_router_drift_blocks_both_entrypoints(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setitem(client.PINS, "account_router", runtime_static.PINS["account_router"])
    with pytest.raises(ValueError, match="account_router"):
        client.validate_cli_pin()
    with pytest.raises(ValueError, match="account_router"):
        client.live_response("fixture")


@pytest.mark.parametrize("fault", [None, "route", "usage", "text", "tool"])
def test_one_isolated_turn(tmp_path, monkeypatch, fault):
    home = tmp_path / "account"
    home.mkdir()
    (home / "auth.json").write_text("{}")
    monkeypatch.setattr(cli_client, "_ACCOUNT_HOME", home)
    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "foreign")
    monkeypatch.setenv("CODEX_ROUTER_DISABLED", "1")
    monkeypatch.setenv("CODEX_ROUTER_JOB_SIZE", "small")
    monkeypatch.setenv("CODEX_ROUTER_BACKUP_AUTO_REDEEM", "1")
    forwarded = cli_client._PROXY_KEYS
    monkeypatch.setattr(client, "_static_gate", lambda: None)
    catalog = {"models": [dict(slug=client.AB_MODEL, **cli_client._catalog_overrides({}))]}
    monkeypatch.setattr(cli_client, "_checked_catalog", lambda effort, model: catalog)
    usage = dict(input_tokens=8, cached_input_tokens=2, output_tokens=5, reasoning_output_tokens=3)
    process = MagicMock(returncode=0)
    process.__enter__.return_value = process

    def launch(command, *, env, cwd, **kwargs):
        assert command[:5] == [str(cli_client._CLI), "exec", "--strict-config", "--model", "gpt-6.3-astra"]
        assert command[command.index("--sandbox") + 1] == "read-only"
        assert {"--ephemeral", "--ignore-user-config", "--ignore-rules", "--json",
                'model_reasoning_effort="ultra"', "features.memories=false"} <= set(command)
        for setting in ("request_max_retries=0", "stream_max_retries=0", "supports_websockets=false"):
            assert any(setting in argument for argument in command)
        assert env["CODEX_ROUTER_ACCOUNT"] == "zl701465"
        assert env["CODEX_ROUTER_JOB_SIZE"] == "heavy" and env["CODEX_ROUTER_BACKUP_AUTO_REDEEM"] == "0"
        assert "CODEX_ROUTER_DISABLED" not in env
        account, = Path(env["CODEX_ACCOUNTS_ROOT"]).iterdir()
        assert account.name == "zl701465" and account.resolve() == home
        assert json.loads((cwd.parent / "model-catalog.json").read_text()) == catalog
        last = Path(command[command.index("--output-last-message") + 1])
        last.write_text("wrong" if fault == "text" else "rfl")
        item = "tool" if fault == "tool" else "agent_message"
        events = [dict(type="item.completed", item=dict(type=item, text="rfl")),
                  dict(type="turn.completed", usage={} if fault == "usage" else usage)]
        alias = "other" if fault == "route" else "zl701465"
        process.communicate.return_value = ("\n".join(map(json.dumps, events)),
                                            f"[codex-router] routed to {alias} (fixture)")
        return process

    monkeypatch.setattr(subprocess, "Popen", launch)
    if fault:
        with pytest.raises((ValueError, RuntimeError)):
            client.live_response("fixture")
    else:
        result = client.live_response("fixture")
        assert result.text == "rfl" and result.usage == usage
    process.communicate.assert_called_once_with("fixture", timeout=3600)
    assert os.environ["CODEX_ROUTER_ACCOUNT"] == "foreign"
    assert os.environ["CODEX_ROUTER_JOB_SIZE"] == "small"
    assert cli_client._PROXY_KEYS == forwarded


def test_live_response_sigterm_stops_process_group_and_restores_handler(tmp_path, monkeypatch):
    import signal as sig
    stopped = []

    class FakeProc:
        pid = 424242

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def communicate(self, *_args, **_kwargs):
            os.kill(os.getpid(), sig.SIGTERM)
            return "", ""

    account_home = tmp_path / "zl"
    account_home.mkdir()
    (account_home / "auth.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(client, "_static_gate", lambda: None)
    monkeypatch.setattr(cli_client, "_checked_catalog", lambda *a, **k: {"models": [{}]})
    monkeypatch.setattr(cli_client, "_config_args", lambda *a, **k: [])
    monkeypatch.setattr(cli_client, "_ACCOUNT_HOME", account_home)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: FakeProc())
    monkeypatch.setattr(client, "_stop_group", lambda proc: stopped.append(proc.pid))
    before = sig.getsignal(sig.SIGTERM)
    with pytest.raises(SystemExit) as exc:
        client.live_response("test")
    assert exc.value.code == 128 + sig.SIGTERM
    assert stopped == [424242]
    assert sig.getsignal(sig.SIGTERM) is before

