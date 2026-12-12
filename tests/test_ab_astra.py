"""Offline-only A+B contract. Every account, distribution and process is synthetic."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ha_hegel_b2 import cli_client as cc


@pytest.fixture
def simulated(tmp_path, monkeypatch):
    home = tmp_path / "fixture"
    home.mkdir()
    (home / "auth.json").write_text("{}")
    monkeypatch.setattr(cc, "_ACCOUNT_HOME", home)
    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "unrelated")
    monkeypatch.setattr(cc.subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected process"))
    state = SimpleNamespace(drift=False, fault=None, calls=[], pins=[])
    usage = dict(input_tokens=10, cached_input_tokens=3, output_tokens=4, reasoning_output_tokens=2)

    def gate(model=cc.MODEL):
        state.pins.append(model)
        return dict(version=cc.VERSION, model=model, digests={"elf": "fixture"},
                    model_sha256="fixture", ultra_supported=True, medium_supported=True)

    def offline(root, *args, binary=cc._REAL):
        if args == ("--version",):
            return cc._VERSION
        if args == ("debug", "models", "--bundled"):
            levels = [{"effort": x} for x in ("low", "medium", "ultra")]
            return json.dumps({"models": [dict(slug=m, supported_reasoning_levels=levels)
                                         for m in ("gpt-6.2-sol", "gpt-6.3-astra")]})
        if args[-2:] == ("app-server", "--print-startup-config"):
            return json.dumps({"appServerVersion": cc.VERSION})
        assert args[-2:] == ("debug", "models")
        catalog = json.loads((root / "model-catalog.json").read_text())
        if state.drift:
            catalog["models"][0]["supports_search_tool"] = True
        return json.dumps(catalog)

    class Process:
        returncode = 0

        def __init__(self, command, *, env, cwd, **kw):
            state.calls.append(command)
            assert command[:2] == [str(cc._CLI), "exec"]
            assert command[command.index("--model")+1] == "gpt-6.3-astra"
            assert [a for a in command if a.startswith("model_reasoning_effort=")] == [
                'model_reasoning_effort="ultra"']
            assert command[command.index("--sandbox")+1] == "read-only"
            assert "--ephemeral" in command and "--ignore-user-config" in command
            assert env["CODEX_ROUTER_JOB_SIZE"] == "heavy"
            assert "CODEX_ROUTER_ACCOUNT" not in env
            assert env["CODEX_ROUTER_BACKUP_AUTO_REDEEM"] == "0"
            entry, = Path(env["CODEX_ACCOUNTS_ROOT"]).iterdir()
            assert entry.name == "zl701465" and entry.resolve() == home
            model, = json.loads((Path(cwd).parent / "model-catalog.json").read_text())["models"]
            assert model["slug"] == "gpt-6.3-astra"
            assert not model["supports_search_tool"] and model["shell_type"] == "disabled"
            self.last = Path(command[command.index("--output-last-message")+1])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def communicate(self, prompt, timeout):
            assert prompt == "fixture" and timeout > 0
            self.last.write_text("wrong" if state.fault == "text" else "rfl")
            events = [dict(type="item.completed", item=dict(type="agent_message", text="rfl")),
                      dict(type="turn.completed", usage={} if state.fault == "usage" else usage)]
            route = "other" if state.fault == "route" else "zl701465"
            return "\n".join(map(json.dumps, events)), f"[codex-router] routed to {route} (fixture)"

    monkeypatch.setattr(cc, "_static_gate", gate)
    monkeypatch.setattr(cc, "_offline", offline)
    monkeypatch.setattr(cc.subprocess, "Popen", Process)
    cc._checked_catalog.cache_clear()
    yield state
    cc._checked_catalog.cache_clear()


def test_exact_study_pin_and_invocation(simulated):
    assert cc.AB_MODEL == "gpt-6.3-astra"
    pin = cc.validate_cli_pin("ultra", model=cc.AB_MODEL)
    assert (pin["model"], pin["effort"], pin["account"]) == (cc.AB_MODEL, "ultra", "zl701465")
    result = cc.live_response("fixture", model=cc.AB_MODEL, effort="ultra")
    assert result.text == "rfl" and result.usage["input_tokens"] == 10
    assert simulated.pins == [cc.AB_MODEL, cc.AB_MODEL] and len(simulated.calls) == 1


@pytest.mark.parametrize("model,effort", [
    ("gpt-6.3-astra", "low"), ("gpt-6.3-astra", "medium"), ("gpt-6.2-sol", "ultra")])
def test_mismatched_study_pair_never_launches(simulated, model, effort):
    with pytest.raises(ValueError):
        cc.validate_cli_pin(effort, model=model)
    with pytest.raises(ValueError):
        cc.live_response("fixture", model=model, effort=effort)
    assert not simulated.calls


def test_tool_drift_blocks_first_request(simulated):
    simulated.drift = True
    with pytest.raises(RuntimeError):
        cc.live_response("fixture", model=cc.AB_MODEL, effort="ultra")
    assert not simulated.calls


@pytest.mark.parametrize("fault", ["route", "usage", "text"])
def test_bad_first_result_never_retried(simulated, fault):
    simulated.fault = fault
    with pytest.raises((RuntimeError, ValueError)):
        cc.live_response("fixture", model=cc.AB_MODEL, effort="ultra")
    assert len(simulated.calls) == 1


def test_exact_catalog_shape_with_unadvertised_fields(simulated):
    pin = cc.validate_cli_pin("ultra", model=cc.AB_MODEL)
    opt = {"prefer_websockets", "supports_parallel_tool_calls"}
    assert not opt.intersection(pin["catalog_tool_overrides"])
    assert pin["catalog_tool_overrides"] == {k: v for k, v in cc._TOOL_CAPABILITIES.items() if k not in opt}
    assert not pin["supports_websockets"]
    assert any("supports_websockets=false" in arg for arg in cc.CLI_OVERRIDES)
    for key in opt:
        overrides = cc._catalog_overrides({key: True})
        assert overrides[key] is False
        assert not (opt - {key}).intersection(overrides)
