"""Isolated distribution and offline-gate tests. No real client is launched."""
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from ha_hegel_b2 import cli_client as cc, runtime_static as rt


@pytest.fixture(autouse=True)
def prohibit_process(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("process invocation in a mock-only test")

    monkeypatch.setattr(cc.subprocess, "run", reject)
    monkeypatch.setattr(cc.subprocess, "Popen", reject)
    cc._checked_catalog.cache_clear()
    yield
    cc._checked_catalog.cache_clear()


@pytest.fixture
def runtime(monkeypatch):
    state = SimpleNamespace(
        static=dict(version="0.177.3", model="gpt-6.2-sol", medium_supported=True,
                    digests={"elf": "example"}, model_sha256="catalog"),
        versions={cc._CLI: "0.177.3", cc._REAL: "0.177.3"},
        startup="0.177.3", drift=False, calls=[],
        bundled=[dict(slug="gpt-6.2-sol", supported_reasoning_levels=[{"effort": "medium"}],
                      tool_mode="code_mode_only", prefer_websockets=True, supports_parallel_tool_calls=True,
                      experimental_supported_tools=["clock"], shell_type="shell_command")],
    )

    def fake(root, *args, binary=cc._REAL):
        state.calls.append((binary, args))
        if args == ("--version",):
            return f"codex-cli {state.versions[binary]}\n"
        if args == ("debug", "models", "--bundled"):
            return json.dumps({"models": state.bundled})
        if args[-2:] == ("app-server", "--print-startup-config"):
            assert args[0] == "--strict-config"
            return json.dumps({"appServerVersion": state.startup})
        assert args[-2:] == ("debug", "models")
        catalog = json.loads((root / "model-catalog.json").read_text())
        if state.drift:
            catalog["models"][0]["supports_search_tool"] = True
        return json.dumps(catalog)

    monkeypatch.setattr(cc, "inspect_runtime", lambda: state.static)
    monkeypatch.setattr(cc, "_offline", fake)
    return state


def test_pin_checks_both_paths_and_explicit_tool_controls(runtime):
    pin = cc.validate_cli_pin()
    assert pin["version"] == "codex-cli 0.177.3"
    assert (pin["model"], pin["account"], pin["effort"]) == ("gpt-6.2-sol", "zl701465", "medium")
    assert pin["catalog_tool_overrides"] == dict(
        tool_mode="direct", shell_type="disabled", apply_patch_tool_type=None,
        experimental_supported_tools=[], supports_search_tool=False,
        multi_agent_version="disabled", node_repl_disabled=True,
        prefer_websockets=False, supports_parallel_tool_calls=False,
    )
    assert [binary for binary, args in runtime.calls if args == ("--version",)] == [cc._REAL, cc._CLI]
    for _, args in runtime.calls[-2:]:
        assert 'model_reasoning_effort="medium"' in args
        assert 'web_search="disabled"' in args and "mcp_servers={}" in args
        assert all(f"features.{name}=false" in args for name in cc._DISABLED_FEATURES)
        assert any("request_max_retries=0,stream_max_retries=0,supports_websockets=false" in a
                   for a in args)


@pytest.mark.parametrize("key", ["version", "model", "medium_supported"])
def test_static_drift_halts_before_client(runtime, key):
    runtime.static[key] = "changed"
    with pytest.raises(RuntimeError, match="package"):
        cc.validate_cli_pin()
    assert not runtime.calls


@pytest.mark.parametrize("path", [cc._CLI, cc._REAL])
def test_revalidate_even_after_cache_hit(runtime, path):
    cc.validate_cli_pin()
    runtime.versions[path] = "0.174.0"
    with pytest.raises(RuntimeError, match="both CLI paths"):
        cc.validate_cli_pin()


def test_effective_catalog_or_startup_drift(runtime):
    runtime.startup = "0.174.0"
    with pytest.raises(RuntimeError, match="app server"):
        cc.validate_cli_pin()
    runtime.startup = rt.VERSION
    runtime.drift = True
    with pytest.raises(RuntimeError, match="tool-disabled"):
        cc.validate_cli_pin()


def test_missing_effort_and_duplicate_models(runtime):
    runtime.bundled[0]["supported_reasoning_levels"] = [{"effort": "high"}]
    with pytest.raises(RuntimeError, match="effort"):
        cc.validate_cli_pin()
    runtime.bundled *= 2
    with pytest.raises(RuntimeError, match="one bundled"):
        cc.validate_cli_pin()


def test_embedded_catalog_is_separate_from_permission_to_launch(tmp_path, monkeypatch):
    model = dict(slug=rt.MODEL, supported_reasoning_levels=[{"effort": "medium"}])
    encoded = json.dumps(model, separators=(",", ":"), sort_keys=True).encode()
    monkeypatch.setattr(rt, "MODEL_SHA", sha256(encoded).hexdigest())
    native = tmp_path / "native"
    native.write_bytes(b"\x7fELF" + encoded + b"\x00")
    assert rt._embedded_model(native) == model
    monkeypatch.setattr(rt, "PINS", {"elf": sha256(native.read_bytes()).hexdigest()})
    rt._check_file(native, "elf")
    native.write_bytes(b"\x7fELF" + encoded * 2)
    with pytest.raises(ValueError, match="unique"):
        rt._embedded_model(native)
    with pytest.raises(ValueError, match="elf"):
        rt._check_file(native, "elf")
