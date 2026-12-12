import json

import pytest

from ha_hegel_b2 import checkpoint, paired, pair_replay, runner


def test_regenerate_and_recover():
    report = pair_replay.run()
    assert (report["changed_first"], report["identical_first"]) == (12, 8)
    assert report["matched_later"] == 60 and report["largest_addition"] <= 64
    assert report["interruptions"] == 160 and not report["model_calls"]


def test_frozen_manifest(monkeypatch, tmp_path):
    rows, manifest = paired.load()
    assert checkpoint.digest(rows[6]) == "064c9cfe3a79121e0e5685021b65d2d3d89fb52f7e668550f6630bd40503bc97"
    for exposed, count in [(True, 6), (False, 4)]:
        group = [t for t in manifest["targets"] if bool(t["line"]) == exposed]
        for arm in paired.ARMS:
            assert sum(t["order"][0] == arm for t in group) == count
    manifest["targets"][0]["order"].reverse()
    monkeypatch.setattr(paired, "MANIFEST", tmp_path/"test.json")
    checkpoint.write_json(paired.MANIFEST, manifest)
    with pytest.raises(ValueError, match="design"):
        paired.load()


@pytest.mark.parametrize("args", [dict(n_theorems=19), dict(turns=5), dict(turns=3),
                                  dict(arms=("ha_hegel",)), dict(effort="low")])
def test_fixed_protocol(args, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "validate_cli_pin", lambda *a: pytest.fail())
    with pytest.raises(ValueError, match="Frozen"):
        runner.run_experiment(out_dir=tmp_path, paired_panel=True, mode="live", **args)
    with pytest.raises(ValueError, match="distinct"):
        runner.run_experiment(out_dir=tmp_path, arms=paired.ARMS)


def test_gate_before_cli(monkeypatch, tmp_path):
    monkeypatch.setattr(paired, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(runner, "validate_cli_pin", lambda *a: pytest.fail())
    results = iter(["abc", "", json.dumps(dict(head_sha="old", ok=True, allowed=True,
                                                has_head_tier1_audit=True))])
    monkeypatch.setattr(paired.subprocess, "check_output", lambda *a, **kw: next(results))
    with pytest.raises(ValueError, match="post-build"):
        runner.run_experiment(out_dir=tmp_path, paired_panel=True, mode="live")


def test_no_cross_arm_state_or_pending_retry(monkeypatch, tmp_path):
    monkeypatch.setattr(paired, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(runner.lean_preflight, "preflight", lambda: "fixture")
    monkeypatch.setattr(paired, "require_review", lambda: "fixture")
    monkeypatch.setattr(runner, "validate_cli_pin", lambda *a: None)
    monkeypatch.setattr(runner, "record_theorem_outcome", lambda *a: pytest.fail())
    monkeypatch.setattr(runner, "verify_proof", lambda *a: runner.LeanVerifyResult(True, False, [], 0, ""))
    calls = []

    def respond(prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 3:
            raise TimeoutError()
        return runner.LLMResponse("rfl", dict.fromkeys(runner.USAGE_KEYS, 0), 0.0)

    monkeypatch.setattr(runner, "live_response", respond)
    params = dict(out_dir=tmp_path, paired_panel=True, mode="live")
    with pytest.raises(TimeoutError):
        runner.run_experiment(**params)
    with pytest.raises(ValueError, match="Single paired campaign"):
        runner.run_experiment(**{**params, "out_dir": tmp_path/"duplicate"})
    with pytest.raises(ValueError, match="Interrupted"):
        runner.run_experiment(**params)
    assert len(calls) == 3 and calls[1] == calls[0] + paired.load()[1]["targets"][0]["line"]


@pytest.fixture
def received(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(paired, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(paired, "require_review", lambda: "fixture")
    monkeypatch.setattr(runner.lean_preflight, "preflight", lambda: "fixture")
    monkeypatch.setattr(runner, "validate_cli_pin", lambda *a: None)

    def respond(prompt, **kwargs):
        calls.append(prompt)
        return runner.LLMResponse("exact fixture", dict.fromkeys(runner.USAGE_KEYS, 1), 0.1)

    monkeypatch.setattr(runner, "live_response", respond)
    return calls, dict(out_dir=tmp_path, paired_panel=True, mode="live")


def test_no_verifier_no_send(received, monkeypatch):
    calls, params = received

    def broken():
        raise RuntimeError("toolchain missing")

    monkeypatch.setattr(runner.lean_preflight, "preflight", broken)
    with pytest.raises(RuntimeError, match="missing"):
        runner.run_experiment(**params)
    assert not calls


def test_verifier_failure_recovers_without_inference(received, monkeypatch, tmp_path):
    calls, params = received
    checked = []

    def check(*args):
        checked.append(args)
        if len(checked) == 1:
            raise FileNotFoundError("lake")
        if len(checked) == 2:
            msg = "toolchain is not installed"
            error = dict(message=msg, line=None, col=None, category="other")
            return runner.LeanVerifyResult(False, False, [error], 0, "error: "+msg)
        return runner.LeanVerifyResult(True, False, [], 0, "")

    monkeypatch.setattr(runner, "verify_proof", check)
    for fault in (FileNotFoundError, RuntimeError):
        with pytest.raises(fault):
            runner.run_experiment(**params)
        data = json.loads((tmp_path/"001-ha_hegel.json").read_text())
        assert len(calls) == 1 and not data["attempts"]
        assert data["received"]["response"]["text"] == "exact fixture"
        assert data["received"]["response"]["usage"]["input_tokens"] == 1
        assert not (tmp_path/"summary.json").exists()
    summary = runner.run_experiment(**params)
    assert len(calls) == 40 and len(checked) == 42
    assert checked[0] == checked[1] == checked[2]
    assert summary["paired"]["primary"]["both"] == 20
    assert summary["arms"]["ha_hegel"]["tokens"] == 40


def test_lean_timeout_flagged(received, monkeypatch):
    calls, params = received
    err = dict(line=4, col=8, category="timeout", message="maximum number of heartbeats")
    result = runner.LeanVerifyResult(False, True, [err], 0, "timeout")
    monkeypatch.setattr(runner, "verify_proof", lambda *a: result)
    primary = runner.run_experiment(**params)["paired"]["primary"]
    assert len(calls) == 160 and primary["n"] == 20
    assert primary["sign_p_two_sided"] is None
    assert [len(s) for s in primary["lean_timeout_steps"].values()] == [80, 80]


def test_dependency_error_stops_before_next_turn(received, monkeypatch, tmp_path):
    from ha_hegel_b2 import lean_verifier

    calls, params = received

    class Lake:
        def __init__(self, args, **kwargs):
            self.source = args[-1]
            self.returncode = 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def communicate(self, **kwargs):
            dep = "/stage/.lake/packages/mathlib/lakefile.lean"
            output = (f"{self.source}:4:8: error: unknown identifier 'fixture'\n"
                      f"{dep}:13:8: error: unknown identifier 'brokenDependency'\n")
            return output, None

    monkeypatch.setattr(lean_verifier.subprocess, "Popen", Lake)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="External Lean diagnostic"):
            runner.run_experiment(**params)
    assert len(calls) == 1 and not (tmp_path/"summary.json").exists()
    data = json.loads((tmp_path/"001-ha_hegel.json").read_text())
    assert data["received"]["response"]["text"] == "exact fixture"
    assert not data["attempts"]


@pytest.mark.parametrize("kind", ["mixed", "wall", "heartbeat"])
def test_verifier_timeout_recovery(received, monkeypatch, tmp_path, kind):
    from pathlib import Path
    from ha_hegel_b2 import lean_verifier as verifier

    calls, params = received
    checked = []

    class Verifier:
        def __init__(self, args, **kwargs):
            self.path = args[-1]
            checked.append(Path(self.path).read_bytes())
            self.pid = 123456
            self.returncode = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def communicate(self, timeout=None):
            if len(checked) > (2 if kind == "mixed" else 1):
                self.returncode = 0
                return "", None
            if kind == "heartbeat":
                self.returncode = 1
                return f"{self.path}:4:8: error: maximum number of heartbeats exceeded\n", None
            if timeout is not None:
                raise verifier.subprocess.TimeoutExpired("synthetic", timeout)
            self.returncode = -9
            if kind == "mixed":
                return ("note\n"*600 + "/deps/example.lean:13:8: error: brokenDependency\n"), None
            return "", None

    monkeypatch.setattr(verifier.os, "killpg", lambda *args: None)
    monkeypatch.setattr(verifier.subprocess, "Popen", Verifier)
    if kind == "mixed":
        for _ in range(2):
            with pytest.raises(RuntimeError, match="brokenDependency"):
                runner.run_experiment(**params)
            assert len(calls) == 1 and not (tmp_path/"summary.json").exists()
            data = json.loads((tmp_path/"001-ha_hegel.json").read_text())
            assert not data["attempts"] and data["received"]["turn"] == 1
            assert data["received"]["response"]["usage"]["input_tokens"] == 1
    summary = runner.run_experiment(**params)
    expected = 40 if kind == "mixed" else 41
    assert len(calls) == expected and not any("brokenDependency" in prompt for prompt in calls)
    assert summary["arms"]["ha_hegel"]["usage"]["input_tokens"] == expected - 20
    if kind == "mixed":
        assert len(checked) == 42 and checked[0] == checked[1] == checked[2]
    for group in ("primary", "eligible"):
        result = summary["paired"][group]
        assert result["lean_timeout_steps"]["ha_hegel"] == (
            [] if kind == "mixed" else [[summary["theorem_ids"][0], 1]])
        assert result["sign_p_two_sided"] == (1 if kind == "mixed" else None)
