import json

import pytest

from ha_hegel_b2 import lean_preflight as gate
from ha_hegel_b2.lean_verifier import LeanVerifyResult, verify_proof


def diagnostic(message, *, line=None, category="other", raw=None):
    error = dict(line=line, col=8 if line else None, category=category, message=message)
    return LeanVerifyResult(False, category == "timeout", [error], 0,
                            raw if raw is not None else "error: " + message)


@pytest.mark.parametrize("result", [
    diagnostic("toolchain is not installed"),
    diagnostic("Lean exited with status -11", raw=""),
    diagnostic("Lean exited with status 1", raw="lake: command not found"),
    diagnostic("unexpected token in lakefile", category="syntax"),
    diagnostic("timeout fetching dependencies", category="timeout"),
    diagnostic("unknown module prefix 'Mathlib'", line=1),
    diagnostic("object file 'Mathlib.olean' does not exist", line=1),
    diagnostic("invalid import 'Mathlib'", line=1),
    diagnostic("unsolved goals", line=4, raw="PANIC at Lean.Meta\n"),
    LeanVerifyResult(False, False, [], 0, ""),
])
def test_reject_infrastructure_failures(result):
    with pytest.raises(RuntimeError):
        gate.ensure_verification(result)


@pytest.mark.parametrize("result", [
    LeanVerifyResult(True, False, [], 0, "Killed\n"),
    LeanVerifyResult(False, False, [], 0, "<proof>:3:0: warning: declaration uses 'sorry'"),
    verify_proof("", "theorem b2 : True := by sorry", "admit"),
    diagnostic("unknown identifier 'x'", line=4, category="unknown_ident"),
    diagnostic("unknown tactic", line=4, category="syntax"),
    diagnostic("failed to synthesize instance", line=4, category="type_mismatch"),
    diagnostic("unexpected tactic diagnostic", line=4),
    diagnostic("maximum number of heartbeats", line=4, category="timeout"),
    diagnostic("Lean exceeded its 35s timeout", category="timeout",
               raw="Lean exceeded its 35s timeout\n"),
])
def test_keep_proof_outcomes(result):
    gate.ensure_verification(result)


def test_manifest_change_stops_before_lean(monkeypatch, tmp_path):
    (tmp_path / "lean-toolchain").write_text(gate._TOOLCHAIN)
    (tmp_path / "lake-manifest.json").write_text("{}")
    monkeypatch.setattr(gate, "LEAN_ENV", tmp_path)
    monkeypatch.setattr(gate, "_read", lambda *a: pytest.fail("unexpected subprocess"))
    with pytest.raises(RuntimeError, match="manifest"):
        gate.preflight()


@pytest.mark.parametrize("bad", [
    LeanVerifyResult(True, False, [], 0, ""),
    diagnostic("unknown identifier 'other'", line=4, category="unknown_ident"),
    diagnostic("unknown identifier 'b2_preflight_missing'", line=1, category="unknown_ident"),
    diagnostic("maximum number of heartbeats", line=4, category="timeout"),
])
def test_bad_canary_requires_specific_failure(monkeypatch, bad):
    monkeypatch.setattr(gate, "_check_environment", lambda: {})
    good = LeanVerifyResult(True, False, [], 0, "")
    results = iter([good, bad])
    monkeypatch.setattr(gate, "verify_proof", lambda *args: next(results))
    with pytest.raises(RuntimeError, match="diagnostic canary"):
        gate.preflight()


def test_success_canary_cannot_time_out(monkeypatch):
    monkeypatch.setattr(gate, "_check_environment", lambda: {})
    timeout = diagnostic("maximum number of heartbeats", line=4, category="timeout")
    monkeypatch.setattr(gate, "verify_proof", lambda *args: timeout)
    with pytest.raises(RuntimeError, match="norm_num"):
        gate.preflight()


@pytest.mark.skipif(not gate.LEAN_ENV.exists(), reason="requires local staged Lean dependencies")
def test_local_lean_preflight():
    evidence = gate.preflight()
    assert json.loads(json.dumps(evidence)) == evidence
    assert evidence["lean_version"].startswith("Lean (version 4.15.0,")
    assert evidence["mathlib_rev"] == "9837ca9d65d9de6fad1ef4381750ca688774e608"
    assert evidence["canaries"]["norm_num"] is True
    assert evidence["canaries"]["missing"]["category"] == "unknown_ident"


@pytest.mark.parametrize("installed", [True, False])
def test_missing_or_changed_dependency_never_starts_lake(monkeypatch, tmp_path, installed):
    (tmp_path / "lean-toolchain").write_text(gate._TOOLCHAIN)
    (tmp_path / ".lake/packages/mathlib/.git").mkdir(parents=True)
    raw = json.dumps(dict(packages=[dict(name="mathlib", rev=gate._MATHLIB)])).encode()
    (tmp_path / "lake-manifest.json").write_bytes(raw)
    (tmp_path / "lakefile.toml").write_bytes(b"")
    monkeypatch.setattr(gate, "LEAN_ENV", tmp_path)
    monkeypatch.setattr(gate, "_MANIFEST", gate.sha256(raw).hexdigest())
    monkeypatch.setattr(gate, "_LAKEFILE", gate.sha256(b"").hexdigest())

    def offline(*command, cwd=None):
        if command == ("elan", "dump-state", "--no-net"):
            return json.dumps(dict(toolchains=dict(
                installed=[dict(resolved_name=gate._TOOLCHAIN)] if installed else [],
                resolved_active=dict(live=dict(Ok=gate._TOOLCHAIN)),
            )))
        if installed and command == ("git", "rev-parse", "HEAD"):
            return "0" * 40
        pytest.fail(f"Unexpected command {command}")

    monkeypatch.setattr(gate, "_read", offline)
    with pytest.raises(RuntimeError, match="dependency" if installed else "toolchain"):
        gate.preflight()
