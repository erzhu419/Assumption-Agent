import json

import pytest
from ha_hegel_b2 import checkpoint as cp, runner as r
from ha_hegel_b2.exposure_audit import visible, HEADER
from ha_hegel_b2.restart_audit import run


@pytest.fixture
def fixture(monkeypatch, tmp_path):
    cohort = [dict(id=str(i), domain_tags=["analysis"], nl_statement=str(i),
                   header="import Mathlib", formal_statement=f"theorem t{i} : True := sorry")
              for i in range(2)]
    calls = []
    monkeypatch.setattr(r, "select_pilot_cohort", lambda n: cohort[:n])
    monkeypatch.setattr(r, "validate_cli_pin", lambda *args: None)

    def respond(prompt, **opts):
        calls.append(prompt)
        return r.LLMResponse("exact id", dict.fromkeys(r.USAGE_KEYS, 0), 0)

    def verify(*args):
        return r.LeanVerifyResult(False, False, [dict(category="unknown_ident",
            message="unknown identifier 'Bad.lemma'")], 0, "unknown")

    monkeypatch.setattr(r, "live_response", respond)
    monkeypatch.setattr(r, "verify_proof", verify)
    return cohort, calls, dict(out_dir=tmp_path, arms=("ha_hegel",), n_theorems=2,
                               mode="live", turns=2)


def test_partial_and_full_restart(fixture, monkeypatch, tmp_path):
    _, calls, params = fixture
    save = cp.save

    def stop(path, record):
        save(path, record)
        if record["attempts"] and "pending_turn" not in record:
            raise InterruptedError

    with monkeypatch.context() as local:
        local.setattr(cp, "save", stop)
        with pytest.raises(InterruptedError):
            r.run_experiment(**params)
    assert len(calls) == 1
    result = r.run_experiment(**params)
    assert len(calls) == 4
    assert r.run_experiment(**params) == result
    assert len(calls) == 4
    golden = list(calls)
    assert "Bad.lemma" in golden[2]
    assert r.run_experiment(**{**params, "out_dir": tmp_path/"clean"}) == result
    assert calls[4:] == golden
    for i in (1, 2):
        name = f"{i:03d}-ha_hegel.json"
        assert (tmp_path/name).read_bytes() == (tmp_path/"clean"/name).read_bytes()


def test_pending_call_never_repeated(fixture, monkeypatch):
    _, calls, params = fixture

    def die(*args, **kw):
        calls.append("sent")
        raise InterruptedError
    monkeypatch.setattr(r, "live_response", die)
    with pytest.raises(InterruptedError):
        r.run_experiment(**params)
    with pytest.raises(ValueError, match="Interrupted call"):
        r.run_experiment(**params)
    assert calls == ["sent"]


def test_no_silent_protocol_or_receipt_drift(fixture, tmp_path):
    rows, calls, params = fixture
    r.run_experiment(**params)
    for override in (dict(turns=3), dict(mode="mock"), dict(effort="low"),
                     dict(arms=("flat",)), dict(n_theorems=1)):
        with pytest.raises(ValueError, match="Different runner"):
            r.run_experiment(**{**params, **override})
    rows[1]["header"] += " "
    with pytest.raises(ValueError, match="Different runner"):
        r.run_experiment(**params)
    rows[1]["header"] = "import Mathlib"
    path = tmp_path/"001-ha_hegel.json"
    data = json.loads(path.read_text())
    data.pop("receipt_sha256")
    data["attempts"][0]["turn"] = 3
    cp.write_json(path, data)
    with pytest.raises(ValueError, match="digest"):
        r.run_experiment(**params)
    cp.save(path, data)
    with pytest.raises(ValueError, match="chronology"):
        r.run_experiment(**params)
    data["attempts"][0]["turn"] = 1
    data["attempts"][0]["prompt_sha256"] = "wrong"
    cp.save(path, data)
    with pytest.raises(ValueError, match="Prompt mismatch"):
        r.run_experiment(**params)
    assert len(calls) == 4


def test_legacy_rejected_and_lock_exclusive(fixture, tmp_path):
    rows, calls, params = fixture
    directory = tmp_path/"new"
    config = cp.protocol("mock", ("flat",), 1, "low", rows)
    with cp.locked_run(directory, config, rows):
        with pytest.raises(BlockingIOError):
            with cp.locked_run(directory, config, rows):
                pytest.fail("duplicate writer")
    old = tmp_path/"001-ha_hegel.json"
    old.write_text("{}")
    with pytest.raises(ValueError, match="Legacy"):
        r.run_experiment(**params)
    assert old.read_text() == "{}" and not calls


@pytest.mark.parametrize("fault", [TimeoutError, RuntimeError, ValueError, OSError])
def test_client_fault_is_not_a_failed_proof(fixture, monkeypatch, tmp_path, fault):
    _, calls, params = fixture

    def fail(*args, **kwargs):
        calls.append("sent")
        raise fault("a client error")

    monkeypatch.setattr(r, "live_response", fail)
    monkeypatch.setattr(r, "diagnose_lean_cliffs", lambda *a: pytest.fail("polluted feedback"))
    with pytest.raises(fault):
        r.run_experiment(**params)
    state = json.loads((tmp_path/"001-ha_hegel.json").read_text())
    assert state["attempts"] == [] and state["pending_turn"] == 1
    assert state["client_failure"] == fault.__name__
    assert not (tmp_path/"summary.json").exists()
    with pytest.raises(ValueError, match="Interrupted call"):
        r.run_experiment(**params)
    assert calls == ["sent"]


def test_horizon_and_single_arm(fixture):
    _, calls, params = fixture
    with pytest.raises(ValueError, match="one to four"):
        r.run_experiment(**{**params, "turns": 5})
    assert not calls
    summary = r.run_experiment(**params)["arms"]["ha_hegel"]
    assert summary["arm_only_wins"] is None


def test_visible_hint_boundary():
    assert visible(HEADER+"first\nsec...", ["first", "second"]) == (["first"], "second")
    assert visible(HEADER+"first...", ["first", "second"]) == (["first"], None)


def test_every_archived_boundary():
    report = run()
    assert sum(v["positions"] for v in report["repaired"].values()) == 144
    assert report["legacy"]["first"]["recipients_complete"]["guard"] == [9, 13, 14, 17, 20]
    assert report["legacy"]["all_turns"]["stored"]["named_api"] == 0
