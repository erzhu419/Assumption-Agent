"""Synthetic continuation after charges 1 and 29. Work only on temporary copies."""
import fcntl
import json
import os
import shutil
import socket
import subprocess

import pytest

from ha_hegel_b2 import ab_continue, ab_panel as panel, ab_remaining, checkpoint as cp
from ha_hegel_b2 import cli_client, lean_preflight, lean_verifier, paired
from ha_hegel_b2.ab_two_gaps import two_gap_contrasts

OLD = ab_continue.SUBDIR
FIRST = "003-M0R0.json"


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected external action")


def read(path):
    return json.loads(path.read_text())


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def paths(tmp_path, monkeypatch):
    live = shutil.copytree(paired.LIVE_DIR, tmp_path/"live")
    prior = read(live/OLD/"protocol.json")
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(paired, "LIVE_DIR", live)
    monkeypatch.setattr(paired, "require_review", lambda: "a"*40)
    monkeypatch.setattr(lean_preflight, "preflight", lambda: prior["lean"])
    monkeypatch.setattr(cli_client, "validate_cli_pin", lambda effort, model: prior["runtime"])
    monkeypatch.setattr(cli_client, "live_response", forbidden)
    monkeypatch.setattr(lean_verifier, "verify_proof", forbidden)
    return live, tmp_path/ab_remaining.SUBDIR


def responses(sent):
    def request(text, *, effort, model, timeout):
        assert (model, effort, timeout) == ("gpt-6.3-astra", "ultra", 3600)
        sent.append(panel.fingerprint(text))
        assert len(sent) <= 116
        return cli_client.LLMResponse("test", dict.fromkeys(cli_client.USAGE_KEYS, 2), 0.)
    return request


def test_exact_suffix_and_closed_replay(paths, monkeypatch):
    live, out = paths
    before, sent = snapshot(live), []
    def reject(*args):
        error = dict(line=1, col=1, message="test", category="syntax")
        return lean_verifier.LeanVerifyResult(False, False, [error], 0, "test")
    with monkeypatch.context() as m:
        m.setattr(cli_client, "live_response", responses(sent))
        m.setattr(lean_verifier, "verify_proof", reject)
        report = ab_remaining.run()
    targets = panel.load()[1]["targets"]
    jobs = [(f"{i:03d}-{a}.json", t["first"][a])
            for i, t in enumerate(targets, 1) for a in t["order"]][11:]
    assert sent[0] == "11c9ba0cb4b3031dc298c3aa40569fd254514482fa83a08d2ddb72b7e7d29abf"
    assert sent[::4] == [digest for _, digest in jobs]
    assert {p.name for p in out.glob("[0-9]*-*.json")} == {name for name, _ in jobs}
    ordinals = [a["ordinal"] for name, _ in jobs for a in read(out/name)["attempts"]]
    assert ordinals == list(range(30, 146))
    assert report["calls"] == read(out/"charged.json")["count"] == 145
    assert report["new_calls"] == len(sent) == 116
    assert report["completed_calls"] == sum(r["calls"] for r in report["rows"]) == 141
    assert report["unresolved"] == [1, 29] and report["fragment"]["ordinals"] == [27, 28]
    assert not report["uninterrupted_timing"]
    assert len(report["rows"]) == 38
    assert report["analysis"] == two_gap_contrasts(report["rows"], [t["id"] for t in targets])
    assert ab_remaining.run() == report
    assert snapshot(live) == before
    (out/"summary.json").unlink()
    (out/jobs[-1][0]).unlink()
    with pytest.raises(ValueError):
        ab_remaining.run()


@pytest.mark.parametrize("parent", [".", OLD])
def test_parent_lock(paths, parent):
    fd = os.open(paths[0]/parent, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            ab_remaining.run()
    finally:
        os.close(fd)


@pytest.mark.parametrize("name", ["protocol.json", "001-M0R1.json", "extra",
                                  OLD+"/003-M0R1.json", OLD+"/001-M0R0.json",
                                  OLD+"/charged.json", OLD+"/reopened.json", OLD+"/extra"])
def test_both_parents_byte_locked(paths, name):
    path = paths[0]/name
    with path.open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError):
        ab_remaining.run()


@pytest.mark.parametrize("field", ["version", "account", "model", "effort", "lean_version"])
def test_reject_runtime_drift(paths, monkeypatch, field):
    old = read(paths[0]/OLD/"protocol.json")
    if field == "lean_version":
        monkeypatch.setattr(lean_preflight, "preflight", lambda: dict(old["lean"], lean_version="bad"))
    else:
        old["runtime"][field] = "changed"
        monkeypatch.setattr(cli_client, "validate_cli_pin", lambda effort, model: old["runtime"])
    with pytest.raises(ValueError, match="Runtime"):
        ab_remaining.run()
    assert not (paths[1]/"charged.json").exists()


def test_pending_never_reissued(paths, monkeypatch):
    out = paths[1]
    def timeout(*args, **kwargs):
        assert read(out/"charged.json")["count"] == 30
        assert read(out/FIRST)["pending_turn"] == 1
        raise TimeoutError
    with monkeypatch.context() as m:
        m.setattr(cli_client, "live_response", timeout)
        with pytest.raises(TimeoutError):
            ab_remaining.run()
    with pytest.raises(ValueError):
        ab_remaining.run()


def test_restart_from_received_and_reject_corruption(paths, monkeypatch):
    out, sent, save = paths[1], [], cp.save
    def stop(path, record):
        save(path, record)
        if "received" in record:
            raise RuntimeError("after response")
    with monkeypatch.context() as m:
        m.setattr(cli_client, "live_response", responses(sent))
        with m.context() as crash:
            crash.setattr(cp, "save", stop)
            with pytest.raises(RuntimeError, match="after response"):
                ab_remaining.run()
        assert len(sent) == 1
        m.setattr(lean_verifier, "verify_proof", lambda *_: lean_verifier.LeanVerifyResult(
            True, False, [], 0, ""))
        report = ab_remaining.run()
    assert report["calls"] == 58 and report["new_calls"] == len(sent) == 29
    assert report["completed_calls"] == 54
    record = read(out/FIRST)
    assert record["attempts"][0]["recovered"]
    del record["receipt_sha256"]
    record["attempts"][0]["ordinal"] = 29
    cp.save(out/FIRST, record)
    with pytest.raises(ValueError):
        ab_remaining.run()


def test_fail_before_runtime_without_review(paths, monkeypatch):
    def denied():
        raise ValueError("Review missing")
    monkeypatch.setattr(paired, "require_review", denied)
    monkeypatch.setattr(lean_preflight, "preflight", forbidden)
    with pytest.raises(ValueError, match="Review missing"):
        ab_remaining.run()
    assert not paths[1].exists()


@pytest.mark.parametrize("location", ["dir", "receipt", "ledger", "previous"])
def test_refuse_aliases(paths, location):
    live, dest = paths
    if location == "dir":
        dest.symlink_to(live)
    elif location == "previous":
        path = live/OLD/FIRST.replace("M0R0", "M0R1")
        shadow = path.rename(dest)
        path.symlink_to(shadow)
    else:
        dest.mkdir()
        (dest/(FIRST if location == "receipt" else "charged.json")).symlink_to(live/"charged.json")
    with pytest.raises(ValueError):
        ab_remaining.run()


def test_lost_verdict_stays_pending(paths, monkeypatch):
    def lost(*args):
        raise RuntimeError("lost verification")
    with monkeypatch.context() as m:
        m.setattr(cli_client, "live_response", responses([]))
        m.setattr(lean_verifier, "verify_proof", lost)
        with pytest.raises(RuntimeError, match="lost verification"):
            ab_remaining.run()
    assert read(paths[1]/FIRST)["verification_in_progress"]["ordinal"] == 30
    with pytest.raises(ValueError, match="Interrupted Lean"):
        ab_remaining.run()
