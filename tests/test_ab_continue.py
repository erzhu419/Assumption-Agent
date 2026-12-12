"""Replay the exact R46 file boundary in a temporary copy. No live client or proof."""
import json
import shutil

import pytest

from ha_hegel_b2 import ab_continue as cont, ab_panel as panel, ab_runner, checkpoint as cp
from ha_hegel_b2 import cli_client, lean_preflight, lean_verifier, paired


def forbidden(*a, **kw):
    pytest.fail("Unexpected external action")


def read(path):
    return json.loads(path.read_text())


@pytest.fixture
def root(tmp_path, monkeypatch):
    original = paired.LIVE_DIR
    for name in cont.ORIGINAL:
        shutil.copyfile(original/name, tmp_path/name)
    monkeypatch.setattr(paired, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(paired, "require_review", lambda: "synthetic")
    monkeypatch.setattr(lean_preflight, "preflight", lambda: {})
    monkeypatch.setattr(cli_client, "validate_cli_pin",
                        lambda effort, model: dict(model=model, effort=effort, account="zl701465"))
    monkeypatch.setattr(cli_client, "live_response", forbidden)
    monkeypatch.setattr(lean_verifier, "verify_proof", forbidden)
    return tmp_path


def response(text, *, effort, model, timeout):
    assert (model, effort, timeout) == ("gpt-6.3-astra", "ultra", 3600)
    return cli_client.LLMResponse("test", dict.fromkeys(cli_client.USAGE_KEYS, 2), 0.)


def no(*a):
    return lean_verifier.LeanVerifyResult(False, False, [dict(
        line=1, col=1, message="test", category="syntax")], 0, "test")


def test_exact_suffix_and_closed_replay(root, monkeypatch):
    sent = []
    def request(text, **kw):
        sent.append(panel.fingerprint(text))
        return response(text, **kw)
    with monkeypatch.context() as m:
        m.setattr(cli_client, "live_response", request)
        m.setattr(lean_verifier, "verify_proof", no)
        report = cont.run()
    assert report["calls"] == 157 and report["completed_calls"] == len(sent) == 156
    assert not report["uninterrupted_timing"]
    targets = panel.load()[1]["targets"]
    jobs = [(idx, t, arm) for idx, t in enumerate(targets, 1) for arm in t["order"]][1:]
    assert [t["first"][arm] for _, t, arm in jobs] == sent[::4]
    d = root/cont.SUBDIR
    assert not (d/"001-M0R1.json").exists()
    assert read(d/"charged.json")["count"] == 157
    seq = [a["ordinal"] for i, _, arm in jobs
           for a in read(d/f"{i:03d}-{arm}.json")["attempts"]]
    assert seq == list(range(2, 158))
    assert report["analysis"]["missing"]["id"] == targets[0]["id"]
    assert report["analysis"]["B"]["overall"] is None
    assert report == cont.run()
    with pytest.raises(ValueError, match="Different runner"):
        ab_runner.run()
    assert read(root/"charged.json")["count"] == 1
    (d/"summary.json").unlink()
    idx, _, arm = jobs[-1]
    (d/f"{idx:03d}-{arm}.json").unlink()
    with pytest.raises(ValueError, match="charge ledger"):
        cont.run()


@pytest.mark.parametrize("bad", list(cont.ORIGINAL)+["extra", "symlink"])
def test_parent_must_be_unchanged(root, bad):
    if bad == "symlink":
        (root/cont.SUBDIR).symlink_to(root)
    else:
        (root/bad).write_text("drift")
    with pytest.raises(ValueError):
        cont.run()


def test_concurrent_writer_and_prior_review_hold(root, monkeypatch):
    with cont._parent_lock(root):
        with pytest.raises(BlockingIOError):
            cont.run()
    def deny():
        raise ValueError("missing review")
    monkeypatch.setattr(paired, "require_review", deny)
    monkeypatch.setattr(lean_preflight, "preflight", forbidden)
    with pytest.raises(ValueError, match="missing review"):
        cont.run()
    assert not (root/cont.SUBDIR).exists()


def test_new_client_interruption_cannot_repeat(root, monkeypatch):
    def timeout(*a, **kw):
        raise TimeoutError
    with monkeypatch.context() as m:
        m.setattr(cli_client, "live_response", timeout)
        with pytest.raises(TimeoutError):
            cont.run()
    d = root/cont.SUBDIR
    assert read(d/"charged.json")["count"] == 2
    assert read(root/"charged.json")["count"] == 1
    with pytest.raises(ValueError, match="Interrupted call"):
        cont.run()


@pytest.mark.parametrize("bad", ["fallback", "order", "budget", "timeout", "skip"])
def test_plan_change_cannot_send(root, monkeypatch, bad):
    save = ab_runner._execute
    def alter(d, cfg, *tail):
        first = cfg["paired"]["targets"][0]
        if bad == "order":
            first["order"].reverse()
        elif bad == "skip":
            first["order"].insert(0, "M0R1")
        elif bad == "fallback":
            cfg["runtime"]["account"] = "other"
        else:
            cfg["amendment"]["client_timeout" if bad == "timeout" else "new_call_limit"] += 1
        return save(d, cfg, *tail)
    monkeypatch.setattr(ab_runner, "_execute", alter)
    with pytest.raises(ValueError):
        cont.run()
    assert not (root/cont.SUBDIR/"charged.json").exists()
