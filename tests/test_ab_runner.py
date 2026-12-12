"""Synthetic inference and verifier only. No CLI or live output directory."""
import json

import pytest

from ha_hegel_b2 import ab_runner as run, ab_panel as panel, checkpoint as cp, paired
from ha_hegel_b2.cli_client import LLMResponse
from ha_hegel_b2.lean_verifier import LeanVerifyResult

USAGE = dict(input_tokens=10, cached_input_tokens=3, output_tokens=6, reasoning_output_tokens=4)


def response(text, *, effort):
    assert effort == "ultra"
    return LLMResponse("original", USAGE, 0.)


def yes(*_):
    return LeanVerifyResult(True, False, [], 0, "")


def no(*_):
    return LeanVerifyResult(False, False, [dict(line=4, col=2, category="syntax", message="bad")],
                            0, "original error")


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected external call")


@pytest.fixture(autouse=True)
def block(monkeypatch):
    for holder, key in ((run.cli_client, "live_response"), (run.cli_client, "validate_cli_pin"),
                        (run.lean_preflight, "preflight"), (run.lean_verifier, "verify_proof")):
        monkeypatch.setattr(holder, key, forbidden)


@pytest.fixture
def bench(tmp_path):
    rows = [dict(id=str(i), domain_tags=[], header="", formal_statement="T := sorry",
                 nl_statement=str(i)) for i in range(10)]
    orders = panel.orders([r["id"] for r in rows])
    ts = []
    for row in rows:
        t = dict(id=row["id"], sha256=cp.digest(row), lines=["Verified tactic sequence: intro"],
                 order=orders[row["id"]])
        t["first"] = {k: panel.fingerprint(panel.prompt(row, t, k, [])) for k in panel.ARMS}
        ts.append(t)
    config = cp.protocol("live", panel.ARMS, 4, "ultra", rows,
                         paired=dict(targets=ts, turns=4, calls=160, effort="ultra",
                                     model="gpt-6.3-astra", account="zl701465"))
    config["source"] = "synthetic"
    return tmp_path, config, rows, []


def test_full_count_replay_and_protocol(bench):
    d, config, rows, _ = bench
    calls = []
    def request(text, **kw):
        calls.append(text)
        return response(text, **kw)
    result = run._execute(*bench, request, no)
    assert result["source"] == "synthetic" and len(calls) == result["calls"] == 160
    assert len(result["rows"]) == 40
    assert sum(x["input_tokens"] for x in result["rows"]) == 1600
    assert not any(x["proved"] for x in result["rows"])
    assert run._execute(*bench, forbidden, forbidden) == result
    with pytest.raises(ValueError, match="Different runner"):
        with cp.locked_run(d, dict(config, arms=["legacy"]), rows):
            pytest.fail()
    with cp.locked_run(d, config, rows):
        with pytest.raises(BlockingIOError):
            run._execute(*bench, forbidden, forbidden)


def test_pending_never_resent(bench):
    def crash(*_, **kw):
        raise TimeoutError
    with pytest.raises(TimeoutError):
        run._execute(*bench, crash, forbidden)
    with pytest.raises(ValueError, match="Interrupted call"):
        run._execute(*bench, forbidden, forbidden)


def test_recover_received(bench, monkeypatch):
    n = 0
    def request(text, **kw):
        nonlocal n
        n += 1
        return response(text, **kw)
    save = cp.save
    def stop(path, record):
        save(path, record)
        if "received" in record:
            raise RuntimeError("after response")
    with monkeypatch.context() as context:
        context.setattr(cp, "save", stop)
        with pytest.raises(RuntimeError, match="after response"):
            run._execute(*bench, request, forbidden)
    assert n == 1
    result = run._execute(*bench, request, yes)
    assert n == 40 and result["recovered"] == [1] and not result["uninterrupted_timing"]
    assert run._execute(*bench, forbidden, forbidden) == result


@pytest.fixture
def edit(monkeypatch):
    def direct(*_):
        return "rule", "direct", "receiver"
    monkeypatch.setattr(run.local_retry, "propose", direct)


def test_repair_checkpoint(bench, edit, monkeypatch):
    tried = []
    save = cp.save
    def stop(path, record):
        save(path, record)
        if record.get("received", {}).get("original", {}).get("candidate"):
            raise RuntimeError("before repair")
    def verify(h, s, body):
        tried.append(body)
        assert body == "original"
        return no()
    with monkeypatch.context() as context:
        context.setattr(cp, "save", stop)
        with pytest.raises(RuntimeError, match="before repair"):
            run._execute(*bench, response, verify)
    assert tried[-1] == "original"
    def second(h,s,body):
        tried.append(body)
        return yes() if body == "direct" else no()
    k = len(tried)
    result = run._execute(*bench, response, second)
    assert tried[k] == "direct"
    assert len(result["recovered"]) == 1 and result["calls"] == 100
    assert sum(x["rescued"] for x in result["rows"]) == 20
    assert result["analysis"]["B"]["overall"]["calls_saved"] == 60
    assert run._execute(*bench, forbidden, forbidden) == result


def test_failed_repair_never_displaces_feedback(bench, edit):
    def request(text, **kw):
        assert "edited error" not in text
        if "Previous attempt" in text:
            assert "original error" in text
        return response(text, **kw)
    def verify(h,s,body):
        result = no()
        if body == "direct":
            result.raw_output = "edited error"
        return result
    result = run._execute(*bench, request, verify)
    assert result["calls"] == 160 and sum(x["proposed"] for x in result["rows"]) == 80
    assert not any(x["rescued"] for x in result["rows"])


@pytest.mark.parametrize("case", ["timeout","clipped","syntax"])
def test_abstain(bench, case, edit):
    row = bench[2][0]
    def verify(*_):
        v = no()
        if case == "timeout":
            v.timed_out = True
        if case == "clipped":
            v.raw_output += "… [clipped]"
        return v
    text = "" if case == "syntax" else "fail"
    original = run._original(row, "M1R1", text, [], verify)
    assert not original["candidate"]
    run._check_original(row, "M1R1", text, original, [])


@pytest.mark.parametrize("defect", ["prompt_bytes","response","verification","usage","ordinal","ledger"])
def test_replay_rejects_drift(bench, defect):
    run._execute(*bench, response, yes)
    path = next(bench[0].glob("001-*.json"))
    record = json.loads(path.read_text())
    del record["receipt_sha256"]
    a = record["attempts"][0]
    if defect == "ledger":
        cp.write_json(bench[0]/"charged.json", {"count":39})
    else:
        a[defect] = dict(prompt_bytes=0, response="changed", verification={"proved":False},
                         usage=dict(USAGE, cached_input_tokens=11), ordinal=600)[defect]
        cp.save(path, record)
    with pytest.raises(ValueError):
        run._execute(*bench, forbidden, forbidden)


def test_reject_tail_deletion(bench):
    run._execute(*bench, response, yes)
    last = bench[1]["paired"]["targets"][-1]["order"][-1]
    (bench[0]/"summary.json").unlink()
    (bench[0]/f"010-{last}.json").unlink()
    with pytest.raises(ValueError, match="charge ledger"):
        run._execute(*bench, forbidden, forbidden)


@pytest.mark.parametrize("bad", ["arms","targets","turns","order","first"])
def test_design_tamper(bench, bad):
    c = bench[1]
    t = c["paired"]["targets"]
    if bad == "arms":
        c["arms"].pop()
    elif bad == "targets":
        t.pop()
    elif bad == "turns":
        c["turns"] = 5
    elif bad == "order":
        t[-1]["order"][0] = t[-1]["order"][1]
    else:
        t[-1]["first"]["M1R1"] = "bad"
    with pytest.raises(ValueError):
        run._execute(*bench, forbidden, forbidden)


def test_review_before_any_client(tmp_path, monkeypatch, bench):
    monkeypatch.setattr(paired, "LIVE_DIR", tmp_path)
    monkeypatch.setattr(panel, "load", lambda: (bench[2], bench[1]["paired"]))
    monkeypatch.setattr(run, "catalogue", lambda: [])
    def denied():
        raise ValueError("audit")
    monkeypatch.setattr(paired, "require_review", denied)
    with pytest.raises(ValueError, match="audit"):
        run.run()
    assert not list(tmp_path.iterdir())


def test_restart_between_committed_turns(bench, monkeypatch):
    original = cp.save
    def stop(path, record):
        original(path, record)
        if record["attempts"] and "received" not in record:
            raise RuntimeError("after write")
    with monkeypatch.context() as context:
        context.setattr(cp, "save", stop)
        with pytest.raises(RuntimeError, match="after write"):
            run._execute(*bench, response, yes)
    result = run._execute(*bench, response, yes)
    assert result["calls"] == 40 and not result["recovered"]
    assert not result["uninterrupted_timing"]
    assert result == run._execute(*bench, forbidden, forbidden)


def test_paired_proof_provenance(bench, edit):
    def verify(h,s,body):
        return yes() if body == "direct" else no()
    run._execute(*bench, response, verify)
    path = bench[0]/"001-M0R1.json"
    record = json.loads(path.read_text())
    del record["receipt_sha256"]
    a, = record["attempts"]
    assert a["model_proof_body"] == "original" and not a["model_verification"]["proved"]
    assert a["proof_body"] == a["candidate"]["body"] == "direct"
    assert a["proof_source"] == "repair" and a["verification"]["proved"]
    a["proof_body"] = "original"
    cp.save(path, record)
    with pytest.raises(ValueError, match="proof outcome"):
        run._execute(*bench, forbidden, forbidden)


def test_campaign_entry_binds_account_model_and_effort(bench, monkeypatch):
    directory, config, rows, names = bench
    requests = []
    monkeypatch.setattr(paired, "LIVE_DIR", directory)
    monkeypatch.setattr(paired, "require_review", lambda: "fixture")
    monkeypatch.setattr(panel, "load", lambda: (rows, config["paired"]))
    monkeypatch.setattr(run, "catalogue", lambda: names)
    monkeypatch.setattr(run.lean_preflight, "preflight", lambda: {"local": True})
    monkeypatch.setattr(run.lean_verifier, "verify_proof", yes)

    def pin(effort, *, model):
        assert (effort, model) == ("ultra", "gpt-6.3-astra")
        return dict(model=model, effort=effort, account="zl701465")

    def request(prompt, *, model, effort):
        requests.append((model, effort))
        return response(prompt, effort=effort)

    monkeypatch.setattr(run.cli_client, "validate_cli_pin", pin)
    monkeypatch.setattr(run.cli_client, "live_response", request)
    result = run.run()
    assert result["calls"] == 40
    assert requests == [("gpt-6.3-astra", "ultra")] * 40
    assert result == run.run()
    assert len(requests) == 40


@pytest.mark.parametrize("field,other", [
    ("model", "gpt-6.2-sol"), ("effort", "medium"), ("account", "unregistered")])
def test_runtime_mismatch_cannot_consume_a_call(bench, field, other):
    directory, cfg, *_ = bench
    cfg.update(source="live", runtime=dict(model="gpt-6.3-astra", effort="ultra", account="zl701465"))
    cfg["runtime"][field] = other
    with pytest.raises(ValueError, match="binding"):
        run._execute(*bench, forbidden, forbidden)
    assert not (directory/"charged.json").exists()


@pytest.mark.parametrize("phase", ["original", "repair"])
def test_no_repeat_after_timeout_before_checkpoint(bench, edit, phase, monkeypatch):
    save = cp.save
    timed_out = []
    def verify(h, s, body):
        v = no()
        if body == ("original" if phase == "original" else "direct"):
            timed_out.append(body)
            v.timed_out = True
        return v
    def fail_next_save(path, record):
        if timed_out:
            raise OSError("interrupted save")
        save(path, record)
    with monkeypatch.context() as context:
        context.setattr(cp, "save", fail_next_save)
        with pytest.raises(OSError, match="interrupted save"):
            run._execute(*bench, response, verify)
    assert len(timed_out) == 1
    with pytest.raises(ValueError, match="reconcile"):
        run._execute(*bench, forbidden, forbidden)


def test_no_repeat_after_infra_failure(bench):
    def broken(*_):
        return LeanVerifyResult(False, False, [], 0, "bwrap: failure")
    with pytest.raises(RuntimeError, match="process failure"):
        run._execute(*bench, response, broken)
    with pytest.raises(ValueError, match="reconcile"):
        run._execute(*bench, forbidden, forbidden)
