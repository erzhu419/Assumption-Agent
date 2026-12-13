"""Offline continuation 3 tests. All writers and the simulated router use tmp_path."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ha_hegel_b2 import checkpoint as cp, lean_verifier as lean
from ha_hegel_b2.bprr import client, continue_a as cont1, continue_a2 as cont2, continue_a3 as c
from ha_hegel_b2.bprr import metrics, panels, repair, runner

# Reuse the synthetic parent and first continuation, the offline process guard,
# and the fake subprocess that checks every CLI argument and environment variable.
from test_bprr_continue_a2 import (
    ACCOUNTS, APPROVED, OPERATOR_ACCOUNT, OPERATOR_ROUTED, ROUTED, _fingerprint,
    _fixture_receipt, _interrupt_after_response, _reply, _snapshot, _verdict,
    campaign, forbidden, offline, routed,
)


@pytest.fixture(autouse=True)
def historical_manifest(monkeypatch):
    # runner._protocol globs all current Python files. This one did not exist
    # when the synthetic parent and its two successors were frozen.
    protocol = runner._protocol

    def original(*args, **kwargs):
        config = protocol(*args, **kwargs)
        del config["code"]["bprr/continue_a3.py"], config["protocol_sha256"]
        return dict(config, protocol_sha256=cp.digest(config))

    monkeypatch.setattr(runner, "_protocol", original)


@pytest.fixture
def continuation(campaign, monkeypatch):
    """Stop the second continuation at ordinal 147 using its actual journal writer."""
    # Six two-turn proofs, one one-turn proof, then three failed proof attempts.
    bodies = ["skip", "trivial"] * 6 + ["trivial"] + ["skip"] * 3

    def frozen_call(prompt, **kwargs):
        key = runner._read(campaign.out / "pending.json")
        if key["ordinal"] == 147:
            assert (key["theorem_id"], key["arm"], key["turn"]) == ("exercise_4_8b", "10", 4)
            raise RuntimeError("unanswered dispatch 147")
        offset = key["ordinal"] - 131
        return _reply(bodies[offset]), (client.ACCOUNT, OPERATOR_ACCOUNT)[offset % 2]

    with monkeypatch.context() as patch:
        clock = iter([0., 0.75])
        patch.setattr(runner, "monotonic", lambda: next(clock, 1.))
        patch.setattr(cont2, "_classified_live_response", frozen_call)
        patch.setattr(cp, "save", _fixture_receipt)
        with pytest.raises(RuntimeError, match="unanswered dispatch 147"):
            campaign.run()

    for name in ("PARENT_DIR", "CONT1_DIR", "CONT2_DIR", "CONT2_REGISTRY_PATH"):
        monkeypatch.setattr(c, name, getattr(cont2, name))
    monkeypatch.setattr(c, "CONT3_DIR", runner._LIVE_ROOT / "stage_a_proofnet32_cont3")
    monkeypatch.setattr(c, "CONT3_REGISTRY_PATH", runner._LIVE_ACCOUNT_DIR / "live_cont3_registry.json")
    monkeypatch.setattr(c, "CONT2_SNAPSHOT_SHA256", _snapshot(c.CONT2_DIR))
    second = runner._read(c.CONT2_REGISTRY_PATH)
    monkeypatch.setattr(c, "CONT2_PROTOCOL_SHA256", second["protocol_sha256"])
    monkeypatch.setattr(c, "CONT2_CURSOR_SHA256", second["cursor_sha256"])
    frozen = (c.PARENT_DIR, c.CONT1_DIR, c.CONT2_DIR, campaign.parent_registry,
              cont2.CONT1_REGISTRY_PATH, c.CONT2_REGISTRY_PATH)
    return SimpleNamespace(rows=campaign.rows, parent=campaign.parent, frozen=frozen,
                           out=c.CONT3_DIR, registry=c.CONT3_REGISTRY_PATH,
                           run=lambda: c.run(c.CONT3_DIR, mode="live", approved_commit=APPROVED))


@pytest.fixture
def calls(continuation, monkeypatch):
    dispatched = []

    def respond(prompt, **kwargs):
        key = runner._read(continuation.out / "pending.json")
        entry = runner._read(continuation.registry)
        assert "response" not in key and "routed_account" not in key
        assert key["prompt_sha256"] == sha256(prompt.encode()).hexdigest()
        assert kwargs == dict(model=client.AB_MODEL, effort=client.AB_EFFORT, timeout=client.TIMEOUT)
        assert entry["status"] == "in_progress" and entry["cursor_sha256"] == key["previous"]
        assert entry["new_dispatched_calls"] == len(dispatched) + 1 == key["ordinal"] - 147
        assert entry["new_committed_calls"] + entry["new_quarantined_calls"] == len(dispatched)
        dispatched.append(key)
        return _reply(), OPERATOR_ACCOUNT

    monkeypatch.setattr(c, "_classified_live_response", respond)
    return dispatched


def test_read_only_replay_of_all_three_segments(continuation, monkeypatch):
    for owner, attr in ((cp, "save"), (cp, "write_json"), (runner, "_request"),
                        (lean, "verify_proof"), (c, "_classified_live_response")):
        monkeypatch.setattr(owner, attr, forbidden)
    before = _fingerprint(*continuation.frozen)
    cont1._check_parent_registry()
    cont2._check_cont1_registry()
    c._check_cont2_registry()
    parent, earlier, lost = cont1._verify_parent(c.PARENT_DIR)
    first, continued, partial, pending = cont2._verify_cont1(c.CONT1_DIR)
    second, records, fragment, unanswered = c._verify_cont2(c.CONT2_DIR)
    assert _fingerprint(*continuation.frozen) == before
    assert (len(earlier), len(continued), len(records)) == (30, 30, 7)
    assert all(metrics.finished(r["attempts"]) for r in earlier + continued + records)
    assert [sum(len(r["attempts"]) for r in group) for group in
            (earlier, continued + [partial], records + [fragment])] == [52, 76, 16]
    assert [p["ordinal"] for p in (lost, pending, unanswered)] == [53, 130, 147]
    assert all("response" not in p for p in (lost, pending, unanswered))
    assert second["parent_protocol_sha256"] == parent["protocol_sha256"]
    assert second["cont1_protocol_sha256"] == first["protocol_sha256"]
    assert second["code"].keys() == {*parent["code"], "bprr/continue_a.py", "bprr/continue_a2.py"}
    assert [a["ordinal"] for a in fragment["attempts"]] == [144, 145, 146]
    assert all(a["routed_account"] in ACCOUNTS for a in fragment["attempts"])
    assert not metrics.finished(fragment["attempts"]) and "status" not in fragment
    assert runner._next(fragment["attempts"][-1]) == dict(count=146, sha256=c.CONT2_CURSOR_SHA256)
    assert ("018-10.json", unanswered["theorem_id"], unanswered["arm"]) == c.QUARANTINED_CONT2_JOB
    assert unanswered["turn"] == 4 and unanswered["previous"] == c.CONT2_CURSOR_SHA256


@pytest.mark.parametrize("segment", [0, 1, 2])
def test_each_segment_and_registry_are_required(continuation, segment):
    directory, registry = continuation.frozen[segment], continuation.frozen[segment + 3]
    original = registry.read_bytes()
    record = runner._read(registry)
    (record["a"] if segment == 0 else record)["status"] = "completed"
    cp.save(registry, record)
    with pytest.raises(ValueError, match="registry"):
        continuation.run()
    registry.write_bytes(original)
    cursor = directory / "cursor.json"
    cursor.write_bytes(cursor.read_bytes() + b" ")
    before = _fingerprint(*continuation.frozen)
    with pytest.raises(ValueError, match="snapshot"):
        continuation.run()
    assert _fingerprint(*continuation.frozen) == before and not continuation.registry.exists()


@pytest.mark.parametrize("field,value", [
    ("approved_commit", "b" * 40), ("out_dir", "/another"), ("protocol_sha256", "1" * 64),
    ("status", "completed"), ("carried_dispatched", 129), ("max_new_calls", 365),
    ("new_dispatched_calls", 16), ("new_committed_calls", 17), ("new_quarantined_calls", False),
    ("cursor_sha256", "0" * 64), ("unexpected", True),
])
def test_exact_frozen_cont2_registry(continuation, field, value):
    path = c.CONT2_REGISTRY_PATH
    cp.save(path, dict(runner._read(path), **{field: value}))
    before = _fingerprint(path)
    with pytest.raises(ValueError, match="registry"):
        c._check_cont2_registry()
    assert _fingerprint(path) == before


@pytest.mark.parametrize("name", ["registry", "cursor.json", "run.lock"])
@pytest.mark.parametrize("link", ["symlink_to", "hardlink_to"])
def test_frozen_aliases(continuation, tmp_path, name, link):
    path = c.CONT2_REGISTRY_PATH if name == "registry" else c.CONT2_DIR / name
    target = path.rename(tmp_path / "other")
    getattr(path, link)(target)
    with pytest.raises(ValueError):
        continuation.run()
    assert not continuation.registry.exists()


@pytest.mark.parametrize("name", ["client.py", "runner.py", "continue_a.py", "continue_a2.py"])
def test_cont2_manifest_authenticates_frozen_code(continuation, monkeypatch, name):
    read = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes",
                        lambda p: read(p) + (b" " if p == runner._HERE / name else b""))
    with pytest.raises(ValueError, match=f"Frozen code drift: bprr/{name}"):
        c._verify_cont2(c.CONT2_DIR)


@pytest.mark.parametrize("name,field,value", [
    ("protocol.json", "index_prep_sec", -1), ("protocol.json", "carried_dispatched", 131),
    ("cursor.json", "count", 146.), ("cursor.json", "sha256", "d" * 64),
    ("pending.json", "turn", 3), ("pending.json", "ordinal", 147.),
    ("pending.json", "response", None), ("pending.json", "prompt_sha256", "e" * 64),
    ("pending.json", "previous", "e" * 64), ("pending.json", "arm", "11"),
    ("018-10.json", "status", "complete"), ("018-10.json", "quarantine", None),
    ("018-10.json", "attempts", []), ("018-10.json", "routed_account", "bad alias"),
    ("016-00.json", "routed_account", None), ("016-00.json", "arm", "01"),
])
def test_cont2_replay_even_after_snapshot_recomputed(continuation, monkeypatch, name, field, value):
    path = c.CONT2_DIR / name
    data = runner._read(path)
    target = data["attempts"][-1] if field == "routed_account" else data
    target[field] = value
    cp.save(path, data)
    monkeypatch.setattr(c, "CONT2_SNAPSHOT_SHA256", _snapshot(c.CONT2_DIR))
    with pytest.raises(ValueError, match="routed_account" if field == "routed_account" else None):
        c._verify_cont2(c.CONT2_DIR)


def test_canonical_and_protected_paths(continuation, tmp_path):
    args = dict(parent_dir=c.PARENT_DIR, cont1_dir=c.CONT1_DIR, cont2_dir=c.CONT2_DIR,
                out_dir=continuation.out)
    for name, path in args.items():
        alias = tmp_path / name
        alias.symlink_to(path, target_is_directory=True)
        for replacement in (alias, tmp_path / "wrong"):
            with pytest.raises(ValueError, match="canonical"):
                c.run(**dict(args, **{name: replacement}), mode="live", approved_commit=APPROVED)
    for root in (*args.values(), runner._LIVE_ACCOUNT_DIR, runner.live_stage_dir("b_diag")):
        for output in (root, root / "child"):
            with pytest.raises(ValueError, match="protected"):
                c.run(output)
    with pytest.raises(ValueError, match="protected"):
        c.run(tmp_path / "new" / "child", cont2_dir=tmp_path / "new")
    assert not continuation.out.exists() and not (tmp_path / "new").exists()


def test_lock_order_exclusion_and_read_only_flags(continuation, monkeypatch):
    frozen = continuation.frozen[:3]
    for lock in (runner._live_account_lock(client.ACCOUNT), runner._live_account_lock("operator_router"),
                 *(cont1._readonly_parent_lock(d) for d in frozen), runner._locked(continuation.out)):
        with lock, pytest.raises(BlockingIOError):
            continuation.run()
    opened, original = [], os.open

    def check(path, flags, *args, **kwargs):
        if Path(path).suffix == ".lock":
            opened.append(Path(path))
        if Path(path).parent in frozen:
            assert flags & os.O_ACCMODE == os.O_RDONLY
            assert flags & os.O_NOFOLLOW and not flags & os.O_CREAT
        return original(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", check)
    with pytest.raises(ValueError, match="approved commit"):
        c.run(continuation.out, mode="live")
    assert opened == [runner._LIVE_ACCOUNT_DIR / "account_zl701465.lock",
                      runner._LIVE_ACCOUNT_DIR / "account_operator_router.lock",
                      *(d / "run.lock" for d in frozen), continuation.out / "run.lock"]


def test_protocol_extends_the_frozen_router_and_runtime(continuation, monkeypatch):
    before = cp.digest(continuation.parent)
    prior = cont2._protocol(continuation.parent, "live", APPROVED)
    config = c._protocol(continuation.parent, "live", APPROVED)
    assert cp.digest(continuation.parent) == before
    assert config.pop("protocol_sha256") == cp.digest(config)
    assert config["route"] == cont2.CONT2_ROUTE
    assert config["routing_policy"] == "operator_router"
    for field in ("runtime", "lean", "executables", "timeout", "approved_commit"):
        assert config[field] == prior[field]
    assert config["code"] == {**prior["code"],
                              "bprr/continue_a3.py": sha256(Path(c.__file__).read_bytes()).hexdigest()}
    assert config["cont2_protocol_sha256"] == c.CONT2_PROTOCOL_SHA256
    assert config["cont2_snapshot_sha256"] == c.CONT2_SNAPSHOT_SHA256
    assert config["cont2_cursor_sha256"] == c.CONT2_CURSOR_SHA256
    assert config["quarantined_cont2_job"] == list(c.QUARANTINED_CONT2_JOB)
    assert config["carried_committed"] == 144 and config["carried_dispatched"] == 147
    assert config["max_new_calls"] == 365 and config["max_calls"] == 512
    assert config["max_new_quarantined_cells"] == 4 and config["max_consecutive_transport_faults"] == 2
    with pytest.raises(ValueError, match="approved commit"):
        c._protocol(continuation.parent, "live", "b" * 40)
    monkeypatch.setattr(cont2, "_validate_cli_pin", lambda *a, **kw: {})
    with pytest.raises(ValueError, match="Runtime"):
        c._protocol(continuation.parent, "live", APPROVED)


def test_exact_58_cells_accounting_bounds_and_summary_recovery(continuation, calls, monkeypatch):
    out, rows = continuation.out, continuation.rows
    jobs = [(f"{i:03d}-{arm}.json", row["id"], arm)
            for i, row in enumerate(rows, 1) for arm in row["order"]]
    expected_files = {"018-11.json", "018-01.json"} | {
        f"{n:03d}-{arm}.json" for n in range(19, 33) for arm in panels.ARMS}
    assert [name for name, _, _ in jobs[70:72]] == ["018-11.json", "018-01.json"]
    before = _fingerprint(*continuation.frozen)
    save = cp.save

    def crash(path, entry):
        if path == continuation.registry and entry["status"] == "completed":
            raise RuntimeError("summary durable")
        save(path, entry)

    clock = iter([1., 4.25])
    heads = MagicMock(return_value=APPROVED)
    with monkeypatch.context() as patch:
        patch.setattr(cp, "save", crash)
        patch.setattr(runner, "monotonic", lambda: next(clock, 5.))
        patch.setattr(runner, "_git_clean_head", heads)
        with pytest.raises(RuntimeError, match="summary durable"):
            continuation.run()
    assert heads.call_count == 59
    assert [k["ordinal"] for k in calls] == list(range(148, 206))
    assert [(k["theorem_id"], k["arm"], k["turn"]) for k in calls] == [
        (tid, arm, 1) for _, tid, arm in jobs[70:]]
    assert {p.name for p in out.glob("[0-9]*.json")} == expected_files
    assert not (out / "pending.json").exists()
    assert runner._read(continuation.registry)["status"] == "in_progress"
    expected = json.loads((out / "summary.json").read_text())
    monkeypatch.setattr(c, "_classified_live_response", forbidden)
    monkeypatch.setattr(lean, "verify_proof", forbidden)
    monkeypatch.setattr(repair, "index_ready", lambda: False)
    monkeypatch.setattr(repair, "prepare_index", forbidden)
    report = continuation.run()
    assert report == expected
    with pytest.raises(ValueError, match="already completed"):
        continuation.run()
    assert _fingerprint(*continuation.frozen) == before
    protocol = runner._read(out / "protocol.json")
    assert protocol.pop("index_prep_sec") == 3.25
    assert protocol.pop("protocol_sha256") == cp.digest(protocol) == calls[0]["previous"]
    for source in ("parent", "cont1", "cont2"):
        for field in ("protocol_sha256", "snapshot_sha256"):
            assert report[f"{source}_{field}"] == protocol[f"{source}_{field}"]
    cursor = runner._read(out / "cursor.json")
    assert cursor["count"] == 205
    assert runner._read(continuation.registry) == dict(
        out_dir=str(out), approved_commit=APPROVED, protocol_sha256=cp.digest(protocol),
        carried_dispatched=147, max_new_calls=365, new_dispatched_calls=58, new_committed_calls=58,
        new_quarantined_calls=0, status="completed", cursor_sha256=cursor["sha256"])

    intact = [runner._read((c.PARENT_DIR if j < 30 else c.CONT1_DIR if j < 61
                            else c.CONT2_DIR if j < 69 else out) / name)
              for j, (name, _, _) in enumerate(jobs) if j // 4 not in (7, 15, 17)]
    assert report["complete_problem_ids"] == [r["id"] for j, r in enumerate(rows) if j not in (7, 15, 17)]
    assert report["incomplete_problem_ids"] == ["exercise_18_4", "exercise_2_24", "exercise_4_8b"]
    assert report["complete_paired"] == metrics.summarize(
        intact, stage="a", arms=panels.ARMS, index_prep_sec=8.)
    observed = report["observed_all_completed_cells"]
    assert {a: stats["n"] for a, stats in observed.items()} == {
        "00": 32, "10": 31, "01": 30, "11": 32, "Stop-at-2": 32}
    assert sum(observed[a]["calls"] for a in panels.ARMS) == 198
    assert [(q["file"], q["ordinal"], q["turn"], q["fragment_calls"], q["lost_pending_calls"])
            for q in report["quarantined"]] == [
        ("008-01.json", 53, 1, 0, 1), ("016-01.json", 130, 2, 1, 1), ("018-10.json", 147, 4, 3, 1)]
    a = report["accounting"]
    assert (a["completed_calls"], a["fragment_calls"], a["lost_pending_calls"]) == (198, 4, 3)
    assert a["cont2_routed_accounts"] == {OPERATOR_ACCOUNT: 8, client.ACCOUNT: 8}
    assert a["cont3_routed_accounts"] == {OPERATOR_ACCOUNT: 58}
    assert a["total_routed_accounts"] == {OPERATOR_ACCOUNT: 66, client.ACCOUNT: 136}
    assert a["carried_dispatched"] == 147 and a["new_dispatched_calls"] == 58
    assert a["total_dispatched_calls"] == 205 and not a["uninterrupted_timing"]
    assert [a[f"{s}_index_prep_sec"] for s in ("parent", "cont1", "cont2", "cont3", "total")] == [
        2.5, 1.5, 0.75, 3.25, 8.]

    zero = dict(wins=[0, 0], losses=[0, 0], mean_delta=[0, 0])

    def contrast(wins, losses, delta):
        return dict(proved=dict(wins=wins, losses=losses, mean_delta=delta), certified_refuted=zero)

    proved = dict(proved=[1, 1], certified_refuted=[0, 0])
    assert report["sensitivity_bounds_32"] == dict(
        problems=32, scenarios=8,
        rates={"00": proved, "11": proved, "10": dict(proved=[31/32, 1], certified_refuted=[0, 0]),
               "01": dict(proved=[30/32, 1], certified_refuted=[0, 0]),
               "Stop-at-2": dict(proved=[29/32, 29/32], certified_refuted=[0, 0])},
        contrasts={"11 vs 10": contrast([0, 1], [0, 0], [0, 1/32]),
                   "11 vs 00": dict(proved=zero, certified_refuted=zero),
                   "10 vs 00": contrast([0, 0], [0, 1], [-1/32, 0]),
                   "01 vs 00": contrast([0, 0], [0, 2], [-2/32, 0]),
                   "11 vs Stop-at-2": contrast([3, 3], [0, 0], [3/32, 3/32])})


def test_stdout_only_disconnect_one_debit_then_finish(continuation, routed):
    stdout = json.dumps({"type": "turn.failed", "error": {"message": "stream disconnected before completion"}})
    routed.events.extend([(1, OPERATOR_ROUTED, stdout)] + [(0, OPERATOR_ROUTED)] * 57)
    report = continuation.run()
    cell = runner._read(continuation.out / "018-11.json")
    assert cell["status"] == cont1._FAULT and cell["attempts"] == []
    error = cell["quarantine"]["error"]
    assert error.startswith(cont2._TRANSIENT_PREFIX) and "stdout=" in error
    assert "stream disconnected before completion" in error
    prompt = routed.calls[0].communicate.call_args.args[0]
    assert cell["quarantine"] == dict(turn=1, ordinal=148, debited_calls=1, error=error,
                                     prompt_sha256=sha256(prompt.encode()).hexdigest())
    attempt, = runner._read(continuation.out / "018-01.json")["attempts"]
    assert (attempt["ordinal"], attempt["arm"], attempt["turn"]) == (149, "01", 1)
    assert report["quarantined"][-1]["file"] == "018-11.json"
    entry = runner._read(continuation.registry)
    assert entry["status"] == "completed" and entry["new_dispatched_calls"] == len(routed.calls) == 58
    assert entry["new_committed_calls"] == 57 and entry["new_quarantined_calls"] == 1
    assert report["accounting"]["cont3_routed_accounts"] == {OPERATOR_ACCOUNT: 57}
    assert report["accounting"]["total_dispatched_calls"] == 205


def test_four_new_gaps_and_fragment_accounts(continuation, calls, monkeypatch):
    respond = c._classified_live_response
    targets = {(continuation.rows[i]["id"], arm) for i, arm in enumerate(("00", "01", "11", "10"), 18)}

    def fault(prompt, **kwargs):
        result = respond(prompt, **kwargs)
        key = calls[-1]
        if (key["theorem_id"], key["arm"]) in targets:
            if key["arm"] == "00" and key["turn"] < 3:
                return _reply("skip"), client.ACCOUNT
            raise TimeoutError("Codex CLI turn timed out")
        return result

    summarize = MagicMock(wraps=c.summarize_continued3)
    monkeypatch.setattr(c, "summarize_continued3", summarize)
    monkeypatch.setattr(c, "_classified_live_response", fault)
    report = continuation.run()
    entry = runner._read(continuation.registry)
    assert entry["new_dispatched_calls"] == len(calls) == 60
    assert entry["new_quarantined_calls"] == 4 and entry["new_committed_calls"] == 56
    assert report["complete_paired"]["problems"] == 25
    assert [q["fragment_calls"] for q in report["quarantined"]] == [0, 1, 3, 2, 0, 0, 0]
    a = report["accounting"]
    assert (a["completed_calls"], a["fragment_calls"], a["lost_pending_calls"]) == (194, 6, 7)
    assert a["total_dispatched_calls"] == 207
    assert a["cont3_routed_accounts"] == {client.ACCOUNT: 2, OPERATOR_ACCOUNT: 54}
    assert a["total_routed_accounts"] == {client.ACCOUNT: 138, OPERATOR_ACCOUNT: 62}
    bounds = report["sensitivity_bounds_32"]
    assert bounds["problems"] == 32 and bounds["scenarios"] == 128
    assert bounds["rates"]["Stop-at-2"] == dict(proved=[28/32, 28/32], certified_refuted=[0, 0])
    # The combined report must independently reject a broken ordinal or an
    # incomplete account history, including either segment's unscored fragment.
    args, kwargs = summarize.call_args
    fragment = next(r for r in args[3] if r.get("status") == cont1._FAULT and r["attempts"])
    for record in (args[2][0], kwargs["cont2_fragment"], args[3][0], fragment):
        attempt = record["attempts"][0]
        with monkeypatch.context() as patch:
            patch.delitem(attempt, "routed_account")
            with pytest.raises(ValueError):
                c.summarize_continued3(*args, **kwargs)
        with monkeypatch.context() as patch:
            patch.setitem(attempt, "ordinal", attempt["ordinal"] + 1)
            with pytest.raises(ValueError):
                c.summarize_continued3(*args, **kwargs)


@pytest.mark.parametrize("pattern", ["FF", "FSFSFSFSF"])
def test_circuit_breaker_survives_restart(continuation, routed, pattern):
    failure = (1, OPERATOR_ROUTED, json.dumps(dict(type="error", message="response stream closed")))
    routed.events.extend(failure if ch == "F" else (0, ROUTED) for ch in pattern)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="circuit breaker"):
            continuation.run()
        entry = runner._read(continuation.registry)
        assert entry["status"] == "in_progress"
        assert entry["new_dispatched_calls"] == len(routed.calls) == len(pattern)
        assert entry["new_committed_calls"] == pattern.count("S")
        assert entry["new_quarantined_calls"] == pattern.count("F")
        assert not (continuation.out / "pending.json").exists()


def test_mock_maximum_replay_and_immutable_summary(continuation, tmp_path, monkeypatch):
    for owner, attr in ((runner, "_git_clean_head"), (c, "_classified_live_response"),
                        (cont2, "_validate_cli_pin"), (runner.lean_preflight, "preflight"),
                        (runner, "_live_account_lock")):
        monkeypatch.setattr(owner, attr, forbidden)
    monkeypatch.setattr(lean, "verify_proof", lambda *args: _verdict("skip"))
    out = tmp_path / "offline"
    before = _fingerprint(*continuation.frozen)
    report = c.run(out, mode="mock", parent_dir=c.PARENT_DIR, cont1_dir=c.CONT1_DIR, cont2_dir=c.CONT2_DIR)
    a = report["accounting"]
    assert report["mode"] == "mock" and a["new_dispatched_calls"] == 58 * 4 == 232
    assert a["cont2_routed_accounts"] == {OPERATOR_ACCOUNT: 8, client.ACCOUNT: 8}
    assert a["cont3_routed_accounts"] == a["total_routed_accounts"] == {}
    assert all("routed_account" not in attempt for path in out.glob("[0-9]*.json")
               for attempt in runner._read(path)["attempts"])
    assert a["completed_calls"] + a["fragment_calls"] + a["lost_pending_calls"] == 379
    assert a["total_dispatched_calls"] == runner._read(out / "cursor.json")["count"] == 379 <= 512
    assert a["total_dispatched_calls"] + 51 == 430 <= runner._LIVE_TOTAL_BUDGET == 608
    assert not continuation.out.exists() and not continuation.registry.exists()
    monkeypatch.setattr(runner, "_request", forbidden)
    monkeypatch.setattr(lean, "verify_proof", forbidden)
    assert c.run(out) == report and _fingerprint(*continuation.frozen) == before
    cp.write_json(out / "summary.json", dict(report, mode="live"))
    with pytest.raises(ValueError, match="Changed continuation summary"):
        c.run(out)
    path = out / "018-11.json"
    record = runner._read(path)
    record["attempts"][0]["routed_account"] = OPERATOR_ACCOUNT
    cp.save(path, record)
    with pytest.raises(ValueError, match="routed_account"):
        c.run(out)


def test_budget_before_dispatch(tmp_path):
    assert c.MAX_NEW_CALLS == 365 and c.CARRIED_DISPATCHED == 147
    config = dict(mode="mock", model=client.AB_MODEL, effort=client.AB_EFFORT)
    pending = tmp_path / "pending.json"
    entry = dict(new_dispatched_calls=364)
    for ordinal in (511, 513, 512.0):
        with pytest.raises(ValueError, match="budget"):
            c._dispatch("fixture", dict(ordinal=ordinal, turn=1), config, pending, entry)
        assert not pending.exists() and entry["new_dispatched_calls"] == 364
    active, fault = c._dispatch("fixture", dict(ordinal=512, turn=1), config, pending, entry)
    assert entry["new_dispatched_calls"] == 365 and fault is None
    with pytest.raises(ValueError, match="budget"):
        c._dispatch("fixture", dict(ordinal=513, turn=1), config, pending, entry)
    assert runner._read(pending) == active and entry["new_dispatched_calls"] == 365


def _stop_before_dispatch(continuation, monkeypatch):
    with monkeypatch.context() as patch:
        heads = iter([APPROVED, "d" * 40])
        patch.setattr(runner, "_git_clean_head", lambda: next(heads))
        patch.setattr(c, "_classified_live_response", forbidden)
        with pytest.raises(ValueError, match="approved commit"):
            continuation.run()


@pytest.mark.parametrize("after_debit", [False, True])
def test_bare_pending_never_redispatched(continuation, calls, monkeypatch, after_debit):
    save = cp.save
    pending = continuation.out / "pending.json"

    def crash(path, record):
        save(path, record)
        if (path == continuation.registry and record["new_dispatched_calls"] == 1 if after_debit
                else path == pending):
            raise RuntimeError("bare key")

    with monkeypatch.context() as patch:
        patch.setattr(cp, "save", crash)
        with pytest.raises(RuntimeError, match="bare key"):
            continuation.run()
    before = _fingerprint(pending, continuation.registry)
    with pytest.raises(ValueError, match="pending request"):
        continuation.run()
    assert not calls and _fingerprint(pending, continuation.registry) == before
    assert runner._read(pending)["ordinal"] == 148
    assert runner._read(continuation.registry)["new_dispatched_calls"] == int(after_debit)


def test_saved_response_committed_once_and_route_anchored(continuation, calls, monkeypatch):
    _interrupt_after_response(continuation.run, monkeypatch)
    pending = continuation.out / "pending.json"
    response = runner._read(pending)
    assert response["routed_account"] == OPERATOR_ACCOUNT
    cp.save(pending, dict(response, routed_account="bad alias"))
    with pytest.raises(ValueError, match="routed_account"):
        continuation.run()
    cp.save(pending, response)
    _stop_before_dispatch(continuation, monkeypatch)
    path = continuation.out / "018-11.json"
    record = runner._read(path)
    attempt, = record["attempts"]
    runner._match(attempt, response)
    assert not pending.exists()
    entry = runner._read(continuation.registry)
    assert entry["new_dispatched_calls"] == entry["new_committed_calls"] == 1
    attempt["routed_account"] = client.ACCOUNT
    cp.save(path, record)
    with pytest.raises(ValueError, match="changed receipt"):
        continuation.run()
    assert len(calls) == 1


@pytest.mark.parametrize("field,value", [
    ("new_dispatched_calls", True), ("new_dispatched_calls", 2), ("new_quarantined_calls", 1),
    ("new_committed_calls", 1), ("cursor_sha256", "0" * 64), ("protocol_sha256", "1" * 64),
])
def test_registry_cannot_drift_after_response(continuation, calls, monkeypatch, field, value):
    _interrupt_after_response(continuation.run, monkeypatch)
    registry = continuation.registry
    cp.save(registry, dict(runner._read(registry), **{field: value}))
    before = _fingerprint(continuation.out, registry)
    with pytest.raises(ValueError, match="registry"):
        continuation.run()
    assert len(calls) == 1 and _fingerprint(continuation.out, registry) == before


def test_interrupted_lean_timeout_is_never_quarantined(continuation, calls, monkeypatch):
    monkeypatch.setattr(lean, "verify_proof", MagicMock(side_effect=TimeoutError("Codex CLI turn timed out")))
    with pytest.raises(TimeoutError):
        continuation.run()
    pending = runner._read(continuation.out / "pending.json")
    assert pending["verification_in_progress"] == "original" and "response" in pending
    with pytest.raises(ValueError, match="Interrupted Lean"):
        continuation.run()
    entry = runner._read(continuation.registry)
    assert entry["new_dispatched_calls"] == len(calls) == 1 and entry["new_quarantined_calls"] == 0


@pytest.mark.parametrize("boundary", ["cell", "cursor", "unlink", "registry"])
@pytest.mark.parametrize("fault", [False, True])
def test_one_step_commit_recovery(continuation, calls, monkeypatch, boundary, fault):
    save = cp.save
    respond = c._classified_live_response
    out = continuation.out

    def transient(text, **kwargs):
        respond(text, **kwargs)
        c._raise_exit_error(1, '{"type":"error","message":"stream disconnected"}',
                            OPERATOR_ROUTED, allowed_accounts=ACCOUNTS)

    def crash(path, record):
        committing = (path == continuation.registry
                      and record["new_committed_calls"] + record["new_quarantined_calls"] == 1)
        if boundary == "unlink" and committing:
            assert not (out / "pending.json").exists()
            raise RuntimeError("interrupted commit")
        save(path, record)
        if ((boundary == "cell" and path == out / "018-11.json")
                or (boundary == "cursor" and path == out / "cursor.json")
                or (boundary == "registry" and committing)):
            raise RuntimeError("interrupted commit")

    with monkeypatch.context() as patch:
        patch.setattr(cp, "save", crash)
        if fault:
            patch.setattr(c, "_classified_live_response", transient)
        with pytest.raises(RuntimeError, match="interrupted commit"):
            continuation.run()
    _stop_before_dispatch(continuation, monkeypatch)
    entry = runner._read(continuation.registry)
    assert entry["new_dispatched_calls"] == len(calls) == 1
    assert entry["new_committed_calls"] == int(not fault)
    assert entry["new_quarantined_calls"] == int(fault)
    assert runner._read(out / "cursor.json") == dict(count=148, sha256=entry["cursor_sha256"])
    assert not (out / "pending.json").exists()


def _failed(message):
    return json.dumps(dict(type="turn.failed", error=dict(message=message)))


def _prose(text, kind="agent_message", event="item.completed"):
    return json.dumps(dict(type=event, item=dict(type=kind, text=text)), ensure_ascii=False)


def _fatal_exit(stdout, stderr=OPERATOR_ROUTED):
    with pytest.raises(RuntimeError) as exc:
        c._raise_exit_error(1, stdout, stderr, allowed_accounts=ACCOUNTS)
    # The classified exception is itself a RuntimeError.
    assert type(exc.value) is RuntimeError
    return str(exc.value)


def test_jsonl_extracts_only_error_event_strings():
    output = "\n".join([
        "", "unstructured text", "null", "[1]", "{", '"error"', '{"type":"thread.started"}',
        _prose("stream disconnected"), _prose("server error", kind="reasoning"),
        '{"type":"item.completed","item":{"type":"error","message":"HTTP 502"}}',
        '{"type":"error","message":"stream\\u0020closed","data":[9,{"cause":"reset"}]}',
        _failed("error sending request"),
    ])
    assert c._jsonl_error_texts(output) == [
        "error", "stream closed", "reset", "turn.failed", "error sending request"]


@pytest.mark.parametrize("message", [
    "HTTP 500", "http/2 502", "HTTP/1.1 503", "status: 504", "status_code=500", "Status-Code 502",
    "server_error", "SERVER-ERROR", "server error", "Bad Gateway", "service unavailable",
    "gateway timeout", "internal server error", "overloaded", "stream disconnected before completion",
    "stream closed", "response stream", "connection reset", "connection closed", "connection refused",
    "ECONNRESET", "broken pipe", "unexpected EOF", "EOF occurred", "TLS handshake",
    "error sending request", "error decoding response", "operation timed out", "request timed out",
    "network error", "DNS error", "Reconnecting... 1/5",
])
def test_stdout_transport_vocabulary(message):
    with pytest.raises(cont2.ClassifiedTransientTransportError) as exc:
        c._raise_exit_error(7, _failed(message), OPERATOR_ROUTED, allowed_accounts=ACCOUNTS)
    reason = str(exc.value)
    assert reason.startswith(cont2._TRANSIENT_PREFIX + "7): ")
    assert "stdout=" in reason and message in reason and c._allowed_error(reason)


@pytest.mark.parametrize("message", [
    "elapsed 503 ms", "HTTP 503 ms", "status_code=500ms", "line 502", "504", "HTTP 505",
    "xHTTP 500", "status 5021", "stream disconnectedness", "notreconnecting", "server errors",
])
def test_ambiguous_or_embedded_markers_never_classify(message):
    assert message in _fatal_exit(_failed(message))


@pytest.mark.parametrize("event", ["item.started", "item.updated", "item.completed"])
@pytest.mark.parametrize("kind", ["reasoning", "agent_message"])
def test_math_prose_neither_blocks_nor_supplies_transport_evidence(event, kind):
    prose = _prose("taking into account insufficient hypothesis\u2028in the proof", kind, event)
    stdout = prose + "\n" + _failed("HTTP 502 Bad Gateway")
    assert not c._has_fatal(stdout, OPERATOR_ROUTED)
    with pytest.raises(cont2.ClassifiedTransientTransportError, match="stdout=.*HTTP 502 Bad Gateway") as exc:
        c._raise_exit_error(1, stdout, OPERATOR_ROUTED, allowed_accounts=ACCOUNTS)
    assert "hypothesis" not in str(exc.value)
    _fatal_exit(_prose("stream disconnected", kind, event))


@pytest.mark.parametrize("line", [
    "quota", "invalid_grant", '{"type":"thread.started","detail":"usage_limit_reached"}',
    '{"type":"turn.started","code":429}', '{"type":"other","text":"unauthorized"}',
    '{"type":"item.completed","item":"account"}',
    '{"type":"item.updated","item":{"type":"tool","text":"billing"}}',
    '{"type":"item.other","item":{"type":"reasoning","text":"invalid_grant"}}',
    '{"type":"item.completed","item":{"type":"agent_message","text":"quota"}',
    '{"type":"error","message":"\\u0034\\u0032\\u0039"}', _failed("rate_limit_exceeded"),
])
def test_fatal_markers_outside_valid_prose_take_precedence_even_before_tail(line):
    stdout = line + "\n" + _failed("x" * 600 + " stream disconnected")
    assert c._has_fatal(stdout, ROUTED)
    _fatal_exit(stdout)


@pytest.mark.parametrize("stdout,stderr", [
    ("stream disconnected", OPERATOR_ROUTED),
    ('{"type":"turn.started","message":"HTTP 503"}', ROUTED),
    ('{"type":"error","message":"connection refused"', ROUTED),
    (_failed("HTTP 500"), ""),
    (_failed("HTTP 500"), ROUTED + OPERATOR_ROUTED),
    (_failed("HTTP 500"), "[codex-router] routed to unknown (fixture)\n"),
    ("", "HTTP 502\n" + OPERATOR_ROUTED + "unclassified"),
    ("", OPERATOR_ROUTED.rstrip() + " HTTP 502\nunclassified"),
    ("", ROUTED + "elapsed: 503 ms"),
    (_failed("stream disconnected"), "invalid_grant\n" + ROUTED),
    (_failed("stream disconnected"), ROUTED + '{"message":"\\u0071uota"}'),
])
def test_transient_evidence_requires_error_event_or_post_route_stderr(stdout, stderr):
    _fatal_exit(stdout, stderr)


@pytest.mark.parametrize("allowed", [None, [], ["zl701465"], set(), frozenset(),
                                     {"bad alias"}, {"a", 3}, {"bad/name"}, {"bad\n"}])
def test_invalid_alias_sets_are_rejected(allowed):
    with pytest.raises(ValueError, match="account"):
        c._raise_exit_error(1, _failed("stream closed"), ROUTED, allowed_accounts=allowed)


def test_bounded_diagnostics_keep_both_tails_and_empty_stream_fallback():
    stdout = _failed("x" * 600 + " model_not_found")
    stderr = OPERATOR_ROUTED + "y" * 600 + " \n\tstderr marker"
    diag = _fatal_exit(stdout, stderr).split("status 1: ")[1]
    assert len(diag) <= 400 and diag.startswith("stderr=")
    assert "stderr marker ; stdout=" in diag and diag.endswith("model_not_found")
    assert _fatal_exit("").endswith(OPERATOR_ROUTED.strip())
    message = _fatal_exit("other detail", "sufficient free headroom missing")
    assert message.startswith("Router declined for insufficient free headroom")
    assert "stderr=sufficient free headroom missing" in message and "stdout=other detail" in message
    with pytest.raises(cont2.ClassifiedTransientTransportError, match="stderr=HTTP 503 ; stdout=detail"):
        c._raise_exit_error(1, "detail", ROUTED + "HTTP 503", allowed_accounts=set(ACCOUNTS))


@pytest.mark.parametrize("stdout,visible", [
    (_failed("429 Too Many Requests: stream disconnected"), "429"),
    (_failed("invalid_grant: stream disconnected"), "invalid_grant"),
    (_failed("usage_limit_reached: stream disconnected"), "usage_limit_reached"),
    (_failed("model_not_found"), "model_not_found"),
    (_prose("stream disconnected"), "stream disconnected"),
])
def test_fatal_stdout_preserves_unanswered_148_without_quarantine(continuation, routed, stdout, visible):
    routed.events.append((1, OPERATOR_ROUTED, stdout))
    with pytest.raises(RuntimeError, match="stdout=.*" + visible) as exc:
        continuation.run()
    assert type(exc.value) is RuntimeError
    pending = runner._read(continuation.out / "pending.json")
    assert pending["ordinal"] == 148 and "response" not in pending
    assert not (continuation.out / "018-11.json").exists()
    entry = runner._read(continuation.registry)
    assert entry["new_dispatched_calls"] == 1 and entry["status"] == "in_progress"
    assert entry["new_committed_calls"] == entry["new_quarantined_calls"] == 0
    with pytest.raises(ValueError, match="pending request"):
        continuation.run()
    assert len(routed.calls) == 1 and runner._read(continuation.registry) == entry


def test_timeout_checks_both_partial_streams_and_stops_process_group(routed):
    reasoning = _prose("insufficient hypothesis", "reasoning")
    for stdout, stderr, expected, message in [
        (reasoning, ROUTED, TimeoutError, "^Codex CLI turn timed out$"),
        (reasoning + "\n" + _failed("invalid_grant"), ROUTED, RuntimeError, "fatal diagnostic.*invalid_grant"),
        ("", ROUTED + "usage_limit_reached", RuntimeError, "fatal diagnostic.*usage_limit_reached"),
        ("", OPERATOR_ROUTED + ROUTED, RuntimeError, "contradictory routing"),
    ]:
        routed.events.append(subprocess.TimeoutExpired(
            "codex", client.TIMEOUT, output=stdout.encode(), stderr=stderr.encode()))
        with pytest.raises(expected, match=message):
            c._classified_live_response("fixture")
    assert routed.stopped == routed.calls


def test_launch_checks_success_route_and_binding(routed):
    for kwargs in (dict(model="other"), dict(effort="low"), dict(timeout=3)):
        with pytest.raises(ValueError):
            c._classified_live_response("fixture", **kwargs)
    routed.events.append((0, OPERATOR_ROUTED))
    reply, alias = c._classified_live_response("fixture")
    assert alias == OPERATOR_ACCOUNT and reply.text == "trivial"
    assert reply.usage == dict.fromkeys(client.USAGE_KEYS, 1)
    for stderr in ("", ROUTED * 2, "[codex-router] routed to unknown (fixture)\n"):
        routed.events.append((0, stderr))
        with pytest.raises(RuntimeError, match="did not confirm routing"):
            c._classified_live_response("fixture")
