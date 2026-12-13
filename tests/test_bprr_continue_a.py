"""Offline Stage A continuation, including the live control flow on synthetic receipts."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import pytest

from ha_hegel_b2 import checkpoint as cp, cli_client, lean_verifier as lean
from ha_hegel_b2.bprr import client, continue_a as cont, metrics, panels, refute, repair, runner, scope

APPROVED = "a" * 40
_REAL_LIVE_RESPONSE = client.live_response


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected model, Lean or preflight call")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(cli_client, "live_response", forbidden)
    monkeypatch.setattr(client, "live_response", forbidden)
    monkeypatch.setattr(client, "validate_cli_pin", forbidden)
    monkeypatch.setattr(runner.lean_preflight, "preflight", forbidden)
    monkeypatch.setattr(lean, "_run_lean", forbidden)


def reply(body="trivial"):
    return client.LLMResponse(body, dict.fromkeys(client.USAGE_KEYS, 1), 1.)


def good():
    return lean.LeanVerifyResult(True, False, [], 0, "")


def failed():
    return lean.LeanVerifyResult(False, False, [lean._error(4, 2, "tactic failed")], 0, "failed")


def snapshot(directory):
    return cp.digest({p.name: sha256(p.read_bytes()).hexdigest()
                      for p in directory.iterdir() if p.name != "run.lock"})


def run_live():
    return cont.run(cont.CONT_DIR, mode="live", approved_commit=APPROVED)


def _make_parent(rows, config):
    """Write 22 two-turn proofs, eight one-turn proofs and the bare 53rd key."""
    parent = cont.PARENT_DIR
    parent.mkdir(parents=True)
    (parent / "run.lock").touch()
    cp.save(parent / "protocol.json", dict(config, index_prep_sec=2.5))
    head = dict(count=0, sha256=config["protocol_sha256"])
    jobs = [(i, r, arm) for i, r in enumerate(rows, 1) for arm in r["order"]]
    for j, (i, row, arm) in enumerate(jobs[:30]):
        seq = []
        for body in (["skip", "trivial"] if j < 22 else ["trivial"]):
            _, key = runner._key(row, arm, seq, config, head)
            verdict = failed() if body == "skip" else good()
            attempt = dict(key, response=asdict(reply(body)), original=dict(
                body=body, verification=asdict(verdict), elapsed_sec=1.))
            if verdict.proved:
                attempt["vacuity"] = asdict(scope.CertificateResult())
            else:
                if arm[0] == "1":
                    attempt["repair"] = dict(repaired=False, body=None, verification=None,
                                             checks=0, ledger=[], elapsed_sec=0.)
                if arm[1] == "1":
                    attempt["refute"] = asdict(refute.Intervention())
            seq.append(attempt)
            head = runner._next(attempt)
        cp.save(parent / f"{i:03d}-{arm}.json", dict(
            theorem_id=row["id"], arm=arm, protocol_sha256=config["protocol_sha256"], attempts=seq))
    _, row, arm = jobs[30]
    cp.save(parent / "cursor.json", head)
    cp.save(parent / "pending.json", runner._key(row, arm, [], config, head)[1])


@pytest.fixture
def campaign(tmp_path, monkeypatch, request):
    account = tmp_path / "account"
    account.mkdir()
    monkeypatch.setattr(runner, "_LIVE_ROOT", tmp_path / "campaign")
    monkeypatch.setattr(runner, "_LIVE_ACCOUNT_DIR", account)
    monkeypatch.setattr(cont, "PARENT_DIR", runner.live_stage_dir("a"))
    monkeypatch.setattr(cont, "CONT_DIR", runner._LIVE_ROOT / "stage_a_proofnet32_cont1")
    monkeypatch.setattr(cont, "CONT_REGISTRY_PATH", account / "live_cont_registry.json")
    monkeypatch.setattr(runner, "_git_clean_head", lambda: APPROVED)
    monkeypatch.setattr(runner.lean_box, "runtime_digests", lambda: {})
    monkeypatch.setattr(runner.lean_preflight, "preflight", lambda: {"toolchain": "fixture"})
    monkeypatch.setattr(client, "validate_cli_pin", lambda effort=client.AB_EFFORT, model=client.AB_MODEL: dict(
        account="zl701465", effort=effort, model=model))
    monkeypatch.setattr(runner, "monotonic", lambda: 0.)
    monkeypatch.setattr(repair, "prepare_index", lambda: None)
    monkeypatch.setattr(repair, "index_ready", lambda: True)
    monkeypatch.setattr(repair, "attempt_local_repair", lambda *a: (
        False, None, None, dict(checks=0, ledger=[], elapsed_sec=0.)))
    monkeypatch.setattr(lean, "verify_proof", lambda *a: good())
    monkeypatch.setattr(scope, "audit_premise_vacuity", lambda *a, **kw: scope.CertificateResult())
    calls = []

    def respond(text, **kwargs):
        calls.append(text)
        return reply()

    monkeypatch.setattr(client, "live_response", respond)
    rows = panels.load_panel("a")
    config = runner._protocol("a", "live", panels.ARMS, client.AB_MODEL, client.AB_EFFORT,
                              rows, APPROVED)
    config.pop("protocol_sha256")
    config["approved_commit"] = "b" * 40
    config["code"].pop("bprr/continue_a.py")
    if getattr(request, "param", None) == "code_drift":
        config["code"]["bprr/client.py"] = "0" * 64
    config["protocol_sha256"] = cp.digest(config)
    _make_parent(rows, config)
    monkeypatch.setattr(cont, "PARENT_PROTOCOL_SHA256", config["protocol_sha256"])
    monkeypatch.setattr(cont, "PARENT_SNAPSHOT_SHA256", snapshot(cont.PARENT_DIR))
    cp.save(account / "live_registry.json", dict(
        a=dict(out_dir=str(cont.PARENT_DIR), approved_commit=config["approved_commit"],
               protocol_sha256=config["protocol_sha256"], max_calls=512, status="in_progress",
               dispatched_calls=53, committed_calls=52),
        b_diag=dict(out_dir=str(runner.live_stage_dir("b_diag")), approved_commit="b" * 40,
                    protocol_sha256="c" * 64, max_calls=96, status="completed",
                    dispatched_calls=51, committed_calls=51)))
    return calls


@pytest.mark.parametrize("change", ["bytes", "extra", "symlink", "hardlink", "subdir"])
def test_snapshot_tamper(campaign, change, tmp_path):
    original = cont.PARENT_DIR / "001-00.json"
    extra = cont.PARENT_DIR / "unexpected"
    if change == "bytes":
        original.write_bytes(original.read_bytes() + b" ")
    elif change == "extra":
        extra.touch()
    elif change == "subdir":
        extra.mkdir()
    else:
        # Same filenames and byte digests. Only the file identity has changed.
        target = original.rename(tmp_path / "copy")
        if change == "symlink":
            original.symlink_to(target)
        else:
            original.hardlink_to(target)
    with pytest.raises(ValueError):
        run_live()
    assert not campaign


@pytest.mark.parametrize("campaign", ["code_drift"], indirect=True)
def test_frozen_code_drift_despite_consistent_protocol_and_snapshot(campaign):
    with pytest.raises(ValueError, match="(?i)code|client.py"):
        run_live()
    assert not campaign


@pytest.mark.parametrize("name,field,value", [
    ("cursor.json", "count", 51), ("pending.json", "response", None),
    ("pending.json", "ordinal", 54), ("pending.json", "turn", 2),
    ("pending.json", "arm", "10"), ("pending.json", "prompt_sha256", "0" * 64),
])
def test_replay_checks_parent_tail_even_with_updated_snapshot(campaign, monkeypatch, name, field, value):
    path = cont.PARENT_DIR / name
    cp.save(path, dict(runner._read(path), **{field: value}))
    monkeypatch.setattr(cont, "PARENT_SNAPSHOT_SHA256", snapshot(cont.PARENT_DIR))
    with pytest.raises(ValueError):
        run_live()
    assert not campaign


@pytest.mark.parametrize("stage,field,value", [
    ("a", None, None), ("a", "out_dir", "/other"), ("a", "protocol_sha256", "0" * 64),
    ("a", "max_calls", 513), ("a", "status", "completed"), ("a", "dispatched_calls", 52),
    ("a", "committed_calls", 53), ("b_diag", None, None), ("b_diag", "status", "in_progress"),
    ("b_diag", "committed_calls", 50), ("b_diag", "both", 97),
])
def test_parent_registry_guard(campaign, stage, field, value):
    path = runner._LIVE_ACCOUNT_DIR / "live_registry.json"
    registry = runner._read(path)
    if field is None:
        del registry[stage]
    elif field == "both":
        registry[stage].update(dispatched_calls=value, committed_calls=value)
    else:
        registry[stage][field] = value
    cp.save(path, registry)
    with pytest.raises(ValueError):
        run_live()
    assert not campaign and runner._read(path) == registry


@pytest.mark.parametrize("approved", [None, "c" * 40, "a" * 39, "A" * 40, "a" * 40 + "\n"])
def test_wrong_approval(campaign, approved):
    with pytest.raises(ValueError):
        cont.run(cont.CONT_DIR, mode="live", approved_commit=approved)
    assert not campaign


@pytest.mark.parametrize("drift", ["dirty", "lean", "cli"])
def test_git_and_runtime_guards(campaign, monkeypatch, drift):
    def dirty():
        raise ValueError("dirty working tree")

    if drift == "dirty":
        monkeypatch.setattr(runner, "_git_clean_head", dirty)
    elif drift == "lean":
        monkeypatch.setattr(runner.lean_preflight, "preflight", lambda: {})
    else:
        monkeypatch.setattr(client, "validate_cli_pin", lambda *a, **kw: {})
    with pytest.raises(ValueError):
        run_live()
    assert not campaign


def test_live_requires_unaliased_canonical_paths(campaign, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(cont.CONT_DIR, target_is_directory=True)
    parent_alias = tmp_path / "parent-alias"
    parent_alias.symlink_to(cont.PARENT_DIR, target_is_directory=True)
    for out, parent in [(tmp_path / "other", cont.PARENT_DIR), (alias, cont.PARENT_DIR),
                        (cont.CONT_DIR, parent_alias)]:
        with pytest.raises(ValueError):
            cont.run(out, parent_dir=parent, mode="live", approved_commit=APPROVED)
    assert not campaign


def test_live_writer_locks(campaign):
    for lock in (runner._live_account_lock("zl701465"), runner._locked(cont.PARENT_DIR),
                 runner._locked(cont.CONT_DIR)):
        with lock, pytest.raises(BlockingIOError):
            run_live()
    assert not campaign


def test_real_frozen_parent_read_only(monkeypatch):
    parent = cont.PARENT_DIR
    if not parent.is_dir():
        pytest.skip("Frozen Stage A run absent")
    monkeypatch.setattr(cp, "save", forbidden)
    monkeypatch.setattr(cp, "write_json", forbidden)
    monkeypatch.setattr(lean, "verify_proof", forbidden)
    monkeypatch.setattr(runner, "_request", forbidden)
    before = {p.name: (p.stat().st_ino, p.stat().st_mtime_ns) for p in parent.iterdir()}
    assert snapshot(parent) == cont.PARENT_SNAPSHOT_SHA256
    protocol, records, pending = cont._verify_parent(parent)
    assert protocol["protocol_sha256"] == cont.PARENT_PROTOCOL_SHA256
    assert len(records) == 30 and sum(len(r["attempts"]) for r in records) == 52
    assert (pending["theorem_id"], pending["arm"], pending["turn"], pending["ordinal"]) == (
        "exercise_18_4", "01", 1, 53)
    assert "response" not in pending
    assert before == {p.name: (p.stat().st_ino, p.stat().st_mtime_ns) for p in parent.iterdir()}
    assert snapshot(parent) == cont.PARENT_SNAPSHOT_SHA256


def registry():
    return runner._read(cont.CONT_REGISTRY_PATH)


def pending():
    return runner._read(cont.CONT_DIR / "pending.json")


def test_exact_dispatch_order_debits_and_combined_report(campaign, monkeypatch):
    rows = panels.load_panel("a")
    jobs = [(f"{i:03d}-{arm}.json", row, arm)
            for i, row in enumerate(rows, 1) for arm in row["order"]]
    account = runner._LIVE_ACCOUNT_DIR / "live_registry.json"
    original = account.read_bytes(), account.stat().st_mtime_ns
    respond = client.live_response

    def checked(text, **kwargs):
        n = len(campaign)
        _, row, arm = jobs[31 + n]
        key, entry = pending(), registry()
        assert entry["new_dispatched_calls"] == n + 1
        assert entry["new_committed_calls"] == n and entry["new_quarantined_calls"] == 0
        assert entry["status"] == "in_progress" and entry["cursor_sha256"] == key["previous"]
        assert (key["theorem_id"], key["arm"], key["turn"], key["ordinal"]) == (
            row["id"], arm, 1, 54 + n)
        assert "response" not in key
        assert text == runner.prompt(row, "a", arm, [])
        assert kwargs == dict(model=client.AB_MODEL, effort=client.AB_EFFORT, timeout=client.TIMEOUT)
        if n == 0:
            assert key["previous"] == entry["protocol_sha256"]
            for lock in (runner._live_account_lock(), runner._locked(cont.PARENT_DIR),
                         runner._locked(cont.CONT_DIR)):
                with pytest.raises(BlockingIOError), lock:
                    pytest.fail("Writer lock was released")
        return respond(text, **kwargs)

    monkeypatch.setattr(client, "live_response", checked)
    clock = iter([1., 4.25])
    monkeypatch.setattr(runner, "monotonic", lambda: next(clock, 5.))
    report = run_live()
    assert len(campaign) == 97 and jobs[31][0] == "008-10.json"
    out = cont.CONT_DIR
    assert {p.name for p in out.glob("[0-9]*.json")} == {name for name, *_ in jobs[31:]}
    assert not (out / "pending.json").exists()
    assert runner._read(out / "cursor.json")["count"] == 150
    assert report == json.loads((out / "summary.json").read_text())
    entry = registry()
    assert entry["new_dispatched_calls"] == entry["new_committed_calls"] == 97
    assert entry["status"] == "completed" and entry["new_quarantined_calls"] == 0
    assert entry["carried_dispatched"] == 53 and entry["max_new_calls"] == 459
    protocol = runner._read(out / "protocol.json")
    assert protocol.pop("index_prep_sec") == 3.25
    assert protocol.pop("protocol_sha256") == entry["protocol_sha256"] == cp.digest(protocol)
    assert protocol["approved_commit"] == APPROVED and protocol["parent_snapshot_sha256"] == snapshot(
        cont.PARENT_DIR)
    assert (account.read_bytes(), account.stat().st_mtime_ns) == original

    intact = [runner._read((cont.PARENT_DIR if i < 28 else out) / name)
              for i, (name, _, _) in enumerate(jobs) if i < 28 or i >= 32]
    assert report["complete_problem_ids"] == [r["id"] for r in rows if r != rows[7]]
    assert report["incomplete_problem_ids"] == ["exercise_18_4"]
    assert report["complete_paired"] == metrics.summarize(
        intact, stage="a", arms=panels.ARMS, index_prep_sec=5.75)
    observed = report["observed_all_completed_cells"]
    assert {a: v["n"] for a, v in observed.items()} == {
        "00": 32, "10": 32, "01": 31, "11": 32, "Stop-at-2": 32}
    assert observed["Stop-at-2"]["proved"] == 32
    assert sum(observed[a]["calls"] for a in panels.ARMS) == 149
    assert report["accounting"] == dict(
        completed_calls=149, fragment_calls=0, lost_pending_calls=1, total_dispatched_calls=150,
        carried_dispatched=53, new_dispatched_calls=97, parent_index_prep_sec=2.5,
        cont_index_prep_sec=3.25, total_index_prep_sec=5.75, uninterrupted_timing=False,
        timing_scope="Observed active segments only. Excludes pending charges, setup, replay "
                     "and abandoned work. Fragment not in complete scores.")
    gap, = report["quarantined"]
    assert (gap["file"], gap["ordinal"], gap["fragment_calls"], gap["lost_pending_calls"]) == (
        "008-01.json", 53, 0, 1)
    bounds = report["sensitivity_bounds_32"]
    assert bounds["problems"] == 32 and bounds["scenarios"] == 2
    assert bounds["rates"]["01"] == dict(proved=[31/32, 1], certified_refuted=[0, 0])
    assert bounds["contrasts"]["01 vs 00"] == dict(
        proved=dict(wins=[0, 0], losses=[0, 1], mean_delta=[-1/32, 0]),
        certified_refuted=dict(wins=[0, 0], losses=[0, 0], mean_delta=[0, 0]))
    assert bounds["contrasts"]["11 vs Stop-at-2"] == dict(
        proved=dict(wins=[0, 0], losses=[0, 0], mean_delta=[0, 0]),
        certified_refuted=dict(wins=[0, 0], losses=[0, 0], mean_delta=[0, 0]))
    monkeypatch.setattr(runner, "_request", forbidden)
    with pytest.raises(ValueError, match="already completed"):
        run_live()


def test_fragment_quarantined_once_then_resume(campaign, monkeypatch):
    # Interrupt just before dispatch of the next cell, leaving a durable fragment.
    def respond(text, **kwargs):
        campaign.append(text)
        if len(campaign) == 1:
            return reply("skip")
        if len(campaign) == 2:
            raise TimeoutError("Codex CLI turn timed out")
        return reply()

    monkeypatch.setattr(client, "live_response", respond)
    monkeypatch.setattr(lean, "verify_proof", lambda h, s, body: failed() if body == "skip" else good())
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_git_clean_head", lambda: APPROVED if len(campaign) < 2 else "d" * 40)
        with pytest.raises(ValueError, match="approved commit"):
            run_live()
    assert len(campaign) == registry()["new_dispatched_calls"] == 2
    assert registry()["new_committed_calls"] == registry()["new_quarantined_calls"] == 1
    path = cont.CONT_DIR / "008-10.json"
    record = runner._read(path)
    assert record["status"] == "quarantined_transport_fault" and len(record["attempts"]) == 1
    assert record["quarantine"] == dict(turn=2, ordinal=55, debited_calls=1,
                                        prompt_sha256=sha256(campaign[1].encode()).hexdigest(),
                                        error="Codex CLI turn timed out")
    before = path.stat().st_mtime_ns
    assert not (cont.CONT_DIR / "pending.json").exists()
    assert runner._read(cont.CONT_DIR / "cursor.json")["count"] == 55
    report = run_live()
    assert path.stat().st_mtime_ns == before
    assert len(campaign) == 98 and registry()["new_committed_calls"] == 97
    assert report["complete_paired"]["problems"] == 31
    assert report["observed_all_completed_cells"]["10"]["n"] == 31
    assert [q["fragment_calls"] for q in report["quarantined"]] == [0, 1]
    a = report["accounting"]
    assert (a["completed_calls"], a["fragment_calls"], a["lost_pending_calls"]) == (148, 1, 2)
    assert a["total_dispatched_calls"] == 151
    bounds = report["sensitivity_bounds_32"]
    # Both 008-01 and 008-10 are on a proved theorem (008-00/008-11 proved) -> 2 * 2 = 4 feasible scenarios.
    assert bounds["scenarios"] == 4
    assert bounds["rates"]["10"]["certified_refuted"] == [0, 0]
    assert bounds["rates"]["01"]["certified_refuted"] == [0, 0]
    assert bounds["contrasts"]["11 vs 10"] == dict(
        proved=dict(wins=[0, 1], losses=[0, 0], mean_delta=[0, 1/32]),
        certified_refuted=dict(wins=[0, 0], losses=[0, 0], mean_delta=[0, 0]))
    assert "11 vs Stop-at-2" in bounds["contrasts"]
    assert "Stop-at-2" in bounds["rates"]


def test_multiple_gaps_paired_bounds_and_truncated_baseline(campaign, monkeypatch):
    # Row 9 is a false theorem: 10 fails all 4 turns, 01 certifies refutation, 11 and 00 are quarantined.
    def respond(text, **kwargs):
        key = pending()
        cell = key["theorem_id"], key["arm"]
        if cell in {(rows[8]["id"], "11"), (rows[8]["id"], "00")}:
            raise TimeoutError("Codex CLI turn timed out")
        if cell == (rows[8]["id"], "01"):
            return reply("```lean-refute\ntrivial\n```")
        if cell == (rows[8]["id"], "10"):
            return reply("skip")
        if cell == (rows[9]["id"], "00") and key["turn"] <= 2:
            return reply("skip")
        return reply()

    rows = panels.load_panel("a")
    monkeypatch.setattr(client, "live_response", respond)
    monkeypatch.setattr(lean, "verify_proof", lambda h, s, b: good() if b == "trivial" else failed())
    monkeypatch.setattr(scope, "verify_whole_refutation", lambda *a, **kw: scope.CertificateResult(
        True, scope.DecisionKind.WHOLE_THEOREM_REFUTED, "TERMINATE_THEOREM_REFUTED", checks=1,
        certificate_source="kernel_certified", status="kernel_certified",
        ledger=(dict(mode="whole", elapsed_sec=0., status="kernel_certified"),)))
    report = run_live()
    assert report["incomplete_problem_ids"] == [r["id"] for r in rows[7:9]]
    assert report["complete_paired"]["problems"] == 30
    observed = report["observed_all_completed_cells"]
    assert observed["00"]["proved"] == observed["Stop-at-2"]["n"] == 31
    assert observed["Stop-at-2"]["proved"] == 30 and observed["01"]["certified_refuted"] == 1
    bounds = report["sensitivity_bounds_32"]
    # Row 8 (proved siblings): 01 in {(0,0),(1,0)} -> 2.
    # Row 9 (refuted sibling 01): 00 in {((0,0),(0,0))} -> 1; 11 in {(0,0),(0,1)} -> 2. Total = 4.
    assert bounds["scenarios"] == 4
    assert bounds["rates"] == {
        "00": dict(proved=[31/32, 31/32], certified_refuted=[0, 0]),
        "10": dict(proved=[31/32, 31/32], certified_refuted=[0, 0]),
        "01": dict(proved=[30/32, 31/32], certified_refuted=[1/32, 1/32]),
        "11": dict(proved=[31/32, 31/32], certified_refuted=[0, 1/32]),
        "Stop-at-2": dict(proved=[30/32, 30/32], certified_refuted=[0, 0])}
    up = dict(wins=[0, 1], losses=[0, 0], mean_delta=[0, 1/32])
    zero = dict(wins=[0, 0], losses=[0, 0], mean_delta=[0, 0])
    assert bounds["contrasts"] == {
        "11 vs 10": dict(proved=zero, certified_refuted=up),
        "11 vs 00": dict(proved=zero, certified_refuted=up),
        "10 vs 00": dict(proved=zero, certified_refuted=zero),
        "01 vs 00": dict(proved=dict(wins=[0, 0], losses=[0, 1], mean_delta=[-1/32, 0]),
                         certified_refuted=dict(wins=[1, 1], losses=[0, 0], mean_delta=[1/32, 1/32])),
        "11 vs Stop-at-2": dict(proved=dict(wins=[1, 1], losses=[0, 0], mean_delta=[1/32, 1/32]),
                                certified_refuted=up)}


def test_readonly_parent_lock_does_not_create_missing_lock_and_locks_readonly(tmp_path):
    parent = tmp_path / "ro_parent"
    parent.mkdir()
    with pytest.raises(ValueError, match="run.lock"):
        with cont._readonly_parent_lock(parent):
            pass
    assert not (parent / "run.lock").exists()
    lock_file = parent / "run.lock"
    lock_file.write_text("", encoding="utf-8")
    lock_file.chmod(0o444)
    parent.chmod(0o555)
    try:
        with cont._readonly_parent_lock(parent):
            with pytest.raises(BlockingIOError):
                with cont._readonly_parent_lock(parent):
                    pass
    finally:
        parent.chmod(0o755)
        lock_file.chmod(0o644)


@pytest.mark.parametrize("failures", [{1, 2}, {1, 3, 5, 7, 9}])
def test_circuit_breaker_persists_across_restart(campaign, monkeypatch, failures):
    def respond(text, **kwargs):
        campaign.append(text)
        if len(campaign) in failures:
            raise TimeoutError("Codex CLI turn timed out")
        return reply()

    monkeypatch.setattr(client, "live_response", respond)
    with monkeypatch.context() as patch:
        patch.setattr(runner, "_git_clean_head", lambda: "f" * 40 if campaign else APPROVED)
        with pytest.raises(ValueError, match="approved commit"):
            run_live()
    assert registry()["new_quarantined_calls"] == 1
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Stage A continuation halted by transport-fault circuit breaker"):
            run_live()
        assert len(campaign) == registry()["new_dispatched_calls"] == max(failures)
        assert registry()["new_quarantined_calls"] == len(failures)
        assert registry()["new_committed_calls"] == len(campaign) - len(failures)
        assert runner._read(cont.CONT_DIR / "cursor.json")["count"] == 53 + len(campaign)
        assert not (cont.CONT_DIR / "pending.json").exists()
        assert not (cont.CONT_DIR / "summary.json").exists()


@pytest.mark.parametrize("error", ["Router declined for insufficient free headroom",
                                   "Pinned account is unavailable", "CLI did not confirm routing",
                                   "Routed Codex CLI exited with status 1"])
def test_fatal_transport_errors_leave_bare_debit(campaign, monkeypatch, error):
    def respond(text, **kwargs):
        campaign.append(text)
        raise RuntimeError(error)

    monkeypatch.setattr(client, "live_response", respond)
    with pytest.raises(RuntimeError, match=error):
        run_live()
    assert pending()["ordinal"] == 54 and "response" not in pending()
    assert not (cont.CONT_DIR / "008-10.json").exists()
    assert not (cont.CONT_DIR / "cursor.json").exists()
    with pytest.raises(ValueError, match="pending request"):
        run_live()
    assert registry()["new_dispatched_calls"] == len(campaign) == 1
    assert registry()["new_committed_calls"] == registry()["new_quarantined_calls"] == 0


@pytest.mark.parametrize("phase", ["original", "repair", "refute", "vacuity"])
def test_lean_fault_is_never_quarantined_or_retried(campaign, monkeypatch, phase):
    def failure(*args, **kwargs):
        raise RuntimeError("Lean infrastructure failure")

    if phase == "original":
        monkeypatch.setattr(lean, "verify_proof", failure)
    elif phase == "repair":
        monkeypatch.setattr(lean, "verify_proof", lambda *args: failed())
        monkeypatch.setattr(repair, "attempt_local_repair", failure)
    elif phase == "refute":
        # 008-10 proves immediately. 009-01 enters the refutation phase.
        monkeypatch.setattr(lean, "verify_proof", lambda *args: good() if len(campaign) == 1 else failed())
        monkeypatch.setattr(refute, "attempt_whole_refutation", failure)
    else:
        monkeypatch.setattr(scope, "audit_premise_vacuity", failure)
    with pytest.raises(RuntimeError, match="Lean infrastructure"):
        run_live()
    assert pending()["verification_in_progress"] == phase
    with pytest.raises(ValueError, match="Interrupted Lean"):
        run_live()
    assert len(campaign) == registry()["new_dispatched_calls"] == 1 + int(phase == "refute")
    assert registry()["new_quarantined_calls"] == 0


def test_missing_parent_lock_and_protected_mock_paths(campaign):
    lock = cont.PARENT_DIR / "run.lock"
    lock.unlink()
    with pytest.raises(ValueError):
        run_live()
    assert not lock.exists()
    for directory in (cont.PARENT_DIR, cont.PARENT_DIR / "new", cont.CONT_DIR,
                      runner.live_stage_dir("b_diag"), runner._LIVE_ACCOUNT_DIR):
        with pytest.raises(ValueError):
            cont.run(directory)
    assert snapshot(cont.PARENT_DIR) == cont.PARENT_SNAPSHOT_SHA256
    assert not cont.CONT_DIR.exists() and not campaign


@pytest.mark.parametrize("name", ["live_registry.json", "live_cont_registry.json"])
@pytest.mark.parametrize("alias", ["hardlink", "symlink", "bad_digest"])
def test_registry_alias_and_corruption(campaign, tmp_path, name, alias):
    path = runner._LIVE_ACCOUNT_DIR / name
    if alias == "bad_digest":
        cp.write_json(path, dict(receipt_sha256="bad"))
    else:
        target = tmp_path / "copy"
        if path.exists():
            path.rename(target)
        else:
            cp.save(target, {})
        if alias == "hardlink":
            path.hardlink_to(target)
        else:
            path.symlink_to(target)
    with pytest.raises(ValueError):
        run_live()
    assert not campaign


def test_pre_dispatch_budget_and_ordinal_guards(campaign, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(cont, "MAX_NEW_CALLS", 460)
        with pytest.raises(ValueError, match="budget"):
            run_live()
    key = runner._key

    def over_budget(*args):
        text, record = key(*args)
        if record["ordinal"] == 54:
            record["ordinal"] = 513
        return text, record

    monkeypatch.setattr(runner, "_key", over_budget)
    with pytest.raises(ValueError, match="budget"):
        run_live()
    assert registry()["new_dispatched_calls"] == 0
    assert not campaign and not (cont.CONT_DIR / "pending.json").exists()


@pytest.fixture
def interrupted(campaign, monkeypatch):
    save = cp.save

    def crash(path, record):
        save(path, record)
        if path.name == "pending.json" and "response" in record:
            raise RuntimeError("response journaled")

    with monkeypatch.context() as patch:
        patch.setattr(cp, "save", crash)
        with pytest.raises(RuntimeError, match="response journaled"):
            run_live()
    assert registry()["new_dispatched_calls"] == len(campaign) == 1
    return campaign


@pytest.mark.parametrize("field,value", [
    ("approved_commit", "b" * 40), ("protocol_sha256", "e" * 64), ("out_dir", "/other"),
    ("max_new_calls", 460), ("carried_dispatched", 52), ("new_dispatched_calls", 460),
    ("new_dispatched_calls", True), ("new_committed_calls", 1), ("new_quarantined_calls", 1),
    ("status", "unknown"), ("cursor_sha256", "0" * 64)])
def test_continuation_registry_drift(interrupted, field, value):
    entry = dict(registry(), **{field: value})
    cp.save(cont.CONT_REGISTRY_PATH, entry)
    with pytest.raises(ValueError, match="registry"):
        run_live()
    assert registry() == entry and len(interrupted) == 1


@pytest.mark.parametrize("damage", ["protocol_only", "missing_protocol", "missing_registry",
                                    "pending", "cursor", "index", "extra", "protocol_drift"])
def test_stale_directory_and_corrupt_tail(interrupted, damage):
    out = cont.CONT_DIR
    if damage == "protocol_only":
        (out / "pending.json").unlink()
    elif damage == "missing_protocol":
        out.rename(out.with_name("archived"))
    elif damage == "missing_registry":
        cont.CONT_REGISTRY_PATH.unlink()
    elif damage == "pending":
        cp.save(out / "pending.json", dict(pending(), arm="01"))
    elif damage == "cursor":
        cp.save(out / "cursor.json", dict(count=54, sha256="a" * 64))
    elif damage == "index":
        (out / "index_prep.pending").touch()
    elif damage == "extra":
        (out / "008-01.json").touch()
    else:
        cp.save(out / "protocol.json", dict(runner._read(out / "protocol.json"), max_calls=513))
    with pytest.raises(ValueError):
        run_live()
    assert len(interrupted) == 1


def resume_until_next_dispatch(monkeypatch):
    # Permit the verified launch, then stop at the next pre-request Git check.
    with monkeypatch.context() as patch:
        heads = iter([APPROVED, "b" * 40])
        patch.setattr(runner, "_git_clean_head", lambda: next(heads))
        patch.setattr(runner, "_request", forbidden)
        with pytest.raises(ValueError, match="approved commit"):
            run_live()


def test_resume_journaled_response_without_redispatch(interrupted, monkeypatch):
    received = pending()
    resume_until_next_dispatch(monkeypatch)
    attempt, = runner._read(cont.CONT_DIR / "008-10.json")["attempts"]
    runner._match(attempt, received)
    assert registry()["new_dispatched_calls"] == registry()["new_committed_calls"] == 1
    assert not (cont.CONT_DIR / "pending.json").exists() and len(interrupted) == 1


@pytest.mark.parametrize("fault", [False, True])
@pytest.mark.parametrize("boundary", ["cell", "cursor", "unlink"])
def test_interrupted_commit_reconciliation(campaign, monkeypatch, fault, boundary):
    save = cp.save

    def crash(path, record):
        if (boundary == "unlink" and path == cont.CONT_REGISTRY_PATH
                and record["new_committed_calls"] + record["new_quarantined_calls"]):
            assert not (cont.CONT_DIR / "pending.json").exists()
            raise RuntimeError("interrupted commit")
        save(path, record)
        if ((boundary == "cell" and path.name == "008-10.json") or
                (boundary == "cursor" and path.name == "cursor.json")):
            raise RuntimeError("interrupted commit")

    def fail(text, **kwargs):
        campaign.append(text)
        raise TimeoutError("Codex CLI turn timed out")

    with monkeypatch.context() as patch:
        patch.setattr(cp, "save", crash)
        if fault:
            patch.setattr(client, "live_response", fail)
        with pytest.raises(RuntimeError, match="interrupted commit"):
            run_live()
    assert registry()["new_committed_calls"] == registry()["new_quarantined_calls"] == 0
    resume_until_next_dispatch(monkeypatch)
    assert len(campaign) == registry()["new_dispatched_calls"] == 1
    assert registry()["new_committed_calls"] == int(not fault)
    assert registry()["new_quarantined_calls"] == int(fault)
    assert runner._read(cont.CONT_DIR / "cursor.json") == dict(count=54, sha256=registry()["cursor_sha256"])
    assert not (cont.CONT_DIR / "pending.json").exists()


def test_reject_replaced_quarantine_even_with_recomputed_receipt_and_cursor(campaign, monkeypatch):
    def fail(text, **kwargs):
        campaign.append(text)
        raise TimeoutError("Codex CLI turn timed out")

    with monkeypatch.context() as patch:
        patch.setattr(client, "live_response", fail)
        patch.setattr(runner, "_git_clean_head", lambda: APPROVED if not campaign else "b" * 40)
        with pytest.raises(ValueError, match="approved commit"):
            run_live()
    path = cont.CONT_DIR / "008-10.json"
    record = runner._read(path)
    record["quarantine"]["error"] = "changed"
    cp.save(path, record)
    config = runner._read(cont.CONT_DIR / "protocol.json")
    initial = dict(count=53, sha256=config["protocol_sha256"])
    _, key = runner._key(panels.load_panel("a")[7], "10", [], config, initial)
    cp.save(cont.CONT_DIR / "cursor.json", runner._next(dict(key, quarantine=record["quarantine"])))
    with pytest.raises(ValueError, match="Invalid transport quarantine receipt"):
        run_live()
    assert len(campaign) == 1


def test_finish_summary_after_crash_requires_no_index_or_requests(campaign, monkeypatch):
    save = cp.save

    def crash(path, record):
        if path == cont.CONT_REGISTRY_PATH and record["status"] == "completed":
            raise RuntimeError("summary written")
        save(path, record)

    def respond(text, **kwargs):
        campaign.append(text)
        if len(campaign) == 1:
            raise TimeoutError("Codex CLI turn timed out")
        return reply()

    with monkeypatch.context() as patch:
        patch.setattr(cp, "save", crash)
        patch.setattr(client, "live_response", respond)
        with pytest.raises(RuntimeError, match="summary written"):
            run_live()
    assert registry()["status"] == "in_progress" and len(campaign) == 97
    assert registry()["new_quarantined_calls"] == 1
    expected = json.loads((cont.CONT_DIR / "summary.json").read_text())
    monkeypatch.setattr(repair, "index_ready", lambda: False)
    monkeypatch.setattr(repair, "prepare_index", forbidden)
    monkeypatch.setattr(lean, "verify_proof", forbidden)
    monkeypatch.setattr(runner, "_request", forbidden)
    assert run_live() == expected
    assert registry()["status"] == "completed"


def test_mock_replay_and_summary_drift(campaign, tmp_path, monkeypatch):
    out = tmp_path / "offline"
    monkeypatch.setattr(runner, "_git_clean_head", forbidden)
    monkeypatch.setattr(client, "validate_cli_pin", forbidden)
    monkeypatch.setattr(runner.lean_preflight, "preflight", forbidden)
    report = cont.run(out, parent_dir=cont.PARENT_DIR)
    assert not campaign and not cont.CONT_REGISTRY_PATH.exists()
    assert report["mode"] == "mock" and report["accounting"]["new_dispatched_calls"] == 97
    monkeypatch.setattr(runner, "_request", forbidden)
    monkeypatch.setattr(lean, "verify_proof", forbidden)
    assert cont.run(out) == report
    cp.write_json(out / "summary.json", dict(report, mode="live"))
    with pytest.raises(ValueError, match="Changed continuation summary"):
        cont.run(out)


@pytest.mark.parametrize("stderr", [
    "[codex-router] routed to zl701465\nHTTP 401 Unauthorized",
    "[codex-router] routed to zl701465\nYou hit your usage limit (quota exhausted)",
    "Router declined: no account has sufficient free headroom",
])
def test_cli_subprocess_boundary_halts_before_55_on_unclassified_exits(campaign, tmp_path, monkeypatch, stderr):
    import subprocess as sp
    launched = []

    class FakeProc:
        pid = 999999
        returncode = 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def communicate(self, *_args, **_kwargs):
            return "", stderr

    account_home = tmp_path / "zl"
    account_home.mkdir()
    (account_home / "auth.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(client, "_static_gate", lambda: None)
    monkeypatch.setattr(client.cli, "_checked_catalog", lambda *a, **k: {"models": [{}]})
    monkeypatch.setattr(client.cli, "_config_args", lambda *a, **k: [])
    monkeypatch.setattr(client.cli, "_ACCOUNT_HOME", account_home)
    monkeypatch.setattr(client, "live_response", _REAL_LIVE_RESPONSE)

    def fake_popen(*args, **kwargs):
        launched.append(args)
        return FakeProc()

    monkeypatch.setattr(sp, "Popen", fake_popen)
    with pytest.raises(RuntimeError):
        run_live()
    # Must halt immediately on #54 and NEVER dispatch #55.
    assert len(launched) == 1
    assert pending()["ordinal"] == 54 and "response" not in pending()
    assert not (cont.CONT_DIR / "008-10.json").exists()
    assert not (cont.CONT_DIR / "cursor.json").exists()
    assert registry()["new_dispatched_calls"] == 1
    assert registry()["new_committed_calls"] == 0
    assert registry()["new_quarantined_calls"] == 0
    with pytest.raises(ValueError, match="pending request"):
        run_live()
    assert len(launched) == 1


def test_cli_subprocess_boundary_quarantines_genuine_timeout_and_advances(campaign, tmp_path, monkeypatch):
    import subprocess as sp
    launched = []
    stopped = []

    class FakeProc:
        pid = 888888
        returncode = 0

        def __init__(self, idx, cmd):
            self.idx = idx
            self.cmd = cmd

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def communicate(self, *_args, **_kwargs):
            if self.idx == 1:
                raise sp.TimeoutExpired(self.cmd, client.TIMEOUT)
            last = Path(self.cmd[self.cmd.index("--output-last-message") + 1])
            last.write_text("trivial", encoding="utf-8")
            events = [
                dict(type="item.completed", item=dict(type="agent_message", text="trivial")),
                dict(type="turn.completed", usage=dict.fromkeys(client.USAGE_KEYS, 0)),
            ]
            return "\n".join(map(json.dumps, events)), "[codex-router] routed to zl701465 (fixture)"

    account_home = tmp_path / "zl"
    account_home.mkdir()
    (account_home / "auth.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(client, "_static_gate", lambda: None)
    monkeypatch.setattr(client.cli, "_checked_catalog", lambda *a, **k: {"models": [{}]})
    monkeypatch.setattr(client.cli, "_config_args", lambda *a, **k: [])
    monkeypatch.setattr(client.cli, "_ACCOUNT_HOME", account_home)
    monkeypatch.setattr(client, "_stop_group", lambda proc: stopped.append(proc.pid))
    monkeypatch.setattr(client, "live_response", _REAL_LIVE_RESPONSE)

    def fake_popen(cmd, *args, **kwargs):
        launched.append(cmd)
        return FakeProc(len(launched), cmd)

    monkeypatch.setattr(sp, "Popen", fake_popen)
    report = run_live()
    assert len(launched) == 97
    assert stopped == [888888]
    assert registry()["new_dispatched_calls"] == 97
    assert registry()["new_quarantined_calls"] == 1
    assert registry()["new_committed_calls"] == 96
    assert report["accounting"]["lost_pending_calls"] == 2
