"""Crash boundaries for payment and isolated evaluator receipts."""

import json
import shutil

import pytest

from hegel_machine.cognition.m14_contracts import JournalConflictError, QueryObligation
from hegel_machine.cognition.m14_journal import Journal, digest
from m14_run_g0_manifest import evidence


class Crash(BaseException):
    pass


def interrupt(boundary):
    def hook(point):
        if point == boundary:
            raise Crash
    return hook


def journal(folder, hook=None):
    return Journal(folder / "worktree", mirror=folder / "archive", hook=hook)


@evidence(9, fault=True)
def test_recovered_history_excludes_prepared_and_cancelled_bundles(tmp_path):
    def publish(event, bundle, hook=None):
        log = journal(tmp_path, hook)
        with log.writer() as state:
            log.reserve(event, state.epoch, {})
            log.outcome(event, True, 0, {"manifest_digest": digest(bundle)}, {})
            log.commit(event, bundle)

    first, second = {"epoch": 1, "name": "first"}, {"epoch": 2, "name": "second"}
    publish("first", first)
    with pytest.raises(Crash):
        publish("abandoned", {"epoch": 2, "name": "abandoned"}, interrupt("before_root_swap"))
    log = journal(tmp_path)
    assert log.recover().committed_bundles == (first,)
    log.reconcile_abort("abandoned", evidence={"cancel": True}, cost=0, work={})
    publish("second", second)
    shutil.copytree(log.mirror, tmp_path / "loss/archive")
    for folder in (tmp_path, tmp_path / "loss"):
        state = journal(folder).recover()
        assert state.committed_bundles == (first, second) and state.bundle == second


@pytest.mark.parametrize("boundary,paid,primary_paid", [
    ("before_delivery", False, False),
    ("delivery.mirror", True, False),
    ("delivery.primary", True, True),
])
@evidence(9, fault=True)
def test_delivery_commits_at_mirror(tmp_path, boundary, paid, primary_paid):
    log = journal(tmp_path, interrupt(boundary))
    bundle = {"epoch": 1, "artifacts": [], "routes": []}
    query = QueryObligation("query", "answer", 0, 3, 5, delivery_time=1, paid=True)
    with log.writer():
        log.reserve("initial", 0, {})
        log.outcome("initial", True, 0, {"manifest_digest": digest(bundle)}, {})
        log.commit("initial", bundle)
        with pytest.raises(Crash):
            log.delivery(query, 1, "route", digest(bundle))
    assert bool(list(log.primary.glob("*.delivery"))) == primary_paid
    assert bool(list(log.mirror.glob("*.delivery"))) == paid
    # Fork the archive before either recovery has a chance to repair the worktree.
    shutil.copytree(log.mirror, tmp_path / "loss/archive")
    for folder in (tmp_path, tmp_path / "loss"):
        restored = journal(folder)
        with restored.writer() as state:
            assert state.deliveries == ({"query": query} if paid else {})
            if paid:
                with pytest.raises(JournalConflictError):
                    restored.delivery(query, 1, "route", digest(bundle))
            else:
                restored.delivery(query, 1, "route", digest(bundle))
        assert restored.recover().deliveries == {"query": query}
        assert next(restored.primary.glob("*.delivery")).read_bytes() == next(
            restored.mirror.glob("*.delivery")).read_bytes()


@evidence(9, fault=True)
def test_private_audit_recovery_survives_interruption_and_detects_conflicts(tmp_path):
    log = journal(tmp_path)
    with log.writer():
        for event, seconds, ops in (("first", 1, 9), ("second", 20, 8)):
            log.reserve(event, 0, {})
            log.private_timing(event, seconds, ops)
            log.outcome(event, False, 0, {"rejected": True}, {})
    archive = {path.name: path.read_bytes() for path in (log.mirror / "private-audit").iterdir()}
    assert len(archive) == 2
    public = log.recover()
    shutil.copytree(log.mirror, tmp_path / "loss/archive")
    restart = journal(tmp_path / "loss", interrupt("restored.private-audit"))
    with pytest.raises(Crash):
        restart.recover()
    ledger = restart.primary / "private-audit"
    assert len(list(ledger.iterdir())) == 1
    assert journal(tmp_path / "loss").recover() == public
    assert {path.name: path.read_bytes() for path in ledger.iterdir()} == archive
    # Even an internally checksummed record must agree with its mirror.
    path = ledger / (digest("first") + ".json")
    entry = json.loads(path.read_bytes())
    entry["record"]["evaluator_lean_ops"] += 1
    entry["sha256"] = digest(entry["record"])
    path.write_text(json.dumps(entry, sort_keys=True, separators=(",", ":")))
    with pytest.raises(JournalConflictError, match="Conflicting private audit"):
        journal(tmp_path / "loss").recover()
