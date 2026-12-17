"""Single-writer append-only receipts and a single authoritative root.

The mirror covers loss of the worktree on this host. It is not a disk backup.
A prepared bundle without a surviving commit pointer is never a committed epoch.
"""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .m14_contracts import (
    AttemptStatus, JournalConflictError, LiveDispatchDisabledError, QueryObligation, TxState,
    assert_live_llm_allowed,
)

_dispatches = Counter()


def dispatch_snapshot():
    """Account for every entry to the sole transport gate, including denied calls."""
    return dict(requested=_dispatches["requested"], blocked=_dispatches["blocked"],
                experimental_dispatches=_dispatches["requested"] - _dispatches["blocked"])


def live_dispatch(factory, *args, **kwargs):
    _dispatches["requested"] += 1
    try:
        assert_live_llm_allowed()
        raise LiveDispatchDisabledError("M0 has no live client or transport")
    except LiveDispatchDisabledError:
        _dispatches["blocked"] += 1
        raise


def _bytes(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


def digest(value):
    return sha256(_bytes(value)).hexdigest()


def _sync_dir(directory):
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _mkdir(directory):
    if not directory.exists():
        _mkdir(directory.parent)
        directory.mkdir(exist_ok=True)
        _sync_dir(directory.parent)
    if not directory.is_dir():
        raise JournalConflictError("Journal directory unavailable")


def _persist(path, data, *, root=False):
    with NamedTemporaryFile(dir=path.parent, prefix=".stage-", delete=False) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if root:
        os.replace(stream.name, path)
    else:
        os.link(stream.name, path)  # Immutable. Never replace an existing event.
        os.unlink(stream.name)
    _sync_dir(path.parent)


def _read(path):
    try:
        data = path.read_bytes()
        row = json.loads(data)
        if _bytes(row) != data or row["sha256"] != digest(row["record"]):
            raise ValueError
        return row["record"]
    except (ValueError, KeyError, TypeError) as error:
        raise JournalConflictError("Corrupt journal digest") from error


def _sealed(record):
    return _bytes({"record": record, "sha256": digest(record)})


@dataclass(frozen=True)
class Recovery:
    epoch: int
    states: dict[str, TxState]
    outcomes: dict[str, dict]
    bundle: dict | None
    reservations: dict[str, dict]
    deliveries: dict[str, QueryObligation]
    committed_bundles: tuple[dict, ...]


def _root(bundle):
    return dict(epoch=bundle["parent_epoch"] + 1, event_id=bundle["event_id"],
                seq=bundle["seq"], bundle_digest=digest(bundle))


def _filename(row):
    return f"{row['seq']:012d}.{row['kind']}"


def _validate_telemetry(record):
    if not isinstance(record, dict) or type(record.get("event_id")) is not str:
        raise JournalConflictError("Invalid evaluator event")
    elapsed = record.get("evaluator_wall_seconds")
    # Older audit records measured only elapsed time. Preserve their original bytes.
    ops = record.get("evaluator_lean_ops", 0)
    if (type(elapsed) not in (float, int) or not isfinite(elapsed) or elapsed < 0
            or type(ops) is not int or ops < 0):
        raise JournalConflictError("Invalid evaluator telemetry")


def _private_records(directory, reservations):
    ledger = directory / "private-audit"
    files = {}
    if ledger.exists():
        for path in sorted(ledger.iterdir()):
            if path.name.startswith(".stage-"):
                continue
            record = _read(path)
            _validate_telemetry(record)
            event = record["event_id"]
            if event not in reservations or path.name != digest(event) + ".json":
                raise JournalConflictError("Unmatched private audit record")
            files[path.name] = _sealed(record)
    return files


class Journal:
    def __init__(self, primary, *, run_id="m0", mirror=None, hook=None):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
            raise ValueError("Invalid run identity")
        self.primary = Path(primary).resolve()
        archive = Path.home() / ".cache/ha_hegel_b2_bprr_2d_archive" / run_id
        self.mirror = Path(mirror or archive).resolve()
        if (self.primary == self.mirror or self.primary in self.mirror.parents
                or self.mirror in self.primary.parents):
            raise ValueError("Independent journal directories required")
        self.run_id = run_id
        self.hook = hook or (lambda boundary: None)
        self._writing = False
        if self.primary.is_dir() and any(self.primary.iterdir()) and not self.mirror.is_dir():
            raise JournalConflictError("Missing mirror")
        _mkdir(self.mirror)
        _mkdir(self.primary)

    @contextmanager
    def writer(self):
        locks = []
        try:
            for directory in (self.mirror, self.primary):
                if not directory.is_dir():
                    raise JournalConflictError("Missing journal directory")
                fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                locks.append(fd)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise JournalConflictError("Another writer is active") from exc
            self._writing = True
            yield self._recover()
        finally:
            if len(locks) == 2:
                self._writing = False
            for fd in locks:
                os.close(fd)

    def _scan(self, directory):
        rows = []
        for path in sorted(directory.iterdir()):
            if path.name.startswith(".stage-") or path.name in ("root.json", "private-audit"):
                continue
            row = _read(path)
            if (row.get("seq") != len(rows) + 1 or row.get("run_id") != self.run_id
                    or row.get("kind") not in ("reserved", "outcome", "bundle", "cancel", "delivery")
                    or row.get("previous") != (digest(rows[-1]) if rows else None)
                    or _filename(row) != path.name):
                raise JournalConflictError("Sequence, filename or chain mismatch")
            rows.append(row)
        pointer = directory / "root.json"
        root = _read(pointer) if pointer.exists() else None
        if root is not None:
            seq = root.get("seq")
            if (type(seq) is not int or not 1 <= seq <= len(rows)
                    or rows[seq - 1]["kind"] != "bundle" or _bytes(root) != _bytes(_root(rows[seq - 1]))):
                raise JournalConflictError("Root does not identify a validated bundle")
        return rows, root

    def _recover(self):
        p, primary = self._scan(self.primary)
        m, mirror = self._scan(self.mirror)
        if any(digest(a) != digest(b) for a, b in zip(p, m)):
            raise JournalConflictError("Conflicting event sequence")
        if p and not m and len(p) > 1:
            raise JournalConflictError("Lost mirror contents")
        if any(row["kind"] == "delivery" for row in p[len(m):]):
            raise JournalConflictError("Payment missing from authoritative mirror")
        # Only the mirror can advance the commit point. A worktree restoration
        # may have stopped after any verified prefix, including the last row.
        if primary != mirror and (len(p) > len(m) or not mirror
                                  or (primary and primary["seq"] >= mirror["seq"])):
            raise JournalConflictError("Conflicting committed roots")
        rows = p if len(p) >= len(m) else m
        root = mirror
        states, outcomes, reservations, deliveries = {}, {}, {}, {}
        committed = set()
        epoch = 0
        current = None
        for row in rows:
            event, kind = row["event_id"], row["kind"]
            if row["parent_epoch"] != epoch:
                raise JournalConflictError("Stale or conflicting epoch")
            if kind == "delivery":
                query = QueryObligation(**row["payload"]["query"])
                if (current is not None or not epoch or not query.paid or query.query_id in deliveries
                        or event != "delivery-" + digest(query.query_id)):
                    raise JournalConflictError("Invalid or duplicate payment")
                deliveries[query.query_id] = query
            elif kind == "reserved":
                if event in states or current is not None:
                    raise JournalConflictError("Duplicate or overlapping attempts")
                current = event
                states[event] = TxState.UNRESOLVED
                reservations[event] = row["payload"]
            elif event != current:
                raise JournalConflictError("Outcome without matching reservation")
            elif kind == "outcome":
                info = row["payload"]
                if (event in outcomes or info["evidence_digest"] != digest(info["evidence"])
                        or info["status"] not in (AttemptStatus.ADMITTED,
                                                  AttemptStatus.REJECTED_WITH_EVIDENCE)):
                    raise JournalConflictError("Conflicting attempt evidence")
                outcomes[event] = info
                if info["status"] == AttemptStatus.REJECTED_WITH_EVIDENCE:
                    states[event], current = TxState.ABORTED, None
            elif event not in outcomes:
                raise JournalConflictError("Missing terminal accounting")
            elif kind == "cancel":
                states[event], current = TxState.ABORTED, None
            elif kind == "bundle" and (
                    outcomes[event]["evidence"].get("manifest_digest") != digest(row["payload"])
                    or row["payload"]["epoch"] != epoch + 1):
                raise JournalConflictError("Bundle differs from terminal evidence")
            elif (root and row["seq"] <= root["seq"]
                  and not (row["seq"] < len(rows) and rows[row["seq"]]["kind"] == "cancel")):
                epoch += 1
                committed.add(row["seq"])
                states[event], current = TxState.COMMITTED, None
        if epoch != (root or {}).get("epoch", 0) or (primary and primary["seq"] not in committed):
            raise JournalConflictError("Incomplete committed history")
        private = _private_records(self.primary, reservations)
        archive = _private_records(self.mirror, reservations)
        if any(archive.get(name) != data for name, data in private.items()):
            raise JournalConflictError("Conflicting private audit records")
        # A verified missing suffix can be restored without inventing an outcome.
        for directory, local, pointer in ((self.primary, p, primary), (self.mirror, m, mirror)):
            for row in rows[len(local):]:
                _persist(directory / _filename(row), _sealed(row))
                self.hook("restored." + str(row["seq"]))
            if root and root != pointer:
                _persist(directory / "root.json", _sealed(root), root=True)
        for name, data in archive.items():
            if name not in private:
                ledger = self.primary / "private-audit"
                _mkdir(ledger)
                _persist(ledger / name, data)
                self.hook("restored.private-audit")
        self._rows = rows
        self._epoch, self._current = epoch, current
        history = tuple(rows[seq - 1]["payload"] for seq in sorted(committed))
        bundle = history[-1] if history else None
        return Recovery(epoch, states, outcomes, bundle, reservations, deliveries, history)

    def recover(self):
        with self.writer() as state:
            return state

    def _append(self, event, kind, payload):
        if not self._writing:
            raise JournalConflictError("Writer lock required")
        row = dict(seq=len(self._rows) + 1, parent_epoch=self._epoch, run_id=self.run_id,
                   event_id=event, kind=kind, payload=payload,
                   previous=digest(self._rows[-1]) if self._rows else None)
        data = _sealed(row)
        copies = (("primary", self.primary), ("mirror", self.mirror))
        # A delivery is itself a commit point, like root.json. The surviving
        # archive must record it before the worktree can show a payment.
        if kind == "delivery":
            copies = copies[::-1]
            self.hook("before_delivery")
        for label, directory in copies:
            _persist(directory / _filename(row), data)
            self.hook(kind + "." + label)
        self._rows.append(json.loads(data)["record"])
        return self._rows[-1]

    def reserve(self, event, parent_epoch, payload):
        if (not event or self._current is not None or parent_epoch != self._epoch
                or any(r["event_id"] == event for r in self._rows)):
            raise JournalConflictError("Duplicate event, stale epoch or unresolved dispatch")
        self.hook("before_reservation")
        self._append(event, "reserved", payload)
        self._current = event

    def delivery(self, query, epoch, route_id, manifest_digest):
        """The writer holds the same lock from snapshot validation through payment."""
        event = "delivery-" + digest(query.query_id)
        if (not query.paid or self._current is not None or epoch != self._epoch or not epoch
                or any(r["event_id"] == event for r in self._rows)):
            raise JournalConflictError("Duplicate or stale delivery")
        self._append(event, "delivery", dict(query=query.to_dict(), route_id=route_id,
                                               manifest_digest=manifest_digest))

    def private_timing(self, event, elapsed, lean_ops=0):
        """Mirrored evaluator telemetry is excluded from the public work and evidence digests."""
        if not self._writing or event != self._current:
            raise JournalConflictError("Invalid evaluator timing")
        record = dict(event_id=event, evaluator_wall_seconds=elapsed, evaluator_lean_ops=lean_ops)
        _validate_telemetry(record)
        data = _sealed(record)
        for directory in (self.mirror, self.primary):
            ledger = directory / "private-audit"
            _mkdir(ledger)
            _persist(ledger / (digest(event) + ".json"), data)

    def outcome(self, event, accepted, cost, evidence, work):
        if (event != self._current or self._rows[-1]["kind"] != "reserved"
                or not isfinite(cost) or cost < 0 or not evidence):
            raise JournalConflictError("Invalid terminal record")
        status = AttemptStatus.ADMITTED if accepted else AttemptStatus.REJECTED_WITH_EVIDENCE
        payload = dict(status=status, realized_cost=cost, evidence_digest=digest(evidence),
                       evidence=evidence, work=work)
        self._append(event, "outcome", payload)
        if not accepted:
            self._current = None
        return payload

    def commit(self, event, bundle):
        if (self._current != event or self._rows[-1]["kind"] != "outcome"
                or bundle["epoch"] != self._epoch + 1
                or self._rows[-1]["payload"]["evidence"].get("manifest_digest") != digest(bundle)):
            raise JournalConflictError("Unvalidated bundle or stale parent")
        record = self._append(event, "bundle", bundle)
        self.hook("before_root_swap")
        data = _sealed(_root(record))
        for label, directory in (("mirror", self.mirror), ("primary", self.primary)):
            _persist(directory / "root.json", data, root=True)
            self.hook("root." + label)
        self._current = None
        self._epoch += 1

    def reconcile_abort(self, event, *, evidence, cost, work):
        """Operator supplies independently established completion. Never retry an unknown call."""
        with self.writer() as state:
            if not evidence or state.states.get(event) != TxState.UNRESOLVED:
                raise JournalConflictError("No unresolved attempt to reconcile")
            if event not in state.outcomes:
                self.outcome(event, False, cost, evidence, work)
            else:
                if cost != state.outcomes[event]["realized_cost"] or work != state.outcomes[event]["work"]:
                    raise JournalConflictError("Cannot rewrite realized expenditure")
                self._append(event, "cancel", evidence)
