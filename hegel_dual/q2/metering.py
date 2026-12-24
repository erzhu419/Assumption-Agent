"""Offline Q2 primitive invoices and paired, pre-dispatch episode accounting."""

from __future__ import annotations

import math
import resource
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import wraps
from threading import RLock
from types import MappingProxyType

from hegel_dual.controls.flat_exact import (
    FlatState, compare_canonical_parity, flat_revoke_dependency, flat_step, flat_update_context,
)
from hegel_dual.core.engine import (
    WORK_UNITS, certified_map, revoke_dependency, step as core_step, update_context,
)
from hegel_dual.core.schema import (
    EPISODE_BUDGET_CAP, ActionTuple, BudgetRecord, CoreState, ObservationRecord, TraceEvent,
)
from hegel_dual.q2.spec import _require_digest, _require_fixture, canonical_sha256


TARIFF_VERSION = "hegel_dual.q2.tariff.v2_8"
PRIMITIVE_TARIFF_V2_8 = MappingProxyType({
    "table_transition": 1, "tuple_inspect": 1, "literal_inspect": 1,
    "clause_propagate": 1, "conflict_analyze": 1, "proof_symbol": 1,
    "map_check": 1, "dep_check": 1, "index_op": 1, "param_op": 1,
    "replay_step": 1, "verifier_call": 1, "translation_op": 1, "cache_op": 1,
    "invalidation_op": 1, "fit_op": 1, "core_action_mirror": 1, "failure_charge": 1,
})
MATCHED_PANEL_CAP = 800_000
MATCHED_PREFIX_CAP = 400_000
STREAM_PANEL_CAP = 200_000
STREAM_PREFIX_CAP = 100_000
COLD_CLIENT_CAP = 50_000
K2_TOTAL_CAP = 300_000
K2_STAGE_CAP = 100_000
PROOF_SYMBOL_CAP = 16_384
WORKER_LIMIT = 1
MEMORY_LIMIT_BYTES = 1 << 30
BLOCK_WALL_CAP_S = 60
ATTEMPT_WALL_CAP_S = 10


class SurroundingBudgetExceededError(RuntimeError):
    """The requested work would overrun this block or one of its parents."""


class ProofSymbolCapExceededError(RuntimeError):
    """The proof would exceed a symbol allowance."""


@dataclass(frozen=True, slots=True)
class PrimitiveDebitEvent:
    seq: int
    phase: str
    op: str
    count: int
    unit_price: int
    units: int
    proof_symbols: int
    detail: str
    cumulative_units: int
    cumulative_symbols: int


@dataclass(frozen=True, slots=True)
class WallComplianceRecord:
    """Compare these separately. No timing or compliance fields go on the semantic wire."""

    block_id: str = field(metadata={"wire": False})
    worker_count: int = field(metadata={"wire": False})
    memory_limit_bytes: int = field(metadata={"wire": False})
    block_wall_cap_s: int = field(metadata={"wire": False})
    attempt_wall_cap_s: int = field(metadata={"wire": False})
    observed_wall_s: float = field(compare=False, metadata={"wire": False})
    compliant: bool = field(metadata={"wire": False})
    peak_rss_bytes: int = field(default=0, compare=False, metadata={"wire": False})
    process_tree_memory_bytes: int = field(default=0, compare=False, metadata={"wire": False})
    record_kind: str = field(default="BLOCK", metadata={"wire": False})
    client_id: str = field(default="", metadata={"wire": False})
    peak_virtual_bytes: int = field(default=0, compare=False, metadata={"wire": False})

    @property
    def attempt(self) -> bool:
        return self.record_kind == "ATTEMPT"

    def verify(self) -> bool:
        limits = (self.worker_count, self.memory_limit_bytes, self.block_wall_cap_s,
                  self.attempt_wall_cap_s)
        cap = ATTEMPT_WALL_CAP_S if self.attempt else BLOCK_WALL_CAP_S
        return (type(self.block_id) is str and bool(self.block_id.strip())
                and all(type(v) is int for v in limits)
                and limits == (WORKER_LIMIT, MEMORY_LIMIT_BYTES, BLOCK_WALL_CAP_S, ATTEMPT_WALL_CAP_S)
                and type(self.record_kind) is str and self.record_kind in ("BLOCK", "ATTEMPT")
                and type(self.client_id) is str
                and (bool(self.client_id.strip()) if self.attempt else self.client_id == "")
                and self.compliant is True
                and type(self.peak_rss_bytes) is int and type(self.process_tree_memory_bytes) is int
                and 0 < self.peak_rss_bytes <= self.process_tree_memory_bytes <= MEMORY_LIMIT_BYTES
                and type(self.peak_virtual_bytes) is int
                and (self.peak_virtual_bytes >= self.peak_rss_bytes or
                     (not sys.platform.startswith("linux") and self.peak_virtual_bytes == 0))
                and type(self.observed_wall_s) in (int, float)
                and math.isfinite(self.observed_wall_s) and 0 <= self.observed_wall_s <= cap)


_worker = RLock()
_monitor = ContextVar("q2_monitor", default=None)
_unscored = ContextVar("q2_unscored", default=False)


@contextmanager
def unscored_work():
    """Enforce nested deadlines, folding development and replay into the enclosing block."""
    token = _unscored.set(True)
    try:
        yield
    finally:
        _unscored.reset(token)


def _memory_peaks(*, closing):
    """Conservative high-water bounds for this worker and its reaped descendants."""
    scale = 1 if sys.platform == "darwin" else 1024
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale
    virtual = 0
    # Both /proc counters retain their maxima. Read them once per completed
    # interval, keeping frequent in-flight deadline checks inexpensive.
    if closing and sys.platform.startswith("linux"):
        with open("/proc/self/status", encoding="ascii") as status:
            for line in status:
                if line.startswith("VmHWM:"):
                    rss = max(rss, int(line.split()[1]) * 1024)
                elif line.startswith("VmPeak:"):
                    virtual = int(line.split()[1]) * 1024
    # VmPeak also includes unbacked reservations (e.g. thread stacks).
    # Record it as the independent upper bound on the worker's RSS.
    return rss, rss + children, virtual


def reconcile_compliance(records: tuple[WallComplianceRecord, ...]) -> dict:
    """Recheck measurements independently of the semantic invoice and its digest."""
    if type(records) is not tuple or not records or any(type(r) is not WallComplianceRecord for r in records):
        raise ValueError("missing resource records")
    attempts = sum(r.attempt for r in records)
    return dict(records=records, block_count=len(records) - attempts,
                attempt_count=attempts, wall_compliance_clean=all(r.verify() for r in records))


class ResourceMonitor:
    """One synchronous worker. Nested attempts retain their enclosing block's deadline."""

    def __init__(self, block_id: str, *, attempt: bool = False, client_id: str | None = None,
                 worker_count: int = WORKER_LIMIT,
                 memory_limit_bytes: int = MEMORY_LIMIT_BYTES, block_wall_cap_s: int = BLOCK_WALL_CAP_S,
                 attempt_wall_cap_s: int = ATTEMPT_WALL_CAP_S):
        limits = (worker_count, memory_limit_bytes, block_wall_cap_s, attempt_wall_cap_s)
        if client_id is None:
            client_id = block_id if attempt else ""
        if (type(block_id) is not str or not block_id.strip() or type(attempt) is not bool
                or type(client_id) is not str or (not client_id.strip() if attempt else client_id != "")
                or any(type(v) is not int for v in limits)
                or limits != (WORKER_LIMIT, MEMORY_LIMIT_BYTES, BLOCK_WALL_CAP_S, ATTEMPT_WALL_CAP_S)):
            raise ValueError("invalid Q2 resource limits")
        self.block_id, self.attempt, self.client_id = block_id, attempt, client_id
        self._records: list[WallComplianceRecord] = []
        self.record: WallComplianceRecord | None = None
        self._token = None

    @property
    def records(self) -> tuple[WallComplianceRecord, ...]:
        return tuple(self._records)

    def __enter__(self):
        if self._token is not None or self.record is not None:
            raise RuntimeError("resource monitor already used")
        if not _worker.acquire(blocking=False):
            raise RuntimeError("Q2 single-worker limit exceeded")
        self._parent = _monitor.get()
        self._start = time.monotonic()
        self._deadline = self._start + (ATTEMPT_WALL_CAP_S if self.attempt else BLOCK_WALL_CAP_S)
        if self._parent is not None:
            self._deadline = min(self._deadline, self._parent._deadline)
        self._token = _monitor.set(self)
        return self

    def _sample(self, *, closing=False):
        now = time.monotonic()
        peak, tree, virtual = _memory_peaks(closing=closing)
        wall_ok = self._start <= now <= self._deadline
        rss_ok = (0 < peak <= tree <= MEMORY_LIMIT_BYTES
                  and (not closing or not sys.platform.startswith("linux") or virtual >= peak))
        if closing:
            self.record = WallComplianceRecord(
                self.block_id, WORKER_LIMIT, MEMORY_LIMIT_BYTES, BLOCK_WALL_CAP_S,
                ATTEMPT_WALL_CAP_S, now - self._start, wall_ok and rss_ok, peak, tree,
                "ATTEMPT" if self.attempt else "BLOCK", self.client_id, virtual)
            self._records.append(self.record)
        if not wall_ok:
            raise TimeoutError(f"Q2 wall cap exceeded in {self.block_id}")
        if not rss_ok:
            raise MemoryError(f"Q2 process tree exceeds memory limit in {self.block_id}")

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self._sample(closing=True)
        finally:
            _monitor.reset(self._token)
            if self._parent is not None and not _unscored.get():
                self._parent._records.extend(self._records)
            _worker.release()

    def summary(self) -> dict:
        if self.record is None:
            raise RuntimeError("resource measurement unfinished")
        return reconcile_compliance(self.records)


def monitored(*, attempt=False):
    """Attach a separate, rechecked compliance report to a fixture result."""
    def decorate(function):
        @wraps(function)
        def measured(*args, **kwargs):
            _require_fixture(kwargs.get("namespace", "fixture"))
            target = args[0] if args else kwargs.get("instance")
            client_id = getattr(target, "instance_id", None) if attempt else None
            with ResourceMonitor(function.__name__, attempt=attempt, client_id=client_id) as monitor:
                result = function(*args, **kwargs)
            report = monitor.summary()
            if not report["wall_compliance_clean"]:
                raise RuntimeError("inconsistent Q2 resource records")
            if "wall_compliance" in result:
                # A matched result can be returned alongside an independently
                # scored stream. Keep each client's attempt on its own panel.
                panel = result["wall_compliance"]["records"]
                if panel != monitor.records[:len(panel)]:
                    raise AssertionError("unbound nested resource records")
                report = reconcile_compliance((*panel, monitor.record))
            return dict(result, wall_compliance=report, wall_compliance_clean=True)
        return measured
    return decorate


def _integer(value: int, minimum: int = 0) -> None:
    if type(value) is not int or not minimum <= value <= (1 << 63) - 1:
        raise ValueError("expected a bounded native integer")


def _labels(phase: str, detail: str) -> None:
    if type(phase) is not str or not phase or type(detail) is not str:
        raise ValueError("invalid debit labels")
    phase.encode("utf-8")
    detail.encode("utf-8")


def _price(op: str, count: int, proof_symbols: int) -> tuple[int, int]:
    if type(op) is not str or op not in PRIMITIVE_TARIFF_V2_8:
        raise ValueError("unknown tariff operation")
    _integer(count, 1)
    _integer(proof_symbols)
    if op == "proof_symbol":
        if proof_symbols and proof_symbols != count:
            raise ValueError("proof_symbol count must match units")
        proof_symbols = count
    return PRIMITIVE_TARIFF_V2_8[op] * count, proof_symbols


class MeteredLedger:
    """Each ancestor receives its own ordered invoice. Compact panels run-length
    encode adjacent inspection units, after each individual cap check."""

    __slots__ = ("_cap_units", "_cap_symbols", "_events", "_parents", "_refused_op",
                 "_paid_probes", "_compact", "_charges")

    def __init__(self, cap_units: int = COLD_CLIENT_CAP, cap_symbols: int = PROOF_SYMBOL_CAP,
                 parent: MeteredLedger | None = None, *, compact: bool = False):
        _integer(cap_units)
        _integer(cap_symbols)
        if type(compact) is not bool or (parent is not None and type(parent) is not MeteredLedger):
            raise ValueError("expected a parent ledger")
        self._cap_units = cap_units
        self._cap_symbols = cap_symbols
        self._parents = () if parent is None else (parent, *parent._parents)
        self._compact = compact if parent is None else parent._compact
        self._charges = 0
        self._events: list[PrimitiveDebitEvent] = []
        self._refused_op: str | None = None
        self._paid_probes = {}

    @property
    def paid_probes(self):
        """Only successful, precharged D2 guard transitions populate this index."""
        return MappingProxyType(self._paid_probes)

    @property
    def parent(self) -> MeteredLedger | None:
        return self._parents[0] if self._parents else None

    @property
    def cap_units(self) -> int:
        return self._cap_units

    @property
    def cap_symbols(self) -> int:
        return self._cap_symbols

    @property
    def events(self) -> tuple[PrimitiveDebitEvent, ...]:
        return tuple(self._events)

    @property
    def refused_op(self) -> str | None:
        return self._refused_op

    @property
    def spent_units(self) -> int:
        return self._events[-1].cumulative_units if self._events else 0

    @property
    def spent_symbols(self) -> int:
        return self._events[-1].cumulative_symbols if self._events else 0

    @property
    def remaining(self) -> int:
        return self.cap_units - self.spent_units

    def _lineage(self):
        return (self, *self._parents)

    @property
    def effective_remaining(self) -> int:
        return min(ledger.remaining for ledger in self._lineage())

    def can_afford(self, op: str, count: int = 1, *, proof_symbols: int = 0) -> bool:
        units, proof_symbols = _price(op, count, proof_symbols)
        return all(units <= ledger.remaining and
                   proof_symbols <= ledger.cap_symbols - ledger.spent_symbols
                   for ledger in self._lineage())

    def charge(self, phase: str, op: str, count: int = 1, *, proof_symbols: int = 0,
               detail: str = "") -> PrimitiveDebitEvent:
        _labels(phase, detail)
        units, proof_symbols = _price(op, count, proof_symbols)
        self._charges += 1
        if self._charges % 256 == 0:
            monitor = _monitor.get()
            if monitor is not None:
                monitor._sample()
        lineage = self._lineage()
        # Check *all* ceilings before appending to any invoice, with symbol denials first.
        if proof_symbols:
            for ledger in lineage:
                if proof_symbols > ledger._cap_symbols - ledger.spent_symbols:
                    self._refused_op = ledger._refused_op = op
                    raise ProofSymbolCapExceededError(op)
        for ledger in lineage:
            if units > ledger._cap_units - ledger.spent_units:
                self._refused_op = ledger._refused_op = op
                raise SurroundingBudgetExceededError(op)
        merge = (self._compact and not detail and not proof_symbols
                 and op in ("literal_inspect", "tuple_inspect", "conflict_analyze", "table_transition"))
        price = PRIMITIVE_TARIFF_V2_8[op]
        for ledger in lineage:
            rows = ledger._events
            prev = rows[-1] if rows else None
            total = units + (prev.cumulative_units if prev else 0)
            symbols = proof_symbols + (prev.cumulative_symbols if prev else 0)
            merge = (merge and prev is not None and prev.phase == phase and prev.op == op
                     and not prev.detail and not prev.proof_symbols)
            if merge:
                rows[-1] = PrimitiveDebitEvent(prev.seq, phase, op, prev.count + count, price,
                                               prev.units + units, 0, "", total, symbols)
            else:
                rows.append(PrimitiveDebitEvent(len(rows), phase, op, count, price, units,
                                                 proof_symbols, detail, total, symbols))
        return self._events[-1]


class FlatSurroundingLedger:
    """Flat-Exact accounting with independent counters, tariff application and cap checks."""

    __slots__ = ("_cap_units", "_cap_symbols", "_parents", "_units", "_symbols", "_events",
                 "_refused_op", "_paid_probes", "_compact", "_charges")

    def __init__(self, cap_units: int = COLD_CLIENT_CAP, cap_symbols: int = PROOF_SYMBOL_CAP,
                 parent: FlatSurroundingLedger | None = None, *, compact: bool = False):
        _integer(cap_units)
        _integer(cap_symbols)
        if (type(compact) is not bool
                or (parent is not None and type(parent) is not FlatSurroundingLedger)):
            raise ValueError("expected a flat parent ledger")
        self._parents = () if parent is None else (parent, *parent._parents)
        self._compact = compact if parent is None else parent._compact
        self._charges = 0
        self._cap_units, self._cap_symbols = cap_units, cap_symbols
        self._units = self._symbols = 0
        self._events = []
        self._refused_op = None
        self._paid_probes = {}

    @property
    def parent(self):
        return self._parents[0] if self._parents else None

    @property
    def cap_units(self):
        return self._cap_units

    @property
    def cap_symbols(self):
        return self._cap_symbols

    @property
    def spent_units(self):
        return self._units

    @property
    def spent_symbols(self):
        return self._symbols

    @property
    def events(self):
        return tuple(self._events)

    @property
    def refused_op(self):
        return self._refused_op

    @property
    def paid_probes(self):
        return MappingProxyType(self._paid_probes)

    @property
    def remaining(self):
        return self._cap_units - self._units

    @property
    def effective_remaining(self):
        return min(p._cap_units - p._units for p in (self, *self._parents))

    @staticmethod
    def _quote(op, count, proof_symbols):
        _integer(count, 1)
        _integer(proof_symbols)
        if type(op) is not str or op not in PRIMITIVE_TARIFF_V2_8:
            raise ValueError("unknown tariff operation")
        if op == "proof_symbol":
            if proof_symbols not in (0, count):
                raise ValueError("proof_symbol count must match units")
            proof_symbols = count
        return count * PRIMITIVE_TARIFF_V2_8[op], proof_symbols

    def can_afford(self, op: str, count: int = 1, *, proof_symbols: int = 0) -> bool:
        cost, symbols = self._quote(op, count, proof_symbols)
        return all(row._units + cost <= row._cap_units and row._symbols + symbols <= row._cap_symbols
                   for row in (self, *self._parents))

    def charge(self, phase: str, op: str, count: int = 1, *, proof_symbols: int = 0,
               detail: str = "") -> PrimitiveDebitEvent:
        _labels(phase, detail)
        cost, symbols = self._quote(op, count, proof_symbols)
        self._charges += 1
        if self._charges % 256 == 0 and (monitor := _monitor.get()) is not None:
            monitor._sample()
        rows = (self, *self._parents)
        over_budget = None
        for row in rows:
            if row._symbols + symbols > row._cap_symbols:
                row._refused_op = self._refused_op = op
                raise ProofSymbolCapExceededError(op)
            if row._units + cost > row._cap_units and over_budget is None:
                over_budget = row
        if over_budget is not None:
            over_budget._refused_op = self._refused_op = op
            raise SurroundingBudgetExceededError(op)
        extend = (self._compact and not detail and not symbols and
                  op in {"literal_inspect", "tuple_inspect", "conflict_analyze", "table_transition"})
        price = PRIMITIVE_TARIFF_V2_8[op]
        for row in rows:
            row._units += cost
            row._symbols += symbols
            extend = extend and bool(row._events)
            if extend:
                last = row._events[-1]
                extend = last.phase == phase and last.op == op and not (last.detail or last.proof_symbols)
            actual = count + last.count if extend else count
            if extend:
                row._events.pop()
            row._events.append(PrimitiveDebitEvent(len(row._events), phase, op, actual, price, actual * price,
                                                   symbols, detail, row._units, row._symbols))
        return self._events[-1]


def reconstruct_and_verify_invoice(events: tuple[PrimitiveDebitEvent, ...], *,
                                   cap_units: int, cap_symbols: int) -> dict:
    """Rebuild both totals solely from the event stream and the frozen tariff."""
    _integer(cap_units)
    _integer(cap_symbols)
    if type(events) is not tuple:
        raise ValueError("expected an immutable event stream")
    units = symbols = 0
    for seq, event in enumerate(events):
        if type(event) is not PrimitiveDebitEvent:
            raise ValueError("invalid debit event")
        _labels(event.phase, event.detail)
        # Each recomputed total is bounded by its 64-bit cap below. Require
        # native integers even where equality alone would accept True or 1.0.
        if (type(event.seq) is not int or type(event.cumulative_units) is not int
                or type(event.cumulative_symbols) is not int or type(event.units) is not int
                or type(event.unit_price) is not int or type(event.count) is not int
                or type(event.proof_symbols) is not int or not 1 <= event.count <= cap_units
                or not 0 <= event.proof_symbols <= cap_symbols):
            raise ValueError("invalid invoice integer")
        if event.seq != seq or type(event.op) is not str or event.op not in PRIMITIVE_TARIFF_V2_8:
            raise ValueError("out-of-order or unknown debit")
        if event.op == "proof_symbol" and event.proof_symbols != event.count:
            raise ValueError("proof_symbol count must match units")
        price = PRIMITIVE_TARIFF_V2_8[event.op]
        debit = event.count * price
        if event.unit_price != price or event.units != debit:
            raise ValueError("incorrect primitive debit")
        units += debit
        symbols += event.proof_symbols
        if (units > cap_units or symbols > cap_symbols or
                (units, symbols) != (event.cumulative_units, event.cumulative_symbols)):
            raise ValueError("incorrect or over-cap running total")
    return dict(tariff_version=TARIFF_VERSION, event_count=len(events),
                spent_units=units, spent_symbols=symbols)


class FitTransitionTracker:
    """Share one enlargement right and a registry of episode IDs across the fit."""

    def __init__(self):
        self._episodes: set[tuple[str, str]] = set()
        self._extension_used = False

    @property
    def extension_used(self) -> bool:
        return self._extension_used

    def _declare(self, kind: str, episode_id: str, extension_used: bool) -> None:
        key = (kind, episode_id)
        if key in self._episodes:
            raise ValueError("cannot retry a declared episode")
        self._episodes.add(key)
        self._extension_used |= extension_used


_flat_only = ContextVar("q2_flat_only", default=False)


@contextmanager
def flat_execution():
    """Run all nested episodes on the independent relational engine."""
    token = _flat_only.set(True)
    try:
        with unscored_work():
            yield
    finally:
        _flat_only.reset(token)


class CoreEpisodeGuard:
    """A predeclared menu or root with identical CoreEngine and Flat-Exact decision tapes."""

    def __init__(self, episode_kind: str, episode_id: str, core_state: CoreState,
                 flat_state: FlatState, tracker: FitTransitionTracker | None = None, *,
                 namespace: str = "fixture", flat_only: bool = False):
        _require_fixture(namespace)
        if (type(episode_kind) is not str or episode_kind not in ("D2_MENU", "COLD_ROOT")
                or type(episode_id) is not str or not episode_id.strip() or type(flat_only) is not bool):
            raise ValueError("invalid episode kind or ID")
        compare_canonical_parity(core_state, flat_state)
        self.flat_only = flat_only or _flat_only.get()
        self.episode_kind, self.episode_id = episode_kind, episode_id
        self.core_state, self.flat_state = core_state, flat_state
        self._menu_consumed = episode_kind == "D2_MENU" and (
            bool(flat_state.probed_slots or flat_state.terminal) or
            any(e.action.op in ("REQUEST_PROBE", "ABSTAIN_OR_STOP") for e in self.trace))
        self.tracker = FitTransitionTracker() if tracker is None else tracker
        self.tracker._declare(episode_kind, episode_id, flat_state.extension_used)

    @property
    def menu_consumed(self) -> bool:
        return self._menu_consumed

    @property
    def trace(self) -> tuple[TraceEvent, ...]:
        return tuple(self.flat_state.log_tbl.values()) if self.flat_only else self.core_state.audit

    @property
    def spent(self) -> int:
        return self.flat_state.budgets_tbl["episode"] if self.flat_only else self.core_state.budget.spent

    def _publish(self, core: CoreState, flat: FlatState) -> None:
        # The frozen comparator checks full canonical JSON before computing mismatch hashes.
        compare_canonical_parity(core, flat)
        self.core_state, self.flat_state = core, flat

    def revoke_dependency(self, dep_id: str) -> None:
        if self.flat_only:
            self.flat_state = flat_revoke_dependency(self.flat_state, dep_id)
            return
        self._publish(revoke_dependency(self.core_state, dep_id),
                      flat_revoke_dependency(self.flat_state, dep_id))

    def update_context(self, ctx_id: str, digest: str) -> None:
        if self.flat_only:
            self.flat_state = flat_update_context(self.flat_state, ctx_id, digest)
            return
        self._publish(update_context(self.core_state, ctx_id, digest),
                      flat_update_context(self.flat_state, ctx_id, digest))

    def _deny_menu(self, action: ActionTuple, rng_token: str) -> TraceEvent:
        # A second request is a surrounding refusal, outside the frozen action
        # tariff. Preserve both histories, even when a prior stop closed them.
        event = TraceEvent(action, rng_token, None, "PROBE_REFUSED", 0, self.spent)
        log = self.flat_state.log_tbl
        flat = replace(self.flat_state, log_tbl={**log, len(log): event})
        if self.flat_only:
            self.flat_state = flat
        else:
            self._publish(replace(self.core_state, audit=(*self.trace, event)), flat)
        return event

    def _step(self, action: ActionTuple, obs: ObservationRecord, rng_token: str, *,
              cost: int, denied: bool, clipped: bool = False) -> TraceEvent:
        core, flat = self.core_state, self.flat_state
        if clipped:
            # Neither frozen stepper accepts a surrounding cap. Give both a local
            # exhausted budget to exercise their own refusal and invalidation paths.
            core = replace(core, budget=BudgetRecord(EPISODE_BUDGET_CAP))
            flat = replace(flat, budgets_tbl={"episode": EPISODE_BUDGET_CAP})
        flat, reference = flat_step(flat, action, obs, rng_token)
        if self.flat_only:
            if (reference.charged != (0 if denied else cost)
                    or (denied and (reference.verdict != "BUDGET_EXHAUSTED"
                                    or reference.observation is not None))):
                raise AssertionError("inconsistent Flat-Exact debit")
            if clipped:
                reference = replace(reference, spent=self.spent)
                flat = replace(flat, budgets_tbl=self.flat_state.budgets_tbl,
                               log_tbl={**flat.log_tbl, len(self.flat_state.log_tbl): reference})
            self.flat_state = flat
            return reference
        core, event = core_step(core, action, obs, rng_token)
        if event != reference or event.charged != (0 if denied else cost):
            raise AssertionError("divergent core, reference or surrounding debit")
        if denied and (event.verdict != "BUDGET_EXHAUSTED" or event.observation is not None):
            raise AssertionError("denied action returned a response")
        if clipped:
            compare_canonical_parity(core, flat)
            # Only the cap was projected. Report actual spend on both independent tapes.
            event = replace(event, spent=self.core_state.budget.spent)
            reference = replace(reference, spent=self.flat_state.budgets_tbl["episode"])
            core = replace(core, budget=self.core_state.budget, audit=(*core.audit[:-1], event))
            flat = replace(flat, budgets_tbl=self.flat_state.budgets_tbl,
                           log_tbl={**flat.log_tbl, len(self.flat_state.log_tbl): reference})
        self._publish(core, flat)
        return event

    def dispatch(self, action: ActionTuple, evaluator_fn: Callable[[ActionTuple], ObservationRecord],
                 rng_token: str, *, surrounding: MeteredLedger | FlatSurroundingLedger | None = None,
                 phase: str = "episode",
                 probe_binding: tuple[str, str, bool] | None = None) -> tuple[TraceEvent, bool]:
        if self.episode_kind == "D2_MENU":
            if action.op == "REQUEST_PROBE" and self.menu_consumed:
                return self._deny_menu(action, rng_token), False
            if action.op in ("REQUEST_PROBE", "ABSTAIN_OR_STOP"):
                self._menu_consumed = True
        if probe_binding is not None:
            if (self.episode_kind != "D2_MENU" or action.op != "REQUEST_PROBE"
                    or type(surrounding) not in (MeteredLedger, FlatSurroundingLedger)
                    or type(probe_binding) is not tuple or len(probe_binding) != 3
                    or type(probe_binding[2]) is not bool):
                raise ValueError("invalid D2 purchase binding")
            _require_digest(probe_binding[0])
            _require_digest(probe_binding[1])
        if (self.flat_state if self.flat_only else self.core_state).terminal:
            raise ValueError("episode already closed")
        if self.flat_only:
            # Obtain a quote on immutable rows without contacting the evaluator.
            # This recomputes any live-map discount using only Flat-Exact joins.
            _, quote = flat_step(self.flat_state, action, ObservationRecord(), rng_token)
            cost, core_ok = quote.charged, quote.verdict != "BUDGET_EXHAUSTED"
        else:
            cost = 1 if certified_map(self.core_state, action) else WORK_UNITS[action.op]
            core_ok = self.spent + cost <= EPISODE_BUDGET_CAP
        outer_ok = not cost or surrounding is None or surrounding.can_afford("core_action_mirror", cost)
        if not core_ok or not outer_ok:
            return self._step(action, ObservationRecord(), rng_token, cost=cost,
                              denied=True, clipped=core_ok), False

        if cost and surrounding is not None:
            debit = surrounding.charge(phase, "core_action_mirror", cost, detail=action.op)
            if probe_binding is not None and (debit is None or debit.units != 2):
                raise AssertionError("missing paid probe debit")
        if self.episode_kind == "D2_MENU" and action.op == "ABSTAIN_OR_STOP":
            return self._step(action, ObservationRecord(), rng_token, cost=cost, denied=False), False
        if action.op == "EXTEND_ONCE":
            if self.tracker.extension_used:
                # Project the spent fit right into both engines. The frozen repeated
                # attempt still costs four units, but buys no second evaluator reply.
                flat = replace(self.flat_state, extension_used=True)
                if self.flat_only:
                    self.flat_state = flat
                else:
                    self._publish(replace(self.core_state, extension_used=True), flat)
                return self._step(action, ObservationRecord(), rng_token,
                                  cost=cost, denied=False), False
            self.tracker._extension_used = True
        try:
            observation = evaluator_fn(action)
            if not isinstance(observation, ObservationRecord):
                raise TypeError("expected ObservationRecord")
        except Exception:
            # An in-budget failure consumes its actual work in both engines and the invoice.
            self._step(action, ObservationRecord(outcome="UNAVAILABLE"), rng_token,
                       cost=cost, denied=False)
            raise
        event = self._step(action, observation, rng_token, cost=cost, denied=False)
        if (probe_binding is not None and event.charged == 2 and event.verdict == "UNKNOWN"
                and observation.outcome == "OK" and observation.probe_slot == action.probe_slot):
            key = canonical_sha256(event)
            if key in surrounding._paid_probes:
                raise ValueError("duplicate probe purchase")
            surrounding._paid_probes[key] = (self.episode_id, *probe_binding)
        return event, True
