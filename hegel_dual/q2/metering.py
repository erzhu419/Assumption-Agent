"""Offline Q2 primitive invoices and paired, pre-dispatch episode accounting."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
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
from hegel_dual.q2.spec import _require_fixture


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
    observed_wall_s: float = field(metadata={"wire": False})
    compliant: bool = field(metadata={"wire": False})


def _integer(value: int, minimum: int = 0) -> None:
    if type(value) is not int or not minimum <= value <= (1 << 63) - 1:
        raise ValueError("expected a bounded native integer")


def _labels(phase: str, detail: str) -> None:
    if type(phase) is not str or not phase or type(detail) is not str:
        raise ValueError("invalid debit labels")
    phase.encode("utf-8")
    detail.encode("utf-8")


def _price(op: str, count: int, proof_symbols: int) -> int:
    if type(op) is not str or op not in PRIMITIVE_TARIFF_V2_8:
        raise ValueError("unknown tariff operation")
    _integer(count, 1)
    _integer(proof_symbols)
    return PRIMITIVE_TARIFF_V2_8[op] * count


class MeteredLedger:
    """Append-only, single-worker accounting. Each ancestor receives its own ordered event."""

    __slots__ = ("_cap_units", "_cap_symbols", "_events", "_parent", "_refused_op")

    def __init__(self, cap_units: int = COLD_CLIENT_CAP, cap_symbols: int = PROOF_SYMBOL_CAP,
                 parent: MeteredLedger | None = None):
        _integer(cap_units)
        _integer(cap_symbols)
        if parent is not None and type(parent) is not MeteredLedger:
            raise ValueError("expected a parent ledger")
        self._cap_units = cap_units
        self._cap_symbols = cap_symbols
        self._parent = parent
        self._events: list[PrimitiveDebitEvent] = []
        self._refused_op: str | None = None

    @property
    def parent(self) -> MeteredLedger | None:
        return self._parent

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
        ledger = self
        while ledger is not None:
            yield ledger
            ledger = ledger.parent

    @property
    def effective_remaining(self) -> int:
        return min(ledger.remaining for ledger in self._lineage())

    def can_afford(self, op: str, count: int = 1, *, proof_symbols: int = 0) -> bool:
        units = _price(op, count, proof_symbols)
        return all(units <= ledger.remaining and
                   proof_symbols <= ledger.cap_symbols - ledger.spent_symbols
                   for ledger in self._lineage())

    def charge(self, phase: str, op: str, count: int = 1, *, proof_symbols: int = 0,
               detail: str = "") -> PrimitiveDebitEvent:
        _labels(phase, detail)
        units = _price(op, count, proof_symbols)
        lineage = tuple(self._lineage())
        # Check *all* ceilings before appending to any invoice, with symbol denials first.
        for ledger in lineage:
            if proof_symbols > ledger.cap_symbols - ledger.spent_symbols:
                self._refused_op = ledger._refused_op = op
                raise ProofSymbolCapExceededError(op)
        for ledger in lineage:
            if units > ledger.remaining:
                self._refused_op = ledger._refused_op = op
                raise SurroundingBudgetExceededError(op)
        for ledger in lineage:
            ledger._events.append(PrimitiveDebitEvent(
                len(ledger._events), phase, op, count, PRIMITIVE_TARIFF_V2_8[op], units,
                proof_symbols, detail, ledger.spent_units + units, ledger.spent_symbols + proof_symbols,
            ))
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
        for value in (event.seq, event.proof_symbols, event.cumulative_units, event.cumulative_symbols):
            _integer(value)
        for value in (event.count, event.unit_price, event.units):
            _integer(value, 1)
        if event.seq != seq or type(event.op) is not str or event.op not in PRIMITIVE_TARIFF_V2_8:
            raise ValueError("out-of-order or unknown debit")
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


class CoreEpisodeGuard:
    """A predeclared menu or root with identical CoreEngine and Flat-Exact decision tapes."""

    def __init__(self, episode_kind: str, episode_id: str, core_state: CoreState,
                 flat_state: FlatState, tracker: FitTransitionTracker | None = None, *,
                 namespace: str = "fixture"):
        _require_fixture(namespace)
        if (type(episode_kind) is not str or episode_kind not in ("D2_MENU", "COLD_ROOT")
                or type(episode_id) is not str or not episode_id.strip()):
            raise ValueError("invalid episode kind or ID")
        compare_canonical_parity(core_state, flat_state)
        self.episode_kind, self.episode_id = episode_kind, episode_id
        self.core_state, self.flat_state = core_state, flat_state
        self.tracker = FitTransitionTracker() if tracker is None else tracker
        self.tracker._declare(episode_kind, episode_id, core_state.extension_used)

    def _publish(self, core: CoreState, flat: FlatState) -> None:
        # The frozen comparator checks full canonical JSON before computing mismatch hashes.
        compare_canonical_parity(core, flat)
        self.core_state, self.flat_state = core, flat

    def revoke_dependency(self, dep_id: str) -> None:
        self._publish(revoke_dependency(self.core_state, dep_id),
                      flat_revoke_dependency(self.flat_state, dep_id))

    def update_context(self, ctx_id: str, digest: str) -> None:
        self._publish(update_context(self.core_state, ctx_id, digest),
                      flat_update_context(self.flat_state, ctx_id, digest))

    def _step(self, action: ActionTuple, obs: ObservationRecord, rng_token: str, *,
              cost: int, denied: bool, clipped: bool = False) -> TraceEvent:
        core, flat = self.core_state, self.flat_state
        if clipped:
            # Neither frozen stepper accepts a surrounding cap. Give both a local
            # exhausted budget to exercise their own refusal and invalidation paths.
            core = replace(core, budget=BudgetRecord(EPISODE_BUDGET_CAP))
            flat = replace(flat, budgets_tbl={"episode": EPISODE_BUDGET_CAP})
        core, event = core_step(core, action, obs, rng_token)
        flat, reference = flat_step(flat, action, obs, rng_token)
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
                 rng_token: str, *, surrounding: MeteredLedger | None = None,
                 phase: str = "episode") -> tuple[TraceEvent, bool]:
        if self.core_state.terminal:
            raise ValueError("episode already closed")
        # certified_map rechecks the entire dependency closure before granting a discount.
        cost = 1 if certified_map(self.core_state, action) else WORK_UNITS[action.op]
        core_ok = self.core_state.budget.spent + cost <= EPISODE_BUDGET_CAP
        outer_ok = not cost or surrounding is None or surrounding.can_afford("core_action_mirror", cost)
        if not core_ok or not outer_ok:
            return self._step(action, ObservationRecord(), rng_token, cost=cost,
                              denied=True, clipped=core_ok), False

        if cost and surrounding is not None:
            surrounding.charge(phase, "core_action_mirror", cost, detail=action.op)
        if action.op == "EXTEND_ONCE":
            if self.tracker.extension_used:
                # Project the spent fit right into both engines. The frozen repeated
                # attempt still costs four units, but buys no second evaluator reply.
                self._publish(replace(self.core_state, extension_used=True),
                              replace(self.flat_state, extension_used=True))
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
        return self._step(action, observation, rng_token, cost=cost, denied=False), True
