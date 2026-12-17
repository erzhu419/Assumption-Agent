"""Single-writer worst-case reservations for bounded verification plans."""

from dataclasses import dataclass, replace
from math import isfinite

from .m14_contracts import AdmissionRecord, AttemptStatus as Status


@dataclass(frozen=True)
class Resources:
    lean_ops: int
    llm_calls: int
    tokens: int
    wall_seconds: float

    def __post_init__(self):
        if (any(type(x) is not int or x < 0 for x in self.vector[:3])
                or not isfinite(self.wall_seconds) or self.wall_seconds < 0):
            raise ValueError("Expected finite nonnegative resource caps")

    @property
    def vector(self):
        return self.lean_ops, self.llm_calls, self.tokens, self.wall_seconds

    def fits(self, available):
        return all(x <= y for x, y in zip(self.vector, available.vector))

    def __sub__(self, other):
        return Resources(*(x - y for x, y in zip(self.vector, other.vector)))

    def __add__(self, other):
        return Resources(*(x + y for x, y in zip(self.vector, other.vector)))


@dataclass(frozen=True)
class ValidationPlan:
    """Each entry is a worst-case op count, including contingent work and controls."""

    checks: tuple[int, ...]
    adapters: tuple[int, ...]
    llm_calls: int
    tokens: int
    wall_seconds: float
    # Fixed public price in Lean operations when the validator is private.
    private_fee_ops: int = 1

    def __post_init__(self):
        for field in ("checks", "adapters"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        if (not self.checks or any(type(n) is not int or n < 1 for n in self.checks + self.adapters)
                or type(self.private_fee_ops) is not int or not 1 <= self.private_fee_ops <= self.caps.lean_ops
                or self.caps.wall_seconds <= 0 or (self.llm_calls and not self.tokens)):
            raise ValueError("Unbounded or empty validation plan")

    @property
    def caps(self):
        return Resources(sum(self.checks + self.adapters), self.llm_calls, self.tokens, self.wall_seconds)


def feasibility(plan, available, remaining_demand):
    if not isfinite(remaining_demand) or remaining_demand < 0:
        raise ValueError("Invalid demand")
    if remaining_demand == 0:
        return Status.DECLINED_PRE_DISPATCH
    if not plan.caps.fits(available):
        return Status.DEFERRED_BUDGET
    return Status.ATTEMPTED


class AdmissionController:
    """An ambiguous attempt retains its entire reservation until reconciled."""

    def __init__(self, budget: Resources):
        self._balance = budget.vector
        self._before_reservation = {}
        self._records = []
        self._dispatched = {}
        self._held = {}

    @property
    def available(self):
        """Expose only spendable public resources. Outstanding debt survives later refunds."""
        return Resources(*(max(0, x) for x in self._balance))

    @property
    def records(self):
        return tuple(self._records)

    def dispatched(self, attempt_id):
        index = self._dispatched.get(attempt_id)
        return self._records[index] if index is not None else None

    def reserve(self, attempt_id, candidate_id, plan: ValidationPlan, remaining_demand):
        if not attempt_id or not candidate_id or attempt_id in self._dispatched:
            raise ValueError("Missing or duplicate attempt identity")
        status = feasibility(plan, self.available, remaining_demand)
        held = Resources(0, 0, 0, 0)
        if status == Status.ATTEMPTED:
            self._before_reservation[attempt_id] = self._balance
            self._dispatched[attempt_id] = len(self._records)
            held = self._held[attempt_id] = plan.caps
            self._balance = tuple(a - b for a, b in zip(self._balance, held.vector))
        record = AdmissionRecord(attempt_id, candidate_id, status, *held.vector)
        # Declines and deferrals remain in the audit log without claiming an ID.
        self._records.append(record)
        return record

    def rollback_reservation(self, attempt_id):
        """Undo only the newest attempt, before any durable record or dispatch."""
        if (self._dispatched.get(attempt_id) != len(self._records) - 1
                or self._records[-1].status != Status.ATTEMPTED):
            raise ValueError("No pending reservation to roll back")
        self._balance = self._before_reservation.pop(attempt_id)
        self._held.pop(attempt_id)
        self._dispatched.pop(attempt_id)
        self._records.pop()

    def unresolved(self, attempt_id):
        if attempt_id not in self._held:
            raise ValueError("No outstanding reservation")
        self._records[self._dispatched[attempt_id]] = replace(
            self.dispatched(attempt_id), status=Status.UNRESOLVED)

    def settle(self, attempt_id, status, used: Resources, realized_cost, evidence_digest):
        if (status not in (Status.REJECTED_WITH_EVIDENCE, Status.ADMITTED)
                or attempt_id not in self._held
                or not evidence_digest or not isfinite(realized_cost) or realized_cost < 0):
            raise ValueError("Missing evidence or invalid settlement")
        overrun = not used.fits(self._held[attempt_id])
        if overrun and status != Status.REJECTED_WITH_EVIDENCE:
            raise ValueError("Reservation overrun cannot be admitted")
        result = replace(self.dispatched(attempt_id), status=Status(status), realized_cost=realized_cost,
                         evidence_digest=evidence_digest, reason="reservation_overrun" if overrun else None)
        # Preserve the actual work in the outcome, saturating only the spendable balance.
        held = self._held.pop(attempt_id)
        self._before_reservation.pop(attempt_id)
        self._balance = tuple(a + b - c for a, b, c in zip(self._balance, held.vector, used.vector))
        self._records[self._dispatched[attempt_id]] = result
        return result

    def install(self, attempt_id):
        record = self.dispatched(attempt_id)
        if record.status != Status.ADMITTED:
            raise ValueError("Installation requires admission")
        result = replace(record, status=Status.INSTALLED)
        self._records[self._dispatched[attempt_id]] = result
        return result
