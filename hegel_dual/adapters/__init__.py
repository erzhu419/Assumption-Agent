"""Native observations and independent replay on the same response tape."""

from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, field, replace

from ..controls.flat_exact import FlatAllocationLedger, FlatState, compare_canonical_parity, flat_step
from ..core.betting import TestAllocationRegistry
from ..core.engine import WORK_UNITS, step
from ..core.schema import (
    EPISODE_BUDGET_CAP, ActionTuple, BudgetRecord, CoreState, ObservationRecord, TraceEvent,
)


def reference_ledger(registry):
    if registry is None:
        return None
    registry._check_access()
    with registry.lock:
        ledger = FlatAllocationLedger.for_experiment(registry.authority.tape)
        registry.subscribe(ledger.sync)
        return ledger


@dataclass(frozen=True)
class _ProbeBudget:
    """Stage-0 keeps cumulative spend even beyond the fixed M0 episode cap."""

    spent: int
    cap: int = field(metadata={"wire": False})

    @property
    def remaining(self):
        return self.cap - self.spent


def _compare_allocation(bound, ledger, pending, flat_pending):
    # A successful first admission on an M0 restart also changes its head.
    head = bound if pending else bound.authority
    cursors = {j: r.process.n for j, r in {**head.admitted, **pending}.items()}
    if (ledger.alloc_descriptors_tbl != head.descriptors
            or ledger.alloc_consumed_blocks_tbl != head.consumed_blocks
            or ledger.alloc_unavailable_tbl != head.unavailable
            or ledger.alloc_heads_tbl != {j: head.current(j) for j in head.descriptors}
            or {**ledger.alloc_admitted_tbl, **flat_pending} != cursors
            or sum(ledger.alloc_alpha_tbl.values()) != head.alpha_spent):
        raise AssertionError("allocation ledger mismatch")


class PairedExecution:
    """Publish both transitions only after event, state and ledger comparisons."""

    def __init__(self, initial: CoreState, *, cost_plan=None):
        stage0 = (initial.experiment_id or "").startswith("stage0:")
        if stage0:
            if type(initial.allocation) is not TestAllocationRegistry or cost_plan is None:
                raise PermissionError("Stage-0 requires its writer and cost plan")
            initial.allocation._check_access()
            initial = replace(initial, budget=_ProbeBudget(cost_plan.fixed_cost, cost_plan.budget),
                              prior_offered=True)
        elif cost_plan is not None:
            raise ValueError("custom costs require Stage-0")
        self._cost_plan = cost_plan
        flat = FlatState({c.claim_id: c for c in initial.claims},
                         {c.context_id: c for c in initial.contexts},
                         budgets_tbl={"episode": initial.budget.spent},
                         prior_offered=initial.prior_offered,
                         versions_tbl=dict(initial.external_versions),
                         allocation=reference_ledger(initial.allocation),
                         alloc_experiment_id=initial.experiment_id, alloc_token=initial.allocation_token,
                         tests_tbl={row.process.j: row for row in initial.registered_tests})
        self._pair = (initial, flat)
        self.compare()

    @property
    def state(self) -> CoreState:
        return self._pair[0]

    @property
    def flat(self) -> FlatState:
        return self._pair[1]

    # M0 diagnostics independently inject changes into the two projections.
    @state.setter
    def state(self, value: CoreState) -> None:
        if self._cost_plan is not None:
            raise PermissionError("Stage-0 requires paired publication")
        self._pair = (value, self.flat)

    @flat.setter
    def flat(self, value: FlatState) -> None:
        if self._cost_plan is not None:
            raise PermissionError("Stage-0 requires paired publication")
        self._pair = (self.state, value)

    def compare(self, state=None, flat=None) -> None:
        current, tables = self._pair
        compare_canonical_parity(current if state is None else state, tables if flat is None else flat)

    def _core_step(self, action, obs, token, registry):
        plan = self._cost_plan
        if plan is None:
            return step(self.state, action, obs, token, registry=registry)
        if plan.budget == EPISODE_BUDGET_CAP and plan.probe_cost == WORK_UNITS["REQUEST_PROBE"]:
            return step(replace(self.state), action, obs, token, registry=registry)
        # M0 fixes both the cap and price in step(). Project one custom probe
        # into its affordable/exhausted branch and restore actual charges on
        # the candidate. Flat independently prices the full running balance.
        budget = self.state.budget
        fits = budget.remaining >= plan.probe_cost
        local = replace(self.state, budget=BudgetRecord(0 if fits else EPISODE_BUDGET_CAP))
        state, event = step(local, action, obs, token, registry=registry)
        if event.charged != (WORK_UNITS["REQUEST_PROBE"] if fits else 0):
            raise AssertionError("unexpected probe charge")
        charge = plan.probe_cost if fits else 0
        event = replace(event, charged=charge, spent=budget.spent + charge)
        return replace(state, budget=replace(budget, spent=event.spent),
                       audit=(*state.audit[:-1], event)), event

    def commit(self, action: ActionTuple, obs: ObservationRecord, token: str, *,
               registry: TestAllocationRegistry | None = None) -> TraceEvent:
        bound = self.state.allocation
        if bound is not None:
            bound._check_access()
        if type(registry) is TestAllocationRegistry and registry is not bound:
            registry._check_access()
        if self._cost_plan is not None:
            if bound is None or action.op != "REQUEST_PROBE" or registry not in (None, bound):
                raise PermissionError("unbound Stage-0 probe")
            registry = bound
        paired = bound is not None and obs.bet is not None
        with bound.lock if paired else nullcontext():
            tape = registry.tape if type(registry) is TestAllocationRegistry else None
            with ExitStack() as guards:
                if paired:
                    pending = guards.enter_context(bound._stage_admission())
                    flat_pending = guards.enter_context(self.flat.allocation._stage_admission(tape))
                next_state, event = self._core_step(action, obs, token, registry)
                tables = self.flat
                if self._cost_plan is not None:
                    # The row values are frozen, but the relation indexes are mutable.
                    tables = replace(tables, **{k: v.copy() for k, v in vars(tables).items()
                                                if isinstance(v, dict)})
                next_flat, reference = flat_step(tables, action, obs, token, tape=tape, cost_plan=self._cost_plan)
                compare_canonical_parity(event, reference)
                self.compare(next_state, next_flat)
                if paired:
                    _compare_allocation(bound, next_flat.allocation, pending, flat_pending)
                if self._cost_plan is not None:
                    bound._check_access()
                    if obs.bet is not None and event.verdict != obs.bet.status:
                        raise AssertionError("Stage-0 admission failed")
            self._pair = (next_state, next_flat)
            return event
