"""Native observations and independent replay on the same response tape."""

from contextlib import nullcontext
from weakref import WeakKeyDictionary

from ..controls.flat_exact import FlatAllocationLedger, FlatState, compare_canonical_parity, flat_step
from ..core.betting import TestAllocationRegistry
from ..core.engine import step
from ..core.schema import ActionTuple, CoreState, ObservationRecord, TraceEvent

# Retain one independent set of relations for the lifetime of the experiment.
# Two writers with identical public IDs must never resolve to the same tables.
_REFERENCES = WeakKeyDictionary()


def reference_ledger(registry):
    if registry is None:
        return None
    with registry.lock:
        if registry not in _REFERENCES:
            ledger = FlatAllocationLedger(registry.tape, registry.recovered_cursors)
            registry.subscribe(ledger.sync)
            _REFERENCES[registry] = ledger
        return _REFERENCES[registry]


class PairedExecution:
    """Compare both transitions and the two experiment ledgers after each submission."""

    def __init__(self, initial: CoreState):
        self.state = initial
        self.flat = FlatState({c.claim_id: c for c in initial.claims},
                              {c.context_id: c for c in initial.contexts},
                              versions_tbl=dict(initial.external_versions),
                              allocation=reference_ledger(initial.allocation),
                              alloc_experiment_id=initial.experiment_id, alloc_token=initial.allocation_token,
                              tests_tbl={row.process.j: row for row in initial.registered_tests})
        self.compare()

    def compare(self) -> None:
        compare_canonical_parity(self.state, self.flat)

    def commit(self, action: ActionTuple, obs: ObservationRecord, token: str, *,
               registry: TestAllocationRegistry | None = None) -> TraceEvent:
        bound = self.state.allocation
        with bound.lock if bound is not None and obs.bet is not None else nullcontext():
            tape = registry.tape if type(registry) is TestAllocationRegistry else None
            self.state, event = step(self.state, action, obs, token, registry=registry)
            self.flat, reference = flat_step(self.flat, action, obs, token, tape=tape)
            compare_canonical_parity(event, reference)
            self.compare()
            if bound is not None and obs.bet is not None:
                ledger = self.flat.allocation
                if (ledger.alloc_descriptors_tbl != bound.descriptors
                        or ledger.alloc_consumed_blocks_tbl != bound.consumed_blocks
                        or ledger.alloc_unavailable_tbl != bound.unavailable
                        or ledger.alloc_heads_tbl != {j: bound.current(j) for j in bound.descriptors}
                        or ledger.alloc_admitted_tbl != {j: r.process.n for j, r in bound.admitted.items()}
                        or sum(ledger.alloc_alpha_tbl.values()) != bound.alpha_spent):
                    raise AssertionError("allocation ledger mismatch")
            return event
