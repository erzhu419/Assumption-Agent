"""Native observations and independent replay on the same response tape."""

from ..controls.flat_exact import FlatState, compare_canonical_parity, flat_step
from ..core.engine import step
from ..core.schema import ActionTuple, CoreState, ObservationRecord, TraceEvent


class PairedExecution:
    """Compare the entire state after each transition, starting with empty stores."""

    def __init__(self, initial: CoreState):
        self.state = initial
        self.flat = FlatState({c.claim_id: c for c in initial.claims},
                              {c.context_id: c for c in initial.contexts},
                              versions_tbl=dict(initial.external_versions))
        self.compare()

    def compare(self) -> None:
        compare_canonical_parity(self.state, self.flat)

    def commit(self, action: ActionTuple, obs: ObservationRecord, token: str) -> TraceEvent:
        self.state, event = step(self.state, action, obs, token)
        self.flat, reference = flat_step(self.flat, action, obs, token)
        compare_canonical_parity(event, reference)
        self.compare()
        return event
