"""New offline instrument, isolated from both the physical pilot and old port."""
from dataclasses import dataclass
from itertools import product

from ..accounting import charge_probe_step
from .service_preview import Desk, Scenario, SLOTS, TARIFF, TRIALS

SHIFTS = tuple((lane, change, t) for change, lane, t in
               product((-1, 1), ("left", "right"), SLOTS))
MENU = TRIALS + SHIFTS


class ShiftDesk(Desk):
    """Validate an operation using elementary receipts alone, never hidden bounds."""

    def __init__(self, bank, prior, preview, check):
        super().__init__(bank, prior, preview, check)
        self._safe = set()

    def trial(self, action, program):
        if type(action) is not tuple or any(type(i) is not int for i in action[1:]):
            raise ValueError("invalid action")
        if action in TRIALS:
            result = super().trial(action, program)
            lane, _ = action
            # If a positive threshold is met, decrement is safe. A negative
            # answer at any slot guarantees that increment is safe.
            positive = bool(result) == (program == self.bank[1])
            self._safe.add((lane, -1 if positive else 1))
            return result
        if (action not in SHIFTS or action[:2] not in self._safe
                or not self.remaining or action in self._used or program not in self.bank):
            raise ValueError("illegal or ungrounded intervention")
        self._used.add(action)
        charge_probe_step(TARIFF)
        return self._preview(action, program)


@dataclass(frozen=True)
class ShiftScenario(Scenario):
    """The trial process can be crossed independently for a placebo control."""
    trial_process: int = 0

    def open(self, bank, accept):
        if self.sham is not None or self.trial_process not in (0,1):
            raise ValueError("unknown trial environment")
        base = super().open(bank, accept)

        def preview(action, program):
            if action in TRIALS:
                return base._preview(action, program)
            lane, delta, slot = action
            changed = list(self.durations)
            changed[int(lane == "right")] += delta
            if not all(0 <= n <= 4 for n in changed):
                raise RuntimeError("elementary receipt inconsistent with intervention")
            # A new reversible trial job on a different grid. Never call
            # the regular scorer or read the target deadline here.
            duration = max(changed) if self.trial_process else sum(changed)//2
            return accept(action, program, int(self.reverse)^int(slot<=duration))

        return ShiftDesk(base.bank, base.prior, preview, base._check)
