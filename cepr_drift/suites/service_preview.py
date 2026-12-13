"""Isolated offline order desk. No CEPR benchmark stream imports this module.

Two trial queues accept reversible plans. Regular jobs can only be checked after
a binding commitment to a complete policy. The policy receives no score access.
"""
from dataclasses import dataclass
from typing import Callable

from cepr_drift.accounting import charge_probe_step
from cepr_drift.types import TokenUsage, canonical_sha256


SLOTS = (1, 2, 3, 4)
TRIALS = tuple((lane, slot) for lane in ("left", "right") for slot in SLOTS)
TARIFF = TokenUsage(uncached_input=24, output=8)


@dataclass(frozen=True)
class Dispatch:
    bank: tuple[str, str]
    choices: tuple[int, ...]

    def __post_init__(self):
        if (type(self.bank) is not tuple or len(set(self.bank)) != 2 or len(self.bank) != 2
                or not all(isinstance(x, str) and x for x in self.bank)):
            raise ValueError("distinct immutable programs required")
        if (type(self.choices) is not tuple or len(self.choices) != len(SLOTS)
                or any(type(i) is not int or i not in (0, 1) for i in self.choices)):
            raise ValueError("one executable per slot required")

    @property
    def digest(self):
        return canonical_sha256([self.bank, self.choices])

    def program(self, slot):
        if type(slot) is not int or slot not in SLOTS:
            raise ValueError("invalid slot")
        return self.bank[self.choices[slot-1]]


class Desk:
    """Meter valid requests, including failed attempts. No retry on a failed check."""
    def __init__(self, bank, prior, preview: Callable, check: Callable):
        self.bank = Dispatch(bank, (0,)*4).bank
        if prior not in ((0, 1), (1, 0)):
            raise ValueError("unknown history")
        self.prior = prior
        self._preview, self._check = preview, check
        self._used = set()
        self._sealed = self._receipt = None

    @property
    def used(self):
        return len(self._used) + int(self._sealed is not None)

    @property
    def remaining(self):
        return 0 if self._sealed is not None else 5-len(self._used)

    def trial(self, action, program):
        if (type(action) is not tuple or action not in TRIALS or type(action[1]) is not int
                or program not in self.bank or not self.remaining or action in self._used):
            raise ValueError("invalid, exhausted or repeated trial")
        self._used.add(action)
        charge_probe_step(TARIFF)
        return self._preview(action, program)

    def confirm(self, candidate):
        if self._sealed is not None or type(candidate) is not Dispatch or candidate.bank != self.bank:
            raise ValueError("invalid commitment")
        self._sealed = candidate.digest
        charge_probe_step(TARIFF)
        self._receipt = self._check(candidate)
        return self._receipt

    def receipt(self, candidate):
        if (self._receipt is None or type(candidate) is not Dispatch
                or self._sealed != candidate.digest):
            raise ValueError("unmatched frozen dispatch")
        return self._receipt


@dataclass(frozen=True)
class Scenario:
    """Evaluator-side inputs. Slots measure persistence of the current local change."""
    durations: tuple[int, int]
    regular: int
    check_slot: int
    prior: tuple[int, int]
    reverse: bool = False
    sham: tuple[int, int] | None = None

    def __post_init__(self):
        for pair in (self.durations, self.sham):
            if pair is not None and (type(pair) is not tuple or len(pair)!=2
                                     or any(type(v) is not int or not 0<=v<=4 for v in pair)):
                raise ValueError("invalid trial schedule")
        if (self.durations is None or type(self.regular) is not int or not 0<=self.regular<=4
                or type(self.check_slot) is not int or self.check_slot not in SLOTS):
            raise ValueError("invalid service horizon")

    def open(self, bank, accept):
        def service(slot, duration):
            return int(self.reverse) ^ int(slot <= duration)

        def preview(action, program):
            lane, slot = action
            schedule = self.durations if self.sham is None else self.sham
            return accept(action, program, service(slot, schedule[int(lane == "right")]))

        def check(policy):
            slot = self.check_slot
            passed = accept(("confirmation", slot), policy.program(slot), service(slot, self.regular))
            return slot, passed

        return Desk(tuple(reversed(bank)) if self.reverse else bank, self.prior, preview, check)

    def evaluate(self, desk, policy, accept):
        desk.receipt(policy)
        # This never goes to the observer, including between episodes.
        return tuple(accept(("target", s), policy.program(s), int(self.reverse)^int(s<=self.regular))
                     for s in SLOTS)
