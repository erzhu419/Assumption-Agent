"""Immutable wire types. Tick 1 is first, remaining_ticks includes today.

The evaluator owns TruthRecord and EventLog. A controller receives a PublicStepView
and scalar ProbeResults only. AuditRecord.tick always refers to the issue tick.
"""

from dataclasses import dataclass
from math import isfinite, isnan
from typing import Iterator

import numpy as np

DEV_BUNDLES = tuple(range(0, 16))
EVAL_BUNDLES = tuple(range(1000, 1064))
BOOTSTRAP_SEED = 20261230
BOOTSTRAP_DRAWS = 10_000
ALPHA = 0.10
BETA_G = 2.0
TAU_Z = 0.20
SIGMA_OBS = 0.08
PROBE_COST = 0.02
HOLD_COST = 0.20
MAIN_T = 384
ONSET_LOW = 129
ONSET_HIGH = 224
MAX_PROBES_PER_TICK = 2
MAIN_PROBE_CAP = 64
MAIN_THRESHOLDS = (-0.15, 0.15, 0.45, 0.75)
R6_T = 2000
R6_THRESHOLDS = tuple(np.linspace(-0.25, 1.25, 32).tolist())
R6_PROBE_CAP = 334
R6_SLEEP_PERIOD = 128
SOURCE_ROLES = ("direct", "sibling", "fallback")
ALARM_CLASSES = ("NONE", "H", "V", "BOTH", "UNKNOWN")
PROBE_IDS = ("std_0", "std_1", "boundary_1")


def certified_actions(low: float, high: float, thresholds: tuple[float, ...]):
    """A target equal to the threshold has label 0. None denotes a hold."""
    return tuple(1 if low > c else 0 if high <= c else None for c in thresholds)


@dataclass(frozen=True, slots=True)
class AuditRecord:
    tick: int
    z_clean: float
    source_role: str
    demand_bin: int
    issued_low: float
    issued_high: float
    was_full_cover: bool


@dataclass(frozen=True, slots=True)
class PublicStepView:
    tick: int
    x_t: float
    demand_bin: int
    remaining_ticks: int
    remaining_probe_cap: int
    probes_used_tick: int
    new_audits: tuple[AuditRecord, ...]
    prev_y_obs: float | None
    legal_probes: tuple[str, ...]
    probe_cost: float
    thresholds: tuple[float, ...]

    def __post_init__(self):
        object.__setattr__(self, "new_audits", tuple(self.new_audits))
        object.__setattr__(self, "legal_probes", tuple(self.legal_probes))
        object.__setattr__(self, "thresholds", tuple(self.thresholds))
        if any(type(a) is not AuditRecord or not 1 <= a.tick < self.tick for a in self.new_audits):
            raise ValueError("only retrospective audits are public")


@dataclass(frozen=True, slots=True)
class ProbeResult:
    probe_id: str
    level_or_mode: float | str
    value: float | None  # None only in a masked replay
    cost: float


@dataclass(frozen=True, slots=True)
class DecisionReport:
    tick: int
    z_hat: float
    band_low: float
    band_high: float
    base_low: float
    base_high: float
    source_role: str
    actions: tuple[int | None, ...]
    is_full_cover: bool
    override_bit: bool
    alarm_class: str
    write_mask: frozenset[str]
    state_version: int
    model_escape: bool
    cpu_time_s: float
    wall_time_s: float

    def __post_init__(self):
        object.__setattr__(self, "actions", tuple(self.actions))
        object.__setattr__(self, "write_mask", frozenset(self.write_mask))
        if self.source_role not in SOURCE_ROLES or self.alarm_class not in ALARM_CLASSES:
            raise ValueError("unregistered source or alarm")
        if not isfinite(self.z_hat) or not (
            self.band_low <= self.band_high and self.base_low <= self.base_high
        ):
            raise ValueError("invalid point or interval")
        if any(a not in (0, 1, None) for a in self.actions):
            raise ValueError("invalid threshold action")


@dataclass(frozen=True, slots=True)
class TruthRecord:
    tick: int
    z_clean: float
    b: float
    g: float
    theta: float
    kappa: float
    regime_tag: str
    active_shift_flags: frozenset[str]

    def __post_init__(self):
        object.__setattr__(self, "active_shift_flags", frozenset(self.active_shift_flags))


@dataclass(frozen=True, slots=True)
class LossComponents:
    wrong: float
    hold: float
    paid: float
    service: float
    miss: bool
    interval_score: float

    @property
    def total(self) -> float:
        return self.wrong + self.hold + self.paid


@dataclass(frozen=True, slots=True)
class Event:
    view: PublicStepView
    probes: tuple[ProbeResult, ...]
    report: DecisionReport
    loss: LossComponents

    @property
    def audits(self) -> tuple[AuditRecord, ...]:
        return self.view.new_audits


class EventLog:
    """Append-only evaluator transcript. No update API, including on audit arrival."""

    __slots__ = ("__events", "__awaiting")

    def __init__(self):
        self.__events: list[Event] = []
        self.__awaiting: dict[int, AuditRecord] = {}

    def __len__(self):
        return len(self.__events)

    def __iter__(self) -> Iterator[Event]:
        return iter(self.__events)

    def __getitem__(self, index):
        return self.__events[index]

    def append(self, view: PublicStepView, probes, report: DecisionReport, z_clean: float) -> AuditRecord:
        """Commit one immutable issue and return its record for the evaluator's delay queue."""
        if type(view) is not PublicStepView or type(report) is not DecisionReport:
            raise TypeError("expected immutable public view and report")
        if report.tick != view.tick or view.tick != len(self) + 1:
            raise ValueError("expected the next issue tick")
        due = {a.tick for a in view.new_audits}
        if len(due) != len(view.new_audits) or any(
            a != self.__awaiting.get(a.tick) for a in view.new_audits
        ):
            raise ValueError("duplicate audit or mismatch with the historical issue")
        probes = tuple(probes)
        if len(probes) > MAX_PROBES_PER_TICK or any(
            type(p) is not ProbeResult or p.probe_id not in PROBE_IDS or p.cost != view.probe_cost
            for p in probes
        ):
            raise ValueError("invalid paid transcript")
        low, high = report.band_low, report.band_high
        legal = certified_actions(low, high, view.thresholds)
        if len(report.actions) != len(legal) or any(
            a is not None and a != allowed for a, allowed in zip(report.actions, legal)
        ):
            raise ValueError("uncertified action")
        n = len(legal)
        holds = report.actions.count(None)
        wrong = sum(a is not None and a != (z_clean > c)
                    for a, c in zip(report.actions, view.thresholds))
        gap = max(0.0, low - z_clean, z_clean - high)
        score = high - low + 2 / ALPHA * gap
        if isnan(score) or not isfinite(z_clean):
            raise ValueError("invalid target or interval score")
        loss = LossComponents(wrong / n, HOLD_COST * holds / n, sum(p.cost for p in probes),
                              (n - holds) / n, gap > 0, score)
        for tick in due:
            del self.__awaiting[tick]
        self.__awaiting[view.tick] = AuditRecord(view.tick, z_clean, report.source_role,
                                                 view.demand_bin, low, high, report.is_full_cover)
        self.__events.append(Event(view, probes, report, loss))
        return self.__awaiting[view.tick]
