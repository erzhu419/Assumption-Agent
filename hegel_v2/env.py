"""Scalar evaluator. Ticks are one-based, with tick 0 reserved for design draws.

Only the public view and the paid-read operation cross the policy boundary.
Keep the environment, its clock configuration, truth() and log on the evaluator.
Matched twins share their random-stream domain, including under audit delay
and probe-budget interventions. No arm identity enters any random key.
"""
from __future__ import annotations

import hashlib
import json
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import isfinite
from operator import index

import numpy as np

from .contracts import (
    DEV_BUNDLES, MAIN_PROBE_CAP, MAIN_T, MAIN_THRESHOLDS, MAX_PROBES_PER_TICK,
    ONSET_HIGH, ONSET_LOW, PROBE_COST, PROBE_IDS, R6_PROBE_CAP, R6_SLEEP_PERIOD,
    R6_T, R6_THRESHOLDS, SIGMA_OBS, AuditRecord, DecisionReport, EventLog,
    ProbeResult, PublicStepView, TruthRecord,
)


FAULTS = {
    "bias_pos": (.4, 1.), "bias_neg": (-.4, 1.), "gain_low": (0., .5),
    "gain_high": (0., 1.5), "polarity": (0., -1.),
}
RECOMB_H = (0., 1.2, -1.2, .8)
RECOMB_V = ((0., 1.), FAULTS["bias_pos"], FAULTS["gain_low"], FAULTS["polarity"])
RECOMB_PAIRS = tuple(product(range(4), repeat=2))
WITHHELD_PAIRS = tuple((i, (i + 1) % 4) for i in range(4))
FIT_PAIRS = tuple(pair for pair in RECOMB_PAIRS if pair not in WITHHELD_PAIRS)
SILENT_CAPS = (0, 40, 80, 160, 320)
SPLIT_GRID = (.35, .5, .65)
_TWINS = {
    "R1_rw": "R1", "R3_split": "R3", "R3_excursion": "R3",
    "R5_a_only_twin": "R5", "R6_equiv16": "R6", "R6_dist64": "R6",
    "recomb_4x4_nonfactorable": "recomb_4x4", "delay_alt10_placebo": "delay_alt10",
}
_MAIN = {"R0", "R1", "R2", "R3", "R4", "R5"}
_DOMAINS = _MAIN | {"R4_silent", "R6", "recomb_4x4", "delay_alt10"}


def content_rng(bundle_id: int, scenario: str, tick: int, stream: str,
                probe_id: str = "", repeat_idx: int = 0) -> np.random.Generator:
    """Fresh generator at an unambiguous six-field SHA-256 address."""
    key = (index(bundle_id), scenario, index(tick), stream, probe_id, index(repeat_idx))
    digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest, "big"))


def response(x: float, theta: float = 0., kappa: float = .5, xi: float = 0.) -> float:
    # Exact endpoint representation keeps cancellation bit-identical and uses
    # the literal support {.6, 1.2} of the delayed finite-state experiment.
    base = .6 if x == 1. else .4*x + .2*x*x
    return base + theta*max(0., x - kappa) + xi*x


@dataclass(frozen=True, slots=True)
class LogicalRecord:
    """Sufficient statistics for a learned A law. Position is logical identity."""
    xx: float
    x_residual: float

    @property
    def xi(self) -> float:
        return self.x_residual / self.xx

    def predict(self, x: float) -> float:
        return response(x, xi=self.xi)


@lru_cache(maxsize=1)
def _dev_records() -> tuple[LogicalRecord, ...]:
    """Four independent clean 128-tick R5-style development blocks per seed."""
    records = []
    for bundle in DEV_BUNDLES:
        for block in range(4):
            start = 128*block + 1
            xi = float(content_rng(bundle, "R6_fit", start, "xi_A").uniform(-.3, .3))
            xx = x_residual = 0.
            for tick in range(start, start + 128):
                x = _demand(bundle, "R6_fit", tick)
                z = response(x, xi=xi)
                xx += x*x
                x_residual += x*(z - response(x))
            records.append(LogicalRecord(xx, x_residual))
    return tuple(records)


def _demand(bundle: int, domain: str, tick: int, excursion: bool = False) -> float:
    high, u = content_rng(bundle, domain, tick, "demand").random(2)
    # Move into the gap while preserving the preassigned public bin.
    if excursion:
        return float(.4 + .1*u if high < .5 else .75 - .25*u)
    return float(.4*u if high < .5 else .75 + .25*u)


class Environment:
    """One evaluator instance per episode. remaining_ticks includes this issue.

    A replay map fixes every acquisition (missing tick means no read). Reads
    are charged before the view and their masked results remain in the log.
    In ordinary mode, call start_tick, optionally buy, then commit exactly once.
    The lag convention for R4 is V onset minus H onset. The first change and
    the R0 pseudo-onset use a common randomized time.
    """

    def __init__(
        self, bundle_id: int, scenario: str, *, delay: int = 2,
        probe_cap: int | None = None, reference_noise: float = SIGMA_OBS,
        null: bool = False, fault: str | None = None, stratum: str | None = None,
        lag: int | None = None, pair: tuple[int, int] | None = None,
        sensor_offset: float = 0., v_jump: bool = True,
        masked_probe_replay: Mapping[int, Sequence[str]] | None = None,
    ):
        self.bundle_id = index(bundle_id)
        self.scenario = scenario
        self._domain = domain = _TWINS.get(scenario, scenario)
        if domain not in _DOMAINS or delay not in (2, 20):
            raise ValueError("Unknown scenario or audit delay")
        if null and domain != "R4_silent":
            raise ValueError("null specifies the matched R4_silent control")
        if fault is not None and (fault not in FAULTS or domain not in {"R2", "R4", "R5", "delay_alt10"}):
            raise ValueError("Invalid sensor fault for this scenario")
        if (stratum is not None or lag is not None) and domain != "R4":
            raise ValueError("Lag and cancellation strata belong to R4")
        if pair is not None and (domain != "recomb_4x4" or pair not in RECOMB_PAIRS):
            raise ValueError("Expected a recombination index pair in 0..3 x 0..3")
        if not isfinite(sensor_offset) or ((sensor_offset or not v_jump) and domain != "delay_alt10"):
            raise ValueError("Offset and v_jump configure the delayed alternation only")
        silent, long, alt = domain == "R4_silent", domain == "R6", domain == "delay_alt10"
        self.delay = 20 if silent or alt else index(delay)
        self.horizon = 200 if alt else R6_T if long or silent else MAIN_T
        self.thresholds = R6_THRESHOLDS if long else MAIN_THRESHOLDS
        max_cap = R6_PROBE_CAP if long else max(SILENT_CAPS) if silent else MAIN_PROBE_CAP
        self.probe_cap = (80 if silent else max_cap) if probe_cap is None else index(probe_cap)
        if not 0 <= self.probe_cap <= max_cap or (silent and self.probe_cap not in SILENT_CAPS):
            raise ValueError("Invalid probe cap")
        if reference_noise not in ((SIGMA_OBS, .60) if silent else (SIGMA_OBS,)):
            raise ValueError("Invalid standard noise")
        self.reference_noise = reference_noise
        self.probe_phase = int(content_rng(bundle_id, "schedule", 0, "phase").integers(1, 9))
        self.onset = int(content_rng(bundle_id, "main", 0, "onset").integers(ONSET_LOW, ONSET_HIGH + 1))
        self.h_onset: int | None = None
        self.v_onset: int | None = None
        self.stratum = scenario
        self.fault = fault
        if domain in {"R2", "R4", "R5", "delay_alt10"} and not fault:
            self.fault = self._fault(0)
        self._theta = self._sign(0) * 1.2
        self._kappa = .5
        self.xi_A = 0.
        self._nonfactorable = scenario == "recomb_4x4_nonfactorable"
        self.logical_records: tuple[LogicalRecord, ...] = ()
        self.sleep_ticks: tuple[int, ...] = ()
        if domain == "R1":
            self.v_onset = self.onset
            sign = 0 if scenario == "R1_rw" else self._sign(0)
            self._bias = {}
            walk = 0.
            for t in range(self.onset, self.horizon + 1):
                walk += float(self._rng(t, "walk").normal(0., .005))
                self._bias[t] = sign*.4*min((t - self.onset + 1)/12, 1.) + walk
        elif domain == "R2":
            self.v_onset = self.onset
        elif domain == "R3" and scenario != "R3_excursion":
            self.h_onset = self.onset
            if scenario == "R3_split":
                self._kappa = float(self._rng(0, "knot").choice((.35, .65)))
        elif domain == "R4":
            self._configure_r4(lag, stratum, fault)
        elif silent:
            self.onset = int(self._rng(0, "onset").integers(1, self.horizon - 20 + 2))
            if not null:
                self.h_onset = self.v_onset = self.onset
            self._theta = 1.2
            self.stratum = "null" if null else "exact_cancel"
        elif domain in {"R5", "R6"}:
            self.onset, self.v_onset = 129, 193
            if scenario != "R5_a_only_twin":
                self.h_onset = self.onset
            self.xi_A = float(self._rng(0, "xi_A").uniform(-.3, .3))
            if long:
                self._configure_r6()
        elif domain == "recomb_4x4":
            self.pair = pair or RECOMB_PAIRS[int(self._rng(0, "pair").integers(16))]
            self.withheld = self.pair in WITHHELD_PAIRS
            self._theta = RECOMB_H[self.pair[0]]
            self.h_onset = self.onset if self._theta else None
            self.v_onset = self.onset if self.pair[1] else None
        elif alt:
            self._configure_delay(sensor_offset, v_jump)

        self._replay = None
        if masked_probe_replay is not None:
            self._replay = {index(t): tuple(ids) for t, ids in masked_probe_replay.items()}
            for t, ids in self._replay.items():
                if not 1 <= t <= self.horizon or len(ids) > MAX_PROBES_PER_TICK or set(ids) - set(PROBE_IDS):
                    raise ValueError("Illegal fixed replay schedule")
            if sum(map(len, self._replay.values())) > self.probe_cap:
                raise ValueError("Fixed replay exceeds cap")
        self.log = EventLog()
        self.probes_spent = 0
        self._tick = 0
        self._view: PublicStepView | None = None
        self._pending: deque[AuditRecord] = deque()
        self._previous_y: float | None = None
        self._probes: list[ProbeResult] = []

    def _rng(self, tick, stream, probe_id="", repeat_idx=0):
        return content_rng(self.bundle_id, self._domain, tick, stream, probe_id, repeat_idx)

    def _sign(self, tick):
        return 2*int(self._rng(tick, "sign").integers(2)) - 1

    def _fault(self, tick, previous=None):
        choices = [name for name in FAULTS if name != previous]
        return choices[int(self._rng(tick, "fault").integers(len(choices)))]

    def _configure_r4(self, lag, stratum, fault):
        self.lag = int(self._rng(0, "lag").integers(-3, 4)) if lag is None else index(lag)
        if abs(self.lag) > 3:
            raise ValueError("R4 lag must be in -3..3")
        self.h_onset = self.onset + max(0, -self.lag)
        self.v_onset = self.onset + max(0, self.lag)
        # Ordinary R4 draws both components independently. Optional strata
        # condition the design on the boundary effect once both shifts apply.
        self._nonfactorable = stratum == "nonfactorable"

        def classify(theta, name):
            b, g = FAULTS[name]
            if self._nonfactorable and g != 1.:
                return "nonfactorable"
            gap = abs(b + g*response(1., theta) - .6)
            return "exact_cancel" if gap == 0 else "partial_cancel" if gap < .6 else "general_both"

        if stratum is not None:
            choices = [(theta, name) for theta, name in product((-1.2, 1.2), FAULTS)
                       if (not fault or name == fault) and classify(theta, name) == stratum]
            if not choices:
                raise ValueError("Unknown or incompatible fault and stratum")
            self._theta, self.fault = choices[int(self._rng(0, "stratum").integers(len(choices)))]
        self.stratum = classify(self._theta, self.fault)

    def _configure_r6(self):
        self.sleep_ticks = tuple(range(R6_SLEEP_PERIOD, self.horizon + 1, R6_SLEEP_PERIOD))
        if self.scenario == "R6":
            self.logical_records = _dev_records()
        else:
            n = 16 if self.scenario == "R6_equiv16" else 64
            classes = tuple(LogicalRecord(1., float(xi)) for xi in np.linspace(-.3, .3, n))
            self.logical_records = classes * (64 // n)
        self._cycle_theta = [1.2*self._sign(t) for t in range(129, self.horizon + 1, 256)]
        self._cycle_fault = []
        previous = None
        for t in range(193, self.horizon + 1, 256):
            previous = self._fault(t, previous)
            self._cycle_fault.append(FAULTS[previous])

    def _configure_delay(self, offset, v_jump):
        self.phase = int(self._rng(0, "phase").integers(20))
        self.sensor_offset = offset
        self.h_onset = self.onset = 11 - self.phase % 10
        if v_jump:
            self.v_onset = int(self._rng(0, "jump").integers(21, self.horizon - 18))
        # The initial interrupted visit has the same phase in both twins.
        self._alternation = []
        high = self.phase >= 10
        switch = self.onset
        for t in range(1, self.horizon + 1):
            if t == switch:
                high = not high
                switch += (10 if self.scenario == "delay_alt10"
                           else int(self._rng(t, "duration").integers(8, 13)))
            self._alternation.append(1.2 if high else 0.)

    def x_at(self, tick: int) -> float:
        if not 1 <= tick <= self.horizon:
            raise IndexError("Tick outside episode")
        if self._domain in {"R4_silent", "delay_alt10"}:
            return 1.
        domain = "main" if self._domain in _MAIN else self._domain
        return _demand(self.bundle_id, domain, tick, self.scenario == "R3_excursion" and tick >= self.onset)

    def _law(self, tick: int) -> tuple[float, float, float]:
        if self._domain == "delay_alt10":
            return self._alternation[tick - 1], .5, 0.
        if self._domain == "R6":
            if (tick - 1) % 256 >= 128:
                return self._cycle_theta[(tick - 1)//256], .5, 0.
            return 0., .5, self.xi_A
        if self.h_onset is None or tick < self.h_onset or (self._domain == "R5" and tick >= 257):
            return 0., .5, self.xi_A
        return self._theta, self._kappa, 0.

    def _sensor(self, tick: int) -> tuple[float, float]:
        bias = self.sensor_offset if self._domain == "delay_alt10" else 0.
        if self.v_onset is None or tick < self.v_onset:
            return bias, 1.
        if self._domain == "R1":
            return self._bias[tick], 1.
        if self._domain == "R4_silent":
            return -.6, 1.
        if self._domain == "recomb_4x4":
            return RECOMB_V[self.pair[1]]
        if self._domain == "R6":
            # V persists through the return to A until the next mid-B jump.
            return self._cycle_fault[(tick - self.v_onset)//256]
        b, g = FAULTS[self.fault]
        return bias + b, g

    def truth(self, tick: int) -> TruthRecord:
        """Evaluator only. Flags denote current deviations from nominal A/id."""
        x = self.x_at(tick)
        theta, kappa, xi = self._law(tick)
        b, g = self._sensor(tick)
        flags = frozenset(axis for axis, on in (("H", theta != 0.), ("V", (b, g) != (0., 1.))) if on)
        return TruthRecord(tick, response(x, theta, kappa, xi), b, g, theta, kappa,
                           "B" if theta else "A", flags)

    def _mean(self, x: float) -> float:
        theta, kappa, xi = self._law(self._tick)
        b, g = self._sensor(self._tick)
        interaction = .25*x*x if self._nonfactorable and theta and g != 1. else 0.
        return b + g*response(x, theta, kappa, xi) + interaction

    def start_tick(self) -> PublicStepView:
        if self._view is not None or self._tick == self.horizon:
            raise RuntimeError("Commit the open tick before advancing, within the episode")
        self._tick += 1
        self._probes = []
        audits = []
        while self._pending and self._pending[0].tick <= self._tick - self.delay:
            audits.append(self._pending.popleft())
        x = self.x_at(self._tick)
        self._audits = tuple(audits)
        self._x = x
        if self._replay is not None:
            for name in self._replay.get(self._tick, ()):
                self._purchase(name, masked=True)
        self._view = self._snapshot()
        return self._view

    def _snapshot(self) -> PublicStepView:
        cap = self.probe_cap - self.probes_spent
        allowed = self._replay is None and cap > 0 and len(self._probes) < MAX_PROBES_PER_TICK
        return PublicStepView(self._tick, self._x, int(self._x > .5), self.horizon - self._tick + 1,
                              cap, len(self._probes), self._audits, self._previous_y,
                              PROBE_IDS if allowed else (), PROBE_COST, self.thresholds)

    def view(self) -> PublicStepView:
        if self._view is None:
            raise RuntimeError("No tick awaiting commitment")
        return self._snapshot()

    def _purchase(self, name: str, *, masked: bool) -> ProbeResult:
        level = {"std_0": 0., "std_1": 1., "boundary_1": "x=1"}[name]
        value = None
        if not masked:
            repeat = sum(p.probe_id == name for p in self._probes)
            if name == "boundary_1":
                mean, sigma = self._mean(1.), SIGMA_OBS
            else:
                b, g = self._sensor(self._tick)
                mean, sigma = b + g*level, self.reference_noise
            value = float(self._rng(self._tick, "probe", name, repeat).normal(mean, sigma))
        result = ProbeResult(name, level, value, PROBE_COST)
        self._probes.append(result)
        self.probes_spent += 1
        return result

    def buy(self, probe_id: str) -> ProbeResult:
        if probe_id not in PROBE_IDS:
            raise ValueError("Unknown probe")
        if probe_id not in self.view().legal_probes:
            raise RuntimeError("No acquisition allowed")
        return self._purchase(probe_id, masked=False)

    def commit(self, report: DecisionReport) -> float:
        """Atomically validate and log an issue before releasing its noisy Y."""
        if type(report) is not DecisionReport:
            raise TypeError("Expected a frozen DecisionReport")
        if self._view is None or report.tick != self._tick:
            raise RuntimeError("Expected one commitment for the open tick")
        z = response(self._x, *self._law(self._tick))
        audit = self.log.append(self._view, self._probes, report, z)
        self._pending.append(audit)
        self._view = None
        self._previous_y = float(self._rng(self._tick, "ordinary").normal(self._mean(self._x), SIGMA_OBS))
        return self._previous_y

    def reader(self) -> Callable[[str], ProbeResult]:
        """Expose the same unbound paid-read operation for full and partial runs."""
        def read(probe_id: str) -> ProbeResult:
            return self.buy(probe_id)
        return read

    def run(self, policy: Callable[[PublicStepView, Callable[[str], ProbeResult]], DecisionReport]) -> EventLog:
        if self._view is not None:
            raise RuntimeError("Commit the open tick first")
        read = self.reader()
        while self._tick < self.horizon:
            self.commit(policy(self.start_tick(), read))
        return self.log
